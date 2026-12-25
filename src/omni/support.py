"""Citation support status for an answer: STRUCTURAL and LEXICAL checks only, with the uncertainty stated.  Pure functions (no model, no network).

What is checked, per answer sentence and per cited id:
* structural -- the cited id was among the evidence ids delivered to the reader, and the backend's verifier accepted it;
* lexical -- the numbers of the sentence, and the share of its content words, found in the text of the cited item that was actually DELIVERED; a number that is absent from the delivered text but present in the
  item's full source text is reported separately ("figure_only_in_clipped_source": the figure exists but was cut before the reader saw it).

What is NOT checked: whether the cited text means what the sentence says.  Every result carries ``semantic_verification: "not_performed"``.  A wrong figure or metric whose digits occur in the cited text passes
the lexical check (M2-D: ``$30 million`` and ``6 %`` for the wrong quantities), so ``lexically_consistent`` is never "supported".
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_STOPW = frozenset("""this that with from have has had were was are been being which their there these those would could should about into than then also such other more most some any each both over under between
while where when what whose whom will shall may might can not but and for the its our your they them his her she him who how why one two""".split())
_NUMTOK = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITE = re.compile(r"\[([^\]\s]{3,})\]")
SEMANTIC = "not_performed"


def nums(text: str) -> List[str]:
    out: List[str] = []
    for m in _NUMTOK.findall(_CITE.sub(" ", text or "")):
        n = m.replace(",", "").rstrip(".")
        n = n.rstrip("0").rstrip(".") if "." in n else n
        if n and n not in out:
            out.append(n)
    return out


def words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z][a-z\-]{3,}", _CITE.sub(" ", text or "").lower()) if w not in _STOPW]


def sentences(answer: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", (answer or "").strip()) if s.strip()]


def citation_support(answer: Optional[str], delivered_text: Dict[str, str], source_text: Dict[str, str], delivered_ids: Optional[List[str]], backend_valid: Dict[str, Optional[bool]]) -> Dict[str, Any]:
    """``delivered_text``: id -> the text the reader received for that item; ``source_text``: id -> the item's full text; ``backend_valid``: id -> the verifier's flag (or None)."""
    base = {"semantic_verification": SEMANTIC, "basis": ["cited id was delivered to the reader", "backend verifier flag", "lexical overlap of numbers and content words with the delivered text of the cited item"],
            "uncertainty": "This does not establish that the cited text supports the sentence. A wrong figure or a different metric whose digits occur in the cited text passes the lexical check."}
    if not answer or not answer.strip():
        return {**base, "available": False, "overall_status": "no_answer"}
    deliv_ids = set(delivered_ids) if delivered_ids is not None else None
    per: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for s in sentences(answer):
        cited = _CITE.findall(s)
        sn, sw = nums(s), words(s)
        row = {"sentence": s[:240], "cited_ids": cited, "numbers": sn}
        rows.append(row)
        for cid in cited:
            d, src = delivered_text.get(cid, ""), source_text.get(cid, "")
            dn, sn_src = set(nums(d)), set(nums(src))
            missing_delivered = [n for n in sn if n not in dn]
            clipped_only = [n for n in missing_delivered if n in sn_src]
            share = round(sum(w in set(words(d)) for w in sw) / len(sw), 2) if sw and d else None
            e = per.setdefault(cid, {"id": cid, "delivered": (cid in deliv_ids) if deliv_ids is not None else None, "backend_valid": backend_valid.get(cid), "sentences": 0, "numbers_checked": [], "numbers_missing_from_delivered_text": [],
                                     "numbers_only_in_clipped_source": [], "content_word_share_min": None})
            e["sentences"] += 1
            e["numbers_checked"] += [n for n in sn if n not in e["numbers_checked"]]
            e["numbers_missing_from_delivered_text"] += [n for n in missing_delivered if n not in e["numbers_missing_from_delivered_text"]]
            e["numbers_only_in_clipped_source"] += [n for n in clipped_only if n not in e["numbers_only_in_clipped_source"]]
            if share is not None:
                e["content_word_share_min"] = share if e["content_word_share_min"] is None else min(e["content_word_share_min"], share)
    for e in per.values():
        if e["delivered"] is False:
            e["status"] = "cited_but_not_delivered"
        elif e["numbers_only_in_clipped_source"]:
            e["status"] = "figure_only_in_clipped_source"
        elif e["numbers_missing_from_delivered_text"]:
            e["status"] = "lexical_gap"
        elif not e["numbers_checked"] and (e["content_word_share_min"] is None or e["content_word_share_min"] < 0.2):
            e["status"] = "not_checkable"
        else:
            e["status"] = "lexically_consistent"
    uncited = [r["sentence"] for r in rows if not r["cited_ids"]]
    flagged = [e["id"] for e in per.values() if e["status"] not in ("lexically_consistent", "not_checkable")]
    overall = "no_citations" if not per else ("lexical_flags" if flagged else "structural_and_lexical_only")
    return {**base, "available": True, "overall_status": overall, "per_citation": list(per.values()), "flagged_citations": flagged, "uncited_sentences": uncited, "n_sentences": len(rows)}
