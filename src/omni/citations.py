"""Structured citation references and the rendering of grouped frame citations (M5-B Part A).

A reader that has been shown six pictures and is asked to cite the ones it used tends to list every full frame id (``[frame:av:27b2...@00004000-00009000@2.5s]``), a long string repeated six times; one such
list was cut off by the output limit in the M5-A smoke run (Q2), and the guard then read the digits of the stump as a "figure" and withheld a correct sentence.  The reader may now cite pictures by their IMAGE
NUMBER (the numbers the prompt already prints: "image 3 of 6"), singly or as a range, ``[image 3]``, ``[images 1-4]``, ``[images 1,3,5]``.  This module turns those into the full ids (nothing is shortened in the
answer the caller gets, nothing is guessed: a number that names no attached image stays as written and is later reported as an invalid citation) and exposes what was cited as structured references.

``strip_dangling`` removes a citation that the reader's output limit cut off (an opening bracket with no closing one at the end of the text) and reports it; the raw reader text is always kept by the caller.
Pure functions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

IMAGE_REF = re.compile(r"\[\s*(?:images?|frames?)\s+(\d+(?:\s*[-–,]\s*\d+)*)\s*\]", re.I)
DANGLING = re.compile(r"\s*\[[^\]\s]*$")
CITE = re.compile(r"\[([^\]\s]{3,})\]")


@dataclass(frozen=True)
class CitationRef:
    entry_id: str
    kind: str                                          # frame | observation | text | shadow | query | unknown
    image_index: Optional[int] = None                  # the attached image this reference named, when it was written as an image number
    via: str = "id"                                    # "id" (written in full) | "image_number" (expanded from [image N] / [images A-B])

    def to_dict(self) -> Dict[str, object]:
        return {"entry_id": self.entry_id, "kind": self.kind, "image_index": self.image_index, "via": self.via}


def _numbers(spec: str) -> List[int]:
    out: List[int] = []
    for part in re.split(r"\s*,\s*", spec.strip()):
        m = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if not (0 < a <= b <= a + 30):
                return []                                   # a reversed or absurd range is not a citation of anything: the reference stays as written
            out += list(range(a, b + 1))
        elif part.isdigit():
            out.append(int(part))
    return out


def expand_image_refs(text: str, image_ids: Sequence[str]) -> Tuple[str, List[CitationRef]]:
    """``[image 3]`` / ``[images 1-4]`` -> ``[<full id of image 3>]`` / the four full ids, in the order of the numbers.  ``image_ids[i]`` is the id of image ``i + 1``.  A reference that names a number outside the
    attached images is left exactly as written (it is not a citation of anything and the guard reports it)."""
    refs: List[CitationRef] = []

    def one(m: "re.Match") -> str:
        nums = _numbers(m.group(1))
        if not nums or any(not (1 <= n <= len(image_ids)) for n in nums):
            return m.group(0)
        refs.extend(CitationRef(image_ids[n - 1], "frame", n, "image_number") for n in nums)
        return "".join(f"[{image_ids[n - 1]}]" for n in nums)

    return IMAGE_REF.sub(one, text or ""), refs


_BRACKET = re.compile(r"\[([^\[\]\n]*)\]")
_ID_SHAPED = re.compile(r"^[^\s,;\[\]]{3,}$")


def split_multi_citations(text: str, known_ids: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """M5-C: ``[id1, id2]`` / ``[id1,id2]`` / ``[id1; id2]`` / ``[ id1 ]`` -> ``[id1][id2]``, judged against the STRUCTURED ids that were delivered, not against formatting.

    A bracket is rewritten only if (a) every item in it is id-shaped (no inner whitespace, at least 3 characters) and (b) at least one item is a delivered id; items that are not delivered ids are kept as
    their own brackets, so the guard still reports them as invalid citations and nothing is silently dropped or invented.  ``[t=..]`` time tags and bracketed prose (``[images 1-4]`` and the like, handled
    by ``expand_image_refs``) are untouched.  Returns (text, the rewrites made: {"from", "to", "unknown"})."""
    known = set(known_ids)
    log: List[Dict[str, Any]] = []

    def one(m: "re.Match") -> str:
        inner = m.group(1)
        if inner.startswith("t=") or not ("," in inner or ";" in inner or inner != inner.strip()):
            return m.group(0)
        items = [x.strip() for x in re.split(r"\s*[,;]\s*", inner.strip()) if x.strip()]
        if not items or not all(_ID_SHAPED.match(x) for x in items) or not any(x in known for x in items):
            return m.group(0)
        log.append({"from": m.group(0), "to": items, "unknown": [x for x in items if x not in known]})
        return "".join(f"[{x}]" for x in items)

    return _BRACKET.sub(one, text or ""), log


def strip_dangling(text: str) -> Tuple[str, Optional[str]]:
    """(text without a trailing cut-off citation, the stump or None)."""
    m = DANGLING.search(text or "")
    if not m or "]" in (text or "")[m.start():]:
        return text, None
    return (text or "")[:m.start()].rstrip(), m.group(0).strip()


def refs_of(text: str, kind_of: Callable[[str], str], image_ids: Sequence[str] = ()) -> List[CitationRef]:
    """Structured references of an (already expanded) answer, in first-use order, each id once."""
    seen: List[str] = []
    out: List[CitationRef] = []
    pos = {i: n + 1 for n, i in enumerate(image_ids)}
    for m in CITE.finditer(re.sub(r"\[t=[^\]]*\]", "", text or "")):
        cid = m.group(1)
        if cid not in seen:
            seen.append(cid)
            out.append(CitationRef(cid, kind_of(cid), pos.get(cid)))
    return out
