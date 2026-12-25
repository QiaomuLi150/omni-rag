"""Readers and grounding (E4): turn packed evidence into an answer with citations, and check the citations.

``build_prompt`` writes the 8,192-token-bounded prompt from ``packer.pack`` (text blocks tagged ``[lecture@t0-t1]``, frames as images with their time).  A reader returns text that cites
those tags; ``ground`` then verifies **every** citation against the retrieved evidence (the cited moment exists, the cited time lies inside a retrieved moment) and returns the citations
with their times and sources (asset, page or section, source page, attribution), so an answer can never point at evidence that was not retrieved.

* ``SimulatedReader``: extractive, deterministic, **no model**.  It quotes the evidence sentences that share most words with the question and cites their moments; if the evidence holds
  frames it can add what the board shows through a fixture ``board_oracle`` (the synthetic course knows its diagrams), labelled as such.  Its output is ``simulated=True`` always.
* ``QwenTextReader`` / ``QwenFramesReader``: the real readers (the shared Qwen server through ``VLLMProvider.generate``).  They exist and are tested with a stub provider; **no demo mode
  calls them** until a live run is authorized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.lectures.packer import PackConfig, Packed, pack
from src.lectures.retriever import RetrievalResult

CITE_RE = re.compile(r"\[([A-Za-z0-9_.\-]+@(?:\d+-\d+|notes-[A-Za-z0-9]+))\]")       # a moment (lecture@t0-t1) or a standalone notes section (lecture@notes-p004s01)
ANY_TAG_RE = re.compile(r"\[([A-Za-z0-9_.\-]+@[^\]\s]*)\]")         # anything shaped like a moment tag, including malformed ones
SUPPORT_MIN = 0.6
TIME_RE = re.compile(r"\[(?:t=)?(\d+):(\d{2})(?:-(\d+):(\d{2}))?\]")      # [t=0:09], [t=0:09-0:13], [0:13-0:17]: the forms the audio-video reader writes
SPEECH_ASK = re.compile(r"\b(said|say|says|saying|explain\w*|mention\w*|told|talk\w*|discuss\w*)\b", re.I)
ABSTAIN = "The retrieved lecture material does not contain the answer."
STOP = frozenset("a an and are as at be by do does for from how in is it of on or that the to was what when where which who why with about this these those".split())


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


@dataclass
class ReaderOutput:
    text: str
    mode: str                         # T | TV | simulated-T | simulated-TV ...
    simulated: bool
    model: Optional[str] = None
    prompt_tokens_estimate: int = 0
    notes: List[str] = field(default_factory=list)
    truncated: bool = False           # the model stopped at its token limit: the answer is incomplete
    finish_reason: Optional[str] = None
    completion_tokens: Optional[int] = None


@dataclass
class GroundedAnswer:
    text: str
    simulated: bool
    mode: str
    citations: List[Dict[str, Any]]
    invalid_citations: List[str]
    uncited_sentences: List[str]
    grounded: bool
    abstained: bool
    claims: List[Dict[str, Any]] = field(default_factory=list)          # every cited sentence with its cited moments, support score and status
    unsupported_claims: List[str] = field(default_factory=list)         # cited, but the cited evidence does not contain what the sentence says (and no frame could)
    unverified_visual_claims: List[str] = field(default_factory=list)   # cited moment has a frame the model was given and the text does not support the sentence: only a reader of the image could confirm it
    unverified_av_claims: List[str] = field(default_factory=list)       # native audio-video answer: the retrieved text does not contain the sentence; only the clip's audio or pictures could confirm it
    dimensions: Dict[str, Any] = field(default_factory=dict)            # citation validity, lexical claim support, visual verification and factual correctness, reported separately
    fully_text_supported: bool = False
    truncated: bool = False                                              # the answer was cut off at the generation limit: incomplete, never grounded
    repairs: List[Dict[str, Any]] = field(default_factory=list)          # citations moved to the delivered moment that supports the claim, or removed because none does
    raw_text: Optional[str] = None                                       # the model's text before repairs, when they changed it
    original: Optional[Dict[str, Any]] = None                            # the grounding of the model's ORIGINAL text (citations, invalid tags, claim statuses), kept apart from the repaired one
    repaired_citations: List[Dict[str, Any]] = field(default_factory=list)   # citations moved by the automatic lexical repair: found by a word-overlap check, NOT verified as correct


def build_prompt(question: str, packed: Packed, visual_condition: Optional[str] = None, user_image: bool = False) -> str:
    evidence = "\n\n".join(b["text"] for b in packed.blocks)
    frames = "".join(f"\n{f.caption} (moment [{f.moment}])" for f in packed.frames)
    example = packed.blocks[0]["moment"] if packed.blocks else "LECTURE@10-20"       # a real tag of this prompt: with a placeholder example the model copied the placeholder
    note = (f" The frame(s) below were selected because they show: \"{visual_condition}\" (confirmed by a vision-language model); the speech and notes in the same moment were spoken or written at that time."
            if visual_condition else "")
    own = (" The FIRST image sent with this message is the user's own picture: use it to understand the question, do not cite it, and still answer only from the lecture evidence; "
           "the other images are lecture board frames." if user_image else "")
    return ("Answer the question using only the lecture evidence below. Answer every part of the question. Cite after each claim the tag of the moment whose evidence states it, exactly as written, like " + f"[{example}]" + ". "
            "If you write a numbered or bulleted list, end EVERY item with its citation tag (or end the last item with one tag only if all items come from that one moment); never leave a list uncited. "
            f"If the evidence does not contain the answer, say: {ABSTAIN}{note}{own}\n\nEvidence:\n{evidence}{frames}\n\nQuestion: {question}\nAnswer:")


def words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


_NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_SYNONYMS = {"negative": "minus", "product": "times", "multiply": "times", "multiplied": "times", "multiplies": "times", "multiplication": "times"}


def support_words(text: str) -> set:
    """Content words for the lexical support check with the equivalences that decide it for numbers and arithmetic: '-5', 'minus 5', 'negative five' are one thing, as are 'times', 'x', 'product'
    and 'multiplied', and number words and digits.  General (no question or lecture in it); still only a lexical check."""
    t = text.replace("\u2212", "-").replace("\u00d7", " times ").replace("\u00b7", " times ").replace("*", " times ")
    t = re.sub(r"(?<![\w)])-\s*(?=\d)", " minus ", t)
    out = set()
    for w in words(t):
        w = _SYNONYMS.get(w, w)
        out.add(_NUMBER_WORDS.get(w, w))
    return out


def claim_support(sentence: str, evidence_text: str) -> float:
    """Share of the sentence's content words (tags and stop words removed, plural 's' folded) that occur in the cited evidence text.  A crude lexical check, not a judge: a citation id that
    exists is not evidence that the claim is supported, so each cited sentence is scored against the text of the moments it cites."""
    claim = {_stem(w) for w in support_words(ANY_TAG_RE.sub(" ", sentence))}
    ev = {_stem(w) for w in support_words(evidence_text)}
    return round(len(claim & ev) / len(claim), 3) if claim else 1.0


_QUOTE_MASK = str.maketrans({".": "\ue000", "?": "\ue001", "!": "\ue002"})
_QUOTE_UNMASK = str.maketrans({"\ue000": ".", "\ue001": "?", "\ue002": "!"})
LIST_RE = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+")


def sentences(text: str) -> List[str]:
    """Sentences of a text; sentence punctuation inside a double-quoted passage does not end a sentence (a quotation is one claim, not two)."""
    t = re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d', lambda m: m.group(0).translate(_QUOTE_MASK), text.replace("\n", " "))
    return [s.translate(_QUOTE_UNMASK).strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip()) > 3]


def claim_units(para: str) -> List[Tuple[str, bool]]:
    """The units of a paragraph that need a citation: every numbered or bulleted LINE is one item (flagged True); any other text is split into sentences."""
    lines = [l for l in para.split("\n") if l.strip()]
    if not any(LIST_RE.match(l) for l in lines):
        return [(x, False) for x in sentences(para)]
    out: List[Tuple[str, bool]] = []
    for l in lines:
        out += [(l.strip(), True)] if LIST_RE.match(l) else [(x, False) for x in sentences(l)]
    return out


class SimulatedReader:
    """Extractive stand-in for a model.  Never a measure of answer quality by itself: it shows the pipeline from evidence to a cited answer."""

    def __init__(self, board_oracle: Optional[Callable[[str], Optional[str]]] = None, max_sentences: int = 2, min_overlap: int = 1):
        self.board_oracle, self.max_sentences, self.min_overlap = board_oracle, max_sentences, min_overlap

    def read(self, question: str, result: RetrievalResult, packed: Packed) -> ReaderOutput:
        qw = words(question)
        scored: List[Tuple[int, str, str, str, int]] = []
        board: List[Tuple[int, str, str]] = []
        for rank, m in enumerate(result.evidence):
            for u in m["units"]:
                if u["kind"] in ("transcript_window", "notes_section"):
                    for s in sentences(re.sub(r"^\s*\(\d+:\d+-\d+:\d+\)\s*", "", u["text"])):
                        scored.append((len(qw & words(s)), s, m["moment_id"], u["kind"], rank))
                elif u["kind"] == "keyframe" and self.board_oracle and (u["found_by"] or {}).get("dense_image", 99) <= 3:
                    board.append((u["found_by"]["dense_image"], u["unit_id"], m["moment_id"]))            # only a frame the visual channel itself ranked highly is "looked at"
        best: List[Tuple[int, str, str, str, int]] = []
        for kind in ("transcript_window", "notes_section"):                # the best sentence of each kind, speech first: one kind must not crowd out the other
            of_kind = sorted((x for x in scored if x[3] == kind and x[0] >= self.min_overlap), key=lambda x: (-x[0], x[4], x[1]))
            best += of_kind[:1]
        best = best[: self.max_sentences]
        if not best and SPEECH_ASK.search(question):               # "what did the speaker say ...": the speech of the best moment answers it even without shared words
            first = next((x for x in sorted(scored, key=lambda x: (x[4], -x[0])) if x[3] == "transcript_window"), None)
            best = [first] if first else []
        # a question about the board gets the board fact first (a fixture oracle reads the diagram: simulated visual reading)
        board = [(f, mid) for f, mid in ((self.board_oracle(uid), mid) for _, uid, mid in sorted(board)) if f]
        parts = [f"The board shows {f} [{mid}]." for f, mid in board[:1]] + [f"{s.rstrip('.!?')} [{mid}]." for _, s, mid, _k, _r in best]
        if not parts:
            return ReaderOutput(ABSTAIN, "simulated-extractive", True, notes=["no evidence sentence shares a word with the question"])
        return ReaderOutput(" ".join(parts), "simulated-extractive" + ("+board-oracle" if board else ""), True,
                            notes=["extractive: no model was called"] + (["board facts come from the fixture's diagram table, not from reading pixels"] if board else []))


READER_MAX_TOKENS = 640        # was 160: a complete answer to a two-part question (six named steps plus a recurrence) needs about 400; the prompt takes about 2,600 of the 8,192-token context


def _cut_off(g: Any) -> bool:
    return getattr(g, "finish_reason", "stop") == "length"


class QwenTextReader:
    """The real text reader (Qwen via ``VLLMProvider.generate``).  Not called by any demo mode until a live run is authorized."""

    def __init__(self, provider: Any, max_tokens: int = READER_MAX_TOKENS):
        self.provider, self.max_tokens = provider, max_tokens

    def read(self, question: str, result: RetrievalResult, packed: Packed) -> ReaderOutput:
        prompt = build_prompt(question, packed, result.visual_condition)
        g = self.provider.generate(prompt, media=None, max_tokens=self.max_tokens)
        return ReaderOutput(g.text, "T", False, g.model, g.prompt_tokens, truncated=_cut_off(g), finish_reason=getattr(g, "finish_reason", None), completion_tokens=getattr(g, "completion_tokens", None))


class QwenFramesReader:
    def __init__(self, provider: Any, root: Path, max_tokens: int = READER_MAX_TOKENS):
        self.provider, self.root, self.max_tokens = provider, Path(root), max_tokens

    def read(self, question: str, result: RetrievalResult, packed: Packed, user_image: Optional[str] = None) -> ReaderOutput:
        """``user_image``: a local image file the user supplied; it is sent FIRST, before the lecture frames, and the prompt says so (it is never a citation target)."""
        prompt = build_prompt(question, packed, result.visual_condition, user_image=bool(user_image))
        frames = [str(self.root / f.path) if not Path(f.path).is_absolute() else f.path for f in packed.frames]
        g = self.provider.generate(prompt, media=([str(user_image)] if user_image else []) + frames, max_tokens=self.max_tokens)
        return ReaderOutput(g.text, "TV", False, g.model, g.prompt_tokens, truncated=_cut_off(g), finish_reason=getattr(g, "finish_reason", None), completion_tokens=getattr(g, "completion_tokens", None))


def repair_citations(text: str, result: RetrievalResult, min_support: float = SUPPORT_MIN, only: Optional[Set[str]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Make each citation point at a delivered moment that SUPPORTS its claim, deterministically and without a model.  For a cited sentence whose cited moments do not support it (lexical
    support below ``min_support``): move the citation to the delivered moment whose text supports it best (if that is better and supports it); keep it if the cited moment has frames the
    reader saw (a board claim only an image can confirm: it stays ``unverified_visual``); otherwise remove the citation, so the sentence is reported uncited and unsupported instead of
    pointing at evidence that does not say it.  Every change is returned."""
    by_id = {m["moment_id"]: m for m in result.evidence if only is None or m["moment_id"] in only}          # ``only``: the moments the reader was actually shown
    texts = {mid: " ".join(u["text"] for u in m["units"] if u["kind"] != "keyframe") for mid, m in by_id.items()}
    has_frames = {mid: any(u["kind"] == "keyframe" for u in m["units"]) for mid, m in by_id.items()}
    masked = CITE_RE.sub(lambda m: "\u00a7" * len(m.group(0)), text)
    masked = re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d', lambda m: m.group(0).translate(_QUOTE_MASK), masked)        # a quotation is one claim
    repairs: List[Dict[str, Any]] = []
    edits: List[Tuple[int, int, str]] = []
    spans = [m.span() for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|(?=\n)|$)", masked)]
    for k, (a, b) in enumerate(spans):
        sent = text[a:b]
        tags = [m for m in CITE_RE.finditer(sent) if m.group(1) in by_id]
        if not tags:
            continue
        claim_text = ANY_TAG_RE.sub(" ", sent).strip()
        if not words(claim_text) and k > 0:                              # a sentence that is only a tag cites the sentence before it
            claim_text = ANY_TAG_RE.sub(" ", text[spans[k - 1][0]:spans[k - 1][1]]).strip()
        cited = {m.group(1) for m in tags}
        cited_support = max(claim_support(claim_text, texts[c]) for c in cited)
        if cited_support >= min_support or not words(claim_text):
            continue
        best_id, best = max(((mid, claim_support(claim_text, t)) for mid, t in texts.items()), key=lambda x: x[1])
        if best >= min_support and best > cited_support:
            for m in tags:
                edits.append((a + m.start(), a + m.end(), f"[{best_id}]" if m.group(1) != best_id else m.group(0)))
            repairs.append({"claim": claim_text, "action": "citation_moved", "from": sorted(cited), "to": best_id, "support_before": cited_support, "support_after": best})
        elif any(has_frames[c] for c in cited):
            continue
        else:
            for m in tags:
                edits.append((a + m.start(), a + m.end(), ""))
            repairs.append({"claim": claim_text, "action": "citation_removed", "from": sorted(cited), "reason": "no delivered moment supports the claim", "support_before": cited_support, "best_other": round(best, 3)})
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text, repairs


def reporting_dimensions(g: GroundedAnswer) -> Dict[str, Any]:
    """Four separate statements, never merged into one: whether the citations resolve to delivered evidence; how far the words of each claim appear in the cited text (a lexical overlap, NOT a
    verification); whether anything was checked against a picture (nothing is: a vision check of a claim is not implemented); and factual correctness, which only a person can assess."""
    n = len(g.claims)
    by = {k: sum(1 for c in g.claims if c["status"] == k) for k in ("supported", "unsupported", "unverified_visual", "unverified_av", "repaired_unverified")}
    return {"citation_validity": {"citations_resolve_to_delivered_evidence": bool(g.citations) and not g.invalid_citations, "valid": [c["moment_id"] for c in g.citations], "invalid": list(g.invalid_citations),
                                  "uncited_sentences_or_list_items": list(g.uncited_sentences), "claims_covered_by_a_group_or_paragraph_citation": [c["sentence"] for c in g.claims if c.get("citation_scope") == "group_or_paragraph"], "moved_by_automatic_repair_unverified": [r["to"] for r in g.repaired_citations], "truncated": g.truncated},
            "lexical_claim_support": {"claims": n, **by, "note": "word overlap with the cited text only; 'supported' is not independent verification"},
            "visual_verification": {"performed": False, "claims_not_checkable_by_text": by["unverified_visual"] + by["unverified_av"],
                                    "note": "no claim was checked against an image or the audio by an independent check; claims about the board are unverified"},
            "factual_correctness": {"assessed": False, "note": "left for the human reviewer"}}


def original_grounding(raw_text: str, result: RetrievalResult, simulated: bool, mode: str, images_delivered: Optional[bool] = None) -> Dict[str, Any]:
    """The grounding of the model's own text, before any repair, as a small record: which moments it cited, which tags were invalid, and each claim's lexical status."""
    g = ground(raw_text, result, simulated, mode, images_delivered)
    return {"text": raw_text, "citations": [c["moment_id"] for c in g.citations], "invalid_citations": g.invalid_citations, "uncited_sentences": g.uncited_sentences, "claims": g.claims,
            "unsupported_claims": g.unsupported_claims, "unverified_visual_claims": g.unverified_visual_claims, "grounded": g.grounded}


def ground(text: str, result: RetrievalResult, simulated: bool, mode: str, images_delivered: Optional[bool] = None, extra_invalid: Sequence[str] = (), truncated: bool = False,
           repairs: Optional[List[Dict[str, Any]]] = None, raw_text: Optional[str] = None, delivered_frame_ids: Optional[Sequence[str]] = None,
           av_clip: Optional[Dict[str, Any]] = None, delivered_moment_ids: Optional[Set[str]] = None) -> GroundedAnswer:
    """Verify every citation against the retrieved evidence and attach times and sources.  An answer with no valid citation is not grounded (unless it abstains); a cited sentence the cited
    text does not support is ``unsupported`` unless the reader was actually given the frames of that moment (``images_delivered``, derived from ``mode`` when not given), in which case it is
    ``unverified_visual``: allowed, but reported and never counted as text-verified.

    ``av_clip`` (``{"moment_id", "segments"}``) is given for a native audio-video answer: only the clip was delivered to that model, so only its moment id is a valid citation (the other retrieved
    moments were not sent to it), a time tag is valid only inside a delivered segment, and a claim counts as text-supported only by transcript windows lying wholly inside a delivered
    segment (notes and the rest of the retrieved moment were not sent)."""
    if images_delivered is None:
        images_delivered = mode in ("TV", "AV_JOINT_NATIVE") or "board-oracle" in mode
    by_id = {m["moment_id"]: m for m in result.evidence}
    undelivered = {k for k in by_id if delivered_moment_ids is not None and av_clip is None and k not in delivered_moment_ids}
    by_id = {k: v for k, v in by_id.items() if k not in undelivered}                  # retrieved but never shown to the reader (packing dropped it): not citable
    if av_clip:
        segs = [(float(a), float(b)) for a, b in av_clip["segments"]]
        by_id = {k: v for k, v in by_id.items() if k == av_clip["moment_id"]}          # a moment that was not sent to the model cannot be what it relied on

        def sent_text(u: Dict[str, Any]) -> str:
            return u["text"] if u["kind"] == "transcript_window" and u["t0"] is not None and any(a - 0.5 <= u["t0"] and u["t1"] <= b + 0.5 for a, b in segs) else ""
    else:
        segs = None

        def sent_text(u: Dict[str, Any]) -> str:
            return u["text"]
    citations: List[Dict[str, Any]] = []
    invalid: List[str] = []
    seen = set()
    for mid in CITE_RE.findall(text):
        if mid in seen:
            continue
        seen.add(mid)
        m = by_id.get(mid)
        if not m:
            invalid.append(f"{mid} (not the moment that was delivered to the audio-video model)" if av_clip else f"{mid} (retrieved but not delivered to the reader)" if mid in undelivered else mid)
            continue
        citations.append({"moment_id": mid, "lecture_id": m["lecture_id"], "t0": m["t0"], "t1": m["t1"], "time": (f"{clock(m['t0'])}-{clock(m['t1'])}" if m["t0"] is not None else None),
                          **({"standalone_notes": True, "section": m["units"][0]["section_title"], "page": m["units"][0]["page"]} if m.get("standalone") else {}),
                          "sources": [{"unit_id": u["unit_id"], "kind": u["kind"], "section_title": u["section_title"], "page": u["page"],
                                       "t0": u["t0"], "t1": u["t1"], "asset_ids": [a["asset_id"] for a in u["assets"]], "source_page": next((a["source_page"] for a in u["assets"] if a["source_page"]), None),
                                       "attribution": next((a["attribution"] for a in u["assets"] if a["attribution"]), None)} for u in m["units"]]})
    for tag in ANY_TAG_RE.findall(text):                       # a tag-shaped token that is not a delivered moment (malformed or invented) is an invalid citation too
        if tag not in by_id and not any(i == tag or i.startswith(tag + " (") for i in invalid):
            invalid.append(tag)
    time_cited: Dict[str, List[int]] = {}                      # moment id -> the time tags (seconds) the answer placed inside it
    for mm, ss, _m2, _s2 in TIME_RE.findall(text):
        t = int(mm) * 60 + int(ss)
        home = next((m for m in result.evidence if m["moment_id"] in by_id and m["t0"] is not None and m["t0"] - 1.0 <= t <= m["t1"] + 1.0), None)
        if home is not None and segs is not None and not any(a - 1.0 <= t <= b + 1.0 for a, b in segs):
            home = None                                                  # inside the retrieved moment but not in anything that was sent
        if home is None:
            invalid.append(f"t={clock(t)}")
        else:
            time_cited.setdefault(home["moment_id"], []).append(t)
    for mid, ts in time_cited.items():                         # a time tag that falls inside a delivered moment cites that moment (its sources are attached like any citation)
        if mid not in seen:
            seen.add(mid)
            m = by_id[mid]
            citations.append({"moment_id": mid, "lecture_id": m["lecture_id"], "t0": m["t0"], "t1": m["t1"], "time": f"{clock(m['t0'])}-{clock(m['t1'])}", "via_time_tag": ts,
                              "sources": [{"unit_id": u["unit_id"], "kind": u["kind"], "section_title": u["section_title"], "page": u["page"], "t0": u["t0"], "t1": u["t1"],
                                           "asset_ids": [a["asset_id"] for a in u["assets"]], "source_page": next((a["source_page"] for a in u["assets"] if a["source_page"]), None),
                                           "attribution": next((a["attribution"] for a in u["assets"] if a["attribution"]), None)} for u in m["units"]]})
    abstained = text.strip().startswith(ABSTAIN)
    # a citation at the end of a paragraph covers the uncited sentences before it in the same paragraph.  A list is held to a stricter rule: every item carries its own citation, or the LAST item of
    # the list carries one for the whole group; a citation that comes later, after the list, in another paragraph, covers nothing.
    uncited: List[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        units = claim_units(para)
        tagged = [bool(CITE_RE.search(u) or TIME_RE.search(u)) for u, _ in units]
        covered = [False] * len(units)
        i = 0
        while i < len(units):
            if units[i][1]:
                j = i
                while j < len(units) and units[j][1]:
                    j += 1
                for k in range(i, j):
                    covered[k] = tagged[k] or tagged[j - 1]
                i = j
            else:
                i += 1
        last = max((k for k, t_ in enumerate(tagged) if t_), default=-1)
        for k, (u, is_item) in enumerate(units):
            if is_item:
                if not covered[k]:
                    uncited.append(u)
            elif k > last and not u.startswith(ABSTAIN):
                uncited.append(u)
    claims, unsupported, visual, av_claims = [], [], [], []
    shown = None if delivered_frame_ids is None else set(delivered_frame_ids)
    for para in re.split(r"\n\s*\n", text.strip()):
        ss = [u for u, _ in claim_units(para)]
        for i, sent in enumerate(ss):
            def ids_of(x: str) -> List[str]:
                got = [t for t in CITE_RE.findall(x) if t in by_id]
                for mm, ss_, _a, _b in TIME_RE.findall(x):
                    tt = int(mm) * 60 + int(ss_)
                    got += [m["moment_id"] for m in result.evidence if m["moment_id"] in by_id and m["t0"] is not None and m["t0"] - 1.0 <= tt <= m["t1"] + 1.0 and m["moment_id"] not in got
                            and (segs is None or any(a - 1.0 <= tt <= b + 1.0 for a, b in segs))]
                return got

            ids = ids_of(sent) or next((ids_of(x) for x in ss[i + 1:] if ids_of(x)), [])
            if not ids or sent.startswith(ABSTAIN):
                continue
            ev_text = " ".join(sent_text(u) for t in ids for u in by_id[t]["units"])
            sc_ = claim_support(sent, ev_text)
            has_frames = any(u["kind"] == "keyframe" and (shown is None or u["unit_id"] in shown) for t in ids for u in by_id[t]["units"])
            if sc_ >= SUPPORT_MIN:
                status = "supported"
            elif mode == "AV_JOINT_NATIVE":
                status = "unverified_av"
            else:
                status = "unverified_visual" if has_frames and images_delivered else "unsupported"
            moved = next((r for r in (repairs or []) if r.get("action") == "citation_moved" and re.sub(r"\s+", " ", r["claim"]).strip() == re.sub(r"\s+", " ", ANY_TAG_RE.sub(" ", sent)).strip()), None)
            if moved:                                          # a citation the automatic repair moved: a word-overlap match, never counted as factually grounded
                status = "repaired_unverified"
            own = bool(CITE_RE.search(sent) or TIME_RE.search(sent))
            claims.append({"sentence": sent, "cites": ids, "support": sc_, "status": status, "citation_scope": "own" if own else "group_or_paragraph", **({"repaired_from": moved["from"]} if moved else {})})
            (unsupported if status == "unsupported" else visual if status == "unverified_visual" else av_claims if status == "unverified_av" else []).append(sent)
    invalid += [x for x in extra_invalid if x not in invalid]
    moved_cites = [r for r in (repairs or []) if r.get("action") == "citation_moved"]
    ok_cites = not invalid and not uncited and not unsupported and not moved_cites
    g = GroundedAnswer(text, simulated, mode, citations, invalid, uncited, grounded=((bool(citations) and ok_cites) or (abstained and not invalid)) and not truncated, abstained=abstained, claims=claims,
                       unsupported_claims=unsupported, unverified_visual_claims=visual, fully_text_supported=bool(claims) and all(c["status"] == "supported" for c in claims),
                       truncated=truncated, repairs=list(repairs or []), raw_text=raw_text, repaired_citations=moved_cites, unverified_av_claims=av_claims)
    g.dimensions = reporting_dimensions(g)
    return g
