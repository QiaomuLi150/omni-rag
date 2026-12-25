"""Transcript-aware choice of the audio/video clip for one retrieved lecture moment (M4.1).  An isolated adapter: it replaces the frozen pipeline's moment-start clipping (``Pipeline._joint`` cuts the first <= 40 s
around the moment's anchors) for the omni workflow only, and edits nothing in ``src/lectures``.

Why.  The M4 smoke's first round retrieved the right moment (870-941 s) but cut 875-915 s, while the sentence that answers the question ("write it down and reuse it") is at 932-995 s: the model saw the
pictures and said, truthfully, that nothing in the clip answered.  The moment is a retrieval unit of up to a few minutes; the clip must be where the question's words are spoken.

How, with no model call.
    1. The lecture's caption cues (``captions.vtt``) inside the moment's span widened by ``search_pad_s`` are the candidate material.
    2. Every window of consecutive cues lasting ``anchor_min_s``..``anchor_max_s`` is scored by the inverse-document-frequency-weighted question words (crude stems) it contains; the best window is the ANCHOR
       (ties: the one nearest the moment's centre).  No question word in any window = no anchor = no clip (reason recorded).
    3. The clip is the anchor plus ``lead_s`` before and ``trail_s`` after (at most ``max_total_s``), intersected with the APPROVED windows minus the reviewed exclusions (widened by the margin the pipeline uses).
       The piece that holds the anchor is the clip.  If less than ``min_anchor_fraction`` of the anchor (and at least ``min_anchor_s`` seconds) lies inside approved media, there is no clip: the caller falls back
       to transcript text and reports partial coverage.
Everything the choice rests on is returned in ``ClipPlan`` (moment, anchor, matched words, the runner-up windows, actual start/end, what clipped it, the reason).  Pure functions of text and times.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

STOP = frozenset("""a an the and or but if then than that this these those of to in on at by for from with without into over under about as is are was were be been being do does did has have had having it its it's their there
here which who whom whose what when where why how not no yes can could should would will may might must also very more most some any each both other such only own same so too just once first second third now well
lecture lecturer lectures speaker class video recording clip excerpt say says said tell tells told show shows shown talk talks happens happen make makes made get gets use uses used you your we our us i me my he she they them his her
one two simple tweak many much""".split())
_TOKEN = re.compile(r"[a-z0-9]+")
_VTT_TIME = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})")


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def terms_of(text: str) -> List[str]:
    out: List[str] = []
    for w in _TOKEN.findall((text or "").lower()):
        if w in STOP or len(w) < 3 or w.isdigit():
            continue
        s = stem(w)
        if s not in out:
            out.append(s)
    return out


@dataclass
class Cue:
    t0: float
    t1: float
    text: str


def _secs(m: "re.Match") -> float:
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0


def parse_vtt(text: str) -> List[Cue]:
    cues: List[Cue] = []
    for block in re.split(r"\n\s*\n", (text or "").replace("\r", "")):
        lines = [l for l in block.strip().split("\n") if l.strip()]
        for k, l in enumerate(lines):
            if "-->" in l:
                a, b = l.split("-->")[:2]
                ma, mb = _VTT_TIME.search(a), _VTT_TIME.search(b)
                body = re.sub(r"<[^>]+>", "", " ".join(lines[k + 1:])).strip()
                if ma and mb and body:
                    cues.append(Cue(_secs(ma), _secs(mb), re.sub(r"\s+", " ", body)))
                break
    return cues


def idf_table(cues: Sequence[Cue]) -> Dict[str, float]:
    df: Dict[str, int] = {}
    for c in cues:
        for t in set(terms_of(c.text)):
            df[t] = df.get(t, 0) + 1
    n = max(1, len(cues))
    return {t: math.log(1.0 + n / d) for t, d in df.items()}


def allowed_intervals(windows: Optional[Sequence[Sequence[float]]], exclusions: Sequence[Sequence[Any]], margin: float, lo: float, hi: float) -> List[Tuple[float, float]]:
    """Approved windows (None = the whole lecture) minus every reviewed exclusion widened by ``margin``."""
    segs = [(max(lo, float(a)), min(hi, float(b))) for a, b in (windows if windows else [(lo, hi)]) if min(hi, float(b)) > max(lo, float(a))]
    for ex in exclusions or []:
        xa, xb = float(ex[0]) - margin, float(ex[1]) + margin
        cut: List[Tuple[float, float]] = []
        for a, b in segs:
            if xb <= a or xa >= b:
                cut.append((a, b))
                continue
            if xa > a:
                cut.append((a, xa))
            if xb < b:
                cut.append((xb, b))
        segs = cut
    return [(a, b) for a, b in segs if b > a]


@dataclass
class ClipPlan:
    ok: bool
    reason: str
    moment: Dict[str, Any]
    anchor: Optional[Dict[str, Any]] = None
    segments: List[Tuple[float, float]] = field(default_factory=list)
    clipped_by: List[str] = field(default_factory=list)
    anchor_fraction_in_clip: Optional[float] = None
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    legacy_clip: Optional[List[float]] = None            # what moment-start clipping would have cut, for the before/after record
    no_anchor: bool = False                              # failed ONLY because no caption window matches the question (visual-only questions, no captions): the caller may fall back to the moment's own clip
    kind: str = "transcript_anchor"                      # transcript_anchor | moment_start_fallback

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "moment": self.moment, "anchor": self.anchor, "segments": [list(s) for s in self.segments], "clipped_by": self.clipped_by,
                "anchor_fraction_in_clip": self.anchor_fraction_in_clip, "alternatives": self.alternatives, "params": self.params, "legacy_clip": self.legacy_clip, "kind": self.kind}


DEFAULTS = dict(merge_score_ratio=0.7, merge_gap_s=25.0, search_pad_s=30.0, anchor_min_s=4.0, anchor_max_s=14.0, lead_s=3.0, trail_s=6.0, max_total_s=36.0, min_total_s=6.0, min_anchor_fraction=0.6, min_anchor_s=3.0, margin_s=0.5)


def plan_clip(question: str, moment: Dict[str, Any], cues: Sequence[Cue], windows: Optional[Sequence[Sequence[float]]], exclusions: Sequence[Sequence[Any]], idf: Optional[Dict[str, float]] = None,
              lecture_end: Optional[float] = None, legacy_clip: Optional[Sequence[float]] = None, **kw: Any) -> ClipPlan:
    p = {**DEFAULTS, **kw}
    mom = {"moment_id": moment.get("moment_id"), "lecture_id": moment.get("lecture_id"), "t0": moment["t0"], "t1": moment["t1"]}
    base = dict(moment=mom, params=p, legacy_clip=list(legacy_clip) if legacy_clip else None)
    qterms = terms_of(question)
    if not qterms:
        return ClipPlan(False, "the question has no content words to match against the transcript", no_anchor=True, **base)
    lo_s, hi_s = mom["t0"] - p["search_pad_s"], mom["t1"] + p["search_pad_s"]
    pool = [c for c in cues if c.t1 > lo_s and c.t0 < hi_s]
    if not pool:
        return ClipPlan(False, "no caption cue near the moment: nothing to anchor a clip on", no_anchor=True, **base)
    idf = idf or idf_table(cues)
    wins: List[Dict[str, Any]] = []
    for i in range(len(pool)):
        t0, text, j = pool[i].t0, [], i
        while j < len(pool) and pool[j].t1 - t0 <= p["anchor_max_s"]:
            text.append(pool[j].text)
            if pool[j].t1 - t0 >= p["anchor_min_s"] or j == len(pool) - 1:
                body = " ".join(text)
                have = set(terms_of(body))
                matched = [t for t in qterms if t in have]
                score = sum(idf.get(t, 1.0) for t in matched) - 0.01 * (pool[j].t1 - t0)
                mid = (t0 + pool[j].t1) / 2.0
                wins.append({"t0": t0, "t1": pool[j].t1, "text": body, "matched_terms": matched, "score": round(score, 4), "distance_from_moment_centre_s": round(abs(mid - (mom["t0"] + mom["t1"]) / 2.0), 1)})
            j += 1
    wins = [w for w in wins if w["matched_terms"]]
    if not wins:
        return ClipPlan(False, f"none of the question's words {qterms[:8]} occurs in the captions near the moment", no_anchor=True, **base)
    wins.sort(key=lambda w: (-w["score"], w["distance_from_moment_centre_s"], w["t0"]))
    anchor = wins[0]
    alts_full: List[Dict[str, Any]] = []
    for w in wins[1:]:
        if all(abs(w["t0"] - a["t0"]) > 3.0 for a in [anchor] + alts_full) and len(alts_full) < 3:
            alts_full.append(w)
    alts = [{k: w[k] for k in ("t0", "t1", "score", "matched_terms")} for w in alts_full]
    # a runner-up window that scores nearly as well and lies close to the anchor is part of the same passage (the sentence that restates the question is often next to the one that answers it)
    near = [w for w in alts_full if w["score"] >= p["merge_score_ratio"] * anchor["score"] and abs(w["t0"] - anchor["t0"]) <= p["merge_gap_s"]]
    u0, u1 = min([anchor["t0"]] + [w["t0"] for w in near]), max([anchor["t1"]] + [w["t1"] for w in near])
    anchor["merged_windows"] = [[round(w["t0"], 2), round(w["t1"], 2)] for w in near]
    lo_v = 0.0
    hi_v = float(lecture_end) if lecture_end else max(c.t1 for c in cues)
    allowed = allowed_intervals(windows, exclusions, p["margin_s"], lo_v, hi_v)
    a0, a1 = anchor["t0"], anchor["t1"]
    # the anchor itself, restricted to approved media
    inside = [(max(a0, x), min(a1, y)) for x, y in allowed if min(a1, y) > max(a0, x)]
    if not inside:
        return ClipPlan(False, f"the transcript window that matches the question ({a0:.0f}-{a1:.0f} s) lies outside the approved media windows", anchor=anchor, alternatives=alts, **base)
    best_piece = max(inside, key=lambda s: s[1] - s[0])
    frac = (best_piece[1] - best_piece[0]) / max(1e-6, a1 - a0)
    if frac < p["min_anchor_fraction"] or best_piece[1] - best_piece[0] < p["min_anchor_s"]:
        return ClipPlan(False, f"only {frac:.0%} of the matching transcript window ({a0:.0f}-{a1:.0f} s) lies inside approved media", anchor=anchor, alternatives=alts, anchor_fraction_in_clip=round(frac, 2), **base)
    want0, want1 = u0 - p["lead_s"], u1 + p["trail_s"]
    over = (want1 - want0) - p["max_total_s"]
    if over > 0:                                              # bounded: keep the best anchor whole; drop trailing context first, then leading context, then (anchor longer than the bound) both ends
        cut_end = min(over, max(0.0, want1 - (a1 + 0.5)))
        want1 -= cut_end
        over -= cut_end
        cut_start = min(over, max(0.0, (a0 - 0.5) - want0))
        want0 += cut_start
        over -= cut_start
        if over > 1e-9:
            want0, want1 = want0 + over / 2.0, want1 - over / 2.0
    clipped_by: List[str] = []
    piece = next(((x, y) for x, y in allowed if x <= best_piece[0] + 1e-6 and y >= best_piece[1] - 1e-6), None)
    c0, c1 = max(want0, piece[0]), min(want1, piece[1])
    if c0 > want0 + 1e-6 or c1 < want1 - 1e-6:
        clipped_by.append("approved window or reviewed exclusion")
    if c1 - c0 < p["min_total_s"]:                          # extend inside the same allowed piece, away from the anchor's nearer edge first
        need = p["min_total_s"] - (c1 - c0)
        c1 = min(piece[1], c1 + need)
        c0 = max(piece[0], c0 - (p["min_total_s"] - (c1 - c0)))
    if c1 - c0 < p["min_total_s"]:
        return ClipPlan(False, f"the approved media around the matching window ({a0:.0f}-{a1:.0f} s) is shorter than {p['min_total_s']:.0f} s", anchor=anchor, alternatives=alts, **base)
    cover = max(0.0, min(a1, c1) - max(a0, c0)) / max(1e-6, a1 - a0)
    return ClipPlan(True, f"anchored on the captions {a0:.1f}-{a1:.1f} s (question words {anchor['matched_terms']}); clip {c0:.1f}-{c1:.1f} s", anchor=anchor, segments=[(round(c0, 3), round(c1, 3))], clipped_by=clipped_by,
                    anchor_fraction_in_clip=round(cover, 2), alternatives=alts, **base)


# ------------------------------------------------------------------------------------------------- application-owned times (M4.2)
def locate_in_captions(text: str, cues: Sequence[Cue], t0: float, t1: float, max_span: int = 3, min_share: float = 0.5) -> Optional[Dict[str, Any]]:
    """Where in the lecture a SPOKEN line was said, from the captions, not from the model: the run of up to ``max_span`` consecutive caption cues inside [t0, t1] that holds the largest share of the line's content
    words (shorter run on ties).  Returns {"t0", "t1", "share", "cue_text"} in original lecture time, or None when no run reaches ``min_share``.  Lexical; a model's own ``[t=]`` tag is never consulted."""
    w = terms_of(text)
    if not w:
        return None
    pool = [c for c in cues if c.t1 > t0 and c.t0 < t1]
    best: Optional[Dict[str, Any]] = None
    for i in range(len(pool)):
        for span in range(1, max_span + 1):
            run = pool[i:i + span]
            if len(run) < span:
                break
            have = set(terms_of(" ".join(c.text for c in run)))
            share = sum(t in have for t in w) / len(w)
            if share >= min_share and (best is None or share > best["share"] + 1e-9 or (abs(share - best["share"]) <= 1e-9 and run[-1].t1 - run[0].t0 < best["t1"] - best["t0"] - 1e-9)):
                best = {"t0": run[0].t0, "t1": run[-1].t1, "share": round(share, 2), "cue_text": " ".join(c.text for c in run)}
    return best


def select_frame_indices(step_mid: Sequence[float], windows: Sequence[Sequence[float]], k: int) -> List[int]:
    """Up to ``k`` frame indices, in time order, evenly spread over the frames whose time lies inside the union of ``windows`` (none inside: the frames nearest the windows; no windows: all frames)."""
    if not step_mid or k <= 0:
        return []
    idx = [i for i, t in enumerate(step_mid) if any(a <= t <= b for a, b in windows)] if windows else list(range(len(step_mid)))
    if not idx and windows:
        centre = sum((a + b) / 2.0 for a, b in windows) / len(windows)
        idx = sorted(sorted(range(len(step_mid)), key=lambda i: abs(step_mid[i] - centre))[:k])
    if len(idx) <= k:
        return idx
    pos = [round(j * (len(idx) - 1) / (k - 1)) for j in range(k)] if k > 1 else [len(idx) // 2]
    return [idx[p] for p in sorted(set(pos))]
