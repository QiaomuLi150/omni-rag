"""Which stretches of a lecture video go into a native audio-video request.

The clip is anchored to the VERIFIED visual event, not to the start of the retrieved moment: a moment can be a minute long while the event the question names lasts seconds, and the speech about
it follows the event.  Starting at the moment's first second put the 15:05 recursion tree outside the clip (measured, first real replay).  Rules, with no question, answer, time or lecture in them:

* the candidate stretches are the retrieved moment, inside the approved audio-video windows (if a person set any), minus every reviewed excluded interval widened by a margin: *permitted intervals*;
* every verified visual event (an ``anchor``) starts a segment ``lead_s`` before it and runs forward through the permitted intervals, crossing an excluded gap by continuing in the next permitted
  interval, until the clip budget is spent; with several anchors the budget is shared; with none (no visual event) the clip starts at the moment's start;
* segments keep original lecture time and are merged where they touch; a piece shorter than ``min_seg_s`` is dropped and a clip shorter than ``min_total_s`` is not made at all (the caller falls back);
* nothing excluded is reconstructed: an excluded interval stays a gap in time, and the model is told the tags jump.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

Interval = Tuple[float, float]


def permitted_intervals(t0: float, t1: float, windows: Optional[Sequence[Interval]], exclusions: Sequence[Tuple[float, float, Any]], margin: float) -> List[Interval]:
    """``[t0, t1]`` intersected with the approved windows (all of it if none) with every excluded interval, widened by ``margin`` on each side, removed."""
    parts: List[Interval] = [(t0, t1)]
    if windows:
        parts = [(max(t0, a), min(t1, b)) for a, b in sorted(windows) if min(t1, b) > max(t0, a)]
    for xa, xb, _ in exclusions:
        xa, xb = xa - margin, xb + margin
        cut: List[Interval] = []
        for a, b in parts:
            if xb <= a or xa >= b:
                cut.append((a, b))
                continue
            if xa > a:
                cut.append((a, xa))
            if xb < b:
                cut.append((xb, b))
        parts = cut
    return sorted(p for p in parts if p[1] > p[0])


def plan_segments(t0: float, t1: float, anchors: Sequence[float], windows: Optional[Sequence[Interval]], exclusions: Sequence[Tuple[float, float, Any]], margin: float = 0.5,
                  lead_s: float = 3.0, max_total_s: float = 40.0, min_seg_s: float = 2.0, min_total_s: float = 6.0, extend_s: float = 0.0) -> Optional[List[Interval]]:
    """``extend_s``: how far past the moment's end the clip may continue (only meaningful with approved ``windows``: the moment's end is a retrieval artefact (a 90 s cap and padding) and the
    speech about the event goes on; with no approved windows pass 0, so nothing unvetted is reached)."""
    perm = permitted_intervals(t0, t1 + extend_s, windows, exclusions, margin)
    if not perm:
        return None
    starts = list(anchors) or [t0]
    share = max_total_s / len(starts)
    raw: List[Interval] = []
    for anchor in starts:
        j = next((i for i, (a, b) in enumerate(perm) if a <= anchor <= b), None)
        if j is None:                                                    # the event lies in an excluded or unapproved stretch: the nearest permitted stretch after it, else before it
            j = next((i for i, (a, b) in enumerate(perm) if a >= anchor), len(perm) - 1)
        cur = max(perm[j][0], min(anchor - lead_s, perm[j][1]) if perm[j][0] <= anchor <= perm[j][1] else perm[j][0])
        left = share
        for k in range(j, len(perm)):
            a, b = perm[k]
            a = max(a, cur) if k == j else a
            end = min(b, a + left)
            if end > a:
                raw.append((a, end))
                left -= end - a
            if left <= 1e-9:
                break
    merged: List[Interval] = []
    for a, b in sorted(raw):
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    out = [(a, b) for a, b in merged if b - a >= min_seg_s]
    out = [(b - float(int(b - a + 1e-9)), b) for a, b in out]            # whole seconds counted back from each segment's end (the end is where an exclusion or an approved window stops it), so no sliver step remains
    out = [(a, b) for a, b in out if b - a >= min_seg_s]
    total = sum(b - a for a, b in out)
    if total < min_total_s:
        return None
    if total > max_total_s + 1e-6:                                       # overlapping budgets cannot exceed the cap: trim from the end
        over, trimmed = total - max_total_s, []
        for a, b in reversed(out):
            cut = min(over, b - a)
            over -= cut
            if b - a - cut >= min_seg_s:
                trimmed.append((a, b - cut))
        out = sorted(trimmed)
    return out


def anchors_of(evidence_moment: Dict[str, Any]) -> List[float]:
    """The instants of the frames the visual verifier confirmed in a moment's evidence (``found_by.visual_verify``), best first."""
    got = [(u["found_by"]["visual_verify"], u["t0"]) for u in evidence_moment.get("units", []) if u.get("kind") == "keyframe" and (u.get("found_by") or {}).get("visual_verify")]
    return [t for _, t in sorted(got)]


MIN_MOMENT_OVERLAP_S = 2.0       # with no verified event to anchor it, a clip must still hold at least this much of the moment it cites
ANCHOR_TOLERANCE_S = 1.0         # an anchor is a sampled frame's instant; the clip is delivered in one-second steps, so an event up to one step before the first step still shows in it


def clip_consistency(t0: float, t1: float, anchors: Sequence[float], segments: Sequence[Interval], tol: float = ANCHOR_TOLERANCE_S) -> Dict[str, Any]:
    """Is the clip the evidence that justified choosing it?  Pure function of times, no lecture, question or window in it.

    A clip is selected because a verified visual event (an ``anchor``: the instant of a frame the verifier confirmed) lies in a retrieved moment.  ``plan_segments`` may have to move the clip (the
    approved windows, an excluded gap), and it will move it to the nearest permitted stretch even when that stretch is far from the event.  The clip is consistent only if every anchor lies inside
    a delivered segment; with no anchor it must still overlap the cited moment by ``MIN_MOMENT_OVERLAP_S``.  Otherwise the answer would rest on media that does not contain the event, and the
    caller must not present it as audio-video evidence for that event."""
    spans = sorted((float(a), float(b)) for a, b in segments)
    uncovered = [float(a) for a in anchors if not any(x - tol <= a <= y + tol for x, y in spans)]
    overlap = sum(max(0.0, min(y, t1) - max(x, t0)) for x, y in spans)
    reason = None
    if uncovered:
        reason = (f"the verified visual event at {', '.join(f'{a:.1f}' for a in uncovered)} s is outside the clip that could be delivered "
                  f"({', '.join(f'{x:.1f}-{y:.1f}' for x, y in spans) or 'none'} s): not sent as native audio-video")
    elif not anchors and overlap < MIN_MOMENT_OVERLAP_S:
        reason = f"the clip ({', '.join(f'{x:.1f}-{y:.1f}' for x, y in spans) or 'none'} s) overlaps the cited moment {t0:.1f}-{t1:.1f} s by only {overlap:.1f} s: not sent as native audio-video"
    return {"ok": reason is None, "anchors": [float(a) for a in anchors], "uncovered_anchors": uncovered, "moment": [float(t0), float(t1)], "segments": [list(x) for x in spans],
            "moment_overlap_s": round(overlap, 3), "reason": reason}
