"""Links between units (built at ingestion) and moment assembly (at query time).

**Links** (SDD 7.2): a transcript window points to the keyframes inside it or within ``near_s`` seconds, and to its notes section (from the
alignment, with the DP's confidence); a keyframe points to its window(s) and, through the window, to the notes section.

**Assembly** (SDD 7.1): reranked candidates become *moments*, one stretch of one lecture each, so the reader gets the speech, the board
and the notes of the same minute together instead of five unrelated pages.
1. cluster candidates of one lecture by time, single linkage with gap <= ``cluster_gap_s`` (a notes candidate takes the time of its
   ``covered_spans``; a notes candidate that was never aligned cannot be placed and is **reported, not dropped silently**);
2. score = ``max r + lam (distinct kinds - 1) + mu [an aligned notes section agrees]`` for a relevance ``r`` in [0, 1] (the reranker's scale; fused rank scores must be
   normalised first: a bonus of 0.10 on a score of 0.03 would outrank relevance), the bonus capped so that agreement reorders close
   scores but never outranks relevance;
3. expand the top ``max_moments`` to ``[t0 - pad, t1 + pad]`` (<= ``max_span_s``, centred on the strongest candidate) and collect the units of
   the store that overlap it: the transcript windows in order, up to ``max_frames`` keyframes nearest the cluster, the notes section;
4. a moment that overlaps a better one, or lies within ``dedupe_gap_s`` of a better one from a *different* cluster, is dropped and reported; a cluster longer than
   ``max_span_s`` is first split into several moments around its best-scoring candidates (overlapping retrieved windows chain into long clusters).
Every moment records the kinds it delivered, the links its claim rests on and its completeness against the required kinds of the question.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import Kind, Moment, Unit, moment_id

TIMED_KINDS = (Kind.TRANSCRIPT_WINDOW, Kind.KEYFRAME)


def build_links(windows: Sequence[Unit], keyframes: Sequence[Unit], notes: Sequence[Unit], near_s: float = 5.0) -> None:
    """Fill ``links`` and ``link_confidence`` in place.  Windows must already carry their notes link (``align.apply_alignment``)."""
    frames = sorted(keyframes, key=lambda u: u.start_timestamp)
    starts = [f.start_timestamp for f in frames]
    for w in windows:
        lo = bisect.bisect_left(starts, w.start_timestamp - near_s)
        hi = bisect.bisect_right(starts, w.end_timestamp + near_s)
        ids = [f.item_id for f in frames[lo:hi]]
        if ids:
            w.links["keyframes"] = ids
        else:
            w.links.pop("keyframes", None)
    by_window = sorted(windows, key=lambda u: u.start_timestamp)
    for f in frames:
        inside = [w for w in by_window if w.start_timestamp - near_s <= f.start_timestamp <= w.end_timestamp + near_s]
        f.links.pop("windows", None)
        f.links.pop("notes_section", None)
        f.link_confidence.clear()
        if not inside:
            continue
        # the window whose span holds the frame (closest start wins an overlap)
        best = min(inside, key=lambda w: (not (w.start_timestamp <= f.start_timestamp <= w.end_timestamp), abs(w.start_timestamp - f.start_timestamp)))
        f.links["windows"] = [best.item_id]
        target = (best.links.get("notes_section") or [None])[0]
        if target:
            f.links["notes_section"] = [target]
            f.link_confidence[target] = best.link_confidence.get(target, 0.0)


class UnitStore:
    """In-memory view of the units of a corpus with the time lookups assembly needs (the serving side answers the same questions with a Qdrant scroll)."""

    def __init__(self, units: Iterable[Unit]):
        self.by_id: Dict[str, Unit] = {}
        self._timed: Dict[Tuple[str, Kind], List[Unit]] = {}
        self._notes: Dict[str, List[Unit]] = {}
        self.duration: Dict[str, float] = {}
        for u in units:
            self.by_id[u.item_id] = u
            if u.kind in TIMED_KINDS:
                self._timed.setdefault((u.lecture_id, u.kind), []).append(u)
                self.duration[u.lecture_id] = max(self.duration.get(u.lecture_id, 0.0), u.end_timestamp or 0.0)
            elif u.kind == Kind.NOTES_SECTION:
                self._notes.setdefault(u.lecture_id, []).append(u)
        for lst in self._timed.values():
            lst.sort(key=lambda x: (x.start_timestamp, x.item_id))

    def overlapping(self, lecture_id: str, kind: Kind, t0: float, t1: float) -> List[Unit]:
        return [u for u in self._timed.get((lecture_id, kind), []) if u.start_timestamp < t1 and (u.end_timestamp or u.start_timestamp) > t0]

    def notes_covering(self, lecture_id: str, t0: float, t1: float) -> Optional[Unit]:
        best, best_overlap = None, 0.0
        for n in self._notes.get(lecture_id, []):
            ov = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in n.covered_spans)
            if ov > best_overlap:
                best, best_overlap = n, ov
        return best


@dataclass
class AssembleConfig:
    cluster_gap_s: float = 15.0
    pad_s: float = 5.0
    max_span_s: float = 90.0
    max_moments: int = 3
    max_frames: int = 3
    dedupe_gap_s: float = 30.0
    lam: float = 0.05
    mu: float = 0.05
    bonus_cap: float = 0.10
    min_overlap_s: float = 0.0       # a window or frame that overlaps the moment by less than this is a neighbour, not part of it (0: any overlap, the original behaviour)
    broad_notes_seed: bool = False      # False: a notes section that covers more lecture time than one moment (max_span_s) cannot say WHERE in that time it is relevant, so it does not FOUND a moment (a moment centred
                                        # on the middle of a 300-750 s span claims a location nothing supports); it stays context for the moments inside its span, and the retriever can deliver it standalone


@dataclass
class Assembly:
    moments: List[Moment]
    evidence: Dict[str, List[Unit]]                 # moment id -> units in delivery order (notes, windows, frames)
    dropped: List[Dict[str, Any]] = field(default_factory=list)
    unplaced: List[Dict[str, Any]] = field(default_factory=list)


def _interval(u: Unit, span: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    if span is not None:
        return span
    return (u.start_timestamp, u.end_timestamp if u.end_timestamp is not None else u.start_timestamp)


def required_completeness(delivered: Iterable[str], required: Sequence[str]) -> Optional[float]:
    """|delivered & required| / |required| (the kinds of one moment against the labelled requirement of the question)."""
    req = set(required)
    return None if not req else len(set(delivered) & req) / len(req)


def assemble(candidates: Sequence[Tuple[Unit, float]], store: UnitStore, cfg: AssembleConfig = AssembleConfig(), required_kinds: Sequence[str] = ()) -> Assembly:
    placed: List[Tuple[str, float, float, Unit, float]] = []      # (lecture, t0, t1, unit, score)
    unplaced: List[Dict[str, Any]] = []
    for u, score in candidates:
        if u.kind in TIMED_KINDS:
            a, b = _interval(u)
            placed.append((u.lecture_id, a, b, u, float(score)))
        elif u.kind == Kind.NOTES_SECTION and u.covered_spans:
            total = sum(max(0.0, b - a) for a, b in u.covered_spans)
            if total > cfg.max_span_s and not cfg.broad_notes_seed:
                unplaced.append({"item_id": u.item_id, "kind": u.kind.value, "reason": f"covers {total:.0f} s: too broad to found a moment (context or standalone notes only)"})
                continue
            for span in u.covered_spans:
                placed.append((u.lecture_id, span[0], span[1], u, float(score)))
        else:
            unplaced.append({"item_id": u.item_id, "kind": u.kind.value, "reason": "no time span (not aligned)" if u.kind == Kind.NOTES_SECTION else "not a lecture unit"})

    clusters: List[List[Tuple[str, float, float, Unit, float]]] = []
    for lecture in sorted({p[0] for p in placed}):
        rows = sorted((p for p in placed if p[0] == lecture), key=lambda p: (p[1], p[2]))
        current: List[Tuple[str, float, float, Unit, float]] = []
        end = -1e18
        for row in rows:
            if current and row[1] - end > cfg.cluster_gap_s:
                clusters.append(current)
                current = []
            current.append(row)
            end = max(end, row[2]) if current[:-1] else row[2]
        if current:
            clusters.append(current)

    # Retrieved windows overlap in time, so single linkage chains neighbours into long clusters.  A cluster longer than one moment is split greedily into
    # segments of at most ``max_span_s``, each built around the best remaining candidate, so the strongest evidence is never lost to a cap centred on a weaker one.
    segments: List[Tuple[int, List[Tuple[str, float, float, Unit, float]]]] = []
    half = max(1.0, (cfg.max_span_s - 2 * cfg.pad_s) / 2.0)
    for ci, cl in enumerate(clusters):
        if max(p[2] for p in cl) - min(p[1] for p in cl) + 2 * cfg.pad_s <= cfg.max_span_s:
            segments.append((ci, cl))
            continue
        remaining = list(range(len(cl)))
        while remaining:
            best_i = max(remaining, key=lambda i: (cl[i][4], -cl[i][1]))
            centre = (cl[best_i][1] + cl[best_i][2]) / 2.0
            take = [i for i in remaining if abs((cl[i][1] + cl[i][2]) / 2.0 - centre) <= half]
            segments.append((ci, [cl[i] for i in take]))
            remaining = [i for i in remaining if i not in set(take)]

    scored = []
    for ci, cl in segments:
        units = {p[3].item_id: p[3] for p in cl}
        best = max(cl, key=lambda p: p[4])
        kinds = {u.kind for u in units.values()}
        notes_ids = {u.item_id for u in units.values() if u.kind == Kind.NOTES_SECTION}
        linked = {t for u in units.values() if u.kind in TIMED_KINDS for t in u.links.get("notes_section", [])}
        agrees = bool(notes_ids & linked) or (bool(notes_ids) and any(u.kind in TIMED_KINDS for u in units.values()))
        bonus = min(cfg.bonus_cap, cfg.lam * (len(kinds) - 1) + (cfg.mu if agrees else 0.0))
        scored.append((best[4] + bonus, cl, best, agrees, ci))
    scored.sort(key=lambda s: (-s[0], s[1][0][0], s[1][0][1]))

    moments: List[Moment] = []
    moment_cluster: List[int] = []
    evidence: Dict[str, List[Unit]] = {}
    dropped: List[Dict[str, Any]] = []
    for score, cl, best, agrees, ci in scored:
        lecture = cl[0][0]
        t0, t1 = min(p[1] for p in cl), max(p[2] for p in cl)
        a, b = max(0.0, t0 - cfg.pad_s), min(store.duration.get(lecture, t1 + cfg.pad_s), t1 + cfg.pad_s)
        if b - a > cfg.max_span_s:                       # centre the capped span on the strongest candidate
            centre = (best[1] + best[2]) / 2.0
            a = max(0.0, min(centre - cfg.max_span_s / 2.0, b - cfg.max_span_s))
            b = a + cfg.max_span_s
        overlapping = any(m.lecture_id == lecture and a < m.t1 and b > m.t0 for m in moments)
        near = any(m.lecture_id == lecture and mc != ci and (a - cfg.dedupe_gap_s < m.t1 and b + cfg.dedupe_gap_s > m.t0) for m, mc in zip(moments, moment_cluster))
        if overlapping or near:                          # the 30 s rule is for separate clusters; slices of one long cluster only must not overlap
            dropped.append({"moment": moment_id(lecture, a, b), "score": round(score, 4), "reason": "overlaps a better moment" if overlapping else "within dedupe gap of a better moment"})
            continue
        if len(moments) >= cfg.max_moments:
            dropped.append({"moment": moment_id(lecture, a, b), "score": round(score, 4), "reason": "beyond max_moments"})
            continue
        ov = lambda u: min(u.end_timestamp or u.start_timestamp, b) - max(u.start_timestamp, a)
        windows = [w for w in store.overlapping(lecture, Kind.TRANSCRIPT_WINDOW, a, b) if ov(w) >= cfg.min_overlap_s]
        mid = (t0 + t1) / 2.0
        frames = sorted((f for f in store.overlapping(lecture, Kind.KEYFRAME, a, b) if ov(f) >= cfg.min_overlap_s), key=lambda f: abs(f.start_timestamp - mid))[: cfg.max_frames]
        frames.sort(key=lambda f: f.start_timestamp)
        chosen_notes = {p[3].item_id: p[3] for p in cl if p[3].kind == Kind.NOTES_SECTION}
        notes = list(chosen_notes.values()) or ([n] if (n := store.notes_covering(lecture, a, b)) else [])
        units = notes[:1] + windows + frames
        mom = Moment(moment_id=moment_id(lecture, a, b), lecture_id=lecture, t0=a, t1=b, score=round(score, 4), units=[u.item_id for u in units],
                     kinds=sorted({u.kind.value for u in units}), notes_section=notes[0].item_id if notes else None, seed_kinds=sorted({p[3].kind.value for p in cl}))
        for u in windows + frames:
            for target in u.links.get("notes_section", [])[:1]:
                mom.links_used.append({"from": u.item_id, "to": target, "confidence": u.link_confidence.get(target)})
        mom.completeness = required_completeness(mom.kinds, required_kinds)
        moments.append(mom)
        moment_cluster.append(ci)
        evidence[mom.moment_id] = units
    return Assembly(moments, evidence, dropped, unplaced)
