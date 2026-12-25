"""Retrieval, temporal-localization and evidence-completeness metrics, and the modality-ablation comparison (SDD 13.3, 13.4).

These are the primary criteria of the lecture application, written so they can be unit-tested now and run on a staging collection later:

* **Recall@K / Precision@K over distinct lecture moments** (``moment_metrics``): ranked hits are collapsed into distinct moments (hits of one lecture within
  ``DISTINCT_GAP_S`` of each other are one moment, a timeless notes hit joins the moment it covers), so ten near-identical board frames from one minute count once.  A moment is
  *relevant* when it overlaps a gold moment (same lecture, at least ``min_overlap_s`` seconds in common).  Recall@K is the share of gold moments covered by the top K moments.
  The frame- or unit-level numbers (``retrieval_metrics``) stay as a secondary view: they are inflated by duplicates and must never be the only retrieval metric;
* **duplicate rate**: the share of the top ten hits that repeat a moment already represented higher up; **temporal IoU**: of the first moment and of the top three moments
  (union) against the gold moments (``set_iou``);
* **hit@K / MRR** over the unit ranking, where a hit is *relevant* when it overlaps a gold moment of the question (same lecture, at least
  ``min_overlap_s`` seconds in common, or the gold notes section for a timeless notes hit);
* **moment recall@K**: the share of the question's gold moments covered by some hit in the top K (a temporal question has several);
* **temporal localization**: for the best relevant hit, the error of its start and end against the gold moment, the IoU, and whether the start is within
  10 / 30 / 60 s;
* **joint evidence completeness**: of the evidence kinds the question *requires* (labels, ``labels.REQUIRED_ANY_OF``), the share the delivered moment actually
  contains, and the share of questions whose moment delivered all of them;
* **modality ablation** (``ablation``): the same questions answered from restricted evidence (transcript only, notes only, visual only, transcript + notes, unaligned
  multimodal) against the full system, paired by question and bootstrapped over lectures (``bench/paired_stats.paired_diff``), with Holm correction.  The strata of
  ``labels.stratum`` never mix.  **Primary release gate**: on the *multimodal-necessary* stratum (constructed questions that two independent reviewers found to need
  more than one modality) the full system must beat **every fixed baseline** (B0 lexical BM25, B1 transcript, B2 notes, B3 transcript + notes, B4 visual) with a Holm-corrected lower
  bound above zero; on the *naturalistic* stratum it must not be worse than any fixed baseline by more than a margin (a regression guard).  The per-question
  **oracle-best baseline** (right whenever *any* baseline is) is a **diagnostic** of how much a router between baselines could gain; it is reported, never gating.
  Whether *synchronization* helps (full against the unaligned multimodal arm B5) is reported separately.

Nothing here calls a model or a server; it scores ranked lists and moments that something else produced.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import paired_stats  # noqa: E402
from bench.lecturebench.labels import STRATA as lb_STRATA, GoldMoment, Question, necessity_report as lb_necessity, stratum as lb_stratum  # noqa: E402

KS = (1, 3, 5, 10, 20)
MOMENT_KS = (1, 3, 5)
DISTINCT_GAP_S = 15.0           # hits closer than this on the lecture clock are one moment (the cluster gap of the moment assembly)
MAX_MOMENT_S = 90.0             # a time-based moment never grows past this (the assembly's cap)
DUPLICATE_WINDOW = 10           # the duplicate rate looks at this many top hits
FIXED_BASELINES = ("B0_lexical", "B1_transcript", "B2_notes", "B3_transcript_notes", "B4_visual")
SYNC_BASELINE = "B5_unaligned"
NON_INFERIORITY_MARGIN = 0.05
TOLERANCES = (10.0, 30.0, 60.0)
UNIMODAL_ARMS = {"B0_lexical": ("transcript_window", "notes_section"), "B1_transcript": ("transcript_window",), "B2_notes": ("notes_section",), "B4_visual": ("keyframe", "slide_page", "image_asset"),
                 "B3_transcript_notes": ("transcript_window", "notes_section")}


@dataclass
class Hit:
    """One retrieved unit: a time span on a lecture, or a timeless notes section (``t0`` and ``t1`` None; its covered spans decide relevance)."""

    unit_id: str
    kind: str
    lecture_id: str
    t0: Optional[float] = None
    t1: Optional[float] = None
    covered_spans: Sequence[Tuple[float, float]] = ()
    score: float = 0.0


def overlap_s(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = overlap_s(a0, a1, b0, b1)
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def _spans(hit: Hit) -> List[Tuple[float, float]]:
    if hit.t0 is not None and hit.t1 is not None:
        return [(hit.t0, hit.t1)]
    return [tuple(s) for s in hit.covered_spans]


def matched_gold(hit: Hit, gold: Sequence[GoldMoment], min_overlap_s: float = 1.0) -> List[int]:
    """Indexes of the gold moments this hit overlaps (a notes hit through its covered spans)."""
    out = []
    for i, g in enumerate(gold):
        if g.lecture_id != hit.lecture_id:
            continue
        if any(overlap_s(a, b, g.t0, g.t1) >= min(min_overlap_s, 0.5 * (g.t1 - g.t0)) for a, b in _spans(hit)):
            out.append(i)
    return out


@dataclass
class DistinctMoment:
    lecture_id: str
    spans: List[Tuple[float, float]]
    first_rank: int
    kinds: List[str] = field(default_factory=list)
    unit_ids: List[str] = field(default_factory=list)
    timeless: bool = False                    # opened by a notes hit: its spans are the section's covered spans, not one stretch

    def as_hit(self) -> Hit:
        return Hit(self.unit_ids[0], "moment", self.lecture_id, None, None, tuple(self.spans))


def _gap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return max(a[0], b[0]) - min(a[1], b[1])            # negative when they overlap


def distinct_moments(ranked: Sequence[Hit], gap_s: float = DISTINCT_GAP_S, max_s: float = MAX_MOMENT_S) -> List[DistinctMoment]:
    """Collapse a ranked list of hits into distinct moments, in rank order of each moment's best hit.

    A hit joins the highest-ranked earlier moment of its lecture that lies within ``gap_s`` of it (a time-based moment does not grow beyond ``max_s``); a timeless notes hit
    that joins a time-based moment adds its kind and id but no span (its covered spans can run for minutes).  Otherwise a hit opens a moment of its own (a notes hit with
    all its covered spans)."""
    moments: List[DistinctMoment] = []
    for rank, h in enumerate(ranked, start=1):
        spans = _spans(h)
        if not spans:
            continue
        timed = h.t0 is not None and h.t1 is not None
        home: Optional[DistinctMoment] = None
        near_spans: List[Tuple[float, float]] = []
        for m in moments:
            if m.lecture_id != h.lecture_id:
                continue
            near = [s for s in spans if any(_gap(s, ms) <= gap_s for ms in m.spans)]
            if not near:
                continue
            if timed and not m.timeless and max(e for _, e in m.spans + near) - min(b for b, _ in m.spans + near) > max_s:
                continue
            home, near_spans = m, near
            break
        if home is None:
            moments.append(DistinctMoment(h.lecture_id, list(spans), rank, [h.kind], [h.unit_id], timeless=not timed))
        else:
            for s in (near_spans if timed else []):
                if s not in home.spans:
                    home.spans.append(s)
            if h.kind not in home.kinds:
                home.kinds.append(h.kind)
            home.unit_ids.append(h.unit_id)
    return moments


def _union(spans: Sequence[Tuple[float, float]]) -> List[List[float]]:
    out: List[List[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def set_iou(moments: Sequence[DistinctMoment], gold: Sequence[GoldMoment]) -> Optional[float]:
    """Temporal IoU of the time the moments cover against the time the gold moments cover (per lecture, summed): placing evidence on the right stretch of the lecture."""
    if not gold:
        return None
    inter = union = 0.0
    for lec in {m.lecture_id for m in moments} | {g.lecture_id for g in gold}:
        a = _union([s for m in moments if m.lecture_id == lec for s in m.spans])
        b = _union([(g.t0, g.t1) for g in gold if g.lecture_id == lec])
        la, lb = sum(e - s for s, e in a), sum(e - s for s, e in b)
        i = sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)
        inter += i
        union += la + lb - i
    return inter / union if union else 0.0


def moment_metrics(ranked: Sequence[Hit], gold: Sequence[GoldMoment], ks: Sequence[int] = MOMENT_KS, min_overlap_s: float = 1.0) -> Dict[str, Any]:
    """Precision@K, Recall@K and hit@K over **distinct moments**, the duplicate rate of the top hits and the temporal IoU.

    Precision@K = relevant moments among the top K / the moments returned among them (at most K); Recall@K = gold moments covered by the top K moments / gold moments."""
    ms = distinct_moments(ranked)
    matches = [matched_gold(m.as_hit(), gold, min_overlap_s) for m in ms]
    out: Dict[str, Any] = {"n_moments": len(ms)}
    for k in ks:
        top = matches[:k]
        out[f"precision@{k}"] = (sum(1 for m in top if m) / len(top)) if top else 0.0
        out[f"recall@{k}"] = (len({i for m in top for i in m}) / len(gold)) if gold else None
        out[f"hit@{k}"] = any(top)
    head = list(ranked[:DUPLICATE_WINDOW])
    out["duplicate_rate@10"] = (1.0 - len(distinct_moments(head)) / len(head)) if head else None
    out["top1_moment_iou"] = set_iou(ms[:1], gold) if ms else 0.0
    out["set_iou@3"] = set_iou(ms[:3], gold) if ms else 0.0
    return out


def restrict(ranked: Sequence[Hit], kinds: Sequence[str]) -> List[Hit]:
    """The same ranking limited to some evidence kinds (a baseline's view of the evidence)."""
    return [h for h in ranked if h.kind in kinds]


def retrieval_metrics(ranked: Sequence[Hit], gold: Sequence[GoldMoment], ks: Sequence[int] = KS, min_overlap_s: float = 1.0) -> Dict[str, Any]:
    matches = [matched_gold(h, gold, min_overlap_s) for h in ranked]
    out: Dict[str, Any] = {}
    for k in ks:
        top = matches[:k]
        out[f"hit@{k}"] = any(top)
        covered = {i for m in top for i in m}
        out[f"moment_recall@{k}"] = len(covered) / len(gold) if gold else None
    first = next((r for r, m in enumerate(matches, start=1) if m), None)
    out["mrr"] = 1.0 / first if first else 0.0
    out["first_relevant_rank"] = first
    return out


def temporal_localization(ranked: Sequence[Hit], gold: Sequence[GoldMoment], top: int = 1, min_overlap_s: float = 1.0) -> Dict[str, Any]:
    """How well the top ``top`` hits *place* the answer in time: best IoU and start error over the relevant hits among them (None when none is relevant)."""
    best: Optional[Dict[str, Any]] = None
    for h in ranked[:top]:
        if h.t0 is None:
            continue                                           # a timeless notes hit cannot localise
        for i in matched_gold(h, gold, min_overlap_s):
            g = gold[i]
            cand = {"start_error_s": abs(h.t0 - g.t0), "end_error_s": abs(h.t1 - g.t1), "iou": iou(h.t0, h.t1, g.t0, g.t1)}
            if best is None or cand["iou"] > best["iou"]:
                best = cand
    if best is None:
        return {"localized": False, **{f"start_within_{int(t)}s": False for t in TOLERANCES}, "iou": 0.0, "start_error_s": None, "end_error_s": None}
    return {"localized": True, **{f"start_within_{int(t)}s": best["start_error_s"] <= t for t in TOLERANCES}, **best}


def evidence_completeness(delivered_kinds: Iterable[str], required: Sequence[str]) -> Optional[float]:
    req = set(required)
    return None if not req else len(set(delivered_kinds) & req) / len(req)


@dataclass
class QuestionResult:
    qid: str
    klass: str
    lecture_id: str
    arm: str
    retrieval: Dict[str, Any] = field(default_factory=dict)
    moments: Dict[str, Any] = field(default_factory=dict)       # distinct-moment precision / recall, duplicate rate, temporal IoU
    localization: Dict[str, Any] = field(default_factory=dict)
    completeness: Optional[float] = None
    complete: Optional[bool] = None
    correct: Optional[bool] = None            # answer correctness from the (reviewed) grader; separate from retrieval


def score_question(q: Question, arm: str, ranked: Sequence[Hit], delivered_kinds: Iterable[str] = (), correct: Optional[bool] = None) -> QuestionResult:
    """One question under one arm.  ``delivered_kinds``: the kinds in the moment(s) handed to the reader (empty for an arm with no moment)."""
    r = QuestionResult(q.qid, q.klass, q.lecture_ids[0], arm, correct=correct)
    if q.klass != "U":
        r.retrieval = retrieval_metrics(ranked, q.gold_moments)
        r.moments = moment_metrics(ranked, q.gold_moments)
        r.localization = temporal_localization(ranked, q.gold_moments)
        r.completeness = evidence_completeness(delivered_kinds, q.required_kinds)
        r.complete = None if r.completeness is None else r.completeness >= 1.0
    return r


def aggregate(results: Sequence[QuestionResult], by: str = "klass") -> Dict[str, Any]:
    """Means per group (class, lecture or arm); unanswerable questions are excluded from retrieval metrics (their metric is abstention, scored elsewhere)."""
    groups: Dict[str, List[QuestionResult]] = {}
    for r in results:
        groups.setdefault(str(getattr(r, by)), []).append(r)
    out: Dict[str, Any] = {}
    for name, rows in sorted(groups.items()):
        ret = [r for r in rows if r.retrieval]
        mean = lambda vals: round(sum(vals) / len(vals), 4) if vals else None
        out[name] = {"n": len(rows), "n_scored": len(ret), **{k: mean([float(r.retrieval[k]) for r in ret]) for k in ("hit@1", "hit@5", "hit@10", "moment_recall@10", "mrr")},
                     **{f"moments_{k}": mean([float(r.moments[k]) for r in ret if r.moments.get(k) is not None]) for k in ("precision@1", "precision@3", "precision@5", "recall@3", "recall@5",
                                                                                                                         "duplicate_rate@10", "top1_moment_iou", "set_iou@3")},
                     "localized": mean([float(r.localization["localized"]) for r in ret]), "start_within_30s": mean([float(r.localization["start_within_30s"]) for r in ret]),
                     "mean_iou_when_localized": mean([r.localization["iou"] for r in ret if r.localization["localized"]]),
                     "completeness": mean([r.completeness for r in ret if r.completeness is not None]), "all_required_kinds_delivered": mean([float(r.complete) for r in ret if r.complete is not None]),
                     "answer_correct": mean([float(r.correct) for r in rows if r.correct is not None])}
    return out


def _compare(arms: Mapping[str, Mapping[str, bool]], baselines: Mapping[str, Mapping[str, bool]], ids: Sequence[str], clusters: Mapping[str, str], full: str, n_boot: int, seed: int
             ) -> Dict[str, Any]:
    """The full arm against each baseline on ``ids``, paired, clustered by lecture, Holm-corrected over the baselines of this family."""
    out: Dict[str, Any] = {}
    pvals: Dict[str, float] = {}
    if not ids:
        return out
    b = {q: bool(arms[full][q]) for q in ids}
    for name, arm in baselines.items():
        d = paired_stats.paired_diff({q: bool(arm[q]) for q in ids}, b, {q: clusters[q] for q in ids}, n_boot=n_boot, seed=seed)
        out[name] = d
        pvals[name] = d["p_exact"]
    for name, h in paired_stats.holm(pvals).items():
        out[name]["holm_reject"] = h["reject"]
        out[name]["holm_adjusted_p"] = h["p_adjusted"]
    return out


def ablation(arms: Mapping[str, Mapping[str, bool]], clusters: Mapping[str, str], full: str = "full", classes: Optional[Mapping[str, str]] = None,
             strata: Optional[Mapping[str, str]] = None, fixed: Sequence[str] = FIXED_BASELINES, sync_baseline: str = SYNC_BASELINE, margin: float = NON_INFERIORITY_MARGIN,
             focus_classes: Sequence[str] = ("V", "X", "T"), n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """The full system against fixed baselines, by stratum (``labels.stratum``), paired by question and clustered by lecture.

    ``arms[name][qid]`` is a boolean outcome (hit@K, or answer correctness).  Three comparisons, never mixed:

    * **primary** (``multimodal_necessary`` stratum): the full arm against **each fixed baseline** in ``fixed``, Holm-corrected over those baselines; it passes when,
      against every one of them, the difference is positive, its lower confidence bound is above zero and the corrected test rejects (``beats_every_fixed_baseline``);
    * **regression guard** (``naturalistic`` stratum): the full arm must not be worse than any fixed baseline by more than ``margin`` (lower bound above ``-margin``);
    * **synchronization** (reported, not gating): the full arm against the unaligned multimodal arm on the multimodal-necessary stratum.

    The per-question **oracle-best** baseline (correct when *any* fixed baseline is) is a **diagnostic** of what routing between baselines could gain, in
    ``diagnostic_oracle_best``; no gate reads it.  Without ``strata`` every question is one unstratified family (flagged) and no gate can pass."""
    baselines = {n: v for n, v in arms.items() if n in fixed}
    others = [n for n in arms if n != full and n not in fixed and n != sync_baseline]
    if not baselines:
        raise ValueError("no fixed baseline arms")
    qids = sorted(set(arms[full]).intersection(*[set(v) for v in arms.values() if v is not arms[full]]))
    stratified = strata is not None
    group = {q: (strata.get(q, "unassigned") if stratified else "unstratified") for q in qids}
    ids = lambda name: [q for q in qids if group[q] == name]
    oracle = {q: any(v[q] for v in baselines.values()) for q in qids}
    result: Dict[str, Any] = {"questions": len(qids), "stratified": stratified, "fixed_baselines": sorted(baselines), "missing_fixed_baselines": sorted(set(fixed) - set(baselines)),
                              "ignored_arms": others, "margin": margin}
    primary_ids = ids("multimodal_necessary") if stratified else []
    nat_ids = ids("naturalistic") if stratified else []
    primary = _compare(arms, baselines, primary_ids, clusters, full, n_boot, seed)
    result["primary_multimodal_necessary"] = {"n": len(primary_ids), "vs_fixed": primary,
                                              "beats_every_fixed_baseline": bool(primary) and not result["missing_fixed_baselines"] and all(v["diff"] > 0 and v["ci95_lo"] > 0 and v["holm_reject"] for v in primary.values())}
    nat = _compare(arms, baselines, nat_ids, clusters, full, n_boot, seed)
    result["naturalistic"] = {"n": len(nat_ids), "vs_fixed": nat, "margin": margin,
                              "non_inferior_to_every_fixed_baseline": bool(nat) and not result["missing_fixed_baselines"] and all(v["ci95_lo"] > -margin for v in nat.values())}
    if classes and primary_ids:
        by_class = {}
        for c in focus_classes:
            sub = [q for q in primary_ids if classes.get(q) == c]
            if sub:
                by_class[c] = {"n": len(sub), "vs_fixed": _compare(arms, baselines, sub, clusters, full, n_boot, seed)}
        result["primary_by_class"] = by_class
    sync = None
    if sync_baseline in arms and primary_ids:
        sync = _compare(arms, {sync_baseline: arms[sync_baseline]}, primary_ids, clusters, full, n_boot, seed)[sync_baseline]
    result["synchronization_vs_unaligned"] = {"n": len(primary_ids), "result": sync, "helps": bool(sync and sync["diff"] > 0 and sync["ci95_lo"] > 0), "gating": False}
    diag = {}
    for name, sub in (("multimodal_necessary", primary_ids), ("naturalistic", nat_ids), ("all", qids)):
        if sub:
            diag[name] = _compare(arms, {"oracle_best_of_fixed_baselines": oracle}, sub, clusters, full, n_boot, seed)["oracle_best_of_fixed_baselines"]
    result["diagnostic_oracle_best"] = {"note": "correct whenever any fixed baseline is: what a per-question router between baselines could reach; diagnostic only, not a release gate", "by_stratum": diag}
    if not stratified:
        result["unstratified"] = _compare(arms, baselines, qids, clusters, full, n_boot, seed)
    gate_primary = result["primary_multimodal_necessary"]["beats_every_fixed_baseline"]
    gate_nat = result["naturalistic"]["non_inferior_to_every_fixed_baseline"]
    result["release_gate"] = {"primary_beats_every_fixed_baseline": gate_primary, "naturalistic_non_inferior": gate_nat, "passed": bool(gate_primary and gate_nat and stratified),
                              "reads_oracle_best": False}
    return result


def guard_against_transcript_search(questions: Sequence[Question], min_multimodal: int = 40) -> Dict[str, Any]:
    """Is the question set able to show that the other modalities help?  Reports the strata (``labels.stratum``) and, for the naturalistic ones, the share that independent
    reviewers found to need more than the transcript.  ``ok`` needs enough *verified* multimodal-necessary questions: an author's own claim that a question needs the
    board is not evidence, and a set of questions answerable from speech cannot show anything about the board whatever the system does."""
    answerable = [q for q in questions if q.klass != "U"]
    strata = {name: sum(lb_stratum(q) == name for q in questions) for name in lb_STRATA}
    nat = [q for q in answerable if lb_stratum(q) == "naturalistic"]
    judged = [q for q in nat if (lambda r: r["reviewers"] >= 2 and not r["disputed"])(lb_necessity(q))]
    more = [q for q in judged if lb_necessity(q)["consensus"].get("T") is False]
    return {"answerable": len(answerable), "strata": strata, "multimodal_necessary": strata["multimodal_necessary"], "needed": min_multimodal,
            "naturalistic_judged": len(judged), "naturalistic_needing_more_than_transcript": len(more),
            "constructed_unverified": strata["constructed_unverified"], "unassigned": strata["unassigned"],
            "ok": strata["multimodal_necessary"] >= min_multimodal}


def required_pairs(difference: float, discordant_rate: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Questions needed to detect a paired difference in accuracy of ``difference`` when a share ``discordant_rate`` of questions are answered correctly by exactly one of the two
    arms (normal approximation of McNemar's test, independent questions).  It is **optimistic**: questions of one lecture are correlated and the bootstrap is clustered by lecture,
    so with few lectures the real requirement is larger.  Used to say what a sample can and cannot confirm, never to declare it sufficient."""
    from statistics import NormalDist

    if not 0 < difference < discordant_rate <= 1:
        raise ValueError("need 0 < difference < discordant_rate <= 1")
    za, zb = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    n = ((za * discordant_rate ** 0.5 + zb * (discordant_rate - difference ** 2) ** 0.5) / difference) ** 2
    return int(n) + 1


def detectable_difference(n: int, discordant_rate: float, alpha: float = 0.05, power: float = 0.8) -> Optional[float]:
    """The smallest paired difference ``n`` questions can detect (inverse of ``required_pairs``, by bisection); None if even a difference equal to the discordance is out of reach."""
    lo, hi = 1e-4, discordant_rate - 1e-6
    if required_pairs(hi, discordant_rate, alpha, power) > n:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if required_pairs(mid, discordant_rate, alpha, power) > n else (lo, mid)
    return round(hi, 3)
