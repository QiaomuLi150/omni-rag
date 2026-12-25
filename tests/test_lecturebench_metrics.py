"""Retrieval, localization, completeness and the modality-ablation comparison on small constructed rankings."""

import pytest

from bench.lecturebench import labels as lb
from bench.lecturebench import metrics as mt

M = lb.GoldMoment


def H(uid, kind, t0, t1, lec="L1", **kw):
    return mt.Hit(uid, kind, lec, t0, t1, **kw)


def question(qid="q", klass="X", gold=(M("L1", 100, 130),), required=("transcript_window", "keyframe"), lec="L1", **kw):
    base = dict(qid=qid, klass=klass, question="?", lecture_ids=[lec], gold_answer="a", gold_moments=list(gold), required_kinds=list(required), annotator="a", blind_to_system=True,
                transcript_sufficient=False, necessary_modalities=["board_image"], origin="naturalistic", source="a learner's prompt", written_before_modality_inspection=True)
    base.update(kw)
    return lb.Question(**base)


def multimodal(qid, **kw):
    """A constructed question that two independent reviewers found to need the transcript and the board together."""
    j = {"T": False, "N": False, "V": False, "TN": False, "TV": True, "NV": False, "TNV": True}
    return question(qid, origin="constructed", source="designed", written_before_modality_inspection=None, annotator="author", necessity={"r1": dict(j), "r2": dict(j)}, **kw)


def test_overlap_iou_and_matching_rules():
    assert mt.overlap_s(0, 10, 5, 20) == 5 and mt.overlap_s(0, 10, 10, 20) == 0
    assert mt.iou(0, 10, 5, 15) == pytest.approx(5 / 15)
    gold = [M("L1", 100, 130), M("L2", 50, 80)]
    assert mt.matched_gold(H("a", "transcript_window", 120, 150), gold) == [0]
    assert mt.matched_gold(H("a", "transcript_window", 120, 150, lec="L2"), gold) == [], "same time, wrong lecture"
    assert mt.matched_gold(H("a", "transcript_window", 129.5, 160), gold) == [], "half a second of overlap is not a match"
    notes = H("n", "notes_section", None, None, covered_spans=[(0, 40), (110, 125)])
    assert mt.matched_gold(notes, gold) == [0], "a notes hit matches through its covered spans"
    assert mt.matched_gold(H("a", "transcript_window", 0, 1000), [M("L1", 10, 12)]) == [0], "a gold moment shorter than the overlap requirement still matches when covered"


def test_retrieval_metrics_hit_recall_and_mrr():
    gold = [M("L1", 100, 130), M("L1", 500, 530)]
    ranked = [H("a", "transcript_window", 0, 30), H("b", "keyframe", 110, 120), H("c", "transcript_window", 700, 730), H("d", "transcript_window", 505, 520)]
    r = mt.retrieval_metrics(ranked, gold)
    assert r["hit@1"] is False and r["hit@3"] is True and r["first_relevant_rank"] == 2 and r["mrr"] == 0.5
    assert r["moment_recall@3"] == 0.5 and r["moment_recall@5"] == 1.0
    assert mt.retrieval_metrics([], gold)["mrr"] == 0.0 and mt.retrieval_metrics(ranked, [])["moment_recall@5"] is None


def test_temporal_localization_uses_the_best_relevant_hit_and_ignores_timeless_ones():
    gold = [M("L1", 100, 130)]
    good = mt.temporal_localization([H("a", "transcript_window", 95, 125)], gold)
    assert good["localized"] and good["start_error_s"] == 5 and good["start_within_10s"] and good["iou"] == pytest.approx(25 / 35)
    far = mt.temporal_localization([H("a", "transcript_window", 60, 110)], gold)
    assert far["localized"] and not far["start_within_30s"] and far["start_within_60s"]
    assert not mt.temporal_localization([H("n", "notes_section", None, None, covered_spans=[(100, 130)])], gold)["localized"]
    assert not mt.temporal_localization([H("a", "transcript_window", 900, 930)], gold)["localized"]
    assert mt.temporal_localization([H("x", "transcript_window", 0, 10), H("a", "transcript_window", 100, 130)], gold, top=2)["iou"] == 1.0


def test_completeness_and_question_scoring_with_unanswerable_excluded():
    assert mt.evidence_completeness(["transcript_window"], ["transcript_window", "keyframe"]) == 0.5
    assert mt.evidence_completeness([], []) is None
    q = question()
    r = mt.score_question(q, "full", [H("a", "transcript_window", 100, 130)], delivered_kinds=["transcript_window", "keyframe"], correct=True)
    assert r.complete and r.completeness == 1.0 and r.retrieval["hit@1"] and r.localization["localized"] and r.correct
    partial = mt.score_question(q, "B1", [H("a", "transcript_window", 100, 130)], delivered_kinds=["transcript_window"])
    assert partial.completeness == 0.5 and partial.complete is False
    u = mt.score_question(question("u", "U", gold=(), required=(), transcript_sufficient=None, necessary_modalities=[], answerable=False), "full", [])
    assert not u.retrieval
    agg = mt.aggregate([r, partial, u], by="klass")
    assert agg["X"]["n"] == 2 and agg["U"]["n"] == 1 and agg["X"]["n_scored"] == 2 and agg["X"]["completeness"] == 0.75 and agg["X"]["all_required_kinds_delivered"] == 0.5
    assert agg["U"]["hit@1"] is None
    assert set(mt.aggregate([r, partial], by="arm")) == {"full", "B1"}


def test_restrict_gives_each_baseline_its_own_view():
    ranked = [H("a", "transcript_window", 0, 1), H("b", "keyframe", 0, 1), H("c", "notes_section", None, None)]
    assert [h.unit_id for h in mt.restrict(ranked, mt.UNIMODAL_ARMS["B1_transcript"])] == ["a"]
    assert [h.unit_id for h in mt.restrict(ranked, mt.UNIMODAL_ARMS["B4_visual"])] == ["b"]
    assert [h.unit_id for h in mt.restrict(ranked, mt.UNIMODAL_ARMS["B3_transcript_notes"])] == ["a", "c"]


def H2(uid, kind, t0, t1, lec="L1"):
    return mt.Hit(uid, kind, lec, t0, t1)


def test_ten_near_identical_frames_are_one_moment_and_precision_is_counted_over_moments():
    gold = [M("L1", 100, 130), M("L1", 600, 630)]
    frames = [H2(f"f{i}", "keyframe", 100 + 2 * i, 102 + 2 * i) for i in range(10)]            # ten frames from the same 20 seconds of the right minute
    assert [m.first_rank for m in mt.distinct_moments(frames)] == [1] and len(mt.distinct_moments(frames)[0].unit_ids) == 10
    r = mt.moment_metrics(frames, gold)
    assert r["n_moments"] == 1 and r["precision@5"] == 1.0 and r["recall@5"] == 0.5 and r["duplicate_rate@10"] == pytest.approx(0.9)
    flat = mt.retrieval_metrics(frames, gold)
    assert flat["hit@10"] and flat["moment_recall@10"] == 0.5, "the unit-level view is a secondary one"
    unit_precision_at_10 = sum(1 for h in frames if mt.matched_gold(h, gold)) / 10
    assert unit_precision_at_10 == 1.0 and r["recall@5"] < unit_precision_at_10, "frame-level precision@10 would call this perfect; the moment view shows one of two gold moments found"


def test_distinct_moments_split_far_hits_cap_long_chains_and_keep_lectures_and_notes_apart():
    far = [H2("a", "keyframe", 100, 105), H2("b", "keyframe", 130, 135), H2("c", "keyframe", 103, 108)]
    ms = mt.distinct_moments(far)
    assert [m.unit_ids for m in ms] == [["a", "c"], ["b"]] and ms[0].first_rank == 1 and ms[1].first_rank == 2
    chain = [H2(f"w{i}", "transcript_window", i * 30.0, i * 30.0 + 36.0) for i in range(8)]       # overlapping windows would chain into one four-minute cluster
    assert all(max(e for _, e in m.spans) - min(s for s, _ in m.spans) <= mt.MAX_MOMENT_S + 40 for m in mt.distinct_moments(chain)) and len(mt.distinct_moments(chain)) >= 3
    other = [H2("a", "keyframe", 100, 105), H2("b", "keyframe", 101, 106, lec="L2")]
    assert len(mt.distinct_moments(other)) == 2, "the same time in another lecture is another moment"
    notes = mt.Hit("n", "notes_section", "L1", None, None, covered_spans=[(95, 140), (800, 900)])
    joined = mt.distinct_moments([H2("a", "keyframe", 100, 105), notes])
    assert len(joined) == 1 and joined[0].kinds == ["keyframe", "notes_section"] and joined[0].spans == [(100, 105)], "a notes section joins the moment it covers and adds no span"
    alone = mt.distinct_moments([notes])
    assert len(alone) == 1 and alone[0].timeless and alone[0].spans == [(95, 140), (800, 900)]
    assert mt.distinct_moments([mt.Hit("x", "keyframe", "L1", None, None)]) == []


def test_moment_precision_recall_and_temporal_iou_on_a_mixed_ranking():
    gold = [M("L1", 100, 130), M("L1", 500, 530)]
    ranked = [H2("a", "transcript_window", 0, 30), H2("b", "keyframe", 110, 120), H2("b2", "keyframe", 112, 122), H2("c", "transcript_window", 700, 730), H2("d", "transcript_window", 505, 520)]
    r = mt.moment_metrics(ranked, gold)
    assert r["n_moments"] == 4 and r["precision@1"] == 0.0 and r["precision@3"] == pytest.approx(1 / 3) and r["precision@5"] == pytest.approx(2 / 4)
    assert r["recall@3"] == 0.5 and r["recall@5"] == 1.0 and r["hit@1"] is False and r["hit@3"] is True
    assert r["duplicate_rate@10"] == pytest.approx(1 / 5)
    top3 = mt.distinct_moments(ranked)[:3]
    assert mt.set_iou(top3, gold) == pytest.approx(12 / 120), "the top three moments cover 72 s, the gold 60 s, and 12 s are shared"
    assert mt.set_iou(mt.distinct_moments([H2("g", "keyframe", 100, 130)]), gold[:1]) == 1.0 and mt.set_iou([], gold) == 0.0 and mt.set_iou([], []) is None
    empty = mt.moment_metrics([], gold)
    assert empty["n_moments"] == 0 and empty["precision@3"] == 0.0 and empty["recall@3"] == 0.0 and empty["duplicate_rate@10"] is None
    r2 = mt.score_question(question(), "full", [H2("a", "keyframe", 100, 130)], ["keyframe"])
    agg = mt.aggregate([r2], by="arm")["full"]
    assert agg["moments_precision@3"] == 1.0 and agg["moments_recall@3"] == 1.0 and agg["moments_duplicate_rate@10"] == 0.0 and agg["moments_set_iou@3"] == 1.0


def arms_for(qids, outcomes):
    """Outcome tables; callers spread each pattern over every lecture cluster (a pattern aligned with the clusters would make the cluster bootstrap see only some of it)."""
    return {name: {q: bool(f(i)) for i, q in enumerate(qids)} for name, f in outcomes.items()}


def test_the_primary_comparison_is_against_each_fixed_baseline_on_the_multimodal_necessary_stratum():
    qids = [f"m{i:02d}" for i in range(40)] + [f"n{i:02d}" for i in range(40)]
    strata = {q: ("multimodal_necessary" if q.startswith("m") else "naturalistic") for q in qids}
    lectures = {q: f"L{(i // 4) % 4}" for i, q in enumerate(qids)}
    classes = {q: ("X" if i % 2 == 0 else "V") for i, q in enumerate(qids)}
    # on multimodal-necessary questions each fixed baseline gets about a quarter right and the full arm everything; on naturalistic ones all arms are equally good
    out = {"full": lambda i: True if i < 40 else i % 5 != 0, "B0_lexical": lambda i: (i % 4 == 0) if i < 40 else i % 5 != 0, "B1_transcript": lambda i: (i % 4 == 0) if i < 40 else i % 5 != 0, "B2_notes": lambda i: (i % 4 == 1) if i < 40 else i % 5 != 0,
           "B3_transcript_notes": lambda i: (i % 4 in (0, 1)) if i < 40 else i % 5 != 0, "B4_visual": lambda i: (i % 4 == 2) if i < 40 else i % 5 != 0,
           "B5_unaligned": lambda i: (i % 4 != 3) if i < 40 else i % 5 != 0}
    rep = mt.ablation(arms_for(qids, out), lectures, classes=classes, strata=strata, n_boot=500)
    prim = rep["primary_multimodal_necessary"]
    assert prim["n"] == 40 and set(prim["vs_fixed"]) == set(mt.FIXED_BASELINES) and prim["beats_every_fixed_baseline"]
    assert all(v["holm_reject"] and v["ci95_lo"] > 0 for v in prim["vs_fixed"].values())
    assert rep["naturalistic"]["n"] == 40 and rep["naturalistic"]["non_inferior_to_every_fixed_baseline"] and rep["release_gate"]["passed"] and rep["release_gate"]["reads_oracle_best"] is False
    # the oracle-best baseline (a per-question router between the fixed baselines) is right on 3 of 4 multimodal questions here: reported as a diagnostic and never gating
    diag = rep["diagnostic_oracle_best"]["by_stratum"]["multimodal_necessary"]
    assert diag["acc_a"] == pytest.approx(0.75) and diag["diff"] == pytest.approx(0.25) and "diagnostic only" in rep["diagnostic_oracle_best"]["note"]
    assert rep["synchronization_vs_unaligned"]["gating"] is False and rep["synchronization_vs_unaligned"]["helps"] is True
    assert set(rep["primary_by_class"]) == {"X", "V"} and rep["primary_by_class"]["X"]["n"] == 20


def test_the_oracle_best_baseline_is_not_the_release_gate():
    qids = [f"m{i:02d}" for i in range(40)]
    strata = {q: "multimodal_necessary" for q in qids}
    lectures = {q: f"L{(i // 4) % 4}" for i, q in enumerate(qids)}
    # the full arm beats every fixed baseline (each right on half) but not their per-question union: the diagnostic shows no gain over the oracle, the gate still passes
    out = {"full": lambda i: True, "B0_lexical": lambda i: i % 2 == 0, "B1_transcript": lambda i: i % 2 == 0, "B2_notes": lambda i: i % 2 == 1, "B3_transcript_notes": lambda i: i % 2 == 0, "B4_visual": lambda i: i % 2 == 1}
    nat_ids = [f"n{i:02d}" for i in range(40)]
    allq = qids + nat_ids
    strata.update({q: "naturalistic" for q in nat_ids})
    lectures.update({q: f"L{(i // 4) % 4}" for i, q in enumerate(nat_ids)})
    arms = {n: {**{q: f(i) for i, q in enumerate(qids)}, **{q: True for q in nat_ids}} for n, f in out.items()}
    rep = mt.ablation(arms, lectures, strata=strata, n_boot=500)
    assert rep["release_gate"]["passed"] and rep["primary_multimodal_necessary"]["beats_every_fixed_baseline"]
    assert rep["diagnostic_oracle_best"]["by_stratum"]["multimodal_necessary"]["diff"] == 0.0, "no better than a router over the baselines: said so, but it does not fail the gate"


def test_the_gate_fails_when_a_fixed_baseline_ties_or_is_missing_or_the_naturalistic_stratum_regresses():
    qids = [f"m{i:02d}" for i in range(40)] + [f"n{i:02d}" for i in range(40)]
    strata = {q: ("multimodal_necessary" if q.startswith("m") else "naturalistic") for q in qids}
    lectures = {q: f"L{(i // 4) % 4}" for i, q in enumerate(qids)}
    good = {"full": lambda i: True, "B0_lexical": lambda i: i % 3 == 0, "B1_transcript": lambda i: i % 3 == 0, "B2_notes": lambda i: i % 3 == 1, "B3_transcript_notes": lambda i: i % 3 != 2, "B4_visual": lambda i: i % 3 == 2}
    base = arms_for(qids, good)
    assert mt.ablation(base, lectures, strata=strata, n_boot=300)["release_gate"]["passed"]
    tie = dict(base)
    tie["B3_transcript_notes"] = {q: True for q in qids}                                # a fixed baseline as good as the full arm: not beaten
    r = mt.ablation(tie, lectures, strata=strata, n_boot=300)
    assert not r["primary_multimodal_necessary"]["beats_every_fixed_baseline"] and not r["release_gate"]["passed"]
    missing = {k: v for k, v in base.items() if k != "B2_notes"}
    r = mt.ablation(missing, lectures, strata=strata, n_boot=300)
    assert r["missing_fixed_baselines"] == ["B2_notes"] and not r["release_gate"]["passed"], "a missing fixed baseline cannot be skipped"
    worse = dict(base)
    worse["full"] = {q: (True if q.startswith("m") else (int(q[1:]) % 2 == 0)) for q in qids}      # right on every multimodal question, half the naturalistic ones; baselines are right on all of them
    worse["B1_transcript"] = {q: (int(q[1:]) % 3 == 0 if q.startswith("m") else True) for q in qids}
    r = mt.ablation(worse, lectures, strata=strata, n_boot=300)
    assert r["primary_multimodal_necessary"]["beats_every_fixed_baseline"] and not r["naturalistic"]["non_inferior_to_every_fixed_baseline"] and not r["release_gate"]["passed"]
    unstratified = mt.ablation(base, lectures, n_boot=300)
    assert unstratified["stratified"] is False and "unstratified" in unstratified and not unstratified["release_gate"]["passed"], "no strata, no gate"
    with pytest.raises(ValueError):
        mt.ablation({"full": base["full"]}, lectures)


def test_guard_counts_only_independently_verified_multimodal_questions():
    nat = [question(f"s{i}", "S", required_kinds=("transcript_window",), transcript_sufficient=True, necessary_modalities=[]) for i in range(9)]
    claimed = [question(f"v{i}", "V", required=("keyframe",), origin="constructed", source="designed", written_before_modality_inspection=None) for i in range(5)]    # an author's claim, no reviewers
    g = mt.guard_against_transcript_search(nat + claimed, min_multimodal=3)
    assert g["answerable"] == 14 and g["multimodal_necessary"] == 0 and g["constructed_unverified"] == 5 and not g["ok"], "an author's own claim that the board is needed is not evidence"
    verified = [multimodal(f"m{i}") for i in range(3)]
    g = mt.guard_against_transcript_search(nat + verified, min_multimodal=3)
    assert g["ok"] and g["multimodal_necessary"] == 3 and g["strata"]["naturalistic"] == 9


def test_sample_size_helpers_say_what_forty_questions_can_and_cannot_confirm():
    assert mt.required_pairs(0.2, 0.4) < mt.required_pairs(0.1, 0.4) < mt.required_pairs(0.05, 0.4)
    assert mt.required_pairs(0.05, 0.3) > 300, "a margin of 0.05 needs hundreds of questions even before lecture clustering"
    d40 = mt.detectable_difference(40, 0.4)
    assert d40 is not None and 0.25 < d40 < 0.5 and mt.detectable_difference(400, 0.4) < d40
    assert mt.required_pairs(d40, 0.4) <= 41
    assert mt.detectable_difference(5, 0.4) is None
    with pytest.raises(ValueError):
        mt.required_pairs(0.5, 0.3)
