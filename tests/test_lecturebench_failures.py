"""Failure classification of first-stage retrieval and the targeted reranking proposal it justifies."""

import pytest

from bench.lecturebench import failures as fl
from bench.lecturebench import labels as lb
from bench.lecturebench import metrics as mt

M = lb.GoldMoment


def H(uid, kind, t0, t1, lec="L1"):
    return mt.Hit(uid, kind, lec, t0, t1)


def Q(qid="q", required=("transcript_window", "keyframe"), gold=(M("L1", 100, 130),), klass="X"):
    return lb.Question(qid=qid, klass=klass, question="?", lecture_ids=["L1"], gold_answer="a", gold_moments=list(gold), required_kinds=list(required), annotator="a", blind_to_system=True,
                       origin="naturalistic", source="s", written_before_modality_inspection=True, transcript_sufficient=False, necessary_modalities=["board_image"])


def filler(n, start=1000.0):
    return [H(f"x{i}", "transcript_window", start + 100 * i, start + 100 * i + 30) for i in range(n)]


def test_each_category_is_assigned_from_the_ranking_and_the_delivered_kinds():
    ok = fl.classify(Q(), [H("a", "keyframe", 105, 120), H("b", "transcript_window", 100, 130)], ["keyframe", "transcript_window"])
    assert ok["category"] == "success" and ok["first_relevant_candidate_rank"] == 1 and ok["first_relevant_moment_rank"] == 1
    none = fl.classify(Q(), filler(60), ["transcript_window"])
    assert none["category"] == "recall_failure" and none["first_relevant_candidate_rank"] is None
    deep = filler(12) + [H("g", "transcript_window", 105, 125)] + filler(5, 5000)
    low = fl.classify(Q(), deep, ["transcript_window"])
    assert low["category"] == "ranking_failure" and low["first_relevant_candidate_rank"] == 13 and low["relevant_candidate_kinds"] == ["transcript_window"]
    beyond = fl.classify(Q(), filler(60) + [H("g", "transcript_window", 105, 125)], [])
    assert beyond["category"] == "recall_failure", "found only below the depth looked at: for the first stage that is a miss"
    comp = fl.classify(Q(), [H("g", "transcript_window", 105, 125), H("f", "keyframe", 110, 112)], ["transcript_window"])
    assert comp["category"] == "composition_failure" and comp["missing_kinds"] == ["keyframe"] and comp["kind_present_in_candidates"] == {"keyframe": True}
    never = fl.classify(Q(), [H("g", "transcript_window", 105, 125)] + filler(10), ["transcript_window"])
    assert never["category"] == "composition_failure" and never["kind_present_in_candidates"] == {"keyframe": False}


def test_a_relevant_frame_buried_among_duplicates_is_judged_at_the_moment_level():
    dup = [H(f"d{i}", "keyframe", 500 + i, 502 + i) for i in range(10)]                      # ten frames of one irrelevant minute: one moment
    r = fl.classify(Q(required=("keyframe",)), dup + [H("g", "keyframe", 110, 115)], ["keyframe"])
    assert r["first_relevant_candidate_rank"] == 11 and r["first_relevant_moment_rank"] == 2 and r["category"] == "success", "ten duplicates are one moment, so the right moment is second, not eleventh"


def test_analysis_counts_by_stratum_class_and_rank_bucket():
    rows = [fl.classify(Q("a"), [H("g", "keyframe", 105, 120), H("t", "transcript_window", 100, 130)], ["keyframe", "transcript_window"]), fl.classify(Q("b"), filler(60), []),
            fl.classify(Q("c"), filler(8) + [H("g", "transcript_window", 105, 125)], ["transcript_window"]), fl.classify(Q("d"), filler(25) + [H("g", "transcript_window", 105, 125)], []),
            fl.classify(Q("e"), [H("g", "transcript_window", 105, 125)], ["transcript_window"])]
    rep = fl.analyse(rows)
    assert rep["counts"]["all"] == {"success": 1, "recall_failure": 1, "ranking_failure": 2, "composition_failure": 1}
    assert rep["counts"]["stratum:naturalistic"]["ranking_failure"] == 2 and rep["counts"]["class:X"]["success"] == 1
    assert rep["ranking_failure_rank_of_first_relevant"] == {"6-10": 1, "11-20": 0, "21-30": 1, "31-50": 0}
    assert rep["composition_failures"] == {"required_kind_retrieved_but_not_delivered": 0, "required_kind_never_retrieved": 1}
    assert "cannot help" in rep["reading"]["recall_failure"]


def test_the_reranking_proposal_covers_only_ranking_failures_within_the_budget_shallowest_first():
    rows = [fl.classify(Q("t1", required=("transcript_window",)), filler(7) + [H("g", "transcript_window", 105, 125)], ["transcript_window"]),
            fl.classify(Q("v1", required=("keyframe",)), filler(15) + [H("f", "keyframe", 110, 115)], []),
            fl.classify(Q("t2", required=("transcript_window",)), filler(30) + [H("g", "transcript_window", 105, 125)], []),
            fl.classify(Q("none"), filler(60), []), fl.classify(Q("ok", required=("transcript_window",)), [H("g", "transcript_window", 105, 125)], ["transcript_window"])]
    p = fl.rerank_proposal(rows, budget=100)
    assert p["addressable_questions"] == 3 and [c["qid"] for c in p["questions"]] == ["t1", "v1", "t2"] and [c["requests"] for c in p["questions"]] == [1, 6, 1] and p["requests"] == 8
    assert p["not_addressable"] == {"recall_failures": 1, "composition_failures": 0} and p["deferred"] == []
    seven = fl.rerank_proposal(rows, budget=7)
    assert [c["qid"] for c in seven["questions"]] == ["t1", "v1"] and seven["deferred"] == ["t2"] and seven["requests"] == 7
    small = fl.rerank_proposal(rows, budget=6)
    assert [c["qid"] for c in small["questions"]] == ["t1", "t2"] and small["deferred"] == ["v1"] and small["requests"] <= 6, "a question the budget cannot pay for is deferred, never partly done"
    assert fl.rerank_proposal([], budget=10)["requests"] == 0 and "not a request" in p["note"]
