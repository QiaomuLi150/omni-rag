"""LectureBench labels: validators per class, split by lecture, overlap subset, agreement, freeze."""

import json

import pytest

from bench.lecturebench import labels as lb

M = lb.GoldMoment


def q(qid, klass, lectures=("L1",), **kw):
    base = dict(qid=qid, klass=klass, question="What?", lecture_ids=list(lectures), gold_answer="A", gold_moments=[M(lectures[0], 10, 40)], annotator="ann1", blind_to_system=True,
                transcript_sufficient=klass in ("S", "N", "T", "M"), necessary_modalities={"V": ["board_image"], "X": ["board_image"], "Q": ["query_media"]}.get(klass, []),
                required_kinds={"S": ["transcript_window"], "V": ["keyframe"], "N": ["notes_section"], "X": ["transcript_window", "keyframe"], "T": ["transcript_window"],
                                "M": ["transcript_window"], "Q": ["transcript_window"], "U": []}.get(klass, []),
                origin="naturalistic", source="a learner's prompt", written_before_modality_inspection=True)
    base.update(kw)
    return lb.Question(**base)


def test_valid_questions_of_every_class_pass_and_each_rule_fails_when_broken():
    good = [q("s", "S"), q("v", "V"), q("n", "N"), q("x", "X"), q("t", "T", gold_moments=[M("L1", 0, 20), M("L1", 50, 70)]),
            q("m", "M", ("L1", "L2"), gold_moments=[M("L1", 0, 20), M("L2", 5, 25)]),
            q("qq", "Q", query_media="image", query_media_path="/x.png"), q("u", "U", answerable=False, gold_answer="", gold_moments=[])]
    assert lb.validate_set(good, {"L1": 3000, "L2": 3000}) == []
    bad = {
        "no blind": q("a", "S", blind_to_system=False), "no annotator": q("b", "S", annotator=""), "wrong kinds": q("c", "X", required_kinds=["transcript_window"]),
        "T one moment": q("d", "T"), "M one lecture": q("e", "M", ("L1", "L2")), "moment outside": q("f", "S", gold_moments=[M("L9", 1, 2)]),
        "inverted": q("g", "S", gold_moments=[M("L1", 40, 10)]), "no answer": q("h", "S", gold_answer=" "), "Q no media": q("i", "Q"),
        "U with moments": q("j", "U", answerable=False, gold_answer=""), "unanswerable non-U": q("k", "S", answerable=False), "bad class": q("l", "Z", required_kinds=[]),
        "past end": q("m", "S", gold_moments=[M("L1", 10, 4000)]), "S with media": q("n", "S", query_media="image"),
    }
    for name, item in bad.items():
        assert lb.validate(item, {"L1": 3000}), name
    assert any("duplicate" in p for p in lb.validate_set([q("a", "S"), q("a", "S")]))


def test_split_is_by_lecture_deterministic_and_never_leaks_across():
    lectures = [f"L{i}" for i in range(9)]
    s1, s2 = lb.assign_split(lectures), lb.assign_split(list(reversed(lectures)))
    assert s1 == s2 and sorted(set(s1.values())) == ["dev", "test"] and sum(v == "dev" for v in s1.values()) == 5
    qs = [q("a", "S", ("L0",)), q("b", "M", ("L0", "L8"), gold_moments=[M("L0", 0, 5), M("L8", 0, 5)])]
    split = {"L0": "dev", "L8": "test"}
    lb.apply_split(qs, split)
    assert [x.split for x in qs] == ["dev", "test"], "a question touching a test lecture is a test question"
    assert lb.assign_split(["only"]) == {"only": "dev"}


def test_overlap_subset_is_stratified_large_enough_and_reproducible():
    qs = [q(f"q{i:03d}", "SVNXT"[i % 5], (f"L{i % 3}",), gold_moments=[M(f"L{i % 3}", 0, 5), M(f"L{i % 3}", 9, 12)]) for i in range(150)]
    pick = lb.overlap_subset(qs)
    assert len(pick) == 38 and pick == lb.overlap_subset(qs)
    chosen = [x for x in qs if x.qid in set(pick)]
    assert {x.klass for x in chosen} == set("SVNXT") and {x.lecture_ids[0] for x in chosen} == {"L0", "L1", "L2"}
    assert len(lb.overlap_subset(qs[:20])) == 20, "never more than exist"


def test_agreement_metrics():
    a = [q("1", "S", gold_moments=[M("L1", 0, 30)]), q("2", "S", gold_moments=[M("L1", 100, 130)]), q("3", "V", required_kinds=["keyframe"]),
         q("4", "U", answerable=False, gold_answer="", gold_moments=[])]
    b = [q("1", "S", gold_moments=[M("L1", 15, 45)]), q("2", "S", gold_moments=[M("L1", 100, 130)]), q("3", "X", required_kinds=["transcript_window", "keyframe"]),
         q("4", "S", gold_moments=[M("L1", 1, 2)])]
    r = lb.agreement(a, b)
    assert r["questions_compared"] == 4 and r["answerability_agreement"] == 0.75 and r["class_agreement"] == 0.5
    # answerable in both: q1 (IoU 15/45), q2 (1.0), q3 (both annotated the same default span, IoU 1.0); q4 is answerable only for the second annotator
    assert r["moment_iou_mean"] == pytest.approx((15 / 45 + 1.0 + 1.0) / 3, abs=1e-3) and r["moment_iou_below_half"] == ["1"]
    assert r["disagreements"] == ["3", "4"] and 0 <= r["required_kinds_jaccard_mean"] <= 1
    assert lb.moment_iou([M("L1", 0, 10)], [M("L1", 0, 10)]) == 1.0 and lb.moment_iou([M("L1", 0, 10)], [M("L2", 0, 10)]) == 0.0


def test_design_check_write_read_and_freeze(tmp_path):
    qs = [q(f"q{i}", "S", gold_moments=[M("L1", i, i + 5)]) for i in range(9)] + [q("u", "U", answerable=False, gold_answer="", gold_moments=[])]
    rep = lb.design_check(qs, second=qs[:3])
    assert rep["unanswerable_ok"] and not rep["overlap_ok"] and rep["questions"] == 10 and rep["strata"]["naturalistic"] == 9 and rep["strata"]["unanswerable"] == 1
    path = tmp_path / "labels.jsonl"
    lb.write(path, qs)
    assert [x.qid for x in lb.read(path)] == sorted(x.qid for x in qs)
    info = lb.freeze(path, {"L1": 3000})
    assert len(info["sha256"]) == 64 and json.loads((tmp_path / "labels.jsonl.frozen.json").read_text())["questions"] == 10
    lb.write(tmp_path / "bad.jsonl", [q("x", "S", blind_to_system=False)])
    with pytest.raises(ValueError):
        lb.freeze(tmp_path / "bad.jsonl")
    assert lb.template("X", "L1", "t1")["klass"] == "X"


def test_the_guard_against_transcript_search_in_the_label_rules():
    assert not lb.validate(q("v", "V")) and not lb.validate(q("x", "X"))
    assert any("not a cross-modal question" in p for p in lb.validate(q("v", "V", transcript_sufficient=True)))
    assert any("not a cross-modal question" in p for p in lb.validate(q("x", "X", transcript_sufficient=True)))
    assert any("answered from speech" in p for p in lb.validate(q("s", "S", transcript_sufficient=False, necessary_modalities=["notes"])))
    assert any("must be judged" in p for p in lb.validate(q("n", "N", transcript_sufficient=None)))
    assert any("name the necessary_modalities" in p for p in lb.validate(q("n", "N", transcript_sufficient=False, necessary_modalities=[])))
    assert any("unknown necessary modality" in p for p in lb.validate(q("n", "N", transcript_sufficient=False, necessary_modalities=["telepathy"])))
    assert not lb.validate(q("n", "N", transcript_sufficient=False, necessary_modalities=["notes"]))
    assert not lb.validate(q("u", "U", answerable=False, gold_answer="", gold_moments=[], transcript_sufficient=None)), "an unanswerable question needs no judgement"


ALL_NO = {"T": False, "N": False, "V": False, "TN": False, "TV": False, "NV": False, "TNV": True}


def necessity(**kw):
    """Reviewer judgements for a question that needs the transcript AND the board (T+V), neither alone."""
    j = {"T": False, "N": False, "V": False, "TN": False, "TV": True, "NV": False, "TNV": True}
    j.update(kw)
    return j


def constructed(qid, **kw):
    base = dict(origin="constructed", source="designed to need speech and board", written_before_modality_inspection=None, annotator="author",
                necessity={"r1": necessity(), "r2": necessity()}, transcript_sufficient=False, necessary_modalities=["board_image"])
    base.update(kw)
    return q(qid, "X", **base)


def test_origin_source_and_independent_reviewers_are_required_for_answerable_questions():
    assert not lb.validate(constructed("c"))
    assert any("origin must be" in p for p in lb.validate(q("a", "S", origin="")))
    assert any("source is required" in p for p in lb.validate(q("a", "S", source=" ")))
    assert any("without choosing a modality" in p for p in lb.validate(q("a", "S", written_before_modality_inspection=False)))
    assert any("without choosing a modality" in p for p in lb.validate(q("a", "S", written_before_modality_inspection=None)))
    assert any("necessity judged by its own author" in p for p in lb.validate(constructed("c", necessity={"author": necessity(), "r1": necessity()})))
    assert any("necessity entry" in p for p in lb.validate(constructed("c", necessity={"r1": {"Z": True}})))
    assert not lb.validate(q("u", "U", answerable=False, gold_answer="", gold_moments=[], origin="")), "an unanswerable question has no origin to state"


def test_a_constructed_question_is_multimodal_necessary_only_when_independent_reviewers_agree_that_no_single_modality_suffices():
    ok = lb.necessity_report(constructed("c"))
    assert ok["verified"] and ok["status"] == "verified_multimodal" and ok["minimal_sets"] == ["TV"] and lb.stratum(constructed("c")) == "multimodal_necessary"
    one = lb.necessity_report(constructed("c", necessity={"r1": necessity(), "author": necessity()}))
    assert not one["verified"] and "1 independent" in one["reason"] and lb.stratum(constructed("c", necessity={"author": necessity()})) == "constructed_unverified", "the author's own judgement never counts"
    transcript_enough = constructed("c", necessity={"r1": necessity(T=True), "r2": necessity(T=True)})
    r = lb.necessity_report(transcript_enough)
    assert not r["verified"] and r["status"] == "single_modality" and "T" in r["reason"] and lb.stratum(transcript_enough) == "single_modality"
    disputed = constructed("c", necessity={"r1": necessity(), "r2": necessity(V=True)})
    assert lb.necessity_report(disputed)["status"] == "disputed" and lb.necessity_report(disputed)["disputed"] == ["V"] and lb.stratum(disputed) == "constructed_unverified"
    nothing = constructed("c", necessity={"r1": necessity(TNV=False, TV=False), "r2": necessity(TNV=False, TV=False)})
    assert lb.necessity_report(nothing)["status"] == "insufficient" and lb.stratum(nothing) == "constructed_unverified"
    partial = constructed("c", necessity={"r1": {"T": False, "TNV": True}, "r2": {"T": False, "TNV": True}})
    assert "must judge" in lb.necessity_report(partial)["reason"] and not lb.necessity_report(partial)["verified"]
    assert lb.canonical("VT") == "TV" and lb.canonical("vt") == ""
    three = constructed("c", necessity={"r1": necessity(TV=False, NV=True), "r2": necessity(TV=False, NV=True), "r3": necessity(TV=False, NV=True)})
    assert lb.necessity_report(three)["minimal_sets"] == ["NV"], "the smallest sufficient set, whatever the author intended"
    assert lb.stratum(q("a", "S")) == "naturalistic" and lb.stratum(q("u", "U", answerable=False, gold_answer="", gold_moments=[])) == "unanswerable" and lb.stratum(q("a", "S", origin="")) == "unassigned"


def test_the_design_check_wants_verified_multimodal_questions_and_naturalistic_ones_and_reports_what_reviewers_found():
    nat = [q(f"n{i}", "S", necessity={"r1": {**ALL_NO, "T": i % 2 == 0}, "r2": {**ALL_NO, "T": i % 2 == 0}}) for i in range(6)]
    mm = [constructed(f"c{i}", gold_moments=[M("L1" if i % 2 else "L2", 10, 40)], lecture_ids=["L1" if i % 2 else "L2"]) for i in range(5)]
    unverified = [constructed("u1", necessity={"author": necessity()}), constructed("u2", necessity={"r1": necessity(T=True), "r2": necessity(T=True)})]
    rep = lb.design_check(nat + mm + unverified, min_multimodal=5, min_naturalistic=6)
    assert rep["strata"]["multimodal_necessary"] == 5 and rep["strata"]["naturalistic"] == 6 and rep["constructed_unverified"] == 1 and rep["single_modality"] == 1 and rep["primary_gate_ready"]
    assert rep["naturalistic_judged_by_independent_reviewers"] == 6 and rep["naturalistic_share_needing_more_than_transcript"] == 0.5, "reported, not required"
    assert not lb.design_check(nat + mm[:4], min_multimodal=5, min_naturalistic=6)["primary_gate_ready"]
    assert not lb.design_check(nat + [constructed(f"c{i}") for i in range(5)], min_multimodal=5, min_naturalistic=6)["primary_gate_ready"], "all multimodal questions from one lecture is not enough"
    mostly_speech = [q(f"s{i}", "S") for i in range(8)] + mm[:2]
    assert not lb.design_check(mostly_speech)["primary_gate_ready"], "a transcript-dominated set cannot make the primary comparison"
    assert "independent reviewers agree" in rep["note_primary_gate"]


def test_necessity_agreement_between_the_reviewers_is_the_floor_under_the_claim():
    qs = [constructed("c1"), constructed("c2", necessity={"r1": necessity(), "r2": necessity(V=True)}), constructed("c3", necessity={"r1": necessity(), "r2": necessity(), "r3": necessity(T=True)}),
          constructed("c4", necessity={"r1": necessity()})]
    rep = lb.necessity_agreement(qs)
    assert rep["questions"] == 3 and rep["agree_on_every_subset"] == pytest.approx(2 / 3, abs=1e-3)
    assert rep["by_subset"]["V"]["agreement"] == pytest.approx(2 / 3, abs=1e-3) and rep["by_subset"]["TV"]["n"] == 3
    assert lb.necessity_agreement([])["agree_on_every_subset"] is None


def test_the_authors_own_transcript_judgement_has_a_kappa_between_two_annotators():
    a = [q("1", "N", transcript_sufficient=True), q("2", "N", transcript_sufficient=False, necessary_modalities=["notes"]), q("3", "N", transcript_sufficient=True)]
    b = [q("1", "N", transcript_sufficient=True), q("2", "N", transcript_sufficient=True), q("3", "N", transcript_sufficient=True)]
    assert "transcript_sufficient_kappa" in lb.agreement(a, b)
