"""The MVP evaluation on the synthetic course: what each arm can and cannot answer, reported separately (all simulated)."""

import pytest

from bench.lecturebench import mvp_eval as ev


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return ev.run_synthetic(tmp_path_factory.mktemp("ev"))


def test_questions_are_checkable_by_construction_and_cover_every_need():
    qs = ev.synthetic_questions()
    assert 10 <= len(qs) <= 20 and {q.needs for q in qs} == {"T", "V", "TV", "N", ""} and sum(q.gold is None for q in qs) == 2
    assert all(q.facts for q in qs if q.gold) and len({q.qid for q in qs}) == len(qs)
    real = ev.real_questions()
    assert 5 <= len(real) <= 10 and all("human_review: pending" in q.note for q in real)


def test_each_unimodal_arm_answers_only_what_its_modality_holds_and_the_linked_moment_answers_all(report):
    need = lambda arm, n, k="answer_correct_simulated": report[arm]["by_need"][n][k]
    assert need("B1_transcript", "T") == 1.0 and need("B1_transcript", "V") == 0.0 and need("B1_transcript", "TV") == 0.0
    assert need("B2_notes", "N") == 1.0 and need("B2_notes", "T") == 0.0
    assert need("B4_visual", "V") == 1.0 and need("B4_visual", "T") == 0.0 and need("B4_visual", "TV") == 0.0
    assert need("B0_lexical", "V") == 0.0, "a lexical baseline cannot see the board"
    full = report["full"]
    assert all(full["by_need"][n]["answer_correct_simulated"] == 1.0 for n in ("T", "V", "TV", "N")) and full["answer_correctness_SIMULATED_reader"] == 1.0
    assert full["by_need"]["TV"]["required_kinds_delivered"] == 1.0 and report["B1_transcript"]["by_need"]["TV"]["required_kinds_delivered"] < 1.0


def test_the_four_kinds_of_result_are_reported_separately_and_the_answer_numbers_say_simulated(report):
    for arm, r in report.items():
        assert set(r) >= {"moment_retrieval", "grounding", "temporal_localization", "answer_correctness_SIMULATED_reader", "abstains_on_unanswerable"}, arm
    assert report["full"]["grounding"]["grounded"] == 1.0 and report["full"]["grounding"]["cites_gold_moment"] == 1.0
    assert report["full"]["temporal_localization"]["start_within_5s"] == 1.0 and report["full"]["abstains_on_unanswerable"] == 1.0
    assert report["full"]["answer_correctness_SIMULATED_reader"] > max(r["answer_correctness_SIMULATED_reader"] for a, r in report.items() if a != "full")
