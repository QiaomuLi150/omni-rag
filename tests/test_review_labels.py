"""The reviewer's sheets are checked before they become evaluation labels."""

import csv
import json

import pytest

from bench import review_labels

SCHEMA = {
    "answer_fields": {"answer_verdict": ["correct", "partly", "wrong", "not-assessable"], "answer_notes": None},
    "case_fields": {"question_answerable": ["yes", "ambiguous"], "expected_value": None, "oracle_cells": None, "reviewer_id": None},
}


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _package(tmp_path, answers, cases):
    (tmp_path / "schema.json").write_text(json.dumps(SCHEMA))
    _write(tmp_path / "review_answers.csv", answers)
    _write(tmp_path / "review_cases.csv", cases)
    return tmp_path


def _answer(case, run, verdict="", same=""):
    return {"case_id": case, "run_id": run, "same_answer_as_run_1": same, "answer_verdict": verdict, "answer_notes": ""}


def _case(case, answerable="yes", value="-3215", cells="Total | Scenario 8 | (3,215) | -3215 | USD millions", reviewer="r1"):
    return {"case_id": case, "question_answerable": answerable, "expected_value": value, "oracle_cells": cells, "reviewer_id": reviewer}


def test_an_identical_second_answer_inherits_the_first_verdict(tmp_path):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "wrong"), _answer("c1", "run_2", "", same="yes")], [_case("c1")])
    result = review_labels.load(pkg)
    assert result["problems"] == []
    assert result["answers"][("c1", "run_2")]["answer_verdict"] == "wrong"


def test_different_second_answers_are_judged_separately(tmp_path):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "wrong"), _answer("c1", "run_2", "correct")], [_case("c1")])
    result = review_labels.load(pkg)
    assert (result["answers"][("c1", "run_1")]["answer_verdict"], result["answers"][("c1", "run_2")]["answer_verdict"]) == ("wrong", "correct")


def test_oracle_cells_are_parsed_to_numbers(tmp_path):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "wrong"), _answer("c1", "run_2", "", same="yes")],
                   [_case("c1", cells="scale | in millions\nTotal | Scenario 8 | (3,215) | -3215 | USD")])
    cells = review_labels.load(pkg)["cases"]["c1"]["cells"]
    assert cells[0] == {"scale": "in millions"} and cells[1]["value"] == -3215.0 and cells[1]["printed"] == "(3,215)"


@pytest.mark.parametrize("cells, fragment", [
    ("Total | Scenario 8 | (3,215) | (3,215) | USD", "not plain digits"),
    ("Total | Scenario 8 | 3215", "expected 5 fields"),
])
def test_malformed_cells_are_reported(tmp_path, cells, fragment):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "wrong"), _answer("c1", "run_2", "", same="yes")], [_case("c1", cells=cells)])
    assert any(fragment in p for p in review_labels.load(pkg)["problems"])


def test_unknown_values_empty_verdicts_and_missing_reviewer_block_the_freeze(tmp_path):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "maybe"), _answer("c1", "run_2", "")], [_case("c1", reviewer="")])
    problems = review_labels.load(pkg)["problems"]
    assert any("not in" in p for p in problems) and any("answer_verdict is empty" in p for p in problems) and any("reviewer_id" in p for p in problems)
    with pytest.raises(SystemExit):
        review_labels.freeze(pkg)


def test_freeze_records_the_hashes(tmp_path):
    pkg = _package(tmp_path, [_answer("c1", "run_1", "wrong"), _answer("c1", "run_2", "", same="yes")], [_case("c1")])
    digest = review_labels.freeze(pkg)
    assert set(digest) == {"review_answers.csv", "review_cases.csv", "schema.json"}
    assert json.loads((pkg / "labels_frozen.json").read_text())["sha256"] == digest


# -- second reviewer and the provisional grader -------------------------------------------------

def _pkg(tmp_path, name, verdicts, answerable=None, values=None):
    d = tmp_path / name
    d.mkdir()
    cases = sorted({c for c, _ in verdicts})
    answers = [_answer(c, r, v) for (c, r), v in sorted(verdicts.items())]
    rows = [_case(c, answerable=(answerable or {}).get(c, "yes"), cells=f"Total | 2024 | 5 | {(values or {}).get(c, 5)} | USD", value=str((values or {}).get(c, 5))) for c in cases]
    return _package(d, answers, rows)


def test_kappa_is_chance_corrected_and_undefined_without_variation():
    assert review_labels.cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    assert review_labels.cohen_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == -1.0
    assert review_labels.cohen_kappa(["a", "a"], ["a", "a"]) is None and review_labels.cohen_kappa([], []) is None


def test_two_reviewers_are_compared_only_where_both_filled(tmp_path):
    v1 = {("c1", "run_1"): "wrong", ("c2", "run_1"): "correct", ("c3", "run_1"): "wrong", ("c4", "run_1"): "correct"}
    v2 = {("c1", "run_1"): "wrong", ("c2", "run_1"): "wrong", ("c3", "run_1"): "wrong", ("c4", "run_1"): ""}
    a = _pkg(tmp_path, "a", v1, values={"c1": 5, "c2": 7})
    b = _pkg(tmp_path, "b", v2, values={"c1": 5, "c2": 9})
    out = review_labels.agreement(a, b)
    assert out["answers_compared"] == 3 and out["verdict_agreement"] == pytest.approx(2 / 3, abs=1e-3) and out["disagreements"] == [("c2", "run_1")]
    assert out["oracle_values_identical"] == "3/4"


def test_the_llm_grader_is_compared_with_the_reviewer_and_labelled_provisional(tmp_path):
    pkg = _pkg(tmp_path, "p", {("c1", "run_1"): "correct", ("c2", "run_1"): "wrong", ("c3", "run_1"): "partly", ("c4", "run_1"): "wrong", ("c5", "run_1"): "not-assessable"})
    grades = {("c1", "run_1"): True, ("c2", "run_1"): True, ("c3", "run_1"): False, ("c4", "run_1"): False, ("c5", "run_1"): True}
    out = review_labels.grader_vs_reviewer(pkg, grades)
    assert "provisional" in out["grader"] and out["answers"] == 4, "not-assessable answers are left out"
    assert out["agreement"] == 0.75 and out["reviewer_wrong_grader_correct"] == 1 and out["reviewer_correct_grader_wrong"] == 0
