"""Offline contracts for the M15-E failure-isolation audit."""

import json
from types import SimpleNamespace

from research.experiments.omni_m15_e import CAPS, _cohorts, _manifest_check, _oracle_row, _target_match, digest, offline


def test_m15d_manifest_and_index_are_immutable_and_valid():
    audit = _manifest_check()
    assert audit["manifest_hash_valid"] and audit["live_copy_hash_valid"]
    assert audit["manifest_files_identical"]
    assert audit["case_count"] == 30 and audit["distractor_count"] == 50 and audit["index_point_count"] == 80
    assert audit["frozen_source_hashes_valid"]


def test_case_cohorts_reconcile_from_saved_sanitized_ledger(tmp_path):
    result = offline(tmp_path)
    assert result["ok"] and result["no_model_calls"]
    rows = json.loads((tmp_path / "cohort_summary.json").read_text())
    assert rows["cohort_counts"]["retrieval_miss"] == 11
    assert rows["cohort_counts"]["delivered_incorrect"] == 11
    assert rows["cohort_counts"]["correct"] == 8
    assert rows["raw_questions_answers_gold_or_media_written"] is False


def test_rank_correction_uses_eleven_saved_observations(tmp_path):
    offline(tmp_path)
    correction = json.loads((tmp_path / "rank_discrepancy_correction.json").read_text())
    assert correction["historical_report_unchanged"] is True
    assert correction["ledger_rank_counts"] == {"1": 9, "2": 1, "5": 1}


def test_target_matching_does_not_require_gold_in_request():
    assert _target_match("m15d_docvqa:page#p1", "m15d_docvqa:page#p1", "page")
    assert _target_match("page", "m15d_docvqa:page#p1", "page")
    assert not _target_match("m15d_docvqa:other#p1", "m15d_docvqa:page#p1", "page")


def test_m15e_caps_prohibit_writes_and_non_reader_paths():
    assert CAPS["gateway_requests"] == 30
    assert CAPS["qdrant_writes"] == 0 and CAPS["minicpmo"] == 0
    assert CAPS["retries"] == 0 and CAPS["concurrency"] == 1


def test_failed_oracle_dispatch_is_unresolved_and_not_graded():
    case = {"case_id": "docvqa_test", "original_source_id": "page_test", "source_asset_path": "/restricted/page.png"}
    response = SimpleNamespace(to_dict=lambda: {"outcome": "FAILED", "answer": "downstream failure", "primary_failure_reason": "MODEL_ERROR", "metrics": {}})
    row = _oracle_row(case, response, {"reasoner": 0, "minicpmo": 0}, {"reasoner": 1, "minicpmo": 0}, 1.0)
    assert row["dispatch_status"] == "FAILED_BEFORE_MODEL" and row["grade"] is None and row["answer_sha256"] is None
