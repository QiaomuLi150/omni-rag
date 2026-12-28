"""Deterministic integrity tests for the M15-I-H paired evaluation harness."""

import json
from pathlib import Path

from research.experiments import omni_m15_i_h as ih


def _artifact(name):
    return json.loads((ih.OUT_ROOT / name).read_text(encoding="utf-8"))


def test_existing_i_g_audit_is_nonblocking_and_reconciled():
    audit = _artifact("m15_i_g_audit.json")
    assert audit["blocker"] is False
    assert audit["case_ids_match_frozen_development_population"] is True
    assert audit["reader_dispatch_rows"] == 46
    assert audit["raw_provider_response_rows"] == 46
    assert audit["distinct_reader_request_ids"] == 46
    assert audit["distinct_provider_request_ids"] == 46
    assert audit["cross_arm_request_reuse_detected"] is False
    assert audit["normal_request_source_context_rows"] == 0
    assert audit["evaluation_only_request_fields"] == []
    assert audit["regrade_mismatches"] == []
    assert audit["reported_metrics_match_regrade"] is True
    assert audit["unauthorized_citation_rows"] == 0
    assert audit["normal_incorrect_releases"]["count"] == 11


def test_independent_manifest_is_frozen_balanced_and_gold_blind():
    manifest = _artifact("frozen_independent_manifest.json")
    assert manifest["gold_blind_runtime"] is True
    assert manifest["historical_answers_not_used_for_selection"] is True
    assert manifest["population"]["selected_cases"] == 100
    assert manifest["population"]["selected_bridge"] == 66
    assert manifest["population"]["selected_comparison"] == 34
    assert manifest["population"]["remaining_reserved_cases"] == 100
    assert manifest["overlap_checks"]["development_case_id_overlap"] == 0
    assert manifest["overlap_checks"]["development_source_hash_overlap"] == 0
    assert manifest["overlap_checks"]["historical_case_id_overlap"] == 0
    assert manifest["overlap_checks"]["historical_source_hash_overlap"] == 0
    assert manifest["overlap_checks"]["selected_source_hashes_unique"] is True
    assert manifest["oracle_subset"]["pre_registered_before_qa"] is True
    assert len(manifest["oracle_subset"]["case_ids"]) == 20
    assert manifest["corpus_freeze"]["passage_count"] == 2240
    assert all("query" not in row and "gold" not in row for row in manifest["cases"])


def test_canary_mode_isolation_and_reader_contract_are_strict():
    base = {
        "reader_delivery": {"status": "VERIFIED", "dispatch_count": 1, "provider_call_count": 1},
        "citation_source_audit": {"unauthorized_citation_count": 0, "invalid_citation_count": 0, "reranker_cache_status": "DISABLED", "typed_enabled": False},
    }
    assert ih._canary_ok([dict(base) for _ in range(4)], "legacy") is True
    typed = dict(base)
    typed["citation_source_audit"] = dict(base["citation_source_audit"], typed_enabled=True)
    assert ih._canary_ok([dict(typed) for _ in range(4)], "typed") is True
    forged = dict(typed)
    forged["citation_source_audit"] = dict(typed["citation_source_audit"], unauthorized_citation_count=1)
    assert ih._canary_ok([dict(forged) for _ in range(4)], "typed") is False
    recovered = {"arm": "typed", "recovery_status": "RAW_PRIVATE_RECOVERED", "recovery_proof": "DISPATCH_RAW_HTTP200_NO_REPLAY"}
    assert ih._canary_ok([dict(recovered) for _ in range(4)], "typed") is False


def test_budget_and_public_artifact_contracts():
    assert ih.PRIMARY_REQUESTS == ih.PRIMARY_CASES * 2
    assert ih.ORACLE_REQUESTS == ih.ORACLE_CASES * 2
    assert ih.TOTAL_REQUESTS == 240
    live = _artifact("live_experiment.json") if (ih.OUT_ROOT / "live_experiment.json").exists() else {}
    if live:
        assert live["raw_text_included"] is False
        assert live["caps"]["max_total_gateway_requests"] == 240
        assert live["caps"]["qdrant_write_ceiling"] == 0


def test_recovered_provider_rows_are_not_gateway_qa_results():
    ledger_path = ih.OUT_ROOT / "live_case_ledger.json"
    summary_path = ih.OUT_ROOT / "closeout_summary.json"
    if not ledger_path.exists() or not summary_path.exists():
        return
    ledger = _artifact("live_case_ledger.json")
    summary = _artifact("closeout_summary.json")
    rows = ledger["cases"]
    if rows and all(row.get("recovery_status") == "RAW_PRIVATE_RECOVERED" for row in rows):
        assert all(row.get("released") is None for row in rows)
        assert all(row.get("abstained") is None for row in rows)
        assert all((row.get("citation_policy") or {}).get("status") == "UNKNOWN_RECOVERED" for row in rows)
        assert summary["paired"]["primary"]["paired_cases"] == 0
        assert summary["metrics"]["primary"]["legacy"]["correct_release_rate"]["unknown_rows"] == len(rows) // 2
