"""Deterministic M15-I-J exclusion, persistence, and grading tests."""

import json

from research.experiments import omni_m15_i_j as ij
from research.experiments import omni_m15_i_i as ii


def test_frozen_population_is_authenticated_union_minus_eight_cases():
    manifest, cases = ij._load_continuation()
    ledger = ij._read(ij.EXCLUSION_LEDGER)
    assert manifest["remaining_population"] == 92
    assert len(cases) == 92
    assert ledger["case_set_overlap"] == []
    assert ledger["excluded_case_count"] == 8
    assert manifest["exclusion_ledger_sha256"] == ij.EXCLUSION_SHA.read_text().strip()
    assert not any(ij._gold_fields(case.get("request") or {}) for case in cases)


def test_persisted_response_is_verified_from_disk_in_fresh_store(tmp_path):
    store = ii.CrashSafeEvaluationStore(tmp_path / "state")
    request = {"query": "q", "run_namespace": "m15-i-j-test"}
    body = {"request_id": "req", "outcome": "ANSWERED_SUPPORTED", "answer": "a", "citations": [], "telemetry": {}}
    raw = json.dumps(body, sort_keys=True).encode()
    store.prepare(request_id="req", case_id="case", case_index=1, arm="legacy", request=request)
    store.mark_sent("req")
    store.persist_response("req", response_bytes=raw, body=body, http_status=200, elapsed_ms=1.0)
    fresh = ii.CrashSafeEvaluationStore(tmp_path / "state")
    record = ij._verify_persisted(fresh, "req")
    assert record["state"] == ii.STATE_RESPONSE_DURABLE
    assert record["response"]["response_sha256"] == ij._bytes_digest(raw)


def test_grader_recomputation_is_independent_of_public_row():
    case = {"gold_aliases": ["The Answer"]}
    body = {"answer": "The Answer", "citations": [], "outcome": "ANSWERED_SUPPORTED"}
    row = {"released_answer": {"hotpot_em": True, "hotpot_f1": 1.0}}
    assert ij._grader_check(body, case, row)["status"] == "VERIFIED"


def test_canary_separates_reader_identity_from_required_support_coverage():
    rows = []
    for index in range(4):
        for arm in ("legacy", "typed"):
            rows.append({
                "state": ii.STATE_RESPONSE_DURABLE,
                "arm": arm,
                "http_status": 200,
                "response_request_id_matches": True,
                "reader_delivery": {"status": "FAILED"},
                "reader_delivery_identity": {"status": "VERIFIED"},
                "citation_source_audit": {"unauthorized_citation_count": 0, "invalid_citation_count": 0},
                "budget_status": "WITHIN_CAP",
                "typed_contract": {"enabled": arm == "typed"},
                "grader_recomputation": {"status": "VERIFIED"},
                "generation_accounting": {"provider_retry_telemetry": None},
            })
    passed, checks = ij._canary_check(rows)
    assert passed and checks["reader_delivery_identity"]
