"""Deterministic M15-H eligibility, funnel, grading, and metric tests."""

from research.experiments import omni_m15_h as h


def test_m15h_current_audit_has_no_eligible_cases_without_local_payload():
    audit = h.eligibility_audit()
    assert audit["accepted_case_count"] == 0
    assert audit["decision"] == "PARTIAL_NO_AUTHENTIC_ELIGIBLE_CASES"
    assert audit["dataset_download_performed"] is False
    assert audit["raw_dataset_content_accessed"] is False


def test_m15h_manifest_is_empty_and_gold_blind():
    manifest = h._manifest({"source_commit": "test", "accepted_cases": [], "block_reason": "blocked"})
    assert manifest["eligible_case_count"] == 0
    assert manifest["gold_blind_runtime"] is True
    assert manifest["status"] == "PARTIAL_NO_ELIGIBLE_CASES"


def test_m15h_failure_classifier_preserves_unknown_and_incorrect_release():
    assert h.classify_first_failure({"routing_ok": True}) == "UNKNOWN"
    assert h.classify_first_failure({"routing_ok": True, "retrieval_target_present": False}) == "RETRIEVAL_MISS"
    assert h.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": False}) == "RERANKING_LOSS"
    assert h.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": True, "delivered_relevant": False}) == "NATIVE_EVIDENCE_DELIVERY_FAILURE"
    assert h.classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": True, "delivered_relevant": True, "reader_invoked": True, "correct": False, "released": True, "structural_citation_valid": True}) == "INCORRECT_RELEASE"


def test_m15h_fake_provider_preflight_is_offline_and_passes():
    result = h.fake_provider_preflight()
    assert result["status"] == "PASS"
    assert result["shared_service_calls"] == 0
    assert result["model_inference"] is False
    assert result["qdrant_writes"] == 0


def test_m15h_response_observation_keeps_reader_and_citation_fields_separate():
    case = h._fake_case()
    body = {
        "outcome": "ANSWERED_SUPPORTED",
        "answer": "42",
        "abstained": False,
        "citations": [{"candidate_id": "source_a", "citation_valid": True}],
        "telemetry": {
            "stage_ledger": [{"candidate_id": "source_a", "selected_for_context": True}],
            "evidence_candidate_ids": ["source_a"],
            "reader_input_fingerprint_status": "RECORDED",
            "reader_input_fingerprint_dispatch_count": 1,
            "citation_verifier_status": "VERIFIED",
        },
    }
    row = h._response_observation(case, "normal_rag", 200, body, 10.0)
    assert row["grade"]["strict_correct"] is True
    assert row["verification"]["structural_citation_valid"] is True
    assert row["reader_delivery"]["reader_invoked"] is True
    assert row["first_failure_stage"] == "NONE"


def test_m15h_metrics_use_unknown_not_zero_for_empty_population():
    metrics = h.aggregate_metrics([])
    assert metrics["population"] == 0
    assert metrics["retrieval"]["recall@10"]["rate"] is None
    assert metrics["qa"]["strict_correctness"]["denominator"] == 0
    assert metrics["efficiency"]["latency_ms"]["p50"] is None


def test_m15h_live_gate_refuses_empty_manifest(tmp_path):
    manifest = h._manifest({"source_commit": "test", "accepted_cases": [], "block_reason": "no eligible cases"})
    h._write(tmp_path / "frozen_evaluation_manifest.json", manifest)
    result = h.live(tmp_path, "test")
    assert result["status"] == "BLOCKED_NO_ELIGIBLE_CASES"
    assert result["used"]["gateway_requests"] == 0
    assert result["no_real_model_inference"] is True
