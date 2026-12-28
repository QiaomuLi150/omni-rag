"""Deterministic M15-G3 evidence-funnel and payload-contract tests."""

from __future__ import annotations

import json

from research.experiments import omni_m15_g2 as g2
from research.experiments import omni_m15_g3 as g3


def _sample_case():
    selected, _checks, _manifest = g3._load_selected()
    return selected[0]


def test_m15_g3_reuses_the_exact_m15_g2_case_order_and_cohorts():
    selected, checks, manifest = g3._load_selected()
    assert checks["manifest_sha256_matches"] is True
    assert [row["case_id"] for row in selected] == [row["case_id"] for row in manifest["cases"]]
    assert len(selected) == 12
    assert sum(row["cohort"] == "G" for row in selected) == 8
    assert sum(row["cohort"] == "C" for row in selected) == 4


def test_m15_g3_requests_keep_attachment_and_retrieval_arms_separate():
    case = _sample_case()
    attachment = g3._request_for(case, "A_ATTACHMENT_ONLY")
    retrieval = g3._request_for(case, "B_RETRIEVAL_ENABLED")
    assert attachment["image"] == case["source_path"]
    assert "corpus_scope" not in attachment
    assert retrieval["corpus_scope"] == g3.CORPUS_SCOPE
    assert all(key not in retrieval for key in ("image", "audio", "video", "source_context"))
    encoded = json.dumps(retrieval, sort_keys=True)
    assert all(token not in encoded for token in ("ground_truth", "relevant_corpus_ids", "answer_aliases", "qrels"))


def test_m15_g3_trace_presence_preserves_unknown_when_a_stage_is_unobserved():
    case = _sample_case()
    target, source = g3._target_ids(case)
    trace = {"final_retrieval": {"candidates": [{"candidate_id": target, "source_id": source}]}, "evidence_selection": {"selected_ids": [target], "delivered_ids": [target]}}
    presence = g3._stage_presence(case, trace)
    assert presence["final"] is True
    assert presence["selected"] is True
    assert presence["delivered"] is True
    assert presence["dense"] is None
    assert presence["sparse"] is None


def test_m15_g3_payload_trace_hashes_the_actual_reader_attachment():
    case = _sample_case()
    from src.gateway.base import encode_image_to_data_uri

    uri = encode_image_to_data_uri(image_path=case["source_path"])
    payload = {"model": g3.EXPECTED_MODEL, "temperature": 0.0, "max_tokens": 256, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "private prompt"}]}]}
    trace = g3._payload_meta(payload)
    assert trace["native_media_count"] == 1
    assert trace["reader_attachment_checksums"] == [case["source_asset_sha256"]]
    assert trace["prompt_sha256"]
    assert "private prompt" not in json.dumps(trace)


def test_m15_g3_normalization_scope_is_not_production_search_scope():
    audit = g3._normalization_scope_audit()
    assert audit["production_controller_imports_normalize_answer"] is False
    assert audit["production_controller_calls_normalize_answer"] is False
    assert audit["omni_evidence_imports_normalize_answer"] is True
    assert audit["active_scope"].startswith("offline evaluation")


def test_m15_g3_fake_provider_exercises_actual_route_and_proves_media_mapping():
    result = g3._fake_provider_preflight(_sample_case())
    assert result["status"] == "PASS"
    assert result["provider_generation_calls"] == 2
    assert result["retrieval_arm_calls"] == 1
    assert result["payload_media_hash_matches_source"] == {"attachment": True, "retrieval": True}
    assert result["no_retries"] is True
    assert result["gold_blind_requests"] is True


def test_m15_g3_loss_classification_stops_at_first_observed_funnel_loss():
    base = {"arm": "B_RETRIEVAL_ENABLED", "retrieval": {"target_retrieved": False}, "selection": {"target_selected": None}, "target_delivered": None}
    direct = {"normalized_answer": {"score": {"normalized_strict": True}}}
    retrieval = {**base, "normalized_answer": {"score": {"normalized_strict": False}}}
    assert g3._classify_loss(direct, retrieval) == "RETRIEVAL_MISS"
    retrieval["retrieval"] = {"target_retrieved": True}
    retrieval["selection"] = {"target_selected": False}
    assert g3._classify_loss(direct, retrieval) == "EVIDENCE_SELECTION_LOSS"
    retrieval["selection"] = {"target_selected": True}
    retrieval["target_delivered"] = False
    assert g3._classify_loss(direct, retrieval) == "MEDIA_PAYLOAD_ERROR"


def test_m15_g3_paired_analysis_keeps_abstention_and_unresolved_distinct():
    rows = [
        {"case_id": "a", "arm": "A_ATTACHMENT_ONLY", "dispatch_status": "DISPATCHED", "normalized_answer": {"score": {"normalized_strict": True}}, "grounding": {"release_status": "RELEASED"}, "payload": {}},
        {"case_id": "a", "arm": "B_RETRIEVAL_ENABLED", "dispatch_status": "DISPATCHED", "normalized_answer": {"score": {"normalized_strict": False}}, "grounding": {"release_status": "ABSTAINED_OR_FAILED"}, "payload": {}},
        {"case_id": "b", "arm": "A_ATTACHMENT_ONLY", "dispatch_status": "UNRESOLVED", "payload": {}},
    ]
    result = g3._paired_analysis(rows)
    assert result["outcome_counts"] == {"A_CORRECT_B_ABSTAINED": 1, "UNRESOLVED": 1}
    assert result["scored_pair_count"] == 1


def test_m15_g3_missing_values_are_not_coerced_to_observed_zero():
    row = {"arm": "B_RETRIEVAL_ENABLED", "retrieval": {}, "selection": {}, "reader_input": {"native_media_count": None}, "target_delivered": None, "reader_invoked": False, "grounding": {}}
    funnel = g3._funnel_summary([row])
    assert funnel["stages"]["target_retrieved"]["unknown"] == 1
    assert funnel["native_image_attached"]["unknown"] == 1


def test_m15_g3_manifest_budget_and_flag_contract(tmp_path):
    selected, _checks, _manifest = g3._load_selected()
    manifest = g3._make_manifest(selected, g1_config := {"model_id": g3.EXPECTED_MODEL, "model_revision": g3.EXPECTED_REVISION, "backend": "vllm", "backend_version": "test"}, "test-g3", tmp_path / "private")
    encoded = json.dumps(manifest, sort_keys=True)
    assert manifest["manifest_sha256"] == g3.digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    assert manifest["feature_flags"]["MMR_M15F_VISUAL_RETRIEVAL"] == "0"
    assert manifest["resource_budget"]["total_qwen_generations_max"] == 32
    assert "ground_truth" not in encoded and "answer_aliases" not in encoded and '"question":' not in encoded
