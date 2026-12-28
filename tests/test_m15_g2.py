"""Deterministic M15-G2 inventory, normalization and parity-contract tests."""

from __future__ import annotations

import base64
import json

from research.experiments import omni_m15_g1 as g1
from research.experiments import omni_m15_g2 as g2
from src.gateway.base import encode_image_to_data_uri


def test_m15_g2_selection_is_frozen_to_eight_g_cases_and_four_controls():
    cases, checks = g2._load_inventory()
    selected = g2.select_paired_cases(cases, g2._load_traces())
    assert checks["manifest_sha256_matches"] is True
    assert len(selected) == 12 and len({row["case_id"] for row in selected}) == 12
    assert sum(row["cohort"] == "G" for row in selected) == 8
    assert sum(row["cohort"] == "C" for row in selected) == 4
    assert {row["g1_label"] for row in selected if row["cohort"] == "G"} == {"CORRECT", "INCORRECT"}


def test_m15_g2_normalization_audit_identifies_only_the_three_harmful_legacy_cases():
    cases, _ = g2._load_inventory()
    audit = g2.normalization_transition_audit(cases, g2._load_traces())
    assert audit["retained_response_count"] == 28
    assert audit["harmful_case_ids"] == ["docvqa_642", "docvqa_739", "docvqa_743"]
    assert audit["valid_extraction_case_ids"] == ["docvqa_420", "docvqa_1514", "docvqa_562"]
    assert all(row["classification"] != "HARMFUL_NORMALIZATION_REMAINS" for row in audit["rows"])
    assert all(row["raw_answer"]["sha256"] and row["corrected_answer"]["sha256"] for row in audit["rows"])
    assert all("distinctive" not in json.dumps(row) for row in audit["rows"])


def test_m15_g2_manifest_is_gold_blind_and_budgeted(tmp_path):
    cases, _ = g2._load_inventory()
    selected = g2.select_paired_cases(cases, g2._load_traces())
    manifest = g2._make_manifest(selected, g2._runtime_config(), "test-g2", tmp_path / "private")
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
    assert manifest["manifest_sha256"] == g2.digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    assert manifest["case_count"] == 12
    assert manifest["resource_budget"]["total_qwen_generations_max"] == 24
    assert "ground_truth" not in encoded and "answer_aliases" not in encoded and '"question":' not in encoded


def test_m15_g2_payload_trace_records_hashes_not_prompt_or_image_bytes():
    cases, _ = g2._load_inventory()
    uri = encode_image_to_data_uri(image_path=cases[0]["source_path"])
    payload = {"model": g1.EXPECTED_MODEL, "temperature": 0.0, "max_tokens": 128, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "Question: private"}]}]}
    trace = g2._message_payload_trace(payload, "config-digest")
    assert trace["native_media_count"] == 1
    assert trace["reader_attachment_checksums"] == [cases[0]["source_asset_sha256"]]
    assert trace["prompt_sha256"] and "private" not in json.dumps(trace)
    assert "," not in trace["reader_attachment_checksums"][0]


def test_m15_g2_pair_analysis_keeps_unresolved_separate():
    rows = [
        {"case_id": "x", "arm": "A_DIRECT_ORACLE", "dispatch_status": "DISPATCHED", "normalized_answer": {"score": {"strict": True}}, "payload": {"prompt_sha256": "p", "reader_attachment_checksums": ["i"]}},
        {"case_id": "x", "arm": "B_GATEWAY_EQUIVALENT", "dispatch_status": "DISPATCHED", "normalized_answer": {"score": {"strict": False}}, "payload": {"prompt_sha256": "p", "reader_attachment_checksums": ["i"]}},
        {"case_id": "y", "arm": "A_DIRECT_ORACLE", "dispatch_status": "UNRESOLVED", "payload": {}},
    ]
    result = g2._paired_analysis(rows)
    assert result["outcome_counts"] == {"A_ONLY_CORRECT": 1, "UNRESOLVED": 1}
    assert result["same_payload_contract_count"] == 1
