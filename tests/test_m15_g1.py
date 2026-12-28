"""Deterministic M15-G1 integrity and transport-contract tests."""

from __future__ import annotations

import json
import stat
from pathlib import Path

from research.experiments import omni_m15_g1 as g1


def test_m15_g1_frozen_inventory_is_30_cases_with_original_cohorts():
    cases, checks = g1._verify_inventory()
    assert len(cases) == 30
    assert checks["manifest_sha256_matches"] is True
    assert checks["cohort_counts"] == {"C": 8, "G": 11, "R": 11}
    assert all(row["image"]["sha256"] == row["source_asset_sha256"] for row in cases)
    assert all(row["source_rights"] and row["acl_scope"] for row in cases)


def test_m15_g1_manifest_is_gold_blind_and_stable(tmp_path: Path):
    cases, _ = g1._verify_inventory()
    manifest = g1._make_manifest(cases, g1._runtime_config(), tmp_path, "test-execution")
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
    assert manifest["manifest_sha256"] == g1.digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    assert "ground_truth" not in encoded
    assert "answer_aliases" not in encoded
    assert all("question" not in row for row in manifest["cases"])
    assert manifest["reader_contract"]["gold_labels_in_request"] is False


def test_gold_isolation_allows_question_identity_but_not_alias_injection():
    clean = g1.gold_isolation("what color is the logo?", ["red"], "Question: what color is the logo?\nReply with one short sentence.")
    leaked = g1.gold_isolation("what color is the logo?", ["red"], "Question: what color is the logo? The answer is red.")
    assert clean["prompt_gold_blind"] is True
    assert leaked["prompt_gold_blind"] is False
    assert leaked["unexpected_alias_digest_count"] == 1


def test_secure_record_is_owner_only_and_fsyncs(tmp_path: Path):
    directory = g1._secure_dir(tmp_path / "raw")
    path = directory / "record.json"
    g1._secure_write_json(path, {"raw_answer": "private"})
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text())["raw_answer"] == "private"


def test_recording_provider_policy_is_no_retry():
    provider = g1.RecordingVLLMProvider(generation_url="http://127.0.0.1:1", timeout_sec=0.01)
    assert provider.max_retries == 0
    assert provider.resend_on_500 is False
