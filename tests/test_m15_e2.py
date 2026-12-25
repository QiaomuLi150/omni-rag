"""Sanitized, no-inference contracts for the M15-E2 partial diagnostic."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "docs/sdd/omni/m15/m15_e2"


def _load(name):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def test_frozen_m15e2_manifest_preserves_the_m15d_identity():
    manifest = _load("frozen_execution_manifest.json")
    assert manifest["parent_commit"] == "1b6bc95"
    assert manifest["historical_m15d_manifest_sha256"] == "23c79cb292b3ac84910c80f60798a3f33018325b98fdea0a9979a4b283aa98cd"
    assert manifest["collection"] == "corpus_m15d_docvqa__v20261109192638"
    assert sum(len(v) for v in manifest["cases"].values()) == 30
    assert manifest["planned_call_graph"]["qdrant_writes"] == 0


def test_retrieval_metrics_keep_r2_scoped_to_its_registered_cohort():
    metrics = _load("retrieval_metrics.json")
    assert metrics["r1_pre_rerank_bypass_miss_cohort"]["target_survived"] == 4
    assert metrics["r2_deeper_pool_delivered_incorrect_cohort"]["n"] == 11
    assert "does not measure recovery" in metrics["r2_deeper_pool_delivered_incorrect_cohort"]["note"]
    assert metrics["all_retrieval_requests"]["qdrant_writes"] == 0


def test_oracle_partial_ledger_cannot_be_read_as_reader_grades():
    summary = _load("diagnostic_summary.json")
    oracle = _load("oracle_reader_traces.json")
    paired = _load("paired_outcome_summary.json")
    assert summary["status"] == "PARTIAL_ORACLE_BLOCKED"
    assert summary["oracle_dispatch_attempts"] == 30
    assert summary["successful_oracle_reader_generations"] == 0
    assert oracle["successful_reader_responses"] == 0 and len(oracle["unresolved_dispatches"]) == 30
    assert paired["oracle"]["denominator"] == 0 and paired["no_end_to_end_oracle_score_claimed"] is True


def test_m15e2_artifacts_do_not_commit_raw_inputs_or_outputs():
    text = "".join(p.read_text(encoding="utf-8").lower() for p in ARTIFACTS.glob("*.json"))
    assert not any(token in text for token in ("query_or_question", "ground_truth", "source_asset_path", "raw_prompt"))
    assert _load("call_ledger.json")["retries_resends"] == 0
