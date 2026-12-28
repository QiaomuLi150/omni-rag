"""M14-X offline schedule, rights, and explicit-skip regressions."""

from __future__ import annotations

import json
from pathlib import Path

from research.experiments.m14_u_checkpoint import CheckpointStore
from research.experiments.omni_m14_x import (
    LOCKED_MANIFEST,
    RIGHTS_AUDIT,
    SCHEDULE,
    build_rights_audit,
    prepare_schedule,
    _latency_summary,
    _validate_schedule,
)


def test_rights_audit_records_fixed_exclusions_without_reading_test_annotations(tmp_path):
    manifest = json.loads(LOCKED_MANIFEST.read_text(encoding="utf-8"))
    output = tmp_path / "rights_audit.json"
    audit = build_rights_audit(manifest, output)
    assert audit["status"] == "PASS_WITH_FIXED_EXCLUSIONS"
    assert audit["excluded_case_count"] == 3
    assert audit["replacements"] == 0
    assert all(item["decision"] == "EXCLUDE_FIXED_RIGHTS_RULE" for item in audit["decisions"])
    assert all(not item["model_processing_authorized"] for item in audit["decisions"])
    assert all(not item["authoritative_metadata"]["license_present"] for item in audit["decisions"])
    assert all(not item["authoritative_metadata"]["sound_link_present"] for item in audit["decisions"])
    assert "gold" not in output.read_text(encoding="utf-8").casefold()


def test_execution_schedule_is_frozen_v2_no_replacement_and_gold_free(tmp_path):
    manifest = json.loads(LOCKED_MANIFEST.read_text(encoding="utf-8"))
    rights = tmp_path / "rights_audit.json"
    build_rights_audit(manifest, rights)
    schedule_path = tmp_path / "execution_manifest.json"
    schedule = prepare_schedule(rights_audit_path=rights, output=schedule_path)
    assert schedule["status"] == "FROZEN_BEFORE_DISPATCH"
    assert schedule["classifier_version"] == "omni.audio_task_classifier/v2"
    assert schedule["selection"]["intended_case_count"] == 190
    assert schedule["selection"]["scheduled_case_count"] == 188
    assert schedule["ceilings"]["total_model_generations"] == 347
    assert schedule["expected_call_graph"] == {
        "count_native_direct_cases": 0,
        "general_observation_only_cases": 29,
        "guided_reader_cases": 159,
        "native_direct_cases": 145,
        "native_direct_qwen_calls": 0,
        "native_observer_cases": 188,
        "question_only_cases": 0,
    }
    assert all("gold_aliases_for_grading_only" not in case for case in schedule["cases"])
    assert all(case["rights_eligible"] for case in schedule["cases"])
    assert _validate_schedule(schedule_path)[0]["cases"] == schedule["cases"]


def test_checkpoint_can_durably_record_a_no_reader_branch(tmp_path):
    case = {
        "case_id": "case-x-1",
        "task_type": "general",
        "source_sha256": "a" * 64,
        "source_unseen": True,
    }
    store = CheckpointStore(tmp_path / "run", "m14-x-test", "b" * 64)
    store.init_case(case)
    store.record_dispatch("case-x-1", "observer", "MiniCPM", "mini-rev", "request-hash")
    store.persist_observer_response("case-x-1", b'{"observer": "ok"}', {"status": "ok"})
    store.persist_direct_result("case-x-1", b'{"status": "skipped"}', {"status": "skipped"})
    store.persist_reader_skip("case-x-1", "no_structured_general_contract", {"task_type": "general"})
    store.finalize("case-x-1", {"structured_answer": None})
    state = store.state("case-x-1")
    assert state["stage"] == "GRADED_AND_FINALIZED"
    assert state["dispatch_counts"] == {"observer": 1, "reader": 0, "question_only": 0}
    assert state["reader_skip"]["reason"] == "no_structured_general_contract"


def test_latency_summary_includes_native_observer_latency():
    rows = [{
        "native_observation": {"latency_ms": 12.5},
        "native_direct": {"timing": {"route_wall_ms": 3.0}},
        "qwen_guided": {"timing": {"route_wall_ms": 20.0}},
    }]
    summary = _latency_summary(rows)
    assert summary["native_observer"] == {"n": 1, "mean_ms": 12.5, "median_ms": 12.5, "min_ms": 12.5, "max_ms": 12.5}

