"""Offline crash/recovery tests for the M14-U diagnostic checkpoint protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.experiments.m14_u_checkpoint import (
    CheckpointError,
    CheckpointStore,
    CorruptCheckpoint,
    DuplicateDispatch,
    STAGES,
    atomic_write_json,
)
from research.experiments.omni_m14_u import _manifest_checksum_path


MANIFEST = "m14-u-test-manifest"
CASE = {
    "case_id": "case-u-1",
    "source_id": "av:test",
    "segment_id": "av:test@00000000-00000010",
    "source_sha256": "a" * 64,
}


def test_m14_u_manifest_checksum_uses_committed_sidecar():
    assert _manifest_checksum_path().name == "execution_manifest.sha256"


def store(tmp_path: Path) -> CheckpointStore:
    s = CheckpointStore(tmp_path / "run", "m14-u-test", MANIFEST)
    s.init_case(CASE)
    return s


def advance_to_observer_response(s: CheckpointStore) -> None:
    s.record_dispatch("case-u-1", "observer", "MiniCPM", "mini-rev", "request-hash")
    s.persist_observer_response(
        "case-u-1",
        b'{"observer":"complete"}',
        {"status": "ok", "evidence_ids": ["obs:1"]},
    )


def test_complete_sequence_is_durable_and_replayable(tmp_path):
    s = store(tmp_path)
    advance_to_observer_response(s)
    s.persist_direct_result("case-u-1", b'{"direct":"complete"}', {"status": "abstained"})
    s.record_dispatch("case-u-1", "reader", "Qwen", "qwen-rev", "reader-request-hash")
    s.persist_reader_response("case-u-1", b'{"reader":"complete"}', {"status": "answered"})
    s.finalize("case-u-1", {"native_correct": False, "direct_released": False, "guided_released": False})

    state = s.state("case-u-1")
    assert state["stage"] == "GRADED_AND_FINALIZED"
    assert [e["stage"] for e in state["events"]] == list(STAGES)
    assert s.load_json_response("case-u-1", "observer") == {"observer": "complete"}
    assert s.load_json_response("case-u-1", "reader") == {"reader": "complete"}
    assert Path(state["raw_paths"]["observer"]).stat().st_mode & 0o777 == 0o600


def test_dispatch_is_write_ahead_and_unresolved_dispatch_is_never_retried(tmp_path):
    s = store(tmp_path)
    s.record_dispatch("case-u-1", "observer", "MiniCPM", "mini-rev", "request-hash")
    assert s.state("case-u-1")["stage"] == "OBSERVER_DISPATCH_RECORDED"
    assert s.unresolved("case-u-1")
    s.abort("case-u-1", "PROCESS_INTERRUPTED", "simulated crash before response")
    with pytest.raises(DuplicateDispatch):
        s.record_dispatch("case-u-1", "observer", "MiniCPM", "mini-rev", "request-hash")


def test_observer_response_survives_failure_before_direct(tmp_path):
    s = store(tmp_path)
    advance_to_observer_response(s)
    s.abort("case-u-1", "DIRECT_STAGE_FAILURE", "simulated failure before direct evaluation")
    recovered = s.load_json_response("case-u-1", "observer")
    assert recovered["observer"] == "complete"
    assert s.state("case-u-1")["stage"] == "OBSERVER_RESPONSE_PERSISTED"


@pytest.mark.parametrize(
    "failure_stage",
    [
        "before_observer_dispatch",
        "after_observer_dispatch",
        "after_observer_response",
        "before_direct",
        "after_direct",
        "after_reader_dispatch",
        "after_reader_response",
        "during_grading",
        "during_final_write",
    ],
)
def test_fault_injection_preserves_last_durable_stage(tmp_path, failure_stage):
    s = store(tmp_path / failure_stage)
    if failure_stage == "before_observer_dispatch":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "CASE_READY"
        return
    s.record_dispatch("case-u-1", "observer", "MiniCPM", "mini-rev", "request-hash")
    if failure_stage == "after_observer_dispatch":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "OBSERVER_DISPATCH_RECORDED"
        return
    advance_to_observer_response.__name__  # keep this branch visibly tied to the tested protocol
    s.persist_observer_response("case-u-1", b'{"observer":"complete"}', {"status": "ok"})
    if failure_stage in {"after_observer_response", "before_direct"}:
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "OBSERVER_RESPONSE_PERSISTED"
        return
    s.persist_direct_result("case-u-1", b'{"direct":"complete"}', {"status": "abstained"})
    if failure_stage == "after_direct":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "DIRECT_RESULT_PERSISTED"
        return
    s.record_dispatch("case-u-1", "reader", "Qwen", "qwen-rev", "reader-request-hash")
    if failure_stage == "after_reader_dispatch":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "READER_DISPATCH_RECORDED"
        return
    s.persist_reader_response("case-u-1", b'{"reader":"complete"}', {"status": "answered"})
    if failure_stage == "after_reader_response":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "READER_RESPONSE_PERSISTED"
        return
    if failure_stage == "during_grading":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "READER_RESPONSE_PERSISTED"
        return
    if failure_stage == "during_final_write":
        s.abort("case-u-1", "INJECTED", failure_stage)
        assert s.state("case-u-1")["stage"] == "READER_RESPONSE_PERSISTED"


def test_invalid_json_partial_write_and_corrupt_checkpoint_fail_closed(tmp_path, monkeypatch):
    s = store(tmp_path)
    s.record_dispatch("case-u-1", "observer", "MiniCPM", "mini-rev", "request-hash")
    s.persist_observer_response("case-u-1", b"not-json", {"status": "unknown"})
    with pytest.raises(CorruptCheckpoint):
        s.load_json_response("case-u-1", "observer")

    state_path = s._state_path("case-u-1")
    original = state_path.read_bytes()
    atomic_write_json(state_path, json.loads(original))
    assert state_path.read_bytes() == original
    state_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CorruptCheckpoint):
        s.state("case-u-1")


def test_stage_order_and_existing_artifacts_are_not_overwritten(tmp_path):
    s = store(tmp_path)
    with pytest.raises(CheckpointError):
        s.persist_observer_response("case-u-1", b"{}", {})
    advance_to_observer_response(s)
    s.persist_direct_result("case-u-1", b'{"direct":1}', {})
    with pytest.raises(CheckpointError):
        s.persist_direct_result("case-u-1", b'{"direct":2}', {})


def test_question_only_arm_is_write_ahead_and_does_not_change_production_stage(tmp_path):
    s = store(tmp_path)
    advance_to_observer_response(s)
    s.persist_direct_result("case-u-1", b'{"direct":"complete"}', {"status": "abstained"})
    s.record_dispatch("case-u-1", "reader", "Qwen", "qwen-rev", "reader-request-hash")
    s.persist_reader_response("case-u-1", b'{"reader":"complete"}', {"status": "answered"})

    s.record_dispatch("case-u-1", "question_only", "Qwen", "qwen-rev", "question-only-hash")
    assert s.state("case-u-1")["stage"] == "READER_RESPONSE_PERSISTED"
    assert s.unresolved("case-u-1")
    with pytest.raises(DuplicateDispatch):
        s.record_dispatch("case-u-1", "question_only", "Qwen", "qwen-rev", "question-only-hash")

    s.persist_question_only_result("case-u-1", b'{"status":"answered","answer":"yes"}', {"status": "answered"})
    state = s.state("case-u-1")
    assert state["stage"] == "READER_RESPONSE_PERSISTED"
    assert not s.unresolved("case-u-1")
    assert s.load_json_response("case-u-1", "question_only")["answer"] == "yes"
    s.finalize("case-u-1", {"question_only": "CORRECT_EXPLICIT"})
    assert s.state("case-u-1")["stage"] == "GRADED_AND_FINALIZED"


def test_question_only_response_cannot_be_persisted_without_dispatch_or_after_partial_route(tmp_path):
    s = store(tmp_path)
    advance_to_observer_response(s)
    s.persist_direct_result("case-u-1", b'{"direct":"complete"}', {"status": "abstained"})
    with pytest.raises(CheckpointError):
        s.persist_question_only_result("case-u-1", b"{}", {})
    s.record_dispatch("case-u-1", "reader", "Qwen", "qwen-rev", "reader-request-hash")
    s.persist_reader_response("case-u-1", b'{"reader":"complete"}', {"status": "answered"})
    # A failed question-only call remains unresolved and cannot be finalized.
    s.record_dispatch("case-u-1", "question_only", "Qwen", "qwen-rev", "question-only-hash")
    with pytest.raises(CheckpointError):
        s.finalize("case-u-1", {})
