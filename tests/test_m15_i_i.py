"""CPU-only crash-safety and budget tests for the M15-I-I continuation runner."""

import json
from pathlib import Path

import pytest

from research.experiments import omni_m15_i_i as ii


def _body(dispatch_count=1, typed=False):
    dispatches = []
    for index in range(dispatch_count):
        step = "primary_answer" if index == 0 else "completion_length_repair"
        dispatches.append({
            "authorized_step_id": step,
            "reason": step,
            "terminal_state": "COMPLETED",
            "provider_call_count": 1,
            "reader_input_fingerprint_status": "RECORDED",
            "reader_input_fingerprint": f"fp-{index}",
            "evidence_contract": {"selected_evidence_ids": ["s1"], "delivered_canonical_evidence_ids": ["s1"]},
        })
    return {
        "request_id": "req-1",
        "outcome": "ANSWERED_SUPPORTED",
        "abstained": False,
        "answer": "answer",
        "citations": [{"candidate_id": "s1", "citation_valid": True}],
        "telemetry": {
            "reader_dispatches": dispatches,
            "typed_contract": {"enabled": typed, "status": "answered"},
            "citation_verifier_status": "VERIFIED",
            "rerank_cache_status": "DISABLED",
        },
        "timings_ms": {"total_server_ms": 10.0, "generation_ms": 5.0},
        "usage": {"output_tokens": 4},
    }


def _request(store, request_id="req-1", case_id="case-1", arm="legacy"):
    store.prepare(request_id=request_id, case_id=case_id, case_index=1, arm=arm, request={"query": "q"})
    store.mark_sent(request_id)


def _persist(store, request_id="req-1", body=None):
    store.persist_response(request_id, response_bytes=b'{"ok":true}', body=body or _body(), http_status=200, elapsed_ms=1.0)
    store.attach_safe_row(request_id, {"request_id": request_id, "case_id": "case-1", "arm": "legacy", "state": ii.STATE_RESPONSE_DURABLE})


def test_successful_pair_is_durable_and_resume_does_not_replay(tmp_path):
    store = ii.CrashSafeEvaluationStore(tmp_path / "state")
    for arm in ("legacy", "typed"):
        request_id = f"{arm}-1"
        store.prepare(request_id=request_id, case_id="case-1", case_index=1, arm=arm, request={"query": "q", "arm": arm})
        store.mark_sent(request_id)
        store.persist_response(request_id, response_bytes=b"{}", body=_body(1, arm == "typed"), http_status=200, elapsed_ms=1.0)
        store.attach_safe_row(request_id, {"request_id": request_id, "case_id": "case-1", "arm": arm, "state": ii.STATE_RESPONSE_DURABLE})
    store.mark_pair_complete("case-1", ["legacy-1", "typed-1"])
    restarted = ii.CrashSafeEvaluationStore(tmp_path / "state")
    assert restarted.recover() == {"uncertain_request_ids": [], "recovered_pair_completions": 0}
    assert restarted.pair_complete("case-1")
    assert {row["request_id"] for row in restarted.safe_rows()} == {"legacy-1", "typed-1"}


@pytest.mark.parametrize("stage", ["after_request_intent", "after_request_sent", "after_response_receipt", "before_response_persistence"])
def test_pre_durable_failures_become_uncertain_and_are_not_replayed(tmp_path, stage):
    fired = {"value": False}

    def fail_once(current):
        if current == stage and not fired["value"]:
            fired["value"] = True
            raise ii.InjectedCrash(stage)

    store = ii.CrashSafeEvaluationStore(tmp_path / stage, fault_hook=fail_once)
    with pytest.raises(ii.InjectedCrash):
        _request(store)
        if stage in {"after_response_receipt", "before_response_persistence"}:
            store.persist_response("req-1", response_bytes=b"{}", body=_body(), http_status=200, elapsed_ms=1.0)
    restarted = ii.CrashSafeEvaluationStore(tmp_path / stage)
    recovery = restarted.recover()
    assert recovery["uncertain_request_ids"] == ["req-1"]
    assert restarted.get("req-1")["state"] == ii.STATE_OUTCOME_UNCERTAIN
    assert restarted.get("req-1")["response"] is None


def test_crash_after_response_persistence_and_before_pair_update_recovers_pair(tmp_path):
    store = ii.CrashSafeEvaluationStore(tmp_path / "state")
    for arm in ("legacy", "typed"):
        request_id = f"{arm}-1"
        store.prepare(request_id=request_id, case_id="case-1", case_index=1, arm=arm, request={"query": "q"})
        store.mark_sent(request_id)
        store.persist_response(request_id, response_bytes=b"{}", body=_body(), http_status=200, elapsed_ms=1.0)
        store.attach_safe_row(request_id, {"request_id": request_id, "case_id": "case-1", "arm": arm})

    def crash(stage):
        if stage == "before_pair_completion":
            raise ii.InjectedCrash(stage)

    crashing = ii.CrashSafeEvaluationStore(tmp_path / "state", fault_hook=crash)
    with pytest.raises(ii.InjectedCrash):
        crashing.mark_pair_complete("case-1", ["legacy-1", "typed-1"])
    restarted = ii.CrashSafeEvaluationStore(tmp_path / "state")
    assert restarted.recover()["recovered_pair_completions"] == 1
    assert restarted.pair_complete("case-1")


def test_response_persistence_keeps_exact_body_and_request_association(tmp_path):
    store = ii.CrashSafeEvaluationStore(tmp_path / "state")
    _request(store)
    raw = b'{"request_id":"req-1","answer":"a"}'
    store.persist_response("req-1", response_bytes=raw, body={"request_id": "req-1", "answer": "a"}, http_status=200, elapsed_ms=2.5)
    record = store.get("req-1")
    assert record["state"] == ii.STATE_RESPONSE_DURABLE
    assert record["response"]["response_sha256"] == ii._bytes_digest(raw)
    assert record["request_sha256"] == ii._digest({"query": "q"})
    assert record["response"]["body"]["request_id"] == "req-1"


def test_generation_budget_distinguishes_repair_and_rejects_third_dispatch():
    within = ii._generation_accounting(_body(2))
    exceeded = ii._generation_accounting(_body(3))
    assert within["logical_reader_dispatches"] == 2
    assert within["repair_dispatches"] == 1
    assert within["budget_status"] == "WITHIN_CAP"
    assert exceeded["budget_status"] == "VIOLATION"
    assert "APPLICATION_READER_DISPATCH_CAP_EXCEEDED" in exceeded["budget_violations"]


def test_continuation_manifest_is_gold_blind_and_excludes_four_consumed_cases(tmp_path):
    manifest = ii._build_continuation_manifest()
    assert manifest["source_manifest_sha256"] == ii.ORIGINAL_MANIFEST_SHA
    assert manifest["remaining_population"] == 96
    assert len(manifest["consumed_m15_i_h_case_ids"]) == 4
    assert len(manifest["cases"]) == 96
    assert not any(ii._gold_fields(row) for row in manifest["cases"])


def test_scoped_chunk_citation_matches_authorized_base_source():
    body = {
        "outcome": "ANSWERED_SUPPORTED",
        "citations": [{"candidate_id": "m15i_hotpotqa_dev:hotpot_source_x#c1", "citation_valid": True}],
        "telemetry": {
            "evidence_candidate_ids": ["hotpot_source_x"],
            "reader_dispatches": [{
                "evidence_contract": {
                    "authorized_source_ids": ["hotpot_source_x"],
                    "selected_evidence_ids": ["hotpot_source_x"],
                    "delivered_canonical_evidence_ids": ["hotpot_source_x"],
                }
            }],
        },
    }
    audit = ii.ih._citation_audit(
        body,
        {"target_ids": ["hotpot_source_x"]},
        "normal_rag",
    )
    assert audit["authorized_citation_count"] == 1
    assert audit["unauthorized_citation_count"] == 0


def test_orphaned_gateway_attempt_is_fenced_without_response_reconstruction(tmp_path):
    private_dirs = {arm: tmp_path / arm for arm in ("legacy", "typed")}
    private_dirs["legacy"].mkdir()
    (private_dirs["legacy"] / "m15ii_001_legacy_normal_rag.json").write_text("not read", encoding="utf-8")
    store = ii.CrashSafeEvaluationStore(tmp_path / "state")
    fenced = ii._fence_orphaned_gateway_attempts(
        store,
        [{"case_id": "case-1", "request": {"query": "q"}}],
        private_dirs,
    )
    assert fenced == ["m15ii_001_legacy_normal_rag"]
    record = store.get(fenced[0])
    assert record["state"] == ii.STATE_OUTCOME_UNCERTAIN
    assert record["response"] is None
    assert record["safe_row"] is None
