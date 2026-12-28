"""CPU-only M15-G4 dispatch fencing and accounting tests."""

from __future__ import annotations

import threading

import pytest

from research.experiments import omni_m15_g3 as g3
from src.agent.schemas import SearchEvidence
from src.gateway.base import GenerationResult
from src.gateway.dispatch_fence import DispatchFenceError, DispatchLedger, DispatchState
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


def test_provider_accounting_separates_generation_from_embedding_and_reranker():
    calls = [
        {"url": "http://embedding/v1/embeddings"},
        {"url": "http://reranker/v1/rerank"},
        {"url": "http://reranker/v2/rerank"},
        {"url": "http://generation/v1/chat/completions"},
        {"url": "http://reranker/v1/score"},
    ]
    assert [g3._provider_call_kind(call) for call in calls] == ["embedding", "reranker", "reranker", "generation", "reranker"]
    assert sum(g3._provider_call_kind(call) == "generation" for call in calls) == 1


def test_ledger_requires_authorization_and_rejects_same_logical_step_after_failure():
    ledger = DispatchLedger("req-a", total_budget=2)
    with pytest.raises(DispatchFenceError) as unauthorized:
        ledger.reserve("final_reader", "QWEN_TEXT", "primary")
    assert unauthorized.value.code == "UNAUTHORIZED_STEP"
    ledger.authorize("final_reader", "QWEN_TEXT", "primary", reason="answer", max_dispatches=1)
    with pytest.raises(RuntimeError):
        ledger.invoke("final_reader", "QWEN_TEXT", "primary", lambda: (_ for _ in ()).throw(RuntimeError("send failed")))
    with pytest.raises(DispatchFenceError) as duplicate:
        ledger.reserve("final_reader", "QWEN_TEXT", "primary")
    assert duplicate.value.code == "DUPLICATE_LOGICAL_STEP"
    snapshot = ledger.snapshot()
    assert snapshot["physical_dispatch_count"] == 1
    assert snapshot["unresolved_generation_count"] == 1
    assert snapshot["physical_dispatches"][0]["state"] == DispatchState.FAILED_AFTER_SEND.value


def test_concurrent_reservations_of_one_logical_step_are_atomic():
    ledger = DispatchLedger("req-concurrent", total_budget=2)
    ledger.authorize("reader", "QWEN_TEXT", "step", reason="one", max_dispatches=1)
    barrier = threading.Barrier(2)
    outcomes = []

    def attempt():
        barrier.wait()
        try:
            outcomes.append(("ok", ledger.reserve("reader", "QWEN_TEXT", "step").dispatch_id))
        except DispatchFenceError as exc:
            outcomes.append(("error", exc.code))

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(kind for kind, _value in outcomes) == ["error", "ok"]
    assert ledger.snapshot()["physical_dispatch_count"] == 1


def test_budget_and_deadline_are_checked_before_outbound_function():
    calls = []
    ledger = DispatchLedger("req-budget", total_budget=1)
    ledger.authorize("reader", "QWEN_TEXT", "primary", reason="answer")
    ledger.invoke("reader", "QWEN_TEXT", "primary", lambda: calls.append("sent"))
    ledger.authorize("repair", "QWEN_TEXT", "repair", reason="explicit repair")
    with pytest.raises(DispatchFenceError) as exhausted:
        ledger.invoke("repair", "QWEN_TEXT", "repair", lambda: calls.append("unauthorized"))
    assert exhausted.value.code == "REQUEST_BUDGET_EXHAUSTED"
    assert calls == ["sent"]


def test_local_cancellation_blocks_new_dispatch_and_marks_remote_state_unconfirmed():
    ledger = DispatchLedger("req-cancel", total_budget=2)
    ledger.authorize("reader", "QWEN_TEXT", "primary", reason="answer")
    record = ledger.reserve("reader", "QWEN_TEXT", "primary")
    ledger.start(record.dispatch_id)
    assert ledger.cancel("client_disconnect") is True
    assert ledger.cancel("second_cancel") is False
    with pytest.raises(DispatchFenceError) as blocked:
        ledger.reserve("repair", "QWEN_TEXT", "repair")
    assert blocked.value.code == "REQUEST_TERMINAL"
    snapshot = ledger.snapshot()
    assert snapshot["remote_cancellation"] == "unconfirmed"
    assert snapshot["physical_dispatches"][0]["state"] == DispatchState.CANCELLED.value


def test_late_provider_result_cannot_complete_cancelled_dispatch():
    ledger = DispatchLedger("req-late", total_budget=1)
    ledger.authorize("reader", "QWEN_TEXT", "primary", reason="answer")
    started = threading.Event()
    release = threading.Event()
    result = {}

    def work():
        try:
            ledger.invoke("reader", "QWEN_TEXT", "primary", lambda: (started.set(), release.wait(1.0), "late")[2])
        except DispatchFenceError as exc:
            result["code"] = exc.code

    thread = threading.Thread(target=work)
    thread.start()
    assert started.wait(1.0)
    ledger.cancel("deadline")
    release.set()
    thread.join(2.0)
    assert result["code"] == "LATE_RESULT"
    assert ledger.snapshot()["physical_dispatches"][0]["state"] == DispatchState.CANCELLED.value


class _FakeGateway:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return GenerationResult("supported answer [e1]", "fake-qwen", "fake", "stop", 10, 4, 1.0, f"gen-{len(self.calls)}")


def _bare_generation_controller(gateway):
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.gateway = gateway
    controller.max_model_calls = 1
    controller.max_image_pages = 1
    controller.max_generation_tokens = 128
    controller.calculation_prompt = "never"
    return controller


def test_controller_generation_uses_one_fenced_authorized_step():
    gateway = _FakeGateway()
    controller = _bare_generation_controller(gateway)
    ledger = DispatchLedger("req-controller", total_budget=1)
    evidence = [SearchEvidence("e1", "e1", "doc", "doc", "TEXT", text="supported answer", citation_token="[e1]")]
    answer, meta = controller._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, evidence, 30.0, dispatch_ledger=ledger)
    assert answer == "supported answer [e1]"
    assert len(gateway.calls) == 1
    snapshot = ledger.snapshot()
    assert snapshot["authorized_step_count"] == 1
    assert snapshot["physical_dispatch_count"] == 1
    assert snapshot["completed_generation_count"] == 1


def test_distinct_authorized_steps_preserve_legitimate_multistage_workflows():
    ledger = DispatchLedger("req-multistage", total_budget=2)
    ledger.authorize("perception", "MINICPM_AUDIO", "observe", reason="authorized perception")
    ledger.authorize("final_reader", "QWEN_TEXT", "answer", reason="authorized answer")
    ledger.invoke("perception", "MINICPM_AUDIO", "observe", lambda: "observation")
    ledger.invoke("final_reader", "QWEN_TEXT", "answer", lambda: "answer")
    snapshot = ledger.snapshot()
    assert snapshot["physical_dispatch_count"] == 2
    assert [row["authorized_step_id"] for row in snapshot["physical_dispatches"]] == ["observe", "answer"]
