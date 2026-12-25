"""M12-C CPU-only cancellation, deadline and admission fault injection."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

import pytest
import httpx

from api.admission import AdmissionController
from api.omni_app import create_app
from api.routes.omni import MultiExecutor
from api.admission import global_admission_controller
from bench.omni_multi_fakes import ExtractiveReader, FakeDocumentBackend, build_stack
from src.omni.execution import ExecutionContext, ExecutionStopped
from src.omni.multichannel import MultiConfig, call_with_timeout


def both(handles):
    return [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture", "lectures": handles.lecture_ids}]


def test_cancelled_queued_request_does_not_consume_or_leak_a_permit():
    asyncio.run(_cancelled_queued_request_does_not_consume_or_leak_a_permit())


async def _cancelled_queued_request_does_not_consume_or_leak_a_permit():
    controller = AdmissionController(max_active_requests=1, max_queued_requests=1)
    active = await controller.acquire()
    queued = asyncio.create_task(controller.acquire(timeout_seconds=2.0))
    await asyncio.sleep(0)
    assert controller.queued_requests == 1
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert controller.queued_requests == 0
    active.release()
    next_permit = await controller.acquire(timeout_seconds=0.2)
    next_permit.release()
    assert controller.backend_executions_active == 0


def test_cancellation_during_retrieval_blocks_observer_and_reader(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class BlockedDocument(FakeDocumentBackend):
        def __call__(self, *args, **kwargs):
            entered.set()
            assert release.wait(5.0), "test did not release fake retrieval"
            return super().__call__(*args, **kwargs)

    runner, handles = build_stack(tmp_path, config=MultiConfig(retrieval_timeout_s=5.0, observer_timeout_s=1.0, reader_timeout_s=1.0), doc=BlockedDocument())
    context = ExecutionContext("m12-c-retrieval", 10.0)
    result = {}

    def work():
        try:
            result["value"] = runner.run("hash table board", both(handles), "m12-c-retrieval", 10.0, execution=context)
        except BaseException as exc:  # the request is expected to stop locally
            result["error"] = exc

    thread = threading.Thread(target=work)
    thread.start()
    # The old zero-delay fake could finish before cancellation was requested.
    # Hold retrieval until cancellation is set, rather than racing the scheduler.
    try:
        assert entered.wait(2.0), "fake retrieval did not start"
        context.cancel("client_cancelled")
    finally:
        release.set()
    thread.join(2.0)
    handles.close()
    assert isinstance(result.get("error"), ExecutionStopped)
    assert not handles.reader.prompts
    assert not handles.transport.requests
    assert context.snapshot()["downstream_dispatches"] == {}


def test_live_funnel_trace_distinguishes_stages_without_copying_source_or_answer_text(tmp_path):
    runner, handles = build_stack(tmp_path)
    try:
        result = runner.run("hash table board", both(handles), "m12-funnel", 60.0, execution=ExecutionContext("m12-funnel", 60.0))
        funnel = result["evidence_funnel"]
        assert set(funnel) == {"schema", "retrieval", "selection", "native_observation", "reader_input", "raw_answer", "guarded_answer", "evidence_diagnostic"}
        assert funnel["retrieval"]["channels"]["document"]["candidate_count"] >= 1
        assert isinstance(funnel["selection"]["selected_entry_ids"], list)
        assert set(funnel["reader_input"]) >= {"delivered_entry_ids", "text_block_count", "media_count"}
        assert set(funnel["raw_answer"]) >= {"present", "chars", "reader_status"}
        assert set(funnel["guarded_answer"]) >= {"present", "chars", "outcome_code", "withheld_count", "invalid_citation_count"}
        encoded = json.dumps(funnel)
        assert "Hash table maintenance" not in encoded
        assert (not result["answer_raw"]) or result["answer_raw"] not in encoded
    finally:
        handles.close()


class BlockingObserver:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def observe(self, candidate, question, timeout_s):
        self.started.set()
        self.release.wait(5.0)
        raise RuntimeError("released after local cancellation")


def test_cancellation_during_observation_prevents_final_reader_and_accounts_late_call(tmp_path):
    observer = BlockingObserver()
    runner, handles = build_stack(tmp_path, observer=observer, config=MultiConfig(observer_timeout_s=5.0, reader_timeout_s=1.0))
    context = ExecutionContext("m12-c-observer", 60.0)
    result = {}

    def work():
        try:
            result["value"] = runner.run("hash table board", both(handles), "m12-c-observer", 60.0, execution=context)
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=work)
    thread.start()
    assert observer.started.wait(10.0)
    context.cancel("client_cancelled")
    thread.join(2.0)
    assert isinstance(result.get("error"), ExecutionStopped)
    assert not handles.reader.prompts
    assert context.snapshot()["downstream_dispatches"].get("observer") == 1
    assert context.snapshot()["remote_cancellation"] == "unconfirmed"
    observer.release.set()
    deadline = time.monotonic() + 2.0
    while context.snapshot()["outstanding_local_calls"] and time.monotonic() < deadline:
        time.sleep(0.01)
    handles.close()
    assert context.snapshot()["outstanding_local_calls"] == 0


def test_deadline_before_reader_dispatch_and_late_provider_result_cannot_complete_request():
    context = ExecutionContext("m12-c-reader", 5.0)
    started = threading.Event()
    release = threading.Event()

    def provider():
        started.set()
        release.wait(2.0)
        return {"answer": "late"}

    status, value = call_with_timeout(provider, 0.02, context, "final_reader")
    assert status == "timeout" and value is None
    assert context.snapshot()["downstream_dispatches"] == {"final_reader": 1}
    context.cancel("deadline")
    assert context.terminal("deadline_exceeded") is True
    release.set()
    deadline = time.monotonic() + 2.0
    while context.snapshot()["outstanding_local_calls"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert context.terminal("answered") is False
    assert context.snapshot()["terminal_status"] == "deadline_exceeded"


def test_final_reader_timeout_is_failure_and_cannot_produce_a_success_answer(tmp_path):
    runner, handles = build_stack(tmp_path, config=MultiConfig(reader_timeout_s=0.02), reader=ExtractiveReader(delay_s=0.2))
    context = ExecutionContext("m12-c-reader-timeout", 60.0)
    try:
        result = runner.run("How many slots does the hash table on the board have, and when should the table be resized?", both(handles), "m12-c-reader-timeout", 60.0, execution=context)
        assert result["outcome"] == "failed" and result["answer"] is None
        assert result["reader_calls"][-1]["stage"] == "final_reader" and result["reader_calls"][-1]["status"] == "timeout"
        assert context.snapshot()["terminal_status"] == "downstream_timeout"
        assert context.snapshot()["downstream_dispatches"] == {"observer": 1, "final_reader": 1}
        deadline = time.monotonic() + 2.0
        while context.snapshot()["outstanding_local_calls"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert context.snapshot()["outstanding_local_calls"] == 0
    finally:
        handles.close()


def test_concurrent_independent_downstream_outcomes_do_not_cross_cancel():
    contexts = [ExecutionContext(f"m12-c-concurrent-{i}", 5.0) for i in range(3)]
    release = threading.Event()

    def ok():
        return "ok"

    def failed():
        raise ValueError("mock provider failure")

    def slow():
        release.wait(2.0)
        return "late"

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(call_with_timeout, ok, 0.5, contexts[0], "reader"),
                   pool.submit(call_with_timeout, failed, 0.5, contexts[1], "observer"),
                   pool.submit(call_with_timeout, slow, 0.02, contexts[2], "reader")]
        statuses = [f.result() for f in futures]
    assert [status for status, _ in statuses] == ["ok", "error", "timeout"]
    assert contexts[0].snapshot()["downstream_dispatches"] == {"reader": 1}
    assert contexts[1].snapshot()["downstream_dispatches"] == {"observer": 1}
    assert contexts[2].snapshot()["downstream_dispatches"] == {"reader": 1}
    contexts[0].cancel("client_cancelled")
    assert not contexts[1].cancelled and not contexts[2].cancelled
    release.set()


def test_cancelled_request_cannot_reuse_another_requests_authorized_evidence(tmp_path):
    private_a = {"candidate_id": "tenant_a_secret", "source_id": "tenant-a", "page_number": 1, "modality": "TEXT", "image_path": None, "text": "Tenant alpha secret is 17."}
    private_b = {"candidate_id": "tenant_b_secret", "source_id": "tenant-b", "page_number": 1, "modality": "TEXT", "image_path": None, "text": "Tenant beta secret is 29."}
    doc_a = FakeDocumentBackend(scopes={"tenant-a": [private_a]})
    runner_a, handles_a = build_stack(tmp_path / "a", doc=doc_a, reader=ExtractiveReader(), doc_scopes=("tenant-a",))
    cancelled = ExecutionContext("m12-c-tenant-a", 30.0)
    cancelled.cancel("client_cancelled")
    try:
        with pytest.raises(ExecutionStopped):
            runner_a.run("What is the alpha secret?", [{"channel": "document", "corpus_scope": "tenant-a"}], "m12-c-tenant-a", 30.0, execution=cancelled)
        assert not doc_a.calls and not handles_a.reader.prompts
    finally:
        handles_a.close()

    doc_b = FakeDocumentBackend(scopes={"tenant-b": [private_b]})
    runner_b, handles_b = build_stack(tmp_path / "b", doc=doc_b, reader=ExtractiveReader(), doc_scopes=("tenant-b",))
    try:
        result = runner_b.run("What is the beta secret?", [{"channel": "document", "corpus_scope": "tenant-b"}], "m12-c-tenant-b", 30.0, execution=ExecutionContext("m12-c-tenant-b", 30.0))
        assert "29" in result["answer"] and "17" not in result["answer"]
        assert all("tenant-a" not in prompt.lower() for prompt in handles_b.reader.prompts)
    finally:
        handles_b.close()


def test_mixed_terminal_outcomes_restore_all_admission_capacity():
    asyncio.run(_mixed_terminal_outcomes_restore_all_admission_capacity())


async def _mixed_terminal_outcomes_restore_all_admission_capacity():
    controller = AdmissionController(max_active_requests=2, max_queued_requests=4)

    async def one(delay: float, cancel: bool = False):
        permit = await controller.acquire(timeout_seconds=1.0)
        try:
            await asyncio.sleep(delay)
            if cancel:
                raise asyncio.CancelledError
        finally:
            permit.release()

    tasks = [asyncio.create_task(one(0.01)), asyncio.create_task(one(0.02)), asyncio.create_task(one(0.03, True)), asyncio.create_task(one(0.01))]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert any(isinstance(r, asyncio.CancelledError) for r in results)
    assert controller.backend_executions_active == 0
    assert controller.queued_requests == 0


def test_actual_omni_route_deadline_expires_before_fake_retrieval_dispatch(tmp_path):
    runner, handles = build_stack(tmp_path, doc=FakeDocumentBackend(delay_s=0.2))
    global_admission_controller.reset()
    class DelayedDispatchExecutor(MultiExecutor):
        def run(self, q, request_id, deadline_s, execution=None):
            time.sleep(0.05)
            return super().run(q, request_id, deadline_s, execution=execution)

    app = create_app(executors={"multi": DelayedDispatchExecutor(lambda: runner)}, load_env=False)
    body = {"backend": "multi", "query": "hash table board", "channels": both(handles)}

    async def request_and_drain():
        import httpx2

        transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.post("/v1/omni/ask", json=body, headers={"X-Request-Timeout": "0.01"})
            deadline = time.monotonic() + 1.0
            while global_admission_controller.backend_executions_active and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            return response

    try:
        response = asyncio.run(request_and_drain())
        assert response.status_code == 504 and response.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
        assert handles.doc.calls == [] and handles.reader.prompts == [] and handles.transport.requests == []
        assert global_admission_controller.backend_executions_active == 0
    finally:
        handles.close()
        global_admission_controller.reset()


def test_actual_omni_route_client_disconnect_cancels_local_work_and_releases_permit(tmp_path):
    asyncio.run(_actual_omni_route_client_disconnect_cancels_local_work_and_releases_permit(tmp_path))


async def _actual_omni_route_client_disconnect_cancels_local_work_and_releases_permit(tmp_path):
    runner, handles = build_stack(tmp_path, doc=FakeDocumentBackend(delay_s=0.25))
    global_admission_controller.reset()
    app = create_app(executors={"multi": MultiExecutor(lambda: runner)}, load_env=False)
    body = {"backend": "multi", "query": "hash table board", "channels": both(handles)}
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            task = asyncio.create_task(client.post("/v1/omni/ask", json=body))
            deadline = time.monotonic() + 2.0
            while not handles.doc.calls and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert handles.doc.calls
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        deadline = time.monotonic() + 3.0
        while global_admission_controller.backend_executions_active and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert not handles.reader.prompts and not handles.transport.requests
        assert global_admission_controller.backend_executions_active == 0
        assert global_admission_controller.timed_out_backend_executions_active == 0
    finally:
        handles.close()
        global_admission_controller.reset()
