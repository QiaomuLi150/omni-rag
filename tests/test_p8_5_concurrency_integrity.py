"""
Unit and Integration Tests for Milestone P8.5: Serving Concurrency Integrity & Decoupled Lifetimes.
Validates:
1. Client request lifetime vs backend execution lifetime decoupling.
2. Timed-out requests hold execution capacity until actual worker thread termination.
3. Exact queue bounds: active=2, queued=4, 7th rejected with 429.
4. FIFO queue discipline and clean waiter cleanup on timeout/cancellation.
5. Bounded executor sizing matching max_active_requests.
6. Execution metrics exposition in Prometheus format.
"""

import asyncio
import threading
import time
from typing import List
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from api.admission import AdmissionController, global_admission_controller
from api.dependencies import set_search_agent
from api.main import app
from src.agent.schemas import (
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    EvidenceCitation,
    SearchEvidence,
    StopReason,
)


class BlockingMockAgent:
    """Mock agent that can block on a thread event or sleep for exact durations."""

    def __init__(self, delay_sec: float = 0.0, block_event: threading.Event = None):
        self.delay_sec = delay_sec
        self.block_event = block_event
        self.active_count = 0
        self.max_active_seen = 0
        self._lock = threading.Lock()

    def run(self, query: str, optional_filters=None, custom_deadline_seconds=60.0, **kwargs) -> AgentResponse:
        with self._lock:
            self.active_count += 1
            if self.active_count > self.max_active_seen:
                self.max_active_seen = self.active_count

        try:
            if self.block_event is not None:
                self.block_event.wait(timeout=30.0)
            elif self.delay_sec > 0:
                time.sleep(self.delay_sec)
        finally:
            with self._lock:
                self.active_count -= 1

        trace_step = AgentTraceStep(
            step=1,
            action="SEARCH_TEXT",
            reason_code="RETRIEVE_INITIAL",
            latency_ms=25.0,
            candidates_returned=5,
            new_evidence_count=2,
            target_requirement_ids=["r1"],
        )
        trace = AgentTrace(
            agent_run_id="p8_5_test",
            original_query=query,
            steps=[trace_step],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=30.0,
        )
        return AgentResponse(
            agent_run_id="p8_5_test",
            query=query,
            status=AnswerStatus.ANSWERED,
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            answer="Supported answer for P8.5 verification.",
            citations=[EvidenceCitation(citation_id="c1", evidence_id="ev_001", source_name="doc_1")],
            evidence=[SearchEvidence(evidence_id="ev_001", candidate_id="ev_001", source_id="d1", text="text", source_name="doc_1", modality="TEXT")],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
        )


@pytest.fixture(autouse=True)
def reset_p8_5_state():
    global_admission_controller.reset()
    global_admission_controller.max_active_requests = 2
    global_admission_controller.max_queued_requests = 4
    yield
    global_admission_controller.reset()


def test_decoupled_lifetime_timeout_holds_capacity():
    """
    Verifies that when a client request times out (HTTP 504), the execution slot
    remains held by the synchronous worker thread until the worker actually terminates.
    """
    block_event = threading.Event()
    mock_agent = BlockingMockAgent(block_event=block_event)
    set_search_agent(mock_agent)

    async def scenario():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            resp = await client.post(
                "/v1/search",
                json={"query": "Decoupled timeout query"},
                headers={"X-Request-Timeout": "0.1"},
            )
            assert resp.status_code == status.HTTP_504_GATEWAY_TIMEOUT
            assert resp.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED"

            # Crucial Invariant: The worker is still running, so execution capacity is STILL HELD!
            assert global_admission_controller.backend_executions_active == 1
            assert global_admission_controller.timed_out_backend_executions_active == 1

            # Release the backend worker
            block_event.set()
            await asyncio.sleep(0.1)

            # After worker terminates, capacity is released
            assert global_admission_controller.backend_executions_active == 0
            assert global_admission_controller.timed_out_backend_executions_active == 0

    asyncio.run(scenario())


def test_exact_admission_capacity_bounds():
    """
    Verifies exact capacity bounds:
    active=2, queued=4 -> total 6 accepted.
    7th request is deterministically rejected with HTTP 429.
    """
    block_event = threading.Event()
    mock_agent = BlockingMockAgent(block_event=block_event)
    set_search_agent(mock_agent)

    client = TestClient(app)

    # In an async event loop, submit 2 active and 4 queued
    async def scenario():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as ac:
            # 2 active
            t1 = asyncio.create_task(ac.post("/v1/search", json={"query": "q1"}, headers={"X-Request-Timeout": "10.0"}))
            t2 = asyncio.create_task(ac.post("/v1/search", json={"query": "q2"}, headers={"X-Request-Timeout": "10.0"}))
            await asyncio.sleep(0.05)
            assert global_admission_controller.backend_executions_active == 2
            assert global_admission_controller.queued_requests == 0

            # 4 queued
            queued = [
                asyncio.create_task(ac.post("/v1/search", json={"query": f"q{i}"}, headers={"X-Request-Timeout": "10.0"}))
                for i in range(3, 7)
            ]
            await asyncio.sleep(0.05)
            assert global_admission_controller.backend_executions_active == 2
            assert global_admission_controller.queued_requests == 4

            # 7th request must get 429 immediately
            r7 = await ac.post("/v1/search", json={"query": "q7"}, headers={"X-Request-Timeout": "10.0"})
            assert r7.status_code == status.HTTP_429_TOO_MANY_REQUESTS

            # Release workers
            block_event.set()
            r1, r2 = await asyncio.gather(t1, t2)
            q_resps = await asyncio.gather(*queued)

            for r in [r1, r2] + list(q_resps):
                assert r.status_code == status.HTTP_200_OK

            assert global_admission_controller.backend_executions_active == 0
            assert global_admission_controller.queued_requests == 0

    asyncio.run(scenario())


def test_queue_cleanup_on_timeout():
    """Verifies that a queued request that times out removes itself from the queue."""
    async def scenario():
        p1 = await global_admission_controller.acquire()
        p2 = await global_admission_controller.acquire()
        assert global_admission_controller.backend_executions_active == 2

        # 3rd request queues with 0.1s timeout
        timed_out = False
        try:
            await global_admission_controller.acquire(timeout_seconds=0.1)
        except Exception:
            timed_out = True

        assert timed_out
        assert global_admission_controller.queued_requests == 0

        p1.release()
        p2.release()
        assert global_admission_controller.backend_executions_active == 0

    asyncio.run(scenario())


def test_queue_fifo_ordering():
    """Verifies that queued requests acquire execution slots in strict FIFO order."""
    async def scenario():
        p1 = await global_admission_controller.acquire()
        p2 = await global_admission_controller.acquire()

        acquired_order = []

        async def waiter(idx: int):
            permit = await global_admission_controller.acquire()
            acquired_order.append(idx)
            permit.release()

        t1 = asyncio.create_task(waiter(1))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(waiter(2))
        await asyncio.sleep(0.01)
        t3 = asyncio.create_task(waiter(3))
        await asyncio.sleep(0.01)

        assert global_admission_controller.queued_requests == 3

        # Release first slot
        p1.release()
        await asyncio.sleep(0.02)
        # Release second slot
        p2.release()

        await asyncio.gather(t1, t2, t3)
        assert acquired_order == [1, 2, 3]

    asyncio.run(scenario())


def test_bounded_executor_sizing():
    """Verifies that the ThreadPoolExecutor sizing strictly tracks max_active_requests."""
    assert global_admission_controller.executor._max_workers == 2
    global_admission_controller.max_active_requests = 4
    assert global_admission_controller.executor._max_workers == 4


def test_prometheus_metrics_backend_executions_gauges():
    """Verifies that GET /metrics exposes backend_executions_active and timed_out_backend_executions_active."""
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == status.HTTP_200_OK
    text = resp.text

    assert "backend_executions_active" in text
    assert "timed_out_backend_executions_active" in text
    assert "requests_active" in text
    assert "requests_queued" in text
