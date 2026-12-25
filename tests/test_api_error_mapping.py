"""HTTP status mapping for failures raised inside the search worker."""

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from api.admission import global_admission_controller
from api.dependencies import set_search_agent
from api.main import app


class _RaisingAgent:
    """Test double whose run() raises a prepared exception."""

    def __init__(self, exc: BaseException):
        self.exc = exc

    def run(self, query: str, **kwargs):
        raise self.exc


@pytest.fixture(autouse=True)
def _reset_admission():
    global_admission_controller.reset()
    yield
    global_admission_controller.reset()
    set_search_agent(None)


def test_controller_deadline_error_maps_to_504():
    """The controller's own deadline error must not surface as a 500.

    Its message says "exceeded deadline" in lower case, which the previous
    message-based check did not recognise.
    """
    set_search_agent(_RaisingAgent(TimeoutError("Request req_1 exceeded deadline of 20.0s")))
    resp = TestClient(app).post("/v1/search", json={"query": "anything"}, headers={"X-Request-Timeout": "30"})
    assert resp.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert resp.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED"


def test_unexpected_worker_error_maps_to_500_without_leaking_details():
    set_search_agent(_RaisingAgent(RuntimeError("internal path /mnt/secret/data.bin")))
    resp = TestClient(app, raise_server_exceptions=False).post("/v1/search", json={"query": "anything"})
    assert resp.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    body = resp.json()
    assert body["error_code"] == "AGENT_INTERNAL_ERROR"
    assert "/mnt/secret" not in str(body)


# ---------------------------------------------------------------------------
# The deadline a client may ask for
# ---------------------------------------------------------------------------

import pytest as _pytest

from api.middleware import MAX_CLIENT_DEADLINE_SECONDS, resolve_deadline


@_pytest.mark.parametrize(
    "requested, expected",
    [
        (None, 60.0), ("", 60.0), ("  ", 60.0),
        ("15", 15.0), ("2.5", 2.5),
        ("600", MAX_CLIENT_DEADLINE_SECONDS),
        ("0", 60.0), ("-5", 60.0), ("nan", 60.0), ("inf", 60.0), ("-inf", 60.0), ("soon", 60.0),
    ],
)
def test_client_deadline_is_used_only_when_it_is_a_sane_number(requested, expected):
    assert resolve_deadline(requested, 60.0) == expected


# ---------------------------------------------------------------------------
# Time spent waiting for an admission slot reaches the response
# ---------------------------------------------------------------------------

def test_admission_wait_is_reported_not_overwritten():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from src.agent.schemas import AgentOutcome, AgentResponse, AgentTrace, AnswerStatus, StopReason

    class _SlowAgent:
        def run(self, query, **kwargs):
            time.sleep(0.4)
            return AgentResponse(
                agent_run_id="t", query=query, status=AnswerStatus.ANSWERED, answer="ok",
                stop_reason=StopReason.EVIDENCE_SUFFICIENT, outcome=AgentOutcome.ANSWERED_SUPPORTED,
                controller_sufficient=True, trace=AgentTrace(agent_run_id="t", original_query=query),
                metrics={"timings": {"queue_wait_ms": 0.0, "retrieval_total_ms": 1.0}},
            )

    set_search_agent(_SlowAgent())
    global_admission_controller.max_active_requests = 1
    client = TestClient(app)
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: client.post("/v1/search", json={"query": "q"}).json(), range(2)))
    waits = sorted(r["timings_ms"]["queue_wait_ms"] for r in replies)
    assert waits[0] < 50 and waits[1] > 200, waits
    assert all(r["timings_ms"]["retrieval_total_ms"] == 1.0 for r in replies)
