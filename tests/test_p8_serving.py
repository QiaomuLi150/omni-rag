"""
Test Suite for Milestone P8: Production Serving, Admission Control & Observability.
Covers HTTP contracts, admission limits, backpressure, deadlines, health endpoints,
citation invariants, public traces, and Prometheus metrics.
"""

import asyncio
import time
from typing import List
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from api.admission import AdmissionController, global_admission_controller
from api.dependencies import set_search_agent
from api.main import app
from api.observability import metrics_registry
from api.schemas import SearchResponse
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
from src.gateway.model_gateway import ModelUnavailableError


class MockSearchAgent:
    """Configurable mock agent for fast unit testing of API gateway behavior."""

    def __init__(
        self,
        outcome: AgentOutcome = AgentOutcome.ANSWERED_SUPPORTED,
        status_val: AnswerStatus = AnswerStatus.ANSWERED,
        controller_sufficient: bool = True,
        delay_sec: float = 0.0,
        fail_with_model_unavailable: bool = False,
        citations: List[EvidenceCitation] = None,
        evidence: List[SearchEvidence] = None,
    ):
        self.outcome = outcome
        self.status_val = status_val
        self.controller_sufficient = controller_sufficient
        self.delay_sec = delay_sec
        self.fail_with_model_unavailable = fail_with_model_unavailable
        self.citations = citations or [
            EvidenceCitation(
                citation_id="c1",
                evidence_id="ev_001",
                source_name="MED-3626",
            )
        ]
        self.evidence = evidence or [
            SearchEvidence(
                evidence_id="ev_001",
                candidate_id="ev_001",
                source_id="MED-3626",
                text="IAEA consultation on diagnostic medical exposure: awareness, appropriateness, audit.",
                source_name="MED-3626",
                modality="TEXT",
                reranker_score=0.95,
            )
        ]

    def run(self, query: str, filters=None, agent_run_id="test_run", deadline_sec=60.0) -> AgentResponse:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.fail_with_model_unavailable:
            raise ModelUnavailableError("Model server :8003 connection refused")

        trace_step = AgentTraceStep(
            step=1,
            action="SEARCH_TEXT",
            reason_code="RETRIEVE_INITIAL",
            latency_ms=120.5,
            candidates_returned=10,
            new_evidence_count=5,
            target_requirement_ids=["r1"],
        )
        trace = AgentTrace(
            agent_run_id=agent_run_id,
            original_query=query,
            steps=[trace_step],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value if self.controller_sufficient else StopReason.ABSTENTION_REQUESTED.value,
            total_latency_ms=150.0,
        )

        return AgentResponse(
            agent_run_id=agent_run_id,
            query=query,
            status=self.status_val,
            outcome=self.outcome,
            controller_sufficient=self.controller_sufficient,
            answer="The 3 As are awareness, appropriateness, and audit." if self.controller_sufficient else "Insufficient evidence found in corpus.",
            citations=self.citations if self.controller_sufficient else [],
            evidence=self.evidence,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT if self.controller_sufficient else StopReason.ABSTENTION_REQUESTED,
            trace=trace,
        )


@pytest.fixture(autouse=True)
def reset_state():
    """Resets admission controller and metrics before each test."""
    global_admission_controller.reset()
    global_admission_controller.max_active_requests = 8
    global_admission_controller.max_queued_requests = 16
    set_search_agent(MockSearchAgent())
    yield


def test_health_live():
    """Verifies GET /health/live returns HTTP 200 with ok status."""
    client = TestClient(app)
    resp = client.get("/health/live")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


@pytest.mark.serving
def test_health_ready_live_system():
    """Verifies GET /health/ready returns 200 when microservices are healthy."""
    client = TestClient(app)
    resp = client.get("/health/ready")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["ready"] is True
    assert "qdrant" in data["dependencies"]
    assert "embedding" in data["dependencies"]
    assert "reranker" in data["dependencies"]
    assert "generation" in data["dependencies"]


def test_search_validation_empty_query():
    """Verifies that empty or whitespace queries fail with HTTP 422."""
    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": ""})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    data = resp.json()
    assert data["error_code"] == "INVALID_REQUEST"

    resp2 = client.post("/v1/search", json={"query": "   \n\t  "})
    assert resp2.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_search_validation_query_too_long():
    """Verifies that queries exceeding 2000 characters fail with HTTP 422."""
    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "A" * 2001})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    data = resp.json()
    assert data["error_code"] == "INVALID_REQUEST"


def test_search_successful_supported_answer():
    """Verifies successful search response schema, timings, and usage."""
    client = TestClient(app)
    req_body = {
        "query": "According to IAEA, what are the 3 As of justification?",
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_req_001"})
    assert resp.status_code == status.HTTP_200_OK
    assert resp.headers.get("X-Request-ID") == "test_req_001"

    data = resp.json()
    parsed = SearchResponse(**data)
    assert parsed.request_id == "test_req_001"
    assert parsed.status == "ANSWERED"
    assert parsed.outcome == "ANSWERED_SUPPORTED"
    assert parsed.controller_sufficient is True
    assert len(parsed.citations) > 0
    assert len(parsed.evidence) > 0
    assert len(parsed.public_action_trace) == 1

    # Verify latency decomposition
    assert "queue_wait_ms" in parsed.timings_ms
    assert "agent_execution_ms" in parsed.timings_ms
    assert "total_server_ms" in parsed.timings_ms


def test_search_safe_abstention_returns_http_200():
    """Verifies that safe abstentions return HTTP 200 with controller_sufficient=False."""
    mock_agent = MockSearchAgent(
        outcome=AgentOutcome.ABSTAINED_NO_EVIDENCE,
        status_val=AnswerStatus.INSUFFICIENT_EVIDENCE,
        controller_sufficient=False,
    )
    set_search_agent(mock_agent)

    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "What is the secret cure for aluminum toxicity?"})
    assert resp.status_code == status.HTTP_200_OK

    data = resp.json()
    assert data["outcome"] == "ABSTAINED_NO_EVIDENCE"
    assert data["controller_sufficient"] is False
    assert len(data["citations"]) == 0
    assert "Insufficient evidence" in data["answer"]


def test_citation_contract_preserved_through_api():
    """Verifies that citations map strictly to returned evidence."""
    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "test query"})
    data = resp.json()

    evidence_ids = {e["candidate_id"] for e in data["evidence"]}
    for c in data["citations"]:
        assert c["evidence_id"] in evidence_ids, f"Citation {c['evidence_id']} not found in evidence!"


def test_public_trace_no_cot_leakage():
    """Verifies that public trace contains only safe fields and zero reasoning text."""
    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "test query", "request_options": {"include_trace": True}})
    data = resp.json()

    assert len(data["public_action_trace"]) > 0
    for step in data["public_action_trace"]:
        # Safe keys
        assert "step" in step
        assert "action" in step
        assert "latency_ms" in step
        # Forbidden keys
        assert "chain_of_thought" not in step
        assert "prompt" not in step
        assert "reasoning" not in step
        assert "raw_thought" not in step


def test_no_server_filesystem_path_leakage():
    """Verifies that absolute filesystem paths (/mnt/example/...) are stripped from responses."""
    agent_with_paths = MockSearchAgent()
    agent_with_paths.evidence = [
        SearchEvidence(
            evidence_id="ev_002",
            candidate_id="ev_002",
            source_id="file.txt",
            text="Document stored at /mnt/example/user/My___Proj/data/secret.pdf",
            source_name="/mnt/example/user/My___Proj/file.txt",
            modality="TEXT",
        )
    ]
    set_search_agent(agent_with_paths)

    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "path test"})
    content = resp.text
    assert "/mnt/example/" not in content
    assert "/home/" not in content


def test_admission_control_backpressure_rejection():
    """Verifies that exceeding max_active + max_queued triggers HTTP 429."""
    # Set tight limits: max 1 active, max 1 queued
    global_admission_controller.max_active_requests = 1
    global_admission_controller.max_queued_requests = 1

    # Use an agent that sleeps to hold the slot
    slow_agent = MockSearchAgent(delay_sec=0.2)
    set_search_agent(slow_agent)

    client = TestClient(app)

    async def run_concurrent():
        # First request acquires active slot (1/1)
        p1 = await global_admission_controller.acquire()
        # Second request enqueues in waiting slot (1/1)
        wait_task = asyncio.create_task(global_admission_controller.acquire())
        await asyncio.sleep(0.01)

        # Third request exceeds queue limit -> must raise AdmissionRejectedError (HTTP 429)
        with pytest.raises(Exception) as excinfo:
            await global_admission_controller.acquire()
        assert "capacity" in str(excinfo.value).lower()

        # Release p1 so wait_task finishes
        p1.release()
        p2 = await wait_task
        p2.release()

    asyncio.run(run_concurrent())


def test_deadline_timeout_maps_to_http_504():
    """Verifies that exceeding request deadline returns HTTP 504."""
    slow_agent = MockSearchAgent(delay_sec=1.5)
    set_search_agent(slow_agent)

    client = TestClient(app)
    # Set tight deadline via header: 0.1s
    resp = client.post(
        "/v1/search",
        json={"query": "timeout test"},
        headers={"X-Request-Timeout": "0.1"},
    )
    assert resp.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    data = resp.json()
    assert data["error_code"] == "REQUEST_DEADLINE_EXCEEDED"


def test_dependency_unavailable_maps_to_http_503():
    """Verifies that ModelUnavailableError maps cleanly to HTTP 503."""
    broken_agent = MockSearchAgent(fail_with_model_unavailable=True)
    set_search_agent(broken_agent)

    client = TestClient(app)
    resp = client.post("/v1/search", json={"query": "broken model test"})
    assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    data = resp.json()
    assert data["error_code"] == "DEPENDENCY_UNAVAILABLE"


def test_prometheus_metrics_exposition():
    """Verifies that GET /metrics exposes Prometheus 0.0.4 text format."""
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == status.HTTP_200_OK
    assert resp.headers["content-type"].startswith("text/plain")

    content = resp.text
    assert "requests_total" in content
    assert "requests_active" in content
    assert "requests_queued" in content
    assert "request_latency_seconds_bucket" in content
    assert "queue_wait_seconds_bucket" in content
