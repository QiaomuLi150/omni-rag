"""
Unit Tests for UI HTTP Client (Milestone P9).

Verifies the HTTP client against mocked FastAPI gateway responses:
- 200 Supported Answer
- 200 No-Evidence Abstention
- 200 Partial-Evidence Abstention
- 422 Validation Error
- 429 Admission Rejected (with retry-after header and reason parsing)
- 503 Dependency Unavailable
- 504 Deadline Exceeded
- Malformed Response Handling
- Connection Failure Handling
- Health Live and Ready Endpoints
"""

from __future__ import annotations

import httpx
import pytest

from ui.api_client import (
    AdmissionRejectedError,
    BackendUnavailableError,
    DeadlineExceededError,
    DependencyUnavailableError,
    SearchAPIClient,
    ValidationError,
)
from ui.models import RequestOptions, SearchRequestPayload


def make_mock_transport(handler):
    return httpx.MockTransport(handler)


def test_client_search_200_supported_answer():
    def handler(request: httpx.Request):
        assert request.url.path == "/v1/search"
        data = {
            "query": "What is the memory bandwidth of H100 SXM5?",
            "answer": "The H100 SXM5 provides 3.35 TB/s of memory bandwidth [1].",
            "outcome": "ANSWERED_SUPPORTED",
            "citations": [
                {
                    "citation_id": 1,
                    "evidence_id": "ev_h100_spec",
                    "source_uri": "doc:h100_datasheet",
                    "snippet": "H100 SXM5 features 80GB HBM3 memory with 3.35 TB/s bandwidth.",
                    "confidence": 0.98,
                }
            ],
            "evidence": [
                {
                    "evidence_id": "ev_h100_spec",
                    "modality": "document",
                    "content": "H100 SXM5 features 80GB HBM3 memory with 3.35 TB/s bandwidth.",
                    "score": 0.95,
                    "metadata": {"doc_id": "h100_datasheet", "page": 4},
                }
            ],
            "action_trace": [
                {
                    "step": 1,
                    "action": "hybrid_search",
                    "candidate_count": 5,
                    "latency_ms": 120.5,
                    "degraded": False,
                }
            ],
            "diagnostics": {
                "request_id": "req-12345",
                "total_server_ms": 250.0,
                "queue_wait_ms": 5.0,
                "agent_execution_ms": 240.0,
                "steps": 1,
                "tool_calls": 1,
                "model_calls": 1,
                "inspection_calls": 0,
                "stop_reason": "SUFFICIENT",
                "controller_sufficient": True,
            },
        }
        return httpx.Response(200, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    payload = SearchRequestPayload(query="What is the memory bandwidth of H100 SXM5?")
    resp = client.search(payload)

    assert resp.outcome == "ANSWERED_SUPPORTED"
    assert "3.35 TB/s" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].evidence_id == "ev_h100_spec"
    assert len(resp.evidence) == 1
    assert resp.diagnostics.request_id == "req-12345"
    assert resp.diagnostics.total_server_ms == 250.0


def test_client_search_200_no_evidence_abstention():
    def handler(request: httpx.Request):
        data = {
            "query": "Tell me about quantum warp drives in 2026.",
            "answer": "No sufficiently grounded evidence was found to answer this query.",
            "outcome": "ABSTAINED_NO_EVIDENCE",
            "citations": [],
            "evidence": [],
            "action_trace": [
                {
                    "step": 1,
                    "action": "dense_search",
                    "candidate_count": 0,
                    "latency_ms": 80.0,
                    "degraded": False,
                    "stop_reason": "NO_EVIDENCE",
                }
            ],
            "diagnostics": {
                "request_id": "req-abstain-1",
                "total_server_ms": 95.0,
                "queue_wait_ms": 1.0,
                "agent_execution_ms": 90.0,
                "steps": 1,
                "tool_calls": 1,
                "model_calls": 0,
                "stop_reason": "NO_EVIDENCE",
                "controller_sufficient": False,
            },
        }
        return httpx.Response(200, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    resp = client.search(SearchRequestPayload(query="Tell me about quantum warp drives in 2026."))
    assert resp.outcome == "ABSTAINED_NO_EVIDENCE"
    assert len(resp.citations) == 0
    assert len(resp.evidence) == 0
    assert resp.diagnostics.controller_sufficient is False


def test_client_search_200_partial_abstention():
    def handler(request: httpx.Request):
        data = {
            "query": "Detailed breakdown of undisclosed internal benchmark results",
            "answer": "Some relevant evidence was found, but it was not sufficient to support a complete answer.",
            "outcome": "ABSTAINED_PARTIAL_EVIDENCE",
            "citations": [],
            "evidence": [
                {
                    "evidence_id": "ev_partial_1",
                    "modality": "text",
                    "content": "Benchmark methodology mentions standard clusters.",
                    "score": 0.62,
                    "metadata": {},
                }
            ],
            "action_trace": [],
            "diagnostics": {
                "request_id": "req-partial-1",
                "total_server_ms": 150.0,
                "queue_wait_ms": 2.0,
                "agent_execution_ms": 140.0,
                "steps": 2,
                "tool_calls": 2,
                "model_calls": 1,
                "stop_reason": "PARTIAL_EVIDENCE",
                "controller_sufficient": False,
            },
        }
        return httpx.Response(200, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    resp = client.search(SearchRequestPayload(query="Detailed breakdown of undisclosed internal benchmark results"))
    assert resp.outcome == "ABSTAINED_PARTIAL_EVIDENCE"
    assert len(resp.evidence) == 1
    assert resp.diagnostics.stop_reason == "PARTIAL_EVIDENCE"


def test_client_search_422_validation_error():
    def handler(request: httpx.Request):
        data = {
            "detail": [
                {"loc": ["body", "query"], "msg": "field required", "type": "value_error.missing"}
            ]
        }
        return httpx.Response(422, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(ValidationError) as exc_info:
        client.search(SearchRequestPayload(query=""))
    assert "field required" in exc_info.value.message or "Validation" in exc_info.value.message


def test_client_search_429_admission_rejected():
    def handler(request: httpx.Request):
        data = {
            "detail": "Admission rejected: Maximum concurrent requests active.",
            "reason": "CONCURRENCY_LIMIT_EXCEEDED",
            "queue_depth": 10,
        }
        return httpx.Response(429, json=data, headers={"Retry-After": "5"})

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(AdmissionRejectedError) as exc_info:
        client.search(SearchRequestPayload(query="Concurrency stress query"))

    assert exc_info.value.retry_after == 5.0
    assert exc_info.value.reason == "CONCURRENCY_LIMIT_EXCEEDED"
    assert "Maximum concurrent" in exc_info.value.message


def test_client_search_503_dependency_unavailable():
    def handler(request: httpx.Request):
        data = {
            "detail": "Vector index service Qdrant is currently unreachable.",
            "request_id": "req-dep-fail-1",
        }
        return httpx.Response(503, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(DependencyUnavailableError) as exc_info:
        client.search(SearchRequestPayload(query="Query during outage"))

    assert exc_info.value.request_id == "req-dep-fail-1"
    assert "unreachable" in exc_info.value.message


def test_client_search_504_timeout():
    def handler(request: httpx.Request):
        data = {
            "detail": "Request timed out during agent multi-hop execution.",
            "request_id": "req-timeout-1",
        }
        return httpx.Response(504, json=data)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(DeadlineExceededError) as exc_info:
        client.search(SearchRequestPayload(query="Long running multi-hop query"))

    assert exc_info.value.request_id == "req-timeout-1"
    assert "timed out" in exc_info.value.message


def test_client_malformed_response_handling():
    def handler(request: httpx.Request):
        return httpx.Response(200, text="Not JSON {{{")

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(BackendUnavailableError) as exc_info:
        client.search(SearchRequestPayload(query="test"))
    assert "Invalid JSON" in exc_info.value.message


def test_client_connection_error_handling():
    def handler(request: httpx.Request):
        raise httpx.ConnectError("Connection refused by peer")

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    with pytest.raises(BackendUnavailableError) as exc_info:
        client.search(SearchRequestPayload(query="test"))
    assert "Failed to connect" in exc_info.value.message


def test_client_health_ready_and_live():
    def handler(request: httpx.Request):
        if request.url.path == "/health/live":
            return httpx.Response(200, json={"status": "live"})
        elif request.url.path == "/health/ready":
            return httpx.Response(
                200,
                json={
                    "ready": True,
                    "dependencies": {
                        "qdrant": {"status": "healthy", "latency_ms": 1.2},
                        "embedding": {"status": "healthy", "latency_ms": 2.5},
                        "reranker": {"status": "healthy", "latency_ms": 4.1},
                        "generation": {"status": "healthy", "latency_ms": 5.0},
                    },
                },
            )
        return httpx.Response(404)

    client = SearchAPIClient(base_url="http://mock-gateway:8000")
    client.client = httpx.Client(transport=make_mock_transport(handler))

    live = client.health_live()
    assert live is True

    ready_status = client.health_ready()
    assert ready_status.ready is True
    assert "qdrant" in ready_status.dependencies
    assert ready_status.dependencies["qdrant"].status == "healthy"


def test_client_sends_the_api_key_when_one_is_configured():
    seen = {}

    def handler(request: httpx.Request):
        seen["key"] = request.headers.get("X-API-Key")
        return httpx.Response(401, json={"error_code": "UNAUTHORIZED", "message": "The API key is not valid"})

    client = SearchAPIClient(base_url="http://mock-gateway:8000", api_key="  secret-key  ")
    client.client = httpx.Client(transport=make_mock_transport(handler))
    with pytest.raises(Exception) as exc_info:
        client.search(SearchRequestPayload(query="anything"))
    assert seen["key"] == "secret-key"
    assert exc_info.value.status_code == 401 and exc_info.value.error_code == "UNAUTHORIZED"
    assert "SEARCH_API_KEY" in exc_info.value.message


def test_client_sends_no_key_header_without_a_key():
    seen = {}

    def handler(request: httpx.Request):
        seen["has_key"] = "x-api-key" in request.headers
        return httpx.Response(401, json={"error_code": "UNAUTHORIZED", "message": "An API key is required"})

    client = SearchAPIClient(base_url="http://mock-gateway:8000", api_key="")
    client.client = httpx.Client(transport=make_mock_transport(handler))
    with pytest.raises(Exception):
        client.search(SearchRequestPayload(query="anything"))
    assert seen["has_key"] is False
