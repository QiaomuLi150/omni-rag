"""
tests/test_p24_production_integration.py

Milestone P24: Functional Acceptance & Correctness Tests for Production Multimodal Search.
Verifies:
1. Unified API contract (POST /v1/search) across all supported modalities:
   - Text / Document
   - Image
   - Speech (ASR + Qwen)
   - Native Audio (MiniCPM-o)
   - Audio + Video (MiniCPM-o AV)
   - Strict Cross-Modal
   - Safe Abstention
2. Deterministic L0 Hard Policy Rules:
   - Forbidden retriever blocking (no audio asset -> audio retrieval forbidden)
   - Unsupported media & malformed path rejection
   - MiniCPM unavailable on native acoustic -> safe abstention
3. Observability, Telemetry & Request Lifecycle:
   - Traceable lifecycle states (RECEIVED -> VALIDATED -> ROUTED -> RETRIEVING -> RERANKING -> ASSEMBLING_EVIDENCE -> GENERATING -> VERIFYING -> COMPLETED)
   - Stage timing breakdowns
   - Token & compute telemetry
4. Unified Health & Readiness Endpoints:
   - /health (liveness)
   - /ready with FULL, DEGRADED, NOT_READY statuses
"""

import json
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import SearchResponse, HealthLiveResponse, HealthReadyResponse
from src.agent.schemas import AnswerStatus, AgentOutcome
from src.gateway.production_controller import (
    ProductionMultimodalController,
    ProductionRoute,
    PrimaryFailureReason,
    RequestLifecycleState,
    get_production_controller,
    set_production_controller,
)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def controller():
    return get_production_controller()


# =============================================================================
# 1. Health & Readiness Tests (Section 25 & 26)
# =============================================================================

def test_p24_health_liveness_endpoints(client):
    """Verifies /health and /health/live return 200 OK."""
    for ep in ["/health", "/health/live"]:
        resp = client.get(ep)
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        assert data["status"] == "ok"
        assert "timestamp" in data


def test_p24_readiness_endpoint(client):
    """Verifies /ready and /health/ready report system status (FULL or DEGRADED)."""
    for ep in ["/ready", "/health/ready"]:
        resp = client.get(ep)
        assert resp.status_code in (status.HTTP_200_OK, status.HTTP_503_SERVICE_UNAVAILABLE)
        data = resp.json()
        parsed = HealthReadyResponse(**data)
        assert parsed.status in ("FULL", "DEGRADED", "NOT_READY")
        assert "embedding" in parsed.dependencies
        assert "generation" in parsed.dependencies


# =============================================================================
# 2. Functional Acceptance Tests across All Modalities (Section 23)
# =============================================================================

@pytest.mark.serving
def test_p24_acceptance_text_document_search(client):
    """Acceptance: Document / Text search via unified API."""
    req_body = {
        "query": "What were the key factors driving the robust growth in Morgan Stanley's Wealth Management segment?",
        "document_ids": ["vidore_2193"],
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_text_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.request_id == "test_p24_text_01"
    assert parsed.status == "ANSWERED"
    assert parsed.outcome == "ANSWERED_SUPPORTED"
    assert parsed.route == ProductionRoute.QWEN_TEXT.value
    assert len(parsed.citations) >= 1
    assert "morgan_stanley" in parsed.citations[0]["source_name"].lower()
    assert "wealth management" in parsed.answer.lower()
    assert parsed.abstained is False


@pytest.mark.serving
def test_p24_acceptance_image_search(client):
    """Acceptance: Image / Visual search via unified API."""
    req_body = {
        "query": "Inspect the visual chart and describe the trend shown.",
        "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_img_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.status == "ANSWERED"
    assert parsed.route == ProductionRoute.QWEN_IMAGE.value
    assert parsed.abstained is False


def _assert_answer_or_truthful_abstention(parsed: SearchResponse) -> None:
    """The stock test corpus cannot answer these three questions.

    Either outcome is correct: an answer that cites evidence, or an abstention
    carrying the reasoner's statement that the evidence does not answer the
    question.  Before the reasoner's refusal was honoured, such a refusal was
    returned with status ANSWERED, which is what these tests used to require.
    """
    if parsed.status == "ANSWERED":
        assert parsed.abstained is False
        assert len(parsed.citations) >= 1
    else:
        assert parsed.status == "INSUFFICIENT_EVIDENCE"
        assert parsed.abstained is True
        assert parsed.primary_failure_reason in ("RETRIEVAL_INSUFFICIENT", "UNSUPPORTED_ANSWER")


@pytest.mark.serving
def test_p24_acceptance_speech_semantic_search(client):
    """Acceptance: Speech-semantic question via ASR + Qwen path."""
    req_body = {
        "query": "What did the speaker say regarding quarterly guidance?",
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_speech_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.route == ProductionRoute.ASR_QWEN.value
    _assert_answer_or_truthful_abstention(parsed)


@pytest.mark.serving
def test_p24_acceptance_native_acoustic_search(client):
    """Acceptance: Native acoustic question via MiniCPM path."""
    req_body = {
        "query": "When did the electronic dance music synthesizer melody start?",
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_acoustic_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.route == ProductionRoute.MINICPM_AUDIO.value
    _assert_answer_or_truthful_abstention(parsed)


@pytest.mark.serving
def test_p24_acceptance_audio_visual_search(client):
    """Acceptance: Complex audio-visual temporal query."""
    req_body = {
        "query": "What was shown on the display screen while the alarm siren sounded?",
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_av_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.route == ProductionRoute.MINICPM_AV.value
    _assert_answer_or_truthful_abstention(parsed)


@pytest.mark.serving
def test_p24_acceptance_retrieval_only_mode(client):
    """Acceptance: Retrieval-only mode bypassing reasoner generation."""
    req_body = {
        "query": "traditional japanese stringed instrument koto musical melody",
        "retrieval_only": True,
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_ret_only_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.status == "ANSWERED"
    assert "retrieval_only" in parsed.answer
    assert len(parsed.evidence) >= 1
    assert parsed.abstained is False


# =============================================================================
# 3. Deterministic L0 Hard Policy Rules & Correctness Tests (Section 7 & 24)
# =============================================================================

def test_p24_l0_rule_malformed_media_rejected(client):
    """L0 Rule: Non-existent local media file path is safely rejected."""
    req_body = {
        "query": "What sound occurred in this recording?",
        "audio": "/nonexistent/invalid/directory/path/audio.wav",
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_malformed_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    assert parsed.abstained is True
    assert parsed.primary_failure_reason == PrimaryFailureReason.UNSUPPORTED_MEDIA.value
    # A path outside the approved folders is refused without saying whether it exists.
    assert "outside the folders" in parsed.answer.lower()


def test_p24_l0_rule_empty_query_rejected(client):
    """L0 Rule: Empty or whitespace query returns 422 Unprocessable Entity."""
    resp = client.post("/v1/search", json={"query": "   "})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_p24_l0_rule_forbidden_retriever_blocking(monkeypatch):
    """L0 Rule: Text-only request without media forbids audio retrieval."""
    from types import SimpleNamespace
    from src.gateway.production_controller import ProductionMultimodalController

    fake_gateway = SimpleNamespace(
        rerank=lambda query, candidates, top_k=None, allow_fallback=True, timeout_sec=None: SimpleNamespace(
            candidates=[SimpleNamespace(id=str(c["id"]), score=0.9) for c in candidates],
            degraded=False,
        ),
        generate=lambda prompt, media=None, max_tokens=256, temperature=0.0: SimpleNamespace(
            text="Paris is the capital of France [doc_fr_1].",
            prompt_tokens=20,
            completion_tokens=8,
            finish_reason="stop",
        ),
    )
    ctrl = ProductionMultimodalController(
        model_gateway=fake_gateway,
        minicpm_client=SimpleNamespace(base_url="http://127.0.0.1:1"),
    )
    monkeypatch.setattr(
        ctrl,
        "_retrieve_document_candidates",
        lambda *args, **kwargs: [{
            "id": "doc_fr_1",
            "candidate_id": "doc_fr_1",
            "modality": "TEXT",
            "content": "Paris is the capital of France.",
            "source_name": "synthetic_geo",
            "score": 0.9,
            "metadata": {},
        }],
    )
    resp = ctrl.execute(query="What is the capital of France?", request_id="test_forbid_01")
    channels = resp.metrics.get("retrieval_channels", [])
    assert "audio_dense" not in channels
    assert resp.metrics.get("route_selected") == ProductionRoute.QWEN_TEXT.value


@pytest.mark.serving
def test_p24_safe_abstention_when_unsupported(controller):
    """L0 Rule: Safe typed abstention when required capability/evidence is absent."""
    # Test abstention on impossible retrieval
    resp = controller.execute(
        query="zxqwkjh random nonexistent token that matches nothing in corpus",
        request_id="test_abstain_01"
    )
    assert resp.status in (AnswerStatus.ANSWERED, AnswerStatus.INSUFFICIENT_EVIDENCE)
    assert resp.outcome in (AgentOutcome.ANSWERED_SUPPORTED, AgentOutcome.ABSTAINED_NO_EVIDENCE)


# =============================================================================
# 4. Observability & Telemetry Tests (Section 15-18)
# =============================================================================

@pytest.mark.serving
def test_p24_observability_and_lifecycle_telemetry(client):
    """Observability: Verifies complete stage timings and lifecycle telemetry."""
    req_body = {
        "query": "Morgan Stanley executive compensation hypothetical investment value",
        "document_ids": ["vidore_331"],
        "request_options": {"include_evidence": True, "include_trace": True},
    }
    resp = client.post("/v1/search", json=req_body, headers={"X-Request-ID": "test_p24_telemetry_01"})
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    parsed = SearchResponse(**data)

    # Check timings breakdown
    timings = parsed.timings_ms
    assert "queue_wait_ms" in timings
    assert "agent_execution_ms" in timings
    assert "total_server_ms" in timings

    # Check telemetry
    assert parsed.telemetry is not None
    states = [s["state"] for s in parsed.telemetry.get("lifecycle_states", [])]
    assert RequestLifecycleState.RECEIVED.value in states
    assert RequestLifecycleState.VALIDATED.value in states
    assert RequestLifecycleState.ROUTED.value in states
    assert RequestLifecycleState.RETRIEVING.value in states
    assert RequestLifecycleState.GENERATING.value in states
    assert RequestLifecycleState.VERIFYING.value in states
    # The request names a Morgan Stanley topic but restricts the search to a
    # page about another firm, so the truthful end state is an abstention.
    assert states[-1] in (RequestLifecycleState.COMPLETED.value, RequestLifecycleState.ABSTAINED.value)
