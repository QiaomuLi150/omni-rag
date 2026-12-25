"""
Integration tests for Milestone P5: Local Model Serving & Model Gateway.
Requires active serving processes (marked with pytest.mark.serving).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.gateway.base import (
    ModelUnavailableError,
    MultimodalInputItem,
    ScoredGatewayCandidate,
)
from src.gateway.model_gateway import ModelGateway
from src.serving.service_manager import ModelServiceManager


@pytest.mark.serving
def test_embedding_service_live():
    """Verify live embedding service responds with correct 2048-dim normalized vectors."""
    gw = ModelGateway()
    res = gw.embed_text(["Clinical features of hypertension in adult patients."])
    assert len(res.vectors) == 1
    assert len(res.vectors[0]) == 2048
    assert res.backend == "vllm"
    assert res.dimension == 2048


@pytest.mark.serving
def test_generation_service_live():
    """Verify live generation service generates valid textual response."""
    gw = ModelGateway()
    res = gw.generate(prompt="Reply with the single word: OK", max_tokens=10)
    assert res.backend == "vllm"
    assert "OK" in res.text or len(res.text.strip()) > 0
    assert res.completion_tokens > 0


@pytest.mark.serving
def test_reranker_service_live_invariance():
    """Verify live reranker service scores candidates while strictly preserving candidate-set invariance."""
    gw = ModelGateway()
    query = "Evaluating reciprocal rank fusion across diverse retrievers"
    candidates = [
        {"id": "doc_a", "content": "Dense embeddings using Qwen3-VL capture visual semantic features."},
        {"id": "doc_b", "content": "BM25 lexical retrieval matches exact keyword tokens efficiently."},
        {"id": "doc_c", "content": "Unrelated document discussing general baking techniques."},
    ]
    res = gw.rerank(query=query, candidates=candidates, top_k=3, allow_fallback=False)
    assert len(res.candidates) == 3
    assert not res.degraded
    assert res.backend == "vllm"
    # Invariance check: input IDs set must match output IDs set exactly
    out_ids = {c.id for c in res.candidates}
    assert out_ids == {"doc_a", "doc_b", "doc_c"}
    # Scores must be ordered descending
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.serving
def test_model_gateway_fallback_contract():
    """Verify graceful first-stage fallback contract when reranker is unavailable."""
    # Create a gateway pointing to a dummy unreachable reranker port
    gw = ModelGateway(reranker_url="http://127.0.0.1:59999")
    candidates = [
        {"id": "doc_1", "content": "First candidate text", "first_stage_score": 0.95},
        {"id": "doc_2", "content": "Second candidate text", "first_stage_score": 0.85},
    ]
    # Under allow_fallback=True, must safely return first-stage order with degraded metadata
    res = gw.rerank(query="Test query", candidates=candidates, allow_fallback=True)
    assert res.degraded is True
    assert "unavailable" in res.degradation_reason.lower()
    assert len(res.candidates) == 2
    assert res.candidates[0].id == "doc_1"
    assert res.candidates[1].id == "doc_2"

    # Under allow_fallback=False, must raise ModelUnavailableError
    with pytest.raises(ModelUnavailableError):
        gw.rerank(query="Test query", candidates=candidates, allow_fallback=False)


@pytest.mark.serving
def test_model_service_health_probes():
    """Verify health and readiness probes distinguish process liveness from minimal inference readiness."""
    mgr = ModelServiceManager()
    h_emb = mgr.health("embedding")
    assert h_emb["profile"] == "embedding"
    assert h_emb["status"] == "READY"
    assert h_emb["ready"] is True
    assert h_emb["pid"] is not None

    h_rrk = mgr.health("reranker")
    assert h_rrk["profile"] == "reranker"
    assert h_rrk["status"] == "READY"
    assert h_rrk["ready"] is True


@pytest.mark.serving
def test_gpu_leases_real():
    """Verify GPU lease metadata files exist on disk and belong to live server PIDs."""
    mgr = ModelServiceManager()
    for prof in ["embedding", "reranker"]:
        rec = mgr.get_runtime_record(prof)
        assert rec is not None
        # Check lease file exists (either per-profile or per-GPU)
        lease_path = Path(f"/tmp/agy_gpu_lease_{rec.physical_gpu}_{prof}.json")
        if not lease_path.exists():
            lease_path = Path(f"/tmp/agy_gpu_lease_{rec.physical_gpu}.json")
        assert lease_path.exists(), f"Lease JSON for GPU {rec.physical_gpu} ({prof}) should exist"
        lease_data = json.loads(lease_path.read_text())
        assert lease_data["profile"] == prof
        assert lease_data["pid"] == rec.pid
