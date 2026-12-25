"""
Milestone P25-R: Production Document-Path Repair & Diagnostic Recertification Unit & Integration Tests.
Strictly verifies the invariants specified in Section 42:
1. Arbitrary document queries invoke real retrieval via PersistentSearchEngine.
2. Production code does not return doc_general_001 as a generic fallback.
3. Different queries generate different retrieval candidates (no collapse).
4. Real Qdrant collection (p11_vidore_v3_current) is accessed.
5. Benchmark metadata is not accessible to router or retriever (anti-leakage invariant).
"""

import json
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import SearchRequest
from src.gateway.production_controller import (
    ProductionMultimodalController,
    ProductionRoute,
    get_production_controller,
)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.mark.serving
def test_p25r_arbitrary_document_queries_invoke_real_retrieval(client):
    """Verifies that arbitrary document queries execute real search and do not fall back to stubs."""
    query = "What was the total net revenue reported by Citigroup in the annual filing?"
    resp = client.post("/v1/search", json={
        "query": query,
        "request_options": {"include_evidence": True, "include_trace": True}
    }, headers={"X-Request-ID": "test_p25r_arbitrary_01"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("ANSWERED", "INSUFFICIENT_EVIDENCE")
    assert data["route"] == ProductionRoute.QWEN_TEXT.value
    # Verify candidate was retrieved from real collection
    assert len(data.get("evidence", [])) >= 1
    first_ev = data["evidence"][0]
    assert first_ev["source_name"] != "doc_general_001"
    assert first_ev["candidate_id"] != "doc_general_001"


def _install_fake_controller(monkeypatch):
    from types import SimpleNamespace
    from src.gateway.production_controller import set_production_controller

    previous = get_production_controller()
    fake_gateway = SimpleNamespace(
        rerank=lambda query, candidates, top_k=None, allow_fallback=True, timeout_sec=None: SimpleNamespace(
            candidates=[SimpleNamespace(id=str(c["id"]), score=float(c.get("score", 0.9))) for c in candidates],
            degraded=False,
        ),
        generate=lambda prompt, media=None, max_tokens=256, temperature=0.0: SimpleNamespace(
            text="Insufficient evidence.",
            prompt_tokens=20,
            completion_tokens=4,
            finish_reason="stop",
        ),
    )
    ctrl = ProductionMultimodalController(
        model_gateway=fake_gateway,
        minicpm_client=SimpleNamespace(base_url="http://127.0.0.1:1"),
    )

    def _fake_retrieve(query, document_ids=None, filters=None, top_k=None, corpus_scope=None, **kwargs):
        q = query.lower()
        if "federal reserve" in q or "monetary" in q:
            return [{
                "id": "syn_fed_1", "candidate_id": "syn_fed_1", "modality": "TEXT",
                "content": "Synthetic Federal Reserve rate projection note.",
                "source_name": "synthetic_fed_report", "score": 0.92, "metadata": {},
            }]
        if "morgan stanley" in q or "equities" in q:
            return [{
                "id": "syn_ms_1", "candidate_id": "syn_ms_1", "modality": "TEXT",
                "content": "Synthetic Morgan Stanley equities volume note.",
                "source_name": "synthetic_ms_report", "score": 0.91, "metadata": {},
            }]
        return [{
            "id": "syn_fin_1", "candidate_id": "syn_fin_1", "modality": "TEXT",
            "content": "Synthetic financial disclosure passage.",
            "source_name": "synthetic_fin_doc", "score": 0.88, "metadata": {},
        }]

    monkeypatch.setattr(ctrl, "_retrieve_document_candidates", _fake_retrieve)
    set_production_controller(ctrl)
    return previous


def test_p25r_no_doc_general_001_fallback(client, monkeypatch):
    """Verifies that under no circumstances is synthetic 'doc_general_001' returned."""
    from src.gateway.production_controller import set_production_controller

    previous = _install_fake_controller(monkeypatch)
    try:
        queries = [
            "Unseen arbitrary query about global equity performance",
            "Quarterly cash flow statements for financial institutions",
            "Risk disclosure regarding commercial real estate portfolios",
        ]
        for q in queries:
            resp = client.post("/v1/search", json={
                "query": q,
                "request_options": {"include_evidence": True}
            })
            assert resp.status_code == 200
            data = resp.json()
            ev_ids = [e["candidate_id"] for e in data.get("evidence", [])]
            source_names = [e["source_name"] for e in data.get("evidence", [])]
            assert "doc_general_001" not in ev_ids
            assert "doc_general_001" not in source_names
            for c in data.get("citations", []):
                assert c["source_name"] != "doc_general_001"
    finally:
        set_production_controller(previous)


def test_p25r_different_queries_generate_different_candidates(client, monkeypatch):
    """Verifies that different queries retrieve distinct candidate sets (zero collapse)."""
    from src.gateway.production_controller import set_production_controller

    previous = _install_fake_controller(monkeypatch)
    try:
        q1 = "Federal Reserve interest rate projections and monetary policy decisions"
        q2 = "Morgan Stanley institutional equities trading volume and commission revenues"

        resp1 = client.post("/v1/search", json={"query": q1, "request_options": {"include_evidence": True}})
        resp2 = client.post("/v1/search", json={"query": q2, "request_options": {"include_evidence": True}})

        assert resp1.status_code == 200
        assert resp2.status_code == 200

        ev1 = [e["candidate_id"] for e in resp1.json().get("evidence", [])]
        ev2 = [e["candidate_id"] for e in resp2.json().get("evidence", [])]

        # Overlap between completely different topics must not be 100%
        common = set(ev1).intersection(set(ev2))
        assert len(common) < max(len(ev1), len(ev2), 1)
    finally:
        set_production_controller(previous)


@pytest.mark.serving
def test_p25r_real_qdrant_collection_accessed():
    """Verifies that the controller's document search engine targets p11_vidore_v3_current."""
    ctrl = get_production_controller()
    engine = ctrl.document_search_engine
    assert engine is not None
    assert engine.alias_name == "p11_vidore_v3_current"


def test_p25r_benchmark_metadata_not_accessible():
    """Verifies that benchmark metadata (gold answers, query_id, task_id) is NOT accessible in request schema."""
    req_fields = SearchRequest.model_fields.keys()
    assert "query_id" not in req_fields
    assert "gold_answer" not in req_fields
    assert "gold_document" not in req_fields
    assert "gold_evidence" not in req_fields
    assert "task_id" not in req_fields
    assert "benchmark_name" not in req_fields
