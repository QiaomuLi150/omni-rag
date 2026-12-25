from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.dependencies as dependencies
from api.main import app
from api.operator_trace import (
    OperatorTraceStore,
    build_ingestion_operator_trace,
    build_operator_trace,
    public_telemetry_projection,
)
from api.routes.operator_trace import router as operator_trace_router
from api.routes.prototype_ingestion import router as prototype_ingestion_router
from api.security import _parse_keys
from src.agent.schemas import AgentOutcome, AgentResponse, AgentTrace, AgentTraceStep, AnswerStatus


def test_public_telemetry_is_allowlisted_and_drops_sensitive_values():
    summary = public_telemetry_projection({
        "route_selected": "QWEN_TEXT",
        "query_length": 37,
        "candidate_count_after_fusion": 4,
        "calculations": [{"expression": "salary - bonus", "value": 90000}],
        "answer_prompt": "private prompt sentinel",
        "stage_ledger": [{"candidate_id": "private-doc-id"}],
        "retrieval_trace": {"fusion": {"candidates": [{"candidate_id": "private-doc-id"}]}},
        "reader_input_fingerprint": "private-fingerprint",
        "timings": {"retrieval_total_ms": 8.25, "unrecognized": 99},
        "tokens": {"input_tokens": 123, "usage_status": "AVAILABLE"},
    })

    assert summary["route_selected"] == "QWEN_TEXT"
    assert summary["calculations_count"] == 1
    assert summary["timings"] == {"retrieval_total_ms": 8.25}
    assert summary["tokens"]["input_tokens"] == 123
    encoded = json.dumps(summary)
    for forbidden in ("private prompt sentinel", "salary - bonus", "private-doc-id", "private-fingerprint", "stage_ledger", "retrieval_trace"):
        assert forbidden not in encoded


def test_operator_projection_keeps_funnel_but_never_content_or_path():
    record = build_operator_trace(
        request_id="trace-unit-1",
        request_profile={"query_length": 20, "input_modalities": ["image"], "corpus_scope": "alpha"},
        telemetry={
            "retrieval_trace": {
                "channels": {"dense": {"candidates": [
                    {"candidate_id": "corpus/doc-1", "source_id": "src-1", "rank": 1, "score": 0.9, "content": "private evidence sentinel"},
                    {"candidate_id": "private-path", "source_id": "/mnt/private/source.pdf", "rank": 2},
                ]}},
                "fusion": {"candidates": [{"candidate_id": "doc-1", "rank": 1}]},
            },
            "stage_ledger": [{"candidate_id": "doc-1", "source_id": "src-1", "selected_for_context": True}],
            "answer_prompt": "private prompt sentinel",
            "context_image_candidate_ids": ["image-1"],
            "context_images_delivered": 1,
            "native_evidence_packaging": {"enabled": True, "candidate_ids": ["image-1"], "payload_count": 1, "provider_consumption": "UNOBSERVABLE"},
            "multimodal_delivered_modalities": ["image", "text"],
            "reader_dispatches": [{
                "authorized_step_id": "primary_answer", "dispatch_started": True,
                "provider_call_count": 1, "provider_call_count_exact": False,
                "prompt": "private prompt sentinel", "prompt_chars": 88,
                "evidence_contract": {"selected_evidence_ids": ["doc-1"]},
            }],
            "evidence_pack_observation": {"blocks": [{"candidate_id": "doc-1", "delivered_text_chars": 90, "content": "private evidence sentinel"}]},
            "calculations": [{"expression": "12 - 9", "value": 3}],
        },
        result={"route": "QWEN_TEXT", "outcome": "ANSWERED_SUPPORTED", "citation_count": 1},
        evidence_items=[{"candidate_id": "doc-1", "source_id": "src-1", "modality": "IMAGE", "page_number": 2}],
    )

    assert record["retrieval_trace"]["channels"]["dense"]["candidates"][0]["candidate_id"] == "corpus/doc-1"
    assert "source_id" not in record["retrieval_trace"]["channels"]["dense"]["candidates"][1]
    assert record["stage_ledger"][0]["selected_for_context"] is True
    assert record["reader_dispatches"][0]["provider_call_count"] == 1
    assert record["evidence_packaging"]["blocks"][0]["delivered_text_chars"] == 90
    assert record["selected_evidence"][0]["modality"] == "IMAGE"
    assert record["physical_delivery"]["context_image_candidate_ids"] == ["image-1"]
    assert record["native_evidence_packaging"]["provider_consumption"] == "UNOBSERVABLE"
    encoded = json.dumps(record)
    for forbidden in ("private evidence sentinel", "private prompt sentinel", "12 - 9", "/mnt/private/source.pdf", "expression", "content", "prompt\""):
        assert forbidden not in encoded


def test_ingestion_trace_is_stage_complete_and_content_free():
    record = build_ingestion_operator_trace(
        request_id="ingest-trace-1",
        stages=[
            {"stage": "parse_chunk", "status": "STARTED"},
            {
                "stage": "parse_chunk", "status": "COMPLETED", "kind": "text",
                "source_documents": 2, "items": 7, "elapsed_ms": 12.5,
                "filename": "private.txt", "source_text": "PRIVATE_INGEST_SENTINEL",
            },
            {"stage": "dense_embedding", "status": "COMPLETED", "vectors_requested": 7,
             "provider_attempts": "NOT_CAPTURED"},
            {"stage": {"untrusted": True}, "status": "COMPLETED", "items": 99},
        ],
        http_status=200,
        outcome="COMPLETED",
        result={
            "kind": "text", "scope": "proto_handbook_0123456789abcdef",
            "collection": "corpus_proto_handbook_0123456789abcdef__v20261122",
            "documents": 2, "items": 7, "manifest_sha256": "a" * 64,
            "description": "PRIVATE_INGEST_SENTINEL", "filename": "private.txt",
        },
    )

    assert record["trace_completeness"] == "STAGE_EVENTS"
    parse_stage = next(row for row in record["stages"] if row["stage"] == "parse_chunk" and row["status"] == "COMPLETED")
    assert parse_stage["items"] == 7
    embedding_stage = next(row for row in record["stages"] if row["stage"] == "dense_embedding")
    assert embedding_stage["provider_attempts"] == "NOT_CAPTURED"
    encoded = json.dumps(record)
    for forbidden in ("PRIVATE_INGEST_SENTINEL", "private.txt", "source_text", "description"):
        assert forbidden not in encoded


def test_prototype_ingestion_route_persists_only_operator_stage_trace(monkeypatch, tmp_path):
    import api.routes.prototype_ingestion as ingestion_route

    def fake_build(_payload, *, trace_callback):
        trace_callback({"stage": "request_validation", "status": "STARTED"})
        trace_callback({
            "stage": "request_validation", "status": "COMPLETED", "kind": "text",
            "files": 1, "upload_bytes": 12, "source_text": "PRIVATE_INGEST_SENTINEL",
        })
        trace_callback({"stage": "dense_embedding", "status": "STARTED", "vectors_requested": 1})
        trace_callback({"stage": "dense_embedding", "status": "COMPLETED", "vectors_requested": 1,
                        "vectors_returned": 1, "provider_attempts": "NOT_CAPTURED"})
        return {
            "kind": "text", "scope": "proto_demo_0123456789abcdef",
            "collection": "corpus_proto_demo_0123456789abcdef__v20261122",
            "version": "20261122", "documents": 1, "items": 1,
            "manifest_sha256": "b" * 64, "elapsed_seconds": 0.1,
        }

    monkeypatch.setattr(ingestion_route, "build_prototype_corpus", fake_build)
    monkeypatch.setenv("MMR_OPERATOR_TRACE_PATH", str(tmp_path / "private" / "trace.jsonl"))
    monkeypatch.setenv("MMR_OPERATOR_API_KEYS", "operator-secret")
    app = FastAPI()

    @app.middleware("http")
    async def assign_request_id(request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID", "ingest-trace-2")
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    app.include_router(prototype_ingestion_router, prefix="/prototype")
    app.include_router(operator_trace_router)
    client = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))
    response = client.post(
        "/prototype/corpora",
        json={"name": "demo", "kind": "text", "files": [{"filename": "private.txt"}]},
        headers={"X-Request-ID": "ingest-trace-2"},
    )
    assert response.status_code == 200
    assert "stages" not in response.json()
    operator = client.get("/ops/traces/ingest-trace-2", headers={"X-API-Key": "operator-secret"})
    assert operator.status_code == 200
    record = operator.json()
    assert record["operation"] == "CORPUS_INGESTION"
    assert record["result"]["outcome"] == "COMPLETED"
    assert next(row for row in record["stages"] if row["stage"] == "dense_embedding")["vectors_returned"] == 1
    for forbidden in ("PRIVATE_INGEST_SENTINEL", "private.txt", "source_text"):
        assert forbidden not in json.dumps(record)


def test_operator_trace_store_is_bounded_private_and_queryable(tmp_path):
    trace_path = tmp_path / "private" / "trace.jsonl"
    store = OperatorTraceStore(trace_path, max_bytes=1024 * 1024)
    store.append({"request_id": "trace-case-1", "outcome": "ANSWERED"})

    assert store.find("trace-case-1") == {"request_id": "trace-case-1", "outcome": "ANSWERED"}
    assert stat.S_IMODE(trace_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(trace_path.with_name("trace.jsonl.lock").stat().st_mode) == 0o600
    store.append({"request_id": "trace-case-1", "outcome": "LATEST"})
    assert store.find("trace-case-1")["outcome"] == "LATEST"
    with pytest.raises(ValueError):
        OperatorTraceStore(Path("relative.jsonl"))


def test_operator_trace_rejects_public_directory_and_symlink(tmp_path):
    public_dir = tmp_path / "public"
    public_dir.mkdir(mode=0o755)
    public_dir.chmod(0o755)
    with pytest.raises(PermissionError):
        OperatorTraceStore(public_dir / "trace.jsonl").append({"request_id": "unsafe"})

    private_dir = tmp_path / "private"
    private_dir.mkdir(mode=0o700)
    target = private_dir / "target.jsonl"
    target.write_text("leave unchanged\n", encoding="utf-8")
    link = private_dir / "trace.jsonl"
    link.symlink_to(target)
    with pytest.raises(OSError):
        OperatorTraceStore(link).append({"request_id": "unsafe"})
    assert target.read_text(encoding="utf-8") == "leave unchanged\n"


def test_operator_endpoint_requires_separate_key_and_never_trusts_customer_key(monkeypatch, tmp_path):
    path = tmp_path / "trace.jsonl"
    OperatorTraceStore(path).append({"request_id": "trace-case-2", "schema": "omni-operator-trace-v1"})
    monkeypatch.setenv("MMR_OPERATOR_TRACE_PATH", str(path))
    monkeypatch.setenv("MMR_OPERATOR_API_KEYS", "")
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/ops/traces/trace-case-2").status_code == 503
    monkeypatch.setenv("MMR_OPERATOR_API_KEYS", "operator-secret")
    monkeypatch.setenv("MMR_API_KEYS", "customer-key")
    monkeypatch.delenv("MMR_API_KEYS_FILE", raising=False)
    _parse_keys.cache_clear()
    try:
        client = TestClient(app, raise_server_exceptions=False)
        assert client.get("/ops/traces/trace-case-2").status_code == 401
        assert client.get("/ops/traces/trace-case-2", headers={"X-API-Key": "customer-key"}).status_code == 403
        response = client.get("/ops/traces/trace-case-2", headers={"X-API-Key": "operator-secret"})
        assert response.status_code == 200
        assert response.json()["request_id"] == "trace-case-2"
        assert client.get("/ops/traces/../../etc/passwd", headers={"X-API-Key": "operator-secret"}).status_code in (404, 422)
    finally:
        _parse_keys.cache_clear()


def test_pre_dispatch_validation_failure_gets_summary_only_trace(monkeypatch, tmp_path):
    class NeverCalledAgent:
        def run(self, *args, **kwargs):
            raise AssertionError("request validation must stop before fake-provider dispatch")

    previous_agent = dependencies._agent_instance
    dependencies.set_search_agent(NeverCalledAgent())
    monkeypatch.setenv("MMR_OPERATOR_TRACE_PATH", str(tmp_path / "ops" / "trace.jsonl"))
    monkeypatch.setenv("MMR_OPERATOR_API_KEYS", "operator-secret")
    monkeypatch.setenv("MMR_API_KEYS", "")
    monkeypatch.delenv("MMR_API_KEYS_FILE", raising=False)
    _parse_keys.cache_clear()
    client = TestClient(app, raise_server_exceptions=False)

    sentinel = "VALIDATION_PRIVATE_SENTINEL" + ("x" * 2000)
    try:
        response = client.post("/v1/search", json={"query": sentinel}, headers={"X-Request-ID": sentinel})
        assert response.status_code == 422
        request_id = response.headers["X-Request-ID"]
        assert "VALIDATION_PRIVATE_SENTINEL" not in request_id
        trace = client.get(f"/ops/traces/{request_id}", headers={"X-API-Key": "operator-secret"})
        assert trace.status_code == 200
        record = trace.json()
        assert record["trace_completeness"] == "REQUEST_SUMMARY_ONLY"
        assert record["result"]["http_status"] == 422
        assert "VALIDATION_PRIVATE_SENTINEL" not in json.dumps(record)
    finally:
        dependencies.set_search_agent(previous_agent)


def test_search_route_returns_summary_and_persists_operator_trace(monkeypatch, tmp_path):
    class FakeAgent:
        def run(self, query, **kwargs):
            return AgentResponse(
                agent_run_id="fake-run",
                query=query,
                status=AnswerStatus.ANSWERED,
                outcome=AgentOutcome.ANSWERED_SUPPORTED,
                controller_sufficient=True,
                answer="Public answer is fine.",
                trace=AgentTrace(
                    agent_run_id="fake-run",
                    original_query=query,
                    steps=[AgentTraceStep(1, "SEARCH_TEXT", "PRIVATE REASON SENTINEL", 1.0, 1, 1)],
                ),
                metrics={
                    "route_selected": "QWEN_TEXT",
                    "query_length": len(query),
                    "candidate_count_after_fusion": 1,
                    "calculations": [{"expression": "secret numbers", "value": 9}],
                    "answer_prompt": "private prompt sentinel",
                    "stage_ledger": [{"candidate_id": "doc-7", "source_id": "source-7"}],
                },
            )

    previous_agent = dependencies._agent_instance
    dependencies.set_search_agent(FakeAgent())
    monkeypatch.setenv("MMR_OPERATOR_TRACE_PATH", str(tmp_path / "ops" / "trace.jsonl"))
    monkeypatch.setenv("MMR_OPERATOR_API_KEYS", "operator-secret")
    monkeypatch.setenv("MMR_API_KEYS", "")
    monkeypatch.delenv("MMR_API_KEYS_FILE", raising=False)
    _parse_keys.cache_clear()
    try:
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/v1/search", json={"query": "question private sentinel", "request_options": {"include_evidence": False}}, headers={"X-Request-ID": "route-trace-1"})
        assert response.status_code == 200
        public = response.json()["telemetry"]
        assert public["calculations_count"] == 1
        assert public["route_selected"] == "QWEN_TEXT"
        for forbidden in ('"calculations":', "answer_prompt", "stage_ledger", "source-7", "secret numbers", "private prompt sentinel"):
            assert forbidden not in json.dumps(public)
        action = response.json()["public_action_trace"][0]
        assert action["action"] == "SEARCH_TEXT"
        assert action["reason_code"] is None

        trace = client.get("/ops/traces/route-trace-1", headers={"X-API-Key": "operator-secret"})
        assert trace.status_code == 200
        private = json.dumps(trace.json())
        assert "doc-7" in private
        for forbidden in ("question private sentinel", "Public answer is fine", "secret numbers", "private prompt sentinel"):
            assert forbidden not in private
    finally:
        dependencies.set_search_agent(previous_agent)
        _parse_keys.cache_clear()
