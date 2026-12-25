"""Offline M15-F contracts: opt-in retrieval tracing and bounded depth only."""

import json

from bench.e2e_stubs import StubServer
from src.gateway.production_controller import (
    RequestTelemetry,
    _retrieval_trace_rows,
    visual_candidate_depth,
)
from src.gateway.vllm_provider import VLLMProvider


def test_visual_candidate_depth_is_opt_in_and_bounded():
    assert visual_candidate_depth(10) == 10
    assert visual_candidate_depth(10, enabled=True) == 20
    assert visual_candidate_depth(20, enabled=True) == 20
    assert visual_candidate_depth(50, enabled=True) == 20


def test_retrieval_trace_keeps_identity_and_scores_without_sensitive_payload():
    rows = _retrieval_trace_rows([
        {
            "candidate_id": "corpus:page#p1",
            "source_id": "page",
            "page": 1,
            "score": 0.91,
            "content": "restricted source text",
            "image_path": "/private/page.png",
            "first_stage_ranks": {"dense": 1},
            "first_stage_scores": {"dense": 0.91},
            "retrieval_tracks": ["dense"],
        }
    ])
    assert rows == [{
        "candidate_id": "corpus:page#p1",
        "source_id": "page",
        "page": 1,
        "rank": 1,
        "score": 0.91,
        "first_stage_ranks": {"dense": 1},
        "first_stage_scores": {"dense": 0.91},
        "retrieval_tracks": ["dense"],
    }]
    assert "content" not in json.dumps(rows)
    assert "page.png" not in json.dumps(rows)


def test_default_request_telemetry_does_not_add_an_empty_trace():
    telemetry = RequestTelemetry(
        request_id="m15f-test",
        timestamp="2026-01-01T00:00:00Z",
        route_selected="RETRIEVAL_ONLY",
        routing_reason="test",
        input_modality="TEXT",
        query_length=4,
        retrieval_channels=["visual_dense"],
    ).to_dict()
    assert "retrieval_trace" not in telemetry


def test_opt_in_request_telemetry_preserves_nonempty_trace():
    telemetry = RequestTelemetry(
        request_id="m15f-trace-test",
        timestamp="2026-01-01T00:00:00Z",
        route_selected="RETRIEVAL_ONLY",
        routing_reason="test",
        input_modality="TEXT",
        query_length=4,
        retrieval_channels=["visual_dense"],
        retrieval_trace={"schema": "m15-f-retrieval-funnel-v1", "dense": {"candidates": []}},
    ).to_dict()
    assert telemetry["retrieval_trace"]["schema"] == "m15-f-retrieval-funnel-v1"


def test_fake_reader_transport_is_single_dispatch_and_persistable(tmp_path):
    seen = []

    def reader(body):
        payload = json.loads(body)
        seen.append(payload)
        return 200, {
            "model": "fake-qwen35",
            "choices": [{"message": {"content": "FAKE ANSWER [page-1]"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }

    server = StubServer(0, {("POST", "/v1/chat/completions"): reader}).start()
    try:
        provider = VLLMProvider(
            embedding_url=f"http://127.0.0.1:{server.port}",
            reranker_url=f"http://127.0.0.1:{server.port}",
            generation_url=f"http://127.0.0.1:{server.port}",
            max_retries=0,
            resend_on_500=False,
        )
        result = provider.generate(
            prompt="Question: Which value is shown?\nAnswer:",
            media=[],
            max_tokens=32,
            temperature=0.0,
        )
        persisted = tmp_path / "fake_reader_response.json"
        persisted.write_text(json.dumps({"model": result.model, "text": result.text}), encoding="utf-8")
        assert len(seen) == 1
        assert result.text == "FAKE ANSWER [page-1]"
        assert result.model == "fake-qwen35"
        assert json.loads(persisted.read_text(encoding="utf-8"))["text"] == result.text
        assert "ground_truth" not in json.dumps(seen).lower()
    finally:
        server.stop()


def test_failed_fake_reader_dispatch_is_not_retried():
    seen = []

    def reader(body):
        seen.append(body)
        return 503, {"error": "fake unavailable"}

    server = StubServer(0, {("POST", "/v1/chat/completions"): reader}).start()
    try:
        provider = VLLMProvider(
            embedding_url=f"http://127.0.0.1:{server.port}",
            reranker_url=f"http://127.0.0.1:{server.port}",
            generation_url=f"http://127.0.0.1:{server.port}",
            max_retries=0,
            resend_on_500=False,
        )
        try:
            provider.generate(prompt="Question: test\nAnswer:", media=[], max_tokens=8, temperature=0.0)
        except Exception:
            pass
        assert len(seen) == 1
    finally:
        server.stop()
