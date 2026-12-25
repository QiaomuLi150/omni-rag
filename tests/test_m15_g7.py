"""Deterministic M15-G7 cache-safety and reader-fingerprint tests."""

import threading
from pathlib import Path
from types import SimpleNamespace

from src.agent.schemas import SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute


class _Gateway:
    def __init__(self, error=None, delay=0.0):
        self.calls = []
        self.error = error
        self.delay = delay

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        if self.delay:
            import time
            time.sleep(self.delay)
        self.calls.append({"query": query, "ids": [item["id"] for item in candidates]})
        if self.error:
            raise self.error
        ranked = sorted(
            (SimpleNamespace(id=item["id"], score=float(len(item.get("content") or ""))) for item in candidates),
            key=lambda item: (-item.score, item.id),
        )
        return SimpleNamespace(candidates=ranked, degraded=False)


def _controller(monkeypatch, optimization="rerank_cache", size="3", gateway=None):
    monkeypatch.setenv("MMR_M15G6_OPTIMIZATION", optimization)
    monkeypatch.setenv("MMR_M15G6_RERANK_CACHE_SIZE", size)
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_caches()
    ctrl.gateway = gateway or _Gateway()
    ctrl.max_reranked_candidates = 20
    ctrl.rerank_images = "none"
    ctrl.rerank_image_leaders = 5
    return ctrl


def _rows(text_a="alpha", text_b="beta", acl="scope-a"):
    return [
        {"id": "a", "candidate_id": "a", "modality": "TEXT", "content": text_a, "metadata": {"acl": acl}, "rrf_score": 0.2},
        {"id": "b", "candidate_id": "b", "modality": "TEXT", "content": text_b, "metadata": {"acl": acl}, "rrf_score": 0.1},
    ]


def _context(scope="scope-a", revision="r1", filters=None, config="none"):
    return {
        "corpus_scope": scope,
        "collection": "collection-a",
        "source_revision": revision,
        "authorization_filters": filters or {"tenant": "a"},
        "rerank_config": {"image_mode": config, "limit": 2},
    }


def test_g7_cache_key_binds_scope_revision_acl_config_and_order(monkeypatch):
    ctrl = _controller(monkeypatch)
    base = ctrl._rerank_cache_key("q", _rows(), "none", 2, _context())
    variants = [
        ctrl._rerank_cache_key("q", _rows(), "none", 2, _context(scope="scope-b")),
        ctrl._rerank_cache_key("q", _rows(), "none", 2, _context(revision="r2")),
        ctrl._rerank_cache_key("q", _rows(), "none", 2, _context(filters={"tenant": "b"})),
        ctrl._rerank_cache_key("q", _rows(), "none", 2, _context(config="leaders")),
        ctrl._rerank_cache_key("q", list(reversed(_rows())), "none", 2, _context()),
        ctrl._rerank_cache_key("q", _rows(), "none", 1, _context()),
    ]
    assert base not in variants and len(set(variants)) == len(variants)


def test_g7_acl_revocation_and_source_revision_force_a_miss(monkeypatch):
    ctrl = _controller(monkeypatch)
    context = _context()
    ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_context=context)
    for changed in (
        _context(filters={"tenant": "revoked"}),
        _context(revision="r2"),
        _context(scope="scope-b"),
    ):
        ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_context=changed)
    assert len(ctrl.gateway.calls) == 4


def test_g7_hit_rehydrates_current_authorized_payload_only(monkeypatch):
    ctrl = _controller(monkeypatch)
    context = _context()
    first, _, _ = ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_context=context)
    current = _rows(text_a="current authorized source")
    # Same source revision/ACL but changed payload is a distinct reranker input.
    second, _, _ = ctrl._rerank_candidates("q", current, "off", 5.0, cache_context=context)
    assert len(ctrl.gateway.calls) == 2
    assert second[0]["content"] == "current authorized source"
    assert first[0]["content"] != second[0]["content"]


def test_g7_capacity_is_bounded_and_oldest_entry_is_evicted(monkeypatch):
    ctrl = _controller(monkeypatch, size="2")
    for query in ("q1", "q2", "q3"):
        ctrl._rerank_candidates(query, _rows(), "off", 5.0, cache_context=_context())
    assert len(ctrl._rerank_result_cache) == 2
    ctrl._rerank_candidates("q1", _rows(), "off", 5.0, cache_context=_context())
    assert len(ctrl.gateway.calls) == 4


def test_g7_provider_failure_is_not_cached(monkeypatch):
    ctrl = _controller(monkeypatch, gateway=_Gateway(error=TimeoutError("provider timeout")))
    context = _context()
    first, degraded, status = ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_context=context)
    second, degraded_again, status_again = ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_context=context)
    assert degraded and degraded_again
    assert status == status_again == "FALLBACK_SERVICE_ERROR"
    assert first and second and len(ctrl.gateway.calls) == 2
    assert not ctrl._rerank_result_cache


def test_g7_concurrent_identical_misses_are_observable_not_claimed_exactly_once(monkeypatch):
    ctrl = _controller(monkeypatch, gateway=_Gateway(delay=0.02))
    context = _context()
    barrier = threading.Barrier(2)
    statuses = []

    def one():
        barrier.wait()
        observation = {}
        ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_observation=observation, cache_context=context)
        statuses.append(observation["status"])

    threads = [threading.Thread(target=one) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(ctrl.gateway.calls) == 2
    assert statuses == ["MISS", "MISS"]


class _ReaderGateway:
    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        return SimpleNamespace(text="The answer is supported [d1].", prompt_tokens=10, completion_tokens=5)


def _evidence(text="source text", image_path=None):
    return SearchEvidence(
        evidence_id="d1", candidate_id="d1", source_id="doc", source_name="doc", modality="TEXT", text=text,
        image_path=image_path,
    )


def test_g7_reader_fingerprint_is_keyed_deterministic_and_media_ordered(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_READER_FINGERPRINT_KEY", "test-only-secret")
    media = tmp_path / "page.bin"
    media.write_bytes(b"media-a")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = _ReaderGateway()
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 512
    ctrl.max_image_pages = 1
    ev = [_evidence(image_path=str(media))]
    first, meta1 = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, ev, 30.0)
    second, meta2 = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, ev, 30.0)
    assert first == second
    assert meta1["reader_input_fingerprint"] == meta2["reader_input_fingerprint"]
    assert len(meta1["reader_input_fingerprint"]) == 64
    assert meta1["reader_input_fingerprint_status"] == "RECORDED"
    assert meta1["reader_input_fingerprint_dispatch_count"] == 1
    assert "source text" not in meta1["reader_input_fingerprint"]
    changed, meta3 = ctrl._generate_answer("What is different?", ProductionRoute.QWEN_TEXT, ev, 30.0)
    assert changed and meta3["reader_input_fingerprint"] != meta1["reader_input_fingerprint"]


def test_g7_reader_fingerprint_reports_unconfigured_key_without_digest(monkeypatch):
    monkeypatch.delenv("MMR_READER_FINGERPRINT_KEY", raising=False)
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.gateway = _ReaderGateway()
    ctrl.max_model_calls = 4
    ctrl.max_generation_tokens = 512
    ctrl.max_image_pages = 1
    _, meta = ctrl._generate_answer("What is supported?", ProductionRoute.QWEN_TEXT, [_evidence()], 30.0)
    assert meta["reader_input_fingerprint"] is None
    assert meta["reader_input_fingerprint_status"] == "KEY_UNCONFIGURED"
    assert meta["reader_input_fingerprint_dispatch_count"] == 0
