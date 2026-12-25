"""Deterministic tests for the opt-in M15-G6 reranker cache."""

from types import SimpleNamespace

from src.gateway.production_controller import ProductionMultimodalController


class _Gateway:
    def __init__(self):
        self.calls = []

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        self.calls.append({"query": query, "ids": [item["id"] for item in candidates]})
        ranked = sorted(
            (SimpleNamespace(id=item["id"], score=float(len(item.get("content") or ""))) for item in candidates),
            key=lambda item: (-item.score, item.id),
        )
        return SimpleNamespace(candidates=ranked, degraded=False)


def _controller(monkeypatch, optimization="off"):
    monkeypatch.setenv("MMR_M15G6_OPTIMIZATION", optimization)
    monkeypatch.setenv("MMR_M15G6_RERANK_CACHE_SIZE", "8")
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_caches()
    ctrl.gateway = _Gateway()
    ctrl.max_reranked_candidates = 20
    ctrl.rerank_images = "none"
    ctrl.rerank_image_leaders = 5
    return ctrl


def _rows(text_a="alpha", text_b="beta"):
    return [
        {"id": "a", "candidate_id": "a", "modality": "TEXT", "content": text_a, "metadata": {"acl": "scope-a"}, "rrf_score": 0.2},
        {"id": "b", "candidate_id": "b", "modality": "TEXT", "content": text_b, "metadata": {"acl": "scope-a"}, "rrf_score": 0.1},
    ]


def test_g6_cache_is_disabled_by_default_and_preserves_one_call_per_request(monkeypatch):
    ctrl = _controller(monkeypatch)
    first, _, _ = ctrl._rerank_candidates("q", _rows(), "off", 5.0)
    second, _, _ = ctrl._rerank_candidates("q", _rows(), "off", 5.0)
    assert len(ctrl.gateway.calls) == 2
    assert [item["id"] for item in first] == [item["id"] for item in second]


def test_g6_cache_hit_reuses_exact_ranking_without_reusing_source_payload(monkeypatch):
    ctrl = _controller(monkeypatch, "rerank_cache")
    miss = {}
    first, degraded, status = ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_observation=miss)
    hit = {}
    second, degraded_hit, status_hit = ctrl._rerank_candidates("q", _rows(), "off", 5.0, cache_observation=hit)
    assert len(ctrl.gateway.calls) == 1
    assert (degraded, status) == (False, "APPLIED")
    assert (degraded_hit, status_hit) == (False, "APPLIED")
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert [item["rerank_score"] for item in first] == [item["rerank_score"] for item in second]
    assert miss["status"] == "MISS" and hit["status"] == "HIT"
    assert miss["key_sha256"] == hit["key_sha256"]
    assert all("content" not in value for value in ctrl._rerank_result_cache.values())


def test_g6_cache_key_changes_for_source_content_or_acl_identity(monkeypatch):
    ctrl = _controller(monkeypatch, "rerank_cache")
    ctrl._rerank_candidates("q", _rows(), "off", 5.0)
    changed_content = _rows(text_a="changed source text")
    ctrl._rerank_candidates("q", changed_content, "off", 5.0)
    changed_acl = _rows()
    changed_acl[0]["metadata"]["acl"] = "scope-b"
    ctrl._rerank_candidates("q", changed_acl, "off", 5.0)
    assert len(ctrl.gateway.calls) == 3


def test_g6_cache_is_not_used_for_image_reranking_modes(monkeypatch):
    ctrl = _controller(monkeypatch, "rerank_cache")
    ctrl.rerank_images = "leaders"
    ctrl._rerank_candidates("q", _rows(), "off", 5.0)
    ctrl._rerank_candidates("q", _rows(), "off", 5.0)
    assert len(ctrl.gateway.calls) == 2
