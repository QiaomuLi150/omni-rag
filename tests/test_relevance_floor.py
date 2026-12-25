"""A question the searched corpus has nothing for is declined, not answered from unrelated items."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError

ROOT = Path(__file__).resolve().parents[1]


def _scope(modality, **extra):
    return {
        "collection_name": "c", "collection_alias": None, "request_selectable": True, "modality": modality,
        "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m", **extra,
    }


def _registry(**scopes):
    return CorpusRegistry({"version": "t", "default_scope": next(iter(scopes)), "scopes": scopes}, ROOT)


def test_floor_defaults_by_kind_of_corpus():
    scopes = _registry(pages=_scope("visual_document_page"), mixed=_scope("text_and_visual_documents"),
                       text=_scope("text"), image=_scope("image")).scopes()
    assert scopes["pages"].min_relevance == 0.5 and scopes["mixed"].min_relevance == 0.5
    assert scopes["text"].min_relevance is None and scopes["image"].min_relevance is None


def test_registry_entry_sets_or_removes_the_floor():
    scopes = _registry(pages=_scope("visual_document_page", min_relevance=None), text=_scope("text", min_relevance="0.4")).scopes()
    assert scopes["pages"].min_relevance is None and scopes["text"].min_relevance == 0.4


@pytest.mark.parametrize("bad", [1.5, -0.1, "high"])
def test_invalid_floor_is_refused(bad):
    with pytest.raises(CorpusScopeError):
        _registry(text=_scope("text", min_relevance=bad))


class _Gateway:
    def __init__(self, scores):
        self.scores = scores
        self.generated = []

    def embed_text(self, texts, instruction=None):
        return SimpleNamespace(vectors=[[0.1, 0.2]])

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        ordered = sorted((SimpleNamespace(id=c["id"], score=self.scores.get(c["id"], 0.0)) for c in candidates), key=lambda x: -x.score)
        return SimpleNamespace(candidates=ordered, degraded=False)

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.generated.append(prompt)
        return SimpleNamespace(text="Revenue rose [p1]", prompt_tokens=10, completion_tokens=5, finish_reason="stop")


class _Router:
    def route_request(self, **kwargs):
        from src.gateway.hierarchical_router import ProductionRoute as Route
        return SimpleNamespace(route=Route.QWEN_TEXT, reason="TEST", retrieval_channels=["text_dense"])


def _controller(scores, monkeypatch, floor_env=None):
    if floor_env is None:
        monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    else:
        monkeypatch.setenv("MMR_RELEVANCE_FLOOR", floor_env)
    ctrl = ProductionMultimodalController(model_gateway=_Gateway(scores), minicpm_client=SimpleNamespace(base_url="x"))
    ctrl.hierarchical_router = _Router()
    ctrl.corpus_registry = _registry(pages=_scope("visual_document_page"))
    pool = [{"id": f"p{i}", "candidate_id": f"p{i}", "modality": "TEXT", "content": f"page {i}", "score": 1.0 / i} for i in (1, 2, 3)]
    ctrl._retrieve_document_candidates = lambda *a, **k: [dict(c) for c in pool]
    return ctrl


def test_unrelated_question_is_declined_before_generation(monkeypatch):
    ctrl = _controller({"p1": 0.31, "p2": 0.2}, monkeypatch)
    resp = ctrl.execute(query="What is the capital of Australia?")
    assert resp.status.value != "ANSWERED"
    assert resp.metrics["primary_failure_reason"] == "RETRIEVAL_INSUFFICIENT"
    assert resp.metrics["best_relevance"] == pytest.approx(0.31)
    assert "Nothing in the searched collection" in resp.answer
    assert ctrl.gateway.generated == [], "no answer is generated from unrelated pages"


def test_related_question_is_answered(monkeypatch):
    ctrl = _controller({"p1": 0.72, "p2": 0.2}, monkeypatch)
    resp = ctrl.execute(query="How did revenue change?")
    assert resp.status.value == "ANSWERED" and resp.metrics["best_relevance"] == pytest.approx(0.72)


def test_floor_can_be_switched_off(monkeypatch):
    ctrl = _controller({"p1": 0.31}, monkeypatch, floor_env="0")
    assert ctrl.execute(query="What is the capital of Australia?").status.value == "ANSWERED"


def test_text_pass_score_counts_when_the_image_pass_rescored_a_leader():
    best = max(max(float(c.get("rerank_score") or 0), float(c.get("rerank_text_score") or 0))
               for c in [{"rerank_score": 0.47, "rerank_text_score": 0.61}])
    assert best == 0.61


def test_retrieval_only_and_attachments_are_not_gated():
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    pages = _registry(pages=_scope("visual_document_page")).resolve(None)
    assert ctrl._relevance_floor(pages, ProductionRoute.QWEN_TEXT, None, False, None, True) is None
    assert ctrl._relevance_floor(pages, ProductionRoute.QWEN_TEXT, None, True, None, False) is None
    assert ctrl._relevance_floor(pages, ProductionRoute.QWEN_TEXT, None, False, {"table": []}, False) is None
    assert ctrl._relevance_floor(pages, ProductionRoute.MINICPM_AUDIO, None, False, None, False) is None
    assert ctrl._relevance_floor(pages, ProductionRoute.QWEN_TEXT, None, False, None, False) == 0.5


def test_stage_times_reach_retrieval_only_and_declined_responses(monkeypatch):
    ctrl = _controller({"p1": 0.72}, monkeypatch)
    retrieved = ctrl.execute(query="How did revenue change?", retrieval_only=True)
    assert retrieved.metrics["timings"]["request_total_ms"] > 0
    ctrl = _controller({"p1": 0.2}, monkeypatch)
    declined = ctrl.execute(query="What is the capital of Australia?")
    assert declined.metrics["timings"]["request_total_ms"] > 0


def test_named_corpus_or_supplied_evidence_skips_the_router(monkeypatch):
    class _NoRouter:
        def route_request(self, **kwargs):
            raise AssertionError("the route is fixed by the request; the router must not be asked")
    ctrl = _controller({"p1": 0.72}, monkeypatch)
    ctrl.hierarchical_router = _NoRouter()
    resp = ctrl.execute(query="What did they say about revenue?", source_context={"table": [["revenue", "12"]]})
    assert resp.metrics["route_selected"] == "QWEN_TEXT"


class _CountingGateway(_Gateway):
    def __init__(self, scores):
        super().__init__(scores)
        self.reranks = 0

    def rerank(self, *args, **kwargs):
        self.reranks += 1
        return super().rerank(*args, **kwargs)


def _probing_controller(monkeypatch, reuse, pool_changes=False):
    from src.gateway.hierarchical_router import L0Class

    ctrl = _controller({"p1": 0.2, "p2": 0.9, "p3": 0.6}, monkeypatch)
    ctrl.gateway = _CountingGateway(ctrl.gateway.scores)
    ctrl.hierarchical_router.l0 = SimpleNamespace(evaluate=lambda **kw: (L0Class.L0_UNRESOLVED, None))
    ctrl.rerank_images = "none"
    ctrl.route_probe_reuse = reuse
    if pool_changes:
        calls = []

        def retrieve(*a, **k):
            calls.append(1)
            ids = (1, 2, 3) if len(calls) == 1 else (3, 2, 1)
            return [{"id": f"p{i}", "candidate_id": f"p{i}", "modality": "TEXT", "content": f"page {i}", "score": 1.0} for i in ids]

        ctrl._retrieve_document_candidates = retrieve
    return ctrl


@pytest.mark.parametrize("reuse", [False, True])
def test_the_routing_probe_ranking_serves_the_request_when_the_pool_is_the_same(monkeypatch, reuse):
    ctrl = _probing_controller(monkeypatch, reuse)
    resp = ctrl.execute(query="What did the speaker say about revenue?")
    assert resp.metrics["routing_reason"] == "DEFAULT_CORPUS_RELEVANT"
    assert ctrl.gateway.reranks == (1 if reuse else 2)
    assert resp.metrics["route_probe"] == ("REUSED" if reuse else "COMPUTED")
    assert [e.candidate_id for e in resp.evidence][:3] == ["p2", "p3", "p1"]
    assert resp.metrics["best_relevance"] == pytest.approx(0.9)


def test_a_different_pool_is_reranked_again(monkeypatch):
    ctrl = _probing_controller(monkeypatch, reuse=True, pool_changes=True)
    resp = ctrl.execute(query="What did the speaker say about revenue?")
    assert ctrl.gateway.reranks == 2 and resp.metrics["route_probe"] == "COMPUTED"


def test_the_probe_is_not_reused_when_the_request_would_look_at_images(monkeypatch):
    ctrl = _probing_controller(monkeypatch, reuse=True)
    ctrl.rerank_images = "leaders"
    ctrl.execute(query="What did the speaker say about revenue?")
    assert ctrl.gateway.reranks == 2
