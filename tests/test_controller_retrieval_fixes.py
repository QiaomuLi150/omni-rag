"""Unit tests for retrieval-stage behaviour of the production controller.

These tests build the controller without its constructor, so they need no
running services.
"""

import os
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from src.gateway import production_controller as controller_module
from src.gateway.production_controller import ProductionMultimodalController
from src.search.bm25 import BM25Model


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))


def _bare_controller(gateway=None) -> ProductionMultimodalController:
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_caches()
    ctrl.gateway = gateway
    ctrl.max_reranked_candidates = 20
    return ctrl


def test_controller_defers_qdrant_client_until_the_first_actual_query(monkeypatch):
    created = []

    class FakeEngine:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.client = SimpleNamespace(query_points=lambda **_query: SimpleNamespace(points=[]))

        @staticmethod
        def _build_filter(filters):
            return filters

    monkeypatch.setattr("src.gateway.controller_retrieval.PersistentSearchEngine", FakeEngine)
    monkeypatch.setattr(controller_module, "HierarchicalRouter", lambda **_kwargs: None)
    controller = ProductionMultimodalController(
        model_gateway=SimpleNamespace(),
        minicpm_client=SimpleNamespace(),
    )

    assert controller.document_search_engine is None
    assert created == [], "attachment-only and supplied-evidence requests should not create a remote Qdrant client"

    assert controller._query_qdrant("demo_collection", [0.1, 0.2], "dense_multimodal", 3, None, "visual") == []
    assert len(created) == 1
    assert created[0]["alias_name"] == "p11_vidore_v3_current"


# ---------------------------------------------------------------------------
# Images stored under ``asset_path``
# ---------------------------------------------------------------------------

def test_image_asset_path_becomes_candidate_image(tmp_path):
    picture = tmp_path / "photo.jpg"
    Image.new("RGB", (8, 8), "white").save(picture)
    ctrl = _bare_controller()
    row = ctrl._payload_to_candidate(
        {"item_id": "img_1", "modality": "IMAGE", "asset_path": str(picture), "content_text": "a photo"},
        score=0.5, channel="visual_dense", rank=1,
    )
    assert row["image_path"] == str(picture)
    assert row["content"] == "a photo"


def test_non_image_asset_path_is_not_treated_as_image(tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    ctrl = _bare_controller()
    row = ctrl._payload_to_candidate(
        {"item_id": "aud_1", "modality": "AUDIO", "asset_path": str(clip)},
        score=0.5, channel="audio_dense", rank=1,
    )
    assert row["image_path"] is None
    assert row["audio_path"] == str(clip)


def test_explicit_image_path_wins_over_asset_path(tmp_path):
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    for path in (first, second):
        Image.new("RGB", (8, 8), "white").save(path)
    ctrl = _bare_controller()
    row = ctrl._payload_to_candidate(
        {"item_id": "img_2", "modality": "IMAGE", "image_path": str(first), "asset_path": str(second)},
        score=0.5, channel="visual_dense", rank=1,
    )
    assert row["image_path"] == str(first)


# ---------------------------------------------------------------------------
# Reranking a pool that mixes judgeable and unjudgeable candidates
# ---------------------------------------------------------------------------

class _FakeRerankGateway:
    def __init__(self, scores=None, degraded=False, fail=False, drop=()):
        self.scores = scores or {}
        self.degraded = degraded
        self.fail = fail
        self.drop = set(drop)
        self.seen_ids = None

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        if self.fail:
            raise RuntimeError("reranker down")
        self.seen_ids = [c["id"] for c in candidates]
        if self.degraded:
            ordered = [SimpleNamespace(id=c["id"], score=1.0 / (i + 1)) for i, c in enumerate(candidates)]
        else:
            kept = [c for c in candidates if c["id"] not in self.drop]
            ordered = sorted(
                (SimpleNamespace(id=c["id"], score=self.scores.get(c["id"], 0.0)) for c in kept),
                key=lambda item: -item.score,
            )
        return SimpleNamespace(candidates=ordered, degraded=self.degraded)


def _text(cid):
    return {"id": cid, "candidate_id": cid, "modality": "TEXT", "content": f"text of {cid}", "rrf_score": 0.01}


def _audio(cid):
    return {"id": cid, "candidate_id": cid, "modality": "AUDIO", "content": None, "rrf_score": 0.01}


def test_rerank_orders_by_score_when_everything_is_judgeable():
    gateway = _FakeRerankGateway(scores={"t1": 0.1, "t2": 0.9, "t3": 0.5})
    ctrl = _bare_controller(gateway)
    ranked, degraded, status = ctrl._rerank_candidates("q", [_text("t1"), _text("t2"), _text("t3")], "off", 5.0)
    assert [c["id"] for c in ranked] == ["t2", "t3", "t1"]
    assert [c["rerank_rank"] for c in ranked] == [1, 2, 3]
    assert (degraded, status) == (False, "APPLIED")
    assert all(c["rerank_status"] == "APPLIED" for c in ranked)


def test_unjudgeable_candidate_keeps_its_slot_and_the_rest_are_reranked():
    gateway = _FakeRerankGateway(scores={"t1": 0.1, "t2": 0.9})
    ctrl = _bare_controller(gateway)
    ranked, degraded, status = ctrl._rerank_candidates("q", [_text("t1"), _audio("a1"), _text("t2")], "off", 5.0)
    assert gateway.seen_ids == ["t1", "t2"], "the audio clip must not be sent to the reranker"
    assert [c["id"] for c in ranked] == ["t2", "a1", "t1"]
    assert ranked[1]["rerank_status"] == "NOT_RERANKABLE"
    assert (degraded, status) == (False, "APPLIED_PARTIAL")


def test_pool_with_nothing_judgeable_keeps_first_stage_order():
    ctrl = _bare_controller(_FakeRerankGateway())
    ranked, degraded, status = ctrl._rerank_candidates("q", [_audio("a1"), _audio("a2")], "off", 5.0)
    assert [c["id"] for c in ranked] == ["a1", "a2"]
    assert (degraded, status) == (False, "NOT_RERANKABLE")


def test_reranker_failure_keeps_first_stage_order():
    ctrl = _bare_controller(_FakeRerankGateway(fail=True))
    ranked, degraded, status = ctrl._rerank_candidates("q", [_text("t1"), _text("t2")], "off", 5.0)
    assert [c["id"] for c in ranked] == ["t1", "t2"]
    assert (degraded, status) == (True, "FALLBACK_SERVICE_ERROR")


def test_degraded_reranker_result_is_reported_as_fallback():
    ctrl = _bare_controller(_FakeRerankGateway(degraded=True))
    ranked, degraded, status = ctrl._rerank_candidates("q", [_text("t1"), _text("t2")], "off", 5.0)
    assert [c["id"] for c in ranked] == ["t1", "t2"]
    assert (degraded, status) == (True, "FALLBACK_SERVICE_ERROR")


def test_candidates_the_reranker_did_not_score_follow_the_scored_ones():
    gateway = _FakeRerankGateway(scores={"t1": 0.2, "t3": 0.8}, drop={"t2"})
    ctrl = _bare_controller(gateway)
    ranked, _degraded, _status = ctrl._rerank_candidates("q", [_text("t1"), _text("t2"), _text("t3")], "off", 5.0)
    assert [c["id"] for c in ranked] == ["t3", "t1", "t2"]
    assert ranked[2]["rerank_status"] == "FALLBACK_SERVICE_ERROR"


def test_bypass_mode_skips_the_reranker():
    gateway = _FakeRerankGateway(scores={"t1": 0.1, "t2": 0.9})
    ctrl = _bare_controller(gateway)
    ranked, degraded, status = ctrl._rerank_candidates("q", [_text("t1"), _text("t2")], "active", 5.0)
    assert gateway.seen_ids is None
    assert [c["id"] for c in ranked] == ["t1", "t2"]
    assert (degraded, status) == (False, "BYPASS_ACTIVE")


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------

class _CountingEmbedGateway:
    def __init__(self):
        self.calls = []

    def embed_text(self, texts, instruction=None):
        self.calls.append((tuple(texts), instruction))
        seed = float(len(texts[0])) + (0.5 if instruction else 0.0)
        return SimpleNamespace(vectors=[[seed, 0.1234567891234, -2.0]])


def test_identical_queries_are_embedded_once():
    gateway = _CountingEmbedGateway()
    ctrl = _bare_controller(gateway)
    first = ctrl._embed_query("what is revenue")
    second = ctrl._embed_query("what is revenue")
    assert len(gateway.calls) == 1
    assert first == second, "a cache hit must return exactly what the first call returned"


def test_instruction_is_part_of_the_embedding_cache_key():
    gateway = _CountingEmbedGateway()
    ctrl = _bare_controller(gateway)
    plain = ctrl._embed_query("what is revenue")
    instructed = ctrl._embed_query("what is revenue", instruction="Retrieve passages.")
    assert len(gateway.calls) == 2
    assert plain != instructed
    assert gateway.calls[1][1] == "Retrieve passages."


def test_embedding_cache_is_bounded(monkeypatch):
    monkeypatch.setenv("MMR_QUERY_EMBED_CACHE_SIZE", "2")
    gateway = _CountingEmbedGateway()
    ctrl = _bare_controller(gateway)
    for text in ("a", "bb", "ccc"):
        ctrl._embed_query(text)
    assert len(ctrl._query_vector_cache) == 2
    ctrl._embed_query("a")  # evicted, so embedded again
    assert len(gateway.calls) == 4


def test_embedding_cache_can_be_disabled(monkeypatch):
    monkeypatch.setenv("MMR_QUERY_EMBED_CACHE_SIZE", "0")
    gateway = _CountingEmbedGateway()
    ctrl = _bare_controller(gateway)
    ctrl._embed_query("a")
    ctrl._embed_query("a")
    assert len(gateway.calls) == 2


def test_bm25_model_is_loaded_once_per_file_version(tmp_path):
    path = tmp_path / "bm25_model.json"
    BM25Model().fit(["alpha beta", "beta gamma"]).save(path)
    ctrl = _bare_controller()
    first = ctrl._load_bm25(path)
    assert ctrl._load_bm25(path) is first

    BM25Model().fit(["delta epsilon", "epsilon zeta", "zeta eta"]).save(path)
    os.utime(path, ns=(time.time_ns(), path.stat().st_mtime_ns + 1_000_000_000))
    reloaded = ctrl._load_bm25(path)
    assert reloaded is not first
    assert reloaded.doc_count == 3
