"""Per-corpus retrieval settings: the query instruction and the keyword weight.

No service is contacted; the embedder and the vector store are fakes.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import MODALITY_RETRIEVAL_DEFAULTS, CorpusRegistry, CorpusScopeError

ROOT = Path(__file__).resolve().parents[1]
PAGE_INSTRUCTION = "Find a document page that answers the given question."


def _scope(modality, **extra):
    return {
        "collection_name": f"c_{modality}", "collection_alias": None, "request_selectable": True,
        "authorization_mode": "explicit_scope_only", "modality": modality,
        "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m",
        "sparse_vector_name": "sparse_bm25", "bm25_path": "data/indices/x/bm25_model.json",
        **extra,
    }


def _registry(**scopes):
    return CorpusRegistry({"version": "t", "default_scope": next(iter(scopes)), "scopes": scopes}, ROOT)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_settings_follow_the_kind_of_corpus():
    registry = _registry(
        pages=_scope("visual_document_page"), mixed=_scope("text_and_visual_documents"),
        text=_scope("text"), image=_scope("image"), video=_scope("video"), audio=_scope("audio"),
    )
    scopes = registry.scopes()
    assert (scopes["pages"].query_instruction, scopes["pages"].sparse_weight) == (PAGE_INSTRUCTION, 0.0)
    assert (scopes["mixed"].query_instruction, scopes["mixed"].sparse_weight) == (PAGE_INSTRUCTION, 0.0)
    assert (scopes["text"].query_instruction, scopes["text"].sparse_weight) == (None, 1.0)
    assert scopes["image"].query_instruction == "Find an image that matches the given description."
    assert scopes["video"].query_instruction == "Find a video that matches the given description."
    assert (scopes["audio"].query_instruction, scopes["audio"].sparse_weight) == (None, 1.0)


def test_a_registry_entry_overrides_the_defaults():
    registry = _registry(
        pages=_scope("visual_document_page", query_instruction=None, sparse_weight=0.3),
        text=_scope("text", query_instruction="  Find the clause that governs the question.  ", sparse_weight="0"),
    )
    scopes = registry.scopes()
    assert (scopes["pages"].query_instruction, scopes["pages"].sparse_weight) == (None, 0.3)
    assert scopes["text"].query_instruction == "Find the clause that governs the question."
    assert scopes["text"].sparse_weight == 0.0


@pytest.mark.parametrize("bad", ["heavy", -0.5, None])
def test_an_invalid_weight_is_refused(bad):
    with pytest.raises(CorpusScopeError):
        _registry(text=_scope("text", sparse_weight=bad))


def test_shipped_registry_resolves():
    registry = CorpusRegistry.from_default(ROOT)
    default = registry.resolve(None)
    assert default.query_instruction == MODALITY_RETRIEVAL_DEFAULTS[default.modality][0]
    assert registry.get_registered("fiqa_dev").sparse_weight == 1.0
    assert registry.get_registered("vidore_dev").sparse_weight == 0.0


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def _hit(cid, score=1.0):
    return {"id": cid, "candidate_id": cid, "content": cid, "score": score}


def _bare_controller() -> ProductionMultimodalController:
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_caches()
    return ctrl


def test_equal_weights_reward_agreement_between_the_rankings():
    ctrl = _bare_controller()
    fused = ctrl._rrf_fusion({"dense": [_hit("a"), _hit("b"), _hit("c")], "sparse": [_hit("c"), _hit("d"), _hit("a")]})
    assert [c["id"] for c in fused] == ["a", "c", "b", "d"]
    assert fused[0]["first_stage_ranks"] == {"dense": 1, "sparse": 3}


def test_a_lighter_keyword_list_ranks_its_own_finds_after_the_dense_ones():
    ctrl = _bare_controller()
    lists = {"dense": [_hit("a"), _hit("b"), _hit("c")], "sparse": [_hit("z"), _hit("y")]}
    assert [c["id"] for c in ctrl._rrf_fusion(lists)] == ["a", "z", "b", "y", "c"]
    assert [c["id"] for c in ctrl._rrf_fusion(lists, weights={"sparse": 0.1})] == ["a", "b", "c", "z", "y"]


def test_weight_zero_leaves_the_channel_out():
    ctrl = _bare_controller()
    fused = ctrl._rrf_fusion({"dense": [_hit("a"), _hit("b")], "sparse": [_hit("z"), _hit("b")]}, weights={"sparse": 0.0})
    assert [c["id"] for c in fused] == ["a", "b"]
    assert fused[1]["retrieval_tracks"] == ["dense"] and fused[1]["sparse_score"] is None


# ---------------------------------------------------------------------------
# Document retrieval uses the corpus settings
# ---------------------------------------------------------------------------

class _Embedder:
    def __init__(self):
        self.calls = []

    def embed_text(self, texts, instruction=None):
        self.calls.append({"texts": list(texts), "instruction": instruction})
        return SimpleNamespace(vectors=[[0.1, 0.2, 0.3]])


class _Engine:
    """Stands in for the vector store client held by the search engine."""

    def __init__(self):
        self.queries = []
        self.client = self

    def _build_filter(self, filters):
        return None

    def query_points(self, collection_name, query, using, query_filter, limit, with_payload, with_vectors):
        self.queries.append({"collection": collection_name, "using": using, "limit": limit})
        ids = ["p1", "p2"] if using == "dense_multimodal" else ["p9", "p1"]
        return SimpleNamespace(points=[
            SimpleNamespace(id=i, score=1.0 / (i + 1), payload={"item_id": cid, "text": f"text of {cid}", "modality": "TEXT"})
            for i, cid in enumerate(ids)
        ])


class _Bm25:
    def transform_query(self, query):
        return SimpleNamespace(indices=[1, 2], values=[0.5, 0.5])


def _retrieval_controller(registry):
    ctrl = _bare_controller()
    ctrl.gateway = _Embedder()
    ctrl.document_search_engine = _Engine()
    ctrl.corpus_registry = registry
    ctrl.max_retrieval_candidates = 20
    ctrl._load_bm25 = lambda path: _Bm25()
    return ctrl


def test_document_pages_are_searched_with_the_instruction_and_without_keywords(tmp_path):
    registry = _registry(pages=_scope("visual_document_page", bm25_path=None))
    ctrl = _retrieval_controller(registry)
    found = ctrl._retrieve_document_candidates("What was revenue in 2019?", None, None, top_k=5, corpus_scope="pages")

    assert ctrl.gateway.calls == [{"texts": ["What was revenue in 2019?"], "instruction": PAGE_INSTRUCTION}]
    # A page corpus that returns only text is searched once more, for a few images; still no keywords.
    assert [(q["using"], q["limit"]) for q in ctrl.document_search_engine.queries] == [("dense_multimodal", 5), ("dense_multimodal", 3)], \
        "no keyword query, and no keyword index needed"
    assert [c["id"] for c in found] == ["p1", "p2"]


def test_text_corpora_keep_the_hybrid_search_without_an_instruction(tmp_path):
    bm25_file = tmp_path / "bm25_model.json"
    bm25_file.write_text("{}")
    registry = CorpusRegistry({"version": "t", "default_scope": "text", "scopes": {"text": _scope("text", bm25_path=str(bm25_file))}}, tmp_path)
    ctrl = _retrieval_controller(registry)
    found = ctrl._retrieve_document_candidates("statin side effects", None, None, top_k=5, corpus_scope="text")

    assert ctrl.gateway.calls[0]["instruction"] is None
    assert [q["using"] for q in ctrl.document_search_engine.queries] == ["dense_multimodal", "sparse_bm25"]
    assert [c["id"] for c in found] == ["p1", "p9", "p2"], "the page both rankings return comes first"


def test_keyword_weight_from_the_registry_is_applied(tmp_path):
    bm25_file = tmp_path / "bm25_model.json"
    bm25_file.write_text("{}")
    registry = CorpusRegistry(
        {"version": "t", "default_scope": "pages", "scopes": {"pages": _scope("visual_document_page", bm25_path=str(bm25_file), sparse_weight=0.2)}},
        tmp_path,
    )
    ctrl = _retrieval_controller(registry)
    found = ctrl._retrieve_document_candidates("invoice INV-20391", None, None, top_k=5, corpus_scope="pages")
    assert [q["using"] for q in ctrl.document_search_engine.queries] == ["dense_multimodal", "sparse_bm25", "dense_multimodal"]
    assert [c["id"] for c in found] == ["p1", "p2", "p9"]
    assert found[2]["retrieval_tracks"] == ["sparse"]


def test_a_missing_keyword_index_is_reported_only_when_it_is_needed(tmp_path):
    registry = CorpusRegistry(
        {"version": "t", "default_scope": "text", "scopes": {"text": _scope("text", bm25_path=str(tmp_path / "absent.json"))}}, tmp_path
    )
    ctrl = _retrieval_controller(registry)
    with pytest.raises(CorpusScopeError) as raised:
        ctrl._retrieve_document_candidates("statin side effects", None, None, top_k=5, corpus_scope="text")
    assert raised.value.code == "CORPUS_INDEX_UNAVAILABLE"
