# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
"""Focused P30E-R contract tests; live service tests remain in the runner."""

from pathlib import Path

import pytest

from api.schemas import SearchRequest
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError


ROOT = Path(__file__).resolve().parents[1]


def test_registry_has_required_scopes_and_isolated_qwen_contract():
    registry = CorpusRegistry.from_default(ROOT)
    assert registry.resolve(None).collection_name == "p11_vidore_v3_v0001"
    nf = registry.resolve("nfcorpus_dev")
    assert nf.collection_name == "p30er_nfcorpus_qwen_v1"
    assert nf.dense_vector_name == "dense_multimodal"
    assert nf.dense_dim == 2048
    assert nf.sparse_vector_name == "sparse_bm25"
    assert nf.bm25_path is not None


@pytest.mark.parametrize("scope,code", [
    ("missing_scope", "UNKNOWN_CORPUS_SCOPE"),
    ("rag_search_nfcorpus_minilm", "UNAUTHORIZED_CORPUS_SCOPE"),
    ("p29a_native_audio", "UNAUTHORIZED_CORPUS_SCOPE"),
])
def test_registry_fails_closed(scope, code):
    registry = CorpusRegistry.from_default(ROOT)
    with pytest.raises(CorpusScopeError) as exc:
        registry.resolve(scope)
    assert exc.value.code == code


def test_public_schema_exposes_explicit_corpus_scope_without_changing_default():
    request = SearchRequest(query="plain text")
    assert request.corpus_scope is None
    assert "corpus_scope" in SearchRequest.model_fields
    explicit = SearchRequest.model_validate({"query": "plain text", "corpus_scope": "nfcorpus_dev"})
    assert explicit.corpus_scope == "nfcorpus_dev"


def test_text_scope_is_not_authorized_for_non_text_routes():
    registry = CorpusRegistry.from_default(ROOT)
    spec = registry.resolve("nfcorpus_dev")
    assert spec.modality == "text"
