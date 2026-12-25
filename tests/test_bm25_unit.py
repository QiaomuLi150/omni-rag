import pytest
from src.search.bm25 import BM25Model, tokenize


def test_bm25_deterministic_lexical_ranking():
    docs = [
        "Deep learning convolutional neural network architecture for image classification",
        "Information retrieval search engine indexing and ranking algorithm",
        "Neural network information retrieval hybrid search system",
    ]
    model = BM25Model(k1=1.5, b=0.75).fit(docs)
    
    assert model.doc_count == 3
    assert model.avg_doc_len > 0
    assert "retrieval" in model.vocab
    assert "network" in model.vocab

    # Transform docs
    doc_vectors = [model.transform_document(d) for d in docs]
    for dv in doc_vectors:
        assert dv.indices == sorted(dv.indices)
        assert all(idx >= 0 for idx in dv.indices)
        assert len(dv.indices) == len(dv.values)

    # Score query 1: "search engine"
    q_vec = model.transform_query("search engine")
    scores = []
    for dv in doc_vectors:
        # Dot product
        d_map = dict(zip(dv.indices, dv.values))
        score = sum(q_val * d_map.get(q_idx, 0.0) for q_idx, q_val in zip(q_vec.indices, q_vec.values))
        scores.append(score)

    # doc 1 (index 1) has both "search" and "engine" -> should have highest score
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]

    # Score query 2: "convolutional neural"
    q2_vec = model.transform_query("convolutional neural")
    scores2 = []
    for dv in doc_vectors:
        d_map = dict(zip(dv.indices, dv.values))
        score = sum(q_val * d_map.get(q_idx, 0.0) for q_idx, q_val in zip(q2_vec.indices, q2_vec.values))
        scores2.append(score)

    assert scores2[0] > scores2[1]


def test_bm25_serialization_roundtrip(tmp_path):
    docs = [
        "Qdrant vector database with persistent HNSW",
        "BM25 sparse retrieval combined with dense embeddings",
    ]
    model = BM25Model().fit(docs)
    file_path = tmp_path / "bm25_test.json"
    model.save(file_path)

    loaded = BM25Model.load(file_path)
    assert loaded.doc_count == model.doc_count
    assert loaded.avg_doc_len == model.avg_doc_len
    assert loaded.vocab == model.vocab
    assert loaded.idf == model.idf

    vec_orig = model.transform_query("persistent embeddings")
    vec_loaded = loaded.transform_query("persistent embeddings")
    assert vec_orig.indices == vec_loaded.indices
    assert vec_orig.values == vec_loaded.values


def test_bm25_unknown_tokens_and_empty_inputs():
    model = BM25Model().fit(["Standard corpus text with known words"])
    
    # Unknown word
    q_vec = model.transform_query("supercalifragilistic")
    assert q_vec.indices == []
    assert q_vec.values == []

    # Empty query
    assert model.transform_query("").indices == []
    assert model.transform_query("   ").values == []

    # Empty doc
    assert model.transform_document("").indices == []
