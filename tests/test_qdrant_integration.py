import os
import subprocess
import time
import pytest
from qdrant_client import models

from src.chunking import DocumentChunk
from src.search.bm25 import BM25Model
from src.search.collection_manager import CURRENT_ALIAS_NAME, CollectionManager
from src.search.engine import PersistentSearchEngine
from src.search.qdrant_service import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    PersistentQdrantService,
)


# Every test in this module talks to the shared Qdrant service (and several
# create/delete collections).  Keep the integration assertions intact, but
# exclude them from the CPU-safe default suite.
pytestmark = pytest.mark.serving


@pytest.fixture(scope="module")
def qdrant_service():
    service = PersistentQdrantService()
    if not service.is_healthy():
        pytest.skip("Qdrant service is not running at http://127.0.0.1:6333")
    return service


def test_qdrant_connectivity_and_health(qdrant_service):
    assert qdrant_service.is_healthy() is True
    info = qdrant_service.server_info()
    assert "version" in info
    assert info.get("title") == "qdrant - vector search engine"


def test_qdrant_versioned_collection_and_hnsw_metadata(qdrant_service):
    test_col = "test_hnsw_meta_col"
    qdrant_service.create_versioned_collection(
        collection_name=test_col,
        dense_dim=384,
        hnsw_m=16,
        hnsw_ef_construct=100,
        recreate=True,
    )

    details = qdrant_service.collection_details(test_col)
    assert details["name"] == test_col
    assert "dense_text" in details["dense_params"]
    assert "sparse_bm25" in details["sparse_params"]
    assert "m=16" in details["dense_params"]
    assert "ef_construct=100" in details["dense_params"]

    qdrant_service.client.delete_collection(test_col)


def test_qdrant_alias_promotion_and_rollback(qdrant_service, tmp_path):
    col_mgr = CollectionManager(qdrant_service, indices_dir=tmp_path)
    col1 = "test_col_v0001"
    col2 = "test_col_v0002"

    qdrant_service.create_versioned_collection(col1, dense_dim=4, recreate=True)
    qdrant_service.create_versioned_collection(col2, dense_dim=4, recreate=True)

    test_alias = "test_alias_current"

    # Step 1: Promote to col1
    res1 = col_mgr.promote_alias(target_collection=col1, alias_name=test_alias)
    assert res1["status"] == "SUCCESS"
    assert col_mgr.get_current_alias_target(test_alias) == col1

    # Step 2: Promote atomically to col2
    res2 = col_mgr.promote_alias(target_collection=col2, alias_name=test_alias)
    assert res2["status"] == "SUCCESS"
    assert col_mgr.get_current_alias_target(test_alias) == col2

    # Step 3: Rollback atomically to col1
    res3 = col_mgr.rollback_alias(alias_name=test_alias)
    assert res3["action"] == "ROLLBACK"
    assert col_mgr.get_current_alias_target(test_alias) == col1

    # Step 4: Deletion safety - cannot delete active alias collection
    with pytest.raises(ValueError, match="Cannot delete collection"):
        col_mgr.delete_version(col1, alias_name=test_alias)

    # Deleting inactive col2 succeeds
    assert col_mgr.delete_version(col2, alias_name=test_alias) is True

    # Cleanup test alias and col1
    col_mgr.client.update_collection_aliases(
        change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=test_alias))
        ]
    )
    col_mgr.client.delete_collection(col1)


def test_payload_filtering(qdrant_service):
    test_col = "test_payload_filter_col"
    qdrant_service.create_versioned_collection(test_col, dense_dim=4, recreate=True)

    points = [
        models.PointStruct(
            id=1,
            vector={DENSE_VECTOR_NAME: [0.1, 0.2, 0.3, 0.4]},
            payload={"chunk_id": "c1", "modality": "text", "source_name": "doc1.txt"},
        ),
        models.PointStruct(
            id=2,
            vector={DENSE_VECTOR_NAME: [0.1, 0.2, 0.3, 0.4]},
            payload={"chunk_id": "c2", "modality": "image", "source_name": "fig1.png"},
        ),
    ]
    qdrant_service.upsert_points(test_col, points)

    # Filter by modality == 'image'
    res_img = qdrant_service.client.query_points(
        collection_name=test_col,
        query=[0.1, 0.2, 0.3, 0.4],
        using=DENSE_VECTOR_NAME,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="modality", match=models.MatchValue(value="image"))]
        ),
    )
    assert len(res_img.points) == 1
    assert res_img.points[0].payload["chunk_id"] == "c2"

    # Filter by modality == 'text'
    res_txt = qdrant_service.client.query_points(
        collection_name=test_col,
        query=[0.1, 0.2, 0.3, 0.4],
        using=DENSE_VECTOR_NAME,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="modality", match=models.MatchValue(value="text"))]
        ),
    )
    assert len(res_txt.points) == 1
    assert res_txt.points[0].payload["chunk_id"] == "c1"

    qdrant_service.client.delete_collection(test_col)


@pytest.mark.skipif(
    os.environ.get("MMR_ALLOW_QDRANT_RESTART") != "1",
    reason="Restarts the live shared Qdrant container; set MMR_ALLOW_QDRANT_RESTART=1 to run",
)
def test_restart_persistence(qdrant_service):
    test_col = "test_restart_preservation"
    qdrant_service.create_versioned_collection(test_col, dense_dim=4, recreate=True)

    points = [
        models.PointStruct(
            id=101,
            vector={DENSE_VECTOR_NAME: [0.2, 0.4, 0.6, 0.8]},
            payload={"chunk_id": "p_persist", "text": "Preserved across restart"},
        )
    ]
    qdrant_service.upsert_points(test_col, points)
    assert qdrant_service.count_points(test_col) == 1

    # Restart Qdrant container
    subprocess.run(
        ["docker", "compose", "-f", "infra/qdrant/docker-compose.yml", "restart"],
        check=True,
        capture_output=True,
        text=True,
    )

    # Wait for service readiness with clean client
    ready = False
    for _ in range(30):
        time.sleep(1.0)
        try:
            fresh_service = PersistentQdrantService()
            if fresh_service.is_healthy() and fresh_service.count_points(test_col) == 1:
                ready = True
                qdrant_service._client = None
                break
        except Exception:
            pass

    assert ready is True, "Service failed to recover after container restart"
    fresh_service = PersistentQdrantService()
    retrieved = fresh_service.client.retrieve(test_col, ids=[101], with_payload=True)
    assert len(retrieved) == 1
    assert retrieved[0].payload["chunk_id"] == "p_persist"

    fresh_service.client.delete_collection(test_col)


def test_online_search_engine_no_corpus_reindexing():
    engine = PersistentSearchEngine()
    # Verify active collection resolves
    active_col = engine.get_active_collection()
    assert active_col is not None

    # Warm model weights and encoder
    _ = engine.dense_model.encode(["warmup query"])

    # Search should execute in milliseconds without rebuilding corpus
    t0 = time.perf_counter()
    res = engine.search_hybrid("roadmap sync", top_k=2)
    duration = time.perf_counter() - t0

    assert duration < 0.5, f"Online query took {duration:.4f}s, expected < 0.5s (must not rebuild corpus)"
    assert len(res) > 0


def test_failure_modes(qdrant_service):
    engine = PersistentSearchEngine()

    # 1. Empty query
    assert engine.search_dense("", top_k=5) == []
    assert engine.search_sparse("", top_k=5) == []
    assert engine.search_hybrid("", top_k=5) == []

    # 2. Unknown BM25 token: sparse returns empty, hybrid falls back gracefully to dense
    sparse_unknown = engine.search_sparse("xyznonexistentword123", top_k=5)
    assert sparse_unknown == []

    hybrid_unknown = engine.search_hybrid("xyznonexistentword123", top_k=5)
    # Dense still provides semantic nearest neighbors
    assert isinstance(hybrid_unknown, list)

    # 3. Invalid alias
    bad_engine = PersistentSearchEngine(alias_name="nonexistent_alias_xyz")
    with pytest.raises(RuntimeError, match="not assigned to any collection"):
        bad_engine.get_active_collection()
