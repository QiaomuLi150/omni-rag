import pytest
from qdrant_client import models
from src.search.qdrant_service import PersistentQdrantService


@pytest.fixture(scope="module")
def qdrant_service():
    service = PersistentQdrantService()
    if not service.is_healthy():
        pytest.skip("Qdrant service is not running at http://127.0.0.1:6333")
    return service


def test_forced_hnsw_indexing_and_traversal(qdrant_service):
    test_col = "test_forced_hnsw_unit"
    client = qdrant_service.client

    if test_col in [c.name for c in client.get_collections().collections]:
        client.delete_collection(test_col)

    # Configure low full_scan_threshold to strictly force HNSW graph traversal
    client.create_collection(
        collection_name=test_col,
        vectors_config={
            "dense_text": models.VectorParams(
                size=4,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                    full_scan_threshold=10,
                ),
            )
        },
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100,
            full_scan_threshold=10,
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=10,
        ),
    )

    # Insert 25 points (> 10 full_scan_threshold)
    points = [
        models.PointStruct(
            id=i,
            vector={"dense_text": [0.1 * (i % 3), 0.2 * (i % 2), 0.3 * (i % 4), 0.4]},
            payload={"idx": i},
        )
        for i in range(25)
    ]
    client.upsert(collection_name=test_col, points=points, wait=True)

    info = client.get_collection(test_col)
    assert info.points_count == 25
    assert info.config.hnsw_config.full_scan_threshold == 10

    # Execute search with explicit SearchParams enforcing HNSW traversal
    res = client.query_points(
        collection_name=test_col,
        query=[0.1, 0.2, 0.3, 0.4],
        using="dense_text",
        search_params=models.SearchParams(
            hnsw_ef=8,
            exact=False,
            indexed_only=True,
        ),
        limit=5,
    )
    assert len(res.points) == 5

    client.delete_collection(test_col)
