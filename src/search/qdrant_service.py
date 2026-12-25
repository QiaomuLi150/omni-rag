from __future__ import annotations

import os
from typing import Any
from qdrant_client import QdrantClient, models

DEFAULT_QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
DENSE_VECTOR_NAME = "dense_text"
SPARSE_VECTOR_NAME = "sparse_bm25"
DEFAULT_DENSE_DIM = 384
DEFAULT_HNSW_M = 16
DEFAULT_HNSW_EF_CONSTRUCT = 100


class PersistentQdrantService:
    """Service client for managing the self-hosted persistent Qdrant instance."""

    def __init__(self, url: str | None = None, api_key: str | None = None, timeout: float = 30.0):
        self.url = url or os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)
        self.api_key = api_key or os.environ.get("QDRANT_API_KEY")
        self.timeout = timeout
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(
                url=self.url,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        return self._client

    def is_healthy(self) -> bool:
        try:
            # Simple check via get_collections
            self.client.get_collections()
            return True
        except Exception:
            return False

    def server_info(self) -> dict[str, Any]:
        """Fetch server metadata."""
        import urllib.request
        import json
        
        try:
            with urllib.request.urlopen(f"{self.url.rstrip('/')}/", timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"error": str(e), "url": self.url}

    def create_versioned_collection(
        self,
        collection_name: str,
        dense_dim: int = DEFAULT_DENSE_DIM,
        hnsw_m: int = DEFAULT_HNSW_M,
        hnsw_ef_construct: int = DEFAULT_HNSW_EF_CONSTRUCT,
        recreate: bool = False,
    ) -> None:
        """Create a versioned collection with named dense HNSW and named sparse BM25 vectors."""
        existing = {c.name for c in self.client.get_collections().collections}
        if collection_name in existing:
            if recreate:
                self.client.delete_collection(collection_name)
            else:
                return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=hnsw_m,
                        ef_construct=hnsw_ef_construct,
                    ),
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            },
        )

        # Create payload keyword indices for high-selectivity filtering
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="modality",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="source_name",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def upsert_points(
        self,
        collection_name: str,
        points: list[models.PointStruct],
        batch_size: int = 128,
        wait: bool = True,
    ) -> int:
        """Batch upsert points into a collection."""
        total = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=wait,
            )
            total += len(batch)
        return total

    def count_points(self, collection_name: str) -> int:
        try:
            res = self.client.count(collection_name=collection_name, exact=True)
            return int(getattr(res, "count", 0))
        except Exception:
            return 0

    def collection_details(self, collection_name: str) -> dict[str, Any]:
        info = self.client.get_collection(collection_name=collection_name)
        return {
            "name": collection_name,
            "status": str(info.status),
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "dense_params": str(info.config.params.vectors),
            "sparse_params": str(info.config.params.sparse_vectors),
        }
