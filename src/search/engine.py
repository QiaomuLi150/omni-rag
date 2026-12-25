from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from ..chunking import DocumentChunk
from ..retrieval import SearchResult, _chunk_from_payload
from .bm25 import BM25Model
from .collection_manager import CURRENT_ALIAS_NAME, CollectionManager
from .qdrant_service import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, PersistentQdrantService
from .runtime_paths import indices_dir as runtime_indices_dir

logger = logging.getLogger(__name__)


class PersistentSearchEngine:
    """Production online search engine querying Qdrant 'search_current' collection alias.
    
    Guarantees:
    - Zero online corpus re-indexing or BM25 fitting.
    - Automatic synchronisation of query-time BM25 vocabulary with the active index version.
    - Native Reciprocal Rank Fusion (RRF) combining dense HNSW and sparse BM25 retrieval.
    """

    def __init__(
        self,
        service: PersistentQdrantService | None = None,
        alias_name: str = CURRENT_ALIAS_NAME,
        dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        indices_dir: Path | str | None = None,
    ):
        self.service = service or PersistentQdrantService()
        self.client: QdrantClient = self.service.client
        self.alias_name = alias_name
        self.dense_model_name = dense_model_name
        self.indices_dir = runtime_indices_dir(indices_dir if indices_dir is not None else "data/indices")
        self.collection_manager = CollectionManager(self.service, indices_dir=self.indices_dir)

        self._dense_model: SentenceTransformer | None = None
        self._cached_active_collection: str | None = None
        self._cached_bm25_model: BM25Model | None = None

    @property
    def dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            self._dense_model = SentenceTransformer(self.dense_model_name)
        return self._dense_model

    def get_active_collection(self) -> str:
        """Resolve current collection pointed to by the alias."""
        target = self.collection_manager.get_current_alias_target(self.alias_name)
        if target is None:
            raise RuntimeError(
                f"Alias '{self.alias_name}' is not assigned to any collection. "
                "Ensure offline indexing has completed and promoted an index version."
            )
        return target

    def get_bm25_model(self) -> BM25Model:
        """Retrieve BM25 model corresponding to the currently active index version."""
        active_col = self.get_active_collection()
        if self._cached_bm25_model is not None and self._cached_active_collection == active_col:
            return self._cached_bm25_model

        bm25_path = self.indices_dir / active_col / "bm25_model.json"
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"BM25 model file for active index '{active_col}' not found at {bm25_path}. "
                "Query-time BM25 vocabulary cannot be loaded."
            )

        self._cached_bm25_model = BM25Model.load(bm25_path)
        self._cached_active_collection = active_col
        return self._cached_bm25_model

    def _build_filter(self, filters: dict[str, Any] | None) -> models.Filter | None:
        if not filters:
            return None
        must_conditions = []
        for key, value in filters.items():
            if isinstance(value, list):
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=value),
                    )
                )
            else:
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
        return models.Filter(must=must_conditions) if must_conditions else None

    def search_dense(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Perform dense vector search against the active HNSW index."""
        if not query.strip():
            return []

        active_col = self.get_active_collection()
        query_dense = self.dense_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        q_filter = self._build_filter(filters)
        hits = self.client.query_points(
            collection_name=active_col,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=max(1, top_k),
            with_payload=True,
            with_vectors=False,
        )

        return [
            SearchResult(
                chunk=_chunk_from_payload(point.payload or {}),
                score=float(point.score),
            )
            for point in getattr(hits, "points", hits)
        ]

    def search_sparse(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Perform BM25 sparse vector search against the active Qdrant sparse index."""
        if not query.strip():
            return []

        active_col = self.get_active_collection()
        bm25_model = self.get_bm25_model()
        sparse_vec = bm25_model.transform_query(query)

        if not sparse_vec.indices:
            # None of the query terms exist in index vocabulary
            return []

        q_sparse = models.SparseVector(
            indices=sparse_vec.indices,
            values=sparse_vec.values,
        )
        q_filter = self._build_filter(filters)

        hits = self.client.query_points(
            collection_name=active_col,
            query=q_sparse,
            using=SPARSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=max(1, top_k),
            with_payload=True,
            with_vectors=False,
        )

        return [
            SearchResult(
                chunk=_chunk_from_payload(point.payload or {}),
                score=float(point.score),
            )
            for point in getattr(hits, "points", hits)
        ]

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        candidate_depth_multiplier: int = 4,
    ) -> list[SearchResult]:
        """Perform hybrid retrieval using Qdrant native Prefetch and Reciprocal Rank Fusion (RRF)."""
        if not query.strip():
            return []

        active_col = self.get_active_collection()
        dense_vec = self.dense_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        bm25_model = self.get_bm25_model()
        sparse_vec = bm25_model.transform_query(query)

        q_filter = self._build_filter(filters)
        fetch_limit = max(10, top_k * candidate_depth_multiplier)

        prefetch_stages = [
            models.Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                filter=q_filter,
                limit=fetch_limit,
            )
        ]

        if sparse_vec.indices:
            prefetch_stages.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=fetch_limit,
                )
            )

        hits = self.client.query_points(
            collection_name=active_col,
            prefetch=prefetch_stages,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(1, top_k),
            with_payload=True,
            with_vectors=False,
        )

        fused_res = [
            SearchResult(
                chunk=_chunk_from_payload(point.payload or {}),
                score=float(point.score),
            )
            for point in getattr(hits, "points", hits)
        ]
        fused_res.sort(key=lambda r: (-float(r.score), str(getattr(r.chunk, "chunk_id", ""))))
        return fused_res

    def search_hybrid_with_signals(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        candidate_depth_multiplier: int = 4,
    ) -> tuple[list[SearchResult], list[SearchResult], list[SearchResult]]:
        """
        Perform hybrid retrieval while additionally capturing separate dense and sparse
        ranked candidate lists for P10B uncertainty and agreement telemetry.
        Returns: (fused_results, dense_results, sparse_results)
        Fused results are guaranteed 100% identical to search_hybrid.
        """
        if not query.strip():
            return [], [], []

        active_col = self.get_active_collection()
        dense_vec = self.dense_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        bm25_model = self.get_bm25_model()
        sparse_vec = bm25_model.transform_query(query)

        q_filter = self._build_filter(filters)
        fetch_limit = max(10, top_k * candidate_depth_multiplier)

        prefetch_stages = [
            models.Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                filter=q_filter,
                limit=fetch_limit,
            )
        ]

        q_sparse = None
        if sparse_vec.indices:
            q_sparse = models.SparseVector(
                indices=sparse_vec.indices,
                values=sparse_vec.values,
            )
            prefetch_stages.append(
                models.Prefetch(
                    query=q_sparse,
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=fetch_limit,
                )
            )

        # 1. Main fused query (exact production path)
        hits = self.client.query_points(
            collection_name=active_col,
            prefetch=prefetch_stages,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(1, top_k),
            with_payload=True,
            with_vectors=False,
        )
        fused_results = [
            SearchResult(
                chunk=_chunk_from_payload(point.payload or {}),
                score=float(point.score),
            )
            for point in getattr(hits, "points", hits)
        ]
        fused_results.sort(key=lambda r: (-float(r.score), str(getattr(r.chunk, "chunk_id", ""))))

        # 2. Observational dense ranked list
        dense_hits = self.client.query_points(
            collection_name=active_col,
            query=dense_vec,
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=max(1, top_k),
            with_payload=True,
            with_vectors=False,
        )
        dense_results = [
            SearchResult(
                chunk=_chunk_from_payload(point.payload or {}),
                score=float(point.score),
            )
            for point in getattr(dense_hits, "points", dense_hits)
        ]

        # 3. Observational sparse ranked list
        sparse_results = []
        if q_sparse is not None:
            sparse_hits = self.client.query_points(
                collection_name=active_col,
                query=q_sparse,
                using=SPARSE_VECTOR_NAME,
                query_filter=q_filter,
                limit=max(1, top_k),
                with_payload=True,
                with_vectors=False,
            )
            sparse_results = [
                SearchResult(
                    chunk=_chunk_from_payload(point.payload or {}),
                    score=float(point.score),
                )
                for point in getattr(sparse_hits, "points", sparse_hits)
            ]

        return fused_results, dense_results, sparse_results

    def search_multimodal(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        multimodal_alias: str = "search_multimodal_current",
        embedder: Any | None = None,
    ) -> list[SearchResult]:
        """Perform semantic multimodal retrieval using Qwen3-VL-Embedding-2B in Qdrant."""
        if not query.strip():
            return []

        target_col = self.collection_manager.get_current_alias_target(multimodal_alias)
        if target_col is None:
            raise RuntimeError(
                f"Multimodal alias '{multimodal_alias}' is not assigned to any collection. "
                "Ensure offline multimodal indexing has completed and promoted an index version."
            )

        if embedder is not None:
            query_vector = embedder.encode_text(query).tolist()
        else:
            from ..embeddings.qwen3_vl_embedder import Qwen3VLMultimodalEmbedder
            temp_embedder = Qwen3VLMultimodalEmbedder()
            query_vector = temp_embedder.encode_text(query).tolist()

        q_filter = self._build_filter(filters)

        res = self.client.query_points(
            collection_name=target_col,
            query=query_vector,
            using="dense_multimodal",
            limit=max(1, top_k),
            query_filter=q_filter,
            with_payload=True,
            with_vectors=False,
        )
        hits = getattr(res, "points", res)

        return [
            SearchResult(
                chunk=_chunk_from_payload(hit.payload or {}),
                score=float(hit.score),
            )
            for hit in hits
        ]


SearchEngine = PersistentSearchEngine
