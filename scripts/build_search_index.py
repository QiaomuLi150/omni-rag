from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from qdrant_client import models
from sentence_transformers import SentenceTransformer

from src.chunking import DocumentChunk, assign_chunk_ids, add_parent_metadata
from src.ingest import (
    chunks_from_csv_bytes,
    chunks_from_pdf_bytes,
    chunks_from_text_bytes,
    load_sample_chunks,
)
from src.retrieval import _point_id, _payload_for_chunk
from src.search.bm25 import BM25Model
from src.search.collection_manager import CURRENT_ALIAS_NAME, CollectionManager
from src.search.qdrant_service import (
    DEFAULT_DENSE_DIM,
    DEFAULT_HNSW_EF_CONSTRUCT,
    DEFAULT_HNSW_M,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    PersistentQdrantService,
)


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def load_chunks_from_path(source_path: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    if source_path.is_file():
        files = [source_path]
    elif source_path.is_dir():
        files = sorted(source_path.rglob("*"))
    else:
        return []

    for file_path in files:
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_bytes()
            suffix = file_path.suffix.lower()
            rel_name = file_path.name
            if suffix in {".txt", ".md", ".jsonl", ".json"}:
                new_chunks = chunks_from_text_bytes(content, rel_name)
            elif suffix == ".csv":
                new_chunks = chunks_from_csv_bytes(content, rel_name)
            elif suffix == ".pdf":
                new_chunks = chunks_from_pdf_bytes(content, rel_name)
            else:
                continue
            chunks.extend(new_chunks)
        except Exception as e:
            print(f"Warning: Failed to ingest {file_path}: {e}")

    return add_parent_metadata(assign_chunk_ids(chunks))


def build_and_promote_index(
    chunks: list[DocumentChunk],
    source_label: str = "custom",
    version_name: str | None = None,
    dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    indices_dir: Path | str = "data/indices",
    qdrant_url: str | None = None,
    batch_size: int = 128,
    skip_promotion_if_invalid: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    indices_path = Path(indices_dir)
    indices_path.mkdir(parents=True, exist_ok=True)

    service = PersistentQdrantService(url=qdrant_url)
    if not service.is_healthy():
        raise ConnectionError(f"Cannot connect to Qdrant service at {service.url}. Is the service running?")

    col_mgr = CollectionManager(service, indices_dir=indices_path)
    target_version = version_name or col_mgr.next_version_name()
    print(f"=== Starting Offline Index Build for '{target_version}' ===")
    print(f"Source: {source_label} ({len(chunks)} chunks)")

    valid_chunks = [c for c in chunks if c.text.strip()]
    if not valid_chunks:
        raise ValueError("Cannot build index: corpus contains zero non-empty chunks.")

    # 1. Fit and serialize BM25 Model
    print("Fitting BM25 model...")
    bm25 = BM25Model().fit([c.text for c in valid_chunks])
    manifest_dir = indices_path / target_version
    manifest_dir.mkdir(parents=True, exist_ok=True)
    bm25_path = manifest_dir / "bm25_model.json"
    bm25.save(bm25_path)
    print(f"Saved BM25 model (vocab: {len(bm25.vocab)}, avgdl: {bm25.avg_doc_len:.2f}) -> {bm25_path}")

    # 2. Dense Embeddings
    print(f"Generating dense embeddings with {dense_model_name}...")
    embed_start = time.perf_counter()
    dense_model = SentenceTransformer(dense_model_name)
    dense_embeddings = dense_model.encode(
        [c.text for c in valid_chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    dense_dim = int(dense_embeddings.shape[1])
    embed_time = time.perf_counter() - embed_start
    print(f"Generated {len(dense_embeddings)} dense vectors ({dense_dim}d) in {embed_time:.2f}s")

    # 3. Create versioned collection
    print(f"Creating versioned collection '{target_version}'...")
    service.create_versioned_collection(
        collection_name=target_version,
        dense_dim=dense_dim,
        hnsw_m=DEFAULT_HNSW_M,
        hnsw_ef_construct=DEFAULT_HNSW_EF_CONSTRUCT,
        recreate=True,
    )

    # 4. Construct points with dual vectors and payloads
    print("Preparing and upserting points...")
    points: list[models.PointStruct] = []
    for chunk, dense_vec in zip(valid_chunks, dense_embeddings):
        sparse_rec = bm25.transform_document(chunk.text)
        point_id = _point_id(chunk)
        payload = _payload_for_chunk(chunk)
        payload["index_version"] = target_version

        vector_dict: dict[str, Any] = {
            DENSE_VECTOR_NAME: dense_vec.tolist(),
        }
        if sparse_rec.indices:
            vector_dict[SPARSE_VECTOR_NAME] = models.SparseVector(
                indices=sparse_rec.indices,
                values=sparse_rec.values,
            )

        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector_dict,
                payload=payload,
            )
        )

    upsert_start = time.perf_counter()
    service.upsert_points(target_version, points, batch_size=batch_size, wait=True)
    upsert_time = time.perf_counter() - upsert_start
    print(f"Upserted {len(points)} points in {upsert_time:.2f}s")

    # 5. Verify point count
    stored_count = service.count_points(target_version)
    if stored_count != len(points):
        raise RuntimeError(f"Point count mismatch! Upserted {len(points)}, but Qdrant reports {stored_count}")

    # 6. Validation queries
    print("Running offline validation queries...")
    validation_passed = False
    try:
        sample_q = valid_chunks[0].text[:60]
        # Test dense
        q_dense = dense_model.encode([sample_q], convert_to_numpy=True, normalize_embeddings=True)[0].tolist()
        hits_dense = service.client.query_points(
            collection_name=target_version,
            query=q_dense,
            using=DENSE_VECTOR_NAME,
            limit=3,
        )
        assert len(hits_dense.points) > 0, "Validation query: dense search returned zero results"

        # Test hybrid RRF
        q_sparse = bm25.transform_query(sample_q)
        prefetch = [
            models.Prefetch(query=q_dense, using=DENSE_VECTOR_NAME, limit=5),
        ]
        if q_sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=q_sparse.indices, values=q_sparse.values),
                    using=SPARSE_VECTOR_NAME,
                    limit=5,
                )
            )
        hits_hybrid = service.client.query_points(
            collection_name=target_version,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=3,
        )
        assert len(hits_hybrid.points) > 0, "Validation query: hybrid search returned zero results"
        validation_passed = True
        print("Validation queries passed successfully!")
    except Exception as e:
        print(f"Validation query failed: {e}")
        if skip_promotion_if_invalid:
            raise

    # 7. Write index manifest
    git_sha = get_git_commit()
    manifest = {
        "index_version": target_version,
        "collection_name": target_version,
        "alias": CURRENT_ALIAS_NAME,
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_corpus": source_label,
        "chunk_count": len(valid_chunks),
        "point_count": stored_count,
        "dense": {
            "model": dense_model_name,
            "dimension": dense_dim,
            "distance": "cosine",
            "hnsw": {
                "m": DEFAULT_HNSW_M,
                "ef_construct": DEFAULT_HNSW_EF_CONSTRUCT,
            },
        },
        "sparse": {
            "method": "BM25",
            "k1": bm25.k1,
            "b": bm25.b,
            "vocab_size": len(bm25.vocab),
            "avg_doc_len": bm25.avg_doc_len,
        },
        "git_commit": git_sha,
        "build_duration_s": round(time.perf_counter() - t0, 3),
    }

    manifest_file = col_mgr.save_index_manifest(target_version, manifest)
    print(f"Saved index manifest -> {manifest_file}")

    # 8. Promote alias atomically
    promotion_info = {}
    if validation_passed:
        print(f"Promoting alias '{CURRENT_ALIAS_NAME}' -> '{target_version}'...")
        promotion_info = col_mgr.promote_alias(target_version, CURRENT_ALIAS_NAME)
        print(f"Alias promotion complete: {promotion_info}")

    total_time = time.perf_counter() - t0
    print(f"=== Offline Index Build Complete in {total_time:.2f}s ===")

    return {
        "target_version": target_version,
        "point_count": stored_count,
        "manifest": manifest,
        "promotion": promotion_info,
        "duration_s": total_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Offline Indexing Pipeline for Persistent Qdrant Hybrid Search.")
    parser.add_argument("--corpus-dir", help="Directory containing documents to ingest.")
    parser.add_argument("--sample-data", action="store_true", help="Use repository sample data.")
    parser.add_argument("--version", help="Explicit version name (e.g. rag_search_v0001).")
    parser.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--qdrant-url", default=None)
    args = parser.parse_args()

    sample_dir = PROJECT_DIR / "sample_data"
    if args.corpus_dir:
        chunks = load_chunks_from_path(Path(args.corpus_dir))
        source_label = str(args.corpus_dir)
    else:
        chunks = load_chunks_from_path(sample_dir)
        source_label = "sample_data"

    if not chunks:
        print("Error: No chunks loaded.")
        sys.exit(1)

    build_and_promote_index(
        chunks=chunks,
        source_label=source_label,
        version_name=args.version,
        dense_model_name=args.dense_model,
        qdrant_url=args.qdrant_url,
    )


if __name__ == "__main__":
    main()
