#!/usr/bin/env python3
"""Build isolated Qdrant collections for frozen M16-J/M16-K MMQA corpora.

The script uses the already deployed Qwen3-VL embedding service and the
project's BM25 implementation. It writes only uniquely named evaluation
collections; it never promotes an alias or touches a production collection.
The default names remain the immutable M16-J names; M16-K uses the explicit
collection stem/version flags to prevent accidental collection reuse.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gateway.base import MultimodalInputItem
from src.gateway.vllm_provider import VLLMProvider
from src.search.bm25 import BM25Model
from src.search.qdrant_service import PersistentQdrantService


DEFAULT_FROZEN = eval_data_root(ROOT) / "m16j" / "frozen"
DEFAULT_OUTPUT = eval_data_root(ROOT) / "m16j" / "index"
DEFAULT_COLLECTIONS = {
    "unified": "m16j_mmqa_unified_v2_13f0a5d",
    "text": "m16j_mmqa_text_v2_13f0a5d",
    "visual": "m16j_mmqa_visual_v2_13f0a5d",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_isolated_collection(client: QdrantClient, name: str, with_sparse: bool) -> None:
    if client.collection_exists(name):
        raise RuntimeError(f"refusing to reuse existing collection {name}; choose a new immutable evaluation name")
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense_multimodal": models.VectorParams(
                size=2048,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, full_scan_threshold=100),
            )
        },
        sparse_vectors_config=(
            {"sparse_bm25": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=True))}
            if with_sparse else None
        ),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=100),
    )
    for field in ("item_id", "source_id", "source_name", "modality", "m16j_scope"):
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def point_id(scope: str, item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"omni-rag-m16j:{scope}:{item_id}"))


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--text-batch", type=int, default=16)
    parser.add_argument("--image-batch", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--collection-stem", default="m16j_mmqa", help="immutable evaluation collection stem")
    parser.add_argument("--collection-version", default="v2_13f0a5d", help="immutable evaluation collection suffix")
    args = parser.parse_args()

    frozen = args.frozen.expanduser().resolve()
    output = args.output.expanduser().resolve()
    collections_by_scope = {
        scope: f"{args.collection_stem}_{scope}_{args.collection_version}"
        for scope in ("unified", "text", "visual")
    }
    if (args.collection_stem, args.collection_version) == ("m16j_mmqa", "v2_13f0a5d"):
        collections_by_scope = dict(DEFAULT_COLLECTIONS)
    rows = load_jsonl(frozen / "corpus_manifest.jsonl")
    if not rows:
        raise SystemExit("frozen corpus is empty")
    if any(any(key in row for key in ("answer", "answers", "supporting_context", "gold")) for row in rows):
        raise SystemExit("corpus manifest contains evaluator labels")

    provider = VLLMProvider(
        embedding_url="http://127.0.0.1:8001",
        timeout_sec=args.timeout,
        max_retries=0,
        resend_on_500=False,
    )
    vectors: dict[str, list[float]] = {}
    build_started = time.time()
    calls = {"embed_text": 0, "embed_multimodal": 0, "qdrant_upsert_points": 0}
    latency_ms = {"embed_text": 0.0, "embed_multimodal": 0.0}

    text_rows = [row for row in rows if row["modality"] in {"TEXT", "TABLE"}]
    for start in range(0, len(text_rows), max(1, args.text_batch)):
        batch = text_rows[start : start + max(1, args.text_batch)]
        result = provider.embed_text([str(row.get("content") or "") for row in batch])
        if result.dimension != 2048 or len(result.vectors) != len(batch):
            raise RuntimeError(f"unexpected text embedding response: dimension={result.dimension}, count={len(result.vectors)}")
        calls["embed_text"] += 1
        latency_ms["embed_text"] += float(result.latency_ms)
        for row, vector in zip(batch, result.vectors):
            vectors[row["item_id"]] = list(vector)

    image_rows = [row for row in rows if row["modality"] == "IMAGE"]
    for start in range(0, len(image_rows), max(1, args.image_batch)):
        batch = image_rows[start : start + max(1, args.image_batch)]
        items = [MultimodalInputItem(image_path=row["image_path"], mime_type=None) for row in batch]
        result = provider.embed_multimodal(items)
        if result.dimension != 2048 or len(result.vectors) != len(batch):
            raise RuntimeError(f"unexpected image embedding response: dimension={result.dimension}, count={len(result.vectors)}")
        calls["embed_multimodal"] += 1
        latency_ms["embed_multimodal"] += float(result.latency_ms)
        for row, vector in zip(batch, result.vectors):
            vectors[row["item_id"]] = list(vector)

    if set(vectors) != {str(row["item_id"]) for row in rows}:
        raise RuntimeError("not every frozen corpus item received exactly one embedding")

    bm25_by_scope: dict[str, BM25Model] = {
        "unified": BM25Model().fit([str(row.get("content") or "") for row in rows]),
        "text": BM25Model().fit([str(row.get("content") or "") for row in text_rows]),
    }
    output.mkdir(parents=True, exist_ok=True)
    for scope, model in bm25_by_scope.items():
        model.save(frozen / f"bm25_{scope}.json")

    service = PersistentQdrantService(url=args.qdrant_url, timeout=args.timeout)
    client = service.client
    for scope, collection in collections_by_scope.items():
        create_isolated_collection(client, collection, with_sparse=scope in {"unified", "text"})

    rows_by_scope = {
        "unified": rows,
        "text": text_rows,
        "visual": image_rows,
    }
    for scope, scope_rows in rows_by_scope.items():
        collection = collections_by_scope[scope]
        model = bm25_by_scope.get(scope)
        points: list[models.PointStruct] = []
        for row in scope_rows:
            content = str(row.get("content") or "")
            payload = {
                "item_id": row["item_id"],
                "source_id": row["source_id"],
                "source_name": row["source_name"],
                "modality": row["modality"],
                "text": content,
                "image_path": row.get("image_path"),
                "source_url": row.get("source_url"),
                "archive_path": row.get("archive_path"),
                "table": row.get("table"),
                "table_identity": row.get("table_identity"),
                "m16j_scope": scope,
                "metadata": {
                    "evidence_modalities": row.get("evidence_modalities") or [],
                    "source_hash_sha256": row.get("source_hash_sha256"),
                    "source_url": row.get("source_url"),
                    "archive_path": row.get("archive_path"),
                    "table_identity": row.get("table_identity"),
                    "acl_scope": "m16j:official_mmqa",
                    "license_status": "official_mmqa_source_preserved",
                },
            }
            vector: dict[str, Any] = {"dense_multimodal": vectors[row["item_id"]]}
            if model is not None:
                sparse = model.transform_document(content)
                vector["sparse_bm25"] = models.SparseVector(indices=sparse.indices, values=sparse.values)
            points.append(models.PointStruct(id=point_id(scope, row["item_id"]), vector=vector, payload=payload))
        for start in range(0, len(points), 128):
            client.upsert(collection_name=collection, points=points[start : start + 128], wait=True)
            calls["qdrant_upsert_points"] += len(points[start : start + 128])

    collections = {}
    for scope, collection in collections_by_scope.items():
        info = client.get_collection(collection)
        collections[scope] = {
            "collection": collection,
            "points": int(info.points_count or 0),
            "status": str(info.status),
            "sparse": scope in {"unified", "text"},
        }
    manifest = {
        "schema": "omni-rag-m16j-isolated-index-v1",
        "frozen_manifest_sha256": sha256_json(rows),
        "qdrant_url": args.qdrant_url,
        "collections": collections,
        "embedding_model": "Qwen/Qwen3-VL-Embedding-2B",
        "embedding_endpoint": "http://127.0.0.1:8001",
        "embedding_calls": calls,
        "embedding_latency_ms": {key: round(value, 2) for key, value in latency_ms.items()},
        "qdrant_writes_are_isolated": True,
        "production_aliases_promoted": False,
        "ingestion_elapsed_seconds": round(time.time() - build_started, 2),
        "corpus_counts": {scope: len(scope_rows) for scope, scope_rows in rows_by_scope.items()},
    }
    write_json(output / "index_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
