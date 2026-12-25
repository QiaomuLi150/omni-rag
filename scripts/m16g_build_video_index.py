#!/usr/bin/env python3
"""Build the isolated NExT-GQA temporal-video index for M16-G.

This script intentionally writes only to a loopback Qdrant endpoint supplied
on the command line.  It reuses the repository's VideoSegmenter and Qwen
multimodal embedding contract, and keeps evaluator-only questions, labels,
and gold temporal intervals out of every retrieval payload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient, models

from src.gateway.base import MultimodalInputItem
from src.gateway.model_gateway import ModelGateway
from src.video_segmenter import VideoSegmenter


COLLECTION = "eval_p3_video_v0001"
VECTOR_NAME = "dense_multimodal"
VECTOR_DIM = 2048


class IndexBuildError(RuntimeError):
    pass


def _unit(values: Sequence[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_sources(manifest: Path) -> List[Dict[str, Any]]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    rows = list(data.get("sources") or [])
    if not rows:
        raise IndexBuildError("available inference manifest contains no sources")
    seen = set()
    for row in rows:
        video_id = str(row["video_id"])
        if video_id in seen:
            raise IndexBuildError(f"duplicate source video in manifest: {video_id}")
        seen.add(video_id)
        source_path = Path(str(row["source_path"])).resolve()
        if not source_path.exists() or not source_path.is_file():
            raise IndexBuildError(f"source video is missing: {source_path}")
        row["source_path"] = str(source_path)
    return rows


def _embed_batch(gateway: ModelGateway, segments: Sequence[Any]) -> Tuple[List[List[float]], int]:
    items: List[MultimodalInputItem] = []
    spans: List[Tuple[int, int]] = []
    for segment in segments:
        start = len(items)
        items.extend(MultimodalInputItem(image_path=str(path)) for path in (segment.frame_paths or []))
        spans.append((start, len(items)))
    if not items:
        raise IndexBuildError("segment batch contains no decodable frames")
    result = gateway.embed_multimodal(items)
    vectors = list(result.vectors)
    if len(vectors) != len(items):
        raise IndexBuildError(f"embedding service returned {len(vectors)} vectors for {len(items)} frames")
    output: List[List[float]] = []
    for start, end in spans:
        if end <= start:
            raise IndexBuildError("segment has no frame vector")
        mean = np.mean([_unit(vectors[index]) for index in range(start, end)], axis=0)
        output.append(_unit(mean).astype(np.float32).tolist())
    return output, 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:16335")
    parser.add_argument("--batch-segments", type=int, default=8)
    args = parser.parse_args()
    if args.qdrant_url.rstrip("/") in {"http://127.0.0.1:6333", "http://localhost:6333", "http://127.0.0.1:6334", "http://localhost:6334"}:
        raise IndexBuildError("refusing the shared Qdrant endpoint")
    if args.batch_segments < 1:
        raise IndexBuildError("--batch-segments must be positive")

    sources = _load_sources(args.manifest)
    args.frames_root.mkdir(parents=True, exist_ok=True)
    segmenter = VideoSegmenter(output_frame_dir=str(args.frames_root), segment_duration_seconds=5.0, segment_overlap_seconds=1.0, frames_per_segment=4)
    gateway = ModelGateway(
        embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
        reranker_url=os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
        generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
    )
    client = QdrantClient(url=args.qdrant_url, timeout=120)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config={VECTOR_NAME: models.VectorParams(size=VECTOR_DIM, distance=models.Distance.COSINE)})

    all_segments: List[Tuple[Any, Dict[str, Any]]] = []
    source_metadata: Dict[str, Dict[str, Any]] = {}
    for row in sources:
        video_id = str(row["video_id"])
        source_path = Path(row["source_path"])
        source_hash = str(row.get("source_sha256") or _sha256(source_path))
        units = segmenter.segment_video(source_path, video_id=video_id, source_name=source_path.name)
        if not units:
            raise IndexBuildError(f"no segments produced for {video_id}")
        source_metadata[video_id] = {"path": str(source_path), "sha256": source_hash, "segment_count": len(units)}
        for unit in units:
            all_segments.append((unit, {"video_id": video_id, "source_sha256": source_hash}))

    index_rows: List[Dict[str, Any]] = []
    embedding_requests = 0
    next_point_id = 1
    for offset in range(0, len(all_segments), args.batch_segments):
        batch = all_segments[offset : offset + args.batch_segments]
        vectors, calls = _embed_batch(gateway, [unit for unit, _ in batch])
        embedding_requests += calls
        points = []
        for (unit, provenance), vector in zip(batch, vectors):
            item_id = str(unit.item_id)
            frame_paths = [str(Path(path).resolve()) for path in (unit.frame_paths or [])]
            payload = {
                "item_id": item_id,
                "candidate_id": item_id,
                "source_id": str(unit.source_id),
                "source_name": str(unit.source_name),
                "video_id": str(unit.source_id),
                "parent_id": str(unit.parent_id),
                "modality": "VIDEO_SEGMENT",
                "video_path": str(Path(unit.media_path).resolve()),
                "frame_paths": frame_paths,
                "start_timestamp": float(unit.start_timestamp or 0.0),
                "end_timestamp": float(unit.end_timestamp or 0.0),
                "text": str(unit.text or ""),
                "corpus": "m16g_nextgqa",
                "acl_scope": "m16g_local_evaluation",
                "metadata": {
                    "parent_id": str(unit.parent_id),
                    "segment_id": item_id,
                    "source_sha256": provenance["source_sha256"],
                    "dataset": "NExT-GQA",
                    "retrieval_contract": "Qwen3-VL-Embedding-2B frame mean",
                },
            }
            points.append(models.PointStruct(id=next_point_id, vector={VECTOR_NAME: vector}, payload=payload))
            index_rows.append({"item_id": item_id, "video_id": str(unit.source_id), "parent_id": str(unit.parent_id), "start_timestamp": float(unit.start_timestamp or 0.0), "end_timestamp": float(unit.end_timestamp or 0.0), "video_path": payload["video_path"], "frame_paths": frame_paths, "source_sha256": provenance["source_sha256"]})
            next_point_id += 1
        client.upsert(COLLECTION, points=points, wait=True)

    for field in ("video_id", "parent_id", "item_id", "modality"):
        try:
            client.create_payload_index(COLLECTION, field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
        except Exception:
            pass
    count = int(client.count(COLLECTION, exact=True).count)
    if count != len(index_rows):
        raise IndexBuildError(f"isolated index count mismatch: qdrant={count}, manifest={len(index_rows)}")
    output = {
        "schema": "omni-rag-m16g-isolated-video-index-v1",
        "collection": COLLECTION,
        "qdrant_url": args.qdrant_url,
        "vector_name": VECTOR_NAME,
        "vector_dim": VECTOR_DIM,
        "embedding_model": "Qwen/Qwen3-VL-Embedding-2B",
        "segment_duration_s": 5.0,
        "segment_overlap_s": 1.0,
        "frames_per_segment": 4,
        "source_count": len(sources),
        "segment_count": len(index_rows),
        "qdrant_point_count": count,
        "embedding_requests": embedding_requests,
        "embedded_frame_items": sum(len(row["frame_paths"]) for row in index_rows),
        "sources": source_metadata,
        "segments": index_rows,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("collection", "source_count", "segment_count", "qdrant_point_count", "embedding_requests", "embedded_frame_items")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except IndexBuildError as exc:
        print(f"m16g index refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
