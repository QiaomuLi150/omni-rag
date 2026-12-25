#!/usr/bin/env python3
"""Bounded M16-P retrieval reproducibility and support-recall audit.

The audit has two read-only parts:

* repeat twenty previously evaluated M16-O requests through the real gateway;
* query the same isolated collections directly at bounded depths to produce
  complete-support Recall@K curves.

Gold labels are read locally and never enter a request body. Output telemetry
contains identities, ranks, scores and hashes only; source text and media are
not copied into the audit artifacts.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import os
import time
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import httpx
from qdrant_client import QdrantClient, models

from src.gateway.model_gateway import ModelGateway
from src.search.bm25 import BM25Model


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = project_root(ROOT)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def vector_fingerprint(vector: list[float]) -> dict[str, Any]:
    packed = array("f", [float(value) for value in vector])
    return {"dimension": len(vector), "sha256": hashlib.sha256(packed.tobytes()).hexdigest()}


def aliases(value: str) -> set[str]:
    value = str(value)
    return {value, value.split(":", 1)[-1]}


def support_ids(row: dict[str, Any]) -> set[str]:
    return {str(item.get("doc_id")) for item in row.get("supporting_context") or [] if item.get("doc_id")}


def matches(candidate_ids: Iterable[str], required: set[str]) -> set[str]:
    normalized = set().union(*(aliases(value) for value in candidate_ids)) if candidate_ids else set()
    return {value for value in required if normalized.intersection(aliases(value))}


def qdrant_rows(
    client: QdrantClient,
    collection: str,
    query: Any,
    using: str,
    limit: int,
) -> list[dict[str, Any]]:
    response = client.query_points(
        collection_name=collection,
        query=query,
        using=using,
        limit=int(limit),
        with_payload=True,
        with_vectors=False,
    )
    rows = []
    for rank, point in enumerate(getattr(response, "points", response), start=1):
        payload = dict(point.payload or {})
        candidate_id = str(payload.get("item_id") or payload.get("candidate_id") or point.id)
        rows.append({
            "candidate_id": candidate_id,
            "rank": rank,
            "score": round(float(point.score), 8),
            "source_id": str(payload.get("source_id") or ""),
        })
    return rows


def rrf(channel_rows: dict[str, list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, dict[str, Any]] = {}
    for channel, rows in channel_rows.items():
        for rank, row in enumerate(rows, start=1):
            cid = str(row["candidate_id"])
            by_id.setdefault(cid, {"candidate_id": cid, "first_stage_scores": {}})
            by_id[cid]["first_stage_scores"][channel] = row.get("score", row.get("rrf_score", 0.0))
            scores[cid] += 1.0 / (60.0 + rank)
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [
        {
            **by_id[cid],
            "rrf_rank": rank,
            "rrf_score": round(scores[cid], 8),
        }
        for rank, cid in enumerate(ordered[:limit], start=1)
    ]


def curve_rows(
    rows: list[dict[str, Any]],
    evaluator: dict[str, dict[str, Any]],
    client: QdrantClient,
    embedder: ModelGateway,
    registry: dict[str, Any],
    depths: list[int],
) -> list[dict[str, Any]]:
    text_scope = registry["scopes"]["m16o_mmqa_text"]
    visual_scope = registry["scopes"]["m16o_mmqa_visual"]
    bm25 = BM25Model.load(text_scope["bm25_path"])
    result = []
    for row in rows:
        qid = str(row["qid"])
        query = str(row["question"])
        vector_result = embedder.embed_text([query])
        vector = vector_result.vectors[0]
        embedding = vector_fingerprint(vector)
        required = support_ids(evaluator[qid])
        for depth in depths:
            dense = qdrant_rows(client, text_scope["collection_name"], vector, "dense_multimodal", depth)
            sparse_record = bm25.transform_query(query)
            sparse = qdrant_rows(
                client,
                text_scope["collection_name"],
                models.SparseVector(indices=sparse_record.indices, values=sparse_record.values),
                "sparse_bm25",
                depth,
            ) if sparse_record.indices else []
            text_fused = rrf({"dense": dense, "sparse": sparse}, depth)
            visual = qdrant_rows(client, visual_scope["collection_name"], vector, "dense_multimodal", depth)
            union = {str(item["candidate_id"]) for item in text_fused} | {str(item["candidate_id"]) for item in visual}
            fused = rrf({"text": text_fused, "visual": visual}, min(40, max(depth, 12)))
            fused_ids = {str(item["candidate_id"]) for item in fused}
            result.append({
                "qid": qid,
                "question_sha256": sha256_json(query),
                "required_support_count": len(required),
                "depth": depth,
                "embedding": embedding,
                "text_dense": dense,
                "text_sparse": sparse,
                "text_channel_fused": text_fused,
                "visual_dense": visual,
                "channel_union_ids": sorted(union),
                "fusion_ids": [str(item["candidate_id"]) for item in fused],
                "channel_union_matched_support": sorted(matches(union, required)),
                "fusion_matched_support": sorted(matches(fused_ids, required)),
                "channel_union_complete": len(matches(union, required)) == len(required),
                "fusion_complete": len(matches(fused_ids, required)) == len(required),
            })
    return result


def request_body(row: dict[str, Any], per_channel_k: int = 10) -> dict[str, Any]:
    return {
        "query": str(row["question"]),
        "corpus_scope": "m16o_mmqa_unified",
        "retrieval_only": True,
        "request_options": {
            "include_evidence": True,
            "include_trace": True,
            "reranker_bypass_mode": "off",
            "retrieval_k": 20,
            "max_evidence_segments": 5,
            "multi_modal_plan": {
                "enabled": True,
                "requested_modalities": ["text", "visual"],
                "retrieval_channels": ["text", "visual"],
                "scopes": {"text": "m16o_mmqa_text", "visual": "m16o_mmqa_visual"},
                "source_filters": {},
                "per_channel_k": per_channel_k,
                "max_candidates": 12,
                "reader_evidence_budget": 5,
                "require_all_modalities": True,
                "linkage_mode": "cross_source",
                "rerank": True,
            },
        },
    }


def safe_telemetry(response: dict[str, Any]) -> dict[str, Any]:
    telemetry = response.get("telemetry") or {}
    return {
        key: telemetry.get(key)
        for key in (
            "route_selected", "routing_reason", "retrieval_channels", "candidate_count_before_fusion",
            "candidate_count_after_fusion", "candidate_count_after_reranking", "rerank_status",
            "reranker_candidate_count", "evidence_candidate_ids", "multimodal_plan",
            "multimodal_channel_stats", "retrieval_trace", "timings", "primary_failure_reason",
        )
        if key in telemetry
    }


def run_repeats(
    rows: list[dict[str, Any]],
    evaluator: dict[str, dict[str, Any]],
    endpoint: str,
    output: Path,
    repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    embedding = ModelGateway(
        embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
        reranker_url=os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
        generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
        timeout_sec=60.0,
    )
    records: list[dict[str, Any]] = []
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0), headers={"User-Agent": "M16-P-Audit"}) as client:
        for row in rows:
            qid = str(row["qid"])
            for repeat in range(repeats):
                path = output / "repeats" / f"{qid}_r{repeat + 1}.json"
                if path.exists():
                    records.append(json.loads(path.read_text(encoding="utf-8")))
                    continue
                body = request_body(row)
                record: dict[str, Any] = {
                    "state": "started",
                    "qid": qid,
                    "repeat": repeat + 1,
                    "request_sha256": sha256_json(body),
                    "question_sha256": sha256_json(str(row["question"])),
                    "required_support_count": len(support_ids(evaluator[qid])),
                    "started_at_unix": time.time(),
                }
                write_json(path, record)
                try:
                    vector = embedding.embed_text([str(row["question"])]).vectors[0]
                    record["query_embedding"] = vector_fingerprint(vector)
                    t0 = time.perf_counter()
                    response = client.post(endpoint.rstrip("/") + "/v1/search", json=body, headers={"X-Request-ID": f"m16p_audit_{qid}_r{repeat + 1}"})
                    payload = response.json()
                    record.update({
                        "state": "completed",
                        "http_status": response.status_code,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "response": {
                            "status": payload.get("status"),
                            "outcome": payload.get("outcome"),
                            "telemetry": safe_telemetry(payload),
                        },
                    })
                except Exception as exc:
                    record.update({"state": "unresolved", "error_type": type(exc).__name__, "error": str(exc)})
                record["completed_at_unix"] = time.time()
                write_json(path, record)
                records.append(record)
    by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_qid[str(record["qid"])].append(record)
    first_divergence: dict[str, str] = {}
    for qid, group in sorted(by_qid.items()):
        group.sort(key=lambda item: int(item["repeat"]))
        if any(item.get("state") != "completed" or int(item.get("http_status") or 0) != 200 for item in group):
            first_divergence[qid] = "REQUEST_OR_HTTP_FAILURE"
            continue
        if len({json.dumps(item.get("query_embedding"), sort_keys=True) for item in group}) > 1:
            first_divergence[qid] = "QUERY_EMBEDDING"
            continue
        signatures = []
        for item in group:
            t = (item.get("response") or {}).get("telemetry") or {}
            stats = t.get("multimodal_channel_stats") or {}
            trace = t.get("retrieval_trace") or {}
            signatures.append({
                "channels": {key: (stats.get(key) or {}).get("candidate_ids") for key in ("text", "visual")},
                "fusion": (stats.get("_fusion") or {}).get("candidate_ids"),
                "reranker": (trace.get("reranker") or {}).get("output_candidate_ids"),
                "selected": t.get("evidence_candidate_ids"),
            })
        labels = (("channels", "CHANNEL_RETRIEVAL_OR_QDRANT"), ("fusion", "RRF_FUSION_OR_TIE"), ("reranker", "RERANKER"), ("selected", "EVIDENCE_SELECTION"))
        first_divergence[qid] = "STABLE"
        for key, label in labels:
            if len({json.dumps(sig.get(key), sort_keys=True) for sig in signatures}) > 1:
                first_divergence[qid] = label
                break
    summary = {
        "schema": "omni-rag-m16p-retrieval-reproducibility-v1",
        "question_count": len(rows),
        "repeats_per_question": repeats,
        "records": len(records),
        "request_sha256_unique": len({str(r.get("request_sha256")) for r in records}),
        "first_divergence": dict(sorted(__import__("collections").Counter(first_divergence.values()).items())),
        "per_question_first_divergence": first_divergence,
        "retrieval_only": True,
        "reader_generations": 0,
        "unresolved_records": sum(r.get("state") != "completed" for r in records),
    }
    write_json(output / "reproducibility_summary.json", summary)
    write_jsonl(output / "reproducibility_records.jsonl", records)
    return records, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18030")
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--depths", nargs="+", type=int, default=[5, 10, 20, 40])
    args = parser.parse_args()

    requests = load_jsonl(args.requests)
    evaluator_rows = load_jsonl(args.evaluator)
    evaluator = {str(row["qid"]): row for row in evaluator_rows}
    selected = [row for row in requests if row.get("split") == "held_out"][: max(1, args.sample_count)]
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    qdrant = QdrantClient(url=args.qdrant_url)
    embedder = ModelGateway(
        embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
        reranker_url=os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
        generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
        timeout_sec=60.0,
    )
    curves = curve_rows(selected, evaluator, qdrant, embedder, registry, args.depths)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "recall_curves.jsonl", curves)
    _, repeat_summary = run_repeats(selected, evaluator, args.endpoint, args.output, max(2, args.repeats))
    summary = {
        "schema": "omni-rag-m16p-retrieval-audit-v1",
        "question_count": len(selected),
        "question_ids": [str(row["qid"]) for row in selected],
        "depths": args.depths,
        "request_material": "query_only_no_answers_or_support_ids",
        "qdrant_collections": {
            "text": registry["scopes"]["m16o_mmqa_text"]["collection_name"],
            "visual": registry["scopes"]["m16o_mmqa_visual"]["collection_name"],
        },
        "reproducibility": repeat_summary,
        "curve_records": len(curves),
    }
    write_json(args.output / "audit_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
