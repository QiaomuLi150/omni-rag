#!/usr/bin/env python3
"""Run one bounded retrieval-only M16-P development or evaluation arm."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from m16p_retrieval_audit import (
    load_jsonl,
    matches,
    request_body,
    safe_telemetry,
    sha256_json,
    support_ids,
    write_json,
    write_jsonl,
)


def stage_ids(telemetry: dict[str, Any], stage: str) -> set[str]:
    stats = telemetry.get("multimodal_channel_stats") or {}
    if stage == "channel_union":
        return {
            str(value)
            for channel in ("text", "visual")
            for value in ((stats.get(channel) or {}).get("candidate_ids") or [])
        }
    if stage == "fusion":
        return {str(value) for value in ((stats.get("_fusion") or {}).get("candidate_ids") or [])}
    return {str(value) for value in telemetry.get("evidence_candidate_ids") or []}


def run(args: argparse.Namespace) -> dict[str, Any]:
    requests = load_jsonl(args.requests)
    evaluator_rows = load_jsonl(args.evaluator)
    evaluator = {str(row["qid"]): row for row in evaluator_rows}
    selected = [row for row in requests if row.get("split") == args.split]
    if args.limit:
        selected = selected[: args.limit]
    if not selected:
        raise SystemExit("selected cohort is empty")
    output = args.output.resolve()
    records: list[dict[str, Any]] = []
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0), headers={"User-Agent": "M16-P-Retrieval-Eval"}) as client:
        for row in selected:
            qid = str(row["qid"])
            path = output / "cases" / f"{row['split']}_{qid}.json"
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            body = request_body(row, per_channel_k=args.per_channel_k)
            record: dict[str, Any] = {
                "state": "started",
                "qid": qid,
                "split": row["split"],
                "request_sha256": sha256_json(body),
                "question_sha256": sha256_json(row["question"]),
                "started_at_unix": time.time(),
            }
            write_json(path, record)
            try:
                started = time.perf_counter()
                response = client.post(
                    args.endpoint.rstrip("/") + "/v1/search",
                    json=body,
                    headers={"X-Request-ID": f"m16p_{args.prefix}_{row['split']}_{qid}"},
                )
                payload = response.json()
                telemetry = payload.get("telemetry") or {}
                record.update({
                    "state": "completed",
                    "http_status": response.status_code,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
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

    scored: list[dict[str, Any]] = []
    for record in records:
        qid = str(record["qid"])
        gold = evaluator[qid]
        response = record.get("response") or {}
        telemetry = response.get("telemetry") or {}
        required = support_ids(gold)
        channel = stage_ids(telemetry, "channel_union")
        fusion = stage_ids(telemetry, "fusion")
        selected_ids = stage_ids(telemetry, "selected")
        matched_channel = matches(channel, required)
        matched_fusion = matches(fusion, required)
        matched_selected = matches(selected_ids, required)
        first_loss = "NONE"
        if len(matched_channel) < len(required):
            first_loss = "CHANNEL_RETRIEVAL"
        elif len(matched_fusion) < len(required):
            first_loss = "RRF_FUSION"
        elif len(matched_selected) < len(required):
            first_loss = "EVIDENCE_SELECTION"
        scored.append({
            "qid": qid,
            "required_support_count": len(required),
            "channel_union_recall": round(len(matched_channel) / len(required), 4) if required else None,
            "fusion_recall": round(len(matched_fusion) / len(required), 4) if required else None,
            "selected_recall": round(len(matched_selected) / len(required), 4) if required else None,
            "channel_union_complete": len(matched_channel) == len(required),
            "fusion_complete": len(matched_fusion) == len(required),
            "selected_complete": len(matched_selected) == len(required),
            "required_modalities": gold.get("required_modalities") or [],
            "question_type": gold.get("question_type"),
            "first_loss": first_loss,
            "timings_ms": (telemetry.get("timings") or {}),
            "rerank_status": telemetry.get("rerank_status"),
            "reranker_candidate_count": telemetry.get("reranker_candidate_count"),
            "effective_channel_budgets": {
                channel: (telemetry.get("multimodal_channel_stats") or {}).get(channel, {}).get("effective_k")
                for channel in ("text", "visual", "_fusion")
            },
        })

    def mean(key: str) -> float | None:
        values = [float(row[key]) for row in scored if row[key] is not None]
        return round(sum(values) / len(values), 4) if values else None

    summary = {
        "schema": "omni-rag-m16p-retrieval-only-arm-v1",
        "arm": args.prefix,
        "split": args.split,
        "records": len(records),
        "completed_http_200": sum(r.get("state") == "completed" and int(r.get("http_status") or 0) == 200 for r in records),
        "unresolved": sum(r.get("state") != "completed" for r in records),
        "request_sha256_unique": len({str(r.get("request_sha256")) for r in records}),
        "reader_generations": 0,
        "mean_channel_union_recall": mean("channel_union_recall"),
        "mean_fusion_recall": mean("fusion_recall"),
        "mean_selected_recall": mean("selected_recall"),
        "complete_channel_union": sum(r["channel_union_complete"] for r in scored),
        "complete_fusion": sum(r["fusion_complete"] for r in scored),
        "complete_selected": sum(r["selected_complete"] for r in scored),
        "first_loss": dict(Counter(r["first_loss"] for r in scored)),
        "mean_retrieval_ms": round(sum(float((r["timings_ms"] or {}).get("retrieval_ms") or 0.0) for r in scored) / len(scored), 2),
        "mean_reranking_ms": round(sum(float((r["timings_ms"] or {}).get("reranking_ms") or 0.0) for r in scored) / len(scored), 2),
        "m16p_effective_budgets": sorted({json.dumps(r["effective_channel_budgets"], sort_keys=True) for r in scored}),
    }
    write_jsonl(output / "scores.jsonl", scored)
    write_json(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18030")
    parser.add_argument("--split", default="held_out")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-channel-k", type=int, default=10)
    parser.add_argument("--prefix", default="baseline")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
