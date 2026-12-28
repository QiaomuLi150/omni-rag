#!/usr/bin/env python3
"""Run a bounded, paired M16-P development evaluation of evidence selection.

The gateway receives query-only requests.  Gold support identities are loaded
after each response for local diagnostics and scoring; they are never included
in request bodies.  The harness writes a durable started record before every
POST and never retries or resends an unresolved request.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import httpx

from research.experiments.m16j_run_paired_eval import (
    _contains_forbidden_key,
    _matched_support,
    _request_body,
    score_record,
)


ROOT = project_root(repo_root(__file__))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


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


def _ids(value: Any) -> list[str]:
    if isinstance(value, dict):
        result: list[str] = []
        for key in ("candidate_id", "evidence_id", "item_id", "source_id", "document_id", "doc_id"):
            item = value.get(key)
            if item is not None and str(item).strip():
                result.append(str(item).strip())
        for child in value.values():
            if isinstance(child, (dict, list, tuple)):
                result.extend(_ids(child))
        return list(dict.fromkeys(result))
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for child in value:
            result.extend(_ids(child))
        return list(dict.fromkeys(result))
    return []


def _unique(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value).strip()))


def _support_map(gold: dict[str, Any]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for item in gold.get("supporting_context") or []:
        doc_part = str(item.get("doc_part") or "").strip().lower()
        doc_id = str(item.get("doc_id") or "").strip()
        if not doc_part or not doc_id:
            continue
        result[doc_id] = {doc_id, f"{doc_part}:{doc_id}"}
    return result


def _support_parts(gold: dict[str, Any]) -> dict[str, str]:
    return {
        str(item.get("doc_id")): str(item.get("doc_part") or "").lower()
        for item in gold.get("supporting_context") or []
        if item.get("doc_id")
    }


def _matched(ids: Iterable[str], gold: dict[str, Any]) -> set[str]:
    return _matched_support(ids, _support_map(gold))


def _telemetry(response: dict[str, Any]) -> dict[str, Any]:
    value = response.get("telemetry")
    return value if isinstance(value, dict) else {}


def _stage_ids(response: dict[str, Any], stage: str) -> set[str]:
    telemetry = _telemetry(response)
    stats = telemetry.get("multimodal_channel_stats") or {}
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "channel_union":
        return {
            str(value)
            for channel in ("text", "visual")
            for value in ((stats.get(channel) or {}).get("candidate_ids") or [])
            if value
        }
    if stage == "fusion":
        return {str(value) for value in ((stats.get("_fusion") or {}).get("candidate_ids") or []) if value}
    if stage == "reranked":
        return {str(value) for value in ((trace.get("reranker") or {}).get("output_candidate_ids") or []) if value}
    if stage == "selected":
        values = ((trace.get("evidence_selection") or {}).get("selected_ids") or [])
        return {str(value) for value in values if value} or {
            str(value) for value in telemetry.get("evidence_candidate_ids") or [] if value
        }
    if stage == "packaged":
        blocks = (telemetry.get("evidence_pack_observation") or {}).get("blocks") or []
        values = _ids(blocks)
        if values:
            return set(values)
        return _stage_ids(response, "selected")
    if stage == "delivered":
        values = _ids(response.get("evidence") or [])
        values.extend(_ids(response.get("citations") or []))
        values.extend(_stage_ids(response, "selected"))
        return set(values)
    return set()


def _native_ids(response: dict[str, Any]) -> set[str]:
    telemetry = _telemetry(response)
    native = telemetry.get("native_evidence_packaging") or {}
    values = list(native.get("candidate_ids") or [])
    values.extend(telemetry.get("context_image_candidate_ids") or [])
    return {str(value) for value in values if value and str(value) != "USER_INPUT_IMAGE"}


def _native_payload_count(response: dict[str, Any]) -> int:
    telemetry = _telemetry(response)
    native = telemetry.get("native_evidence_packaging") or {}
    return int(native.get("payload_count") or telemetry.get("context_images_delivered") or 0)


def _physical_support(response: dict[str, Any], gold: dict[str, Any]) -> tuple[set[str], bool]:
    packaged = _stage_ids(response, "packaged")
    native = _native_ids(response)
    parts = _support_parts(gold)
    delivered: set[str] = set()
    for doc_id, part in parts.items():
        aliases = {doc_id, f"{part}:{doc_id}"}
        pool = native if part == "image" else packaged
        if aliases.intersection(pool):
            delivered.add(doc_id)
    return delivered, len(delivered) == len(parts) and bool(parts)


def _dispatch_summary(response: dict[str, Any]) -> dict[str, Any]:
    telemetry = _telemetry(response)
    ledger = telemetry.get("inference_dispatches") or {}
    physical = ledger.get("physical_dispatches") or [] if isinstance(ledger, dict) else []
    completed = [row for row in physical if str(row.get("state") or "").upper() == "COMPLETED"]
    reader_dispatches = telemetry.get("reader_dispatches") or []
    return {
        "authorized_step_count": int(ledger.get("authorized_step_count") or 0) if isinstance(ledger, dict) else 0,
        "physical_dispatch_count": int(ledger.get("physical_dispatch_count") or len(physical)) if isinstance(ledger, dict) else len(physical),
        "completed_dispatch_count": len(completed),
        "reader_provider_call_count": int(telemetry.get("reader_provider_call_count") or 0),
        "reader_physical_dispatch_count": int(telemetry.get("reader_physical_dispatch_count") or 0),
        "reader_dispatch_records": len(reader_dispatches),
        "reranker_status": telemetry.get("rerank_status"),
        "reranker_candidate_count": telemetry.get("reranker_candidate_count"),
    }


def _safe_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep trace identities and accounting, excluding source text/media bytes."""
    response = {
        key: payload.get(key)
        for key in (
            "abstained", "answer", "controller_sufficient", "index_version", "outcome",
            "primary_failure_reason", "request_id", "route", "status", "stop_reason",
            "timings_ms", "usage", "warnings",
        )
        if key in payload
    }
    response["evidence"] = [
        {
            key: item.get(key)
            for key in ("candidate_id", "evidence_id", "source_id", "modality", "page_number")
            if item.get(key) is not None
        }
        for item in payload.get("evidence") or []
        if isinstance(item, dict)
    ]
    response["citations"] = [
        {
            key: item.get(key)
            for key in ("candidate_id", "evidence_id", "citation_id", "source_name", "modality")
            if item.get(key) is not None
        }
        for item in payload.get("citations") or []
        if isinstance(item, dict)
    ]
    telemetry = _telemetry(payload)
    response["telemetry"] = {
        key: telemetry.get(key)
        for key in (
            "candidate_count_before_fusion", "candidate_count_after_fusion", "candidate_count_after_reranking",
            "context_image_candidate_ids", "context_images_delivered", "context_images_rejected",
            "evidence_candidate_ids", "evidence_pack_observation", "evidence_selection_diagnostics",
            "evidence_selector", "inference_dispatches", "multimodal_channel_stats", "multimodal_delivered_modalities",
            "multimodal_plan", "native_evidence_packaging", "reader_input_fingerprint",
            "reader_input_fingerprint_status", "reader_physical_dispatch_count", "reader_provider_call_count",
            "rerank_status", "reranker_candidate_count", "retrieval_trace", "route_selected", "stage_ledger",
            "typed_contract", "citation_verifier_status",
        )
        if key in telemetry
    }
    return response


def request_record(row: dict[str, Any], gold: dict[str, Any], endpoint: str, arm: str, repeat: int, output: Path, timeout_s: float) -> dict[str, Any]:
    body = _request_body(row, "cross_source", "m16p_mmqa")
    if _contains_forbidden_key(body):
        raise ValueError("gold-bearing field leaked into request body")
    qid = str(row["qid"])
    request_id = f"post_m16p_selector_{arm}_{row['split']}_{qid}_r{repeat}"
    path = output / "cases" / f"{row['split']}_{qid}_{arm}_r{repeat}.json"
    started = {
        "schema": "omni-rag-post-m16p-selector-case-v1",
        "state": "started",
        "qid": qid,
        "split": row.get("split"),
        "arm": arm,
        "repeat": repeat,
        "endpoint": endpoint,
        "request_id": request_id,
        "request_sha256": digest(body),
        "question_sha256": digest(str(row.get("question") or "")),
        "request_material": "query_only_no_answers_or_support_ids",
        "started_at_unix": time.time(),
    }
    write_json(path, started)
    t0 = time.perf_counter()
    record = dict(started)
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0), headers={"User-Agent": "Omni-RAG-Post-M16P-Selector"}) as client:
            response = client.post(endpoint.rstrip("/") + "/v1/search", json=body, headers={"X-Request-ID": request_id})
        payload = response.json()
        record.update({
            "state": "completed" if response.status_code == 200 else "unresolved",
            "http_status": response.status_code,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        if response.status_code == 200 and isinstance(payload, dict):
            safe = _safe_response(payload)
            record["response"] = safe
            record["response_sha256"] = digest(safe)
            record["scores"] = score_record({"arm": arm, "state": "completed", "response": safe, "elapsed_ms": record["elapsed_ms"], "request_id": request_id}, gold)
            physical_ids, physical_complete = _physical_support(safe, gold)
            record["funnel"] = {
                "channel_union_ids": sorted(_stage_ids(safe, "channel_union")),
                "fusion_ids": sorted(_stage_ids(safe, "fusion")),
                "reranked_ids": sorted(_stage_ids(safe, "reranked")),
                "selected_ids": sorted(_stage_ids(safe, "selected")),
                "packaged_ids": sorted(_stage_ids(safe, "packaged")),
                "native_image_ids": sorted(_native_ids(safe)),
                "native_payload_count": _native_payload_count(safe),
                "physical_support_ids": sorted(physical_ids),
                "physical_support_complete": physical_complete,
                "reader_dispatch": _dispatch_summary(safe),
            }
        else:
            record["error_type"] = "HTTP_ERROR"
            record["error"] = str(payload)[:2000]
    except Exception as exc:
        record.update({
            "state": "unresolved",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
        })
    record["completed_at_unix"] = time.time()
    write_json(path, record)
    return record


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 2)


def summarize(records: list[dict[str, Any]], gold_by_qid: dict[str, dict[str, Any]], arm: str, repeat_count: int) -> dict[str, Any]:
    primary_records = [row for row in records if int(row.get("repeat") or 1) == 1]
    repeat_records = [row for row in records if int(row.get("repeat") or 1) != 1]
    measurement_records = primary_records or records
    completed = [row for row in measurement_records if row.get("state") == "completed" and int(row.get("http_status") or 0) == 200]
    scores = [row.get("scores") or {} for row in completed]
    funnel = [row.get("funnel") or {} for row in completed]
    latencies = [float(row["elapsed_ms"]) for row in completed if row.get("elapsed_ms") is not None]
    dispatches = [row.get("funnel", {}).get("reader_dispatch") or {} for row in completed]
    def complete_count(key: str) -> int:
        return sum(bool(row.get(key)) for row in funnel)
    def mean_value(key: str) -> float | None:
        if key.endswith("_recall"):
            values = [float(row[key]) for row in funnel if row.get(key) is not None]
        else:
            values = [float(row[key]) for row in scores if row.get(key) is not None]
        return round(mean(values), 4) if values else None
    abstained = sum(str(row.get("answer_grade")) == "ABSTAINED" for row in scores)
    correct_abstentions = sum(
        str(row.get("answer_grade")) == "ABSTAINED" and not bool(funnel[index].get("physical_support_complete"))
        for index, row in enumerate(scores)
    )
    unsupported_answers = sum(
        not bool(funnel[index].get("physical_support_complete"))
        and str(row.get("answer_grade")) not in {"ABSTAINED", "UNRESOLVED"}
        for index, row in enumerate(scores)
    )
    return {
        "schema": "omni-rag-post-m16p-selector-summary-v1",
        "arm": arm,
        "repeat_control_first_n": repeat_count,
        "development_questions": len({str(row.get("qid")) for row in measurement_records}),
        "requests": len(records),
        "primary_requests": len(measurement_records),
        "repeat_control_requests": len(repeat_records),
        "completed_http_200": len(completed),
        "unresolved": len(records) - len(completed),
        "request_sha256_unique": len({str(row.get("request_sha256")) for row in records}),
        "funnel": {
            "channel_union_complete": complete_count("channel_union_complete"),
            "fusion_complete": complete_count("fusion_complete"),
            "reranked_complete": complete_count("reranked_complete"),
            "selected_complete": complete_count("selected_complete"),
            "packaged_complete": complete_count("packaged_complete"),
            "physical_complete": complete_count("physical_support_complete"),
        },
        "mean_recall": {
            key: mean_value(key)
            for key in ("channel_union_recall", "fusion_recall", "reranked_recall", "selected_recall", "packaged_recall", "physical_recall")
        },
        "reader_dispatch_success": sum((row.get("completed_dispatch_count") or 0) > 0 for row in dispatches),
        "answer": {
            "exact_match_count": sum(bool(row.get("answer_em")) for row in scores),
            "exact_match_rate": round(sum(bool(row.get("answer_em")) for row in scores) / len(scores), 4) if scores else None,
            "mean_f1": mean_value("answer_f1"),
            "abstained": abstained,
            "correct_abstention": correct_abstentions,
            "unsupported_answer_outcomes": unsupported_answers,
            "grades": {grade: sum(row.get("answer_grade") == grade for row in scores) for grade in ("CORRECT_EM", "PARTIAL_F1", "INCORRECT", "ABSTAINED", "UNRESOLVED")},
        },
        "latency_ms": {"p50": percentile(latencies, 0.50), "p95": percentile(latencies, 0.95)},
        "inference_cost": {
            "physical_reader_dispatches": sum(int(row.get("physical_dispatch_count") or 0) for row in dispatches),
            "completed_reader_dispatches": sum(int(row.get("completed_dispatch_count") or 0) for row in dispatches),
            "reader_provider_calls": sum(int(row.get("reader_provider_call_count") or 0) for row in dispatches),
            "reranker_candidate_records": sum(int(row.get("reranker_candidate_count") or 0) for row in dispatches),
            "reranker_fallback_statuses": sum(str(row.get("reranker_status") or "").startswith("FALLBACK") for row in dispatches),
        },
        "selector_activation": sorted({str((row.get("response") or {}).get("telemetry", {}).get("evidence_selector")) for row in completed}),
        "request_ids": [str(row.get("request_id")) for row in measurement_records],
        "repeat_control": {
            "records": len(repeat_records),
            "completed_http_200": sum(row.get("state") == "completed" and int(row.get("http_status") or 0) == 200 for row in repeat_records),
        },
    }


def annotate(records: list[dict[str, Any]], gold_by_qid: dict[str, dict[str, Any]]) -> None:
    for record in records:
        if record.get("state") != "completed":
            continue
        gold = gold_by_qid[str(record["qid"])]
        support = _support_map(gold)
        required = len(support)
        funnel = record.get("funnel") or {}
        for stage, ids_key in (
            ("channel_union", "channel_union_ids"), ("fusion", "fusion_ids"), ("reranked", "reranked_ids"),
            ("selected", "selected_ids"), ("packaged", "packaged_ids"), ("physical", "physical_support_ids"),
        ):
            matched = _matched_support(funnel.get(ids_key) or [], support)
            funnel[f"{stage}_matched_support_ids"] = sorted(matched)
            funnel[f"{stage}_recall"] = round(len(matched) / required, 4) if required else None
            funnel[f"{stage}_complete"] = len(matched) == required and bool(required)
        record["funnel"] = funnel


def run(args: argparse.Namespace) -> dict[str, Any]:
    requests = [row for row in read_jsonl(args.requests) if row.get("split") == args.split]
    if args.limit:
        requests = requests[:args.limit]
    if not requests:
        raise SystemExit("no development requests selected")
    evaluator = {str(row["qid"]): row for row in read_jsonl(args.evaluator)}
    rows = [(row, 1) for row in requests]
    if args.repeat_first:
        rows.extend((row, 2) for row in requests[: args.repeat_first])
    records = [
        request_record(row, evaluator[str(row["qid"])], args.endpoint, args.arm, repeat, args.output, args.timeout_s)
        for row, repeat in rows
    ]
    annotate(records, evaluator)
    for record in records:
        if record.get("state") == "completed":
            write_json(args.output / "cases" / f"{record['split']}_{record['qid']}_{record['arm']}_r{record['repeat']}.json", record)
    summary = summarize(records, evaluator, args.arm, args.repeat_first)
    write_jsonl(args.output / "records.jsonl", records)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--arm", choices=("baseline", "source_aware"), required=True)
    parser.add_argument("--split", default="development")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--repeat-first", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=240.0)
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
