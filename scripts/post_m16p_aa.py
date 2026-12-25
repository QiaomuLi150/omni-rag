#!/usr/bin/env python3
"""Bounded M16-P retrieval/reranker A/A control.

Twenty already-evaluated held-out questions are sent twice to the same
isolated baseline gateway.  Every request is retrieval-only, so the 40-call
ceiling is also the direct reranker-call ceiling and no reader generation is
possible.  Records contain fingerprints and structural telemetry, not query,
source text, or model answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def body(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": str(row["question"]),
        "corpus_scope": "m16p_mmqa_unified",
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
                "scopes": {"text": "m16p_mmqa_text", "visual": "m16p_mmqa_visual"},
                "source_filters": {},
                "per_channel_k": 10,
                "max_candidates": 12,
                "reader_evidence_budget": 5,
                "require_all_modalities": True,
                "linkage_mode": "cross_source",
                "rerank": True,
            },
        },
    }


def safe_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    telemetry = payload.get("telemetry") or {}
    stats = telemetry.get("multimodal_channel_stats") or {}
    trace = telemetry.get("retrieval_trace") or {}
    reranker = trace.get("reranker") or {}
    scores = reranker.get("output_scores") or {}
    return {
        "status": payload.get("status"),
        "outcome": payload.get("outcome"),
        "route": payload.get("route"),
        "rerank_status": telemetry.get("rerank_status"),
        "reranker_fallbacks": [value for value in telemetry.get("fallbacks") or [] if "RERANK" in str(value).upper()],
        "channel_ids": {
            channel: list((stats.get(channel) or {}).get("candidate_ids") or [])
            for channel in ("text", "visual")
        },
        "fusion_ids": list((stats.get("_fusion") or {}).get("candidate_ids") or []),
        "reranker_input_ids": list(reranker.get("input_candidate_ids") or []),
        "reranker_output_ids": list(reranker.get("output_candidate_ids") or []),
        "reranker_output_ranks": dict(reranker.get("output_ranks") or {}),
        "reranker_output_scores": {
            str(key): (value or {}).get("rerank_score")
            for key, value in scores.items()
        },
        "selected_ids": list(telemetry.get("evidence_candidate_ids") or []),
        "timings_ms": dict(payload.get("timings_ms") or {}),
        "reranker_candidate_count": telemetry.get("reranker_candidate_count"),
        "reader_physical_dispatch_count": telemetry.get("reader_physical_dispatch_count", 0),
        "reader_provider_call_count": telemetry.get("reader_provider_call_count", 0),
    }


def public_record(row: dict[str, Any], repeat: int, request_body: dict[str, Any], payload: dict[str, Any], elapsed_ms: float) -> dict[str, Any]:
    telemetry = safe_telemetry(payload)
    # Stable hashes make request/output identity auditable without preserving
    # questions or a raw candidate list in the committed artifact.
    return {
        "qid_sha256": digest(str(row["qid"])),
        "repeat": repeat,
        "question_sha256": digest(str(row["question"])),
        "request_sha256": digest(request_body),
        "response_sha256": digest(payload),
        "elapsed_ms": round(elapsed_ms, 2),
        "telemetry": {
            **{key: value for key, value in telemetry.items() if key not in {"channel_ids", "fusion_ids", "reranker_input_ids", "reranker_output_ids", "reranker_output_ranks", "reranker_output_scores", "selected_ids"}},
            "channel_fingerprints": {key: digest(value) for key, value in telemetry["channel_ids"].items()},
            "fusion_fingerprint": digest(telemetry["fusion_ids"]),
            "reranker_input_fingerprint": digest(telemetry["reranker_input_ids"]),
            "reranker_output_fingerprint": digest(telemetry["reranker_output_ids"]),
            "selected_fingerprint": digest(telemetry["selected_ids"]),
            "reranker_output_order_modalities": [str(value).split(":", 1)[0] for value in telemetry["reranker_output_ids"]],
            "reranker_output_ranks": list(telemetry["reranker_output_ranks"].values()),
            "reranker_output_scores": list(telemetry["reranker_output_scores"].values()),
        },
    }


def compare(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["qid_sha256"], []).append(record)
    comparisons = []
    for qid, values in sorted(groups.items()):
        values = sorted(values, key=lambda value: value["repeat"])
        if len(values) != 2:
            continue
        a, b = values
        ta, tb = a["telemetry"], b["telemetry"]
        score_a = ta.get("reranker_output_scores") or []
        score_b = tb.get("reranker_output_scores") or []
        score_variation = max((abs(float(x) - float(y)) for x, y in zip(score_a, score_b)), default=0.0)
        top5_a = ta.get("reranker_output_fingerprint")
        top5_b = tb.get("reranker_output_fingerprint")
        ordered_a = ta.get("reranker_output_order_modalities") or []
        ordered_b = tb.get("reranker_output_order_modalities") or []
        rank_score_a = ta.get("reranker_output_scores") or []
        rank_score_b = tb.get("reranker_output_scores") or []
        cutoff_margin = None
        if len(rank_score_a) >= 6:
            cutoff_margin = abs(float(rank_score_a[4]) - float(rank_score_a[5]))
        ties = sum(abs(float(score) - float(rank_score_a[0])) <= 1e-9 for score in rank_score_a) if rank_score_a else 0
        near_ties = sum(abs(float(score) - float(rank_score_a[0])) <= 0.005 for score in rank_score_a) if rank_score_a else 0
        comparisons.append({
            "qid_sha256": qid,
            "request_hash_identical": a["request_sha256"] == b["request_sha256"],
            "candidate_order_fingerprint_identical": ta.get("reranker_input_fingerprint") == tb.get("reranker_input_fingerprint"),
            "reranker_output_order_identical": top5_a == top5_b,
            "selected_set_fingerprint_identical": ta.get("selected_fingerprint") == tb.get("selected_fingerprint"),
            "top5_order_modality_signature_identical": ordered_a[:5] == ordered_b[:5],
            "max_abs_score_delta": round(score_variation, 8),
            "top5_cutoff_margin_repeat_a": round(cutoff_margin, 8) if cutoff_margin is not None else None,
            "top_score_tie_count_repeat_a": ties,
            "top_score_near_tie_count_repeat_a": near_ties,
            "fallback_or_timeout": bool(ta.get("reranker_fallbacks") or tb.get("reranker_fallbacks") or str(ta.get("rerank_status")) not in {"APPLIED", "OK"} or str(tb.get("rerank_status")) not in {"APPLIED", "OK"}),
        })
    return {
        "questions": len(comparisons),
        "records": len(records),
        "request_hash_unique": len({record["request_sha256"] for record in records}),
        "request_hash_identical_pairs": sum(item["request_hash_identical"] for item in comparisons),
        "candidate_order_identical_pairs": sum(item["candidate_order_fingerprint_identical"] for item in comparisons),
        "reranker_output_identical_pairs": sum(item["reranker_output_order_identical"] for item in comparisons),
        "selected_set_identical_pairs": sum(item["selected_set_fingerprint_identical"] for item in comparisons),
        "fallback_or_timeout_pairs": sum(item["fallback_or_timeout"] for item in comparisons),
        "output_variation_pairs": sum(not item["reranker_output_order_identical"] for item in comparisons),
        "selected_variation_pairs": sum(not item["selected_set_fingerprint_identical"] for item in comparisons),
        "max_score_delta": max((item["max_abs_score_delta"] for item in comparisons), default=0.0),
        "mean_score_delta": round(sum(item["max_abs_score_delta"] for item in comparisons) / len(comparisons), 8) if comparisons else 0.0,
        "near_tie_pairs": sum(item["top_score_near_tie_count_repeat_a"] > 1 for item in comparisons),
        "comparisons": comparisons,
    }


def summarize_historical(records_path: Path) -> dict[str, Any]:
    """Reconcile the previously completed M16-P v3 three-repeat control."""
    from collections import defaultdict

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in records_path.open(encoding="utf-8"):
        if line.strip():
            record = json.loads(line)
            groups[str(record["qid"])].append(record)
    output_variation = selected_variation = top5_set_variation = 0
    request_pairs = candidate_order_pairs = fallback_pairs = 0
    score_deltas: list[float] = []
    cutoff_margins: list[float] = []
    cutoff_exact_ties = cutoff_near_ties = 0
    image_signature_stable = 0
    for values in groups.values():
        values = sorted(values, key=lambda item: item.get("repeat", 0))
        if len(values) != 3:
            continue
        request_pairs += int(len({str(item.get("request_sha256")) for item in values}) == 1)
        traces = [(item.get("response") or {}).get("telemetry") or {} for item in values]
        rerankers = [(trace.get("retrieval_trace") or {}).get("reranker") or {} for trace in traces]
        inputs = [tuple(reranker.get("input_candidate_ids") or []) for reranker in rerankers]
        candidate_order_pairs += int(len(set(inputs)) == 1)
        outputs = [tuple(reranker.get("output_candidate_ids") or []) for reranker in rerankers]
        selected = [tuple(trace.get("evidence_candidate_ids") or []) for trace in traces]
        output_variation += int(len(set(outputs)) > 1)
        selected_variation += int(len(set(selected)) > 1)
        top5_set_variation += int(len({frozenset(value[:5]) for value in outputs}) > 1)
        fallback_pairs += int(any(str(reranker.get("status")) not in {"APPLIED", "OK"} for reranker in rerankers))
        image_signatures = []
        for reranker in rerankers:
            scores = reranker.get("output_scores") or {}
            image_signatures.append(tuple((key, (value or {}).get("rerank_score")) for key, value in scores.items() if str(key).startswith("image:")))
        image_signature_stable += int(len(set(image_signatures)) == 1)
        parsed_scores = []
        for reranker in rerankers:
            scores = reranker.get("output_scores") or {}
            parsed_scores.append({key: (value or {}).get("rerank_score") for key, value in scores.items()})
        for left in range(3):
            for right in range(left + 1, 3):
                for key in set(parsed_scores[left]) & set(parsed_scores[right]):
                    if parsed_scores[left][key] is not None and parsed_scores[right][key] is not None:
                        score_deltas.append(abs(float(parsed_scores[left][key]) - float(parsed_scores[right][key])))
        for reranker in rerankers:
            scores = reranker.get("output_scores") or {}
            ordered = reranker.get("output_candidate_ids") or []
            values_at_rank = [(scores.get(key) or {}).get("rerank_score") for key in ordered]
            values_at_rank = [float(value) for value in values_at_rank if value is not None]
            if len(values_at_rank) >= 6:
                margin = abs(values_at_rank[4] - values_at_rank[5])
                cutoff_margins.append(margin)
                cutoff_exact_ties += int(sum(abs(value - values_at_rank[4]) <= 1e-9 for value in values_at_rank) > 1)
                cutoff_near_ties += int(sum(abs(value - values_at_rank[4]) <= 0.005 for value in values_at_rank) > 1)
    question_count = len(groups)
    repeat_count = sum(len(values) for values in groups.values())
    return {
        "schema": "omni-rag-post-m16p-aa-historical-summary-v1",
        "source": str(records_path),
        "question_count": question_count,
        "repeat_records": repeat_count,
        "request_hash_unique": len({json.loads(line).get("request_sha256") for line in records_path.open(encoding="utf-8") if line.strip()}),
        "request_hash_identical_questions": request_pairs,
        "candidate_order_identical_questions": candidate_order_pairs,
        "reranker_output_variation_questions": output_variation,
        "reranker_top5_set_variation_questions": top5_set_variation,
        "selected_set_variation_questions": selected_variation,
        "fallback_or_timeout_questions": fallback_pairs,
        "image_score_signature_stable_questions": image_signature_stable,
        "max_pairwise_abs_score_delta": round(max(score_deltas), 8) if score_deltas else 0.0,
        "mean_pairwise_abs_score_delta": round(sum(score_deltas) / len(score_deltas), 8) if score_deltas else 0.0,
        "cutoff_margin_mean": round(sum(cutoff_margins) / len(cutoff_margins), 8) if cutoff_margins else None,
        "cutoff_margin_median": round(sorted(cutoff_margins)[len(cutoff_margins) // 2], 8) if cutoff_margins else None,
        "cutoff_margin_zero_repeats": sum(value <= 1e-9 for value in cutoff_margins),
        "cutoff_exact_tie_repeats": cutoff_exact_ties,
        "cutoff_near_tie_repeats_le_0_005": cutoff_near_ties,
        "prior_first_divergence": {"RERANKER": 10, "STABLE": 10},
        "reader_generations": 0,
        "privacy_safe_fingerprints": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = [row for row in load_jsonl(args.requests) if row.get("split") == "held_out"][:20]
    if len(rows) != 20:
        raise SystemExit(f"expected 20 held-out rows, found {len(rows)}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0), headers={"User-Agent": "Omni-RAG-Post-M16P-AA"}) as client:
        for row in rows:
            for repeat in (1, 2):
                record_path = output / "cases" / f"{row['qid']}_r{repeat}.json"
                request_body = body(row)
                if record_path.exists():
                    records.append(json.loads(record_path.read_text(encoding="utf-8")))
                    continue
                started = {
                    "state": "started",
                    "qid_sha256": digest(str(row["qid"])),
                    "repeat": repeat,
                    "request_sha256": digest(request_body),
                    "started_at_unix": time.time(),
                }
                record_path.parent.mkdir(parents=True, exist_ok=True)
                record_path.write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8")
                t0 = time.perf_counter()
                try:
                    response = client.post(
                        args.endpoint.rstrip("/") + "/v1/search",
                        json=request_body,
                        headers={"X-Request-ID": f"post_m16p_aa_{row['qid']}_r{repeat}"},
                    )
                    payload = response.json()
                    if response.status_code != 200:
                        raise RuntimeError(f"HTTP {response.status_code}")
                    record = public_record(row, repeat, request_body, payload, (time.perf_counter() - t0) * 1000.0)
                    record.update({"state": "completed", "http_status": response.status_code})
                except Exception as exc:
                    record = {**started, "state": "unresolved", "error_type": type(exc).__name__, "error": str(exc)}
                record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                records.append(record)
    result = {
        "schema": "omni-rag-post-m16p-aa-v1",
        "configuration": "same baseline cross-source plan, reranker enabled, retrieval_only",
        "question_count": 20,
        "intended_gateway_requests": 40,
        "completed_gateway_requests": sum(item.get("state") == "completed" for item in records),
        "unresolved_gateway_requests": sum(item.get("state") != "completed" for item in records),
        "intended_primary_reader_generations": 0,
        "observed_reader_dispatches": sum(int((item.get("telemetry") or {}).get("reader_physical_dispatch_count") or 0) for item in records),
        "comparison": compare([item for item in records if item.get("state") == "completed"]),
        "records_are_query_and_source_text_free": True,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=False)
    parser.add_argument("--output", type=Path, required=False)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18030")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--historical-records", type=Path, default=None)
    parser.add_argument("--historical-output", type=Path, default=None)
    args = parser.parse_args()
    if args.historical_records:
        result = summarize_historical(args.historical_records)
        if args.historical_output:
            args.historical_output.parent.mkdir(parents=True, exist_ok=True)
            args.historical_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if not args.requests or not args.output:
        parser.error("--requests and --output are required for a live A/A run")
    print(json.dumps(run(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
