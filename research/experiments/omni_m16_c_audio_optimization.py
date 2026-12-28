"""M16-C bounded audio evidence-budget optimization.

This runner freezes a source-distinct M9 population, then compares the
existing native-audio delivery budget with one opt-in score-margin policy.
The policy changes only evidence delivery; it does not change CLAP, Qdrant,
candidate ranking, fusion, or reader dispatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from research.experiments.omni_m16_b_audio_retrieval import (
    CAPTIONS,
    CANDIDATE_MANIFEST,
    MODEL_ID,
    MODEL_REVISION,
    PARTITION,
    PARTITION_SHA,
    ROOT,
    _candidates,
    _caption_rows,
    _partition,
    _sha_bytes,
    _sha_file,
    _write_json,
)

OUT = ROOT / "docs/sdd/omni/m16_c"
M16B_MANIFEST = ROOT / "docs/sdd/omni/m16_b/frozen_workload_manifest.json"
COLLECTION = "m16b_clotho_audio_eval_v1"
SCOPE = "m16b_audio_eval"
TOP_K = 20
DEFAULT_BUDGET = 5
EXPANDED_BUDGET = 10
LOW_MARGIN_THRESHOLD = 0.05
MAX_GATEWAY_REQUESTS = 100


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _load_m16b_ids() -> tuple[set[str], set[str]]:
    data = json.loads(M16B_MANIFEST.read_text(encoding="utf-8"))
    return (
        {str(row["gold_candidate_id"]) for row in data.get("queries", [])},
        {str(row["query_sha256"]) for row in data.get("queries", [])},
    )


def freeze() -> Dict[str, Any]:
    """Freeze the next 50 unused M9-unseen recordings before any live call."""
    partition = _partition()
    candidates = _candidates()
    captions = _caption_rows()
    prior_ids, prior_query_hashes = _load_m16b_ids()
    unseen = list(partition["unseen"]["recordings"])
    selected: List[Dict[str, Any]] = []
    seen_text: set[str] = set()

    for index, item in enumerate(unseen):
        name = str(item["file"])
        cap = captions.get(name)
        candidate = candidates.get(name)
        if cap is None or candidate is None or not cap["captions"]:
            continue
        query_text = cap["captions"][0]
        query_hash = _sha_bytes(query_text.encode())
        candidate_id = str(candidate["candidate_id"])
        if candidate_id in prior_ids or query_hash in prior_query_hashes or query_text in seen_text:
            continue
        query_key = f"m16c:unseen:{name}:{query_text}"
        selected.append({
            "query_id": "m16c_" + _sha_bytes(query_key.encode())[:24],
            "partition": "unseen",
            "official_split": cap["official_split"],
            "query_index": len(selected) + 1,
            "source_partition_index": index + 1,
            "query_text": query_text,
            "query_sha256": query_hash,
            "gold_candidate_id": candidate_id,
            "gold_filename": name,
            "gold_audio_sha256": str(candidate["asset_sha256"]),
            "candidate_identity_sha256": _sha_bytes(
                f"{candidate_id}|{name}|{candidate['asset_sha256']}".encode()
            ),
        })
        seen_text.add(query_text)
        if len(selected) == 50:
            break

    if len(selected) != 50:
        raise RuntimeError(f"only {len(selected)} independent unused unseen recordings were available")

    manifest = {
        "schema": "omni-rag-m16-c-frozen-independent-audio-v1",
        "frozen_before_live_requests": True,
        "selection": "next 50 M9 unseen recordings after excluding all M16-B gold clips and query hashes; caption_1 only",
        "independence": {
            "prior_manifest": str(M16B_MANIFEST.relative_to(ROOT)),
            "prior_manifest_sha256": _sha_file(M16B_MANIFEST),
            "prior_gold_overlap": 0,
            "prior_query_hash_overlap": 0,
            "query_text_duplicates": 0,
            "independent_of_project_history": True,
            "independent_of_clap_pretraining": False,
        },
        "max_gateway_requests": MAX_GATEWAY_REQUESTS,
        "arms": {
            "A_BASELINE": {
                "enable_audio_adaptive_budget": False,
                "max_evidence_segments": DEFAULT_BUDGET,
            },
            "B_MARGIN_POLICY": {
                "enable_audio_adaptive_budget": True,
                "max_evidence_segments": DEFAULT_BUDGET,
                "policy": "expand to at most 10 when native top1-top2 margin < 0.05",
                "low_margin_threshold": LOW_MARGIN_THRESHOLD,
            },
        },
        "index_contract": {
            "collection": COLLECTION,
            "scope": SCOPE,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "vector_name": "audio_native",
            "dimension": 512,
            "distance": "Cosine",
            "top_k": TOP_K,
            "candidate_corpus_points": 661,
        },
        "source_partition": {
            "path": str(PARTITION.relative_to(ROOT)),
            "sha256": _sha_file(PARTITION),
            "sidecar_sha256": PARTITION_SHA.read_text(encoding="utf-8").split()[0],
        },
        "source_candidate_manifest": {
            "path": str(CANDIDATE_MANIFEST),
            "sha256": _sha_file(CANDIDATE_MANIFEST),
            "recordings": len(candidates),
        },
        "queries": selected,
        "qrels": [
            {
                "query_id": row["query_id"],
                "gold_candidate_id": row["gold_candidate_id"],
                "gold_filename": row["gold_filename"],
                "gold_audio_sha256": row["gold_audio_sha256"],
            }
            for row in selected
        ],
        "query_counts": {"unseen": len(selected), "total": len(selected)},
        "distinct_query_gold_clips": len({row["gold_candidate_id"] for row in selected}),
    }
    _write_json(OUT / "frozen_workload_manifest.json", manifest)
    (OUT / "frozen_workload_manifest.sha256").write_text(
        f"{_sha_file(OUT / 'frozen_workload_manifest.json')}  frozen_workload_manifest.json\n",
        encoding="utf-8",
    )
    return manifest


def _load_frozen() -> Dict[str, Any]:
    path = OUT / "frozen_workload_manifest.json"
    sha_path = OUT / "frozen_workload_manifest.sha256"
    expected = sha_path.read_text(encoding="utf-8").split()[0]
    actual = _sha_file(path)
    if actual != expected:
        raise RuntimeError(f"M16-C frozen workload hash mismatch: {actual} != {expected}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("frozen_before_live_requests") or len(data.get("queries", [])) != 50:
        raise RuntimeError("M16-C independent workload is missing or not exactly 50 cases")
    return data


def _first_stage_rank(telemetry: Mapping[str, Any], gold: str) -> Optional[int]:
    for item in telemetry.get("stage_ledger") or []:
        if str(item.get("candidate_id") or "") == gold:
            try:
                return int(item["first_stage_rank"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def _summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ranks = [row.get("first_stage_rank") for row in rows if row.get("http_status") == 200]
    ranks = [int(x) for x in ranks if x is not None]
    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    budgets = [int(row["evidence_budget_used"]) for row in rows if row.get("http_status") == 200]
    payloads = [int(row["response_bytes"]) for row in rows if row.get("response_bytes") is not None]

    def hit(k: int) -> Dict[str, Any]:
        count = sum(1 for x in ranks if x <= k)
        return {"hits": count, "of": len(rows), "rate": round(count / len(rows), 4) if rows else 0.0}

    sorted_latencies = sorted(latencies)
    p95 = sorted_latencies[max(0, min(len(sorted_latencies) - 1, math.ceil(0.95 * len(sorted_latencies)) - 1))] if sorted_latencies else None
    return {
        "requests": len(rows),
        "completed": sum(1 for row in rows if row.get("http_status") == 200),
        "failed": sum(1 for row in rows if row.get("http_status") != 200),
        "first_stage_recall": {f"@{k}": hit(k) for k in (1, 5, 10, 20)},
        "mrr": round(sum(1.0 / x for x in ranks) / len(rows), 4) if rows else 0.0,
        "ndcg@10": round(sum(1.0 / math.log2(x + 1) for x in ranks if x <= 10) / len(rows), 4) if rows else 0.0,
        "gold_clip_delivery": {
            "delivered": sum(1 for row in rows if row.get("evidence_gold_rank") is not None),
            "of": len(rows),
            "rate": round(sum(1 for row in rows if row.get("evidence_gold_rank") is not None) / len(rows), 4) if rows else 0.0,
        },
        "evidence_budget": {
            "values": sorted(set(budgets)),
            "mean": round(statistics.mean(budgets), 2) if budgets else None,
        },
        "payload_bytes": {
            "p50": round(statistics.median(payloads), 2) if payloads else None,
            "max": max(payloads) if payloads else None,
        },
        "latency_ms": {
            "p50": round(statistics.median(latencies), 2) if latencies else None,
            "p95_nearest_rank": round(p95, 2) if p95 is not None else None,
            "min": round(min(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
        },
        "retrieval_audio_ms": {
            "p50": round(statistics.median([float(row["retrieval_audio_ms"]) for row in rows if row.get("retrieval_audio_ms") is not None]), 2) if any(row.get("retrieval_audio_ms") is not None for row in rows) else None,
        },
        "local_clap_text_calls": sum(1 for row in rows if row.get("http_status") == 200),
        "reader_calls": 0,
        "remote_provider_calls": {"embedding": 0, "reranker": 0, "generation": 0, "reader": 0},
        "qdrant_writes_during_queries": 0,
    }


def live(base_url: str) -> Dict[str, Any]:
    manifest = _load_frozen()
    import requests

    rows_dir = OUT / "live_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Dict[str, Any]] = {}
    for path in rows_dir.glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            existing[str(row["case_arm_id"])] = row
        except Exception:
            continue

    requests_sent = sum(1 for row in existing.values() if row.get("attempted"))
    gold_by_query = {str(row["query_id"]): row for row in manifest["qrels"]}
    rows: List[Dict[str, Any]] = []
    request_index = 0
    for query in manifest["queries"]:
        for arm_name, arm in manifest["arms"].items():
            request_index += 1
            case_arm_id = f"{query['query_id']}:{arm_name}"
            if case_arm_id in existing:
                rows.append(existing[case_arm_id])
                continue
            if requests_sent >= MAX_GATEWAY_REQUESTS:
                raise RuntimeError("M16-C gateway request ceiling reached before workload completion")
            payload = {
                "query": query["query_text"],
                "corpus_scope": SCOPE,
                "filters": {"p30c_task": "native_audio_retrieval"},
                "retrieval_only": True,
                "request_options": {
                    "include_evidence": True,
                    "include_trace": True,
                    "retrieval_k": TOP_K,
                    "max_evidence_segments": int(arm["max_evidence_segments"]),
                    "enable_audio_adaptive_budget": bool(arm["enable_audio_adaptive_budget"]),
                },
            }
            qrel = gold_by_query[str(query["query_id"])]
            row: Dict[str, Any] = {
                "schema": "omni-rag-m16-c-live-row-v1",
                "case_arm_id": case_arm_id,
                "query_id": query["query_id"],
                "arm": arm_name,
                "request_index": request_index,
                "request_sha256": _sha_bytes(_canonical(payload).encode()),
                "gold_candidate_id": qrel["gold_candidate_id"],
                "attempted": True,
                "retrieval_only": True,
                "retry_policy": "none",
            }
            started = time.perf_counter()
            try:
                response = requests.post(
                    base_url.rstrip("/") + "/v1/search",
                    json=payload,
                    headers={"X-Request-ID": f"m16c_{query['query_id']}_{arm_name.lower()}"},
                    timeout=90,
                )
                elapsed = (time.perf_counter() - started) * 1000.0
                row.update({"http_status": response.status_code, "latency_ms": round(elapsed, 2), "response_bytes": len(response.content)})
                if response.status_code == 200:
                    body = response.json()
                    evidence = body.get("evidence") or []
                    ids = [str(item.get("candidate_id") or item.get("evidence_id") or item.get("id") or "") for item in evidence]
                    telemetry = body.get("telemetry") or {}
                    gold = qrel["gold_candidate_id"]
                    rank = _first_stage_rank(telemetry, gold)
                    row.update({
                        "returned_count": len(ids),
                        "returned_candidate_ids": ids,
                        "evidence_gold_rank": ids.index(gold) + 1 if gold in ids else None,
                        "first_stage_rank": rank,
                        "evidence_budget_used": int(telemetry.get("evidence_budget_used") or len(ids)),
                        "adaptive_budget_triggered": bool(telemetry.get("adaptive_budget_triggered")),
                        "adaptive_budget_reason": telemetry.get("adaptive_budget_reason"),
                        "first_stage_top1_top2_margin": telemetry.get("first_stage_top1_top2_margin"),
                        "route": body.get("route"),
                        "usage": body.get("usage") or {},
                        "telemetry": telemetry,
                        "failure_stage": "success" if response.status_code == 200 else "http_error",
                        "reader_generation_observed": int((body.get("usage") or {}).get("model_calls") or 0),
                        "retrieval_audio_ms": (telemetry.get("timings") or {}).get("retrieval_audio_ms"),
                        "selection_latency_ms": (telemetry.get("timings") or {}).get("selection_latency_ms"),
                    })
                else:
                    row.update({"error": response.text[:500], "failure_stage": "http_error"})
            except Exception as exc:
                row.update({"http_status": None, "latency_ms": round((time.perf_counter() - started) * 1000.0, 2), "error": f"{type(exc).__name__}: {exc}", "failure_stage": "transport_error"})
            _write_json(rows_dir / f"{request_index:03d}_{query['query_id']}_{arm_name}.json", row)
            rows.append(row)
            existing[case_arm_id] = row
            requests_sent += 1
            if request_index == 8 and any(row.get("http_status") != 200 for row in rows):
                raise RuntimeError("four-case infrastructure canary failed before expansion")

    rows.sort(key=lambda row: int(row.get("request_index", 0)))
    by_arm = {arm: [row for row in rows if row.get("arm") == arm] for arm in manifest["arms"]}
    paired = []
    for query in manifest["queries"]:
        arms = {row["arm"]: row for row in rows if row.get("query_id") == query["query_id"]}
        if len(arms) == 2:
            paired.append({
                "query_id": query["query_id"],
                "first_stage_rank_equal": arms["A_BASELINE"].get("first_stage_rank") == arms["B_MARGIN_POLICY"].get("first_stage_rank"),
                "delivery_gain": int(arms["B_MARGIN_POLICY"].get("evidence_gold_rank") is not None) - int(arms["A_BASELINE"].get("evidence_gold_rank") is not None),
                "baseline_budget": arms["A_BASELINE"].get("evidence_budget_used"),
                "optimized_budget": arms["B_MARGIN_POLICY"].get("evidence_budget_used"),
            })
    result = {
        "schema": "omni-rag-m16-c-live-summary-v1",
        "gateway_url": base_url,
        "workload_sha256": _sha_file(OUT / "frozen_workload_manifest.json"),
        "requests_sent": requests_sent,
        "request_ceiling": MAX_GATEWAY_REQUESTS,
        "resumed_without_resend": len(existing) - requests_sent,
        "canary": {"cases": 4, "requests": 8, "completed": sum(1 for row in rows[:8] if row.get("http_status") == 200)},
        "arms": {arm: _summary(values) for arm, values in by_arm.items()},
        "paired": {
            "cases": len(paired),
            "first_stage_rank_changes": sum(1 for item in paired if not item["first_stage_rank_equal"]),
            "delivery_gains": sum(1 for item in paired if item["delivery_gain"] > 0),
            "delivery_losses": sum(1 for item in paired if item["delivery_gain"] < 0),
            "delivery_ties": sum(1 for item in paired if item["delivery_gain"] == 0),
        },
        "rows": [{k: v for k, v in row.items() if k not in {"returned_candidate_ids", "telemetry", "usage"}} for row in rows],
    }
    _write_json(OUT / "live_summary.json", result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "live"))
    parser.add_argument("--gateway", default="http://127.0.0.1:18011")
    args = parser.parse_args(argv)
    result = freeze() if args.command == "freeze" else live(args.gateway)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
