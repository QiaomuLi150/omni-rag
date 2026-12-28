#!/usr/bin/env python3
"""Bounded reader/packaging diagnostic over the already-consumed M16-P cohort.

The ordinary pipeline arm is represented by its preserved M16-P response
records.  New isolated gateway requests use the evaluation-only
``evidence_replay_ids`` gate; gold IDs are never sent to the production
gateway or retrieval algorithm.  The closed-book arm calls the existing Qwen
provider with query-only input, while the three evidence arms use the actual
application route.  All output is answer/source-text free.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments.m16j_run_paired_eval import _f1 as m16p_f1  # noqa: E402
from research.experiments.m16j_run_paired_eval import _gold_answers as m16p_gold_answers  # noqa: E402
from research.experiments.m16j_run_paired_eval import _normalize as m16p_normalize  # noqa: E402
from src.gateway.model_gateway import ModelGateway  # noqa: E402


ROOT = project_root(repo_root(__file__))
M16P = ROOT / "evaluation-data" / "m16p"
FROZEN = M16P / "frozen_v1"
LIVE = M16P / "live_eval_v1"
ARMS = ("closed_book", "gold_support_only", "gold_support_plus_distractors", "fused_selection_oracle")


def jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def cid(doc_part: str, doc_id: str) -> str:
    return f"{str(doc_part).lower()}:{str(doc_id)}"


def support(gold: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(cid(item["doc_part"], item["doc_id"]) for item in gold.get("supporting_context") or []))


def normalize(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\[[^\]]{1,100}\]", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(token for token in text.split() if token not in {"a", "an", "the"})


def score(predicted: str, gold: dict[str, Any]) -> tuple[bool, float]:
    """Use the established M16-P evaluator, not a diagnostic-only scorer."""
    answers = m16p_gold_answers(gold)
    em = any(m16p_normalize(predicted) == m16p_normalize(value) for value in answers)
    best = max((m16p_f1(predicted, value) for value in answers), default=0.0)
    return bool(em), round(float(best), 4)


def stage_ids(telemetry: dict[str, Any], stage: str) -> set[str]:
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "selected":
        selection = trace.get("evidence_selection") or {}
        return set(selection.get("selected_ids") or selection.get("delivered_ids") or telemetry.get("evidence_candidate_ids") or [])
    if stage == "delivered":
        selection = trace.get("evidence_selection") or {}
        return set(selection.get("delivered_ids") or telemetry.get("evidence_candidate_ids") or [])
    return set()


def response_ids(response: dict[str, Any], field: str) -> set[str]:
    values = set()
    for item in response.get(field) or []:
        if isinstance(item, dict):
            for key in ("candidate_id", "evidence_id", "citation_id"):
                if item.get(key): values.add(str(item[key]))
    return values


def matched(ids: Iterable[str], required: Iterable[str]) -> set[str]:
    values = set(ids)
    values |= {value.split(":", 1)[1] for value in values if ":" in value}
    return {value for value in required if value in values or value.split(":", 1)[1] in values}


def body(row: dict[str, Any], replay_ids: list[str] | None = None) -> dict[str, Any]:
    options: dict[str, Any] = {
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
    }
    if replay_ids:
        options["evidence_replay_ids"] = list(replay_ids)
    return {"query": str(row["question"]), "corpus_scope": "m16p_mmqa_unified", "request_options": options}


def preserved_record(qid: str, arm: str) -> dict[str, Any] | None:
    path = LIVE / arm / "cases" / f"held_out_{qid}_cross_source.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def candidate_plan(record: dict[str, Any], gold: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    telemetry = (record.get("response") or {}).get("telemetry") or {}
    trace = telemetry.get("retrieval_trace") or {}
    fused = list((telemetry.get("multimodal_channel_stats") or {}).get("_fusion", {}).get("candidate_ids") or [])
    reranked = list((trace.get("reranker") or {}).get("output_candidate_ids") or [])
    required = support(gold)
    gold_only = required if all(item in reranked for item in required) and len(required) <= 5 else []
    rerank_fill = list(dict.fromkeys(gold_only + [item for item in reranked if item not in gold_only]))[:5] if gold_only else []
    fused_fill = list(dict.fromkeys([item for item in required if item in fused] + [item for item in fused if item not in required]))[:5]
    if not all(item in fused for item in required) or len(required) > 5:
        fused_fill = []
    return gold_only, rerank_fill, fused_fill


def sanitize_gateway(row: dict[str, Any], gold: dict[str, Any], payload: dict[str, Any], arm: str, elapsed_ms: float) -> dict[str, Any]:
    telemetry = payload.get("telemetry") or {}
    required = support(gold)
    selected = stage_ids(telemetry, "selected")
    delivered = stage_ids(telemetry, "delivered") | response_ids(payload, "evidence") | response_ids(payload, "citations")
    answer = str(payload.get("answer") or "")
    em, f1 = score(answer, gold)
    dispatch = telemetry.get("inference_dispatches") or {}
    observation = telemetry.get("evidence_pack_observation") or {}
    native = telemetry.get("native_evidence_packaging") or {}
    return {
        "qid_sha256": digest(str(row["qid"])),
        "question_type": gold.get("question_type"),
        "required_modalities": sorted(gold.get("required_modalities") or []),
        "arm": arm,
        "request_kind": "isolated_gateway_replay",
        "answer_sha256": digest(answer),
        "answer_em": em,
        "answer_f1": f1,
        "abstained": bool(payload.get("abstained")),
        "selected_support_complete": matched(selected, required) == set(required),
        "delivered_support_complete": matched(delivered, required) == set(required),
        "reader_failure_despite_complete_support": bool(not em and matched(delivered, required) == set(required)),
        "selected_count": len(selected),
        "delivered_count": len(delivered),
        "selected_fingerprint": digest(sorted(selected)),
        "delivered_fingerprint": digest(sorted(delivered)),
        "image_payload_count": int(native.get("payload_count") or telemetry.get("context_images_delivered") or 0),
        "image_payload_ids_fingerprint": digest(native.get("candidate_ids") or telemetry.get("context_image_candidate_ids") or []),
        "provider_media_consumption": native.get("provider_consumption", "UNOBSERVABLE"),
        "table_blocks_available": int(observation.get("table_blocks_available") or 0),
        "table_blocks_serialized": int(observation.get("table_blocks_serialized") or 0),
        "table_blocks_truncated": int(observation.get("table_blocks_truncated") or 0),
        "latency_ms": round(float(elapsed_ms), 2),
        "server_latency_ms": round(float((payload.get("timings_ms") or {}).get("total_server_ms") or 0.0), 2),
        "physical_reader_dispatches": int(dispatch.get("physical_dispatch_count") or telemetry.get("reader_physical_dispatch_count") or 0),
        "provider_reader_calls": int(telemetry.get("reader_provider_call_count") or (payload.get("usage") or {}).get("model_calls") or 0),
        "reader_fingerprint_status": telemetry.get("reader_input_fingerprint_status"),
        "outcome": payload.get("outcome"),
    }


def summarize(rows: list[dict[str, Any]], preserved: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        all_values = [row for row in rows if row.get("arm") == arm]
        values = [row for row in all_values if row.get("state") not in {"not_run", "unresolved"}]
        if not all_values:
            continue
        by_arm[arm] = {
            "records": len(all_values),
            "completed_records": len(values),
            "skipped_records": sum(row.get("state") == "not_run" for row in all_values),
            "unresolved_records": sum(row.get("state") == "unresolved" for row in all_values),
            "em": sum(bool(row.get("answer_em")) for row in values),
            "em_rate": round(sum(bool(row.get("answer_em")) for row in values) / len(values), 4) if values else None,
            "mean_f1": round(sum(float(row.get("answer_f1") or 0.0) for row in values) / len(values), 4),
            "complete_selected_support": sum(bool(row.get("selected_support_complete")) for row in values),
            "complete_delivered_support": sum(bool(row.get("delivered_support_complete")) for row in values),
            "reader_failure_despite_complete_support": sum(bool(row.get("reader_failure_despite_complete_support")) for row in values),
            "abstentions": sum(bool(row.get("abstained")) for row in values),
            "mean_image_payload_count": round(sum(float(row.get("image_payload_count") or 0) for row in values) / len(values), 3),
            "table_blocks_available": sum(int(row.get("table_blocks_available") or 0) for row in values),
            "table_blocks_serialized": sum(int(row.get("table_blocks_serialized") or 0) for row in values),
            "table_blocks_truncated": sum(int(row.get("table_blocks_truncated") or 0) for row in values),
            "median_latency_ms": sorted(float(row.get("latency_ms") or 0) for row in values)[len(values)//2] if values else None,
            "physical_reader_dispatches": sum(int(row.get("physical_reader_dispatches") or 0) for row in values),
            "provider_reader_calls": sum(int(row.get("provider_reader_calls") or 0) for row in values),
            "question_type_counts": dict(Counter(str(row.get("question_type")) for row in values)),
        }
    return {
        "by_arm": by_arm,
        "preserved_full_pipeline_sample": {
            "records": len(preserved),
            "em": sum(bool(row.get("answer_em")) for row in preserved),
            "mean_f1": round(sum(float(row.get("answer_f1") or 0.0) for row in preserved) / len(preserved), 4) if preserved else None,
            "complete_delivered_support": sum(bool(row.get("delivered_support_complete")) for row in preserved),
            "source": "existing evaluation-data/m16p/live_eval_v1/baseline records; no replay",
        },
    }


def regrade_private(value: dict[str, Any], private_dir: Path) -> dict[str, Any]:
    """Regrade successful gateway records without issuing any new request.

    The private directory is intentionally outside the repository and is not
    copied into the sanitized artifact.  Closed-book answers were only
    fingerprinted during collection, so they cannot be retroactively scored
    with this function.
    """
    golds = {
        str(row["qid"]): row
        for row in jsonl(FROZEN / "frozen_evaluator.jsonl")
        if row.get("split") == "held_out"
    }
    by_hash = {digest(qid): (qid, gold) for qid, gold in golds.items()}
    updated = 0
    unmatched = 0
    for path in sorted(private_dir.glob("post_m16p_reader_*.json")):
        match = re.match(r"^post_m16p_reader_(.+)_([0-9a-f]{32})\.json$", path.name)
        if not match:
            continue
        arm, qid = match.group(1), match.group(2)
        if arm not in {"gold_support_only", "gold_support_plus_distractors", "fused_selection_oracle"}:
            continue
        private = json.loads(path.read_text(encoding="utf-8"))
        raw_answer = str(private.get("model_answer_before_release_validation") or "")
        gold = golds.get(qid)
        if gold is None:
            unmatched += 1
            continue
        em, f1 = score(raw_answer, gold)
        candidates = [
            row for row in value.get("records") or []
            if row.get("arm") == arm and row.get("qid_sha256") == digest(qid)
        ]
        if not candidates:
            unmatched += 1
            continue
        for row in candidates:
            row["answer_em"] = em
            row["answer_f1"] = f1
            row["answer_scoring"] = "m16p_existing_scorer_v1"
            row["reader_failure_despite_complete_support"] = bool(
                not em and row.get("delivered_support_complete")
            )
        updated += 1
    value["summary"]["by_arm"] = summarize(value.get("records") or [], [])["by_arm"]
    value["summary"]["scoring"] = {
        "gateway_arms": "m16p_existing_scorer_v1",
        "closed_book": "diagnostic_normalizer_only_raw_answer_not_persisted",
        "private_records_regraded": updated,
        "private_records_unmatched": unmatched,
    }
    value["historical_full_pipeline_records_not_rewritten"] = True
    return value


def run(args: argparse.Namespace) -> dict[str, Any]:
    golds = {str(row["qid"]): row for row in jsonl(FROZEN / "frozen_evaluator.jsonl") if row.get("split") == "held_out"}
    requests = {str(row["qid"]): row for row in jsonl(FROZEN / "frozen_requests.jsonl") if row.get("split") == "held_out"}
    candidates = [golds[qid] for qid in sorted(golds) if "+".join(sorted(golds[qid].get("required_modalities") or [])) in {"image+table", "image+text"}]
    selected: list[dict[str, Any]] = []
    for key in ("image+table", "image+text"):
        selected.extend([row for row in candidates if "+".join(sorted(row.get("required_modalities") or [])) == key][:15])
    if len(selected) != 30:
        raise SystemExit(f"expected balanced 30-question sample, found {len(selected)}")
    baseline = {str(row["qid"]): preserved_record(str(row["qid"]), "baseline") for row in selected}
    if any(value is None for value in baseline.values()):
        raise SystemExit("selected question has no preserved M16-P baseline record")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    preserved = []
    gateway_calls = 0
    direct_calls = 0
    provider = ModelGateway(generation_url=args.generation_url, timeout_sec=args.timeout_s)

    for gold in selected:
        qid = str(gold["qid"]); row = requests[qid]
        base_record = baseline[qid]
        gold_only, rerank_fill, fused_fill = candidate_plan(base_record, gold)
        # Preserved full-pipeline comparator, scored without a new call.
        preserved_response = (base_record.get("response") or {})
        preserved.append(sanitize_gateway(row, gold, preserved_response, "preserved_full_pipeline", float(base_record.get("elapsed_ms") or 0.0)))

        # Query-only closed-book call through the existing provider.  No media,
        # corpus IDs, or evaluator metadata enter the provider request.
        t0 = time.perf_counter()
        try:
            generated = provider.generate(
                prompt=f"Answer the question concisely. Do not explain your reasoning.\nQuestion: {row['question']}",
                media=[], max_tokens=128, temperature=0.0,
            )
            answer = str(generated.text or "")
            em, f1 = score(answer, gold)
            results.append({
                "qid_sha256": digest(qid), "question_type": gold.get("question_type"), "required_modalities": sorted(gold.get("required_modalities") or []),
                "arm": "closed_book", "request_kind": "direct_query_only_reader", "answer_sha256": digest(answer), "answer_em": em, "answer_f1": f1,
                "abstained": False, "selected_support_complete": False, "delivered_support_complete": False,
                "reader_failure_despite_complete_support": False, "selected_count": 0, "delivered_count": 0,
                "selected_fingerprint": digest([]), "delivered_fingerprint": digest([]), "image_payload_count": 0,
                "image_payload_ids_fingerprint": digest([]), "provider_media_consumption": "NOT_APPLICABLE",
                "table_blocks_available": 0, "table_blocks_serialized": 0, "table_blocks_truncated": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "server_latency_ms": round(float(generated.latency_ms or 0.0), 2),
                "physical_reader_dispatches": 1, "provider_reader_calls": 1, "reader_fingerprint_status": "NOT_GATEWAY_ROUTE", "outcome": "DIRECT_PROVIDER",
            })
            direct_calls += 1
        except Exception as exc:
            results.append({"qid_sha256": digest(qid), "question_type": gold.get("question_type"), "required_modalities": sorted(gold.get("required_modalities") or []), "arm": "closed_book", "request_kind": "direct_query_only_reader", "state": "unresolved", "error_type": type(exc).__name__})
            direct_calls += 1

        replay_arms = (("gold_support_only", gold_only), ("gold_support_plus_distractors", rerank_fill), ("fused_selection_oracle", fused_fill))
        for arm, replay_ids in replay_arms:
            # A skipped replay is a capacity/availability result, not a
            # failed request and does not consume a gateway call.
            if not replay_ids:
                results.append({"qid_sha256": digest(qid), "question_type": gold.get("question_type"), "required_modalities": sorted(gold.get("required_modalities") or []), "arm": arm, "state": "not_run", "skip_reason": "support_not_available_in_reranked_pool_or_exceeds_five_block_cap"})
                continue
            if gateway_calls >= 90:
                raise SystemExit("reader diagnostic gateway ceiling exceeded")
            request_body = body(row, replay_ids)
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0), headers={"User-Agent": "Omni-RAG-Post-M16P-Reader-Diagnostic"}) as client:
                    response = client.post(args.endpoint.rstrip("/") + "/v1/search", json=request_body, headers={"X-Request-ID": f"post_m16p_reader_{arm}_{qid}"})
                payload = response.json()
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}")
                record = sanitize_gateway(row, gold, payload, arm, (time.perf_counter() - t0) * 1000.0)
                record["request_sha256"] = digest(request_body)
                results.append(record)
            except Exception as exc:
                results.append({"qid_sha256": digest(qid), "question_type": gold.get("question_type"), "required_modalities": sorted(gold.get("required_modalities") or []), "arm": arm, "state": "unresolved", "error_type": type(exc).__name__})
            gateway_calls += 1

    result = {
        "schema": "omni-rag-post-m16p-reader-diagnostic-v1",
        "sample": {"questions": 30, "image_table": 15, "image_text": 15, "gold_ids_sent_only_to_isolated_replay_route": True},
        "ceilings": {"gateway_requests": 120, "gateway_requests_used": gateway_calls, "direct_reader_calls": direct_calls, "total_diagnostic_calls": gateway_calls + direct_calls},
        "summary": summarize(results, preserved),
        "records": results,
        "historical_full_pipeline_records_not_rewritten": True,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18030")
    parser.add_argument("--generation-url", default="http://127.0.0.1:8003")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--recompute-summary", action="store_true", help="recompute metrics from an existing sanitized summary without sending requests")
    parser.add_argument("--regrade-private", action="store_true", help="regrade gateway records from the private non-repository raw-answer directory")
    parser.add_argument("--private-dir", type=Path, default=Path("/tmp/post_m16p_reader_private"))
    args = parser.parse_args()
    if args.regrade_private:
        value = regrade_private(json.loads((args.output / "summary.json").read_text(encoding="utf-8")), args.private_dir)
        (args.output / "summary.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(value["summary"], indent=2, sort_keys=True))
        return 0
    if args.recompute_summary:
        value = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
        value["summary"]["by_arm"] = summarize(value.get("records") or [], [])["by_arm"]
        (args.output / "summary.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(value["summary"], indent=2, sort_keys=True))
        return 0
    result = run(args)
    print(json.dumps({"ceilings": result["ceilings"], "summary": result["summary"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
