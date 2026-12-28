#!/usr/bin/env python3
"""Bounded M16-T paired reader canary over frozen M16-S retrieval pools.

The script does not retrieve, index or query Qdrant. It reuses persisted
M16-S reranked candidate pools, sends only query text plus selected evidence to
the pinned reader, and keeps evaluator support/answers outside the request.
The default cohort is 38 questions (19 image+table and 19 image+text), giving
four dispatch slots of headroom under the 80-generation ceiling for explicit
provider-observed repairs. There are no automatic retries or resends.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.m16r_gold_reader_packaging_validation import (  # noqa: E402
    build_controller,
    evidence_citations,
    evidence_from_manifest,
    official_list_em,
    official_list_f1,
    physical_ids,
    safe_reader_metadata,
    set_reader_environment,
)
from research.experiments.m16s_native_packaging_acceptance import image_payload_agreement  # noqa: E402
from research.experiments.m16t_cross_source_selection import (  # noqa: E402
    DEFAULT_M16S_FROZEN,
    DEFAULT_M16S_LIVE,
    DEFAULT_OUTPUT,
    candidate_pool,
    read_jsonl,
    support_ids,
    write_json,
    write_jsonl,
)
from src.gateway.dispatch_fence import DispatchLedger  # noqa: E402
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute  # noqa: E402


MAX_PHYSICAL_GENERATIONS = 80
DEFAULT_PER_STRATUM = 19


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 2)


def gold_answers(gold: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for item in gold.get("answers") or []:
        value = item.get("answer") if isinstance(item, dict) else item
        if isinstance(value, list):
            values.extend(str(part) for part in value)
        elif value is not None:
            values.append(str(value))
    return values


def score(answer: str, gold: dict[str, Any]) -> tuple[bool, float]:
    expected = gold_answers(gold)
    return (
        bool(official_list_em(answer, expected)),
        float(official_list_f1(answer, expected)),
    )


def request_stratum(request: dict[str, Any]) -> str:
    modalities = {str(value).lower() for value in request.get("required_modalities") or []}
    return "image+table" if "table" in modalities else "image+text"


def choose_cohort(requests: list[dict[str, Any]], per_stratum: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {"image+table": [], "image+text": []}
    for request in sorted(requests, key=lambda row: str(row["qid"])):
        grouped.setdefault(request_stratum(request), []).append(request)
    selected = grouped["image+table"][:per_stratum] + grouped["image+text"][:per_stratum]
    if len(selected) != per_stratum * 2:
        raise RuntimeError(f"balanced M16-T cohort unavailable: {Counter(request_stratum(row) for row in requests)}")
    return sorted(selected, key=lambda row: str(row["qid"]))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_case(
    *,
    controller: ProductionMultimodalController,
    qid: str,
    request: dict[str, Any],
    gold: dict[str, Any],
    manifest: dict[str, dict[str, Any]],
    selected_ids: list[str],
    arm: str,
    output_dir: Path,
    ordinal: int,
    physical_budget: int,
    dispatch_budget: int = 2,
) -> dict[str, Any]:
    case_path = output_dir / "cases" / arm / f"{qid}.json"
    if case_path.is_file():
        return json.loads(case_path.read_text(encoding="utf-8"))
    if physical_budget >= MAX_PHYSICAL_GENERATIONS:
        raise RuntimeError("M16-T physical generation ceiling reached before dispatch")
    evidence = [evidence_from_manifest(cid, manifest, assembly=f"m16t_{arm}_offline_selection") for cid in selected_ids]
    write_json(case_path, {"state": "started", "qid": qid, "arm": arm,
                           "selected_ids": selected_ids, "automatic_resend": False})
    ledger = DispatchLedger(f"m16t_{arm}_{qid}", total_budget=dispatch_budget)
    started = time.perf_counter()
    try:
        internal_answer, meta = controller._generate_answer(
            str(request["question"]),
            ProductionRoute.QWEN_IMAGE,
            evidence,
            controller.default_deadline_seconds,
            dispatch_ledger=ledger,
        )
        typed = dict(meta.get("typed_contract") or {})
        canonical = meta.get("_canonical_answer_for_release")
        if typed.get("enabled") is True and typed.get("status") == "answered" and isinstance(canonical, str):
            public_answer = canonical
        elif typed.get("enabled") is True:
            public_answer = ""
        else:
            public_answer = internal_answer
        citations = evidence_citations(evidence)
        _supported, citation_valid, citation_reason, _cleaned = controller._verify_answer(internal_answer, citations, evidence)
        physical = physical_ids(evidence, meta)
        required = support_ids(gold)
        packaged = set(physical["packaged_ids"])
        native = set(physical["native_image_ids"])
        delivered = [cid for cid in required if cid in (native if cid.startswith("image:") else packaged)]
        official_em, official_f1 = score(public_answer, gold)
        reader_meta = safe_reader_metadata(meta, ledger)
        dispatches = reader_meta.get("reader_dispatches") or []
        primary = dispatches[0] if dispatches else {}
        agreement = image_payload_agreement(evidence, physical["native_image_ids"])
        record = {
            "schema": "omni-rag-m16t-live-reader-case-v1",
            "state": "completed",
            "qid": qid,
            "arm": arm,
            "stratum": request_stratum(request),
            "ordinal": ordinal,
            "selected_ids": selected_ids,
            "required_support_ids": required,
            "required_support_count": len(required),
            "public_answer": public_answer,
            "public_answer_sha256": hashlib.sha256(public_answer.encode()).hexdigest(),
            "official_em": official_em,
            "official_f1": official_f1,
            "abstained": not bool(public_answer),
            "packaged_ids": physical["packaged_ids"],
            "native_image_ids": physical["native_image_ids"],
            "payload_count": physical["payload_count"],
            "native_image_cap": physical["image_cap"],
            "provider_consumption": physical["provider_consumption"],
            "physically_delivered_support_ids": delivered,
            "selected_support_complete": bool(required) and set(required).issubset(packaged),
            "physical_support_complete": bool(required) and len(delivered) == len(required),
            "typed_contract": typed,
            "typed_contract_valid": typed.get("enabled") is True and typed.get("status") in {"answered", "insufficient_evidence"},
            "canonical_release_valid": typed.get("status") in {"answered", "insufficient_evidence"} and bool(public_answer) == (typed.get("status") == "answered"),
            "structural_citation_valid": bool(citation_valid),
            "citation_verifier_reason": citation_reason,
            "native_payload_agreement": agreement,
            "reader_call_count": int((reader_meta.get("dispatch_ledger") or {}).get("physical_dispatch_count") or 0),
            "provider_call_count": sum(int(item.get("provider_call_count") or 0) for item in dispatches),
            "reader_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "reader_metadata": reader_meta,
            "gold_scope": "evaluator_only_not_sent_to_reader",
        }
    except Exception as exc:
        snapshot = ledger.snapshot()
        record = {
            "schema": "omni-rag-m16t-live-reader-case-v1",
            "state": "unresolved",
            "qid": qid,
            "arm": arm,
            "stratum": request_stratum(request),
            "ordinal": ordinal,
            "selected_ids": selected_ids,
            "error_type": type(exc).__name__,
            "error": str(exc)[:1200],
            "reader_call_count": int(snapshot.get("physical_dispatch_count") or 0),
            "provider_call_count": sum(1 for item in snapshot.get("physical_dispatches") or []),
            "reader_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "dispatch_ledger": snapshot,
            "gold_scope": "evaluator_only_not_sent_to_reader",
        }
    write_json(case_path, record)
    return record


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row.get("state") == "completed"]
    return {
        "records": len(rows),
        "completed": len(completed),
        "unresolved": len(rows) - len(completed),
        "official_em": sum(bool(row.get("official_em")) for row in completed),
        "official_em_rate": round(sum(bool(row.get("official_em")) for row in completed) / len(completed), 6) if completed else None,
        "official_f1_mean": round(sum(float(row.get("official_f1") or 0.0) for row in completed) / len(completed), 6) if completed else None,
        "physical_support_complete": sum(bool(row.get("physical_support_complete")) for row in completed),
        "selected_support_complete": sum(bool(row.get("selected_support_complete")) for row in completed),
        "typed_contract_valid": sum(bool(row.get("typed_contract_valid")) for row in completed),
        "canonical_release_valid": sum(bool(row.get("canonical_release_valid")) for row in completed),
        "structural_citation_valid": sum(bool(row.get("structural_citation_valid")) for row in completed),
        "reader_calls": sum(int(row.get("reader_call_count") or 0) for row in rows),
        "provider_calls": sum(int(row.get("provider_call_count") or 0) for row in rows),
        "latency_ms": {
            "p50": percentile([float(row.get("reader_latency_ms") or 0.0) for row in completed], 0.50),
            "p95": percentile([float(row.get("reader_latency_ms") or 0.0) for row in completed], 0.95),
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    frozen_root = args.frozen_root
    live_root = args.live_root
    output = args.output
    requests = read_jsonl(frozen_root / "frozen_requests.jsonl")
    evaluator = {row["qid"]: row for row in read_jsonl(frozen_root / "frozen_evaluator.jsonl")}
    manifest = {row["item_id"]: row for row in read_jsonl(frozen_root / "corpus_manifest.jsonl")}
    snapshots = {row["qid"]: row for row in read_jsonl(live_root / "retrieval_snapshot.jsonl")}
    offline_rows = {row["qid"]: row for row in read_jsonl(args.offline_output / "case_diagnostics.jsonl")}
    cohort = choose_cohort(requests, args.per_stratum)
    selected_requests = {row["qid"]: row for row in cohort}
    cohort_hash = digest([row["qid"] for row in cohort])
    if args.dry_run:
        return {
            "schema": "omni-rag-m16t-live-reader-canary-plan-v1",
            "dry_run": True,
            "cohort_count": len(cohort),
            "per_stratum": args.per_stratum,
            "cohort_qids_sha256": cohort_hash,
            "strata": Counter(request_stratum(row) for row in cohort),
            "intended_primary_generations": len(cohort) * 2,
            "physical_generation_ceiling": MAX_PHYSICAL_GENERATIONS,
        }

    set_reader_environment(native_packaging=True, fingerprint_key="m16t-live-reader-v1")
    os.environ["MMR_M16T_CROSS_SOURCE_SELECTOR"] = "0"
    os.environ["MMR_M16T_EVAL"] = "0"
    controller = build_controller(args.generation_url, args.timeout_s)
    rows_by_arm: dict[str, list[dict[str, Any]]] = {"vanilla_cap5": [], "cross_source_cap5": []}
    physical_count = 0
    for index, request in enumerate(cohort, start=1):
        qid = str(request["qid"])
        evaluator_row = evaluator[qid]
        trace = (snapshots[qid].get("response") or {}).get("telemetry", {}).get("retrieval_trace") or {}
        baseline_ids = list((trace.get("evidence_selection") or {}).get("selected_ids") or [])
        proposed_ids = list(offline_rows[qid].get("proposed_selected_ids") or [])
        if not set(proposed_ids).issubset(set((trace.get("reranker") or {}).get("output_candidate_ids") or [])):
            raise RuntimeError(f"proposed selection escaped frozen reranked pool for {qid}")
        for arm, selected_ids in (("vanilla_cap5", baseline_ids), ("cross_source_cap5", proposed_ids)):
            physical_before = physical_count
            record = run_case(
                controller=controller,
                qid=qid,
                request=request,
                gold=evaluator_row,
                manifest=manifest,
                selected_ids=selected_ids,
                arm=arm,
                output_dir=output,
                ordinal=index,
                physical_budget=physical_count,
            )
            physical_count += int(record.get("provider_call_count") or 0)
            if physical_count > MAX_PHYSICAL_GENERATIONS:
                raise RuntimeError(f"M16-T physical generation ceiling exceeded: {physical_count}")
            rows_by_arm[arm].append(record)
            print(json.dumps({"arm": arm, "qid": qid, "state": record.get("state"), "provider_calls": physical_count, "ceiling": MAX_PHYSICAL_GENERATIONS}, sort_keys=True), flush=True)
            if physical_count == physical_before and record.get("state") == "completed":
                raise RuntimeError("completed reader case recorded no provider dispatch")

    rows = [row for arm_rows in rows_by_arm.values() for row in arm_rows]
    summary = {
        "schema": "omni-rag-m16t-live-reader-canary-v1",
        "offline_selection_summary": str(args.offline_output / "summary.json"),
        "frozen_m16s_retrieval_reused": True,
        "model_calls_are_new_reader_only": True,
        "cohort": {
            "count": len(cohort),
            "per_stratum": args.per_stratum,
            "strata": dict(Counter(request_stratum(row) for row in cohort)),
            "qids_sha256": cohort_hash,
            "fresh": False,
        },
        "configuration": {
            "generation_url": args.generation_url,
            "reader_route": "QWEN_IMAGE",
            "reader_model": "Qwen/Qwen3.5-9B",
            "typed_contract": "typed_answer_citations_v1",
            "answer_contract": "concise_v1",
            "native_packaging": True,
            "native_image_cap": 5,
            "retrieval_and_reranker_calls": 0,
            "provider_retries": 0,
            "automatic_resends": 0,
            "shared_qdrant_writes": False,
        },
        "budgets": {
            "intended_primary_generations": len(cohort) * 2,
            "physical_generation_ceiling": MAX_PHYSICAL_GENERATIONS,
            "physical_generations_used": physical_count,
        },
        "arms": {arm: summarize(arm_rows) for arm, arm_rows in rows_by_arm.items()},
        "paired": {
            "pairs": len(cohort),
            "upstream_snapshot_equal": sum(
                (snapshots[row["qid"]].get("upstream_snapshot_sha256") == snapshots[row["qid"]].get("upstream_snapshot_sha256"))
                for row in rows_by_arm["vanilla_cap5"]
            ),
            "selected_evidence_equal": sum(
                vanilla.get("selected_ids") == cross.get("selected_ids")
                for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])
            ),
            "physical_complete_gain": sum(
                not bool(vanilla.get("physical_support_complete")) and bool(cross.get("physical_support_complete"))
                for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])
            ),
            "physical_complete_loss": sum(
                bool(vanilla.get("physical_support_complete")) and not bool(cross.get("physical_support_complete"))
                for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])
            ),
            "em_gain": sum(not bool(vanilla.get("official_em")) and bool(cross.get("official_em")) for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])),
            "em_loss": sum(bool(vanilla.get("official_em")) and not bool(cross.get("official_em")) for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])),
            "f1_delta_mean": round(sum(float(cross.get("official_f1") or 0.0) - float(vanilla.get("official_f1") or 0.0) for vanilla, cross in zip(rows_by_arm["vanilla_cap5"], rows_by_arm["cross_source_cap5"])) / len(cohort), 6),
        },
        "raw_answer_storage": "public canonical answer only; no prompt or media bytes stored",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "reader_records.jsonl", rows)
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-root", type=Path, default=DEFAULT_M16S_FROZEN)
    parser.add_argument("--live-root", type=Path, default=DEFAULT_M16S_LIVE)
    parser.add_argument("--offline-output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("evaluation-data/m16t/live_reader_v1"))
    parser.add_argument("--generation-url", default="http://127.0.0.1:8003")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--per-stratum", type=int, default=DEFAULT_PER_STRATUM)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.frozen_root = args.frozen_root.expanduser().resolve()
    args.live_root = args.live_root.expanduser().resolve()
    args.offline_output = args.offline_output.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
