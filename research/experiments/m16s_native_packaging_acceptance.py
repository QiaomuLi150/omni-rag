#!/usr/bin/env python3
"""Bounded M16-S retrieval-snapshot and native-image packaging acceptance.

Retrieval is executed once per fresh question through an isolated gateway and
persisted as an identity/ranking-only snapshot.  Both reader arms reconstruct
the exact selected evidence from the label-free corpus manifest; their only
intended difference is the existing M16-O native-image packaging switch.

Gold answers and support identities are loaded only after a reader call for
evaluation.  They never enter gateway or reader requests.  The script is
serial, retry-free, crash-resumable, and records no raw source text, prompt,
query text, or image bytes.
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
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.m16k_forensics import official_list_em, official_list_f1  # noqa: E402
from research.experiments.m16r_gold_reader_packaging_validation import (  # noqa: E402
    build_controller,
    evidence_citations,
    evidence_from_manifest,
    evidence_hashes,
    image_payload_hashes,
    physical_ids,
    safe_reader_metadata,
    set_reader_environment,
)
from src.agent.schemas import SearchEvidence  # noqa: E402
from src.gateway.dispatch_fence import DispatchLedger  # noqa: E402
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute  # noqa: E402


ROOT = project_root(repo_root(__file__))
FROZEN = ROOT / "evaluation-data" / "m16s" / "frozen_v1"
DEFAULT_OUTPUT = ROOT / "evaluation-data" / "m16s" / "live_acceptance_v1"
ARMS = ("legacy_single_image", "m16o_cap5")
MAX_PRIMARY_GENERATIONS = 300
MAX_AA_GENERATIONS = 20


def reserve_workload_slot(budget_state: dict[str, int], lane: str, ceiling: int) -> None:
    """Reserve one primary or A/A workload slot without cross-lane leakage."""
    key = f"{str(lane).strip().lower()}_started"
    used = int(budget_state.get(key, 0))
    if used >= int(ceiling):
        raise RuntimeError(f"M16-S {key} budget exhausted at {int(ceiling)}")
    budget_state[key] = used + 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    temp.replace(path)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 2)


def support_ids(gold: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(
        f"{str(item.get('doc_part') or '').lower()}:{item.get('doc_id')}"
        for item in gold.get("supporting_context") or []
    ))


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
        any(bool(official_list_em(answer, [value])) for value in expected),
        max((float(official_list_f1(answer, [value])) for value in expected), default=0.0),
    )


def aliases(value: str) -> set[str]:
    value = str(value)
    return {value, value.split(":", 1)[-1]}


def matched(candidate_ids: Iterable[str], required: Iterable[str]) -> list[str]:
    normalized = set().union(*(aliases(value) for value in candidate_ids)) if candidate_ids else set()
    return [value for value in required if normalized.intersection(aliases(value))]


def stage_ids(telemetry: dict[str, Any], stage: str) -> list[str]:
    stats = telemetry.get("multimodal_channel_stats") or {}
    if stage == "channel_union":
        return list(dict.fromkeys(
            str(value)
            for channel in ("text", "visual")
            for value in ((stats.get(channel) or {}).get("candidate_ids") or [])
        ))
    if stage == "fusion":
        return [str(value) for value in ((stats.get("_fusion") or {}).get("candidate_ids") or [])]
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "reranked":
        return [str(value) for value in ((trace.get("reranker") or {}).get("output_candidate_ids") or [])]
    return [str(value) for value in telemetry.get("evidence_candidate_ids") or []]


def request_body(row: dict[str, Any]) -> dict[str, Any]:
    """Query-only M16-S request; no evaluator fields are copied."""
    return {
        "query": str(row["question"]),
        "corpus_scope": "m16s_mmqa_unified",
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
                "scopes": {"text": "m16s_mmqa_text", "visual": "m16s_mmqa_visual"},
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
    keys = (
        "route_selected", "routing_reason", "retrieval_channels", "candidate_count_before_fusion",
        "candidate_count_after_fusion", "candidate_count_after_reranking", "rerank_status",
        "reranker_candidate_count", "evidence_candidate_ids", "multimodal_plan",
        "multimodal_channel_stats", "retrieval_trace", "timings", "primary_failure_reason",
        "fallbacks", "corpus_scope", "corpus_collection", "evidence_selector",
        "evidence_budget_requested", "evidence_budget_used", "context_image_candidate_ids",
        "context_images_constructed", "context_images_delivered", "context_images_rejected",
        "context_omitted_candidate_ids", "context_truncated_candidate_ids", "native_evidence_packaging",
        "evidence_pack_observation", "reader_physical_dispatch_count", "reader_provider_call_count",
    )
    return {key: telemetry.get(key) for key in keys if key in telemetry}


def retrieval_case(
    row: dict[str, Any],
    evaluator: dict[str, Any],
    client: httpx.Client,
    endpoint: str,
    output_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    qid = str(row["qid"])
    path = output_dir / "cases" / f"{qid}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    body = request_body(row)
    started = time.time()
    record: dict[str, Any] = {
        "schema": "omni-rag-m16s-retrieval-case-v1",
        "state": "started",
        "qid": qid,
        "question_sha256": digest(row["question"]),
        "request_sha256": digest(body),
        "gold_scope": "evaluator_only_not_sent_to_gateway",
        "started_at_unix": started,
    }
    write_json(path, record)
    try:
        t0 = time.perf_counter()
        response = client.post(
            endpoint.rstrip("/") + "/v1/search",
            json=body,
            headers={"X-Request-ID": f"m16s_retrieval_independent_{qid}"},
        )
        payload = response.json()
        telemetry = safe_telemetry(payload)
        required = support_ids(evaluator)
        stages: dict[str, list[str]] = {stage: stage_ids(telemetry, stage) for stage in ("channel_union", "fusion", "reranked", "selected")}
        stage_summary = {}
        for stage, ids in stages.items():
            hit = matched(ids, required)
            stage_summary[stage] = {
                "candidate_count": len(ids),
                "matched_support_ids": hit,
                "complete": bool(required) and len(hit) == len(required),
            }
        record.update({
            "state": "completed",
            "http_status": response.status_code,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "response": {
                "status": payload.get("status"),
                "outcome": payload.get("outcome"),
                "route": payload.get("route"),
                "telemetry": telemetry,
            },
            "stage_summary": stage_summary,
            "selected_ids": stages["selected"],
            "upstream_snapshot_sha256": digest({"request_sha256": digest(body), "stages": stages, "telemetry": telemetry}),
        })
    except Exception as exc:
        record.update({"state": "unresolved", "error_type": type(exc).__name__, "error": str(exc)[:1200]})
    record["completed_at_unix"] = time.time()
    write_json(path, record)
    return record


def image_payload_agreement(evidence: list[SearchEvidence], native_ids: list[str]) -> dict[str, Any]:
    payloads = image_payload_hashes(evidence, native_ids)
    by_id = {str(item.candidate_id): item for item in evidence}
    checked = []
    for item in payloads:
        source_hash = str((by_id[item["candidate_id"]].metadata or {}).get("source_hash_sha256") or "")
        checked.append({
            "candidate_id": item["candidate_id"],
            "path_exists": bool(item.get("path_exists")),
            "source_hash_matches_payload": bool(source_hash and source_hash == item.get("sha256")),
            "byte_length": item.get("byte_length"),
        })
    return {
        "checked": checked,
        "all_paths_exist": all(item["path_exists"] for item in checked),
        "all_hashes_match": all(item["source_hash_matches_payload"] for item in checked),
    }


def reader_case(
    *,
    controller: ProductionMultimodalController,
    qid: str,
    question: str,
    gold: dict[str, Any],
    evidence: list[SearchEvidence],
    arm: str,
    output_dir: Path,
    request_label: str,
    primary_budget_state: dict[str, int],
    is_primary: bool,
) -> dict[str, Any]:
    path = output_dir / "cases" / arm / f"{qid}.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        required = list(record.get("required_support_ids") or support_ids(gold))
        packaged = set(record.get("packaged_ids") or [])
        selected_images = [value for value in record.get("packaged_ids") or [] if str(value).startswith("image:")]
        required_images = [value for value in required if str(value).startswith("image:")]
        record.setdefault("required_modalities", list(gold.get("required_modalities") or []))
        typed_status = str((record.get("typed_contract") or {}).get("status") or "")
        record.setdefault("typed_contract_valid", bool((record.get("typed_contract") or {}).get("enabled")) and typed_status in {"answered", "insufficient_evidence"})
        record.setdefault("legacy_would_omit_required_image", bool(required_images) and all(value in packaged for value in required_images) and not all(value in set(selected_images[:1]) for value in required_images))
        write_json(path, record)
        return record
    limit = MAX_PRIMARY_GENERATIONS if is_primary else MAX_AA_GENERATIONS
    reserve_workload_slot(primary_budget_state, "primary" if is_primary else "aa", limit)
    started = time.time()
    initial = {
        "schema": "omni-rag-m16s-reader-case-started-v1",
        "state": "started",
        "qid": qid,
        "arm": arm,
        "request_label": request_label,
        "question_sha256": digest(question),
        "selected_evidence": evidence_hashes(evidence),
        "gold_scope": "evaluator_only_not_sent_to_reader",
        "started_at_unix": started,
    }
    write_json(path, initial)
    ledger = DispatchLedger(f"m16s_{request_label}_{qid}", total_budget=1)
    t0 = time.perf_counter()
    try:
        internal_answer, meta = controller._generate_answer(
            question,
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
        supported, verified, citation_reason, cleaned = controller._verify_answer(internal_answer, citations, evidence)
        physical = physical_ids(evidence, meta)
        required = support_ids(gold)
        packaged = set(physical["packaged_ids"])
        native = set(physical["native_image_ids"])
        delivered = [cid for cid in required if cid in (native if cid.startswith("image:") else packaged)]
        em, f1 = score(public_answer, gold)
        reader_meta = safe_reader_metadata(meta, ledger)
        dispatches = reader_meta.get("reader_dispatches") or []
        primary = dispatches[0] if dispatches else {}
        agreement = image_payload_agreement(evidence, physical["native_image_ids"])
        result = {
            "schema": "omni-rag-m16s-reader-case-v1",
            "state": "completed",
            "qid": qid,
            "arm": arm,
            "request_label": request_label,
            "required_modalities": list(gold.get("required_modalities") or []),
            "required_support_ids": required,
            "required_support_count": len(required),
            "required_image_ids": [value for value in required if value.startswith("image:")],
            "selected_evidence": evidence_hashes(evidence),
            "selected_image_count": sum(value.startswith("image:") for value in physical["packaged_ids"]),
            "packaged_ids": physical["packaged_ids"],
            "native_image_ids": physical["native_image_ids"],
            "native_image_payloads": image_payload_hashes(evidence, physical["native_image_ids"]),
            "native_payload_agreement": agreement,
            "payload_count": physical["payload_count"],
            "native_image_cap": physical["image_cap"],
            "provider_consumption": physical["provider_consumption"],
            "physically_delivered_support_ids": delivered,
            "selected_support_complete": bool(required) and set(required).issubset(set(physical["packaged_ids"])),
            "physical_support_complete": bool(required) and len(delivered) == len(required),
            "required_image_selected": all(value in set(physical["packaged_ids"]) for value in required if value.startswith("image:")),
            "required_image_native_complete": all(value in native for value in required if value.startswith("image:")),
            "legacy_would_omit_required_image": (
                bool([value for value in required if value.startswith("image:")])
                and all(value in set(physical["packaged_ids"]) for value in required if value.startswith("image:"))
                and not all(value in set([item for item in physical["packaged_ids"] if item.startswith("image:")][:1]) for value in required if value.startswith("image:"))
            ),
            "raw_answer_sha256": digest(str(internal_answer)),
            "public_answer_sha256": digest(public_answer),
            "public_answer": public_answer,
            "public_answer_is_citation_free": not any(token in public_answer for token in ("[image:", "[text:", "[table:")),
            "abstained": typed.get("status") == "insufficient_evidence" or not public_answer,
            "unsupported_outcome": not bool(public_answer) and not bool(em),
            "typed_contract": typed,
            "typed_contract_valid": bool(typed.get("enabled") is True and typed.get("status") in {"answered", "insufficient_evidence"}),
            "answer_release": {"mode": "TYPED_CANONICAL_VALUE" if typed.get("enabled") is True and typed.get("status") == "answered" else "NOT_RELEASED", "citations_separate": typed.get("enabled") is True},
            "citation_verifier_status": citation_reason,
            "structural_citation_valid": bool(supported and verified),
            "verified_citation_ids": [str(item.candidate_id or item.evidence_id) for item in verified],
            "cleaned_answer_sha256": digest(str(cleaned)),
            "official_em": bool(em),
            "official_f1": round(float(f1), 4),
            "answer_grade": "ABSTAINED" if not public_answer else ("CORRECT_EM" if em else ("PARTIAL_F1" if f1 > 0 else "INCORRECT")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "reader_latency_ms": round(float(reader_meta.get("generation_latency_ms") or 0.0), 2),
            "reader_call_count": int(ledger.snapshot().get("physical_dispatch_count") or 0),
            "provider_call_count": int(primary.get("provider_call_count") or 0),
            "reader_metadata": reader_meta,
            "completed_at_unix": time.time(),
        }
    except Exception as exc:
        result = {
            **initial,
            "state": "unresolved",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc)[:1200],
            "reader_metadata": {"dispatch_ledger": ledger.snapshot()},
            "completed_at_unix": time.time(),
        }
    write_json(path, result)
    return result


def reader_environment(native_packaging: bool, key: str) -> None:
    set_reader_environment(native_packaging=native_packaging, fingerprint_key=key)
    os.environ["MMR_READER_EVIDENCE_FORMAT"] = ""
    os.environ["MMR_M16J_EVAL"] = "0"
    os.environ["MMR_M16P_MODALITY_AWARE_RETRIEVAL"] = "0"


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [row for row in rows if row.get("state") == "completed"]
    return {
        "records": len(rows),
        "completed": len(done),
        "unresolved": len(rows) - len(done),
        "official_em_count": sum(bool(row.get("official_em")) for row in done),
        "official_em_rate": round(sum(bool(row.get("official_em")) for row in done) / len(done), 4) if done else None,
        "official_f1_mean": round(sum(float(row.get("official_f1") or 0.0) for row in done) / len(done), 4) if done else None,
        "answered": sum(not bool(row.get("abstained")) for row in done),
        "abstained": sum(bool(row.get("abstained")) for row in done),
        "unsupported_outcomes": sum(bool(row.get("unsupported_outcome")) for row in done),
        "selected_support_complete": sum(bool(row.get("selected_support_complete")) for row in done),
        "physical_support_complete": sum(bool(row.get("physical_support_complete")) for row in done),
        "required_image_selected": sum(bool(row.get("required_image_selected")) for row in done),
        "required_image_native_complete": sum(bool(row.get("required_image_native_complete")) for row in done),
        "source_payload_agreement": sum(bool((row.get("native_payload_agreement") or {}).get("all_paths_exist")) and bool((row.get("native_payload_agreement") or {}).get("all_hashes_match")) for row in done),
        "structural_citation_valid": sum(bool(row.get("structural_citation_valid")) for row in done),
        "typed_contract_valid": sum(bool(row.get("typed_contract_valid")) for row in done),
        "canonical_release_valid": sum(bool(row.get("public_answer_is_citation_free")) and bool(row.get("typed_contract_valid")) for row in done),
        "reader_calls": sum(int(row.get("reader_call_count") or 0) for row in rows),
        "provider_calls": sum(int(row.get("provider_call_count") or 0) for row in rows),
        "payload_count_distribution": dict(Counter(int(row.get("payload_count") or 0) for row in done)),
        "image_byte_total": sum(int(item.get("byte_length") or 0) for row in done for item in row.get("native_image_payloads") or []),
        "latency_ms": {"p50": percentile([float(row["elapsed_ms"]) for row in done], .5), "p95": percentile([float(row["elapsed_ms"]) for row in done], .95)},
        "reader_latency_ms": {"p50": percentile([float(row["reader_latency_ms"]) for row in done], .5), "p95": percentile([float(row["reader_latency_ms"]) for row in done], .95)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:18036")
    parser.add_argument("--generation-url", default="http://127.0.0.1:8003")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--head", default="unknown")
    parser.add_argument("--retrieval-only", action="store_true", help="run only the durable retrieval snapshot phase")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    requests = sorted(read_jsonl(FROZEN / "frozen_requests.jsonl"), key=lambda row: str(row["qid"]))
    evaluator = {str(row["qid"]): row for row in read_jsonl(FROZEN / "frozen_evaluator.jsonl")}
    if len(requests) != 150 or len(evaluator) != 150:
        raise RuntimeError(f"expected the frozen 150-question M16-S cohort, got requests={len(requests)} evaluator={len(evaluator)}")
    if set(str(row["qid"]) for row in requests) != set(evaluator):
        raise RuntimeError("M16-S request/evaluator IDs differ")
    canary_qids = [str(row["qid"]) for row in requests[:4]]
    aa_rows = requests[:10]
    retrieval_dir = output / "retrieval"
    retrieval_records: list[dict[str, Any]] = []
    with httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0), headers={"User-Agent": "Omni-RAG-M16-S"}) as client:
        for index, row in enumerate(requests, start=1):
            record = retrieval_case(row, evaluator[str(row["qid"])], client, args.endpoint, retrieval_dir, args.timeout_s)
            retrieval_records.append(record)
            print(json.dumps({"phase": "retrieval_snapshot", "qid": row["qid"], "state": record.get("state"), "completed": index, "total": len(requests)}, sort_keys=True), flush=True)
    write_jsonl(output / "retrieval_snapshot.jsonl", retrieval_records)
    retrieval_summary = {
        "records": len(retrieval_records),
        "completed": sum(row.get("state") == "completed" for row in retrieval_records),
        "unresolved": sum(row.get("state") != "completed" for row in retrieval_records),
        "http_200": sum(row.get("state") == "completed" and int(row.get("http_status") or 0) == 200 for row in retrieval_records),
        "rerank_applied": sum((row.get("response") or {}).get("telemetry", {}).get("rerank_status") == "APPLIED" for row in retrieval_records),
        "rerank_fallback": sum("RERANKER_FALLBACK_TO_RRF" in ((row.get("response") or {}).get("telemetry", {}).get("fallbacks") or []) for row in retrieval_records),
        "channel_union_complete": sum(bool((row.get("stage_summary") or {}).get("channel_union", {}).get("complete")) for row in retrieval_records),
        "fusion_complete": sum(bool((row.get("stage_summary") or {}).get("fusion", {}).get("complete")) for row in retrieval_records),
        "reranked_complete": sum(bool((row.get("stage_summary") or {}).get("reranked", {}).get("complete")) for row in retrieval_records),
        "selected_complete": sum(bool((row.get("stage_summary") or {}).get("selected", {}).get("complete")) for row in retrieval_records),
        "retrieval_latency_ms": {"p50": percentile([float(row.get("elapsed_ms") or 0.0) for row in retrieval_records if row.get("state") == "completed"], .5), "p95": percentile([float(row.get("elapsed_ms") or 0.0) for row in retrieval_records if row.get("state") == "completed"], .95)},
        "canary_qids": canary_qids,
        "upstream_snapshot_hashes_unique": len({str(row.get("upstream_snapshot_sha256")) for row in retrieval_records if row.get("upstream_snapshot_sha256")}),
    }
    write_json(output / "retrieval_summary.json", retrieval_summary)
    if args.retrieval_only:
        write_json(output / "summary.json", {"schema": "omni-rag-m16s-acceptance-v1", "head_at_start": args.head, "retrieval": retrieval_summary, "reader_generations": 0})
        print(json.dumps(retrieval_summary, indent=2, sort_keys=True))
        return 0
    if retrieval_summary["unresolved"] or retrieval_summary["rerank_fallback"]:
        raise RuntimeError("M16-S stopped before reader dispatch: unresolved retrieval or reranker fallback detected")

    manifest_rows = read_jsonl(FROZEN / "corpus_manifest.jsonl")
    manifest = {str(row["item_id"]): row for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise RuntimeError("M16-S manifest item IDs are not unique")
    snapshot_by_qid = {str(row["qid"]): row for row in retrieval_records}
    for row in requests:
        snap = snapshot_by_qid[str(row["qid"])]
        for cid in snap.get("selected_ids") or []:
            if cid not in manifest:
                raise RuntimeError(f"selected candidate {cid} missing from M16-S manifest")

    set_reader_environment(native_packaging=False, fingerprint_key="m16s-reader-bootstrap-v1")
    controller = build_controller(args.generation_url, args.timeout_s)
    budget = {"primary_started": 0, "aa_started": 0}
    reader_dir = output / "reader"
    all_reader_records: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    for index, row in enumerate(requests, start=1):
        qid = str(row["qid"])
        gold = evaluator[qid]
        selected_ids = list(snapshot_by_qid[qid].get("selected_ids") or [])
        evidence = [evidence_from_manifest(cid, manifest, assembly="m16s_retrieval_snapshot") for cid in selected_ids]
        plans.append({
            "qid": qid,
            "canary": qid in canary_qids,
            "required_modalities": gold.get("required_modalities"),
            "required_support_count": len(support_ids(gold)),
            "selected_ids": selected_ids,
            "selected_evidence_hash": evidence_hashes(evidence),
            "upstream_snapshot_sha256": snapshot_by_qid[qid].get("upstream_snapshot_sha256"),
            "gold_scope": "evaluator_only_not_sent_to_reader",
        })
        for arm, enabled in (("legacy_single_image", False), ("m16o_cap5", True)):
            reader_environment(enabled, f"m16s-reader-{arm}-v1")
            record = reader_case(
                controller=controller, qid=qid, question=str(row["question"]), gold=gold,
                evidence=evidence, arm=arm, output_dir=reader_dir,
                request_label=f"primary_{index:03d}_{arm}", primary_budget_state=budget, is_primary=True,
            )
            record["upstream_snapshot_sha256"] = snapshot_by_qid[qid].get("upstream_snapshot_sha256")
            write_json(reader_dir / "cases" / arm / f"{qid}.json", record)
            all_reader_records.append(record)
            print(json.dumps({"phase": "reader_primary", "arm": arm, "qid": qid, "state": record.get("state"), "completed": len(all_reader_records), "total": 300}, sort_keys=True), flush=True)
    write_json(output / "reader_plans.json", plans)

    aa_records: list[dict[str, Any]] = []
    for index, row in enumerate(aa_rows, start=1):
        qid = str(row["qid"])
        gold = evaluator[qid]
        selected_ids = list(snapshot_by_qid[qid].get("selected_ids") or [])
        evidence = [evidence_from_manifest(cid, manifest, assembly="m16s_retrieval_snapshot") for cid in selected_ids]
        for repeat in (1, 2):
            reader_environment(True, "m16s-aa-cap5-v1")
            record = reader_case(
                controller=controller, qid=f"{qid}__aa{repeat}", question=str(row["question"]), gold=gold,
                evidence=evidence, arm="m16o_cap5", output_dir=output / "aa",
                request_label=f"aa_{index:02d}_{repeat}", primary_budget_state=budget, is_primary=False,
            )
            record["source_qid"] = qid
            record["repeat"] = repeat
            record["upstream_snapshot_sha256"] = snapshot_by_qid[qid].get("upstream_snapshot_sha256")
            write_json(output / "aa" / "cases" / "m16o_cap5" / f"{qid}__aa{repeat}.json", record)
            aa_records.append(record)
            print(json.dumps({"phase": "reader_aa", "repeat": repeat, "qid": qid, "state": record.get("state"), "completed": len(aa_records), "total": 20}, sort_keys=True), flush=True)
    write_jsonl(output / "reader_records.jsonl", all_reader_records)
    write_jsonl(output / "aa_records.jsonl", aa_records)
    # On a crash-safe resume these records may have been written by an earlier
    # process.  The durable record count, not this process's dispatch counter,
    # is the authoritative accounting value for the completed experiment.
    budget["primary_started"] = len(all_reader_records)
    budget["aa_started"] = len(aa_records)

    by_qid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in all_reader_records:
        by_qid[str(row["qid"])][str(row["arm"])] = row
    paired: list[dict[str, Any]] = []
    for qid in sorted(by_qid):
        arms = by_qid[qid]
        legacy, cap = arms.get("legacy_single_image"), arms.get("m16o_cap5")
        if not legacy or not cap:
            continue
        selected_equal = legacy.get("selected_evidence", {}).get("ordered_candidate_ids") == cap.get("selected_evidence", {}).get("ordered_candidate_ids")
        paired.append({
            "qid": qid,
            "upstream_snapshot_equal": legacy.get("upstream_snapshot_sha256") == cap.get("upstream_snapshot_sha256"),
            "selected_evidence_equal": selected_equal and legacy.get("selected_evidence", {}).get("ordered_evidence_sha256") == cap.get("selected_evidence", {}).get("ordered_evidence_sha256"),
            "legacy_native_image_ids": legacy.get("native_image_ids"),
            "cap5_native_image_ids": cap.get("native_image_ids"),
            "legacy_physical_complete": legacy.get("physical_support_complete"),
            "cap5_physical_complete": cap.get("physical_support_complete"),
            "legacy_em": legacy.get("official_em"),
            "cap5_em": cap.get("official_em"),
            "legacy_f1": legacy.get("official_f1"),
            "cap5_f1": cap.get("official_f1"),
            "legacy_abstained": legacy.get("abstained"),
            "cap5_abstained": cap.get("abstained"),
            "required_image_selected": cap.get("required_image_selected"),
            "added_images_improve_without_complete_support": bool(cap.get("official_em")) and not bool(cap.get("physical_support_complete")) and not bool(legacy.get("official_em")),
            "latency_delta_ms": round(float(cap.get("elapsed_ms") or 0.0) - float(legacy.get("elapsed_ms") or 0.0), 2),
        })

    paired_evaluable = [
        row for row in paired
        if by_qid[row["qid"]].get("legacy_single_image", {}).get("state") == "completed"
        and by_qid[row["qid"]].get("m16o_cap5", {}).get("state") == "completed"
    ]

    def stratified(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
        subset = [row for row in all_reader_records if row.get("arm") == name and row.get("state") == "completed" and (row.get("_group") == name or True)]
        return summarize_arm(subset)

    # Add predeclared mechanism strata to local copies only; no runtime behavior depends on them.
    def group_for(row: dict[str, Any]) -> list[str]:
        groups = ["image+table" if set(row.get("required_modalities") or []) == {"image", "table"} else "image+text"]
        if int(row.get("selected_image_count") or 0) == 1:
            groups.append("one_selected_image")
        elif int(row.get("selected_image_count") or 0) > 1:
            groups.append("multiple_selected_images")
        if row.get("legacy_would_omit_required_image"):
            groups.append("required_image_selected_legacy_omitted_or_capped")
        if not row.get("selected_support_complete"):
            groups.append("required_support_missing_before_packaging")
        return groups

    strata: dict[str, dict[str, Any]] = {}
    for group in ("image+table", "image+text", "one_selected_image", "multiple_selected_images", "required_image_selected_legacy_omitted_or_capped", "required_support_missing_before_packaging"):
        strata[group] = {}
        for arm in ARMS:
            subset = [row for row in all_reader_records if row.get("arm") == arm and row.get("state") == "completed" and group in group_for(row)]
            strata[group][arm] = summarize_arm(subset)

    aa_pairs = []
    aa_by_qid: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in aa_records:
        aa_by_qid[str(row.get("source_qid"))][int(row.get("repeat") or 0)] = row
    for qid, repeats in sorted(aa_by_qid.items()):
        a, b = repeats.get(1), repeats.get(2)
        if not a or not b:
            continue
        aa_pairs.append({
            "qid": qid,
            "public_answer_hash_equal": a.get("public_answer_sha256") == b.get("public_answer_sha256"),
            "official_em_equal": a.get("official_em") == b.get("official_em"),
            "f1_equal": a.get("official_f1") == b.get("official_f1"),
            "repeat1_em": a.get("official_em"), "repeat2_em": b.get("official_em"),
            "repeat1_f1": a.get("official_f1"), "repeat2_f1": b.get("official_f1"),
        })

    summary = {
        "schema": "omni-rag-m16s-native-packaging-acceptance-v1",
        "head_at_start": args.head,
        "frozen_cohort": str(FROZEN),
        "configuration": {
            "reader_model": "Qwen/Qwen3.5-9B",
            "reader_endpoint": args.generation_url,
            "route": "QWEN_IMAGE",
            "typed_contract": "typed_answer_citations_v1",
            "answer_contract": "concise_v1",
            "canonical_release": "meta._canonical_answer_for_release used as public answer",
            "retrieval": "single isolated gateway snapshot per question",
            "selector": "existing vanilla selector only; no source-aware selector",
            "reranker": "Qwen3-VL-Reranker-2B, rerank required and fallback is a stop condition",
            "provider_retries": 0,
            "automatic_resends": 0,
            "concurrency": 1,
            "gold_answers_in_runtime_requests": False,
            "shared_qdrant_writes": False,
            "production_defaults_changed": False,
        },
        "budgets": {"primary_reader_generation_ceiling": MAX_PRIMARY_GENERATIONS, "aa_generation_ceiling": MAX_AA_GENERATIONS, "primary_reader_generations_started": budget["primary_started"], "aa_generations_started": budget["aa_started"], "total_generation_ceiling": 320, "total_generations_started": budget["primary_started"] + budget["aa_started"]},
        "retrieval": retrieval_summary,
        "reader_arms": {arm: summarize_arm([row for row in all_reader_records if row.get("arm") == arm]) for arm in ARMS},
        "paired": {
            "records": len(paired),
            "evaluable_records": len(paired_evaluable),
            "unresolved_pairs": len(paired) - len(paired_evaluable),
            "upstream_snapshot_mismatches": sum(not row["upstream_snapshot_equal"] for row in paired),
            "selected_evidence_mismatches": sum(not row["selected_evidence_equal"] for row in paired),
            "physical_legacy_to_cap5_gain": sum(not bool(row["legacy_physical_complete"]) and bool(row["cap5_physical_complete"]) for row in paired_evaluable),
            "physical_cap5_regressions": sum(bool(row["legacy_physical_complete"]) and not bool(row["cap5_physical_complete"]) for row in paired_evaluable),
            "em_legacy_to_cap5_gain": sum(not bool(row["legacy_em"]) and bool(row["cap5_em"]) for row in paired_evaluable),
            "em_cap5_to_legacy_loss": sum(bool(row["legacy_em"]) and not bool(row["cap5_em"]) for row in paired_evaluable),
            "f1_delta_mean": round(sum(float(row["cap5_f1"] or 0.0) - float(row["legacy_f1"] or 0.0) for row in paired_evaluable) / len(paired_evaluable), 4) if paired_evaluable else None,
            "added_images_improve_without_complete_support": sum(row["added_images_improve_without_complete_support"] for row in paired_evaluable),
            "answer_changed_count": sum(bool(row["legacy_f1"] != row["cap5_f1"] or row["legacy_abstained"] != row["cap5_abstained"]) for row in paired_evaluable),
            "cases": paired,
        },
        "strata": strata,
        "aa_control": {"records": len(aa_records), "paired_records": len(aa_pairs), "answer_hash_equal": sum(row["public_answer_hash_equal"] for row in aa_pairs), "official_em_equal": sum(row["official_em_equal"] for row in aa_pairs), "f1_equal": sum(row["f1_equal"] for row in aa_pairs), "cases": aa_pairs},
        "artifact_paths": {"retrieval_snapshot": str(output / "retrieval_snapshot.jsonl"), "reader_records": str(output / "reader_records.jsonl"), "aa_records": str(output / "aa_records.jsonl")},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
