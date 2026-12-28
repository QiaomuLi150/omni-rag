#!/usr/bin/env python3
"""Bounded M16-P reader-ceiling evaluation.

This harness uses the existing 20-question M16-P development workload and
the existing fused candidate traces.  Gold IDs are used only to construct
isolated evaluator replay payloads and for offline scoring.  Ordinary full
pipeline requests contain query-only material.

The run is deliberately bounded at 100 intended reader generations:
20 closed-book provider calls and 80 isolated-gateway calls across three
oracle arms plus one ordinary full-pipeline arm.  There are no retries or
resends.  The output is privacy-reduced: it keeps IDs, counts, answer values,
telemetry and hashes, but not prompt/source text or media bytes.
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
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.m16k_forensics import official_list_em, official_list_f1  # noqa: E402
from src.gateway.typed_answer_contract import CONTRACT_ANSWER_ONLY, response_format  # noqa: E402
from src.gateway.vllm_provider import VLLMProvider  # noqa: E402


ROOT = project_root(repo_root(__file__))
M16P = ROOT / "evaluation-data" / "m16p"
FROZEN = M16P / "frozen_v1"
SOURCE_AWARE = ROOT / "Production_Project/AI_Search_Agent/RAG_system/core_system/docs/sdd/omni/post_m16p/selector_eval_v1/source_aware/cases"
ARMS = ("closed_book", "gold_only", "gold_plus_distractors", "selection_oracle", "full_pipeline")
MAX_GENERATIONS = 100


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def support_ids(gold: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            f"{str(item.get('doc_part') or '').lower()}:{item.get('doc_id')}"
            for item in gold.get("supporting_context") or []
        )
    )


def gold_answers(gold: dict[str, Any]) -> list[str]:
    values = []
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


def request_body(row: dict[str, Any], replay_ids: list[str] | None = None) -> dict[str, Any]:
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
    if replay_ids is not None:
        options["evidence_replay_ids"] = list(replay_ids)
    return {"query": str(row["question"]), "corpus_scope": "m16p_mmqa_unified", "request_options": options}


def _ids(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


def _support_match(values: Iterable[str], required: Iterable[str]) -> list[str]:
    pool = set(values)
    aliases = pool | {value.split(":", 1)[1] for value in pool if ":" in value}
    return [value for value in required if value in pool or value.split(":", 1)[1] in aliases]


def _stage_ids(telemetry: dict[str, Any], stage: str) -> list[str]:
    stats = telemetry.get("multimodal_channel_stats") or {}
    trace = telemetry.get("retrieval_trace") or {}
    if stage == "channel_union":
        values = []
        for channel in ("text", "visual"):
            values.extend((stats.get(channel) or {}).get("candidate_ids") or [])
        return _ids(values)
    if stage == "fusion":
        return _ids((stats.get("_fusion") or {}).get("candidate_ids") or [])
    if stage == "reranked":
        return _ids((trace.get("reranker") or {}).get("output_candidate_ids") or [])
    if stage == "selected":
        selection = trace.get("evidence_selection") or {}
        return _ids(selection.get("selected_ids") or telemetry.get("evidence_candidate_ids") or [])
    return []


def _packaged_ids(telemetry: dict[str, Any]) -> list[str]:
    observation = telemetry.get("evidence_pack_observation") or {}
    values = []
    for block in observation.get("blocks") or []:
        if isinstance(block, dict) and block.get("candidate_id"):
            values.append(block["candidate_id"])
    return _ids(values or telemetry.get("evidence_candidate_ids") or [])


def _native_image_ids(telemetry: dict[str, Any]) -> list[str]:
    native = telemetry.get("native_evidence_packaging") or {}
    return _ids(list(native.get("candidate_ids") or []) + list(telemetry.get("context_image_candidate_ids") or []))


def _physical_support(telemetry: dict[str, Any], required: list[str]) -> list[str]:
    packaged = _packaged_ids(telemetry)
    native = _native_image_ids(telemetry)
    delivered = []
    for item in required:
        pool = native if item.startswith("image:") else packaged
        if item in pool or item.split(":", 1)[1] in pool:
            delivered.append(item)
    return delivered


def _dispatch_counts(telemetry: dict[str, Any]) -> dict[str, Any]:
    ledger = telemetry.get("inference_dispatches") or {}
    physical = ledger.get("physical_dispatches") or [] if isinstance(ledger, dict) else []
    completed = [item for item in physical if str(item.get("state") or "").upper() == "COMPLETED"]
    return {
        "physical_reader_dispatches": len(physical),
        "completed_reader_dispatches": len(completed),
        "reader_provider_call_count": int(telemetry.get("reader_provider_call_count") or 0),
        "ledger_completed_generation_count": int(ledger.get("completed_generation_count") or 0) if isinstance(ledger, dict) else 0,
    }


def _safe_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    observation = telemetry.get("evidence_pack_observation") or {}
    blocks = []
    for block in observation.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        blocks.append(
            {
                key: block.get(key)
                for key in ("candidate_id", "delivered_text_chars", "source_text_chars", "table_structure_available", "table_structure_delivered", "truncated", "truncation_reason")
            }
        )
    safe = {
        key: telemetry.get(key)
        for key in (
            "typed_contract",
            "answer_release",
            "citation_verifier_status",
            "evidence_candidate_ids",
            "context_image_candidate_ids",
            "context_images_delivered",
            "context_images_rejected",
            "reader_input_fingerprint",
            "reader_input_fingerprint_status",
            "timings_ms",
            "usage",
            "native_evidence_packaging",
        )
        if key in telemetry
    }
    safe["evidence_pack_observation"] = {
        key: observation.get(key)
        for key in ("format", "source_component_count", "source_document_count", "table_blocks_available", "table_blocks_serialized", "table_blocks_truncated", "max_chars_per_evidence", "max_evidence_chars")
        if key in observation
    }
    safe["evidence_pack_observation"]["blocks"] = blocks
    safe["dispatch_counts"] = _dispatch_counts(telemetry)
    return safe


def sanitize_gateway(payload: dict[str, Any], gold: dict[str, Any], arm: str, planned_ids: list[str] | None, elapsed_ms: float) -> dict[str, Any]:
    telemetry = payload.get("telemetry") or {}
    required = support_ids(gold)
    physical = _physical_support(telemetry, required)
    answer = str(payload.get("answer") or "")
    em, f1 = score(answer, gold)
    citations = payload.get("citations") or []
    citation_ids = [str(item.get("candidate_id") or item.get("citation_id") or item.get("evidence_id")) for item in citations if isinstance(item, dict)]
    evidence_ids = _ids(telemetry.get("evidence_candidate_ids") or [])
    citation_structural = bool(citations) and set(citation_ids).issubset(set(evidence_ids) | set(_packaged_ids(telemetry)) | set(_native_image_ids(telemetry)))
    return {
        "schema": "omni-rag-post-m16p-reader-ceiling-case-v1",
        "arm": arm,
        "qid": str(gold["qid"]),
        "split": gold.get("split"),
        "state": "completed",
        "http_status": 200,
        "elapsed_ms": round(elapsed_ms, 2),
        "answer": answer,
        "abstained": bool(payload.get("abstained")),
        "outcome": payload.get("outcome"),
        "status": payload.get("status"),
        "route": payload.get("route"),
        "answer_em": bool(em),
        "answer_f1": round(float(f1), 4),
        "answer_grade": "ABSTAINED" if payload.get("abstained") else ("CORRECT_EM" if em else ("PARTIAL_F1" if f1 > 0 else "INCORRECT")),
        "required_support_ids": required,
        "planned_replay_ids": planned_ids,
        "planned_replay_id_fingerprint": digest(planned_ids) if planned_ids is not None else None,
        "channel_union_ids": _stage_ids(telemetry, "channel_union"),
        "fusion_ids": _stage_ids(telemetry, "fusion"),
        "reranked_ids": _stage_ids(telemetry, "reranked"),
        "selected_ids": _stage_ids(telemetry, "selected"),
        "packaged_ids": _packaged_ids(telemetry),
        "native_image_ids": _native_image_ids(telemetry),
        "physical_support_ids": physical,
        "physical_support_complete": len(physical) == len(required) and bool(required),
        "structural_citation_authorized": telemetry.get("citation_verifier_status") == "VERIFIED",
        "structural_citation_payload_valid": citation_structural,
        "canonical_answer_contract": {
            "typed_contract": telemetry.get("typed_contract"),
            "answer_release": telemetry.get("answer_release"),
            "public_answer_is_citation_free": not any(token in answer for token in ("[image:", "[text:", "[table:")),
        },
        "telemetry": _safe_telemetry(telemetry),
    }


def select_workload(evaluator: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    source_cases = []
    for path in sorted(SOURCE_AWARE.glob("development_*_source_aware_r1.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("state") == "completed" and record.get("qid") in evaluator:
            source_cases.append(record)
    by_modality: dict[str, list[dict[str, Any]]] = {"image+table": [], "image+text": []}
    for record in source_cases:
        gold = evaluator[str(record["qid"])]
        modality = "+".join(sorted(str(value) for value in gold.get("required_modalities") or []))
        if modality in by_modality:
            by_modality[modality].append(record)
    selected = by_modality["image+table"][:10] + by_modality["image+text"][:10]
    if len(selected) != 20:
        raise RuntimeError(f"expected 20 balanced development cases, got {len(selected)}")
    selected.sort(key=lambda item: str(item["qid"]))
    return selected, evaluator


def plans_for(record: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    required = support_ids(gold)
    funnel = record.get("funnel") or {}
    fused = _ids(funnel.get("fusion_ids") or [])
    reranked = _ids(funnel.get("reranked_ids") or [])
    if len(required) > 5:
        gold_only = None
        gold_plus = None
    else:
        gold_only = required
        gold_plus = list(dict.fromkeys(required + [item for item in reranked if item not in required]))[:5]
    oracle = [item for item in required if item in fused]
    return {
        "required_support_ids": required,
        "required_source_count": len(required),
        "budget_5_feasible": len(required) <= 5,
        "fused_support_ids": [item for item in required if item in fused],
        "fused_complete": all(item in fused for item in required),
        "gold_only": gold_only,
        "gold_plus_distractors": gold_plus,
        "selection_oracle": oracle or None,
        "reranked_candidate_count": len(reranked),
        "fused_candidate_count": len(fused),
    }


def call_gateway(client: httpx.Client, endpoint: str, row: dict[str, Any], gold: dict[str, Any], arm: str, replay_ids: list[str] | None, output: Path, timeout_s: float) -> dict[str, Any]:
    body = request_body(row, replay_ids)
    qid = str(row["qid"])
    path = output / "cases" / arm / f"{qid}.json"
    started = {
        "schema": "omni-rag-post-m16p-reader-ceiling-started-v1",
        "state": "started",
        "arm": arm,
        "qid": qid,
        "request_sha256": digest(body),
        "replay_id_fingerprint": digest(replay_ids) if replay_ids is not None else None,
        "request_material": "query_only_plus_isolated_replay_ids_without_answers",
        "started_at_unix": time.time(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    try:
        response = client.post(endpoint.rstrip("/") + "/v1/search", json=body, headers={"X-Request-ID": f"post_m16p_ceiling_{arm}_{qid}"})
        payload = response.json()
        if response.status_code != 200 or not isinstance(payload, dict):
            detail = response.text[:1000].replace("\n", " ")
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        record = sanitize_gateway(payload, gold, arm, replay_ids, (time.perf_counter() - t0) * 1000.0)
    except Exception as exc:
        record = {
            **started,
            "state": "unresolved",
            "http_status": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
        }
    record["request_sha256"] = started["request_sha256"]
    record["started_at_unix"] = started["started_at_unix"]
    record["completed_at_unix"] = time.time()
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def call_closed_book(provider: VLLMProvider, row: dict[str, Any], gold: dict[str, Any], output: Path, timeout_s: float) -> dict[str, Any]:
    qid = str(row["qid"])
    path = output / "cases" / "closed_book" / f"{qid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    started = {
        "schema": "omni-rag-post-m16p-reader-ceiling-started-v1",
        "state": "started",
        "arm": "closed_book",
        "qid": qid,
        "request_material": "question_only",
        "started_at_unix": time.time(),
    }
    path.write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    try:
        generated = provider.generate(
            prompt="Answer the question concisely. Return only the answer value; do not explain your reasoning.\nQuestion: " + str(row["question"]),
            media=[],
            max_tokens=128,
            temperature=0.0,
        )
        answer = str(generated.text or "")
        em, f1 = score(answer, gold)
        record = {
            **started,
            "state": "completed",
            "http_status": 200,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "answer": answer,
            "abstained": False,
            "answer_em": bool(em),
            "answer_f1": round(float(f1), 4),
            "answer_grade": "CORRECT_EM" if em else ("PARTIAL_F1" if f1 > 0 else "INCORRECT"),
            "physical_support_ids": [],
            "physical_support_complete": False,
            "structural_citation_authorized": False,
            "structural_citation_payload_valid": False,
            "canonical_answer_contract": {
                "typed_contract": {"enabled": False, "status": "NOT_APPLICABLE"},
                "answer_release": None,
                "public_answer_is_citation_free": True,
            },
            "telemetry": {
                "dispatch_counts": {"physical_reader_dispatches": 1, "completed_reader_dispatches": 1, "reader_provider_call_count": 1},
                "generation_latency_ms": round(float(getattr(generated, "latency_ms", 0.0) or 0.0), 2),
                "usage": {
                    "input_tokens": int(getattr(generated, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(generated, "completion_tokens", 0) or 0),
                    "model": getattr(generated, "model", None),
                },
            },
        }
    except Exception as exc:
        record = {**started, "state": "unresolved", "http_status": None, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error_type": type(exc).__name__, "error": str(exc)[:1000]}
    record["completed_at_unix"] = time.time()
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(float(ordered[index]), 2)


def summarize(records: list[dict[str, Any]], plans: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        rows = [record for record in records if record.get("arm") == arm]
        completed = [record for record in rows if record.get("state") == "completed"]
        answers = [record for record in completed if record.get("answer_grade") != "ABSTAINED"]
        abstained = [record for record in completed if record.get("answer_grade") == "ABSTAINED" or record.get("abstained")]
        latencies = [float(record["elapsed_ms"]) for record in completed if record.get("elapsed_ms") is not None]
        correct_complete = sum(bool(record.get("answer_em")) and bool(record.get("physical_support_complete")) for record in completed)
        correct_incomplete = sum(bool(record.get("answer_em")) and not bool(record.get("physical_support_complete")) for record in completed)
        wrong_complete = sum(not bool(record.get("answer_em")) and bool(record.get("physical_support_complete")) and not bool(record.get("abstained")) for record in completed)
        structural = sum(bool(record.get("structural_citation_authorized")) for record in completed)
        by_arm[arm] = {
            "selected_cases": len(rows),
            "completed": len(completed),
            "unresolved": len(rows) - len(completed),
            "answered": len(answers),
            "abstained": len(abstained),
            "official_em_count": sum(bool(record.get("answer_em")) for record in completed),
            "official_em_rate": round(sum(bool(record.get("answer_em")) for record in completed) / len(completed), 4) if completed else None,
            "official_f1_mean": round(sum(float(record.get("answer_f1") or 0.0) for record in completed) / len(completed), 4) if completed else None,
            "correct_with_complete_evidence": correct_complete,
            "correct_with_incomplete_evidence": correct_incomplete,
            "wrong_with_complete_evidence": wrong_complete,
            "physical_complete_count": sum(bool(record.get("physical_support_complete")) for record in completed),
            "structural_citation_authorized_count": structural,
            "canonical_release_valid_count": sum(
                (record.get("canonical_answer_contract") or {}).get("typed_contract", {}).get("enabled") is True
                and (record.get("canonical_answer_contract") or {}).get("public_answer_is_citation_free") is True
                for record in completed
            ),
            "latency_ms": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95)},
            "reader_calls": {
                "physical": sum(int(((record.get("telemetry") or {}).get("dispatch_counts") or {}).get("physical_reader_dispatches") or 0) for record in completed),
                "completed": sum(int(((record.get("telemetry") or {}).get("dispatch_counts") or {}).get("completed_reader_dispatches") or 0) for record in completed),
                "provider_reported": sum(int(((record.get("telemetry") or {}).get("dispatch_counts") or {}).get("reader_provider_call_count") or 0) for record in completed),
            },
            "case_ids": [str(record.get("qid")) for record in completed],
        }
    return by_arm


def run(args: argparse.Namespace) -> dict[str, Any]:
    evaluator = {str(row["qid"]): row for row in read_jsonl(FROZEN / "frozen_evaluator.jsonl")}
    requests = {str(row["qid"]): row for row in read_jsonl(FROZEN / "frozen_requests.jsonl")}
    selected, evaluator = select_workload(evaluator)
    plans = {str(record["qid"]): plans_for(record, evaluator[str(record["qid"])]) for record in selected}
    intended = len(selected) * len(ARMS)
    if intended != MAX_GENERATIONS:
        raise RuntimeError(f"bounded plan must contain exactly {MAX_GENERATIONS} generations, got {intended}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "plans.json").write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    records: list[dict[str, Any]] = []
    reused_closed_book = 0
    if args.reuse_closed_book is not None:
        source_dir = args.reuse_closed_book.resolve() / "cases" / "closed_book"
        if not source_dir.is_dir():
            raise RuntimeError(f"closed-book reuse directory does not exist: {source_dir}")
        target_dir = output / "cases" / "closed_book"
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in selected:
            qid = str(item["qid"])
            source = source_dir / f"{qid}.json"
            if not source.is_file():
                raise RuntimeError(f"missing reusable closed-book record: {source}")
            record = json.loads(source.read_text(encoding="utf-8"))
            if record.get("state") != "completed" or record.get("arm") != "closed_book":
                raise RuntimeError(f"closed-book record is not completed: {source}")
            if str(record.get("qid")) != qid:
                raise RuntimeError(f"closed-book record qid mismatch: {source}")
            shutil.copy2(source, target_dir / source.name)
            records.append(record)
            reused_closed_book += 1

    provider = None if args.reuse_closed_book is not None else VLLMProvider(
        generation_url=args.generation_url,
        timeout_sec=args.timeout_s,
        max_retries=0,
        resend_on_500=False,
    )
    with httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0), headers={"User-Agent": "Omni-RAG-M16P-Reader-Ceiling"}) as client:
        for item in selected:
            qid = str(item["qid"])
            row = requests[qid]
            gold = evaluator[qid]
            if provider is not None:
                records.append(call_closed_book(provider, row, gold, output, args.timeout_s))
            for arm in ("gold_only", "gold_plus_distractors", "selection_oracle", "full_pipeline"):
                replay_ids = plans[qid][arm] if arm != "full_pipeline" else None
                records.append(call_gateway(client, args.endpoint, row, gold, arm, replay_ids, output, args.timeout_s))
            print(json.dumps({"qid": qid, "completed": sum(record.get("state") == "completed" for record in records), "intended": len(records)}, sort_keys=True), flush=True)
    summary = {
        "schema": "omni-rag-post-m16p-reader-ceiling-eval-v1",
        "head_at_start": args.head,
        "workload": {
            "questions": 20,
            "image_table": sum("table" in "+".join(sorted(evaluator[str(item["qid"])].get("required_modalities") or [])) for item in selected),
            "image_text": sum("text" in "+".join(sorted(evaluator[str(item["qid"])].get("required_modalities") or [])) for item in selected),
            "question_ids": [str(item["qid"]) for item in selected],
            "previously_evaluated": True,
            "split": "development",
        },
        "configuration": {
            "reader_model": "Qwen/Qwen3.5-9B",
            "typed_contract": "typed_answer_citations_v1 for gateway evidence arms",
            "answer_contract": "concise_v1 for gateway evidence arms",
            "canonical_release": "active for typed answered gateway records",
            "native_packager": "MMR_M16O_NATIVE_EVIDENCE_PACKAGING=1, cap=5, isolated only",
            "source_aware_selector": "disabled",
            "provider_retries": 0,
            "automatic_resends": 0,
            "concurrency": 1,
        },
        "ceilings": {
            "intended_reader_generations": MAX_GENERATIONS,
            "actual_records": len(records),
            "new_gateway_requests": 80,
            "new_direct_reader_calls": 0 if args.reuse_closed_book is not None else 20,
            "reused_closed_book_generations": reused_closed_book,
            "new_intended_reader_generations": 80 if args.reuse_closed_book is not None else MAX_GENERATIONS,
        },
        "plans": plans,
        "summary_by_arm": summarize(records, plans),
        "records": records,
        "historical_artifacts_unchanged": True,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:18034")
    parser.add_argument("--generation-url", default="http://127.0.0.1:8003")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument(
        "--reuse-closed-book",
        type=Path,
        default=None,
        help="Reuse completed closed-book records from a prior bounded preflight; skips those direct calls.",
    )
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"ceilings": result["ceilings"], "summary_by_arm": result["summary_by_arm"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
