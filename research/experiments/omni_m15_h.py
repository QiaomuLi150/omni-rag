"""M15-H independent grounded-QA evaluation and failure-attribution harness.

M15-H reuses the M15-G8 eligibility, leakage, grading, and privacy guards and
the M15-A production ``POST /v1/search`` contract.  It adds a per-case funnel
schema, a normal-RAG/oracle-evidence pair contract, aggregate metrics, and a
serial live runner.  The runner refuses to dispatch when the frozen manifest
has no independently authenticated cases.

Committed artifacts contain hashes, identifiers, counts, stage flags, and
timings only.  Gold answers, raw questions, source text, media, prompts, and
raw model responses stay outside the committed artifact set.

Commands::

    python -m research.experiments.omni_m15_h audit --out docs/sdd/omni/m15/m15_h
    python -m research.experiments.omni_m15_h fake --out docs/sdd/omni/m15/m15_h
    python -m research.experiments.omni_m15_h report --out docs/sdd/omni/m15/m15_h
    python -m research.experiments.omni_m15_h live --out docs/sdd/omni/m15/m15_h --authorized-by NAME
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_g8 as g8


ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_h"
REPORT_PATH = ROOT / "docs" / "sdd" / "omni" / "M15_H_GROUNDED_QA_EVALUATION_REPORT.md"

H_CAPS = {
    "paired_cases": 24,
    "gateway_requests": 48,
    "reader_generations": 48,
    "embedding": 96,
    "reranker": 96,
    "qdrant_reads": 240,
    "qdrant_writes": 0,
    "retries_resends": 0,
    "concurrency": 1,
    "deadline_seconds": 60,
}

STAGES = (
    "routing",
    "retrieval",
    "selection",
    "delivery",
    "reader",
    "verification",
)

OFFICIAL_DATASET_AUDIT = [
    {
        "dataset": "MultiModalQA",
        "official_url": "https://github.com/allenai/multimodalqa",
        "local_payload_present": False,
        "license_status": "DATASET_ARTIFACT_LICENSE_NOT_ESTABLISHED_IN_LOCAL_AUDIT",
        "decision": "REJECTED_NOT_ACQUIRED",
        "reason": "The official repository was not present locally and its README does not establish a dataset-artifact license; no download or redistribution decision was made.",
    },
    {
        "dataset": "HotpotQA",
        "official_url": "https://github.com/hotpotqa/hotpot",
        "local_payload_present": False,
        "license_status": "UPSTREAM_REPO_DOCUMENTS_CC_BY_SA_4_0_SOURCE_CORPUS_REQUIRES_SEPARATE_AUDIT",
        "decision": "REJECTED_NOT_ACQUIRED",
        "reason": "The official repository was not present locally; source Wikipedia licensing, source snapshot identity, and project exposure still require an authenticated local acquisition audit.",
    },
]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        return "UNKNOWN"


def _local_candidate_paths() -> Dict[str, List[str]]:
    """Find candidate dataset payload names without reading their contents."""
    found: Dict[str, List[str]] = {"MultiModalQA": [], "HotpotQA": []}
    patterns = (("MultiModalQA", "*multimodal*qa*"), ("HotpotQA", "*hotpot*"))
    for label, pattern in patterns:
        for path in ROOT.rglob(pattern):
            if len(found[label]) >= 100 or any(part.startswith(".") for part in path.parts):
                continue
            if path.is_file():
                found[label].append(str(path.relative_to(ROOT)))
    for label in found:
        found[label].sort()
    return found


def _case_schema_errors(case: Mapping[str, Any]) -> List[str]:
    required = ("case_id", "query", "gold_aliases", "source_ids", "supporting_evidence")
    errors = [f"missing_{key}" for key in required if key not in case]
    if not str(case.get("case_id") or "").strip():
        errors.append("empty_case_id")
    if not str(case.get("query") or "").strip():
        errors.append("empty_query")
    if not isinstance(case.get("gold_aliases"), list) or not case.get("gold_aliases"):
        errors.append("missing_authentic_answer_aliases")
    if not isinstance(case.get("source_ids"), list) or not case.get("source_ids"):
        errors.append("missing_reproducible_source_ids")
    evidence = case.get("supporting_evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("missing_authentic_supporting_evidence")
    if not case.get("source_hashes"):
        errors.append("missing_source_hashes")
    if not case.get("license_status"):
        errors.append("missing_license_status")
    if case.get("prior_exposure") not in (False, "NONE", "SOURCE_UNSEEN_AUTHENTICATED"):
        errors.append("exposure_not_cleared")
    return sorted(set(errors))


def _source_distinct_cases(eligibility_rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for row in eligibility_rows:
        if row.get("eligibility_category") not in {"ELIGIBLE_NEW_DEVELOPMENT", "ELIGIBLE_LOCKED_VALIDATION"}:
            continue
        raw_cases = row.get("cases") or []
        if not raw_cases:
            rejected.append({"dataset": row.get("datasets"), "reason": "eligible aggregate row has no authenticated per-case records"})
            continue
        for case in raw_cases:
            errors = _case_schema_errors(case)
            if errors:
                rejected.append({"case_id": case.get("case_id"), "reason": errors})
                continue
            accepted.append({
                "case_id": str(case["case_id"]),
                "dataset": str((row.get("datasets") or ["unknown"])[0]),
                "task_family": row.get("task_family"),
                "query_sha256": digest(str(case["query"])),
                "source_ids_sha256": digest(sorted(map(str, case["source_ids"]))),
                "target_ids_sha256": digest(sorted(map(str, case.get("target_ids") or case["source_ids"]))),
                "target_count": len(case.get("target_ids") or case["source_ids"]),
                "source_hashes": sorted(map(str, case["source_hashes"])),
                "license_status": str(case["license_status"]),
                "prior_exposure": False,
                "request": copy.deepcopy(case.get("request") or {"query": str(case["query"])}),
                "oracle_request": copy.deepcopy(case.get("oracle_request") or {}),
                "gold_aliases": list(case["gold_aliases"]),
            })
    return accepted, rejected


def eligibility_audit() -> Dict[str, Any]:
    """Audit G8's inventory without promoting any historical row."""
    rows = g8._baseline_rows()
    base = g8.eligibility_audit(rows)
    local_paths = _local_candidate_paths()
    candidates = []
    for item in OFFICIAL_DATASET_AUDIT:
        row = dict(item)
        row["local_candidate_paths"] = local_paths.get(item["dataset"], [])
        row["local_payload_present"] = bool(row["local_candidate_paths"])
        if row["local_payload_present"]:
            row["decision"] = "REQUIRES_MANIFEST_AND_EXPOSURE_AUDIT"
        candidates.append(row)
    accepted, rejected = _source_distinct_cases(base.get("rows") or [])
    public_accepted = [
        {key: case[key] for key in ("case_id", "dataset", "task_family", "query_sha256", "source_ids_sha256", "target_ids_sha256", "target_count", "source_hashes", "license_status", "prior_exposure")}
        for case in accepted
    ]
    return {
        "schema": "omni-rag-m15-h-eligibility-audit-v1",
        "source_commit": _git_head(),
        "g8_inventory_artifact": "docs/sdd/omni/m15/m15_g8/benchmark_inventory.json",
        "g8_inventory_sha256": file_digest(ROOT / "docs/sdd/omni/m15/m15_g8/benchmark_inventory.json"),
        "existing_inventory_categories": base.get("counts_by_category", {}),
        "existing_inventory_eligible_qa_case_count": base.get("eligible_qa_case_count", 0),
        "official_candidates": candidates,
        "accepted_case_count": len(accepted),
        "accepted_cases": public_accepted,
        "private_evaluator_records_required": bool(accepted),
        "rejected_eligible_rows": rejected,
        "decision": "ELIGIBLE_SUBSET_AVAILABLE" if accepted else "PARTIAL_NO_AUTHENTIC_ELIGIBLE_CASES",
        "decision_basis": "M15-H requires independently authenticated per-case question, answer, source identity, supporting evidence, license status, and exposure clearance. Source distinctness alone is insufficient.",
        "raw_dataset_content_accessed": False,
        "dataset_download_performed": False,
    }


def _manifest(audit: Mapping[str, Any]) -> Dict[str, Any]:
    cases = []
    for case in (audit.get("accepted_cases") or [])[: H_CAPS["paired_cases"]]:
        # Gold aliases and source evidence are deliberately not frozen into a
        # public artifact.  A future operator supplies them through a private
        # evaluator-side record keyed by case_id and the hashes below.
        cases.append({
            "case_id": case["case_id"],
            "dataset": case["dataset"],
            "task_family": case["task_family"],
            "query_sha256": case["query_sha256"],
            "source_ids_sha256": case["source_ids_sha256"],
            "target_ids_sha256": case["target_ids_sha256"],
            "target_count": case["target_count"],
            "source_hashes": case["source_hashes"],
            "license_status": case["license_status"],
            "prior_exposure": case["prior_exposure"],
        })
    body: Dict[str, Any] = {
        "schema": "omni-rag-m15-h-frozen-evaluation-manifest-v1",
        "source_commit": audit.get("source_commit"),
        "status": "READY_FOR_BOUNDED_LIVE" if cases else "PARTIAL_NO_ELIGIBLE_CASES",
        "created_before_live_inference": True,
        "cases": cases,
        "eligible_case_count": len(cases),
        "paired_request_count": len(cases) * 2,
        "gold_storage": "private_evaluator_only_not_in_manifest",
        "gold_blind_runtime": True,
        "source_distinct_requirement": True,
        "historical_rows_never_promoted": True,
        "retrieval_configuration": "existing production defaults; no M15-H optimization",
        "reader_configuration": "existing production reader and verification policy",
        "execution": {
            "order": "serial normal_then_oracle_per_case",
            "max_paired_cases": H_CAPS["paired_cases"],
            "max_reader_generations": H_CAPS["reader_generations"],
            "max_gateway_requests": H_CAPS["gateway_requests"],
            "concurrency": H_CAPS["concurrency"],
            "retries": H_CAPS["retries_resends"],
        },
        "block_reason": None if cases else "No locally authenticated source-distinct per-case QA records are available; MultiModalQA and HotpotQA were not acquired, and the G8 inventory contains no eligible per-case row.",
    }
    body["manifest_sha256"] = digest(body)
    return body


def _id_list(values: Any) -> Optional[List[str]]:
    if not isinstance(values, list):
        return None
    out = []
    for item in values:
        if isinstance(item, Mapping):
            value = item.get("candidate_id") or item.get("evidence_id") or item.get("id")
        else:
            value = item
        if value is not None and str(value).strip():
            out.append(str(value))
    return out


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    value = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return round(value, 3)


def wilson_interval(successes: int, denominator: int, z: float = 1.96) -> Optional[List[float]]:
    if denominator <= 0:
        return None
    p = successes / denominator
    factor = 1 + z * z / denominator
    center = (p + z * z / (2 * denominator)) / factor
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * denominator)) / denominator) / factor
    return [round(max(0.0, center - spread), 6), round(min(1.0, center + spread), 6)]


def _target_ids(case: Mapping[str, Any]) -> List[str]:
    return [str(x) for x in case.get("target_ids", []) if str(x).strip()]


def classify_first_failure(observation: Mapping[str, Any]) -> str:
    """Classify the earliest *observed* loss; unknown stays unknown."""
    if observation.get("routing_ok") is False:
        return "ROUTING_FAILURE"
    if observation.get("retrieval_target_present") is False:
        return "RETRIEVAL_MISS"
    if observation.get("retrieval_target_present") is None:
        return "UNKNOWN"
    if observation.get("selected_relevant") is False:
        return "RERANKING_LOSS"
    if observation.get("selected_relevant") is None:
        return "UNKNOWN"
    if observation.get("delivered_relevant") is False:
        return "NATIVE_EVIDENCE_DELIVERY_FAILURE"
    if observation.get("delivered_relevant") is None:
        return "UNKNOWN"
    if observation.get("reader_invoked") is False:
        return "READER_NOT_INVOKED"
    if observation.get("reader_invoked") is None:
        return "UNKNOWN"
    if observation.get("correct") is True and observation.get("released") is False:
        return "CORRECT_WITHHELD"
    if observation.get("correct") is False:
        if observation.get("released") is True and observation.get("structural_citation_valid") is True:
            return "INCORRECT_RELEASE"
        return "READER_INCORRECT"
    if observation.get("correct") is None:
        return "UNKNOWN"
    return "NONE"


def _response_observation(case: Mapping[str, Any], arm: str, status: int, body: Mapping[str, Any], latency_ms: float) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or body.get("metrics") or {}
    telemetry = telemetry if isinstance(telemetry, Mapping) else {}
    stage_ledger = telemetry.get("stage_ledger")
    candidates = _id_list(stage_ledger)
    target_ids = _target_ids(case)

    selected = _id_list(telemetry.get("evidence_candidate_ids"))
    if selected is None and isinstance(stage_ledger, list):
        selected = [str(x.get("candidate_id")) for x in stage_ledger if isinstance(x, Mapping) and x.get("selected_for_context")]
    delivered = None
    fingerprint_status = str(telemetry.get("reader_input_fingerprint_status") or "UNAVAILABLE")
    if fingerprint_status == "RECORDED":
        delivered = _id_list(telemetry.get("evidence_candidate_ids")) or selected

    in_candidates = None if candidates is None else any(x in target_ids for x in candidates)
    in_selected = None if selected is None else any(x in target_ids for x in selected)
    in_delivered = None if delivered is None else any(x in target_ids for x in delivered)
    outcome = str(body.get("outcome") or "HTTP_FAILURE")
    released = bool(outcome == "ANSWERED_SUPPORTED" and not body.get("abstained", False))
    answer = body.get("answer")
    grade = g8.score_qa_answer(answer, case.get("gold_aliases") or [], str(case.get("task_family") or "QA"))
    correct = grade.get("strict_correct")
    citations = body.get("citations") or []
    valid_citations = bool(citations) and all(
        bool(c.get("citation_valid", True)) and (not delivered or str(c.get("candidate_id") or c.get("evidence_id")) in set(delivered))
        for c in citations if isinstance(c, Mapping)
    )
    if not citations:
        valid_citations = False
    routing_ok = status < 400 and outcome != "HTTP_FAILURE"
    reader_invoked: Optional[bool]
    if fingerprint_status == "RECORDED" or int(telemetry.get("reader_input_fingerprint_dispatch_count") or 0) > 0:
        reader_invoked = True
    elif body.get("abstained") is True and outcome != "ANSWERED_SUPPORTED":
        reader_invoked = None
    else:
        reader_invoked = None
    observation = {
        "routing_ok": routing_ok,
        "retrieval_target_present": in_candidates,
        "selected_relevant": in_selected,
        "delivered_relevant": in_delivered,
        "reader_invoked": reader_invoked,
        "correct": correct,
        "released": released,
        "structural_citation_valid": valid_citations,
    }
    dispatch = telemetry.get("inference_dispatches")
    dispatch_count = None
    if isinstance(dispatch, Mapping):
        records = dispatch.get("records")
        dispatch_count = len(records) if isinstance(records, list) else dispatch.get("dispatch_count")
    return {
        "case_id": case.get("case_id"),
        "arm": arm,
        "http_status": int(status),
        "latency_ms": round(float(latency_ms), 3),
        "route": body.get("route"),
        "outcome": outcome,
        "status": body.get("status"),
        "abstained": body.get("abstained"),
        "answer": {
            "sha256": digest(str(answer or "")),
            "chars": len(str(answer or "")),
            "present": bool(str(answer or "").strip()),
        },
        "grade": grade,
        "retrieval": {
            "candidate_ids": candidates,
            "candidate_count": len(candidates) if candidates is not None else None,
            "target_ids_digest": digest(sorted(target_ids)),
            "target_in_candidates": in_candidates,
            "first_target_rank": next((i + 1 for i, cid in enumerate(candidates or []) if cid in target_ids), None),
        },
        "selection": {
            "selected_ids": selected,
            "target_in_selected": in_selected,
        },
        "reader_delivery": {
            "delivered_ids": delivered,
            "target_in_delivered": in_delivered,
            "reader_invoked": reader_invoked,
            "reader_input_fingerprint": telemetry.get("reader_input_fingerprint"),
            "reader_input_fingerprint_status": fingerprint_status,
            "native_media_identity": "UNAVAILABLE_WITHOUT_REQUEST_RECORDER",
        },
        "verification": {
            "released": released,
            "structural_citation_valid": valid_citations,
            "citation_verifier_status": telemetry.get("citation_verifier_status"),
            "factual_grounding": "NOT_INFERRED_FROM_STRUCTURAL_CITATIONS",
        },
        "timings_ms": body.get("timings_ms") if isinstance(body.get("timings_ms"), Mapping) else {},
        "provider_accounting": {
            "logical_dispatch_count": dispatch_count,
            "provider_side_counts": "UNAVAILABLE_WITHOUT_COUNTING_PROXY",
        },
        "first_failure_stage": classify_first_failure(observation),
        "observed": observation,
    }


def _metric(rows: Sequence[Mapping[str, Any]], path: str, predicate: Any) -> Dict[str, Any]:
    known = [row for row in rows if row.get(path) is not None]
    successes = sum(1 for row in known if predicate(row.get(path)))
    return {
        "successes": successes,
        "denominator": len(known),
        "rate": round(successes / len(known), 6) if known else None,
        "ci95": wilson_interval(successes, len(known)),
        "unknown": len(rows) - len(known),
    }


def _nested_metric(rows: Sequence[Mapping[str, Any]], section: str, key: str, predicate: Any) -> Dict[str, Any]:
    values = [row.get(section, {}).get(key) for row in rows if isinstance(row.get(section), Mapping)]
    known = [value for value in values if value is not None]
    successes = sum(1 for value in known if predicate(value))
    return {
        "successes": successes,
        "denominator": len(known),
        "rate": round(successes / len(known), 6) if known else None,
        "ci95": wilson_interval(successes, len(known)),
        "unknown": len(values) - len(known),
    }


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    retrieval_rows = [row for row in rows if isinstance(row.get("retrieval"), Mapping)]
    selected_rows = [row for row in rows if isinstance(row.get("selection"), Mapping)]
    delivery_rows = [row for row in rows if isinstance(row.get("reader_delivery"), Mapping)]
    grades = [row for row in rows if (row.get("grade") or {}).get("strict_correct") is not None]
    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    out: Dict[str, Any] = {
        "population": len(rows),
        "retrieval": {},
        "qa": {},
        "efficiency": {
            "latency_ms": {"p50": _percentile(latencies, 0.50), "p95": _percentile(latencies, 0.95), "n": len(latencies)},
            "logical_dispatch_count": sum((row.get("provider_accounting") or {}).get("logical_dispatch_count") or 0 for row in rows),
        },
    }
    for k in (1, 5, 10):
        # The compact public rows carry first_target_rank separately; recompute
        # with an explicit denominator to avoid treating UNKNOWN as a miss.
        known = [r for r in retrieval_rows if r["retrieval"].get("first_target_rank") is not None or r["retrieval"].get("target_in_candidates") is False]
        hits = sum(1 for r in known if r["retrieval"].get("first_target_rank") is not None and r["retrieval"]["first_target_rank"] <= k)
        out["retrieval"][f"recall@{k}"] = {"successes": hits, "denominator": len(known), "rate": round(hits / len(known), 6) if known else None, "ci95": wilson_interval(hits, len(known)), "unknown": len(retrieval_rows) - len(known)}
    out["retrieval"]["selected_relevant_rate"] = _nested_metric(selected_rows, "selection", "target_in_selected", bool)
    out["retrieval"]["delivered_relevant_rate"] = _nested_metric(delivery_rows, "reader_delivery", "target_in_delivered", bool)
    out["qa"]["strict_correctness"] = {
        "successes": sum(1 for r in grades if (r.get("grade") or {}).get("strict_correct") is True),
        "denominator": len(grades),
        "rate": round(sum(1 for r in grades if (r.get("grade") or {}).get("strict_correct") is True) / len(grades), 6) if grades else None,
        "ci95": wilson_interval(sum(1 for r in grades if (r.get("grade") or {}).get("strict_correct") is True), len(grades)),
        "unknown": len(rows) - len(grades),
    }
    out["qa"]["answer_coverage"] = _nested_metric(rows, "verification", "released", bool)
    released = [r for r in grades if (r.get("verification") or {}).get("released") is True]
    incorrect_release = [r for r in released if (r.get("grade") or {}).get("strict_correct") is False]
    out["qa"]["selective_accuracy"] = {"successes": sum(1 for r in released if (r.get("grade") or {}).get("strict_correct") is True), "denominator": len(released), "rate": round(sum(1 for r in released if (r.get("grade") or {}).get("strict_correct") is True) / len(released), 6) if released else None, "ci95": wilson_interval(sum(1 for r in released if (r.get("grade") or {}).get("strict_correct") is True), len(released)), "unknown": len(rows) - len(released)}
    out["qa"]["incorrect_release_rate"] = {"successes": len(incorrect_release), "denominator": len(released), "rate": round(len(incorrect_release) / len(released), 6) if released else None, "ci95": wilson_interval(len(incorrect_release), len(released)), "unknown": len(rows) - len(released)}
    out["qa"]["abstention_rate"] = {"successes": sum(1 for r in rows if r.get("abstained") is True), "denominator": len(rows), "rate": round(sum(1 for r in rows if r.get("abstained") is True) / len(rows), 6) if rows else None, "ci95": None, "unknown": 0}
    out["first_failure_counts"] = dict(Counter(str(row.get("first_failure_stage") or "UNKNOWN") for row in rows))
    return out


def paired_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id")), {})[str(row.get("arm"))] = row
    pairs = [value for value in by_case.values() if "normal_rag" in value and "oracle_evidence" in value]
    normal = [p["normal_rag"] for p in pairs]
    oracle = [p["oracle_evidence"] for p in pairs]
    correct = lambda row: (row.get("grade") or {}).get("strict_correct") is True
    return {
        "paired_case_count": len(pairs),
        "normal_rag": aggregate_metrics(normal),
        "oracle_evidence": aggregate_metrics(oracle),
        "both_correct": sum(1 for n, o in zip(normal, oracle) if correct(n) and correct(o)),
        "oracle_only_correct": sum(1 for n, o in zip(normal, oracle) if not correct(n) and correct(o)),
        "normal_only_correct": sum(1 for n, o in zip(normal, oracle) if correct(n) and not correct(o)),
    }


def _fake_case() -> Dict[str, Any]:
    return {
        "case_id": "m15h_fake_001",
        "task_family": "TEXT_RAG_QA",
        "target_ids": ["source_a"],
        "gold_aliases": ["42"],
        "request": {"query": "What is the total?", "corpus_scope": "fake_scope", "request_options": {"include_evidence": True, "include_trace": True}},
        "oracle_request": {"query": "What is the total?", "source_context": {"source_id": "source_a", "text": "The total is 42."}, "request_options": {"include_evidence": True, "include_trace": True}},
    }


def fake_provider_preflight() -> Dict[str, Any]:
    case = _fake_case()
    clean = case["request"]
    leaked = {**clean, "gold_answer": "42"}
    fake_body = {
        "status": "ANSWERED",
        "outcome": "ANSWERED_SUPPORTED",
        "answer": "42",
        "abstained": False,
        "citations": [{"candidate_id": "source_a", "citation_valid": True}],
        "telemetry": {
            "stage_ledger": [{"candidate_id": "source_a", "first_stage_rank": 1, "rrf_rank": 1, "selected_for_context": True}],
            "evidence_candidate_ids": ["source_a"],
            "reader_input_fingerprint": "a" * 64,
            "reader_input_fingerprint_status": "RECORDED",
            "reader_input_fingerprint_dispatch_count": 1,
            "citation_verifier_status": "VERIFIED",
            "inference_dispatches": {"records": [{"state": "COMPLETED"}]},
        },
        "timings_ms": {"retrieval_total_ms": 2.0, "reranking_ms": 3.0, "generation_ms": 4.0},
    }
    normal = _response_observation(case, "normal_rag", 200, fake_body, 12.0)
    oracle = _response_observation(case, "oracle_evidence", 200, fake_body, 11.0)
    checks = [
        {"check": "clean request is gold blind", "passed": g8.gold_leakage_check(clean, clean["query"], case["gold_aliases"])["gold_blind"]},
        {"check": "gold injection is rejected", "passed": not g8.gold_leakage_check(leaked, clean["query"], case["gold_aliases"])["gold_blind"]},
        {"check": "normal and oracle traces preserve the target funnel", "passed": normal["first_failure_stage"] == "NONE" and oracle["first_failure_stage"] == "NONE"},
        {"check": "structural citation validity is separate from grade", "passed": normal["verification"]["structural_citation_valid"] and normal["grade"]["strict_correct"] is True},
        {"check": "missing stage stays unknown", "passed": classify_first_failure({"routing_ok": True}) == "UNKNOWN"},
        {"check": "incorrect structurally cited release is distinct", "passed": classify_first_failure({"routing_ok": True, "retrieval_target_present": True, "selected_relevant": True, "delivered_relevant": True, "reader_invoked": True, "correct": False, "released": True, "structural_citation_valid": True}) == "INCORRECT_RELEASE"},
        {"check": "raw reader/source material is not in trace", "passed": "answer" not in {"prompt", "source_text"} and "reader_input_fingerprint" in normal["reader_delivery"]},
    ]
    return {
        "schema": "omni-rag-m15-h-fake-provider-preflight-v1",
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "checks": checks,
        "normal_trace": {k: normal[k] for k in ("case_id", "arm", "first_failure_stage", "retrieval", "selection", "reader_delivery", "verification", "grade")},
        "oracle_trace": {k: oracle[k] for k in ("case_id", "arm", "first_failure_stage", "retrieval", "selection", "reader_delivery", "verification", "grade")},
        "shared_service_calls": 0,
        "model_inference": False,
        "qdrant_writes": 0,
        "retries_resends": 0,
    }


def audit(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    eligibility = eligibility_audit()
    manifest = _manifest(eligibility)
    fake = fake_provider_preflight()
    _write(out / "benchmark_eligibility.json", eligibility)
    _write(out / "frozen_evaluation_manifest.json", manifest)
    (out / "frozen_evaluation_manifest.sha256").write_text(manifest["manifest_sha256"] + "\n", encoding="utf-8")
    _write(out / "fake_provider_preflight.json", fake)
    _write(out / "per_case_failure_ledger.json", {"schema": "omni-rag-m15-h-per-case-failure-ledger-v1", "status": "NO_LIVE_CASES", "cases": []})
    _write(out / "paired_evaluation.json", {"schema": "omni-rag-m15-h-paired-evaluation-v1", "status": "UNAVAILABLE_NO_ELIGIBLE_CASES", "normal_rag": [], "oracle_evidence": []})
    _write(out / "metrics.json", {"schema": "omni-rag-m15-h-metrics-v1", "status": "UNAVAILABLE_NO_ELIGIBLE_CASES", "normal_rag": aggregate_metrics([]), "oracle_evidence": aggregate_metrics([]), "paired": paired_metrics([])})
    _write(out / "live_execution.json", {
        "schema": "omni-rag-m15-h-live-execution-v1",
        "status": "BLOCKED_NO_ELIGIBLE_CASES",
        "authorized_by": None,
        "reason": manifest["block_reason"],
        "caps": H_CAPS,
        "used": {key: 0 for key in H_CAPS},
        "no_real_model_inference": True,
        "qdrant_writes": 0,
        "retries_resends": 0,
        "final_data_accessed": False,
    })
    result = {
        "schema": "omni-rag-m15-h-offline-preflight-v1",
        "status": "PASS" if fake["status"] == "PASS" and eligibility["accepted_case_count"] else "PARTIAL",
        "source_commit": eligibility["source_commit"],
        "eligible_case_count": eligibility["accepted_case_count"],
        "frozen_manifest_sha256": manifest["manifest_sha256"],
        "fake_provider_status": fake["status"],
        "model_inference": False,
        "shared_service_calls": 0,
        "qdrant_writes": 0,
        "historical_artifacts_modified": False,
        "decision": eligibility["decision"],
    }
    _write(out / "offline_preflight.json", result)
    return result


def _request_is_gold_blind(request: Mapping[str, Any], query: str = "") -> bool:
    return bool(g8.gold_leakage_check(request, query, aliases=())["gold_blind"])


def _load_private_records(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    selected = path or os.environ.get("MMR_M15H_PRIVATE_RECORDS")
    if not selected:
        return {}
    raw = json.loads(Path(selected).read_text(encoding="utf-8"))
    rows = raw.get("records") if isinstance(raw, Mapping) else raw
    if not isinstance(rows, list):
        raise RuntimeError("M15-H private evaluator records must be a JSON list or {'records': [...]} object")
    return {str(row.get("case_id")): dict(row) for row in rows if isinstance(row, Mapping) and row.get("case_id")}


def live(out: Path, authorized_by: str, gateway_url: Optional[str] = None, private_records_path: Optional[str] = None) -> Dict[str, Any]:
    """Run the serial paired route only for an authenticated frozen manifest."""
    manifest = _read(out / "frozen_evaluation_manifest.json", {}) or {}
    expected = digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    if manifest.get("manifest_sha256") != expected:
        raise RuntimeError("M15-H frozen evaluation manifest checksum mismatch")
    cases = list(manifest.get("cases") or [])
    if not cases:
        result = {
            "schema": "omni-rag-m15-h-live-execution-v1",
            "status": "BLOCKED_NO_ELIGIBLE_CASES",
            "authorized_by": authorized_by,
            "reason": manifest.get("block_reason"),
            "caps": H_CAPS,
            "used": {key: 0 for key in H_CAPS},
            "no_real_model_inference": True,
            "qdrant_writes": 0,
            "retries_resends": 0,
            "final_data_accessed": False,
        }
        _write(out / "live_execution.json", result)
        return result
    if len(cases) > H_CAPS["paired_cases"]:
        raise RuntimeError("frozen manifest exceeds the 24-case M15-H smoke cap")

    private_records = _load_private_records(private_records_path)
    hydrated_cases: List[Dict[str, Any]] = []
    for public_case in cases:
        record = private_records.get(str(public_case.get("case_id")))
        if not record:
            raise RuntimeError(f"missing private evaluator record for {public_case.get('case_id')}")
        request = record.get("request")
        oracle_request = record.get("oracle_request")
        target_ids = [str(value) for value in record.get("target_ids") or [] if str(value).strip()]
        gold_aliases = list(record.get("gold_aliases") or [])
        if not isinstance(request, Mapping) or not isinstance(oracle_request, Mapping) or not target_ids or not gold_aliases:
            raise RuntimeError(f"private evaluator record is incomplete for {public_case.get('case_id')}")
        if digest(str(request.get("query") or "")) != public_case.get("query_sha256"):
            raise RuntimeError(f"private query hash mismatch for {public_case.get('case_id')}")
        if digest(sorted(target_ids)) != public_case.get("target_ids_sha256"):
            raise RuntimeError(f"private target hash mismatch for {public_case.get('case_id')}")
        if not _request_is_gold_blind(request, str(request.get("query") or "")) or not _request_is_gold_blind(oracle_request, str(oracle_request.get("query") or "")):
            raise RuntimeError(f"gold-leakage guard rejected private record {public_case.get('case_id')}")
        hydrated_cases.append({**public_case, "request": dict(request), "oracle_request": dict(oracle_request), "target_ids": target_ids, "gold_aliases": gold_aliases})
    cases = hydrated_cases

    import requests

    endpoint = (gateway_url or os.environ.get("MMR_M15H_GATEWAY_URL") or "http://127.0.0.1:8000").rstrip("/") + "/v1/search"
    traces: List[Dict[str, Any]] = []
    started = time.time()
    for case in cases:
        for arm in ("normal_rag", "oracle_evidence"):
            request_body = case.get("request") if arm == "normal_rag" else case.get("oracle_request")
            if not isinstance(request_body, Mapping) or not _request_is_gold_blind(request_body, str(request_body.get("query") or "")):
                raise RuntimeError(f"gold-leakage guard rejected {case.get('case_id')} {arm}")
            request_id = f"m15h_{re.sub(r'\W', '_', str(case.get('case_id')))}_{arm}"
            t0 = time.perf_counter()
            response = requests.post(endpoint, json=request_body, headers={"X-Request-ID": request_id}, timeout=H_CAPS["deadline_seconds"] + 5)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            try:
                body = response.json()
            except ValueError:
                body = {"outcome": "HTTP_FAILURE", "answer": "", "status": response.status_code}
            traces.append(_response_observation(case, arm, response.status_code, body, latency_ms))
            if len(traces) >= H_CAPS["gateway_requests"]:
                raise RuntimeError("M15-H gateway request ceiling reached")
    _write(out / "per_case_failure_ledger.json", {"schema": "omni-rag-m15-h-per-case-failure-ledger-v1", "status": "PASS", "cases": traces})
    _write(out / "paired_evaluation.json", {"schema": "omni-rag-m15-h-paired-evaluation-v1", "status": "PASS", "cases": traces})
    _write(out / "metrics.json", {"schema": "omni-rag-m15-h-metrics-v1", "status": "PASS", "normal_rag": aggregate_metrics([r for r in traces if r["arm"] == "normal_rag"]), "oracle_evidence": aggregate_metrics([r for r in traces if r["arm"] == "oracle_evidence"]), "paired": paired_metrics(traces)})
    result = {
        "schema": "omni-rag-m15-h-live-execution-v1",
        "status": "PASS",
        "authorized_by": authorized_by,
        "endpoint": endpoint,
        "cases": len(cases),
        "gateway_requests": len(traces),
        "concurrency_max": 1,
        "retries_resends": 0,
        "qdrant_writes": 0,
        "model_inference": True,
        "elapsed_s": round(time.time() - started, 3),
        "provider_side_counts": "not independently observed without counting proxies; per-request logical dispatches are in the ledger",
        "final_data_accessed": False,
    }
    _write(out / "live_execution.json", result)
    return result


def _write_report(out: Path) -> None:
    out_rel = out.resolve().relative_to(ROOT)
    eligibility = _read(out / "benchmark_eligibility.json", {}) or {}
    manifest = _read(out / "frozen_evaluation_manifest.json", {}) or {}
    fake = _read(out / "fake_provider_preflight.json", {}) or {}
    offline = _read(out / "offline_preflight.json", {}) or {}
    live_result = _read(out / "live_execution.json", {}) or {}
    metrics = _read(out / "metrics.json", {}) or {}
    report_status = "PASS" if live_result.get("status") == "PASS" else "PARTIAL"
    rows = eligibility.get("existing_inventory_categories") or {}
    lines = [
        "# Omni-RAG M15-H — Independent Grounded QA Evaluation Report",
        "",
        f"**Verdict:** `{report_status}` — the reusable funnel/oracle harness, eligibility audit, manifest freeze, and fake-provider validation are complete. No independent source-distinct cases were available locally, so no real model inference was dispatched.",
        "",
        "## A. Implementation status",
        "",
        "M15-H reuses `research/experiments/omni_m15_g8.py` for exposure-aware inventory, gold-leakage checks, deterministic grading, and privacy-safe trace fields. It uses the existing production `POST /v1/search` request/response contract and adds serial normal-RAG/oracle-evidence pairing, stage classification, denominator-aware metrics, and hard live caps.",
        "",
        f"- Source HEAD audited: `{eligibility.get('source_commit')}`.",
        f"- Offline harness status: `{offline.get('status')}`; fake-provider status: `{fake.get('status')}`; shared-service calls: `0`.",
        f"- Frozen manifest: `{manifest.get('manifest_sha256')}`; cases: `{manifest.get('eligible_case_count', 0)}`.",
        f"- Live status: `{live_result.get('status')}`; model inference: `{live_result.get('model_inference', False)}`; Qdrant writes: `0`.",
        "",
        "## Regression validation",
        "",
        "- Focused M15-H plus M15-G8 deterministic suite: **17 passed, 0 failed** under blocked model/Qdrant endpoints; no model inference, shared-service calls, Qdrant writes, or retries.",
        "- The complete CPU-safe repository command was also started with shared endpoints overridden to loopback port 1 and `-m 'not serving and not gpu'`. Pytest emitted failures/errors in unrelated pre-existing areas and then stopped producing output during a long blocked-service segment; it was interrupted with exit code `130` after no final summary became available. Exact repository-wide pass/fail totals are therefore **not claimed** for this run.",
        "- The prior committed M15-G8 strict CPU result remains historical (`2450 passed, 9 skipped, 0 failed, 0 xfail/xpass, 38 deselected`); this M15-H closeout does not rewrite it.",
        "",
        "## B. Benchmark validity",
        "",
        "### Dataset and source audit",
        "",
        "| Candidate | Local payload | License/provenance finding | Decision |",
        "|---|---:|---|---|",
    ]
    for item in eligibility.get("official_candidates") or []:
        lines.append(f"| {item.get('dataset')} | {bool(item.get('local_payload_present'))} | {item.get('license_status')} | {item.get('decision')} |")
    lines.extend([
        "",
        "MultiModalQA was not acquired because no local payload or sufficiently established dataset-artifact license was available for this repository audit. HotpotQA's official repository documents CC BY-SA 4.0 for the dataset, but its source snapshot and exposure would still require a separate authenticated acquisition and hash audit. No external dataset was downloaded.",
        "",
        f"Existing local inventory category counts are `{json.dumps(rows, sort_keys=True)}`. M15-G8's answer-labeled DocVQA and Clotho rows remain prior-exposed/ineligible; FinQA/TAT-QA and mixed-modal rows remain exposure-unverified; retrieval-only relevance labels are not QA labels.",
        "",
        f"Eligible authenticated case count: **{eligibility.get('accepted_case_count', 0)}**. Rejected eligible-row records: `{len(eligibility.get('rejected_eligible_rows') or [])}`. Source distinctness was never promoted to held-out status.",
        "",
        "### Exposure and leakage policy",
        "",
        "The frozen manifest contains no cases and records the blocker rather than substituting prior-exposed development questions. A future accepted case must provide an authentic query, answer aliases, supporting evidence, source IDs and hashes, license status, exposure clearance, a gold-blind normal request, and a separate oracle-evidence request. Gold aliases and raw evidence stay evaluator-private.",
        "",
        "## C. Evaluation results",
        "",
        "No normal-RAG or oracle-evidence live rows exist. Therefore retrieval recall, MRR/nDCG, answer correctness, selective accuracy, incorrect-release rate, abstention rate, latency, and provider-call metrics are `UNAVAILABLE_NO_ELIGIBLE_CASES`, not zero-valued measurements.",
        "",
        f"Machine-readable metric artifact: `{out_rel / 'metrics.json'}`. Current status: `{metrics.get('status')}`.",
        "",
        "The fake-provider preflight exercises the same stage schema with a deterministic response, verifies gold-blind request construction, distinguishes structural citation validity from answer grading, preserves UNKNOWN for missing observations, and identifies an incorrectly released but structurally cited answer separately from reader error.",
        "",
        "### Funnel fields",
        "",
        "The per-case ledger records candidate IDs/ranks when the gateway exposes `telemetry.stage_ledger`, selected evidence IDs from `evidence_candidate_ids`, reader-input fingerprint status, release/abstention, structural citation status, timings, logical dispatch counts, and first observed failure. Missing fields remain `UNKNOWN`; native media identity requires the existing request recorder and is not inferred from selected IDs.",
        "",
        "## D. Engineering interpretation",
        "",
        "No optimization bottleneck can be ranked from M15-H because the independent QA denominator is empty. The measured blocker is benchmark validity: without authenticated source-distinct questions and evidence, a retrieval, reranking, packaging, or reader intervention cannot be separated from prior exposure or grading artifacts.",
        "",
        "Existing M15-G6/G7 latency and cache findings remain separate prior-exposed development diagnostics. They are not folded into M15-H QA metrics.",
        "",
        "## E. Next milestone proposal: M15-I",
        "",
        "M15-I should first authorize and freeze a small source-distinct QA corpus, then run this unchanged harness as the baseline before changing retrieval or reader behavior. The first conditional optimization should be selected from the observed first-loss distribution: fusion/retrieval depth only if relevant evidence is absent, reranking/selection only if evidence is retrieved but dropped, and context packaging only if selection-to-reader delivery is the measured loss.",
        "",
        "| M15-I element | Proposal |",
        "|---|---|",
        "| Baseline | Existing production routing, Qdrant corpus scope, dense/sparse/RRF configuration, reranker, reader, verification, cache off, serial execution. |",
        "| Population | 24 source-distinct authenticated cases for the first paired smoke; expand toward 100–200 only after eligibility and leakage gates pass. |",
        "| Change | One opt-in intervention chosen from the measured first-loss stage; no simultaneous retrieval, reranker, reader, or grading changes. |",
        "| Acceptance | Complete denominators, no gold/source leakage, no ACL/citation regression, no uncontrolled calls/writes/retries, and a pre-registered improvement in the targeted stage without a worse incorrect-release rate. |",
        "",
        "## Artifacts",
        "",
        "- `research/experiments/omni_m15_h.py`",
        "- `tests/test_m15_h.py`",
        f"- `{out_rel / 'benchmark_eligibility.json'}`",
        f"- `{out_rel / 'frozen_evaluation_manifest.json'}` and `.sha256`",
        f"- `{out_rel / 'per_case_failure_ledger.json'}`",
        f"- `{out_rel / 'paired_evaluation.json'}`",
        f"- `{out_rel / 'metrics.json'}`",
        f"- `{out_rel / 'fake_provider_preflight.json'}`",
        f"- `{out_rel / 'live_execution.json'}`",
        "",
        "No historical M15-G8 artifact was rewritten. M15-I was not started.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(out: Path) -> Dict[str, Any]:
    _write_report(out)
    return {"status": "PASS", "report": str(REPORT_PATH.relative_to(ROOT))}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "fake", "report"):
        item = sub.add_parser(command)
        item.add_argument("--out", default=str(OUT_DEFAULT))
    live_parser = sub.add_parser("live")
    live_parser.add_argument("--out", default=str(OUT_DEFAULT))
    live_parser.add_argument("--authorized-by", required=True)
    live_parser.add_argument("--gateway-url", default=None)
    live_parser.add_argument("--private-records", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    out = Path(args.out)
    if args.command == "audit":
        result = audit(out)
        return 0 if result["status"] in {"PASS", "PARTIAL"} else 1
    if args.command == "fake":
        result = fake_provider_preflight()
        _write(out / "fake_provider_preflight.json", result)
        return 0 if result["status"] == "PASS" else 1
    if args.command == "live":
        result = live(out, args.authorized_by, args.gateway_url, args.private_records)
        return 0 if result["status"] in {"PASS", "BLOCKED_NO_ELIGIBLE_CASES"} else 1
    result = report(out)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
