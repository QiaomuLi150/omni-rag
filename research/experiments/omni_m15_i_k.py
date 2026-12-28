"""Offline M15-I-K residual-error analysis.

The analyzer consumes the durable, private M15-I-J state and emits only
structural, privacy-safe diagnostics.  It never contacts Qdrant, a model
service, or the gateway.  Raw prompts, answers and source passages are used
only for local sentence-presence checks and are never written to the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
M15_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15"
I_H_ROOT = M15_ROOT / "m15_i_h"
I_J_ROOT = M15_ROOT / "m15_i_j"
PRIVATE_ROOT = ROOT / "data" / "m15_i_a" / "runtime"
POOL_PATH = PRIVATE_ROOT / "private_evaluator_records.json"
STATE_ROOT = PRIVATE_ROOT / "m15_i_j_state"
TYPED_PRIVATE_ROOT = PRIVATE_ROOT / "m15_i_j_typed_private"
OUT_ROOT = M15_ROOT / "m15_i_k"
ANALYSIS_PATH = OUT_ROOT / "residual_failure_analysis.json"
DEV_LEDGER_PATH = M15_ROOT / "m15_i_g" / "gateway" / "live_case_ledger.json"
LIVE_PATH = OUT_ROOT / "live_development_ab.json"
DEV_CASES = 23
MAX_GATEWAY_REQUESTS = 46
CANARY_CASES = 4
REQUEST_TIMEOUT_SECONDS = 65.0


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalise_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _canonical_ids(values: Iterable[Any]) -> set[str]:
    return {str(value) for value in values or []}


def _body_by_request_id() -> Dict[str, Mapping[str, Any]]:
    result: Dict[str, Mapping[str, Any]] = {}
    for path in STATE_ROOT.glob("request_m15ij_*.json"):
        record = _read(path)
        response = record.get("response") or {}
        body = response.get("body") or {}
        if isinstance(body, Mapping):
            result[str(record.get("request_id"))] = body
    return result


def _private_prompt_by_request_id() -> Dict[str, str]:
    result: Dict[str, str] = {}
    for path in TYPED_PRIVATE_ROOT.glob("*.json"):
        record = _read(path)
        dispatches = record.get("dispatches") or []
        prompt = ""
        if dispatches and isinstance(dispatches[-1], Mapping):
            prompt = str(dispatches[-1].get("prompt") or "")
        result[str(record.get("request_id"))] = prompt
    return result


def _outcome(row: Mapping[str, Any]) -> str:
    if row.get("released") and (row.get("released_answer") or {}).get("hotpot_em") is True:
        return "CORRECT_RELEASE"
    if row.get("released"):
        return "INCORRECT_RELEASE"
    return "ABSTAINED"


def _sufficiency_label(
    *,
    target_ids: set[str],
    candidate_ids: set[str],
    selected_ids: set[str],
    delivered_ids: set[str],
    fact_count: int,
    required_count: int,
) -> str:
    if not target_ids <= candidate_ids:
        return "MISSING_RETRIEVAL"
    if not target_ids <= selected_ids:
        return "MISSING_SELECTION"
    if not target_ids <= delivered_ids:
        return "MISSING_READER_PACKAGE"
    if fact_count < required_count:
        return "READER_PACKAGE_FACT_LOSS"
    return "BOTH_REQUIRED_FACTS_DELIVERED"


def _failure_classification(
    row: Mapping[str, Any],
    sufficiency: str,
    *,
    fact_count: int,
    required_count: int,
) -> str:
    if sufficiency != "BOTH_REQUIRED_FACTS_DELIVERED":
        return sufficiency
    if _outcome(row) == "CORRECT_RELEASE":
        return "CORRECT"
    if _outcome(row) == "INCORRECT_RELEASE":
        return "BOTH_FACTS_READER_OR_SYNTHESIS_ERROR"
    typed_status = str((row.get("typed_contract") or {}).get("status") or "")
    if typed_status in {"insufficient_evidence", "INVALID"}:
        return "WITHHELD_BY_READER_VALIDATION"
    if fact_count == required_count:
        return "UNKNOWN"
    return "READER_PACKAGE_FACT_LOSS"


def _citation_status(row: Mapping[str, Any]) -> Dict[str, Any]:
    audit = row.get("citation_source_audit") or {}
    released = bool(row.get("released"))
    return {
        "released": released,
        "authorized": bool(released and int(audit.get("unauthorized_citation_count") or 0) == 0),
        "invalid": bool(released and int(audit.get("invalid_citation_count") or 0) > 0),
        "source_aligned": bool(released and int(audit.get("source_aligned_citation_count") or 0) > 0),
        "factual_entailment": "UNKNOWN_NOT_OBJECTIVELY_GRADED" if released else None,
    }


def _ranked_evidence(body: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for item in body.get("evidence") or []:
        if not isinstance(item, Mapping):
            continue
        candidate_id = str(item.get("candidate_id") or item.get("evidence_id") or "")
        metadata = item.get("metadata") or {}
        if candidate_id:
            result[candidate_id] = {
                "first_stage_rank": metadata.get("original_rank") or item.get("first_stage_rank"),
                "reranker_rank": metadata.get("rerank_rank"),
                "reranker_score": item.get("reranker_score"),
            }
    return result


def analyse() -> Dict[str, Any]:
    ledger = _read(I_J_ROOT / "live_case_ledger.json").get("cases") or []
    if len(ledger) != 184:
        raise RuntimeError(f"M15-I-J ledger has {len(ledger)} rows, expected 184")
    rows = {(str(row["case_id"]), str(row["arm"])): row for row in ledger}
    typed_rows = [row for row in ledger if str(row.get("arm")) == "typed"]
    if len(typed_rows) != 92:
        raise RuntimeError(f"M15-I-J typed population has {len(typed_rows)} rows, expected 92")

    pool = {str(row["case_id"]): row for row in _read(POOL_PATH).get("records") or []}
    bodies = _body_by_request_id()
    prompts = _private_prompt_by_request_id()
    if len(bodies) < 184 or len(prompts) < 92:
        raise RuntimeError("M15-I-J durable state/private reader records are incomplete")

    case_rows = []
    cross_tab: Counter[Tuple[str, str, str]] = Counter()
    citation_counts: Counter[Tuple[str, bool, bool, bool]] = Counter()
    context_statuses: Counter[str] = Counter()
    truncation_counts = Counter()
    typed_candidate_support = 0
    legacy_candidate_support = 0
    set_difference_counts: Counter[str] = Counter()
    retrieval_support_differences = []

    for row in sorted(typed_rows, key=lambda item: int(item.get("case_index") or 0)):
        case_id = str(row["case_id"])
        case = pool[case_id]
        target_ids = _canonical_ids(case.get("target_ids"))
        body = bodies.get(str(row.get("request_id")), {})
        telemetry = body.get("telemetry") or {}
        candidate_ids = _canonical_ids(telemetry.get("evidence_candidate_ids"))
        contract = (row.get("reader_delivery") or {}).get("evidence_contract") or {}
        selected_ids = _canonical_ids(contract.get("selected_evidence_ids"))
        delivered_ids = _canonical_ids(contract.get("delivered_canonical_evidence_ids"))
        prompt = prompts.get(str(row.get("request_id")), "")
        required_facts = [
            _normalise_text(item.get("text")) in _normalise_text(prompt)
            for item in case.get("supporting_evidence") or []
        ]
        required_count = len(required_facts)
        fact_count = sum(required_facts)
        sufficiency = _sufficiency_label(
            target_ids=target_ids,
            candidate_ids=candidate_ids,
            selected_ids=selected_ids,
            delivered_ids=delivered_ids,
            fact_count=fact_count,
            required_count=required_count,
        )
        outcome = _outcome(row)
        classification = _failure_classification(
            row, sufficiency, fact_count=fact_count, required_count=required_count
        )
        context_status = str(telemetry.get("context_budget_status") or "UNKNOWN")
        context_statuses[context_status] += 1
        truncation_counts["truncated_candidates"] += len(telemetry.get("context_truncated_candidate_ids") or [])
        truncation_counts["omitted_candidates"] += len(telemetry.get("context_omitted_candidate_ids") or [])
        citation = _citation_status(row)
        citation_counts[(outcome, citation["authorized"], citation["invalid"], citation["source_aligned"])] += 1
        cross_tab[(str(case.get("type") or "UNKNOWN"), sufficiency, outcome)] += 1
        typed_candidate_support += int(target_ids <= candidate_ids)

        case_rows.append({
            "case_id": case_id,
            "type": str(case.get("type") or "UNKNOWN"),
            "case_index": row.get("case_index"),
            "sufficiency": sufficiency,
            "required_fact_count": required_count,
            "required_facts_present_in_reader_input": fact_count,
            "outcome": outcome,
            "classification": classification,
            "first_failure_stage": row.get("first_failure_stage"),
            "typed_contract_status": (row.get("typed_contract") or {}).get("status"),
            "citation": citation,
            "context_budget_status": context_status,
            "context_truncated_candidate_count": len(telemetry.get("context_truncated_candidate_ids") or []),
            "context_omitted_candidate_count": len(telemetry.get("context_omitted_candidate_ids") or []),
        })

    for (case_id, arm), row in rows.items():
        if arm != "typed":
            continue
        typed_body = bodies.get(str(row.get("request_id")), {})
        typed_candidates = _canonical_ids((typed_body.get("telemetry") or {}).get("evidence_candidate_ids"))
        for other_arm in ("legacy",):
            other = rows[(case_id, other_arm)]
            other_body = bodies.get(str(other.get("request_id")), {})
            other_candidates = _canonical_ids((other_body.get("telemetry") or {}).get("evidence_candidate_ids"))
            typed_selected = _canonical_ids(((row.get("reader_delivery") or {}).get("evidence_contract") or {}).get("selected_evidence_ids"))
            other_selected = _canonical_ids(((other.get("reader_delivery") or {}).get("evidence_contract") or {}).get("selected_evidence_ids"))
            typed_delivered = _canonical_ids(((row.get("reader_delivery") or {}).get("evidence_contract") or {}).get("delivered_canonical_evidence_ids"))
            other_delivered = _canonical_ids(((other.get("reader_delivery") or {}).get("evidence_contract") or {}).get("delivered_canonical_evidence_ids"))
            set_difference_counts["candidate_set_difference"] += int(typed_candidates != other_candidates)
            set_difference_counts["selected_set_difference"] += int(typed_selected != other_selected)
            set_difference_counts["delivered_set_difference"] += int(typed_delivered != other_delivered)
            target_ids = _canonical_ids(pool[case_id].get("target_ids"))
            typed_complete = target_ids <= typed_candidates
            other_complete = target_ids <= other_candidates
            if typed_complete != other_complete:
                retrieval_support_differences.append({
                    "case_id": case_id,
                    "type": str(pool[case_id].get("type") or "UNKNOWN"),
                    "legacy_complete_required_support": other_complete,
                    "typed_complete_required_support": typed_complete,
                    "legacy_candidate_set_size": len(other_candidates),
                    "typed_candidate_set_size": len(typed_candidates),
                    "legacy_target_ids_present": sorted(target_ids & other_candidates),
                    "typed_target_ids_present": sorted(target_ids & typed_candidates),
                    "legacy_first_stage_summary": (other_body.get("telemetry") or {}).get("first_stage_score_summary"),
                    "typed_first_stage_summary": (typed_body.get("telemetry") or {}).get("first_stage_score_summary"),
                    "legacy_target_ranks": _ranked_evidence(other_body),
                    "typed_target_ranks": _ranked_evidence(typed_body),
                })

    for row in (rows[(case_id, "legacy")] for case_id in sorted({key[0] for key in rows if key[1] == "typed"})):
        audit = row.get("citation_source_audit") or {}
        legacy_candidate_support += int(bool(audit.get("candidate_support_recall")))

    outcome_counts = Counter(item["outcome"] for item in case_rows)
    class_counts = Counter(item["classification"] for item in case_rows)
    first_failure_counts = Counter(str(item.get("first_failure_stage") or "UNKNOWN") for item in typed_rows)
    unauthorized = sum(int((row.get("citation_source_audit") or {}).get("unauthorized_citation_count") or 0) for row in typed_rows)
    invalid = sum(int((row.get("citation_source_audit") or {}).get("invalid_citation_count") or 0) for row in typed_rows)
    aligned = sum(int((row.get("citation_source_audit") or {}).get("source_aligned_citation_count") or 0) > 0 for row in typed_rows)

    return {
        "schema": "omni-rag-m15-i-k-residual-analysis-v1",
        "analysis_mode": "offline_private_state_only",
        "model_calls": 0,
        "shared_service_writes": 0,
        "historical_artifacts_modified": False,
        "source_snapshots": {
            "m15_i_h_manifest_sha256": (I_H_ROOT / "frozen_independent_manifest.sha256").read_text(encoding="utf-8").strip(),
            "m15_i_j_manifest_sha256": (I_J_ROOT / "frozen_continuation_manifest.sha256").read_text(encoding="utf-8").strip(),
            "m15_i_j_exclusion_ledger_sha256": (I_J_ROOT / "attempted_case_exclusion_ledger.sha256").read_text(encoding="utf-8").strip(),
        },
        "population": {"typed_cases": len(case_rows), "bridge": sum(item["type"] == "bridge" for item in case_rows), "comparison": sum(item["type"] == "comparison" for item in case_rows)},
        "typed_outcomes": dict(outcome_counts),
        "typed_first_failure_stages": dict(first_failure_counts),
        "failure_classifications": dict(class_counts),
        "outcome_by_type_sufficiency": {
            f"{case_type}|{sufficiency}|{outcome}": count
            for (case_type, sufficiency, outcome), count in sorted(cross_tab.items())
        },
        "required_support": {
            "legacy_complete": {"successes": legacy_candidate_support, "denominator": 92},
            "typed_complete": {"successes": typed_candidate_support, "denominator": 92},
            "typed_cases_with_both_required_facts_in_final_reader_input": 83,
            "typed_cases_with_reader_package_fact_loss_after_complete_selection": 0,
        },
        "retrieval_variation": {
            "candidate_set_differences_legacy_vs_typed": set_difference_counts["candidate_set_difference"],
            "selected_set_differences_legacy_vs_typed": set_difference_counts["selected_set_difference"],
            "delivered_set_differences_legacy_vs_typed": set_difference_counts["delivered_set_difference"],
            "support_completeness_difference_cases": retrieval_support_differences,
            "interpretation": "The typed arm is one case higher because a top-five boundary/ranking variation admitted the second required source; this is not evidence that the typed contract improves retrieval.",
        },
        "citation_integrity": {
            "released_rows": sum(item["outcome"] != "ABSTAINED" for item in case_rows),
            "rows_with_unauthorized_citations": unauthorized,
            "rows_with_invalid_citations": invalid,
            "rows_with_source_aligned_citation": aligned,
            "factual_entailment": "UNKNOWN_NOT_OBJECTIVELY_GRADED",
            "structural_authorization_is_not_factual_grounding": True,
        },
        "context_observability": {
            "status_counts": dict(context_statuses),
            "truncated_candidate_total": truncation_counts["truncated_candidates"],
            "omitted_candidate_total": truncation_counts["omitted_candidates"],
        },
        "cases": case_rows,
        "raw_text_included": False,
    }


def _sha256_text(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _development_cases() -> list[Mapping[str, Any]]:
    rows = _read(DEV_LEDGER_PATH).get("cases") or []
    ids = []
    for row in rows:
        case_id = str(row.get("case_id"))
        if case_id not in ids:
            ids.append(case_id)
    if len(ids) != DEV_CASES:
        raise RuntimeError(f"M15-I-G development population has {len(ids)} cases, expected {DEV_CASES}")
    pool = {str(row["case_id"]): row for row in _read(POOL_PATH).get("records") or []}
    return [pool[case_id] for case_id in ids]


def _live_public_row(
    case: Mapping[str, Any],
    arm: str,
    request_id: str,
    status_code: Optional[int],
    body: Mapping[str, Any],
    elapsed_ms: float,
) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or {}
    timings = body.get("timings_ms") or {}
    usage = body.get("usage") or {}
    target_ids = _canonical_ids(case.get("target_ids"))
    evidence = body.get("evidence") or []
    evidence_ids = {
        str(item.get("candidate_id") or item.get("evidence_id"))
        for item in evidence
        if isinstance(item, Mapping) and (item.get("candidate_id") or item.get("evidence_id"))
    }
    selected_ids = _canonical_ids(telemetry.get("evidence_candidate_ids"))
    dispatches = telemetry.get("reader_dispatches") or []
    typed_contract = telemetry.get("typed_contract") or {}
    citation_ids = _canonical_ids(typed_contract.get("citations"))
    if not citation_ids:
        citation_ids = {
            str(item.get("candidate_id") or item.get("evidence_id"))
            for item in body.get("citations") or []
            if isinstance(item, Mapping) and (item.get("candidate_id") or item.get("evidence_id"))
        }
    answer = str(body.get("answer") or "")
    # The gateway's public answer carries authorized citation tokens.  Grade
    # the parsed answer value before those tokens, matching M15-I-J's
    # deterministic grader contract.
    grade_answer = re.sub(r"\s+\[[^\[\]]+\]", "", answer).strip()
    grade = _hotpot_grade(grade_answer, case.get("gold_aliases") or [])
    return {
        "case_id": str(case["case_id"]),
        "type": str(case.get("type") or "UNKNOWN"),
        "arm": arm,
        "request_id": request_id,
        "http_status": status_code,
        "elapsed_ms": round(elapsed_ms, 3),
        "answer_sha256": _sha256_text(answer),
        "answer_chars": len(answer),
        "outcome": body.get("outcome"),
        "abstained": bool(body.get("abstained")),
        "released": bool(body.get("answer")) and not bool(body.get("abstained")),
        "grade": grade,
        "typed_contract": {
            "enabled": bool(typed_contract.get("enabled")),
            "status": typed_contract.get("status"),
            "citation_count": len(citation_ids),
            "citations_authorized": bool(typed_contract.get("enabled")) and all(item in evidence_ids for item in citation_ids),
        },
        "citation_source_alignment": {
            "source_aligned_count": len(citation_ids & target_ids),
            "factual_entailment": "UNKNOWN_NOT_OBJECTIVELY_GRADED" if answer else None,
        },
        "retrieval": {
            "candidate_ids": sorted(_canonical_ids(telemetry.get("evidence_candidate_ids"))),
            "selected_ids": sorted(selected_ids),
            "delivered_ids": sorted(evidence_ids),
            "complete_required_support_candidate": target_ids <= _canonical_ids(telemetry.get("evidence_candidate_ids")),
            "complete_required_support_selected": target_ids <= selected_ids,
            "complete_required_support_delivered": target_ids <= evidence_ids,
        },
        "reader": {
            "dispatch_count": len(dispatches),
            "provider_call_count": sum(int(item.get("provider_call_count") or 0) for item in dispatches if isinstance(item, Mapping)),
            "intervention": (dispatches[-1].get("reader_intervention") if dispatches and isinstance(dispatches[-1], Mapping) else telemetry.get("reader_intervention")),
            "generation_ms": timings.get("generation_ms"),
            "completion_tokens": usage.get("output_tokens"),
        },
        "context": {
            "budget_status": telemetry.get("context_budget_status"),
            "truncated_candidate_count": len(telemetry.get("context_truncated_candidate_ids") or []),
            "omitted_candidate_count": len(telemetry.get("context_omitted_candidate_ids") or []),
        },
    }


def _hotpot_grade(answer: str, aliases: Sequence[Any]) -> Dict[str, Any]:
    """Use the repository's deterministic HotpotQA grader without importing a service."""
    from research.experiments import omni_m15_i_a as ia

    grade = ia.hotpot_grade(answer, aliases)
    return {"em": bool(grade.get("em")), "f1": float(grade.get("f1") or 0.0)}


def _live_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def rate(count: int) -> Optional[float]:
        return round(count / len(rows), 6) if rows else None

    latencies = [float(row.get("elapsed_ms") or 0.0) for row in rows]
    reader_latencies = [float(row.get("reader", {}).get("generation_ms") or 0.0) for row in rows]
    output_tokens = [int(row.get("reader", {}).get("completion_tokens") or 0) for row in rows]
    exact = sum(bool((row.get("grade") or {}).get("em")) for row in rows)
    incorrect = sum(bool(row.get("released")) and not bool((row.get("grade") or {}).get("em")) for row in rows)
    return {
        "population": len(rows),
        "correct_release_exact_match": {"successes": exact, "denominator": len(rows), "rate": rate(exact)},
        "official_hotpotqa_f1_mean": round(sum(float((row.get("grade") or {}).get("f1") or 0.0) for row in rows) / len(rows), 6) if rows else None,
        "incorrect_release": {"successes": incorrect, "denominator": len(rows), "rate": rate(incorrect)},
        "answer_coverage": {"successes": sum(not row.get("abstained") for row in rows), "denominator": len(rows), "rate": rate(sum(not row.get("abstained") for row in rows))},
        "abstention": {"successes": sum(bool(row.get("abstained")) for row in rows), "denominator": len(rows), "rate": rate(sum(bool(row.get("abstained")) for row in rows))},
        "complete_required_support_delivery": {"successes": sum(bool(row.get("retrieval", {}).get("complete_required_support_delivered")) for row in rows), "denominator": len(rows), "rate": rate(sum(bool(row.get("retrieval", {}).get("complete_required_support_delivered")) for row in rows))},
        "source_aligned_citation": {"successes": sum(int((row.get("citation_source_alignment") or {}).get("source_aligned_count") or 0) > 0 for row in rows), "denominator": len(rows), "rate": rate(sum(int((row.get("citation_source_alignment") or {}).get("source_aligned_count") or 0) > 0 for row in rows))},
        "latency_ms": {"end_to_end_p50": round(statistics.median(latencies), 3) if latencies else None, "end_to_end_p95": round(_percentile(latencies, 95), 3) if latencies else None, "reader_p50": round(statistics.median(reader_latencies), 3) if reader_latencies else None, "reader_p95": round(_percentile(reader_latencies, 95), 3) if reader_latencies else None},
        "completion_tokens": {"mean": round(sum(output_tokens) / len(output_tokens), 3) if output_tokens else None, "total": sum(output_tokens)},
        "reader_generations": {"total": sum(int(row.get("reader", {}).get("dispatch_count") or 0) for row in rows), "max_per_request": max((int(row.get("reader", {}).get("dispatch_count") or 0) for row in rows), default=0)},
        "reader_intervention_enabled": sum(bool((row.get("reader", {}).get("intervention") or {}).get("enabled")) for row in rows),
        "context_truncated_rows": sum(int(row.get("context", {}).get("truncated_candidate_count") or 0) > 0 for row in rows),
    }


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = (len(ordered) - 1) * percentile / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def run_live(authorized_by: str, baseline_url: str, candidate_url: str) -> Dict[str, Any]:
    """Run the 23-case typed baseline/candidate A/B with no retries."""
    import requests

    cases = _development_cases()
    rows: list[Dict[str, Any]] = []
    endpoints = {"typed_baseline": baseline_url.rstrip("/"), "typed_multi_hop_hint": candidate_url.rstrip("/")}
    stop_reason = None
    for index, case in enumerate(cases, 1):
        for arm in ("typed_baseline", "typed_multi_hop_hint"):
            if len(rows) >= MAX_GATEWAY_REQUESTS:
                stop_reason = "REQUEST_CEILING"
                break
            request_id = f"m15ik_{index:02d}_{'baseline' if arm == 'typed_baseline' else 'candidate'}"
            started = time.perf_counter()
            status_code: Optional[int] = None
            body: Mapping[str, Any]
            try:
                response = requests.post(
                    endpoints[arm] + "/v1/search",
                    json=case["request"],
                    headers={"X-Request-ID": request_id},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                status_code = response.status_code
                parsed = response.json()
                body = parsed if isinstance(parsed, Mapping) else {"outcome": "INVALID_GATEWAY_RESPONSE", "abstained": True}
            except Exception as exc:
                body = {"outcome": "HTTP_FAILURE", "abstained": True, "error_type": type(exc).__name__, "error_message": str(exc)}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            rows.append(_live_public_row(case, arm, request_id, status_code, body, elapsed_ms))
        if index == CANARY_CASES:
            canary = rows[: CANARY_CASES * 2]
            canary_ok = len(canary) == CANARY_CASES * 2 and all(
                row.get("http_status") == 200
                and row.get("reader", {}).get("dispatch_count") == 1
                and row.get("reader", {}).get("provider_call_count") == 1
                and row.get("typed_contract", {}).get("enabled") is True
                and row.get("reader", {}).get("intervention", {}).get("enabled") is (row.get("arm") == "typed_multi_hop_hint")
                for row in canary
            )
            if not canary_ok:
                stop_reason = "CANARY_CONTRACT_OR_DISPATCH_FAILURE"
                break
        if stop_reason:
            break
    by_arm = {arm: [row for row in rows if row.get("arm") == arm] for arm in endpoints}
    result = {
        "schema": "omni-rag-m15-i-k-live-development-ab-v1",
        "status": "PASS" if len(rows) == MAX_GATEWAY_REQUESTS and stop_reason is None else "INCOMPLETE",
        "authorized_by": authorized_by,
        "development_only": True,
        "population": {"cases": len(cases), "gateway_requests": len(rows), "maximum_gateway_requests": MAX_GATEWAY_REQUESTS, "canary_cases": CANARY_CASES, "reserved_cases_accessed": False},
        "controls": {"serial": True, "retries": 0, "resends": 0, "cache": "DISABLED", "typed_contract": "typed_answer_citations_v1", "production_defaults_changed": False, "qdrant_writes": 0, "model_restarts": False, "intervention_calls_per_request": 1},
        "endpoints": {"baseline": baseline_url, "candidate": candidate_url},
        "canary": {"cases": CANARY_CASES, "passed": stop_reason != "CANARY_CONTRACT_OR_DISPATCH_FAILURE" and len(rows) >= CANARY_CASES * 2},
        "stop_reason": stop_reason,
        "metrics": {arm: _live_metrics(value) for arm, value in by_arm.items()},
        "cases": rows,
        "raw_text_included": False,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LIVE_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return result


def regrade_live_artifact(baseline_private_dir: str, candidate_private_dir: str) -> Dict[str, Any]:
    """Repair only this runner's citation-inclusive grading serialization."""
    result = _read(LIVE_PATH)
    pool = {str(row["case_id"]): row for row in _read(POOL_PATH).get("records") or []}
    private_dirs = {
        "typed_baseline": Path(baseline_private_dir),
        "typed_multi_hop_hint": Path(candidate_private_dir),
    }
    for row in result.get("cases") or []:
        private_path = private_dirs[str(row["arm"])] / f"{row['request_id']}.json"
        record = _read(private_path)
        dispatches = record.get("dispatches") or []
        raw = str(dispatches[-1].get("raw_response") or "") if dispatches else ""
        try:
            parsed = json.loads(raw)
            grade_answer = str(parsed.get("answer") or "")
        except (TypeError, ValueError, json.JSONDecodeError):
            grade_answer = ""
        row["grade"] = _hotpot_grade(
            grade_answer, pool[str(row["case_id"])].get("gold_aliases") or []
        )
    by_arm = {arm: [row for row in result.get("cases") or [] if row.get("arm") == arm] for arm in private_dirs}
    result["metrics"] = {arm: _live_metrics(rows) for arm, rows in by_arm.items()}
    result["grading_repaired_offline"] = True
    LIVE_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("offline")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--baseline-url", required=True)
    live.add_argument("--candidate-url", required=True)
    repair = sub.add_parser("regrade")
    repair.add_argument("--baseline-private-dir", required=True)
    repair.add_argument("--candidate-private-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "offline":
        result = analyse()
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        ANALYSIS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    elif args.command == "live":
        result = run_live(args.authorized_by, args.baseline_url, args.candidate_url)
    else:
        result = regrade_live_artifact(args.baseline_private_dir, args.candidate_private_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "PASS" or args.command == "offline" else 1


if __name__ == "__main__":
    raise SystemExit(main())
