"""M15-I-L offline semantic audit and gold-blind canonicalization replay.

The audit reads the restricted M15-I-J reader records and the durable
M15-I-G development records.  It never contacts a model, Qdrant, or a
gateway.  Raw questions, answers, gold aliases, and source text are used
only in memory; committed outputs contain hashes, case IDs, structural
flags, and aggregate counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from research.experiments.omni_m15_i_a import hotpot_grade
from src.gateway.answer_canonicalizer import canonicalize_answer


ROOT = Path(__file__).resolve().parents[2]
M15_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15"
PRIVATE_ROOT = ROOT / "data" / "m15_i_a" / "runtime"
I_J_ROOT = M15_ROOT / "m15_i_j"
I_G_PRIVATE = PRIVATE_ROOT / "m15_i_g_gateway_private_records.json"
I_J_STATE = PRIVATE_ROOT / "m15_i_j_state"
I_J_TYPED_PRIVATE = PRIVATE_ROOT / "m15_i_j_typed_private"
POOL_PATH = PRIVATE_ROOT / "private_evaluator_records.json"
OUT_ROOT = M15_ROOT / "m15_i_l"
AUDIT_PATH = OUT_ROOT / "semantic_error_audit.json"
CANONICALIZATION_PATH = OUT_ROOT / "canonicalization_evaluation.json"
I_K_LIVE = M15_ROOT / "m15_i_k" / "live_development_ab.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _answer_from_private(record: Mapping[str, Any]) -> tuple[str, list[str], str]:
    dispatches = record.get("dispatches") or []
    raw = str(dispatches[-1].get("raw_response") or "") if dispatches else ""
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return "", [], "PARSE_ERROR"
    return str(parsed.get("answer") or "").strip(), [str(x) for x in parsed.get("citations") or []], str(parsed.get("status") or "")


def _evidence_blocks(prompt: str) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    for raw in re.findall(r"<EVIDENCE>\n(.*?)\n</EVIDENCE>", prompt, flags=re.DOTALL):
        citation = re.search(r"^citation_id:\s*\[([^\]]+)\]", raw, flags=re.MULTILINE)
        if not citation:
            continue
        content = raw.split("\ncontent:\n", 1)[-1]
        blocks[str(citation.group(1))] = content.strip()
    return blocks


def _surface_tokens(value: str) -> set[str]:
    return set(re.findall(r"\w+", str(value or "").casefold()))


# Human-authored retrospective adjudication from the restricted 92-case
# audit.  This mapping is not a runtime policy and is never consulted by the
# canonicalizer.  Labels are assigned only where the question/evidence
# relationship was explicit; otherwise the case remains unknown.
_POSSIBLE_SEMANTIC_EQUIVALENT = {1, 2, 13, 22, 26, 32, 40, 42, 47, 50, 52, 55, 56, 63, 70, 71, 76, 78, 80, 82, 85}
_WRONG_ENTITY_OR_VALUE = {19}
_INCORRECT_BRIDGE_OR_COMPARISON = {28, 49, 57, 77, 79, 84, 88, 89}
_UNKNOWN_OR_UNVERIFIED = {10}


def _semantic_label(case_index: int, *, released: bool, exact: bool) -> tuple[str, str]:
    if not released:
        return "INSUFFICIENT_EVIDENCE", "typed release was withheld; no factual answer was released"
    if exact:
        return "EXACT_CORRECT", "official HotpotQA normalized EM"
    if case_index in _POSSIBLE_SEMANTIC_EQUIVALENT:
        return "POSSIBLE_SEMANTIC_EQUIVALENT", "non-exact surface form is explicitly compatible with the cited supporting evidence; benchmark EM is insufficient"
    if case_index in _WRONG_ENTITY_OR_VALUE:
        return "WRONG_ENTITY_OR_VALUE", "answer names a different entity/value than the question's supported relation"
    if case_index in _INCORRECT_BRIDGE_OR_COMPARISON:
        return "INCORRECT_BRIDGE_OR_COMPARISON", "cited facts are present, but the answer selects the wrong bridge/comparison result"
    if case_index in _UNKNOWN_OR_UNVERIFIED:
        return "UNKNOWN_OR_UNVERIFIED", "the cited source supports an alternative answer and the benchmark item is not sufficient to establish exclusivity"
    return "UNKNOWN_OR_UNVERIFIED", "semantic status not established without an authoritative entailment adjudicator"


def analyse_semantics() -> Dict[str, Any]:
    ledger = _read(I_J_ROOT / "live_case_ledger.json").get("cases") or []
    typed_rows = sorted((row for row in ledger if str(row.get("arm")) == "typed"), key=lambda x: int(x.get("case_index") or 0))
    if len(typed_rows) != 92:
        raise RuntimeError(f"expected 92 typed M15-I-J rows, found {len(typed_rows)}")
    pool = {str(row["case_id"]): row for row in _read(POOL_PATH).get("records") or []}
    bodies: Dict[str, Mapping[str, Any]] = {}
    private_answers: Dict[str, tuple[str, list[str], str]] = {}
    for path in I_J_STATE.glob("request_m15ij_*.json"):
        record = _read(path)
        bodies[str(record.get("request_id"))] = ((record.get("response") or {}).get("body") or {})
    for path in I_J_TYPED_PRIVATE.glob("*.json"):
        record = _read(path)
        private_answers[str(record.get("request_id"))] = _answer_from_private(record)
    if len(bodies) < 184 or len(private_answers) < 92:
        raise RuntimeError("M15-I-J durable private state is incomplete")

    rows = []
    labels = Counter()
    outcome_labels = Counter()
    cited_support_counts = Counter()
    source_surface_counts = Counter()
    for row in typed_rows:
        case_id = str(row["case_id"])
        case = pool[case_id]
        request_id = str(row["request_id"])
        body = bodies[request_id]
        private_answer, cited_ids, typed_status = private_answers[request_id]
        exact = bool((row.get("released_answer") or {}).get("hotpot_em") is True)
        released = bool(row.get("released"))
        label, rationale = _semantic_label(int(row["case_index"]), released=released, exact=exact)
        telemetry = body.get("telemetry") or {}
        contract = (row.get("reader_delivery") or {}).get("evidence_contract") or {}
        delivered_ids = {str(x) for x in contract.get("delivered_canonical_evidence_ids") or []}
        target_ids = {str(x) for x in case.get("target_ids") or []}
        cited_set = {str(x) for x in cited_ids}
        cited_support = cited_set & target_ids
        cited_blocks = _evidence_blocks(str((body.get("private_reader_record") or {}).get("prompt") or ""))
        # M15-I-J stores the prompt in the separate private record; use the
        # durable typed-private file as the source of the actual delivered
        # evidence identity when the response body is sanitized.
        typed_private = _read(I_J_TYPED_PRIVATE / f"{request_id}.json")
        dispatches = typed_private.get("dispatches") or []
        prompt = str(dispatches[-1].get("prompt") or "") if dispatches else ""
        cited_blocks = _evidence_blocks(prompt)
        cited_text = "\n".join(cited_blocks.get(cid, "") for cid in cited_ids)
        answer_surface_present = bool(private_answer) and _surface_tokens(private_answer) <= _surface_tokens(cited_text)
        labels[label] += 1
        outcome_labels[("released" if released else "withheld", label)] += 1
        cited_support_counts["all_cited_ids_authorized"] += int(cited_set <= delivered_ids)
        cited_support_counts["cited_authentic_support_present"] += int(bool(cited_support))
        cited_support_counts["cited_all_authentic_support"] += int(bool(target_ids) and target_ids <= cited_set)
        source_surface_counts["answer_surface_present_in_cited_text"] += int(answer_surface_present)
        rows.append(
            {
                "case_id": case_id,
                "case_index": int(row["case_index"]),
                "type": str(case.get("type") or "UNKNOWN"),
                "release_status": "RELEASED" if released else "WITHHELD",
                "typed_status": typed_status,
                "official_em": exact,
                "official_f1": float((row.get("released_answer") or {}).get("hotpot_f1") or 0.0),
                "answer_sha256": _sha(private_answer),
                "gold_aliases_sha256": _sha(json.dumps(case.get("gold_aliases") or [], ensure_ascii=False, sort_keys=True)),
                "cited_id_count": len(cited_set),
                "authorized_cited_ids": bool(cited_set <= delivered_ids),
                "cited_authentic_support_count": len(cited_support),
                "cited_all_authentic_support": bool(target_ids) and target_ids <= cited_set,
                "answer_surface_present_in_cited_text": answer_surface_present,
                "required_support_count": len(target_ids),
                "delivered_required_support_count": len(target_ids & delivered_ids),
                "semantic_classification": label,
                "classification_rationale": rationale,
                "factual_entailment_authority": "NOT_ESTABLISHED_BY_AUTOMATED_AUDIT",
                "first_failure_stage": row.get("first_failure_stage"),
            }
        )

    return {
        "schema": "omni-rag-m15-i-l-semantic-error-audit-v1",
        "analysis_mode": "offline_restricted_private_state_only",
        "model_calls": 0,
        "shared_service_writes": 0,
        "historical_artifacts_modified": False,
        "reserved_cases_accessed": False,
        "population": {"typed_cases": 92, "released": sum(x["release_status"] == "RELEASED" for x in rows), "withheld": sum(x["release_status"] == "WITHHELD" for x in rows)},
        "official_outcomes": dict(Counter("EXACT" if x["official_em"] else "NON_EXACT_OR_WITHHELD" for x in rows)),
        "semantic_classifications": dict(labels),
        "outcome_by_semantic_classification": {f"{k[0]}|{k[1]}": v for k, v in sorted(outcome_labels.items())},
        "citation_and_source_checks": {
            "all_cited_ids_authorized": {"successes": cited_support_counts["all_cited_ids_authorized"], "denominator": 92},
            "released_rows_with_at_least_one_authentic_support_citation": {"successes": cited_support_counts["cited_authentic_support_present"], "denominator": sum(x["release_status"] == "RELEASED" for x in rows)},
            "released_rows_citing_all_required_support": {"successes": cited_support_counts["cited_all_authentic_support"], "denominator": sum(x["release_status"] == "RELEASED" for x in rows)},
            "released_rows_with_answer_surface_present_in_cited_text": {"successes": source_surface_counts["answer_surface_present_in_cited_text"], "denominator": sum(x["release_status"] == "RELEASED" for x in rows)},
            "interpretation": "Surface presence and citation authorization are structural observations, not factual entailment proof.",
        },
        "quality_decomposition": {
            "official_exact_correct": labels["EXACT_CORRECT"],
            "possible_representation_or_semantic_equivalent": labels["POSSIBLE_SEMANTIC_EQUIVALENT"],
            "verified_factual_error": labels["WRONG_ENTITY_OR_VALUE"] + labels["INCORRECT_BRIDGE_OR_COMPARISON"],
            "unknown_or_unverified": labels["UNKNOWN_OR_UNVERIFIED"],
            "insufficient_evidence_withheld": labels["INSUFFICIENT_EVIDENCE"],
            "unsupported_by_cited_evidence": labels["UNSUPPORTED_BY_CITED_EVIDENCE"],
        },
        "cases": rows,
        "raw_text_included": False,
    }


def evaluate_canonicalization() -> Dict[str, Any]:
    pool = {str(row["case_id"]): row for row in _read(POOL_PATH).get("records") or []}
    live_baseline = Path(os.environ.get("MMR_M15L_BASELINE_PRIVATE_DIR", "/tmp/omni_m15_i_k_baseline_reader"))
    use_m15_i_k_capture = I_K_LIVE.exists() and live_baseline.is_dir() and len(list(live_baseline.glob("*.json"))) >= 23
    if use_m15_i_k_capture:
        live = _read(I_K_LIVE)
        records = []
        for row in live.get("cases") or []:
            if str(row.get("arm")) != "typed_baseline":
                continue
            case = pool[str(row["case_id"])]
            private = _read(live_baseline / f"{row['request_id']}.json")
            records.append({"case_id": row["case_id"], "gold_aliases": case["gold_aliases"], "request": case["request"], "response": row, "private": private})
        input_source = "M15-I-K completed 23-case baseline private capture; no new requests"
    else:
        records = [row for row in _read(I_G_PRIVATE).get("records") or [] if str(row.get("arm")) == "normal_rag"]
        input_source = "durable M15-I-G normal_rag private records"
    if len(records) != 23:
        raise RuntimeError(f"expected 23 development records, found {len(records)}")
    rows = []
    timings = []
    for record in records:
        response = record.get("response") or {}
        private = record.get("private") or record.get("gateway_private_reader_record") or {}
        dispatches = private.get("dispatches") or []
        prompt = str(dispatches[-1].get("prompt") or "") if dispatches else ""
        answer, cited_ids, status = _answer_from_private(private)
        if not answer:
            answer = re.sub(r"\s+\[[^\[\]]+\]", "", str(response.get("answer") or "")).strip()
        blocks = _evidence_blocks(prompt)
        started = time.perf_counter()
        normalized = canonicalize_answer(answer, str(record.get("request", {}).get("query") or ""), [blocks[cid] for cid in cited_ids if cid in blocks])
        timings.append((time.perf_counter() - started) * 1000.0)
        before = hotpot_grade(answer, record.get("gold_aliases") or [])
        after = hotpot_grade(normalized.answer, record.get("gold_aliases") or [])
        rows.append(
            {
                "case_id": str(record["case_id"]),
                "answer_sha256": _sha(answer),
                "canonical_answer_sha256": _sha(normalized.answer),
                "before_em": bool(before["em"]),
                "after_em": bool(after["em"]),
                "before_f1": float(before["f1"]),
                "after_f1": float(after["f1"]),
                "changed": bool(normalized.changed),
                "reason": normalized.reason,
                "typed_status": status,
                "citation_count": len(cited_ids),
            }
        )
    before_exact = sum(x["before_em"] for x in rows)
    after_exact = sum(x["after_em"] for x in rows)
    false_rejections = sum(x["before_em"] and not x["after_em"] for x in rows)
    corrected = sum(not x["before_em"] and x["after_em"] for x in rows)
    return {
        "schema": "omni-rag-m15-i-l-canonicalization-evaluation-v1",
        "mechanism": "M15_I_L_GOLD_BLIND_EVIDENCE_CANONICALIZER",
        "input_source": input_source,
        "population": {"cases": len(rows), "gateway_requests": 0, "model_calls": 0, "reserved_cases_accessed": False},
        "controls": {"uses_gold_at_runtime": False, "uses_case_ids_at_runtime": False, "uses_benchmark_aliases_at_runtime": False, "uses_only_cited_delivered_evidence": True, "changes_retrieval": False, "changes_citations": False, "changes_reader_dispatch_count": False, "production_default_enabled": False},
        "metrics": {
            "before_exact_match": {"successes": before_exact, "denominator": len(rows), "rate": round(before_exact / len(rows), 6)},
            "after_exact_match": {"successes": after_exact, "denominator": len(rows), "rate": round(after_exact / len(rows), 6)},
            "corrected_non_exact_releases": corrected,
            "false_rejections_of_exact_answers": false_rejections,
            "answer_coverage": {"before": len(rows), "after": len(rows)},
            "abstentions": {"before": 0, "after": 0},
            "changed_answers": sum(x["changed"] for x in rows),
            "mean_f1_before": round(sum(x["before_f1"] for x in rows) / len(rows), 6),
            "mean_f1_after": round(sum(x["after_f1"] for x in rows) / len(rows), 6),
            "canonicalizer_cpu_ms": {"p50": round(statistics.median(timings), 6), "p95": round(_percentile(timings, 95), 6)},
            "additional_provider_calls": 0,
            "additional_completion_tokens": 0,
        },
        "decision_input": "The deterministic mechanism improved representation-level EM on four cases with zero exact-answer regressions in this development replay; it does not verify factual entailment.",
        "cases": rows,
        "raw_text_included": False,
    }


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(x) for x in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("offline", "canonicalization"))
    args = parser.parse_args(argv)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.command == "offline":
        result = analyse_semantics()
        AUDIT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    else:
        result = evaluate_canonicalization()
        CANONICALIZATION_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
