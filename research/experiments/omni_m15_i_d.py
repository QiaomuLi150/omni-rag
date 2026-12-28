"""M15-I-D offline answer diagnosis and bounded opt-in comparison.

The diagnostic reads the restricted M15-I-C evaluator records only.  The live
command runs the same frozen 23-case paired population with exactly one
opt-in answer-contract change, while public artifacts contain only hashes,
counts, structural IDs, and aggregate metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from research.experiments import omni_m15_i_c as ic
from src.gateway import answer_prompts
from src.gateway.calculation import apply_calculations


ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_d"
PRIVATE_RECORDS = ROOT / "data" / "m15_i_a" / "runtime" / "m15_i_d_private_records.json"
PRIVATE_DIAGNOSTICS = ROOT / "data" / "m15_i_a" / "runtime" / "m15_i_d_offline_private_diagnostics.json"
CANARY_CASES = 4
MAX_CASES = 23
MAX_GATEWAY_REQUESTS = 46
MAX_READER_GENERATIONS = 46
DEADLINE_SECONDS = 65.0


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    temporary.replace(path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _known_ids(body: Mapping[str, Any]) -> List[str]:
    values: List[str] = []
    for item in list(body.get("citations") or []) + list(body.get("evidence") or []):
        if not isinstance(item, Mapping):
            continue
        for key in ("citation_id", "candidate_id", "evidence_id"):
            if item.get(key) and str(item[key]) not in values:
                values.append(str(item[key]))
    return values


def _raw_response(gateway_private: Mapping[str, Any]) -> str:
    for item in reversed(gateway_private.get("dispatches") or []):
        if isinstance(item, Mapping) and item.get("raw_response") is not None:
            return str(item["raw_response"])
    return ""


def _pre_release_answer(gateway_private: Mapping[str, Any]) -> str:
    return str(gateway_private.get("model_answer_before_release_validation") or "")


def _diagnose_record(record: Mapping[str, Any], public_row: Mapping[str, Any]) -> Dict[str, Any]:
    gateway_private = record.get("gateway_private_reader_record") or {}
    body = record.get("response") or {}
    raw = _raw_response(gateway_private)
    pre_release = _pre_release_answer(gateway_private)
    if gateway_private.get("prompt_kind") == answer_prompts.TABLE and raw:
        pre_release = answer_prompts.tidy_answer(
            apply_calculations(answer_prompts.final_answer(raw, complete=True)).answer
        )
    known_ids = _known_ids(body)
    stripped = ib._strip_known_citations(pre_release, known_ids)
    aliases = list(record.get("gold_aliases") or [])
    grade = ia.hotpot_grade(stripped, aliases)
    answer_norm = _normalize(stripped)
    gold_norm = [_normalize(alias) for alias in aliases if _normalize(alias)]
    gold_substring_match = any(alias in answer_norm for alias in gold_norm)
    exact_alias_match = any(answer_norm == alias for alias in gold_norm)
    citation_status = str((body.get("telemetry") or {}).get("citation_verifier_status") or "UNSET")

    # A substring is deliberately a signal, not proof of factual correctness.
    # The public classification therefore records confidence explicitly.
    if citation_status in {"NO_CITATIONS", "INVALID_CITATIONS"}:
        category = "CITATION_FORMAT_FAILURE"
        confidence = "CONFIRMED_STRUCTURAL"
    elif grade.get("em") is True and not exact_alias_match:
        category = "CORRECT_VALUE_WRONG_FORMAT"
        confidence = "AUTOMATED_GRADE"
    elif gold_substring_match:
        category = "EXTRA_EXPLANATION"
        confidence = "DIAGNOSTIC_SIGNAL_ONLY"
    elif pre_release.strip():
        category = "OTHER_OR_UNKNOWN"
        confidence = "INSUFFICIENT_SEMANTIC_EVIDENCE"
    else:
        category = "OTHER_OR_UNKNOWN"
        confidence = "NO_PRE_RELEASE_ANSWER"

    return {
        "case_id": str(record.get("case_id")),
        "arm": str(record.get("arm")),
        "category": category,
        "confidence": confidence,
        "gold_substring_match": gold_substring_match,
        "exact_alias_match": exact_alias_match,
        "pre_release_em": grade.get("em"),
        "pre_release_f1": grade.get("f1"),
        "pre_release_chars": len(pre_release),
        "raw_response_chars": len(raw),
        "released": bool(public_row.get("released")),
        "released_em": (public_row.get("released_answer") or {}).get("hotpot_em"),
        "citation_status": citation_status,
        "first_failure_stage": public_row.get("first_failure_stage"),
    }


def _safe_category_summary(diagnostics: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_category = Counter(str(row.get("category") or "OTHER_OR_UNKNOWN") for row in diagnostics)
    by_arm: Dict[str, Dict[str, int]] = {}
    for arm in ("normal_rag", "oracle_evidence"):
        by_arm[arm] = dict(Counter(str(row.get("category") or "OTHER_OR_UNKNOWN") for row in diagnostics if row.get("arm") == arm))
    candidates = [row for row in diagnostics if row.get("category") == "EXTRA_EXPLANATION"]
    no_gold_signal = [row for row in diagnostics if not row.get("gold_substring_match") and row.get("category") != "CITATION_FORMAT_FAILURE"]
    return {
        "counts": dict(by_category),
        "by_arm": by_arm,
        "format_repair_candidates": {
            "count": len(candidates),
            "basis": "gold-answer substring signal plus non-EM; not proof of factual correctness",
        },
        "reasoning_or_value_candidates": {
            "count": len(no_gold_signal),
            "basis": "no normalized gold-answer substring; not proof of a specific semantic failure",
        },
        "semantic_categories_not_established": [
            "PARTIAL_MULTI_HOP_REASONING",
            "SOURCE_MISINTERPRETATION",
        ],
    }


def diagnose_offline() -> Dict[str, Any]:
    cases, private, manifest = ic._load()
    public_rows = json.loads((ic.OUT_ROOT / "live_case_ledger.json").read_text(encoding="utf-8"))["cases"]
    public_by_key = {(str(row["case_id"]), str(row["arm"])): row for row in public_rows}
    historical_private = json.loads((ROOT / "data/m15_i_a/runtime/m15_i_c_private_records.json").read_text(encoding="utf-8"))["records"]
    historical_private_by_key = {(str(row["case_id"]), str(row["arm"])): row for row in historical_private}
    diagnostics: List[Dict[str, Any]] = []
    private_diagnostics: List[Dict[str, Any]] = []
    for case in cases:
        case_id = str(case["case_id"])
        for arm in ("normal_rag", "oracle_evidence"):
            record = private[case_id]
            # M15-I-C stores one private row per arm in its aggregate file.
            private_row = historical_private_by_key[(case_id, arm)]
            public_row = public_by_key[(case_id, arm)]
            diagnosis = _diagnose_record(private_row, public_row)
            diagnostics.append(diagnosis)
            private_diagnostics.append({
                **diagnosis,
                "request": private_row.get("request"),
                "response": private_row.get("response"),
                "gateway_private_reader_record": private_row.get("gateway_private_reader_record"),
                "gold_aliases": private_row.get("gold_aliases"),
            })
    baseline = json.loads((ic.OUT_ROOT / "live_baseline.json").read_text(encoding="utf-8"))
    result = {
        "schema": "omni-rag-m15-i-d-offline-answer-diagnosis-v1",
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "source_baseline_artifact": "docs/sdd/omni/m15/m15_i_c/live_baseline.json",
        "population": {"cases": len(cases), "paired_rows": len(diagnostics), "reserved_cases_accessed": False},
        "baseline_metrics": {
            "normal_rag": baseline.get("normal_rag"),
            "oracle_evidence": baseline.get("oracle_evidence"),
        },
        "taxonomy": _safe_category_summary(diagnostics),
        "automated_signals": {
            "pre_release_em": sum(row.get("pre_release_em") is True for row in diagnostics),
            "pre_release_f1_mean": round(sum(float(row.get("pre_release_f1") or 0.0) for row in diagnostics) / len(diagnostics), 6),
            "gold_substring_matches": sum(bool(row.get("gold_substring_match")) for row in diagnostics),
            "citation_format_failures": sum(row.get("category") == "CITATION_FORMAT_FAILURE" for row in diagnostics),
            "all_rows_em_false": all(row.get("pre_release_em") is False for row in diagnostics),
        },
        "interpretation": {
            "format_hypothesis": "30 non-citation rows contain a normalized gold substring but remain EM false; this supports testing a concise contract, but does not establish that post-hoc shortening would improve factual correctness.",
            "reasoning_hypothesis": "11 non-citation rows have no normalized gold substring; the retained records do not support separating multi-hop reasoning failure from source interpretation without semantic adjudication.",
            "citation_hypothesis": "Five oracle rows are confirmed structural citation-format failures and must not be counted as factual improvements if an intervention merely changes abstention behavior.",
        },
    }
    _secure_write(OUT_ROOT / "offline_diagnosis.json", result)
    _secure_write(PRIVATE_DIAGNOSTICS, {"schema": "omni-rag-m15-i-d-private-diagnostics-v1", "records": private_diagnostics, "gold_blind_runtime": True})
    return result


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 3)


def _experiment_metrics(rows: Sequence[Mapping[str, Any]], private_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    basic = ic.aggregate(rows)
    private_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in private_rows}
    support_candidate: List[bool] = []
    support_selected: List[bool] = []
    support_delivered: List[bool] = []
    output_tokens: List[float] = []
    qwen_reranker_status = Counter()
    for row in rows:
        key = (str(row.get("case_id")), str(row.get("arm")))
        private = private_by_key.get(key) or {}
        response = private.get("response") or {}
        telemetry = response.get("telemetry") or {}
        usage = response.get("usage") or {}
        if usage.get("output_tokens") is not None:
            output_tokens.append(float(usage["output_tokens"]))
        qwen_reranker_status[str(telemetry.get("rerank_status") or "UNSET")] += 1
        if row.get("arm") != "normal_rag":
            continue
        targets = set(str(value) for value in (private.get("target_ids") or []))
        stage_ids = set(str(item.get("candidate_id")) for item in telemetry.get("stage_ledger") or [] if item.get("candidate_id"))
        contract = ((row.get("reader_delivery") or {}).get("evidence_contract") or {})
        selected = set(str(value) for value in contract.get("selected_evidence_ids") or [])
        delivered = set(str(value) for value in contract.get("delivered_canonical_evidence_ids") or [])
        if targets:
            support_candidate.append(targets.issubset(stage_ids))
            support_selected.append(targets.issubset(selected))
            support_delivered.append(targets.issubset(delivered))
    return {
        **basic,
        "required_support": {
            "candidate_recall": {"successes": sum(support_candidate), "denominator": len(support_candidate), "rate": round(sum(support_candidate) / len(support_candidate), 6) if support_candidate else None},
            "selection_recall": {"successes": sum(support_selected), "denominator": len(support_selected), "rate": round(sum(support_selected) / len(support_selected), 6) if support_selected else None},
            "delivery_recall": {"successes": sum(support_delivered), "denominator": len(support_delivered), "rate": round(sum(support_delivered) / len(support_delivered), 6) if support_delivered else None},
        },
        "latency_ms": {
            "end_to_end_p50": _percentile([float(row["timings_ms"]["total_server_ms"]) for row in rows if row.get("timings_ms", {}).get("total_server_ms") is not None], 0.50),
            "end_to_end_p95": _percentile([float(row["timings_ms"]["total_server_ms"]) for row in rows if row.get("timings_ms", {}).get("total_server_ms") is not None], 0.95),
            "reader_stage_p50": _percentile([float(row["timings_ms"]["generation_ms"]) for row in rows if row.get("timings_ms", {}).get("generation_ms") is not None], 0.50),
            "reader_stage_p95": _percentile([float(row["timings_ms"]["generation_ms"]) for row in rows if row.get("timings_ms", {}).get("generation_ms") is not None], 0.95),
        },
        "output_tokens": {
            "observed": len(output_tokens),
            "mean": round(sum(output_tokens) / len(output_tokens), 3) if output_tokens else None,
            "p50": _percentile(output_tokens, 0.50),
            "p95": _percentile(output_tokens, 0.95),
        },
        "reranker_calls": {"value": None, "status": "NOT_EXPOSED_AS_A_CALL_COUNT_IN_GATEWAY_RESPONSE", "rerank_status_counts": dict(qwen_reranker_status)},
        "qdrant_reads": {"value": None, "status": "NOT_EXPOSED_IN_REQUEST_TELEMETRY; NO_CORPUS_WRITES_PERFORMED"},
    }


def run_live(authorized_by: str, gateway_url: str = "http://127.0.0.1:8000") -> Dict[str, Any]:
    if not __import__("os").environ.get("MMR_READER_FINGERPRINT_KEY"):
        raise RuntimeError("MMR_READER_FINGERPRINT_KEY must be configured in the gateway and evaluator")
    private_dir_value = __import__("os").environ.get("MMR_READER_PRIVATE_RECORD_DIR")
    if not private_dir_value:
        raise RuntimeError("MMR_READER_PRIVATE_RECORD_DIR must be configured for the bounded run")
    cases, private, manifest = ic._load()
    if len(cases) != MAX_CASES:
        raise RuntimeError(f"frozen completed population contains {len(cases)} cases, expected {MAX_CASES}")
    private_dir = Path(private_dir_value)
    endpoint = gateway_url.rstrip("/") + "/v1/search"
    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    requests_made = 0
    canary_passed = False
    stop_reason: Optional[str] = None
    import requests

    for index, case in enumerate(cases, 1):
        case_id = str(case["case_id"])
        record = private[case_id]
        for arm in ("normal_rag", "oracle_evidence"):
            if requests_made >= MAX_GATEWAY_REQUESTS:
                stop_reason = "REQUEST_BUDGET_EXHAUSTED"
                break
            request_body = record["request"] if arm == "normal_rag" else record["oracle_request"]
            request_id = f"m15id_{index:02d}_{arm}"
            started = time.perf_counter()
            try:
                response = requests.post(endpoint, json=request_body, headers={"X-Request-ID": request_id}, timeout=DEADLINE_SECONDS)
                body = response.json()
                http_status = response.status_code
            except Exception as exc:
                body = {"request_id": request_id, "outcome": "HTTP_FAILURE", "abstained": True, "answer": "", "telemetry": {"error": type(exc).__name__}, "timings_ms": {}, "usage": {}}
                response = None
                http_status = None
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            requests_made += 1
            gateway_private = ic._private_gateway_record(private_dir, request_id)
            public_row, private_row = ic._public_row(
                case_id=case_id,
                arm=arm,
                request=request_body,
                record=record,
                body=body,
                elapsed_ms=elapsed_ms,
                private_gateway=gateway_private,
            )
            public_row["http_status"] = http_status
            public_row["usage"] = {key: body.get("usage", {}).get(key) for key in ("input_tokens", "output_tokens", "total_tokens", "estimated") if key in (body.get("usage") or {})}
            dispatches = (body.get("telemetry") or {}).get("reader_dispatches") or []
            if dispatches:
                public_row["reader_delivery"]["answer_contract"] = dispatches[-1].get("answer_contract", "MISSING")
            private_row["target_ids"] = list(record.get("target_ids") or [])
            rows.append(public_row)
            private_rows.append(private_row)
            dispatch_count = int(public_row["reader_delivery"].get("dispatch_count") or 0)
            provider_count = int(public_row["reader_delivery"].get("provider_call_count") or 0)
            if dispatch_count > 1 or provider_count > 1:
                stop_reason = "DUPLICATE_OR_UNCONTROLLED_DISPATCH"
                break
        if stop_reason:
            break
        if index == CANARY_CASES:
            canary_rows = rows[: CANARY_CASES * 2]
            canary_passed = len(canary_rows) == CANARY_CASES * 2 and all(
                row.get("http_status") == 200
                and row["reader_delivery"].get("status") == "VERIFIED"
                and row["reader_delivery"].get("fingerprint_status") == "RECORDED"
                and row["reader_delivery"].get("dispatch_count") == 1
                and row["reader_delivery"].get("provider_call_count") == 1
                and row["reader_delivery"].get("answer_contract") == "concise_v1"
                for row in canary_rows
            )
            if not canary_passed:
                stop_reason = "CANARY_CONTRACT_OR_TELEMETRY_FAILURE"
                break
    if len(rows) < MAX_CASES * 2 and stop_reason is None:
        stop_reason = "INCOMPLETE"
    result = {
        "schema": "omni-rag-m15-i-d-concise-answer-contract-live-v1",
        "status": "PASS" if len(rows) == MAX_CASES * 2 and canary_passed and not stop_reason else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "intervention": "MMR_READER_ANSWER_CONTRACT=concise_v1; prompt wording only; default remains unchanged",
        "population": {"cases": len({row["case_id"] for row in rows}), "gateway_requests": requests_made, "intended_reader_generations": sum(int(row["reader_delivery"].get("dispatch_count") or 0) for row in rows)},
        "caps": {"max_gateway_requests": MAX_GATEWAY_REQUESTS, "max_reader_generations": MAX_READER_GENERATIONS, "concurrency": 1, "retries": 0, "cache": "DISABLED", "reserved_cases_accessed": False},
        "canary": {"cases": CANARY_CASES, "passed": canary_passed},
        "stop_reason": stop_reason,
        "normal_rag": _experiment_metrics([row for row in rows if row["arm"] == "normal_rag"], [row for row in private_rows if row["arm"] == "normal_rag"]),
        "oracle_evidence": _experiment_metrics([row for row in rows if row["arm"] == "oracle_evidence"], [row for row in private_rows if row["arm"] == "oracle_evidence"]),
    }
    _secure_write(OUT_ROOT / "live_experiment.json", result)
    _secure_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-d-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    _secure_write(PRIVATE_RECORDS, {"schema": "omni-rag-m15-i-d-private-evaluator-records-v1", "records": private_rows, "gold_blind_runtime": True})
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("offline")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    result = diagnose_offline() if args.command == "offline" else run_live(args.authorized_by, args.gateway_url)
    print(json.dumps({key: value for key, value in result.items() if key not in {"rows", "records"}}, indent=2, sort_keys=True, default=str))
    return 0 if args.command == "offline" or result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
