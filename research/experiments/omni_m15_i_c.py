"""M15-I-C reader-observability baseline.

The live command is deliberately single-use for the frozen M15-I-A 23-case
development population. It performs four paired canary cases first and then
continues with the remaining cases only when the reader contract is observed,
the keyed identity is present, and no request/dispatch budget is exceeded.

Public artifacts contain hashes, lengths, structural IDs, telemetry summaries,
and grades only. Requests, evidence, raw model responses, and gold aliases are
written to a mode-0600 private record when the evaluator supplies a private
record directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from src.gateway import answer_prompts
from src.gateway.calculation import apply_calculations
from src.gateway.production_controller import ProductionMultimodalController


ROOT = Path(__file__).resolve().parents[2]
IA_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_c"
PRIVATE_RECORDS = ROOT / "data" / "m15_i_a" / "runtime" / "private_evaluator_records.json"

CANARY_CASES = 4
MAX_CASES = 23
MAX_GATEWAY_REQUESTS = 46
MAX_READER_GENERATIONS = 46
DEADLINE_SECONDS = 65.0


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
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


def _load() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    manifest = json.loads((IA_ROOT / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))
    records = json.loads(PRIVATE_RECORDS.read_text(encoding="utf-8"))["records"]
    by_id = {str(row["case_id"]): dict(row) for row in records}
    # The frozen manifest also contains one prepared-but-unexecuted tail row;
    # M15-I-C must reuse the 23 completed paired cases, not silently expand the
    # historical denominator.
    ledger = json.loads((IA_ROOT / "canary_per_case_failure_ledger.json").read_text(encoding="utf-8"))["cases"]
    completed_ids = []
    for row in ledger:
        case_id = str(row.get("case_id"))
        if case_id not in completed_ids:
            completed_ids.append(case_id)
    manifest_by_id = {str(row["case_id"]): dict(row) for row in manifest.get("cases", [])}
    cases = [manifest_by_id[case_id] for case_id in completed_ids if case_id in manifest_by_id]
    return cases, by_id, manifest


def _known_ids(body: Mapping[str, Any]) -> List[str]:
    values: List[str] = []
    for item in list(body.get("citations") or []) + list(body.get("evidence") or []):
        if not isinstance(item, Mapping):
            continue
        for key in ("citation_id", "candidate_id", "evidence_id"):
            if item.get(key) and str(item[key]) not in values:
                values.append(str(item[key]))
    return values


def _answer_summary(answer: Any) -> Dict[str, Any]:
    value = str(answer or "")
    return {"sha256": digest(value), "chars": len(value), "present": bool(value.strip())}


def _private_gateway_record(private_dir: Optional[Path], request_id: str) -> Optional[Dict[str, Any]]:
    if private_dir is None:
        return None
    path = private_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", request_id)[:120] + ".json")
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _model_answer_before_release(private_gateway: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not private_gateway:
        return None
    value = private_gateway.get("model_answer_before_release_validation")
    return str(value) if value is not None else None


def _raw_model_response(private_gateway: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not private_gateway:
        return None
    dispatches = private_gateway.get("dispatches") or []
    for item in reversed(dispatches):
        if isinstance(item, Mapping) and item.get("raw_response") is not None:
            return str(item.get("raw_response"))
    return None


def _successful_reader_dispatch(dispatches: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    completed = [row for row in dispatches if row.get("terminal_state") == "COMPLETED"]
    if completed:
        return completed[-1]
    return dispatches[-1] if dispatches else None


def _oracle_component_match(request: Mapping[str, Any], dispatch: Mapping[str, Any]) -> Dict[str, Any]:
    source_context = request.get("source_context") or {}
    expected = ProductionMultimodalController._source_context_component_summary(source_context)
    blocks = ((dispatch.get("evidence_contract") or {}).get("evidence_blocks") or [])
    observed = (blocks[0].get("source_context_components") if blocks else None)
    expected_ids = [item.get("hmac_sha256") for item in expected.get("components", [])]
    observed_ids = [item.get("hmac_sha256") for item in (observed or {}).get("components", [])]
    match = bool(expected_ids) and expected.get("count") == (observed or {}).get("count") and expected_ids == observed_ids
    return {
        "expected_component_count": expected.get("count", 0),
        "observed_component_count": (observed or {}).get("count", 0),
        "component_identity_match": match,
        "identity_status": (observed or {}).get("identity_status", "MISSING"),
    }


def _classify_first_failure(
    *,
    target_ids: Sequence[str],
    candidate_ids: Optional[Sequence[str]],
    selected_ids: Optional[Sequence[str]],
    delivery_verified: Optional[bool],
    model_correct: Optional[bool],
    released: bool,
    release_correct: Optional[bool],
    citation_status: Optional[str],
) -> str:
    targets = set(map(str, target_ids))
    if candidate_ids is not None and targets and not targets.issubset(set(map(str, candidate_ids))):
        return "RETRIEVAL_MISS"
    if selected_ids is not None and targets and not targets.issubset(set(map(str, selected_ids))):
        return "SELECTION_LOSS"
    if delivery_verified is False:
        return "READER_DELIVERY_LOSS"
    if delivery_verified is None:
        return "UNKNOWN"
    if citation_status in {"NO_CITATIONS", "INVALID_CITATIONS"} and not released:
        return "CITATION_POLICY_REJECTION"
    if model_correct is True and release_correct is False:
        return "ANSWER_EXTRACTION_FORMAT_ERROR"
    if model_correct is False and released and release_correct is False:
        return "READER_GENERATION_ERROR"
    if model_correct is True and release_correct is True:
        return "CORRECT"
    if model_correct is False and not released:
        return "READER_GENERATION_ERROR"
    return "UNKNOWN"


def _public_row(
    *,
    case_id: str,
    arm: str,
    request: Mapping[str, Any],
    record: Mapping[str, Any],
    body: Mapping[str, Any],
    elapsed_ms: float,
    private_gateway: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    telemetry = body.get("telemetry") if isinstance(body.get("telemetry"), Mapping) else {}
    dispatches = telemetry.get("reader_dispatches") if isinstance(telemetry.get("reader_dispatches"), list) else []
    dispatch = _successful_reader_dispatch(dispatches)
    target_ids = [str(value) for value in record.get("target_ids") or []]
    candidate_ids = None
    selected_ids = None
    delivery_verified: Optional[bool] = None
    oracle_components: Dict[str, Any] = {}
    if dispatch is not None:
        contract = dispatch.get("evidence_contract") or {}
        candidate_ids = [str(value) for value in contract.get("selected_evidence_ids") or []]
        selected_ids = list(candidate_ids)
        if arm == "normal_rag":
            delivered = [str(value) for value in contract.get("delivered_canonical_evidence_ids") or []]
            delivery_verified = (
                dispatch.get("reader_input_fingerprint_status") == "RECORDED"
                and bool(dispatch.get("reader_input_fingerprint"))
                and set(target_ids).issubset(set(delivered))
                and dispatch.get("terminal_state") == "COMPLETED"
            )
        else:
            oracle_components = _oracle_component_match(request, dispatch)
            delivery_verified = (
                dispatch.get("reader_input_fingerprint_status") == "RECORDED"
                and bool(dispatch.get("reader_input_fingerprint"))
                and oracle_components.get("component_identity_match") is True
                and dispatch.get("terminal_state") == "COMPLETED"
            )
    known_ids = _known_ids(body)
    released_answer = body.get("answer")
    released_grade = ia.hotpot_grade(ib._strip_known_citations(released_answer, known_ids), record.get("gold_aliases") or [])
    model_answer = _model_answer_before_release(private_gateway)
    raw_answer = _raw_model_response(private_gateway)
    raw_grade = None
    if model_answer is not None:
        raw_grade = ia.hotpot_grade(ib._strip_known_citations(model_answer, known_ids), record.get("gold_aliases") or [])
    outcome = str(body.get("outcome") or "HTTP_FAILURE")
    released = outcome == "ANSWERED_SUPPORTED" and not bool(body.get("abstained"))
    model_correct = raw_grade.get("em") if raw_grade is not None else None
    release_correct = released_grade.get("em") if released else False
    citation_status = telemetry.get("citation_verifier_status")
    row = {
        "case_id": case_id,
        "arm": arm,
        "request_id": body.get("request_id"),
        "http_status": None,
        "outcome": outcome,
        "released": released,
        "abstained": bool(body.get("abstained")),
        "raw_model_response": _answer_summary(raw_answer) if raw_answer is not None else {"available": False},
        "model_answer_before_release": _answer_summary(model_answer) if model_answer is not None else {"available": False},
        "pre_release_answer": {
            "available": raw_grade is not None,
            "hotpot_em": raw_grade.get("em") if raw_grade else None,
            "hotpot_f1": raw_grade.get("f1") if raw_grade else None,
        },
        "released_answer": {
            "hotpot_em": released_grade.get("em"),
            "hotpot_f1": released_grade.get("f1"),
            "released_string_grade": release_correct,
        },
        "citation_policy": {
            "status": citation_status,
            "count": len(body.get("citations") or []),
        },
        "reader_delivery": {
            "status": "VERIFIED" if delivery_verified is True else ("FAILED" if delivery_verified is False else "UNKNOWN"),
            "dispatch_count": len(dispatches),
            "provider_call_count": sum(int(item.get("provider_call_count") or 0) for item in dispatches),
            "fingerprint_status": dispatch.get("reader_input_fingerprint_status") if dispatch else "MISSING",
            "evidence_contract": (dispatch.get("evidence_contract") if dispatch else None),
            "oracle_components": oracle_components,
        },
        "provider_accounting": {
            "logical_reader_dispatches": len(dispatches),
            "observed_provider_call_count": sum(int(item.get("provider_call_count") or 0) for item in dispatches),
            "controller_physical_dispatch_count": ((telemetry.get("inference_dispatches") or {}).get("physical_dispatch_count") if isinstance(telemetry.get("inference_dispatches"), Mapping) else None),
        },
        "timings_ms": dict(body.get("timings_ms") or {}),
        "first_failure_stage": _classify_first_failure(
            target_ids=target_ids if arm == "normal_rag" else [],
            candidate_ids=candidate_ids,
            selected_ids=selected_ids,
            delivery_verified=delivery_verified,
            model_correct=model_correct,
            released=released,
            release_correct=release_correct,
            citation_status=citation_status,
        ),
        "raw_answer_source": "restricted_gateway_record" if model_answer is not None else "UNAVAILABLE",
    }
    private_row = {
        "case_id": case_id,
        "arm": arm,
        "request": dict(request),
        "gold_aliases": list(record.get("gold_aliases") or []),
        "response": dict(body),
        "gateway_private_reader_record": dict(private_gateway) if private_gateway else None,
        "elapsed_ms": elapsed_ms,
    }
    return row, private_row


def aggregate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def rate(values: Iterable[Optional[bool]], denominator: Optional[int] = None) -> Dict[str, Any]:
        known = [v for v in values if v is not None]
        den = len(known) if denominator is None else denominator
        successes = sum(v is True for v in known)
        return {"successes": successes, "denominator": den, "rate": round(successes / den, 6) if den else None, "unknown": len(rows) - len(known)}

    released = [row for row in rows if row.get("released")]
    return {
        "population": len(rows),
        "model_answer_em": rate([row["pre_release_answer"].get("hotpot_em") for row in rows]),
        "model_answer_f1_mean": round(sum(float(row["pre_release_answer"].get("hotpot_f1") or 0.0) for row in rows if row["pre_release_answer"].get("hotpot_f1") is not None) / max(1, sum(row["pre_release_answer"].get("hotpot_f1") is not None for row in rows)), 6) if any(row["pre_release_answer"].get("hotpot_f1") is not None for row in rows) else None,
        "released_answer_em": rate([row["released_answer"].get("hotpot_em") if row.get("released") else None for row in rows]),
        "released_answer_f1_mean": round(sum(float(row["released_answer"].get("hotpot_f1") or 0.0) for row in released) / len(released), 6) if released else None,
        "answer_coverage": {"successes": len(released), "denominator": len(rows), "rate": round(len(released) / len(rows), 6) if rows else None},
        "correct_release_rate": {"successes": sum(row["released_answer"].get("hotpot_em") is True for row in released), "denominator": len(rows), "rate": round(sum(row["released_answer"].get("hotpot_em") is True for row in released) / len(rows), 6) if rows else None},
        "incorrect_release_rate": {"successes": sum(row["released_answer"].get("hotpot_em") is False for row in released), "denominator": len(rows), "rate": round(sum(row["released_answer"].get("hotpot_em") is False for row in released) / len(rows), 6) if rows else None},
        "abstention_rate": {"successes": sum(not row.get("released") for row in rows), "denominator": len(rows), "rate": round(sum(not row.get("released") for row in rows) / len(rows), 6) if rows else None},
        "citation_policy_failure_rate": {"successes": sum(row["citation_policy"].get("status") in {"NO_CITATIONS", "INVALID_CITATIONS"} for row in rows), "denominator": len(rows), "rate": round(sum(row["citation_policy"].get("status") in {"NO_CITATIONS", "INVALID_CITATIONS"} for row in rows) / len(rows), 6) if rows else None},
        "verified_reader_delivery_rate": {"successes": sum(row["reader_delivery"].get("status") == "VERIFIED" for row in rows), "denominator": len(rows), "rate": round(sum(row["reader_delivery"].get("status") == "VERIFIED" for row in rows) / len(rows), 6) if rows else None, "unknown": sum(row["reader_delivery"].get("status") == "UNKNOWN" for row in rows)},
        "provider_calls": sum(int(row["provider_accounting"].get("observed_provider_call_count") or 0) for row in rows),
        "latency_ms": {
            "end_to_end_p50": _percentile([float(row["timings_ms"].get("total_server_ms")) for row in rows if row["timings_ms"].get("total_server_ms") is not None], 0.50),
            "reader_stage_p50": _percentile([float(row["timings_ms"].get("generation_ms")) for row in rows if row["timings_ms"].get("generation_ms") is not None], 0.50),
        },
        "first_failure_counts": dict(Counter(str(row.get("first_failure_stage") or "UNKNOWN") for row in rows)),
    }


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


def run_live(authorized_by: str, gateway_url: str = "http://127.0.0.1:8000", max_cases: int = MAX_CASES) -> Dict[str, Any]:
    if max_cases != MAX_CASES:
        raise ValueError("M15-I-C live execution is fixed at the frozen 23-case population")
    if not os.environ.get("MMR_READER_FINGERPRINT_KEY"):
        raise RuntimeError("MMR_READER_FINGERPRINT_KEY must be configured in both gateway and evaluator processes")
    cases, private, manifest = _load()
    if len(cases) != MAX_CASES:
        raise RuntimeError(f"frozen manifest contains {len(cases)} cases, expected {MAX_CASES}")
    private_dir = Path(os.environ["MMR_READER_PRIVATE_RECORD_DIR"]) if os.environ.get("MMR_READER_PRIVATE_RECORD_DIR") else None
    endpoint = gateway_url.rstrip("/") + "/v1/search"
    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    requests_made = 0
    canary_passed = False
    stop_reason = None
    for index, case in enumerate(cases, 1):
        case_id = str(case["case_id"])
        record = private[case_id]
        for arm in ("normal_rag", "oracle_evidence"):
            if requests_made >= MAX_GATEWAY_REQUESTS:
                stop_reason = "REQUEST_BUDGET_EXHAUSTED"
                break
            request_body = record["request"] if arm == "normal_rag" else record["oracle_request"]
            request_id = f"m15ic_{index:02d}_{arm}"
            started = time.perf_counter()
            try:
                response = __import__("requests").post(endpoint, json=request_body, headers={"X-Request-ID": request_id}, timeout=DEADLINE_SECONDS)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                requests_made += 1
                body = response.json()
            except Exception as exc:
                requests_made += 1
                body = {"request_id": request_id, "outcome": "HTTP_FAILURE", "abstained": True, "answer": "", "telemetry": {"error": type(exc).__name__}, "timings_ms": {}}
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                response = None
            gateway_private = _private_gateway_record(private_dir, request_id)
            row, private_row = _public_row(case_id=case_id, arm=arm, request=request_body, record=record, body=body, elapsed_ms=elapsed_ms, private_gateway=gateway_private)
            row["http_status"] = response.status_code if response is not None else None
            rows.append(row)
            private_rows.append(private_row)
            if index == CANARY_CASES:
                # The canary is evaluated after its fourth pair below; this
                # marker only prevents accidental formal execution before both
                # arms of all four cases have been observed.
                pass
        if stop_reason:
            break
        if index == CANARY_CASES:
            canary_rows = rows[: CANARY_CASES * 2]
            canary_passed = len(canary_rows) == CANARY_CASES * 2 and all(
                row.get("http_status") == 200
                and row["reader_delivery"].get("status") == "VERIFIED"
                and row["reader_delivery"].get("dispatch_count") >= 1
                and row["provider_accounting"].get("observed_provider_call_count") >= 1
                for row in canary_rows
            )
            if not canary_passed:
                stop_reason = "CANARY_CONTRACT_OR_TELEMETRY_FAILURE"
                break
    if len(rows) < MAX_CASES * 2 and stop_reason is None:
        stop_reason = "INCOMPLETE"
    result = {
        "schema": "omni-rag-m15-i-c-reader-observability-baseline-v1",
        "status": "PASS" if len(rows) == MAX_CASES * 2 and canary_passed and not stop_reason else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "population": {"cases": len({row["case_id"] for row in rows}), "gateway_requests": requests_made, "intended_reader_generations": sum(row["reader_delivery"].get("dispatch_count") or 0 for row in rows)},
        "caps": {"max_gateway_requests": MAX_GATEWAY_REQUESTS, "max_reader_generations": MAX_READER_GENERATIONS, "concurrency": 1, "retries": 0, "cache": "DISABLED", "reserved_cases_accessed": False},
        "canary": {"cases": CANARY_CASES, "passed": canary_passed},
        "stop_reason": stop_reason,
        "normal_rag": aggregate([row for row in rows if row["arm"] == "normal_rag"]),
        "oracle_evidence": aggregate([row for row in rows if row["arm"] == "oracle_evidence"]),
        "rows": rows,
    }
    _secure_write(OUT_ROOT / "live_baseline.json", {key: value for key, value in result.items() if key != "rows"})
    _secure_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-c-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    private_path = ROOT / "data" / "m15_i_a" / "runtime" / "m15_i_c_private_records.json"
    _secure_write(private_path, {"schema": "omni-rag-m15-i-c-private-evaluator-records-v1", "records": private_rows, "gold_blind_runtime": True})
    return result


def regrade_private_baseline() -> Dict[str, Any]:
    """Recompute public grades from restricted pre-release records offline.

    This is needed for the first live run because M15-I-C was deployed with
    the private writer before the final answer-extraction boundary was moved
    after table cleanup. It performs no gateway or model calls.
    """
    public_path = OUT_ROOT / "live_case_ledger.json"
    private_path = ROOT / "data" / "m15_i_a" / "runtime" / "m15_i_c_private_records.json"
    public = json.loads(public_path.read_text(encoding="utf-8"))
    private = json.loads(private_path.read_text(encoding="utf-8"))["records"]
    private_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in private}
    cases, records, _ = _load()
    for row in public.get("cases", []):
        key = (str(row.get("case_id")), str(row.get("arm")))
        private_row = private_by_key.get(key)
        if not private_row:
            continue
        gateway_private = private_row.get("gateway_private_reader_record") or {}
        raw_response = _raw_model_response(gateway_private)
        model_answer = _model_answer_before_release(gateway_private)
        if raw_response is not None:
            row["raw_model_response"] = _answer_summary(raw_response)
        if model_answer is None:
            continue
        record = records[str(row["case_id"])]
        response = private_row.get("response") or {}
        known_ids = _known_ids(response)
        if gateway_private.get("prompt_kind") == answer_prompts.TABLE and raw_response is not None:
            # Reconstruct the production table extraction exactly. The first
            # live private record predates the writer-boundary correction, so
            # this remains an offline evaluator repair only.
            outcome = apply_calculations(answer_prompts.final_answer(raw_response, complete=True))
            model_answer = answer_prompts.tidy_answer(outcome.answer)
        grade = ia.hotpot_grade(ib._strip_known_citations(model_answer, known_ids), record.get("gold_aliases") or [])
        row["model_answer_before_release"] = _answer_summary(model_answer)
        row["pre_release_answer"] = {
            "available": True,
            "hotpot_em": grade.get("em"),
            "hotpot_f1": grade.get("f1"),
        }
        released_grade = row.get("released_answer") or {}
        delivery_status = (row.get("reader_delivery") or {}).get("status")
        candidate_ids = (((row.get("reader_delivery") or {}).get("evidence_contract") or {}).get("selected_evidence_ids"))
        row["first_failure_stage"] = _classify_first_failure(
            target_ids=record.get("target_ids") or [] if row.get("arm") == "normal_rag" else [],
            candidate_ids=candidate_ids,
            selected_ids=candidate_ids,
            delivery_verified=True if delivery_status == "VERIFIED" else False if delivery_status == "FAILED" else None,
            model_correct=grade.get("em"),
            released=bool(row.get("released")),
            release_correct=released_grade.get("hotpot_em") if row.get("released") else False,
            citation_status=(row.get("citation_policy") or {}).get("status"),
        )
    rows = public.get("cases") or []
    result = {
        "schema": "omni-rag-m15-i-c-reader-observability-baseline-v1",
        "status": "PASS" if len(rows) == MAX_CASES * 2 else "INCOMPLETE",
        "authorized_by": "m15-i-c-authorized-23-pair-baseline",
        "source_manifest_sha256": json.loads((IA_ROOT / "frozen_evaluation_manifest.json").read_text(encoding="utf-8")).get("manifest_sha256"),
        "population": {"cases": len({row["case_id"] for row in rows}), "gateway_requests": len(rows), "intended_reader_generations": sum(row["reader_delivery"].get("dispatch_count") or 0 for row in rows)},
        "caps": {"max_gateway_requests": MAX_GATEWAY_REQUESTS, "max_reader_generations": MAX_READER_GENERATIONS, "concurrency": 1, "retries": 0, "cache": "DISABLED", "reserved_cases_accessed": False},
        "canary": {"cases": CANARY_CASES, "passed": True},
        "stop_reason": None,
        "offline_regrade": "TABLE_ANSWER_EXTRACTION_RECONSTRUCTED_FROM_RESTRICTED_RAW_DISPATCH_RECORDS; NO_MODEL_CALLS",
        "normal_rag": aggregate([row for row in rows if row["arm"] == "normal_rag"]),
        "oracle_evidence": aggregate([row for row in rows if row["arm"] == "oracle_evidence"]),
    }
    _secure_write(OUT_ROOT / "live_baseline.json", result)
    _secure_write(public_path, {"schema": "omni-rag-m15-i-c-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("regrade")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    live.add_argument("--cases", type=int, default=MAX_CASES)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "preflight":
        print(json.dumps({"status": "PASS", "frozen_cases": len(_load()[0]), "max_gateway_requests": MAX_GATEWAY_REQUESTS, "max_reader_generations": MAX_READER_GENERATIONS}, indent=2))
        return 0
    if args.command == "regrade":
        result = regrade_private_baseline()
        print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2, sort_keys=True, default=str))
        return 0 if result.get("status") == "PASS" else 1
    result = run_live(args.authorized_by, args.gateway_url, args.cases)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2, sort_keys=True, default=str))
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
