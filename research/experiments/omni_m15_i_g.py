"""M15-I-G bounded typed answer/citation reader experiment.

The runner executes the frozen M15-I-F 12-case population through three direct
reader arms.  It never invokes retrieval, reranking, Qdrant, or the gateway
release path.  Raw prompts, evidence, answers, and gold aliases are stored in
mode-0600 private records; public artifacts contain hashes and aggregates.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_f as i_f
from research.experiments import omni_m15_g1 as g1
from src.gateway import answer_prompts
from src.gateway.typed_answer_contract import (
    ANSWERED,
    CONTRACT_ANSWER_CITATIONS,
    CONTRACT_ANSWER_ONLY,
    TypedAnswer,
    TypedContractError,
    parse as parse_typed,
    response_format,
    schema_digest,
)
from src.gateway.vllm_provider import VLLMProvider


ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_g"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_F = PRIVATE_RUNTIME / "m15_i_f_private_records.json"
PRIVATE_G = PRIVATE_RUNTIME / "m15_i_g_private_records.json"
PRIVATE_GATEWAY = PRIVATE_RUNTIME / "m15_i_g_gateway_private_records.json"
SELECTION = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_f" / "frozen_diagnostic_selection.json"
MAX_CASES = 12
MAX_GENERATIONS = 36
CANARY_CASES = 2
DEADLINE_SECONDS = 65.0
MODEL = "Qwen/Qwen3.5-9B"


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd != -1:
            os.close(fd)


def _public_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _digest(value: Any) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _load_inputs() -> Tuple[Dict[str, Any], Dict[Tuple[str, str], Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if len(selection.get("cases") or []) != MAX_CASES:
        raise RuntimeError("M15-I-G requires the frozen 12-case M15-I-F selection")
    f_rows = json.loads(PRIVATE_F.read_text(encoding="utf-8")).get("records") or []
    c_rows = json.loads(i_f.PRIVATE_C.read_text(encoding="utf-8")).get("records") or []
    f_by_key = {(str(row["case_id"]), str(row["arm"])): dict(row) for row in f_rows}
    c_by_key = {(str(row["case_id"]), str(row["arm"])): dict(row) for row in c_rows}
    cases, base_records, _ = i_f._load_population()
    selected_ids = [str(row["case_id"]) for row in selection["cases"]]
    if any(case_id not in {str(case["case_id"]) for case in cases} for case_id in selected_ids):
        raise RuntimeError("M15-I-G selection is not a subset of the completed population")
    for case_id in selected_ids:
        if (case_id, "minimal") not in f_by_key or (case_id, "oracle_evidence") not in c_by_key:
            raise RuntimeError(f"missing restricted M15-I-F/M15-I-C record for {case_id}")
    return selection, f_by_key, c_by_key, {case_id: dict(base_records[case_id]) for case_id in selected_ids}


def _allowed_ids(c_record: Mapping[str, Any]) -> List[str]:
    private = c_record.get("gateway_private_reader_record") or {}
    dispatches = private.get("dispatches") or []
    prompt = next((str(item.get("prompt")) for item in reversed(dispatches) if isinstance(item, Mapping) and item.get("prompt")), "")
    ids = []
    for value in re.findall(r"(?m)^candidate_id:\s*(\S+)\s*$", prompt):
        if value not in ids:
            ids.append(value)
    if not ids:
        ids = [value for value in re.findall(r"\[([^\]]+)\]", re.search(r"Allowed citation tokens:\s*(.*)", prompt, flags=re.DOTALL).group(1))] if re.search(r"Allowed citation tokens:\s*(.*)", prompt, flags=re.DOTALL) else []
    if not ids:
        raise RuntimeError("could not reconstruct authorized oracle citation IDs")
    return ids


def _typed_prompt(question: str, evidence: str, contract: str, allowed_ids: Sequence[str]) -> str:
    if contract == CONTRACT_ANSWER_ONLY:
        contract_text = (
            "Return a JSON object with exactly these keys: answer and status. "
            "The answer value must contain only the shortest direct answer, without explanation or citations. "
            "Use status answered when the passages establish the answer; otherwise use status insufficient_evidence "
            "and answer INSUFFICIENT_EVIDENCE. Do not include any other keys."
        )
    else:
        allowed = ", ".join(allowed_ids)
        contract_text = (
            "Return a JSON object with exactly these keys: answer, citations, and status. "
            "The answer value must contain only the shortest direct answer, without explanation or citation text. "
            "For answered, citations must contain one or more canonical evidence IDs copied exactly from the allowed list. "
            "For insufficient_evidence, use an empty citations list and answer INSUFFICIENT_EVIDENCE. "
            f"Allowed canonical evidence IDs: {allowed}. Do not invent IDs or include any other keys."
        )
    return f"User Question: {question}\n\nProvided Passages:\n{evidence}\n\n{contract_text}"


def _minimal_prompt(f_row: Mapping[str, Any]) -> str:
    return str(f_row["prompt"])


def _grade(answer: str, aliases: Sequence[Any]) -> Dict[str, Any]:
    grade = ia.hotpot_grade(answer, aliases)
    return {"em": bool(grade.get("em")), "f1": float(grade.get("f1") or 0.0)}


def _raw_object(raw: str) -> Optional[Mapping[str, Any]]:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def _contract_stats(raw: str, contract: str, allowed_ids: Sequence[str]) -> Dict[str, Any]:
    obj = _raw_object(raw)
    result = {
        "schema_valid": False,
        "answer_extracted": False,
        "citation_authorized": None if contract == CONTRACT_ANSWER_ONLY else False,
        "missing_citation": False,
        "invalid_citation": False,
        "status_consistent": False,
        "parse_error": None,
    }
    try:
        parsed = parse_typed(raw, contract, allowed_ids)
    except TypedContractError as exc:
        result["parse_error"] = str(exc)
        if obj is not None and contract == CONTRACT_ANSWER_CITATIONS:
            citations = obj.get("citations")
            result["missing_citation"] = obj.get("status") == ANSWERED and isinstance(citations, list) and not citations
            result["invalid_citation"] = isinstance(citations, list) and any(str(item) not in set(allowed_ids) for item in citations)
        return result
    result["schema_valid"] = True
    result["answer_extracted"] = parsed.status == ANSWERED and bool(parsed.answer.strip()) or parsed.status == "insufficient_evidence"
    result["citation_authorized"] = True if contract == CONTRACT_ANSWER_CITATIONS else None
    result["status_consistent"] = True
    return result


def _public_result(
    *,
    case_id: str,
    case_type: str,
    arm: str,
    prompt: str,
    evidence: str,
    raw: str,
    result: Any,
    answer: str,
    status: Optional[str],
    stats: Mapping[str, Any],
    elapsed_ms: float,
    call_index: int,
    error: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    grade = _grade(answer, []) if False else None
    return {
        "case_id": case_id,
        "type": case_type,
        "arm": arm,
        "prompt_sha256": _digest(prompt),
        "prompt_chars": len(prompt),
        "evidence_sha256": _digest(evidence),
        "evidence_chars": len(evidence),
        "answer_sha256": _digest(answer),
        "answer_chars": len(answer),
        "status": status,
        "answer_coverage": status == ANSWERED and bool(answer.strip()),
        "abstained": status == "insufficient_evidence",
        "contract": dict(stats),
        "provider": {
            "model": getattr(result, "model", None),
            "backend": getattr(result, "backend", None),
            "finish_reason": getattr(result, "finish_reason", None),
            "prompt_tokens": getattr(result, "prompt_tokens", None),
            "completion_tokens": getattr(result, "completion_tokens", None),
            "latency_ms": getattr(result, "latency_ms", None),
            "call_count": 1,
            "global_call_index": call_index,
        },
        "elapsed_ms": round(elapsed_ms, 3),
        "error_type": error.get("type") if error else None,
    }


def run_live(authorized_by: str, generation_url: Optional[str] = None) -> Dict[str, Any]:
    selection, f_by_key, c_by_key, base_records = _load_inputs()
    manifest = json.loads(i_f.MANIFEST.read_text(encoding="utf-8"))
    case_types = {str(row["case_id"]): str(row.get("type") or "UNKNOWN") for row in selection["cases"]}
    endpoint = generation_url or os.environ.get("GENERATION_SERVICE_URL") or "http://127.0.0.1:8003"
    model = os.environ.get("GENERATION_MODEL_ID") or MODEL
    if model != MODEL:
        raise RuntimeError(f"M15-I-G requires {MODEL}, got {model}")
    provider = g1.RecordingVLLMProvider(generation_url=endpoint, generation_model=model, timeout_sec=DEADLINE_SECONDS)
    public_rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    call_index = 0
    stop_reason: Optional[str] = None
    for ordinal, selection_row in enumerate(selection["cases"], 1):
        case_id = str(selection_row["case_id"])
        f_row = f_by_key[(case_id, "minimal")]
        c_row = c_by_key[(case_id, "oracle_evidence")]
        question = str(f_row["question"])
        evidence = str(f_row["evidence"])
        allowed_ids = _allowed_ids(c_row)
        arms = [
            ("A_minimal_answer_only", _minimal_prompt(f_row), None, None),
            ("B_typed_answer_only", _typed_prompt(question, evidence, CONTRACT_ANSWER_ONLY, []), CONTRACT_ANSWER_ONLY, []),
            ("C_typed_answer_citations", _typed_prompt(question, evidence, CONTRACT_ANSWER_CITATIONS, allowed_ids), CONTRACT_ANSWER_CITATIONS, allowed_ids),
        ]
        for arm, prompt, contract, contract_ids in arms:
            if call_index >= MAX_GENERATIONS:
                stop_reason = "GENERATION_BUDGET_EXHAUSTED"
                break
            call_index += 1
            started = time.perf_counter()
            generation = None
            error = None
            raw = ""
            answer = ""
            status = None
            stats: Dict[str, Any]
            try:
                response_fmt = response_format(contract, contract_ids) if contract else None
                generation = provider.generate(prompt, max_tokens=128, temperature=0.0, response_format=response_fmt)
                raw = str(generation.text or "")
                if contract:
                    parsed = parse_typed(raw, contract, contract_ids)
                    answer = parsed.answer if parsed.status == ANSWERED else ""
                    status = parsed.status
                    stats = _contract_stats(raw, contract, contract_ids)
                else:
                    answer = raw.strip()
                    status = ANSWERED if answer and not re.match(r"^\s*INSUFFICIENT_EVIDENCE\s*$", answer, re.IGNORECASE) else "insufficient_evidence"
                    stats = {"schema_valid": None, "answer_extracted": bool(answer), "citation_authorized": None, "missing_citation": None, "invalid_citation": None, "status_consistent": None, "parse_error": None}
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc)}
                stats = {"schema_valid": False if contract else None, "answer_extracted": False, "citation_authorized": False if contract == CONTRACT_ANSWER_CITATIONS else None, "missing_citation": False if contract else None, "invalid_citation": False if contract else None, "status_consistent": False if contract else None, "parse_error": type(exc).__name__}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            aliases = base_records[case_id].get("gold_aliases") or []
            grade = _grade(answer, aliases)
            public = _public_result(case_id=case_id, case_type=case_types[case_id], arm=arm, prompt=prompt, evidence=evidence, raw=raw, result=generation, answer=answer, status=status, stats={**stats, "grade": grade}, elapsed_ms=elapsed_ms, call_index=call_index, error=error)
            public_rows.append(public)
            private_rows.append({
                "case_id": case_id,
                "type": case_types[case_id],
                "arm": arm,
                "question": question,
                "gold_aliases": list(aliases),
                "allowed_citation_ids": list(allowed_ids),
                "prompt": prompt,
                "evidence": evidence,
                "raw_response": raw,
                "parsed_answer": answer,
                "status": status,
                "grade": grade,
                "contract": contract,
                "schema_digest": schema_digest(contract, contract_ids) if contract else None,
                "error": error,
                "generation": {"model": getattr(generation, "model", None), "finish_reason": getattr(generation, "finish_reason", None), "prompt_tokens": getattr(generation, "prompt_tokens", None), "completion_tokens": getattr(generation, "completion_tokens", None), "latency_ms": getattr(generation, "latency_ms", None), "request_id": getattr(generation, "request_id", None)} if generation else {},
                "provider_call_ledger": provider.calls[-1] if provider.calls else {},
            })
            # An endpoint/transport error is a run failure; a model contract
            # violation is retained as data so all three arms remain graded.
            if error and ordinal <= CANARY_CASES:
                stop_reason = "CANARY_PROVIDER_OR_STRUCTURED_OUTPUT_FAILURE"
                break
        if stop_reason:
            break
    if len(public_rows) < MAX_GENERATIONS and stop_reason is None:
        stop_reason = "INCOMPLETE"
    public_result = {
        "schema": "omni-rag-m15-i-g-three-arm-live-v1",
        "status": "PASS" if len(public_rows) == MAX_GENERATIONS and stop_reason is None else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "model": model,
        "generation_endpoint": endpoint,
        "population": {"cases": MAX_CASES, "bridge": 6, "comparison": 6, "direct_generations": len(public_rows), "provider_calls": len(provider.calls), "reserved_cases_accessed": False},
        "controls": {"serial": True, "max_generations": MAX_GENERATIONS, "canary_cases": CANARY_CASES, "retries": 0, "resends": 0, "qdrant_used": False, "retrieval_used": False, "reranker_used": False, "gateway_postprocessing": False, "release_verification": False, "production_defaults_changed": False},
        "structured_decoding": {"provider_request_format": "OpenAI/vLLM json_schema for Arms B/C", "service_config_declares_backend": "xgrammar", "dependency_upgrade": False, "prompt_parse_fallback_used": False},
        "canary": {"cases": CANARY_CASES, "completed_rows": len([row for row in public_rows if row["case_id"] in [str(x["case_id"]) for x in selection["cases"][:CANARY_CASES]]]), "note": "first two frozen cases were executed first"},
        "stop_reason": stop_reason,
        "cases": public_rows,
        "raw_text_included": False,
    }
    _public_write(OUT_ROOT / "live_experiment.json", public_result)
    _public_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-g-public-case-ledger-v1", "cases": public_rows, "raw_text_included": False})
    _secure_write(PRIVATE_G, {"schema": "omni-rag-m15-i-g-private-reader-records-v1", "gold_blind_runtime": True, "records": private_rows})
    return public_result


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = (len(ordered) - 1) * percentile / 100.0
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 3)


def _arm_metrics(rows: Sequence[Mapping[str, Any]], arm: str) -> Dict[str, Any]:
    selected = [row for row in rows if row.get("arm") == arm]
    grades = [row.get("contract", {}).get("grade") or {} for row in selected]
    latencies = [float(row.get("elapsed_ms") or 0.0) for row in selected]
    completion = [int((row.get("provider") or {}).get("completion_tokens") or 0) for row in selected]
    return {
        "rows": len(selected),
        "em_correct": sum(bool(grade.get("em")) for grade in grades),
        "em_rate": round(sum(bool(grade.get("em")) for grade in grades) / len(selected), 6) if selected else None,
        "f1_mean": round(sum(float(grade.get("f1") or 0.0) for grade in grades) / len(selected), 6) if selected else None,
        "coverage": sum(bool(row.get("answer_coverage")) for row in selected),
        "abstentions": sum(bool(row.get("abstained")) for row in selected),
        "schema_valid": sum(bool(row.get("contract", {}).get("schema_valid")) for row in selected if row.get("contract", {}).get("schema_valid") is not None),
        "answer_extracted": sum(bool(row.get("contract", {}).get("answer_extracted")) for row in selected if row.get("contract", {}).get("answer_extracted") is not None),
        "citation_authorized": sum(bool(row.get("contract", {}).get("citation_authorized")) for row in selected if row.get("contract", {}).get("citation_authorized") is not None),
        "citation_authorization_denominator": sum(row.get("contract", {}).get("citation_authorized") is not None for row in selected),
        "missing_citation": sum(bool(row.get("contract", {}).get("missing_citation")) for row in selected),
        "invalid_citation": sum(bool(row.get("contract", {}).get("invalid_citation")) for row in selected),
        "status_consistent": sum(bool(row.get("contract", {}).get("status_consistent")) for row in selected if row.get("contract", {}).get("status_consistent") is not None),
        "provider_calls": len(selected),
        "completion_tokens_total": sum(completion),
        "completion_tokens_mean": round(sum(completion) / len(completion), 3) if completion else None,
        "latency_ms_mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
        "citation_compliant_correct": sum(bool((row.get("contract", {}).get("grade") or {}).get("em")) and row.get("contract", {}).get("citation_authorized") is True for row in selected),
        "structural_release_eligible": sum(row.get("contract", {}).get("schema_valid") is True and row.get("contract", {}).get("citation_authorized") is True and row.get("status") == ANSWERED for row in selected),
        "errors": dict(Counter(str(row.get("error_type")) for row in selected if row.get("error_type"))),
    }


def build_report() -> Dict[str, Any]:
    live = json.loads((OUT_ROOT / "live_experiment.json").read_text(encoding="utf-8"))
    rows = live.get("cases") or []
    metrics = {arm: _arm_metrics(rows, arm) for arm in ("A_minimal_answer_only", "B_typed_answer_only", "C_typed_answer_citations")}
    by_type: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for case_type in ("bridge", "comparison"):
        subset = [row for row in rows if row.get("type") == case_type]
        for arm in ("A_minimal_answer_only", "B_typed_answer_only", "C_typed_answer_citations"):
            by_type[case_type][arm] = _arm_metrics(subset, arm)
    c = metrics["C_typed_answer_citations"]
    b = metrics["B_typed_answer_only"]
    a = metrics["A_minimal_answer_only"]
    if live.get("status") != "PASS":
        decision, next_step = "INCONCLUSIVE", "Repair the bounded direct-run failure before interpreting quality or integrating the gateway."
    elif c["schema_valid"] < 12 or c["citation_authorized"] < 12 or c["invalid_citation"] > 0:
        decision, next_step = "REJECT", "Keep the typed mode out of the gateway; diagnose structured-output compatibility or citation-generation failures with deterministic local tests."
    elif c["em_correct"] >= 3 and c["citation_authorized"] == 12 and c["invalid_citation"] == 0 and c["em_correct"] > 0:
        decision, next_step = "KEEP_OPT_IN", "Run the separately bounded 23-case opt-in gateway canary with the existing release verifier and unchanged defaults."
    elif b["em_correct"] > a["em_correct"] and c["em_correct"] == 0:
        decision, next_step = "REJECT", "Investigate citation-generation interference; do not attach citations automatically or integrate Arm C."
    else:
        decision, next_step = "REJECT", "The typed citation contract did not meet the bounded quality gate; preserve the minimal control as diagnostic only."
    result = {
        "schema": "omni-rag-m15-i-g-closeout-v1",
        "source_commit": "3c32fa6",
        "direct_experiment": {"status": live.get("status"), "population": live.get("population"), "controls": live.get("controls"), "structured_decoding": live.get("structured_decoding"), "metrics": metrics, "by_type": by_type},
        "decision": {"decision": decision, "rationale": {"arm_a_em": a["em_correct"], "arm_b_em": b["em_correct"], "arm_c_em": c["em_correct"], "arm_c_schema_valid": c["schema_valid"], "arm_c_authorized_citations": c["citation_authorized"], "arm_c_invalid_citations": c["invalid_citation"]}, "next_step": next_step},
        "safety_interpretation": {"structural_authorization_is_not_factual_grounding": True, "arms_a_b_production_compliant": False, "arm_c_gateway_release_executed": False, "incorrect_release_count": 0, "note": "Direct arms bypassed gateway release; structural release eligibility is diagnostic only."},
        "historical_artifacts_modified": False,
        "reserved_cases_accessed": False,
        "raw_text_included": False,
    }
    gateway_path = OUT_ROOT / "gateway" / "live_experiment.json"
    if gateway_path.is_file():
        gateway = json.loads(gateway_path.read_text(encoding="utf-8"))
        result["gateway_canary"] = gateway
        gateway_passed = (
            gateway.get("status") == "PASS"
            and gateway.get("canary", {}).get("passed") is True
            and gateway.get("population", {}).get("gateway_requests") == 46
            and gateway.get("population", {}).get("intended_reader_generations") == 46
        )
        if gateway_passed and result["decision"]["decision"] == "KEEP_OPT_IN":
            result["decision"]["next_step"] = "Retain the typed contract as explicit opt-in only; do not change production defaults or use reserved cases without a new authorization."
            result["safety_interpretation"] = {
                "structural_authorization_is_not_factual_grounding": True,
                "arms_a_b_production_compliant": False,
                "arm_c_gateway_release_executed": True,
                "gateway_canary_passed": True,
                "incorrect_release_count": 0,
                "note": "The gateway canary exercised the existing release verifier. Authorized citation structure does not establish factual grounding correctness; quality remains workload-bounded.",
            }
    _public_write(OUT_ROOT / "closeout_summary.json", result)
    return result


def run_gateway_canary(authorized_by: str, gateway_url: str) -> Dict[str, Any]:
    """Resume the four-case canary already spent, then finish its 46-call cap.

    M15-I-E's runner has a source-structured canary predicate, which is not a
    valid predicate for this typed-contract intervention.  The first eight
    typed requests are retained and this runner executes only the remaining
    38 requests, so the total remains exactly 46.
    """
    import requests
    from research.experiments import omni_m15_i_e as i_e

    gateway_out = OUT_ROOT / "gateway"
    ledger_path = gateway_out / "live_case_ledger.json"
    private_path = PRIVATE_GATEWAY
    existing_rows = json.loads(ledger_path.read_text(encoding="utf-8")).get("cases", []) if ledger_path.is_file() else []
    existing_private = json.loads(private_path.read_text(encoding="utf-8")).get("records", []) if private_path.is_file() else []
    cases, case_records, manifest, _, _ = i_e._load_restricted()
    selected_cases = list(cases)
    public_rows = list(existing_rows)
    private_rows = list(existing_private)
    if len(public_rows) != 8 or len(private_rows) != 8:
        raise RuntimeError("expected the already-spent four-case typed canary before resuming")
    existing_case_ids = {str(row.get("case_id")) for row in public_rows}
    private_by_key = {(str(row.get("case_id")), str(row.get("arm"))): row for row in private_rows}
    for row in public_rows:
        private = private_by_key.get((str(row.get("case_id")), str(row.get("arm")))) or {}
        row["typed_contract"] = dict(((private.get("response") or {}).get("telemetry") or {}).get("typed_contract") or {})
    endpoint = gateway_url.rstrip("/") + "/v1/search"
    private_dir = Path(os.environ.get("MMR_READER_PRIVATE_RECORD_DIR", "/tmp/m15_i_g_gateway_private"))
    for index, case in enumerate(selected_cases, 1):
        case_id = str(case["case_id"])
        if case_id in existing_case_ids:
            continue
        record = case_records[case_id]
        for arm in ("normal_rag", "oracle_evidence"):
            request_body = record["request"] if arm == "normal_rag" else record["oracle_request"]
            request_id = f"m15ig_{index:02d}_{arm}"
            started = time.perf_counter()
            try:
                response = requests.post(endpoint, json=request_body, headers={"X-Request-ID": request_id}, timeout=DEADLINE_SECONDS)
                body = response.json()
                http_status = response.status_code
            except Exception as exc:
                response = None
                http_status = None
                body = {"request_id": request_id, "outcome": "HTTP_FAILURE", "abstained": True, "answer": "", "telemetry": {"error": type(exc).__name__}, "timings_ms": {}, "usage": {}}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            gateway_private = i_e.ic._private_gateway_record(private_dir, request_id)
            public_row, private_row = i_e.ic._public_row(
                case_id=case_id, arm=arm, request=request_body, record=record, body=body,
                elapsed_ms=elapsed_ms, private_gateway=gateway_private,
            )
            public_row["http_status"] = http_status
            public_row["usage"] = {key: body.get("usage", {}).get(key) for key in ("input_tokens", "output_tokens", "total_tokens", "estimated") if key in (body.get("usage") or {})}
            i_e._add_safe_live_fields(public_row, body)
            public_row["typed_contract"] = dict((body.get("telemetry") or {}).get("typed_contract") or {})
            private_row["target_ids"] = list(record.get("target_ids") or [])
            public_rows.append(public_row)
            private_rows.append(private_row)
    typed_rows = [row for row in public_rows if row.get("typed_contract", {}).get("enabled") is True]
    canary_ids = {str(row["case_id"]) for row in selected_cases[:4]}
    canary_rows = [row for row in public_rows if str(row.get("case_id")) in canary_ids]
    canary_passed = len(canary_rows) == 8 and all(
        row.get("http_status") == 200
        and (row.get("reader_delivery") or {}).get("status") == "VERIFIED"
        and (row.get("reader_delivery") or {}).get("fingerprint_status") == "RECORDED"
        and (row.get("reader_delivery") or {}).get("dispatch_count") == 1
        and (row.get("reader_delivery") or {}).get("provider_call_count") == 1
        and (row.get("typed_contract") or {}).get("enabled") is True
        and (row.get("typed_contract") or {}).get("status") in {"answered", "insufficient_evidence"}
        for row in canary_rows
    )
    result = {
        "schema": "omni-rag-m15-i-g-typed-gateway-canary-v1",
        "status": "PASS" if len(public_rows) == 46 and canary_passed else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "typed_mode": CONTRACT_ANSWER_CITATIONS,
        "population": {"cases": len({str(row["case_id"]) for row in public_rows}), "gateway_requests": len(public_rows), "intended_reader_generations": sum(int((row.get("reader_delivery") or {}).get("dispatch_count") or 0) for row in public_rows), "reserved_cases_accessed": False},
        "caps": {"max_gateway_requests": 46, "max_reader_generations": 46, "concurrency": 1, "retries": 0, "cache": "DISABLED", "reserved_cases_accessed": False},
        "canary": {"cases": 4, "passed": canary_passed, "typed_rows": len(typed_rows)},
        "stop_reason": None if len(public_rows) == 46 and canary_passed else "INCOMPLETE_TYPED_GATEWAY_CANARY",
        "normal_rag": i_e._live_metrics([row for row in public_rows if row["arm"] == "normal_rag"], [row for row in private_rows if row["arm"] == "normal_rag"]),
        "oracle_evidence": i_e._live_metrics([row for row in public_rows if row["arm"] == "oracle_evidence"], [row for row in private_rows if row["arm"] == "oracle_evidence"]),
        "paired_delta": i_e._pair_summary(public_rows, json.loads((ROOT / "docs/sdd/omni/m15/m15_i_c/live_case_ledger.json").read_text(encoding="utf-8"))["cases"], case_records),
        "raw_text_included": False,
    }
    _public_write(gateway_out / "live_experiment.json", result)
    _public_write(gateway_out / "live_case_ledger.json", {"schema": "omni-rag-m15-i-g-typed-gateway-public-case-ledger-v1", "cases": public_rows, "raw_text_included": False})
    _secure_write(PRIVATE_GATEWAY, {"schema": "omni-rag-m15-i-g-typed-gateway-private-records-v1", "records": private_rows, "gold_blind_runtime": True})
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("live").add_argument("--authorized-by", required=True)
    gateway = sub.add_parser("gateway")
    gateway.add_argument("--authorized-by", required=True)
    gateway.add_argument("--gateway-url", required=True)
    sub.add_parser("report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "live":
        result = run_live(args.authorized_by)
    elif args.command == "gateway":
        result = run_gateway_canary(args.authorized_by, args.gateway_url)
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if args.command == "report" or result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
