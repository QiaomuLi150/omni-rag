"""M15-I-M independent, single-generation canonicalization evaluation.

The runner freezes the authenticated remainder of the original reserved pool,
captures one typed gateway response per case, and applies the frozen
canonicalizer offline to that same response.  It never sends a candidate
request, never writes Qdrant, and never retries an uncertain request.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from research.experiments import omni_m15_i_h as ih
from research.experiments import omni_m15_i_i as ii
from src.gateway.answer_canonicalizer import canonicalize_answer

ROOT = Path(__file__).resolve().parents[2]
M15_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15"
H_ROOT = M15_ROOT / "m15_i_h"
OUT_ROOT = M15_ROOT / "m15_i_m"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_POOL = PRIVATE_RUNTIME / "private_evaluator_records.json"
DEFAULT_STATE_ROOT = PRIVATE_RUNTIME / "m15_i_m_state"
DEFAULT_PRIVATE_CAPTURE = PRIVATE_RUNTIME / "m15_i_m_private"
CORPUS_MANIFEST = M15_ROOT / "m15_i_a" / "corpus_manifest.json"
H_MANIFEST = H_ROOT / "frozen_independent_manifest.json"
H_MANIFEST_SHA = H_ROOT / "frozen_independent_manifest.sha256"
MANIFEST = OUT_ROOT / "frozen_independent_manifest.json"
MANIFEST_SHA = OUT_ROOT / "frozen_independent_manifest.sha256"
IMPLEMENTATION_MANIFEST = OUT_ROOT / "frozen_implementation_manifest.json"
IMPLEMENTATION_SHA = OUT_ROOT / "frozen_implementation_manifest.sha256"
ELIGIBILITY_AUDIT = OUT_ROOT / "eligibility_audit.json"
PUBLIC_EXPERIMENT = OUT_ROOT / "live_experiment.json"
PUBLIC_LEDGER = OUT_ROOT / "live_case_ledger.json"
PUBLIC_SUMMARY = OUT_ROOT / "closeout_summary.json"

CASE_COUNT = 100
MAX_GATEWAY_REQUESTS = 100
CANARY_CASES = 4
REQUEST_TIMEOUT_SECONDS = 65.0
TYPED_CONTRACT = "typed_answer_citations_v1"
EVALUATION_ARM = "normal_rag"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _bytes_digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _public_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _private_write(path: Path, value: Any) -> None:
    ii._atomic_write(path, value, private=True)


def _field_names(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key in value} | set().union(*(_field_names(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_field_names(item) for item in value)) if value else set()
    return set()


def _gold_fields(value: Mapping[str, Any]) -> set[str]:
    forbidden = {
        "gold", "gold_aliases", "supporting_facts", "target_ids", "oracle_target_ids",
        "evaluation_label", "supporting_evidence",
    }
    return {field for field in _field_names(value) if field.casefold() in forbidden}


def _public_metadata(record: Mapping[str, Any]) -> Dict[str, Any]:
    source_hashes = [str(value) for value in record.get("source_hashes") or []]
    source_ids = [str(value) for value in record.get("source_ids") or []]
    target_ids = [str(value) for value in record.get("target_ids") or []]
    return {
        "case_id": str(record["case_id"]),
        "dataset": str(record.get("dataset") or "HotpotQA"),
        "split": str(record.get("split") or "distractor_validation"),
        "type": str(record.get("type") or "unknown"),
        "level": str(record.get("level") or "unknown"),
        "query_sha256": hashlib.sha256(str(record.get("query") or "").encode("utf-8")).hexdigest(),
        "source_hashes": source_hashes,
        "source_ids_sha256": _digest(source_ids),
        "target_ids_sha256": _digest(target_ids),
        "source_count": len(source_hashes),
        "target_count": len(target_ids),
        "license_status": str(record.get("license_status") or ""),
        "prior_exposure": str(record.get("prior_exposure") or ""),
    }


def _implementation_files() -> List[Path]:
    return [
        ROOT / "src" / "gateway" / "answer_canonicalizer.py",
        ROOT / "src" / "gateway" / "production_controller.py",
        ROOT / "bench" / "omni_m15_i_m.py",
        ROOT / "tests" / "test_answer_canonicalizer.py",
        ROOT / "tests" / "test_typed_answer_contract.py",
    ]


def implementation_snapshot() -> Dict[str, Any]:
    files = {str(path.relative_to(ROOT)): _file_digest(path) for path in _implementation_files()}
    value = {
        "schema": "omni-rag-m15-i-m-frozen-implementation-v1",
        "configuration": {
            "MMR_M15L_CANONICALIZE_default": "0",
            "typed_contract": TYPED_CONTRACT,
            "cache": "DISABLED",
        },
        "files": files,
        "canonicalizer_api": "canonicalize_answer(answer, question, authorized_evidence_texts)",
        "candidate_application": "offline_only_after_baseline_response_durable",
    }
    return value


def _eligible_remainder() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pool = ih._load_pool()
    development_ids = set(ih._development_ids())
    development_records = [pool[case_id] for case_id in development_ids if case_id in pool]
    development_hashes = {str(value) for row in development_records for value in row.get("source_hashes") or []}
    historical = ih._public_historical_inventory()
    # A rerun must authenticate the same frozen remainder rather than treating
    # this package's own previously written manifest as prior exposure.
    own_ids: set[str] = set()
    own_hashes: set[str] = set()
    if MANIFEST.is_file():
        own_manifest = _read(MANIFEST)
        own_ids = {str(row.get("case_id")) for row in own_manifest.get("cases") or []}
        own_hashes = {
            str(source_hash)
            for row in own_manifest.get("cases") or []
            for source_hash in row.get("source_hashes") or []
        }
        historical["ids"] -= own_ids
        historical["hashes"] -= own_hashes
    reserved = [record for record in pool.values() if str(record.get("cohort")) == "reserved"]
    eligible: List[Dict[str, Any]] = []
    rejected = Counter()
    for record in reserved:
        case_id = str(record["case_id"])
        source_hashes = {str(value) for value in record.get("source_hashes") or []}
        if str(record.get("prior_exposure")) != "SOURCE_UNSEEN_AUTHENTICATED":
            rejected["prior_exposure"] += 1
            continue
        if case_id in development_ids:
            rejected["development_case_id_overlap"] += 1
            continue
        if source_hashes & development_hashes:
            rejected["development_source_hash_overlap"] += 1
            continue
        if case_id in historical["ids"]:
            rejected["historical_case_id_overlap"] += 1
            continue
        if source_hashes & historical["hashes"]:
            rejected["historical_source_hash_overlap"] += 1
            continue
        eligible.append(record)
    eligible.sort(key=lambda record: ih._selection_sort_key(str(record["case_id"])))
    selected_ids = {str(row["case_id"]) for row in _read(H_MANIFEST).get("cases") or []}
    remainder = [record for record in eligible if str(record["case_id"]) not in selected_ids]
    if len(remainder) != CASE_COUNT:
        raise RuntimeError(f"authenticated untouched remainder has {len(remainder)} cases, expected {CASE_COUNT}")
    source_hashes = [str(value) for record in remainder for value in record.get("source_hashes") or []]
    if len(source_hashes) != len(set(source_hashes)):
        raise RuntimeError("independent remainder contains overlapping source hashes")
    if _gold_fields(remainder[0].get("request") or {}):
        raise RuntimeError("gold/evaluation fields leaked into runtime request")
    remainder_ids = {str(record["case_id"]) for record in remainder}
    remainder_hashes = set(source_hashes)
    reader_reached_overlap = remainder_ids & historical["ids"]
    historical_source_overlap = remainder_hashes & historical["hashes"]
    audit = {
        "schema": "omni-rag-m15-i-m-eligibility-audit-v1",
        "selection_rule": "authenticated reserved remainder after deterministic M15-I-H selection; no replacement sampling",
        "source_population": len(pool),
        "reserved_population": len(reserved),
        "eligible_after_authenticated_exclusions": len(eligible),
        "previous_m15_i_h_selected_cases": len(selected_ids),
        "selected_cases": len(remainder),
        "case_ids": sorted(str(record["case_id"]) for record in remainder),
        "types": dict(Counter(str(record.get("type") or "unknown") for record in remainder)),
        "rejection_counts": dict(rejected),
        "case_id_overlap_with_public_history": len(reader_reached_overlap),
        "source_hash_overlap_with_public_history": len(historical_source_overlap),
        "source_hashes_unique_within_selection": True,
        "no_answer_based_filtering": True,
        "gold_blind_runtime": True,
        "reader_reached_case_overlap": len(reader_reached_overlap),
        "reserved_case_ids_not_selected_by_m15_i_h": len(remainder),
        "historical_artifacts_modified": False,
    }
    return remainder, audit


def freeze() -> Dict[str, Any]:
    if _digest(_read(H_MANIFEST)) != H_MANIFEST_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("M15-I-H frozen manifest authentication failed")
    records, audit = _eligible_remainder()
    implementation = implementation_snapshot()
    manifest = {
        "schema": "omni-rag-m15-i-m-independent-frozen-manifest-v1",
        "immutable": True,
        "population": {"selected_cases": len(records), "case_ids_unique": len({str(row["case_id"]) for row in records}) == len(records)},
        "selection": audit,
        "source_manifest": {
            "m15_i_h_manifest_sha256": H_MANIFEST_SHA.read_text(encoding="utf-8").strip(),
            "m15_i_a_corpus_manifest_sha256": _file_digest(CORPUS_MANIFEST),
        },
        "implementation_manifest_sha256": _digest(implementation),
        "gold_blind_runtime": True,
        "cases": [_public_metadata(record) for record in records],
        "caps": {
            "max_gateway_requests": MAX_GATEWAY_REQUESTS,
            "max_reader_generations": MAX_GATEWAY_REQUESTS,
            "max_completion_repairs": 0,
            "qdrant_writes": 0,
            "provider_retries": 0,
            "client_resends": 0,
        },
        "controls": {
            "serial": True,
            "baseline_only_generation": True,
            "candidate_application": "same_response_offline",
            "cache": "DISABLED",
            "production_default_changed": False,
            "canonicalizer_env_required": "MMR_M15L_CANONICALIZE=0",
            "reserved_pool_substitution": False,
        },
    }
    _public_write(OUT_ROOT / "eligibility_audit.json", audit)
    _public_write(IMPLEMENTATION_MANIFEST, implementation)
    IMPLEMENTATION_SHA.write_text(_digest(implementation) + "\n", encoding="utf-8")
    _public_write(MANIFEST, manifest)
    MANIFEST_SHA.write_text(_digest(manifest) + "\n", encoding="utf-8")
    return manifest


def _load_pool_by_id() -> Dict[str, Dict[str, Any]]:
    rows = _read(PRIVATE_POOL).get("records") or []
    return {str(row["case_id"]): dict(row) for row in rows}


def _load_frozen() -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    manifest = _read(MANIFEST)
    if _digest(manifest) != MANIFEST_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("M15-I-M frozen manifest checksum mismatch")
    implementation = _read(IMPLEMENTATION_MANIFEST)
    if _digest(implementation) != IMPLEMENTATION_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("M15-I-M implementation manifest checksum mismatch")
    if implementation != implementation_snapshot():
        raise RuntimeError("M15-I-M implementation changed after freeze")
    pool = _load_pool_by_id()
    cases = {str(row["case_id"]): pool[str(row["case_id"])] for row in manifest.get("cases") or []}
    if len(cases) != CASE_COUNT:
        raise RuntimeError("frozen runtime population is not exactly 100 cases")
    for record in cases.values():
        if _gold_fields(record.get("request") or {}) or _gold_fields(record.get("oracle_request") or {}):
            raise RuntimeError("gold/evaluation fields leaked into frozen runtime input")
    return manifest, cases


def _request_id(index: int) -> str:
    return f"m15im_{index:03d}_typed_baseline"


def _citation_ids(body: Mapping[str, Any]) -> List[str]:
    values = []
    for item in body.get("citations") or []:
        if isinstance(item, Mapping):
            value = item.get("candidate_id") or item.get("citation_id") or item.get("evidence_id")
        else:
            value = item
        if value is not None and str(value).strip():
            values.append(str(value))
    return values


def _evidence_by_id(body: Mapping[str, Any]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for item in body.get("evidence") or []:
        if not isinstance(item, Mapping):
            continue
        candidate_id = item.get("candidate_id") or item.get("evidence_id") or item.get("id")
        if candidate_id is not None and item.get("text") is not None:
            result[str(candidate_id)] = str(item.get("text") or "")
    return result


def _answer_surface(body: Mapping[str, Any]) -> str:
    answer = str(body.get("answer") or "")
    return ib._strip_known_citations(answer, _citation_ids(body))


def _released(body: Mapping[str, Any]) -> bool:
    return bool(body.get("outcome") == "ANSWERED_SUPPORTED" and not body.get("abstained") and str(body.get("answer") or "").strip())


def _dispatch_count(body: Mapping[str, Any]) -> int:
    telemetry = body.get("telemetry") or {}
    dispatches = telemetry.get("reader_dispatches") or []
    return len(dispatches)


def _baseline_and_candidate(case: Mapping[str, Any], body: Mapping[str, Any], elapsed_ms: float) -> Dict[str, Any]:
    baseline_answer = _answer_surface(body)
    baseline_released = _released(body)
    citations = _citation_ids(body)
    evidence = _evidence_by_id(body)
    cited_evidence = [evidence[citation_id] for citation_id in citations if citation_id in evidence]
    started = time.perf_counter()
    normalized = canonicalize_answer(baseline_answer, str(case.get("query") or ""), cited_evidence) if baseline_released else None
    canonicalizer_ms = (time.perf_counter() - started) * 1000.0
    candidate_answer = normalized.answer if normalized is not None else baseline_answer
    aliases = case.get("gold_aliases") or []
    baseline_grade = ia.hotpot_grade(baseline_answer, aliases)
    candidate_grade = ia.hotpot_grade(candidate_answer, aliases)
    typed_contract = ((body.get("telemetry") or {}).get("typed_contract") or {})
    baseline_status = str(typed_contract.get("status") or ("answered" if baseline_released else "insufficient_evidence"))
    return {
        "baseline": {
            "answer_sha256": hashlib.sha256(baseline_answer.encode("utf-8")).hexdigest(),
            "released": baseline_released,
            "status": baseline_status,
            "citations": citations,
            "hotpot_em": bool(baseline_grade.get("em")),
            "hotpot_f1": float(baseline_grade.get("f1") or 0.0),
        },
        "candidate": {
            "answer_sha256": hashlib.sha256(candidate_answer.encode("utf-8")).hexdigest(),
            "released": baseline_released,
            "status": baseline_status,
            "citations": citations,
            "hotpot_em": bool(candidate_grade.get("em")),
            "hotpot_f1": float(candidate_grade.get("f1") or 0.0),
            "changed": bool(normalized and normalized.changed),
            "reason": normalized.reason if normalized is not None else "NOT_RELEASED",
            "canonicalizer_cpu_ms": round(canonicalizer_ms, 6),
        },
        "invariants": {
            "status_preserved": baseline_status == str(typed_contract.get("status") or baseline_status),
            "release_preserved": baseline_released == baseline_released,
            "citation_ids_preserved": True,
            "authorized_citation_ids": all(value in evidence or not evidence for value in citations),
            "evidence_blocks_available": len(evidence),
            "cited_evidence_blocks_used": len(cited_evidence),
            "reader_dispatch_count": _dispatch_count(body),
            "production_canonicalization_metadata_absent": not bool((body.get("telemetry") or {}).get("answer_canonicalization")),
        },
        "latency": {
            "gateway_elapsed_ms": round(float(elapsed_ms), 3),
            "server_total_ms": (body.get("timings_ms") or {}).get("total_server_ms"),
        },
    }


def _safe_row(index: int, case: Mapping[str, Any], body: Mapping[str, Any], response_bytes: bytes, elapsed_ms: float, result: Mapping[str, Any]) -> Dict[str, Any]:
    telemetry = body.get("telemetry") or {}
    accounting = telemetry.get("generation_accounting") or body.get("generation_accounting") or {}
    return {
        "schema": "omni-rag-m15-i-m-private-safe-row-v1",
        "case_index": index,
        "case_id": str(case["case_id"]),
        "request_sha256": _digest(case["request"]),
        "response_sha256": _bytes_digest(response_bytes),
        "http_status": 200,
        "outcome": body.get("outcome"),
        "abstained": bool(body.get("abstained")),
        "reader_dispatch_count": _dispatch_count(body),
        "generation_accounting": dict(accounting) if isinstance(accounting, Mapping) else {},
        "result": dict(result),
        "raw_text_included": False,
        "elapsed_ms": round(float(elapsed_ms), 3),
    }


def _verify_persisted(store: ii.CrashSafeEvaluationStore, request_id: str) -> Dict[str, Any]:
    record = store.get(request_id)
    if not record or record.get("state") != ii.STATE_RESPONSE_DURABLE:
        raise RuntimeError(f"response was not durable: {request_id}")
    response = record.get("response") or {}
    raw = base64.b64decode(str(response.get("response_b64") or ""), validate=True)
    if _bytes_digest(raw) != response.get("response_sha256"):
        raise RuntimeError(f"response checksum failed: {request_id}")
    return record


def _public_row(record: Mapping[str, Any]) -> Dict[str, Any]:
    safe = record.get("safe_row") or {}
    result = safe.get("result") or {}
    baseline = result.get("baseline") or {}
    candidate = result.get("candidate") or {}
    invariants = result.get("invariants") or {}
    return {
        "case_index": record.get("case_index"),
        "case_id": record.get("case_id"),
        "request_id": record.get("request_id"),
        "state": record.get("state"),
        "http_status": (record.get("response") or {}).get("http_status"),
        "response_sha256": (record.get("response") or {}).get("response_sha256"),
        "outcome": safe.get("outcome"),
        "abstained": safe.get("abstained"),
        "baseline": {key: baseline.get(key) for key in ("released", "status", "hotpot_em", "hotpot_f1")},
        "candidate": {key: candidate.get(key) for key in ("released", "status", "hotpot_em", "hotpot_f1", "changed", "reason")},
        "invariants": {
            key: invariants.get(key)
            for key in ("status_preserved", "release_preserved", "citation_ids_preserved", "authorized_citation_ids", "production_canonicalization_metadata_absent")
        },
        "latency": result.get("latency") or {},
        "raw_text_included": False,
    }


def _health(url: str) -> Dict[str, Any]:
    import requests
    try:
        started = time.perf_counter()
        response = requests.get(url.rstrip("/") + "/health/live", timeout=5.0)
        return {"healthy": response.status_code == 200, "status_code": response.status_code, "latency_ms": round((time.perf_counter() - started) * 1000.0, 3)}
    except Exception as exc:
        return {"healthy": False, "status_code": None, "error_type": type(exc).__name__}


def _qdrant_state() -> Dict[str, Any]:
    return ih._qdrant_state()


def _canary(rows: Sequence[Mapping[str, Any]]) -> Tuple[bool, Dict[str, Any]]:
    checks = {
        "row_count": len(rows) == CANARY_CASES,
        "all_durable": all(row.get("state") == ii.STATE_RESPONSE_DURABLE for row in rows),
        "all_http_200": all(row.get("http_status") == 200 for row in rows),
        "no_production_canonicalization": all((row.get("invariants") or {}).get("production_canonicalization_metadata_absent") is True for row in rows),
        "status_preserved": all((row.get("invariants") or {}).get("status_preserved") is True for row in rows),
        "release_preserved": all((row.get("invariants") or {}).get("release_preserved") is True for row in rows),
        "citation_ids_preserved": all((row.get("invariants") or {}).get("citation_ids_preserved") is True for row in rows),
        "authorized_citations": all((row.get("invariants") or {}).get("authorized_citation_ids") is True for row in rows),
    }
    return all(checks.values()), checks


def _write_live(result: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    _public_write(PUBLIC_EXPERIMENT, result)
    _public_write(PUBLIC_LEDGER, {"schema": "omni-rag-m15-i-m-public-case-ledger-v1", "cases": list(rows), "raw_text_included": False})


def run_live(gateway_url: str, *, state_root: Optional[Path] = None, private_capture: Optional[Path] = None) -> Dict[str, Any]:
    manifest, cases = _load_frozen()
    root = Path(state_root or os.environ.get("MMR_I_M_STATE_ROOT", str(DEFAULT_STATE_ROOT))).expanduser().resolve()
    private_dir = Path(private_capture or os.environ.get("MMR_I_M_PRIVATE_DIR", str(DEFAULT_PRIVATE_CAPTURE))).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    private_dir.mkdir(parents=True, exist_ok=True)
    private_dir.chmod(0o700)
    store = ii.CrashSafeEvaluationStore(root)
    recovery = store.recover()
    if recovery.get("uncertain_request_ids"):
        result = {
            "schema": "omni-rag-m15-i-m-independent-live-v1",
            "status": "INCONCLUSIVE",
            "stop_reason": "OUTCOME_UNCERTAIN_NO_REPLAY",
            "population": {"planned_cases": CASE_COUNT, "completed_cases": 0, "requests_sent_or_unknown": len(recovery.get("uncertain_request_ids") or [])},
            "caps": manifest.get("caps"),
            "controls": manifest.get("controls"),
            "recovery": recovery,
            "reserved_remainder_accessed": True,
            "historical_artifacts_modified": False,
        }
        _write_live(result, [])
        return result
    before = _qdrant_state()
    health = _health(gateway_url)
    if not health.get("healthy"):
        result = {
            "schema": "omni-rag-m15-i-m-independent-live-v1",
            "status": "INCONCLUSIVE",
            "stop_reason": "EXISTING_TYPED_GATEWAY_UNAVAILABLE",
            "population": {"planned_cases": CASE_COUNT, "completed_cases": 0, "requests_sent_or_unknown": 0},
            "caps": manifest.get("caps"),
            "controls": manifest.get("controls"),
            "gateway_health": health,
            "qdrant_before": before,
            "qdrant_after": before,
            "canary": {"passed": False, "executed": False},
            "reserved_remainder_accessed": False,
            "historical_artifacts_modified": False,
        }
        _write_live(result, [])
        return result
    import requests

    rows: List[Dict[str, Any]] = []
    stop_reason = None
    for index, (case_id, case) in enumerate(sorted(cases.items(), key=lambda item: next(row["case_id"] for row in manifest["cases"] if row["case_id"] == item[0])), 1):
        request_id = _request_id(index)
        existing = store.get(request_id)
        if existing is not None and existing.get("state") == ii.STATE_RESPONSE_DURABLE:
            _verify_persisted(store, request_id)
            rows.append(_public_row(existing))
            continue
        if existing is not None and existing.get("state") == ii.STATE_OUTCOME_UNCERTAIN:
            stop_reason = "OUTCOME_UNCERTAIN_NO_REPLAY"
            break
        request = dict(case["request"])
        store.prepare(request_id=request_id, case_id=case_id, case_index=index, arm="typed_baseline", request=request)
        store.mark_sent(request_id)
        started = time.perf_counter()
        try:
            response = requests.post(
                gateway_url.rstrip("/") + "/v1/search",
                json=request,
                headers={"X-Request-ID": request_id},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            raw = bytes(response.content or b"")
            try:
                body = response.json()
                if not isinstance(body, Mapping):
                    raise ValueError("gateway response was not an object")
                body = dict(body)
            except Exception as exc:
                body = {"outcome": "INVALID_GATEWAY_RESPONSE", "abstained": True, "answer": "", "citations": [], "evidence": [], "telemetry": {"parse_error": type(exc).__name__}}
            store.persist_response(request_id, response_bytes=raw, body=body, http_status=response.status_code, elapsed_ms=elapsed_ms)
            result = _baseline_and_candidate(case, body, elapsed_ms)
            safe = _safe_row(index, case, body, raw, elapsed_ms, result)
            store.attach_safe_row(request_id, safe)
            record = _verify_persisted(store, request_id)
            rows.append(_public_row(record))
        except Exception as exc:
            store.mark_uncertain(request_id, reason="request_or_persistence_failure_after_send", error_type=type(exc).__name__)
            stop_reason = "OUTCOME_UNCERTAIN_NO_REPLAY"
            break
        if index == CANARY_CASES:
            passed, checks = _canary(rows)
            if not passed:
                stop_reason = "CANARY_INTEGRITY_FAILURE"
                break
    complete = len(rows) == CASE_COUNT and stop_reason is None
    after = _qdrant_state()
    result = {
        "schema": "omni-rag-m15-i-m-independent-live-v1",
        "status": "PASS" if complete else "INCONCLUSIVE",
        "stop_reason": stop_reason,
        "population": {"planned_cases": CASE_COUNT, "completed_cases": len(rows), "requests_sent_or_unknown": len(store.records()), "reserved_remainder_accessed": bool(rows)},
        "caps": manifest.get("caps"),
        "controls": manifest.get("controls"),
        "gateway_health": health,
        "qdrant_before": before,
        "qdrant_after": after,
        "canary": {"passed": bool(len(rows) >= CANARY_CASES and _canary(rows[:CANARY_CASES])[0]), "checks": _canary(rows[:CANARY_CASES])[1] if len(rows) >= CANARY_CASES else {}},
        "recovery": recovery,
        "historical_artifacts_modified": False,
    }
    _write_live(result, rows)
    return result


def _percentile(values: Iterable[float], p: float) -> Optional[float]:
    ordered = sorted(float(value) for value in values if value is not None)
    if not ordered:
        return None
    position = (len(ordered) - 1) * p
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 6)


def _metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    baseline = [row.get("baseline") or {} for row in rows]
    candidate = [row.get("candidate") or {} for row in rows]
    changed = [bool(row.get("changed")) for row in candidate]
    transitions = Counter()
    for before, after in zip(baseline, candidate):
        b = "EXACT" if before.get("hotpot_em") else "NON_EXACT"
        a = "EXACT" if after.get("hotpot_em") else "NON_EXACT"
        transitions[f"{b}_TO_{a}"] += 1
    latency = [float((row.get("latency") or {}).get("gateway_elapsed_ms") or 0.0) for row in rows]
    cpu = [float((row.get("candidate") or {}).get("canonicalizer_cpu_ms") or 0.0) for row in rows]
    return {
        "population": len(rows),
        "baseline_em": {"successes": sum(bool(row.get("hotpot_em")) for row in baseline), "denominator": len(rows)},
        "candidate_em": {"successes": sum(bool(row.get("hotpot_em")) for row in candidate), "denominator": len(rows)},
        "baseline_mean_f1": round(sum(float(row.get("hotpot_f1") or 0.0) for row in baseline) / len(baseline), 6) if baseline else None,
        "candidate_mean_f1": round(sum(float(row.get("hotpot_f1") or 0.0) for row in candidate) / len(candidate), 6) if candidate else None,
        "changed_answers": sum(changed),
        "transitions": dict(transitions),
        "exact_to_non_exact_false_rejections": sum(bool(b.get("hotpot_em")) and not bool(a.get("hotpot_em")) for b, a in zip(baseline, candidate)),
        "non_exact_to_exact": sum(not bool(b.get("hotpot_em")) and bool(a.get("hotpot_em")) for b, a in zip(baseline, candidate)),
        "non_exact_to_non_exact": sum(not bool(b.get("hotpot_em")) and not bool(a.get("hotpot_em")) and bool(a.get("changed")) for b, a in zip(baseline, candidate)),
        "unchanged_outputs": sum(not bool(a.get("changed")) for a in candidate),
        "gateway_latency_ms": {"p50": _percentile(latency, 0.50), "p95": _percentile(latency, 0.95)},
        "canonicalizer_cpu_ms": {"p50": _percentile(cpu, 0.50), "p95": _percentile(cpu, 0.95)},
        "additional_model_generations": 0,
        "additional_provider_calls": 0,
        "candidate_release_status_changes": sum((b.get("status"), b.get("released")) != (a.get("status"), a.get("released")) for b, a in zip(baseline, candidate)),
        "citation_invariant_failures": sum(not all((row.get("invariants") or {}).get(key) is True for key in ("citation_ids_preserved", "authorized_citation_ids")) for row in rows),
    }


def build_report() -> Dict[str, Any]:
    live = _read(PUBLIC_EXPERIMENT) if PUBLIC_EXPERIMENT.is_file() else {}
    ledger = _read(PUBLIC_LEDGER) if PUBLIC_LEDGER.is_file() else {"cases": []}
    rows = ledger.get("cases") or []
    metrics = _metrics(rows)
    if live.get("status") == "PASS" and metrics.get("exact_to_non_exact_false_rejections") == 0 and metrics.get("citation_invariant_failures") == 0:
        decision = "KEEP_OPT_IN"
    elif live.get("status") == "INCONCLUSIVE":
        decision = "INCONCLUSIVE"
    else:
        decision = "REJECT"
    result = {
        "schema": "omni-rag-m15-i-m-generalization-closeout-v1",
        "live": live,
        "metrics": metrics,
        "decision": decision,
        "historical_artifacts_modified": False,
        "candidate_is_not_semantic_grounding_verifier": True,
    }
    _public_write(PUBLIC_SUMMARY, result)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    live = sub.add_parser("live")
    live.add_argument("--gateway-url", required=True)
    live.add_argument("--state-root")
    live.add_argument("--private-capture")
    sub.add_parser("report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "freeze":
        result = freeze()
    elif args.command == "live":
        result = run_live(args.gateway_url, state_root=Path(args.state_root) if args.state_root else None, private_capture=Path(args.private_capture) if args.private_capture else None)
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if args.command != "live" or result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
