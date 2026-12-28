"""M15-I-J independent legacy-versus-typed HotpotQA evaluation.

This continuation consumes only the authenticated union-excluded population
from M15-I-H and M15-I-I.  It uses a fresh durable namespace and reuses the
M15-I-I crash-safe store; uncertain requests from the prior run are copied to
a separate quarantine namespace and are never replayed.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from research.experiments import omni_m15_i_c as ic
from research.experiments import omni_m15_i_h as ih
from research.experiments import omni_m15_i_i as ii

ROOT = Path(__file__).resolve().parents[2]
M15_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15"
I_H_ROOT = M15_ROOT / "m15_i_h"
I_I_ROOT = M15_ROOT / "m15_i_i"
OUT_ROOT = M15_ROOT / "m15_i_j"
EXCLUSION_LEDGER = OUT_ROOT / "attempted_case_exclusion_ledger.json"
EXCLUSION_SHA = OUT_ROOT / "attempted_case_exclusion_ledger.sha256"
MANIFEST = OUT_ROOT / "frozen_continuation_manifest.json"
MANIFEST_SHA = OUT_ROOT / "frozen_continuation_manifest.sha256"
PUBLIC_EXPERIMENT = OUT_ROOT / "live_experiment.json"
PUBLIC_LEDGER = OUT_ROOT / "live_case_ledger.json"
PUBLIC_SUMMARY = OUT_ROOT / "closeout_summary.json"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_POOL = PRIVATE_RUNTIME / "private_evaluator_records.json"
DEFAULT_STATE_ROOT = PRIVATE_RUNTIME / "m15_i_j_state"
QUARANTINE_ROOT = PRIVATE_RUNTIME / "m15_i_j_uncertain_quarantine"
CORPUS_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a" / "corpus_manifest.json"

ORIGINAL_MANIFEST_SHA = "48a1d2fdf1ed63132950735be7e0fbcc24304bf765fbbd45ced20f05339c4be6"
EXPECTED_CASES = 92
MAX_GATEWAY_REQUESTS = EXPECTED_CASES * 2
MAX_GENERATIONS_PER_REQUEST = 2
MAX_TOTAL_GENERATIONS = MAX_GATEWAY_REQUESTS * MAX_GENERATIONS_PER_REQUEST
CANARY_PAIRS = 4
REQUEST_TIMEOUT_SECONDS = 65.0
TYPED_CONTRACT = "typed_answer_citations_v1"
EVALUATION_ARM = "normal_rag"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _bytes_digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _safe_write(path: Path, value: Any, *, private: bool) -> None:
    ii._atomic_write(path, value, private=private)


def _read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_once(path: Path, value: Mapping[str, Any], *, private: bool) -> None:
    if path.exists():
        if _read(path) != dict(value):
            raise RuntimeError(f"immutable artifact already exists with different content: {path}")
        return
    _safe_write(path, value, private=private)


def _write_sha_once(path: Path, digest: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8").strip() != digest:
            raise RuntimeError(f"immutable SHA file already differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(digest + "\n", encoding="utf-8")
    path.chmod(0o644)


def _load_pool() -> Dict[str, Dict[str, Any]]:
    records = _read(PRIVATE_POOL)["records"]
    by_id = {str(row["case_id"]): dict(row) for row in records}
    if len(records) != 224 or len(by_id) != 224:
        raise RuntimeError("M15-I-A private pool is not the expected 224-case population")
    return by_id


def _field_names(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key in value} | set().union(*(_field_names(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_field_names(item) for item in value)) if value else set()
    return set()


def _gold_fields(value: Mapping[str, Any]) -> set[str]:
    forbidden = {"gold", "gold_aliases", "supporting_facts", "target_ids", "oracle_target_ids", "evaluation_label", "supporting_evidence"}
    return {field for field in _field_names(value) if field.casefold() in forbidden}


def _source_manifest() -> Dict[str, Any]:
    source = _read(I_H_ROOT / "frozen_independent_manifest.json")
    source_sha = (I_H_ROOT / "frozen_independent_manifest.sha256").read_text(encoding="utf-8").strip()
    if source_sha != ORIGINAL_MANIFEST_SHA or _digest(source) != ORIGINAL_MANIFEST_SHA:
        raise RuntimeError("M15-I-H frozen manifest is not the authorized source snapshot")
    if source.get("population", {}).get("selected_cases") != 100 or len(source.get("cases") or []) != 100:
        raise RuntimeError("M15-I-H source population is not exactly 100 cases")
    return source


def _h_attempts() -> List[Dict[str, Any]]:
    rows = _read(I_H_ROOT / "live_case_ledger.json").get("cases") or []
    if len(rows) != 8:
        raise RuntimeError(f"M15-I-H attempt ledger has {len(rows)} rows, expected 8")
    attempts = []
    for row in rows:
        attempts.append({
            "source": "M15-I-H",
            "case_id": str(row["case_id"]),
            "request_id": str(row.get("request_id")),
            "arm": str(row.get("arm")),
            "http_status": row.get("http_status"),
            "request_sha256": row.get("request_sha256"),
            "evidence": "committed public attempt ledger",
        })
    return attempts


def _i_attempts() -> List[Dict[str, Any]]:
    rows = []
    state_root = PRIVATE_RUNTIME / "m15_i_i_state"
    state_files = sorted(state_root.glob("request_m15ii_*.json"))
    if len(state_files) != 8:
        raise RuntimeError(f"M15-I-I state namespace has {len(state_files)} request records, expected 8")
    for path in state_files:
        record = _read(path)
        if record.get("state") != ii.STATE_OUTCOME_UNCERTAIN or record.get("response") is not None:
            raise RuntimeError(f"M15-I-I record is not quarantinable uncertain state: {path}")
        rows.append({
            "source": "M15-I-I",
            "case_id": str(record["case_id"]),
            "request_id": str(record["request_id"]),
            "arm": str(record["arm"]),
            "state": str(record["state"]),
            "state_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "evidence": "durable request state; response absent by design",
        })
    if len({str(row["case_id"]) for row in rows}) != 4 or {str(row["arm"]) for row in rows} != {"legacy", "typed"}:
        raise RuntimeError("M15-I-I uncertain records do not describe four paired cases")
    return rows


def _quarantine_uncertain(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    QUARANTINE_ROOT.mkdir(parents=True, exist_ok=True)
    QUARANTINE_ROOT.chmod(0o700)
    copied = []
    for row in records:
        source = PRIVATE_RUNTIME / "m15_i_i_state" / ("request_" + re.sub(r"[^A-Za-z0-9_.-]", "_", str(row["request_id"])) + ".json")
        target = QUARANTINE_ROOT / source.name
        if not source.is_file():
            raise RuntimeError(f"missing uncertain source record: {source}")
        data = _read(source)
        _write_once(target, data, private=True)
        copied.append({"request_id": row["request_id"], "quarantine_file_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    _safe_write(QUARANTINE_ROOT / "quarantine_index.json", {"schema": "omni-rag-m15-i-j-uncertain-quarantine-v1", "records": copied, "gold_blind": True}, private=True)
    return {"root": str(QUARANTINE_ROOT), "records": len(copied), "request_ids": sorted(item["request_id"] for item in copied)}


def freeze() -> Dict[str, Any]:
    source = _source_manifest()
    h_attempts = _h_attempts()
    i_attempts = _i_attempts()
    attempts = h_attempts + i_attempts
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for item in attempts:
        by_case.setdefault(str(item["case_id"]), []).append(item)
    h_cases = {str(item["case_id"]) for item in h_attempts}
    i_cases = {str(item["case_id"]) for item in i_attempts}
    overlap = sorted(h_cases & i_cases)
    if overlap:
        raise RuntimeError(f"M15-I-H and M15-I-I attempted-case sets unexpectedly overlap: {overlap}")
    excluded = sorted(h_cases | i_cases)
    if len(excluded) != 8:
        raise RuntimeError(f"attempted-case union has {len(excluded)} cases, expected 8")
    remaining = [dict(row) for row in source["cases"] if str(row["case_id"]) not in set(excluded)]
    if len(remaining) != EXPECTED_CASES:
        raise RuntimeError(f"eligible continuation has {len(remaining)} cases, expected {EXPECTED_CASES}")
    pool = _load_pool()
    for item in remaining:
        runtime = pool[str(item["case_id"])]
        if _gold_fields(runtime.get("request") or {}) or _gold_fields(runtime.get("oracle_request") or {}):
            raise RuntimeError(f"gold/evaluation field leaked into runtime case {item['case_id']}")
    quarantine = _quarantine_uncertain(i_attempts)
    ledger = {
        "schema": "omni-rag-m15-i-j-attempted-case-exclusion-ledger-v1",
        "immutable": True,
        "source_manifest_sha256": ORIGINAL_MANIFEST_SHA,
        "source_population": 100,
        "m15_i_h_attempt_count": len(h_attempts),
        "m15_i_i_attempt_count": len(i_attempts),
        "case_set_overlap": overlap,
        "excluded_case_ids": excluded,
        "excluded_case_count": len(excluded),
        "attempts": sorted(attempts, key=lambda row: (str(row["source"]), str(row["request_id"]))),
        "uncertain_request_ids_quarantined": quarantine["request_ids"],
        "no_replay_authorized": True,
        "reserved_remainder_accessed": False,
    }
    _write_once(EXCLUSION_LEDGER, ledger, private=False)
    _write_sha_once(EXCLUSION_SHA, _digest(ledger))
    manifest = {
        "schema": "omni-rag-m15-j-independent-continuation-manifest-v1",
        "immutable": True,
        "source_manifest_path": "docs/sdd/omni/m15/m15_i_h/frozen_independent_manifest.json",
        "source_manifest_sha256": ORIGINAL_MANIFEST_SHA,
        "source_selection_manifest_sha256": _digest(source),
        "exclusion_ledger_path": "docs/sdd/omni/m15/m15_i_j/attempted_case_exclusion_ledger.json",
        "exclusion_ledger_sha256": _digest(ledger),
        "source_population": 100,
        "excluded_attempted_population": len(excluded),
        "remaining_population": EXPECTED_CASES,
        "selection_policy": "original M15-I-H deterministic order minus the authenticated union of all M15-I-H and M15-I-I attempted cases; no replacement sampling",
        "gold_blind_runtime": True,
        "separate_reserved_remainder_accessed": False,
        "quarantined_uncertain_namespace": str(QUARANTINE_ROOT),
        "cases": remaining,
        "caps": {
            "max_gateway_requests": MAX_GATEWAY_REQUESTS,
            "max_generations_per_gateway_request": MAX_GENERATIONS_PER_REQUEST,
            "max_total_generations": MAX_TOTAL_GENERATIONS,
            "embedding_request_ceiling": MAX_GATEWAY_REQUESTS,
            "reranker_request_ceiling": MAX_GATEWAY_REQUESTS,
            "qdrant_read_ceiling": MAX_GATEWAY_REQUESTS * 4,
            "qdrant_write_ceiling": 0,
            "provider_retry_ceiling": 0,
        },
    }
    _write_once(MANIFEST, manifest, private=False)
    _write_sha_once(MANIFEST_SHA, _digest(manifest))
    return {"manifest": manifest, "exclusion_ledger": ledger, "quarantine": quarantine}


def _load_continuation() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    manifest = _read(MANIFEST)
    if manifest.get("source_manifest_sha256") != ORIGINAL_MANIFEST_SHA or manifest.get("remaining_population") != EXPECTED_CASES:
        raise RuntimeError("M15-I-J continuation manifest is not the authorized 92-case population")
    if _digest(manifest) != MANIFEST_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("M15-I-J continuation manifest SHA mismatch")
    source = _source_manifest()
    ledger = _read(EXCLUSION_LEDGER)
    if ledger.get("excluded_case_count") != 8 or _digest(ledger) != EXCLUSION_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("M15-I-J exclusion ledger is not immutable/authenticated")
    pool = _load_pool()
    cases = [pool[str(item["case_id"])] for item in manifest.get("cases") or []]
    if len(cases) != EXPECTED_CASES or len({str(item["case_id"]) for item in cases}) != EXPECTED_CASES:
        raise RuntimeError("M15-I-J runtime population is not exactly 92 cases")
    source_ids = {str(item["case_id"]) for item in source.get("cases") or []}
    excluded = set(map(str, ledger.get("excluded_case_ids") or []))
    if {str(item["case_id"]) for item in cases} != source_ids - excluded:
        raise RuntimeError("M15-I-J cases do not equal source minus immutable exclusion union")
    if any(_gold_fields(item.get("request") or {}) or _gold_fields(item.get("oracle_request") or {}) for item in cases):
        raise RuntimeError("gold/evaluation fields leaked into M15-I-J runtime request")
    return manifest, cases


def _state_root(value: Optional[Path] = None) -> Path:
    return Path(value or os.environ.get("MMR_I_J_STATE_ROOT", str(DEFAULT_STATE_ROOT))).expanduser().resolve()


def _private_dirs() -> Dict[str, Path]:
    return {
        "legacy": Path(os.environ.get("MMR_I_J_LEGACY_PRIVATE_DIR", str(PRIVATE_RUNTIME / "m15_i_j_legacy_private"))).expanduser().resolve(),
        "typed": Path(os.environ.get("MMR_I_J_TYPED_PRIVATE_DIR", str(PRIVATE_RUNTIME / "m15_i_j_typed_private"))).expanduser().resolve(),
    }


def _check_private_dirs(private_dirs: Mapping[str, Path]) -> Dict[str, Any]:
    result = {}
    for arm, path in private_dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)
        mode = path.stat().st_mode & 0o777
        if mode != 0o700:
            raise RuntimeError(f"private gateway directory is not mode 700: {path} ({oct(mode)})")
        result[arm] = {"path": str(path), "mode": oct(mode)}
    return result


def preflight_storage(state_root: Optional[Path] = None) -> Dict[str, Any]:
    root = _state_root(state_root)
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    mode = root.stat().st_mode & 0o777
    if mode != 0o700:
        raise RuntimeError(f"state root is not mode 700: {root} ({oct(mode)})")
    synthetic_root = root / "preflight"
    store = ii.CrashSafeEvaluationStore(synthetic_root)
    request = {"query": "m15-i-j-storage-preflight", "run_namespace": "m15-i-j-preflight"}
    body = {"request_id": "m15ij_preflight", "outcome": "PREFLIGHT_ONLY", "answer": "", "citations": [], "telemetry": {}}
    raw = ii._safe_json(body)
    store.prepare(request_id="m15ij_preflight", case_id="preflight", case_index=0, arm="preflight", request=request)
    store.mark_sent("m15ij_preflight")
    store.persist_response("m15ij_preflight", response_bytes=raw, body=body, http_status=200, elapsed_ms=0.1)
    store.attach_safe_row("m15ij_preflight", {"request_id": "m15ij_preflight", "state": ii.STATE_RESPONSE_DURABLE})
    record = store.get("m15ij_preflight")
    response = record["response"]
    marker = {
        "schema": "omni-rag-m15-i-j-storage-preflight-v1",
        "state_root": str(root),
        "state_root_mode": oct(mode),
        "synthetic_root": str(synthetic_root),
        "request_id": "m15ij_preflight",
        "request_sha256": record["request_sha256"],
        "response_sha256": response["response_sha256"],
        "response_body_sha256": _bytes_digest(raw),
        "response_http_status": response["http_status"],
        "intent_state": record["state"],
        "synthetic_request_path_mode": oct(store._request_path("m15ij_preflight").stat().st_mode & 0o777),
        "verified": False,
    }
    _safe_write(root / "storage_preflight.json", marker, private=True)
    return marker


def verify_storage(state_root: Optional[Path] = None) -> Dict[str, Any]:
    root = _state_root(state_root)
    marker_path = root / "storage_preflight.json"
    marker = _read(marker_path)
    if marker.get("state_root") != str(root) or marker.get("state_root_mode") != "0o700":
        raise RuntimeError("storage preflight root binding or permissions failed")
    store = ii.CrashSafeEvaluationStore(root / "preflight")
    record = store.get(str(marker["request_id"]))
    if not record or record.get("state") != ii.STATE_RESPONSE_DURABLE:
        raise RuntimeError("synthetic response is not durably reopened")
    response = record.get("response") or {}
    raw = base64.b64decode(str(response["response_b64"]), validate=True)
    checks = {
        "request_identity": record["request_id"] == marker["request_id"],
        "request_checksum": record["request_sha256"] == marker["request_sha256"],
        "response_checksum": response["response_sha256"] == marker["response_sha256"] == _bytes_digest(raw),
        "response_body_integrity": _digest(response["body"]) == _digest(json.loads(raw.decode("utf-8"))),
        "http_status": response["http_status"] == 200,
        "state_transition": record["state"] == ii.STATE_RESPONSE_DURABLE,
        "request_file_mode": (store._request_path(str(marker["request_id"])).stat().st_mode & 0o777) == 0o600,
    }
    if not all(checks.values()):
        raise RuntimeError(f"durable storage verification failed: {checks}")
    marker["verified"] = True
    marker["verified_checks"] = checks
    marker["verified_pid"] = os.getpid()
    _safe_write(marker_path, marker, private=True)
    return marker


def _verify_binding(root: Path, private_dirs: Mapping[str, Path]) -> Dict[str, Any]:
    marker = _read(root / "storage_preflight.json")
    if marker.get("state_root") != str(root) or marker.get("verified") is not True:
        raise RuntimeError("M15-I-J live run is not bound to a separately verified persistent state root")
    return {"state_root": str(root), "state_root_mode": marker.get("state_root_mode"), "private_dirs": _check_private_dirs(private_dirs), "preflight_checks": marker.get("verified_checks")}


def _request_id(index: int, arm: str) -> str:
    return f"m15ij_{index:03d}_{arm}_{EVALUATION_ARM}"


def _parse_response(response: Any) -> Tuple[bytes, Dict[str, Any]]:
    raw = bytes(response.content or b"")
    try:
        body = response.json()
        if not isinstance(body, Mapping):
            raise ValueError("gateway response was not a JSON object")
        return raw, dict(body)
    except Exception as exc:
        return raw, {"request_id": None, "outcome": "INVALID_GATEWAY_RESPONSE", "abstained": True, "answer": "", "citations": [], "evidence": [], "telemetry": {"parse_error": type(exc).__name__}, "timings_ms": {}, "usage": {}}


def _grader_check(body: Mapping[str, Any], case: Mapping[str, Any], row: Mapping[str, Any]) -> Dict[str, Any]:
    known_ids = ic._known_ids(body)
    answer = ib._strip_known_citations(body.get("answer"), known_ids)
    grade = ia.hotpot_grade(answer, case.get("gold_aliases") or [])
    released = row.get("released_answer") or {}
    return {
        "status": "VERIFIED" if released.get("hotpot_em") == grade.get("em") and abs(float(released.get("hotpot_f1") or 0.0) - float(grade.get("f1") or 0.0)) < 1e-9 else "FAILED",
        "recomputed_em": grade.get("em"),
        "recomputed_f1": grade.get("f1"),
    }


def _make_row(index: int, case: Mapping[str, Any], arm: str, request: Mapping[str, Any], body: Mapping[str, Any], response_sha: str, status: int, elapsed_ms: float, private_dir: Path, request_id: str) -> Dict[str, Any]:
    private_gateway = ic._private_gateway_record(private_dir, request_id)
    row = ii._public_row(case_index=index, case=case, arm=arm, request=request, body=body, response_sha256=response_sha, http_status=status, elapsed_ms=elapsed_ms, private_dir=private_dir, request_id=request_id)
    dispatches = ((body.get("telemetry") or {}).get("reader_dispatches") or []) if isinstance(body.get("telemetry"), Mapping) else []
    dispatch = dispatches[-1] if dispatches else {}
    contract = dispatch.get("evidence_contract") or {}
    identity_verified = bool(
        dispatch.get("reader_input_fingerprint_status") == "RECORDED"
        and dispatch.get("reader_input_fingerprint")
        and dispatch.get("terminal_state") == "COMPLETED"
        and isinstance(contract, Mapping)
        and isinstance(contract.get("delivered_canonical_evidence_ids"), list)
    )
    row["reader_delivery"]["support_status"] = row["reader_delivery"].get("status")
    row["reader_delivery_identity"] = {
        "status": "VERIFIED" if identity_verified else "FAILED",
        "fingerprint_status": dispatch.get("reader_input_fingerprint_status", "MISSING"),
        "terminal_state": dispatch.get("terminal_state"),
        "delivered_block_count": len(contract.get("delivered_canonical_evidence_ids") or []),
    }
    row["run_namespace"] = "m15-i-j"
    row["grader_recomputation"] = _grader_check(body, case, row)
    row["execution_status"] = "EVALUABLE_GATEWAY_RESPONSE" if status == 200 and body.get("outcome") != "INVALID_GATEWAY_RESPONSE" else "EXECUTION_FAILURE"
    row["private_gateway_record_present"] = private_gateway is not None
    return row


def _verify_persisted(store: ii.CrashSafeEvaluationStore, request_id: str) -> Dict[str, Any]:
    record = store.get(request_id)
    if not record or record.get("state") != ii.STATE_RESPONSE_DURABLE:
        raise RuntimeError(f"response was not durable on disk: {request_id}")
    response = record.get("response") or {}
    raw = base64.b64decode(str(response["response_b64"]), validate=True)
    if _bytes_digest(raw) != response.get("response_sha256") or len(raw) != int(response.get("response_bytes") or -1):
        raise RuntimeError(f"persisted response checksum/length failed: {request_id}")
    return record


def _run_request(store: ii.CrashSafeEvaluationStore, index: int, case: Mapping[str, Any], arm: str, endpoint: str, private_dir: Path, total_generations: int) -> Tuple[Optional[Dict[str, Any]], int, Optional[str]]:
    import requests
    request = dict(case["request"])
    request_id = _request_id(index, arm)
    existing = store.get(request_id)
    if existing is not None and existing.get("state") == ii.STATE_RESPONSE_DURABLE:
        body = (existing.get("response") or {}).get("body") or {}
        response = existing["response"]
        _verify_persisted(store, request_id)
        row = _make_row(index, case, arm, request, body, response["response_sha256"], int(response["http_status"]), float(response.get("elapsed_ms") or 0.0), private_dir, request_id)
        store.attach_safe_row(request_id, row)
        return row, 0, None
    if existing is not None and existing.get("state") == ii.STATE_OUTCOME_UNCERTAIN:
        return None, 0, "OUTCOME_UNCERTAIN_NO_REPLAY"
    if total_generations + MAX_GENERATIONS_PER_REQUEST > MAX_TOTAL_GENERATIONS:
        return None, 0, "TOTAL_GENERATION_BUDGET_EXHAUSTED"
    store.prepare(request_id=request_id, case_id=str(case["case_id"]), case_index=index, arm=arm, request=request)
    store.mark_sent(request_id)
    started = time.perf_counter()
    try:
        response = requests.post(endpoint.rstrip("/") + "/v1/search", json=request, headers={"X-Request-ID": request_id}, timeout=REQUEST_TIMEOUT_SECONDS)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw, body = _parse_response(response)
        store.persist_response(request_id, response_bytes=raw, body=body, http_status=response.status_code, elapsed_ms=elapsed_ms)
        _verify_persisted(store, request_id)
    except Exception as exc:
        store.mark_uncertain(request_id, reason="request_or_persistence_failure_after_send", error_type=type(exc).__name__)
        return None, 0, "OUTCOME_UNCERTAIN_NO_REPLAY"
    row = _make_row(index, case, arm, request, body, _bytes_digest(raw), response.status_code, elapsed_ms, private_dir, request_id)
    store.attach_safe_row(request_id, row)
    accounting = row.get("generation_accounting") or {}
    generations = int(accounting.get("logical_reader_dispatches") or 0)
    if row.get("budget_status") == "VIOLATION":
        return row, generations, "GENERATION_BUDGET_VIOLATION"
    return row, generations, None


def _fresh_process_canary_check(root: Path, request_ids: Sequence[str]) -> Dict[str, Any]:
    command = [sys.executable, "-m", "research.experiments.omni_m15_i_j", "verify-canary", "--state-root", str(root)]
    for request_id in request_ids:
        command.extend(["--request-id", request_id])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"fresh-process canary verification failed: {completed.stdout[-1000:]} {completed.stderr[-1000:]}")
    return json.loads(completed.stdout)


def verify_canary(root: Path, request_ids: Sequence[str]) -> Dict[str, Any]:
    store = ii.CrashSafeEvaluationStore(root)
    checks = {}
    for request_id in request_ids:
        record = _verify_persisted(store, request_id)
        checks[request_id] = {
            "state": record.get("state"),
            "response_sha256": (record.get("response") or {}).get("response_sha256"),
            "safe_row": bool(record.get("safe_row")),
            "no_replay_eligible": record.get("state") == ii.STATE_RESPONSE_DURABLE,
        }
    return {"fresh_process": True, "request_count": len(request_ids), "all_durable": all(item["state"] == ii.STATE_RESPONSE_DURABLE for item in checks.values()), "resume_without_dispatch": all(item["no_replay_eligible"] for item in checks.values()), "checks": checks}


def _write_private_aggregate(store: ii.CrashSafeEvaluationStore, root: Path) -> None:
    _safe_write(root / "private_evaluator_records.json", {"schema": "omni-rag-m15-i-j-private-evaluator-records-v1", "gold_blind_runtime": True, "records": store.records()}, private=True)


def _uncertain_public(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "run_namespace": "m15-i-j", "case_index": record.get("case_index"), "case_id": record.get("case_id"), "arm": record.get("arm"), "request_id": record.get("request_id"), "state": ii.STATE_OUTCOME_UNCERTAIN,
        "released": None, "abstained": None, "outcome": "OUTCOME_UNCERTAIN", "execution_status": "INCOMPLETE_EXECUTION", "raw_text_included": False,
    }


def _write_public(manifest: Mapping[str, Any], store: ii.CrashSafeEvaluationStore, *, status: str, stop_reason: Optional[str], binding: Mapping[str, Any], qdrant_before: Mapping[str, Any], qdrant_after: Mapping[str, Any], canary: Mapping[str, Any]) -> Dict[str, Any]:
    rows = store.safe_rows()
    uncertain = [_uncertain_public(record) for record in store.records() if record.get("state") == ii.STATE_OUTCOME_UNCERTAIN]
    all_rows = sorted(rows + uncertain, key=lambda row: (int(row.get("case_index") or 0), 0 if row.get("arm") == "legacy" else 1))
    paired = ii._paired(all_rows)
    result = {
        "schema": "omni-rag-m15-j-independent-live-v1", "status": status, "run_namespace": "m15-i-j", "continuation_manifest_sha256": _digest(manifest), "exclusion_ledger_sha256": manifest["exclusion_ledger_sha256"],
        "population": {
            "planned_cases": EXPECTED_CASES, "completed_case_pairs": sum(store.pair_complete(str(case["case_id"])) for case in manifest.get("cases") or []), "response_durable_requests": sum(record.get("state") == ii.STATE_RESPONSE_DURABLE for record in store.records()), "outcome_uncertain_requests": sum(record.get("state") == ii.STATE_OUTCOME_UNCERTAIN for record in store.records()), "gateway_requests_sent_or_unknown": sum(record.get("state") in {ii.STATE_REQUEST_SENT, ii.STATE_RESPONSE_DURABLE, ii.STATE_OUTCOME_UNCERTAIN} for record in store.records()), "reserved_remainder_accessed": False,
        },
        "caps": manifest["caps"], "controls": {"serial": True, "interleave": "case; legacy then typed", "cache": "DISABLED", "http_retries": 0, "provider_retries": 0, "resends": 0, "qdrant_writes": False, "production_defaults_changed": False, "remote_exactly_once_claim": False},
        "state_counts": store.all_public_state(), "canary": dict(canary), "stop_reason": stop_reason, "storage_binding": dict(binding), "qdrant_before": dict(qdrant_before), "qdrant_after": dict(qdrant_after), "raw_text_included": False,
        "execution_accounting": {"durable_rows": len(rows), "uncertain_rows": len(uncertain), "evaluable_gateway_responses": sum(row.get("execution_status") == "EVALUABLE_GATEWAY_RESPONSE" for row in rows), "execution_failures": sum(row.get("execution_status") != "EVALUABLE_GATEWAY_RESPONSE" for row in rows), "grader_verified_rows": sum((row.get("grader_recomputation") or {}).get("status") == "VERIFIED" for row in rows)},
        "metrics": {"legacy": ii._metrics(rows, "legacy"), "typed": ii._metrics(rows, "typed")}, "paired": paired,
    }
    _safe_write(PUBLIC_EXPERIMENT, result, private=False)
    _safe_write(PUBLIC_LEDGER, {"schema": "omni-rag-m15-j-public-case-ledger-v1", "cases": all_rows, "raw_text_included": False}, private=False)
    return result


def _canary_check(rows: Sequence[Mapping[str, Any]], expected_pairs: int = CANARY_PAIRS) -> Tuple[bool, Dict[str, Any]]:
    expected_rows = expected_pairs * 2
    checks = {
        "row_count": len(rows) == expected_rows,
        "all_response_durable": all(row.get("state") == ii.STATE_RESPONSE_DURABLE for row in rows),
        "all_http_200": all(row.get("http_status") == 200 for row in rows),
        "request_response_identity": all(row.get("response_request_id_matches") is True for row in rows),
        "reader_delivery_identity": all((row.get("reader_delivery_identity") or {}).get("status") == "VERIFIED" for row in rows),
        "citation_authorization": all(((row.get("citation_source_audit") or {}).get("unauthorized_citation_count") or 0) == 0 for row in rows),
        "invalid_citations": all(((row.get("citation_source_audit") or {}).get("invalid_citation_count") or 0) == 0 for row in rows),
        "budget": all(row.get("budget_status") == "WITHIN_CAP" for row in rows),
        "legacy_typed_isolation": all(((row.get("typed_contract") or {}).get("enabled") is (row.get("arm") == "typed")) for row in rows),
        "grader_recomputation": all((row.get("grader_recomputation") or {}).get("status") == "VERIFIED" for row in rows),
        "no_uncontrolled_retries": all((row.get("generation_accounting") or {}).get("provider_retry_telemetry") in (None, 0, [], {}) for row in rows),
    }
    return all(checks.values()), checks


def _qdrant_state() -> Dict[str, Any]:
    return ih._qdrant_state()


def run_live(authorized_by: str, legacy_url: str, typed_url: str, *, state_root: Optional[Path] = None) -> Dict[str, Any]:
    manifest, cases = _load_continuation()
    root = _state_root(state_root)
    private_dirs = _private_dirs()
    binding = _verify_binding(root, private_dirs)
    store = ii.CrashSafeEvaluationStore(root)
    recovery = store.recover()
    if recovery.get("uncertain_request_ids"):
        result = _write_public(manifest, store, status="INCOMPLETE", stop_reason="OUTCOME_UNCERTAIN_NO_REPLAY", binding=binding, qdrant_before={}, qdrant_after={}, canary={"passed": False, "recovery": recovery})
        result["authorized_by"] = authorized_by
        return result
    qdrant_before = _qdrant_state()
    endpoints = {"legacy": legacy_url, "typed": typed_url}
    health = {arm: ih._request_health(url.rstrip("/") + "/health/live") for arm, url in endpoints.items()}
    if not all(item.get("healthy") for item in health.values()):
        result = _write_public(manifest, store, status="BLOCKED", stop_reason="ISOLATED_GATEWAY_HEALTH_FAILED", binding=binding, qdrant_before=qdrant_before, qdrant_after=qdrant_before, canary={"passed": False, "health": health})
        result["authorized_by"] = authorized_by
        result["gateway_health_preflight"] = health
        return result
    total_generations = sum(int((row.get("generation_accounting") or {}).get("logical_reader_dispatches") or 0) for row in store.safe_rows())
    stop_reason: Optional[str] = None
    canary = {"passed": False, "checks": {}, "fresh_process": None, "resume_without_dispatch": None}
    for index, case in enumerate(cases, 1):
        for arm in ("legacy", "typed"):
            if stop_reason:
                break
            row, generations, reason = _run_request(store, index, case, arm, endpoints[arm], private_dirs[arm], total_generations)
            total_generations += generations
            if reason:
                stop_reason = reason
        if stop_reason is None:
            request_ids = [_request_id(index, arm) for arm in ("legacy", "typed")]
            if all((store.get(request_id) or {}).get("state") == ii.STATE_RESPONSE_DURABLE for request_id in request_ids):
                store.mark_pair_complete(str(case["case_id"]), request_ids)
        if index == CANARY_PAIRS and stop_reason is None:
            canary_rows = [row for row in store.safe_rows() if int(row.get("case_index") or 0) <= CANARY_PAIRS]
            passed, checks = _canary_check(canary_rows, expected_pairs=CANARY_PAIRS)
            grader_ok = checks.get("grader_recomputation", False)
            request_ids = [_request_id(case_index, arm) for case_index in range(1, CANARY_PAIRS + 1) for arm in ("legacy", "typed")]
            try:
                fresh = _fresh_process_canary_check(root, request_ids)
            except Exception as exc:
                fresh = {"fresh_process": False, "error_type": type(exc).__name__}
            canary = {"cases": CANARY_PAIRS, "passed": bool(passed and grader_ok and fresh.get("all_durable") and fresh.get("resume_without_dispatch")), "checks": checks, "grader_recomputed": grader_ok, "fresh_process": fresh.get("fresh_process"), "resume_without_dispatch": fresh.get("resume_without_dispatch")}
            if not canary["passed"]:
                stop_reason = "CANARY_INTEGRITY_OR_PERSISTENCE_FAILURE"
                break
    complete_pairs = sum(store.pair_complete(str(case["case_id"])) for case in cases)
    status = "PASS" if stop_reason is None and complete_pairs == EXPECTED_CASES else "INCOMPLETE"
    if stop_reason is None and status != "PASS":
        stop_reason = "INCOMPLETE_CONTINUATION"
    qdrant_after = _qdrant_state()
    _write_private_aggregate(store, root)
    result = _write_public(manifest, store, status=status, stop_reason=stop_reason, binding=binding, qdrant_before=qdrant_before, qdrant_after=qdrant_after, canary=canary)
    result["authorized_by"] = authorized_by
    result["gateway_health_preflight"] = health
    _safe_write(PUBLIC_EXPERIMENT, result, private=False)
    return result


def build_report() -> Dict[str, Any]:
    live = _read(PUBLIC_EXPERIMENT)
    ledger = _read(PUBLIC_LEDGER)
    rows = ledger.get("cases") or []
    result = {
        "schema": "omni-rag-m15-j-independent-generalization-closeout-v1", "live": live, "rows": len(rows), "legacy_metrics": ii._metrics(rows, "legacy"), "typed_metrics": ii._metrics(rows, "typed"), "paired": ii._paired(rows), "development_reference": {"legacy_exact_match": "0/23", "typed_exact_match": "12/23", "typed_mean_f1": 0.706625, "scope": "M15-I-G development only"}, "historical_artifacts_modified": False, "reserved_remainder_accessed": False,
        "decision": "ACCEPT_TYPED_AS_OPT_IN" if live.get("status") == "PASS" and (live.get("paired") or {}).get("typed_minus_legacy_correct_release_rate") is not None and (live.get("paired") or {}).get("typed_minus_legacy_correct_release_rate") > 0 else "INCOMPLETE_SAFE_STOP",
    }
    _safe_write(PUBLIC_SUMMARY, result, private=False)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    pre = sub.add_parser("preflight")
    pre.add_argument("--state-root")
    ver = sub.add_parser("verify-preflight")
    ver.add_argument("--state-root")
    can = sub.add_parser("verify-canary")
    can.add_argument("--state-root", required=True)
    can.add_argument("--request-id", action="append", required=True)
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--legacy-url", required=True)
    live.add_argument("--typed-url", required=True)
    sub.add_parser("report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "freeze":
        result = freeze()
    elif args.command == "preflight":
        result = preflight_storage(Path(args.state_root) if args.state_root else None)
    elif args.command == "verify-preflight":
        result = verify_storage(Path(args.state_root) if args.state_root else None)
    elif args.command == "verify-canary":
        result = verify_canary(Path(args.state_root), args.request_id)
    elif args.command == "live":
        result = run_live(args.authorized_by, args.legacy_url, args.typed_url)
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.command == "live":
        return 0 if result.get("status") == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
