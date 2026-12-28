"""M15-I-I crash-safe continuation of the independent typed-contract evaluation.

This runner deliberately excludes the four M15-I-H canary cases.  It keeps the
request intent, response bytes, and safe public row in a restricted durable
state record before considering a pair complete.  A request marked sent but
without a durable response becomes ``OUTCOME_UNCERTAIN`` on restart and is
never replayed automatically.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_c as ic
from research.experiments import omni_m15_i_h as ih

ROOT = Path(__file__).resolve().parents[2]
I_H_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_h"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_i"
CONTINUATION_MANIFEST = OUT_ROOT / "frozen_continuation_manifest.json"
CONTINUATION_SHA = OUT_ROOT / "frozen_continuation_manifest.sha256"
PUBLIC_EXPERIMENT = OUT_ROOT / "live_experiment.json"
PUBLIC_LEDGER = OUT_ROOT / "live_case_ledger.json"
PUBLIC_SUMMARY = OUT_ROOT / "closeout_summary.json"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_POOL = PRIVATE_RUNTIME / "private_evaluator_records.json"
PRIVATE_RECORDS = PRIVATE_RUNTIME / "m15_i_i_private_records.json"
DEFAULT_STATE_ROOT = PRIVATE_RUNTIME / "m15_i_i_state"
CORPUS_MANIFEST = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a" / "corpus_manifest.json"

ORIGINAL_MANIFEST_SHA = "48a1d2fdf1ed63132950735be7e0fbcc24304bf765fbbd45ced20f05339c4be6"
CONTINUATION_CASES = 96
MAX_GATEWAY_REQUESTS = 192
MAX_GENERATIONS_PER_REQUEST = 2
MAX_TOTAL_GENERATIONS = 384
CANARY_PAIRS = 4
REQUEST_TIMEOUT_SECONDS = 65.0
BOOTSTRAP_SEED = 20261114
BOOTSTRAP_REPLICATES = 20_000
TYPED_CONTRACT = "typed_answer_citations_v1"
EVALUATION_ARM = "normal_rag"

STATE_NOT_STARTED = "NOT_STARTED"
STATE_REQUEST_PREPARED = "REQUEST_PREPARED"
STATE_REQUEST_SENT = "REQUEST_SENT"
STATE_RESPONSE_DURABLE = "RESPONSE_DURABLE"
STATE_PAIR_COMPLETE = "PAIR_COMPLETE"
STATE_OUTCOME_UNCERTAIN = "OUTCOME_UNCERTAIN"
REQUEST_STATES = {
    STATE_NOT_STARTED,
    STATE_REQUEST_PREPARED,
    STATE_REQUEST_SENT,
    STATE_RESPONSE_DURABLE,
    STATE_OUTCOME_UNCERTAIN,
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _bytes_digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _text_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _safe_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n").encode("utf-8")


def _atomic_write(path: Path, value: Any, *, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700 if private else 0o755)
    except OSError:
        pass
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    mode = 0o600 if private else 0o644
    fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(_safe_json(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd != -1:
            os.close(fd)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    try:
        path.chmod(mode)
    except OSError:
        pass


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class InjectedCrash(RuntimeError):
    """Raised only by deterministic fault-injection tests."""


class CrashSafeEvaluationStore:
    """Durable request/pair state with conservative restart semantics."""

    def __init__(self, root: Path, *, fault_hook: Optional[Callable[[str], None]] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass
        self.fault_hook = fault_hook

    def _request_path(self, request_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(request_id))[:150]
        return self.root / f"request_{safe}.json"

    def _pair_path(self, case_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(case_id))[:150]
        return self.root / f"pair_{safe}.json"

    def _fault(self, stage: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(stage)

    def _save(self, record: Mapping[str, Any]) -> None:
        _atomic_write(self._request_path(str(record["request_id"])), dict(record), private=True)

    def get(self, request_id: str) -> Optional[Dict[str, Any]]:
        path = self._request_path(request_id)
        return _read_json(path) if path.is_file() else None

    def records(self) -> List[Dict[str, Any]]:
        rows = []
        for path in sorted(self.root.glob("request_*.json")):
            try:
                row = _read_json(path)
            except (OSError, ValueError):
                continue
            if row.get("state") in REQUEST_STATES:
                rows.append(row)
        return rows

    def prepare(self, *, request_id: str, case_id: str, case_index: int, arm: str, request: Mapping[str, Any]) -> Dict[str, Any]:
        existing = self.get(request_id)
        if existing is not None:
            if existing.get("state") == STATE_NOT_STARTED:
                existing["state"] = STATE_REQUEST_PREPARED
                existing["prepared_at"] = time.time()
                self._save(existing)
                self._fault("after_request_intent")
            return existing
        record = {
            "schema": "omni-rag-m15-i-i-request-state-v1",
            "request_id": str(request_id),
            "case_id": str(case_id),
            "case_index": int(case_index),
            "arm": str(arm),
            "evaluation_arm": EVALUATION_ARM,
            "state": STATE_NOT_STARTED,
            "request": dict(request),
            "request_sha256": _digest(request),
            "created_at": time.time(),
            "response": None,
            "safe_row": None,
            "error": None,
        }
        self._save(record)
        record["state"] = STATE_REQUEST_PREPARED
        record["prepared_at"] = time.time()
        self._save(record)
        self._fault("after_request_intent")
        return record

    def mark_sent(self, request_id: str) -> Dict[str, Any]:
        record = self.get(request_id)
        if record is None:
            raise RuntimeError(f"missing request intent for {request_id}")
        if record["state"] == STATE_REQUEST_SENT:
            return record
        if record["state"] != STATE_REQUEST_PREPARED:
            return record
        record["state"] = STATE_REQUEST_SENT
        record["sent_at"] = time.time()
        self._save(record)
        self._fault("after_request_sent")
        return record

    def persist_response(
        self,
        request_id: str,
        *,
        response_bytes: bytes,
        body: Mapping[str, Any],
        http_status: Optional[int],
        elapsed_ms: float,
    ) -> Dict[str, Any]:
        record = self.get(request_id)
        if record is None:
            raise RuntimeError(f"missing request state for {request_id}")
        if record["state"] == STATE_RESPONSE_DURABLE:
            return record
        if record["state"] != STATE_REQUEST_SENT:
            raise RuntimeError(f"cannot persist response from {record['state']} for {request_id}")
        self._fault("after_response_receipt")
        self._fault("before_response_persistence")
        record["state"] = STATE_RESPONSE_DURABLE
        record["response"] = {
            "http_status": http_status,
            "elapsed_ms": round(float(elapsed_ms), 3),
            "response_sha256": _bytes_digest(response_bytes),
            "response_bytes": len(response_bytes),
            "response_b64": base64.b64encode(response_bytes).decode("ascii"),
            "body": dict(body),
        }
        record["response_durable_at"] = time.time()
        self._save(record)
        self._fault("after_response_persistence")
        return record

    def attach_safe_row(self, request_id: str, safe_row: Mapping[str, Any]) -> Dict[str, Any]:
        record = self.get(request_id)
        if record is None or record["state"] != STATE_RESPONSE_DURABLE:
            raise RuntimeError(f"cannot attach safe row for {request_id}")
        record["safe_row"] = dict(safe_row)
        record["safe_row_attached_at"] = time.time()
        self._save(record)
        return record

    def mark_uncertain(self, request_id: str, *, reason: str, error_type: Optional[str] = None) -> Dict[str, Any]:
        record = self.get(request_id)
        if record is None:
            raise RuntimeError(f"missing request state for {request_id}")
        if record["state"] == STATE_RESPONSE_DURABLE:
            return record
        record["state"] = STATE_OUTCOME_UNCERTAIN
        record["error"] = {"reason": str(reason), "error_type": error_type}
        record["uncertain_at"] = time.time()
        self._save(record)
        return record

    def mark_pair_complete(self, case_id: str, request_ids: Sequence[str]) -> Dict[str, Any]:
        states = [self.get(request_id) for request_id in request_ids]
        if any(record is None or record.get("state") != STATE_RESPONSE_DURABLE for record in states):
            raise RuntimeError(f"pair {case_id} is not durably complete")
        self._fault("before_pair_completion")
        pair = {
            "schema": "omni-rag-m15-i-i-pair-state-v1",
            "case_id": str(case_id),
            "state": STATE_PAIR_COMPLETE,
            "request_ids": list(request_ids),
            "response_fingerprints": [str(record["response"]["response_sha256"]) for record in states],
            "completed_at": time.time(),
        }
        _atomic_write(self._pair_path(case_id), pair, private=True)
        self._fault("after_pair_completion")
        return pair

    def pair_complete(self, case_id: str) -> bool:
        path = self._pair_path(case_id)
        if not path.is_file():
            return False
        try:
            return _read_json(path).get("state") == STATE_PAIR_COMPLETE
        except (OSError, ValueError):
            return False

    def recover(self) -> Dict[str, Any]:
        uncertain: List[str] = []
        for record in self.records():
            if record.get("state") in {STATE_REQUEST_PREPARED, STATE_REQUEST_SENT}:
                self.mark_uncertain(str(record["request_id"]), reason="restart_found_no_durable_response")
                uncertain.append(str(record["request_id"]))
        by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for record in self.records():
            if record.get("state") == STATE_RESPONSE_DURABLE:
                by_case[str(record["case_id"])].append(record)
        recovered_pairs = 0
        for case_id, records in by_case.items():
            if len(records) == 2 and {str(row.get("arm")) for row in records} == {"legacy", "typed"} and not self.pair_complete(case_id):
                self.mark_pair_complete(case_id, [str(row["request_id"]) for row in sorted(records, key=lambda item: str(item["arm"]))])
                recovered_pairs += 1
        return {"uncertain_request_ids": uncertain, "recovered_pair_completions": recovered_pairs}

    def safe_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for record in self.records():
            if record.get("state") == STATE_RESPONSE_DURABLE and record.get("safe_row"):
                rows.append(dict(record["safe_row"]))
        return sorted(rows, key=lambda row: int(row.get("execution_order") or 0))

    def all_public_state(self) -> Dict[str, Any]:
        counts = Counter(str(record.get("state")) for record in self.records())
        return dict(sorted(counts.items()))


def _public_write(path: Path, value: Any) -> None:
    _atomic_write(path, value, private=False)


def _load_pool() -> Dict[str, Dict[str, Any]]:
    records = json.loads(PRIVATE_POOL.read_text(encoding="utf-8"))["records"]
    by_id = {str(row["case_id"]): dict(row) for row in records}
    if len(records) != 224 or len(by_id) != 224:
        raise RuntimeError("M15-I-A private pool is not the expected 224-case population")
    return by_id


def _field_names(value: Any) -> set[str]:
    fields: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            fields.add(str(key))
            fields |= _field_names(item)
    elif isinstance(value, list):
        for item in value:
            fields |= _field_names(item)
    return fields


def _gold_fields(request: Mapping[str, Any]) -> set[str]:
    forbidden = {"gold", "gold_aliases", "supporting_facts", "target_ids", "oracle_target_ids", "evaluation_label", "supporting_evidence"}
    return {field for field in _field_names(request) if field.casefold() in forbidden}


def _build_continuation_manifest() -> Dict[str, Any]:
    original = json.loads((I_H_ROOT / "frozen_independent_manifest.json").read_text(encoding="utf-8"))
    source_sha = (I_H_ROOT / "frozen_independent_manifest.sha256").read_text(encoding="utf-8").strip()
    if source_sha != ORIGINAL_MANIFEST_SHA or _digest(original) != ORIGINAL_MANIFEST_SHA:
        raise RuntimeError("M15-I-H frozen manifest SHA-256 does not match the authorized continuation input")
    historical_rows = json.loads((I_H_ROOT / "live_case_ledger.json").read_text(encoding="utf-8")).get("cases") or []
    consumed_ids = sorted({str(row.get("case_id")) for row in historical_rows if row.get("case_id")})
    if len(consumed_ids) != 4 or len(historical_rows) != 8:
        raise RuntimeError(f"expected exactly four consumed M15-I-H cases and eight rows, found {len(consumed_ids)} / {len(historical_rows)}")
    original_cases = list(original.get("cases") or [])
    remaining = [dict(row) for row in original_cases if str(row.get("case_id")) not in set(consumed_ids)]
    if len(remaining) != CONTINUATION_CASES:
        raise RuntimeError(f"continuation population has {len(remaining)} cases, expected {CONTINUATION_CASES}")
    manifest = {
        "schema": "omni-rag-m15-i-i-independent-continuation-manifest-v1",
        "source_manifest_path": "docs/sdd/omni/m15/m15_i_h/frozen_independent_manifest.json",
        "source_manifest_sha256": ORIGINAL_MANIFEST_SHA,
        "source_selection_manifest_sha256": _digest(original),
        "source_population": 100,
        "consumed_m15_i_h_case_ids": consumed_ids,
        "remaining_population": CONTINUATION_CASES,
        "selection_policy": "original M15-I-H deterministic order with the four consumed canary cases excluded; no replacement sampling",
        "gold_blind_runtime": True,
        "separate_reserved_remainder_accessed": False,
        "cases": remaining,
        "caps": {
            "max_gateway_requests": MAX_GATEWAY_REQUESTS,
            "max_generations_per_gateway_request": MAX_GENERATIONS_PER_REQUEST,
            "max_total_generations": MAX_TOTAL_GENERATIONS,
            "embedding_request_ceiling": MAX_GATEWAY_REQUESTS,
            "reranker_request_ceiling": MAX_GATEWAY_REQUESTS,
            "qdrant_read_ceiling": MAX_GATEWAY_REQUESTS * 4,
            "qdrant_write_ceiling": 0,
        },
    }
    _public_write(CONTINUATION_MANIFEST, manifest)
    CONTINUATION_SHA.parent.mkdir(parents=True, exist_ok=True)
    CONTINUATION_SHA.write_text(_digest(manifest) + "\n", encoding="utf-8")
    return manifest


def _load_continuation() -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    manifest = _read_json(CONTINUATION_MANIFEST)
    if manifest.get("source_manifest_sha256") != ORIGINAL_MANIFEST_SHA or manifest.get("remaining_population") != CONTINUATION_CASES:
        raise RuntimeError("continuation manifest is not the authorized 96-case population")
    original = _read_json(I_H_ROOT / "frozen_independent_manifest.json")
    if _digest(original) != ORIGINAL_MANIFEST_SHA:
        raise RuntimeError("original M15-I-H manifest changed")
    pool = _load_pool()
    cases = [pool[str(row["case_id"])] for row in manifest.get("cases") or []]
    if len(cases) != CONTINUATION_CASES or len({str(row["case_id"]) for row in cases}) != CONTINUATION_CASES:
        raise RuntimeError("continuation private population is not exactly 96 cases")
    if any(_gold_fields(row.get("request") or {}) or _gold_fields(row.get("oracle_request") or {}) for row in cases):
        raise RuntimeError("gold/evaluation fields leaked into a continuation request")
    return manifest, cases, pool


def _request_id(case_index: int, arm: str) -> str:
    return f"m15ii_{case_index:03d}_{arm}_{EVALUATION_ARM}"


def _generation_accounting(body: Mapping[str, Any]) -> Dict[str, Any]:
    telemetry = body.get("telemetry") if isinstance(body.get("telemetry"), Mapping) else {}
    dispatches = telemetry.get("reader_dispatches") if isinstance(telemetry.get("reader_dispatches"), list) else []
    repairs = [item for item in dispatches if isinstance(item, Mapping) and ("repair" in str(item.get("authorized_step_id", "")).lower() or "repair" in str(item.get("reason", "")).lower())]
    provider_calls = sum(int(item.get("provider_call_count") or 0) for item in dispatches if isinstance(item, Mapping))
    inference = telemetry.get("inference_dispatches") if isinstance(telemetry.get("inference_dispatches"), Mapping) else {}
    physical = inference.get("physical_dispatch_count")
    violations = []
    if len(dispatches) > MAX_GENERATIONS_PER_REQUEST:
        violations.append("APPLICATION_READER_DISPATCH_CAP_EXCEEDED")
    if provider_calls > MAX_GENERATIONS_PER_REQUEST:
        violations.append("OBSERVED_PROVIDER_CALL_CAP_EXCEEDED")
    return {
        "logical_reader_dispatches": len(dispatches),
        "completion_length_repair_dispatches": sum("completion_length" in str(item.get("authorized_step_id", "")).lower() for item in repairs),
        "repair_dispatches": len(repairs),
        "observed_provider_call_count": provider_calls,
        "controller_physical_dispatch_count": physical,
        "provider_retry_telemetry": telemetry.get("provider_retries"),
        "budget_status": "VIOLATION" if violations else "WITHIN_CAP",
        "budget_violations": violations,
    }


def _parse_response(response: Any) -> Tuple[bytes, Dict[str, Any]]:
    raw = bytes(response.content or b"")
    try:
        body = response.json()
        if not isinstance(body, Mapping):
            raise ValueError("gateway response JSON was not an object")
        return raw, dict(body)
    except Exception as exc:
        return raw, {"request_id": None, "outcome": "INVALID_GATEWAY_RESPONSE", "abstained": True, "answer": "", "citations": [], "evidence": [], "telemetry": {"parse_error": type(exc).__name__}, "timings_ms": {}, "usage": {}}


def _public_row(
    *,
    case_index: int,
    case: Mapping[str, Any],
    arm: str,
    request: Mapping[str, Any],
    body: Mapping[str, Any],
    response_sha256: str,
    http_status: Optional[int],
    elapsed_ms: float,
    private_dir: Optional[Path],
    request_id: str,
) -> Dict[str, Any]:
    gateway_private = ic._private_gateway_record(private_dir, request_id)
    row, _ = ih._make_public_row(
        case_id=str(case["case_id"]),
        config_arm=arm,
        evaluation_arm=EVALUATION_ARM,
        request=request,
        record=case,
        body=body,
        elapsed_ms=elapsed_ms,
        private_gateway=gateway_private,
    )
    accounting = _generation_accounting(body)
    row.update({
        "case_index": int(case_index),
        "type": str(case.get("type") or "unknown"),
        "request_id": request_id,
        "http_status": http_status,
        "execution_order": (case_index - 1) * 2 + (1 if arm == "legacy" else 2),
        "response_sha256": response_sha256,
        "response_request_id": body.get("request_id"),
        "response_request_id_matches": body.get("request_id") in {None, request_id},
        "state": STATE_RESPONSE_DURABLE,
        "generation_accounting": accounting,
    })
    row["provider_accounting"] = dict(row.get("provider_accounting") or {}, **accounting)
    row["reader_generations_per_gateway_request"] = accounting["logical_reader_dispatches"]
    row["completion_repair_used"] = accounting["repair_dispatches"] > 0
    row["budget_status"] = accounting["budget_status"]
    return row


def _uncertain_public(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "case_index": record.get("case_index"),
        "case_id": record.get("case_id"),
        "type": "unknown",
        "arm": record.get("arm"),
        "evaluation_arm": EVALUATION_ARM,
        "request_id": record.get("request_id"),
        "execution_order": (int(record.get("case_index") or 1) - 1) * 2 + (1 if record.get("arm") == "legacy" else 2),
        "state": STATE_OUTCOME_UNCERTAIN,
        "released": None,
        "abstained": None,
        "outcome": "OUTCOME_UNCERTAIN",
        "response_sha256": None,
        "response_request_id_matches": None,
        "reader_delivery": {"status": "UNKNOWN"},
        "citation_policy": {"status": "UNKNOWN"},
        "generation_accounting": {"budget_status": "UNKNOWN"},
        "budget_status": "UNKNOWN",
    }


def _fence_orphaned_gateway_attempts(
    store: CrashSafeEvaluationStore,
    cases: Sequence[Mapping[str, Any]],
    private_dirs: Mapping[str, Path],
) -> List[str]:
    """Fence provider-side attempts whose client state disappeared.

    Presence of a restricted gateway dispatch record proves that a request ID
    was attempted, but does not authorize reconstruction of its response.  A
    missing local state record is therefore conservatively converted into an
    uncertain state and is never replayed.
    """
    fenced = []
    for case_index, _case in enumerate(cases, 1):
        for arm in ("legacy", "typed"):
            request_id = _request_id(case_index, arm)
            if store.get(request_id) is not None:
                continue
            private_path = private_dirs[arm] / (re.sub(r"[^A-Za-z0-9_.-]", "_", request_id)[:120] + ".json")
            if not private_path.is_file():
                continue
            case = cases[case_index - 1]
            store.prepare(
                request_id=request_id,
                case_id=str(case["case_id"]),
                case_index=case_index,
                arm=arm,
                request=case["request"],
            )
            store.mark_sent(request_id)
            store.mark_uncertain(
                request_id,
                reason="client_state_missing_but_restricted_gateway_attempt_exists",
                error_type="MISSING_DURABLE_CLIENT_STATE",
            )
            fenced.append(request_id)
    return fenced


def _write_public_artifacts(manifest: Mapping[str, Any], store: CrashSafeEvaluationStore, *, status: str, stop_reason: Optional[str], qdrant_before: Optional[Mapping[str, Any]] = None, qdrant_after: Optional[Mapping[str, Any]] = None, canary: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    rows = store.safe_rows()
    uncertain = [_uncertain_public(record) for record in store.records() if record.get("state") == STATE_OUTCOME_UNCERTAIN]
    all_rows = sorted(rows + uncertain, key=lambda row: int(row.get("execution_order") or 0))
    result = {
        "schema": "omni-rag-m15-i-i-independent-live-v1",
        "status": status,
        "continuation_manifest_sha256": _digest(manifest),
        "population": {
            "planned_cases": CONTINUATION_CASES,
            "completed_case_pairs": sum(store.pair_complete(str(case["case_id"])) for case in manifest.get("cases") or []),
            "response_durable_requests": sum(record.get("state") == STATE_RESPONSE_DURABLE for record in store.records()),
            "outcome_uncertain_requests": sum(record.get("state") == STATE_OUTCOME_UNCERTAIN for record in store.records()),
            "gateway_requests_sent_or_unknown": sum(record.get("state") in {STATE_REQUEST_SENT, STATE_RESPONSE_DURABLE, STATE_OUTCOME_UNCERTAIN} for record in store.records()),
            "intended_reader_generations": sum(int((row.get("generation_accounting") or {}).get("logical_reader_dispatches") or 0) for row in rows),
            "reserved_remainder_accessed": False,
        },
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
        "controls": {
            "serial": True,
            "interleave": "case; legacy then typed",
            "cache": "DISABLED",
            "http_retries": 0,
            "provider_retries": 0,
            "resends": 0,
            "production_defaults_changed": False,
            "qdrant_writes": False,
            "gold_leakage_to_reader": False,
            "remote_exactly_once_claim": False,
        },
        "state_counts": store.all_public_state(),
        "canary": dict(canary or {}),
        "stop_reason": stop_reason,
        "qdrant_before": dict(qdrant_before or {}),
        "qdrant_after": dict(qdrant_after or {}),
        "raw_text_included": False,
    }
    _public_write(PUBLIC_EXPERIMENT, result)
    _public_write(PUBLIC_LEDGER, {"schema": "omni-rag-m15-i-i-public-case-ledger-v1", "cases": all_rows, "raw_text_included": False})
    return result


def _canary_check(rows: Sequence[Mapping[str, Any]], expected_pairs: int = CANARY_PAIRS) -> Tuple[bool, Dict[str, Any]]:
    expected_rows = expected_pairs * 2
    checks = {
        "row_count": len(rows) == expected_rows,
        "all_response_durable": all(row.get("state") == STATE_RESPONSE_DURABLE for row in rows),
        "all_http_200": all(row.get("http_status") == 200 for row in rows),
        "request_response_identity": all(row.get("response_request_id_matches") is True for row in rows),
        "reader_delivery": all((row.get("reader_delivery") or {}).get("status") == "VERIFIED" for row in rows),
        "citation_authorization": all(((row.get("citation_source_audit") or {}).get("unauthorized_citation_count") or 0) == 0 for row in rows),
        "invalid_citations": all(((row.get("citation_source_audit") or {}).get("invalid_citation_count") or 0) == 0 for row in rows),
        "budget": all(row.get("budget_status") == "WITHIN_CAP" for row in rows),
        "legacy_typed_isolation": all(((row.get("typed_contract") or {}).get("enabled") is (row.get("arm") == "typed")) for row in rows),
        "no_gold_fields": True,
        "no_uncontrolled_retries": all((row.get("generation_accounting") or {}).get("provider_retry_telemetry") in (None, 0, [], {}) for row in rows),
    }
    return all(checks.values()), checks


def _metrics(rows: Sequence[Mapping[str, Any]], arm: str) -> Dict[str, Any]:
    selected = [row for row in rows if row.get("arm") == arm and row.get("state") == STATE_RESPONSE_DURABLE]
    released = [row for row in selected if row.get("released") is True]
    def rate(successes: int, denominator: int, unknown: int = 0) -> Dict[str, Any]:
        return {"successes": successes, "denominator": denominator, "rate": round(successes / denominator, 6) if denominator else None, "unknown": unknown}
    def percentile(values: Iterable[Any], p: float) -> Optional[float]:
        values = sorted(float(value) for value in values if value is not None)
        if not values:
            return None
        position = (len(values) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return round(values[lower] + (values[upper] - values[lower]) * (position - lower), 3)
    audits = [row.get("citation_source_audit") or {} for row in selected]
    f1 = [float((row.get("released_answer") or {}).get("hotpot_f1") or 0.0) for row in released]
    known_citation = [item for item in audits if item.get("unauthorized_citation_count") is not None]
    latencies = [(row.get("timings_ms") or {}).get("total_server_ms") for row in selected]
    reader_latencies = [(row.get("timings_ms") or {}).get("generation_ms") for row in selected]
    dispatches = [int((row.get("generation_accounting") or {}).get("logical_reader_dispatches") or 0) for row in selected]
    repairs = [int((row.get("generation_accounting") or {}).get("repair_dispatches") or 0) for row in selected]
    transitions = Counter()
    return {
        "population": len(selected),
        "correct_release_exact_match": rate(sum(bool((row.get("released_answer") or {}).get("hotpot_em")) for row in released), len(selected), 0),
        "official_hotpotqa_f1_mean_released": round(sum(f1) / len(f1), 6) if f1 else None,
        "incorrect_release": rate(sum(not bool((row.get("released_answer") or {}).get("hotpot_em")) for row in released), len(selected), 0),
        "answer_coverage": rate(len(released), len(selected), 0),
        "abstention": rate(sum(row.get("abstained") is True for row in selected), len(selected), 0),
        "citation_policy_rejection": rate(sum((row.get("citation_policy") or {}).get("status") in {"NO_CITATIONS", "INVALID_CITATIONS"} for row in selected), len(selected), 0),
        "invalid_unauthorized_citation_releases": rate(sum(((item.get("unauthorized_citation_count") or 0) + (item.get("invalid_citation_count") or 0) > 0) and row.get("released") is True for row, item in zip(selected, audits)), len(known_citation), len(selected) - len(known_citation)),
        "candidate_support_recall": rate(sum((item.get("candidate_support_recall") is True) for item in audits if item.get("candidate_support_recall") is not None), sum(item.get("candidate_support_recall") is not None for item in audits), sum(item.get("candidate_support_recall") is None for item in audits)),
        "complete_required_support_coverage_at5": rate(sum(item.get("complete_required_support_at5") is True for item in audits if item.get("complete_required_support_at5") is not None), sum(item.get("complete_required_support_at5") is not None for item in audits), sum(item.get("complete_required_support_at5") is None for item in audits)),
        "verified_reader_delivery": rate(sum((row.get("reader_delivery") or {}).get("status") == "VERIFIED" for row in selected), len(selected), 0),
        "authorized_citation_rate": rate(sum(item.get("unauthorized_citation_count") == 0 for item in known_citation), len(known_citation), len(selected) - len(known_citation)),
        "citation_source_alignment": rate(sum((item.get("source_aligned_citation_count") or 0) > 0 for item in audits if item.get("source_aligned_citation_count") is not None), sum(item.get("source_aligned_citation_count") is not None for item in audits), sum(item.get("source_aligned_citation_count") is None for item in audits)),
        "latency_ms": {"end_to_end_p50": percentile(latencies, 0.50), "end_to_end_p95": percentile(latencies, 0.95), "reader_p50": percentile(reader_latencies, 0.50), "reader_p95": percentile(reader_latencies, 0.95)},
        "output_tokens": {"mean": round(sum(int((row.get("usage") or {}).get("output_tokens") or 0) for row in selected) / len(selected), 3) if selected else None},
        "reader_generations_per_gateway_request": {"mean": round(sum(dispatches) / len(dispatches), 3) if dispatches else None, "max": max(dispatches) if dispatches else None, "total": sum(dispatches)},
        "completion_length_repairs": {"requests": sum(value > 0 for value in repairs), "dispatches": sum(repairs), "frequency": round(sum(value > 0 for value in repairs) / len(selected), 6) if selected else None},
        "application_observed_provider_calls": sum(int((row.get("generation_accounting") or {}).get("observed_provider_call_count") or 0) for row in selected),
        "provider_side_retry_behavior": "UNAVAILABLE" if any((row.get("generation_accounting") or {}).get("provider_retry_telemetry") is None for row in selected) else "OBSERVED",
        "reranker_calls": {"status": "NOT_EXPOSED_PER_REQUEST", "value": None},
        "qdrant_reads": {"status": "NOT_EXPOSED_PER_REQUEST", "value": None},
        "paired_transitions": dict(transitions),
    }


def _paired(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("state") == STATE_RESPONSE_DURABLE:
            by_case[str(row.get("case_id"))][str(row.get("arm"))] = row
    pairs = []
    transitions = Counter()
    for case_id, pair in sorted(by_case.items()):
        if set(pair) != {"legacy", "typed"}:
            continue
        legacy = pair["legacy"]
        typed = pair["typed"]
        legacy_correct = legacy.get("released") is True and bool((legacy.get("released_answer") or {}).get("hotpot_em"))
        typed_correct = typed.get("released") is True and bool((typed.get("released_answer") or {}).get("hotpot_em"))
        legacy_state = "CORRECT" if legacy_correct else "INCORRECT" if legacy.get("released") is True else "ABSTAINED"
        typed_state = "CORRECT" if typed_correct else "INCORRECT" if typed.get("released") is True else "ABSTAINED"
        transitions[f"{legacy_state}_TO_{typed_state}"] += 1
        pairs.append({"case_id": case_id, "type": legacy.get("type"), "legacy_correct": legacy_correct, "typed_correct": typed_correct, "delta": int(typed_correct) - int(legacy_correct)})
    values = [row["delta"] for row in pairs]
    rng = random.Random(BOOTSTRAP_SEED)
    bootstrap = [sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(BOOTSTRAP_REPLICATES)] if values else []
    def percentile(p: float) -> Optional[float]:
        if not bootstrap:
            return None
        ordered = sorted(bootstrap)
        position = (len(ordered) - 1) * p
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 6)
    return {
        "paired_cases": len(pairs),
        "typed_minus_legacy_correct_release_rate": round(sum(values) / len(values), 6) if values else None,
        "paired_transitions": dict(transitions),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "ci_95_percent": [percentile(0.025), percentile(0.975)], "estimable": bool(values)},
        "case_rows": pairs,
    }


def _qdrant_state() -> Dict[str, Any]:
    return ih._qdrant_state()


def _run_request(
    *,
    store: CrashSafeEvaluationStore,
    case_index: int,
    case: Mapping[str, Any],
    arm: str,
    endpoint: str,
    private_dir: Optional[Path],
    total_generation_count: int,
) -> Tuple[Optional[Dict[str, Any]], int, Optional[str]]:
    import requests

    request = dict(case["request"])
    request_id = _request_id(case_index, arm)
    existing = store.get(request_id)
    if existing is not None and existing.get("state") == STATE_RESPONSE_DURABLE:
        return dict(existing.get("safe_row") or {}), 0, None
    if existing is not None and existing.get("state") == STATE_OUTCOME_UNCERTAIN:
        return None, 0, "OUTCOME_UNCERTAIN_NO_REPLAY"
    if total_generation_count + MAX_GENERATIONS_PER_REQUEST > MAX_TOTAL_GENERATIONS:
        return None, 0, "TOTAL_GENERATION_BUDGET_EXHAUSTED"
    store.prepare(request_id=request_id, case_id=str(case["case_id"]), case_index=case_index, arm=arm, request=request)
    store.mark_sent(request_id)
    started = time.perf_counter()
    try:
        response = requests.post(
            endpoint.rstrip("/") + "/v1/search",
            json=request,
            headers={"X-Request-ID": request_id},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response_bytes, body = _parse_response(response)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        store.persist_response(request_id, response_bytes=response_bytes, body=body, http_status=response.status_code, elapsed_ms=elapsed_ms)
    except Exception as exc:
        store.mark_uncertain(request_id, reason="request_exception_after_request_sent", error_type=type(exc).__name__)
        return None, 0, "OUTCOME_UNCERTAIN_NO_REPLAY"
    safe_row = _public_row(
        case_index=case_index,
        case=case,
        arm=arm,
        request=request,
        body=body,
        response_sha256=_bytes_digest(response_bytes),
        http_status=response.status_code,
        elapsed_ms=elapsed_ms,
        private_dir=private_dir,
        request_id=request_id,
    )
    store.attach_safe_row(request_id, safe_row)
    generations = int((safe_row.get("generation_accounting") or {}).get("logical_reader_dispatches") or 0)
    if safe_row.get("budget_status") == "VIOLATION":
        return safe_row, generations, "GENERATION_BUDGET_VIOLATION"
    return safe_row, generations, None


def run_live(authorized_by: str, legacy_url: str, typed_url: str, *, state_root: Optional[Path] = None) -> Dict[str, Any]:
    manifest, cases, _pool = _load_continuation()
    store = CrashSafeEvaluationStore(state_root or Path(os.environ.get("MMR_I_I_STATE_ROOT", str(DEFAULT_STATE_ROOT))))
    private_dirs = {
        "legacy": Path(os.environ.get("MMR_I_I_LEGACY_PRIVATE_DIR", "/tmp/m15_i_i_legacy_private")),
        "typed": Path(os.environ.get("MMR_I_I_TYPED_PRIVATE_DIR", "/tmp/m15_i_i_typed_private")),
    }
    for directory in private_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    orphaned = _fence_orphaned_gateway_attempts(store, cases, private_dirs)
    recovery = store.recover()
    recovery["orphaned_gateway_attempts"] = orphaned
    recovery["uncertain_request_ids"] = sorted(set(recovery.get("uncertain_request_ids", [])) | set(orphaned))
    qdrant_before = _qdrant_state()
    endpoints = {"legacy": legacy_url, "typed": typed_url}
    if orphaned:
        _write_private_aggregate(store)
        result = _write_public_artifacts(
            manifest,
            store,
            status="INCOMPLETE",
            stop_reason="OUTCOME_UNCERTAIN_NO_REPLAY",
            qdrant_before=qdrant_before,
            qdrant_after=qdrant_before,
            canary={"passed": False, "checks": {}, "recovery": recovery},
        )
        result["authorized_by"] = authorized_by
        result["gateway_health_preflight"] = {}
        _public_write(PUBLIC_EXPERIMENT, result)
        return result
    health = {arm: ih._request_health(url.rstrip("/") + "/health/live") for arm, url in endpoints.items()}
    if not all(item.get("healthy") for item in health.values()):
        result = _write_public_artifacts(manifest, store, status="BLOCKED", stop_reason="ISOLATED_GATEWAY_HEALTH_FAILED", qdrant_before=qdrant_before, canary={"passed": False, "checks": {}, "recovery": recovery})
        result["gateway_health_preflight"] = health
        return result
    if recovery.get("uncertain_request_ids"):
        result = _write_public_artifacts(manifest, store, status="INCOMPLETE", stop_reason="OUTCOME_UNCERTAIN_NO_REPLAY", qdrant_before=qdrant_before, qdrant_after=_qdrant_state(), canary={"passed": False, "checks": {}, "recovery": recovery})
        result["gateway_health_preflight"] = health
        _public_write(PUBLIC_EXPERIMENT, result)
        return result
    total_generations = sum(int((row.get("generation_accounting") or {}).get("logical_reader_dispatches") or 0) for row in store.safe_rows())
    stop_reason: Optional[str] = None
    canary_checks: Dict[str, Any] = {}
    canary_passed = False
    for case_index, case in enumerate(cases, 1):
        for arm in ("legacy", "typed"):
            if stop_reason:
                break
            row, generations, reason = _run_request(
                store=store,
                case_index=case_index,
                case=case,
                arm=arm,
                endpoint=endpoints[arm],
                private_dir=private_dirs[arm],
                total_generation_count=total_generations,
            )
            total_generations += generations
            if reason:
                stop_reason = reason
        if stop_reason is None:
            request_ids = [_request_id(case_index, arm) for arm in ("legacy", "typed")]
            if all(store.get(request_id) and store.get(request_id).get("state") == STATE_RESPONSE_DURABLE for request_id in request_ids):
                store.mark_pair_complete(str(case["case_id"]), request_ids)
        if case_index == CANARY_PAIRS and stop_reason is None:
            canary_rows = [row for row in store.safe_rows() if int(row.get("case_index") or 0) <= CANARY_PAIRS]
            canary_passed, canary_checks = _canary_check(canary_rows)
            if not canary_passed:
                stop_reason = "CANARY_INTEGRITY_OR_BUDGET_FAILURE"
                break
    complete_pairs = sum(store.pair_complete(str(case["case_id"])) for case in cases)
    if stop_reason is None and complete_pairs == CONTINUATION_CASES:
        status = "PASS"
    elif stop_reason is None:
        status = "INCOMPLETE"
        stop_reason = "INCOMPLETE_CONTINUATION"
    else:
        status = "INCOMPLETE"
    for case_index, case in enumerate(cases, 1):
        request_ids = [_request_id(case_index, arm) for arm in ("legacy", "typed")]
        if all(store.get(request_id) and store.get(request_id).get("state") == STATE_RESPONSE_DURABLE for request_id in request_ids) and not store.pair_complete(str(case["case_id"])):
            try:
                store.mark_pair_complete(str(case["case_id"]), request_ids)
            except Exception:
                pass
    qdrant_after = _qdrant_state()
    _write_private_aggregate(store)
    result = _write_public_artifacts(
        manifest,
        store,
        status=status,
        stop_reason=stop_reason,
        qdrant_before=qdrant_before,
        qdrant_after=qdrant_after,
        canary={"cases": CANARY_PAIRS, "passed": canary_passed, "checks": canary_checks, "recovery": recovery},
    )
    result["authorized_by"] = authorized_by
    result["gateway_health_preflight"] = health
    _public_write(PUBLIC_EXPERIMENT, result)
    return result


def reconcile_durable_responses(*, state_root: Optional[Path] = None) -> Dict[str, Any]:
    """Rebuild safe rows from already durable response bodies without replay.

    This is intentionally offline: it reads only the private state records and
    the frozen continuation pool.  It never contacts either gateway, a model,
    or Qdrant, and it does not change request state or historical artifacts.
    """
    manifest, cases, _pool = _load_continuation()
    case_by_index = {index: case for index, case in enumerate(cases, 1)}
    store = CrashSafeEvaluationStore(state_root or Path(os.environ.get("MMR_I_I_STATE_ROOT", str(DEFAULT_STATE_ROOT))))
    rebuilt = 0
    skipped = 0
    invalid = []
    private_dirs = {
        "legacy": Path(os.environ.get("MMR_I_I_LEGACY_PRIVATE_DIR", "/tmp/m15_i_i_legacy_private")),
        "typed": Path(os.environ.get("MMR_I_I_TYPED_PRIVATE_DIR", "/tmp/m15_i_i_typed_private")),
    }
    for record in store.records():
        if record.get("state") != STATE_RESPONSE_DURABLE:
            continue
        response = record.get("response") or {}
        body = response.get("body")
        case = case_by_index.get(int(record.get("case_index") or 0))
        if not isinstance(body, Mapping) or case is None:
            invalid.append(str(record.get("request_id")))
            continue
        response_b64 = response.get("response_b64")
        try:
            response_bytes = base64.b64decode(str(response_b64), validate=True)
        except (TypeError, ValueError):
            invalid.append(str(record.get("request_id")))
            continue
        if _bytes_digest(response_bytes) != response.get("response_sha256"):
            invalid.append(str(record.get("request_id")))
            continue
        safe_row = _public_row(
            case_index=int(record["case_index"]),
            case=case,
            arm=str(record["arm"]),
            request=record.get("request") or case["request"],
            body=body,
            response_sha256=str(response["response_sha256"]),
            http_status=response.get("http_status"),
            elapsed_ms=float(response.get("elapsed_ms") or 0.0),
            private_dir=private_dirs.get(str(record["arm"])),
            request_id=str(record["request_id"]),
        )
        store.attach_safe_row(str(record["request_id"]), safe_row)
        rebuilt += 1
    rows = [row for row in store.safe_rows() if int(row.get("case_index") or 0) <= CANARY_PAIRS]
    canary_passed, checks = _canary_check(rows)
    _write_private_aggregate(store)
    result = _write_public_artifacts(
        manifest,
        store,
        status="INCOMPLETE",
        stop_reason="CANARY_RECHECK_REQUIRED",
        qdrant_before={},
        qdrant_after={},
        canary={"cases": CANARY_PAIRS, "passed": canary_passed, "checks": checks, "reconciled": True},
    )
    result["reconciliation"] = {"rebuilt_safe_rows": rebuilt, "skipped_non_durable": skipped, "invalid_records": invalid, "http_requests": 0}
    _public_write(PUBLIC_EXPERIMENT, result)
    return result


def _write_private_aggregate(store: CrashSafeEvaluationStore) -> None:
    records = []
    for row in store.records():
        records.append(row)
    _atomic_write(PRIVATE_RECORDS, {"schema": "omni-rag-m15-i-i-private-evaluator-records-v1", "gold_blind_runtime": True, "records": records}, private=True)


def build_report() -> Dict[str, Any]:
    live = _read_json(PUBLIC_EXPERIMENT)
    ledger = _read_json(PUBLIC_LEDGER)
    rows = ledger.get("cases") or []
    result = {
        "schema": "omni-rag-m15-i-i-closeout-v1",
        "m15_i_g_development": {"legacy_exact_match": "0/23", "typed_exact_match": "12/23", "typed_mean_f1": 0.706625, "scope": "development only"},
        "m15_i_h_consumed": {"cases": 4, "gateway_requests": 8, "reader_generations": 9, "evaluable_pairs": 0, "scope": "consumed canary; not independent result"},
        "m15_i_i_live": live,
        "metrics": {"legacy": _metrics(rows, "legacy"), "typed": _metrics(rows, "typed")},
        "paired": _paired(rows),
        "historical_artifacts_modified": False,
        "reserved_remainder_accessed": False,
        "raw_text_included": False,
        "decision": "KEEP_OPT_IN_INCONCLUSIVE" if live.get("status") != "PASS" else "PROMISING_KEEP_OPT_IN",
    }
    _public_write(PUBLIC_SUMMARY, result)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--legacy-url", required=True)
    live.add_argument("--typed-url", required=True)
    sub.add_parser("reconcile")
    sub.add_parser("report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "freeze":
        result = _build_continuation_manifest()
    elif args.command == "live":
        result = run_live(args.authorized_by, args.legacy_url, args.typed_url)
    elif args.command == "reconcile":
        result = reconcile_durable_responses()
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.command == "live":
        return 0 if result.get("status") == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
