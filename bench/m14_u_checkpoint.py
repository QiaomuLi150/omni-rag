"""Crash-safe, single-process checkpoints for the M14-U diagnostic.

This is intentionally a small file protocol, not a general job framework.  A
case advances monotonically through the M14-U stages.  Dispatch is recorded
and fsynced before a provider is called; a response is written to restricted
storage and fsynced before its stage becomes durable.  An unresolved dispatch
is never retried automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


SCHEMA = "omni.m14_u_checkpoint/v1"
STAGES = (
    "CASE_READY",
    "OBSERVER_DISPATCH_RECORDED",
    "OBSERVER_RESPONSE_PERSISTED",
    "DIRECT_RESULT_PERSISTED",
    "READER_DISPATCH_RECORDED",
    "READER_RESPONSE_PERSISTED",
    "GRADED_AND_FINALIZED",
)


class CheckpointError(RuntimeError):
    """The durable case state cannot safely advance or be recovered."""


class DuplicateDispatch(CheckpointError):
    pass


class UnresolvedDispatch(CheckpointError):
    pass


class CorruptCheckpoint(CheckpointError):
    pass


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, payload: bytes, mode: int = 0o600) -> None:
    """Write bytes in the same directory, fsync, then atomically replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, value: Any, mode: int = 0o600) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(path, payload, mode=mode)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class CheckpointStore:
    """Monotonic durable state for one bounded M14-U run."""

    def __init__(self, root: Path, run_id: str, manifest_sha256: str):
        self.root = Path(root)
        self.run_id = str(run_id)
        self.manifest_sha256 = str(manifest_sha256)
        self.cases_dir = self.root / "cases"
        self.raw_dir = self.root / "raw"
        self.sanitized_dir = self.root / "sanitized"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.sanitized_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        os.chmod(self.raw_dir, 0o700)
        os.chmod(self.sanitized_dir, 0o700)

    def _case_dir(self, case_id: str) -> Path:
        safe = str(case_id).replace("/", "_")
        if safe != case_id or not safe:
            raise CheckpointError("case id is not a safe checkpoint name")
        return self.cases_dir / safe

    def _state_path(self, case_id: str) -> Path:
        return self._case_dir(case_id) / "state.json"

    def _load(self, case_id: str) -> Dict[str, Any]:
        path = self._state_path(case_id)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptCheckpoint(f"cannot load checkpoint {path}: {type(exc).__name__}") from exc
        if not isinstance(value, dict) or value.get("schema") != SCHEMA:
            raise CorruptCheckpoint(f"unexpected checkpoint schema at {path}")
        if value.get("run_id") != self.run_id or value.get("manifest_sha256") != self.manifest_sha256:
            raise CorruptCheckpoint(f"checkpoint identity mismatch at {path}")
        if value.get("stage") not in STAGES:
            raise CorruptCheckpoint(f"unknown checkpoint stage at {path}")
        return value

    def state(self, case_id: str) -> Dict[str, Any]:
        return self._load(case_id)

    def init_case(self, case: Mapping[str, Any]) -> Dict[str, Any]:
        case_id = str(case["case_id"])
        path = self._state_path(case_id)
        if path.exists():
            state = self._load(case_id)
            frozen = state.get("case") or {}
            if frozen != dict(case):
                raise CheckpointError(f"existing case metadata differs for {case_id}")
            return state
        state = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "manifest_sha256": self.manifest_sha256,
            "case": dict(case),
            "stage": "CASE_READY",
            "events": [{"stage": "CASE_READY", "at": _now()}],
            "dispatch_counts": {"observer": 0, "reader": 0, "question_only": 0},
            "dispatches": [],
            "raw_paths": {},
            "sanitized_paths": {},
            "response_hashes": {},
            "errors": [],
        }
        atomic_write_json(path, state)
        return state

    def _save(self, state: Dict[str, Any]) -> None:
        atomic_write_json(self._state_path(state["case"]["case_id"]), state)

    def _advance(self, state: Dict[str, Any], stage: str, **fields: Any) -> Dict[str, Any]:
        current = state["stage"]
        if STAGES.index(stage) != STAGES.index(current) + 1:
            raise CheckpointError(f"invalid stage transition {current} -> {stage}")
        state.update(fields)
        state["stage"] = stage
        state.setdefault("events", []).append({"stage": stage, "at": _now()})
        self._save(state)
        return state

    def record_dispatch(self, case_id: str, arm: str, model: str, revision: str, request_hash: str) -> Dict[str, Any]:
        state = self._load(case_id)
        if arm == "observer":
            expected, stage, key = "CASE_READY", "OBSERVER_DISPATCH_RECORDED", "observer"
        elif arm == "reader":
            expected, stage, key = "DIRECT_RESULT_PERSISTED", "READER_DISPATCH_RECORDED", "reader"
        elif arm == "question_only":
            # The question-only baseline is an independent Qwen call after the
            # guided reader response.  It is deliberately not a monotonic
            # production stage: it must never unlock routing or grading, but
            # it still receives the same write-ahead dispatch protection.
            expected, stage, key = "READER_RESPONSE_PERSISTED", None, "question_only"
        else:
            raise CheckpointError(f"unknown dispatch arm {arm!r}")
        if state["stage"] != expected:
            if state["dispatch_counts"].get(key, 0):
                raise DuplicateDispatch(f"{arm} dispatch already recorded for {case_id}")
            raise CheckpointError(f"{arm} dispatch requires {expected}, found {state['stage']}")
        if state["dispatch_counts"].get(key, 0):
            raise DuplicateDispatch(f"{arm} dispatch already recorded for {case_id}")
        dispatch = {
            "arm": arm,
            "model": model,
            "revision": revision,
            "request_hash": request_hash,
            "dispatch_count": 1,
            "response_received": False,
            "at": _now(),
        }
        state["dispatch_counts"][key] = 1
        state["dispatches"].append(dispatch)
        if arm == "question_only":
            state["unresolved_dispatch"] = arm
            state.setdefault("events", []).append({"stage": "QUESTION_ONLY_DISPATCH_RECORDED", "at": _now()})
            self._save(state)
            return state
        return self._advance(state, stage, unresolved_dispatch=arm)

    def _persist_response(self, case_id: str, arm: str, raw: bytes, sanitized: Mapping[str, Any], stage: str) -> Dict[str, Any]:
        state = self._load(case_id)
        expected = "OBSERVER_DISPATCH_RECORDED" if arm == "observer" else "READER_DISPATCH_RECORDED" if arm == "reader" else "OBSERVER_RESPONSE_PERSISTED"
        if stage == "OBSERVER_RESPONSE_PERSISTED":
            expected = "OBSERVER_DISPATCH_RECORDED"
        elif stage == "READER_RESPONSE_PERSISTED":
            expected = "READER_DISPATCH_RECORDED"
        elif stage == "DIRECT_RESULT_PERSISTED":
            expected = "OBSERVER_RESPONSE_PERSISTED"
        if state["stage"] != expected:
            raise CheckpointError(f"{arm} response requires {expected}, found {state['stage']}")
        case_id = state["case"]["case_id"]
        raw_path = self.raw_dir / case_id / f"{arm}.json"
        safe_path = self.sanitized_dir / case_id / f"{arm}.json"
        if raw_path.exists() or safe_path.exists():
            raise CheckpointError(f"refusing to overwrite existing {arm} response for {case_id}")
        atomic_write_bytes(raw_path, raw, mode=0o600)
        atomic_write_json(safe_path, dict(sanitized), mode=0o600)
        state["raw_paths"][arm] = str(raw_path)
        state["sanitized_paths"][arm] = str(safe_path)
        state["response_hashes"][arm] = sha256_bytes(raw)
        state["unresolved_dispatch"] = None
        for dispatch in reversed(state["dispatches"]):
            if dispatch["arm"] == arm:
                dispatch["response_received"] = True
                dispatch["response_persisted_at"] = _now()
                break
        return self._advance(state, stage)

    def persist_observer_response(self, case_id: str, raw: bytes, sanitized: Mapping[str, Any]) -> Dict[str, Any]:
        return self._persist_response(case_id, "observer", raw, sanitized, "OBSERVER_RESPONSE_PERSISTED")

    def persist_direct_result(self, case_id: str, raw: bytes, sanitized: Mapping[str, Any]) -> Dict[str, Any]:
        return self._persist_response(case_id, "direct", raw, sanitized, "DIRECT_RESULT_PERSISTED")

    def persist_reader_response(self, case_id: str, raw: bytes, sanitized: Mapping[str, Any]) -> Dict[str, Any]:
        return self._persist_response(case_id, "reader", raw, sanitized, "READER_RESPONSE_PERSISTED")

    def persist_reader_skip(self, case_id: str, reason: str, details: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Durably close the reader stage when policy says no reader call.

        Count/general M14-X cases have an explicit no-reader branch.  This
        advances the same durable stage as a reader response without creating
        a fake dispatch or a provider call, so the checkpoint ledger preserves
        the production ordering and the zero-call ceiling.
        """
        state = self._load(case_id)
        if state["stage"] != "DIRECT_RESULT_PERSISTED":
            raise CheckpointError(
                "reader skip requires DIRECT_RESULT_PERSISTED, "
                f"found {state['stage']}"
            )
        # Preserve the monotonic stage vocabulary without pretending that a
        # provider request was dispatched.  This is an administrative branch
        # marker: dispatch_count remains zero and no unresolved dispatch is
        # created.
        state.setdefault("events", []).append({"stage": "READER_DISPATCH_RECORDED", "status": "skipped", "reason": str(reason), "at": _now()})
        state["reader_skip"] = {"schema": "omni.reader_skip/v1", "case_id": case_id, "reason": str(reason), "details": dict(details or {})}
        state["stage"] = "READER_DISPATCH_RECORDED"
        self._save(state)
        raw_path = self.raw_dir / case_id / "reader.json"
        safe_path = self.sanitized_dir / case_id / "reader.json"
        if raw_path.exists() or safe_path.exists():
            raise CheckpointError(f"refusing to overwrite skipped reader result for {case_id}")
        value = dict(state["reader_skip"])
        raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        atomic_write_bytes(raw_path, raw, mode=0o600)
        atomic_write_json(safe_path, value, mode=0o600)
        state["raw_paths"]["reader"] = str(raw_path)
        state["sanitized_paths"]["reader"] = str(safe_path)
        state["response_hashes"]["reader"] = sha256_bytes(raw)
        state["reader_skip"] = value
        return self._advance(state, "READER_RESPONSE_PERSISTED")

    def persist_question_only_result(self, case_id: str, raw: bytes, sanitized: Mapping[str, Any]) -> Dict[str, Any]:
        """Persist the independent question-only arm without changing route state.

        This arm is a benchmark baseline, not a production route stage.  It is
        therefore recorded as a durable event while the case remains at
        ``READER_RESPONSE_PERSISTED`` so finalization and the production
        checkpoint ordering remain unchanged.
        """
        state = self._load(case_id)
        if state["stage"] != "READER_RESPONSE_PERSISTED":
            raise CheckpointError(
                "question-only response requires READER_RESPONSE_PERSISTED, "
                f"found {state['stage']}"
            )
        if state.get("dispatch_counts", {}).get("question_only", 0) != 1:
            raise CheckpointError(f"question-only response has no unique dispatch for {case_id}")
        raw_path = self.raw_dir / case_id / "question_only.json"
        safe_path = self.sanitized_dir / case_id / "question_only.json"
        if raw_path.exists() or safe_path.exists():
            raise CheckpointError(f"refusing to overwrite existing question-only response for {case_id}")
        atomic_write_bytes(raw_path, raw, mode=0o600)
        atomic_write_json(safe_path, dict(sanitized), mode=0o600)
        state["raw_paths"]["question_only"] = str(raw_path)
        state["sanitized_paths"]["question_only"] = str(safe_path)
        state["response_hashes"]["question_only"] = sha256_bytes(raw)
        state["question_only_response_persisted_at"] = _now()
        state["unresolved_dispatch"] = None
        for dispatch in reversed(state["dispatches"]):
            if dispatch["arm"] == "question_only":
                dispatch["response_received"] = True
                dispatch["response_persisted_at"] = _now()
                break
        state.setdefault("events", []).append({"stage": "QUESTION_ONLY_RESULT_PERSISTED", "at": _now()})
        self._save(state)
        return state

    def finalize(self, case_id: str, grade: Mapping[str, Any]) -> Dict[str, Any]:
        state = self._load(case_id)
        if state["stage"] != "READER_RESPONSE_PERSISTED":
            raise CheckpointError(f"grading requires READER_RESPONSE_PERSISTED, found {state['stage']}")
        if state.get("unresolved_dispatch"):
            raise CheckpointError(f"cannot grade with unresolved {state['unresolved_dispatch']} dispatch for {case_id}")
        grade_path = self.sanitized_dir / case_id / "grade.json"
        if grade_path.exists():
            raise CheckpointError(f"refusing to overwrite existing grade for {case_id}")
        atomic_write_json(grade_path, dict(grade), mode=0o600)
        state["sanitized_paths"]["grade"] = str(grade_path)
        state["grade"] = dict(grade)
        return self._advance(state, "GRADED_AND_FINALIZED")

    def abort(self, case_id: str, code: str, message: str) -> Dict[str, Any]:
        state = self._load(case_id)
        state.setdefault("errors", []).append({"code": code, "message": message, "at": _now(), "stage": state["stage"]})
        self._save(state)
        return state

    def unresolved(self, case_id: str) -> bool:
        return bool(self._load(case_id).get("unresolved_dispatch"))

    def load_json_response(self, case_id: str, arm: str) -> Dict[str, Any]:
        state = self._load(case_id)
        path = state.get("raw_paths", {}).get(arm)
        if not path:
            raise CheckpointError(f"no persisted {arm} response for {case_id}")
        raw = Path(path).read_bytes()
        if sha256_bytes(raw) != state.get("response_hashes", {}).get(arm):
            raise CorruptCheckpoint(f"response hash mismatch for {case_id}/{arm}")
        try:
            value = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise CorruptCheckpoint(f"invalid persisted {arm} JSON for {case_id}") from exc
        if not isinstance(value, dict):
            raise CorruptCheckpoint(f"persisted {arm} response is not an object for {case_id}")
        return value
