"""Local inference-stage authorization and at-most-once dispatch fencing.

The fence governs application dispatches, not remote execution.  A provider
may still accept a request and become unreachable before reporting its final
state; that call remains ``FAILED_AFTER_SEND`` or ``UNRESOLVED`` and is never
automatically replayed under the same logical step.

The ledger is intentionally process-local.  The production request lifecycle
currently executes one controller request in one worker, so this closes the
controller re-entry/re-ask gap without introducing a new distributed store.
Cross-process duplicate suppression still requires provider-side idempotency
or a durable shared coordinator and is reported as a limitation.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, TypeVar


class DispatchState(str, Enum):
    CREATED = "CREATED"
    AUTHORIZED = "AUTHORIZED"
    DISPATCH_RESERVED = "DISPATCH_RESERVED"
    DISPATCH_STARTED = "DISPATCH_STARTED"
    COMPLETED = "COMPLETED"
    FAILED_BEFORE_SEND = "FAILED_BEFORE_SEND"
    FAILED_AFTER_SEND = "FAILED_AFTER_SEND"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    UNRESOLVED = "UNRESOLVED"


class DispatchFenceError(RuntimeError):
    """A model stage was not authorized or its budget was exhausted."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class DispatchRecord:
    request_id: str
    dispatch_id: str
    logical_key: str
    stage_id: str
    model_route: str
    authorized_step_id: str
    parent_dispatch_id: Optional[str]
    reason: str
    attempt_number: int
    deadline_seconds: Optional[float]
    state: DispatchState = DispatchState.CREATED
    transport_status: Optional[str] = None
    completion_status: Optional[str] = None
    started_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None


T = TypeVar("T")


class DispatchLedger:
    """Authorize and fence model-stage dispatches for one logical request.

    ``authorize`` names a permitted logical step.  ``reserve`` atomically
    consumes that step before the caller invokes a provider.  A second reserve
    for the same key is rejected, including after an unresolved or failed
    attempt.  Distinct explicitly authorized steps can still represent a
    legitimate multi-stage workflow.
    """

    def __init__(self, request_id: str, *, total_budget: int = 4, deadline_at: Optional[float] = None, clock: Callable[[], float] = time.monotonic):
        self.request_id = str(request_id)
        self.total_budget = max(0, int(total_budget))
        self.deadline_at = deadline_at
        self._clock = clock
        self._lock = threading.RLock()
        self._authorizations: Dict[str, Dict[str, Any]] = {}
        self._records: Dict[str, DispatchRecord] = {}
        self._reserved_by_key: Dict[str, str] = {}
        self._next_number = 0
        self._terminal_status: Optional[str] = None
        self._cancel_source: Optional[str] = None

    @staticmethod
    def logical_key(stage_id: str, model_route: str, authorized_step_id: str) -> str:
        return ":".join((str(stage_id), str(model_route), str(authorized_step_id)))

    def authorize(
        self,
        stage_id: str,
        model_route: str,
        authorized_step_id: str,
        *,
        reason: str,
        max_dispatches: int = 1,
        deadline_seconds: Optional[float] = None,
        parent_dispatch_id: Optional[str] = None,
    ) -> str:
        key = self.logical_key(stage_id, model_route, authorized_step_id)
        with self._lock:
            if max_dispatches < 1:
                raise DispatchFenceError("INVALID_AUTHORIZATION", f"{key} has no permitted dispatches")
            prior = self._authorizations.get(key)
            if prior is not None:
                if prior["reason"] != reason or int(prior["max_dispatches"]) != int(max_dispatches):
                    raise DispatchFenceError("AUTHORIZATION_CONFLICT", f"logical step {key} was already authorized differently")
                return key
            self._authorizations[key] = {
                "stage_id": str(stage_id),
                "model_route": str(model_route),
                "authorized_step_id": str(authorized_step_id),
                "reason": str(reason),
                "max_dispatches": int(max_dispatches),
                "deadline_seconds": deadline_seconds,
                "parent_dispatch_id": parent_dispatch_id,
                "state": DispatchState.AUTHORIZED.value,
            }
            return key

    def reserve(
        self,
        stage_id: str,
        model_route: str,
        authorized_step_id: str,
        *,
        reason: Optional[str] = None,
        deadline_seconds: Optional[float] = None,
        parent_dispatch_id: Optional[str] = None,
    ) -> DispatchRecord:
        key = self.logical_key(stage_id, model_route, authorized_step_id)
        with self._lock:
            if self._terminal_status is not None:
                raise DispatchFenceError("REQUEST_TERMINAL", f"request {self.request_id} is already {self._terminal_status}")
            if self.deadline_at is not None and self._clock() >= self.deadline_at:
                self._terminal_status = DispatchState.TIMED_OUT.value
                self._cancel_source = "deadline"
                raise DispatchFenceError("DEADLINE_EXCEEDED", f"request {self.request_id} deadline expired before {key}")
            authorization = self._authorizations.get(key)
            if authorization is None:
                raise DispatchFenceError("UNAUTHORIZED_STEP", f"no authorization exists for logical step {key}")
            prior_id = self._reserved_by_key.get(key)
            if prior_id is not None:
                prior = self._records[prior_id]
                raise DispatchFenceError("DUPLICATE_LOGICAL_STEP", f"logical step {key} already reserved as {prior.dispatch_id}")
            if len(self._records) >= self.total_budget:
                raise DispatchFenceError("REQUEST_BUDGET_EXHAUSTED", f"request {self.request_id} exhausted its model dispatch budget")
            used_for_stage = sum(record.stage_id == str(stage_id) for record in self._records.values())
            if used_for_stage >= int(authorization["max_dispatches"]):
                raise DispatchFenceError("STAGE_BUDGET_EXHAUSTED", f"stage {stage_id} exhausted its dispatch budget")
            self._next_number += 1
            digest = hashlib.sha256(f"{self.request_id}:{self._next_number}:{key}".encode()).hexdigest()[:16]
            record = DispatchRecord(
                request_id=self.request_id,
                dispatch_id=f"disp_{self.request_id}_{self._next_number:02d}_{digest}",
                logical_key=key,
                stage_id=str(stage_id),
                model_route=str(model_route),
                authorized_step_id=str(authorized_step_id),
                parent_dispatch_id=parent_dispatch_id or authorization.get("parent_dispatch_id"),
                reason=str(reason or authorization["reason"]),
                attempt_number=self._next_number,
                deadline_seconds=deadline_seconds if deadline_seconds is not None else authorization.get("deadline_seconds"),
                state=DispatchState.DISPATCH_RESERVED,
                started_at=self._clock(),
            )
            self._records[record.dispatch_id] = record
            self._reserved_by_key[key] = record.dispatch_id
            return record

    def start(self, dispatch_id: str) -> DispatchRecord:
        with self._lock:
            record = self._get(dispatch_id)
            if record.state != DispatchState.DISPATCH_RESERVED:
                raise DispatchFenceError("INVALID_TRANSITION", f"cannot start {dispatch_id} from {record.state.value}")
            record.state = DispatchState.DISPATCH_STARTED
            record.started_at = self._clock()
            return record

    def finish(self, dispatch_id: str, *, state: DispatchState = DispatchState.COMPLETED, transport_status: Optional[str] = None, completion_status: Optional[str] = None) -> DispatchRecord:
        terminal = {DispatchState.COMPLETED, DispatchState.FAILED_BEFORE_SEND, DispatchState.FAILED_AFTER_SEND, DispatchState.CANCELLED, DispatchState.TIMED_OUT, DispatchState.UNRESOLVED}
        if state not in terminal:
            raise DispatchFenceError("INVALID_TERMINAL_STATE", f"{state.value} is not terminal")
        with self._lock:
            record = self._get(dispatch_id)
            if record.state in terminal:
                return record
            if record.state not in {DispatchState.DISPATCH_RESERVED, DispatchState.DISPATCH_STARTED}:
                raise DispatchFenceError("INVALID_TRANSITION", f"cannot finish {dispatch_id} from {record.state.value}")
            record.state = state
            record.transport_status = transport_status
            record.completion_status = completion_status
            record.finished_at = self._clock()
            return record

    def cancel(self, source: str = "client_cancelled") -> bool:
        """Cancel local work; any already-sent remote call remains unconfirmed."""
        with self._lock:
            if self._terminal_status is not None:
                return False
            self._terminal_status = DispatchState.CANCELLED.value
            self._cancel_source = str(source)
            for record in self._records.values():
                if record.state in {DispatchState.DISPATCH_RESERVED, DispatchState.DISPATCH_STARTED}:
                    prior_state = record.state
                    record.state = DispatchState.CANCELLED
                    record.transport_status = "SENT_OR_UNKNOWN" if prior_state == DispatchState.DISPATCH_STARTED else "NOT_SENT"
                    record.completion_status = "cancelled_locally"
                    record.finished_at = self._clock()
            return True

    def invoke(self, stage_id: str, model_route: str, authorized_step_id: str, fn: Callable[[], T], *, reason: Optional[str] = None, deadline_seconds: Optional[float] = None, parent_dispatch_id: Optional[str] = None) -> tuple[T, DispatchRecord]:
        """Reserve immediately before ``fn`` and never replay it automatically."""
        record = self.reserve(stage_id, model_route, authorized_step_id, reason=reason, deadline_seconds=deadline_seconds, parent_dispatch_id=parent_dispatch_id)
        self.start(record.dispatch_id)
        try:
            value = fn()
        except TimeoutError:
            self.finish(record.dispatch_id, state=DispatchState.TIMED_OUT, transport_status="SENT_OR_UNKNOWN", completion_status="timeout")
            raise
        except BaseException as exc:
            self.finish(record.dispatch_id, state=DispatchState.FAILED_AFTER_SEND, transport_status="SENT_OR_UNKNOWN", completion_status=type(exc).__name__)
            raise
        with self._lock:
            if record.state != DispatchState.DISPATCH_STARTED:
                raise DispatchFenceError("LATE_RESULT", f"dispatch {record.dispatch_id} completed after local termination")
        self.finish(record.dispatch_id, transport_status="RETURNED", completion_status="completed")
        return value, record

    def _get(self, dispatch_id: str) -> DispatchRecord:
        try:
            return self._records[str(dispatch_id)]
        except KeyError as exc:
            raise DispatchFenceError("UNKNOWN_DISPATCH", f"unknown dispatch {dispatch_id}") from exc

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            records = [asdict(record) for record in self._records.values()]
            for record in records:
                record["state"] = record["state"].value if isinstance(record["state"], DispatchState) else str(record["state"])
            return {
                "schema": "omni-rag-dispatch-ledger-v1",
                "request_id": self.request_id,
                "total_budget": self.total_budget,
                "terminal_status": self._terminal_status,
                "cancellation_source": self._cancel_source,
                "remote_cancellation": "unconfirmed" if any(record.state == DispatchState.CANCELLED and record.transport_status == "SENT_OR_UNKNOWN" for record in self._records.values()) else "not_attempted",
                "authorized_logical_steps": list(self._authorizations.values()),
                "physical_dispatches": records,
                "authorized_step_count": len(self._authorizations),
                "physical_dispatch_count": len(records),
                "completed_generation_count": sum(record.state == DispatchState.COMPLETED for record in self._records.values()),
                "unresolved_generation_count": sum(record.state in {DispatchState.FAILED_AFTER_SEND, DispatchState.TIMED_OUT, DispatchState.UNRESOLVED} for record in self._records.values()),
            }
