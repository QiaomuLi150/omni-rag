"""Small request execution contract shared by the API and Omni runner.

The context is deliberately independent of FastAPI and model clients. It
provides an absolute monotonic deadline, thread-safe local cancellation, and
dispatch accounting. A local cancellation does not claim that a remote GPU
request already sent over HTTP was stopped.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any, Dict, Optional


class ExecutionStopped(RuntimeError):
    """A request may not start or continue a downstream stage locally."""

    def __init__(self, code: str, stage: str, message: str):
        super().__init__(message)
        self.code, self.stage = code, stage


class ExecutionContext:
    def __init__(self, request_id: str, deadline_seconds: float, *, clock=time.monotonic):
        self.request_id = request_id
        self._clock = clock
        self.started_at = clock()
        self.deadline_seconds = max(0.0, float(deadline_seconds))
        self.deadline_at = self.started_at + self.deadline_seconds
        self._lock = threading.RLock()
        self._cancelled = False
        self._cancel_source: Optional[str] = None
        self._terminal_status: Optional[str] = None
        self._dispatches: Counter[str] = Counter()
        self._blocked: Counter[str] = Counter()
        self._outstanding_calls = 0

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def remaining(self) -> float:
        return max(0.0, self.deadline_at - self._clock())

    def cancel(self, source: str = "client_cancelled") -> bool:
        with self._lock:
            if self._terminal_status is not None:
                return False
            changed = not self._cancelled
            self._cancelled = True
            self._cancel_source = source
            return changed

    def stop(self, stage: str, *, minimum_seconds: float = 0.0) -> None:
        with self._lock:
            if self._cancelled:
                self._blocked[stage] += 1
                raise ExecutionStopped("cancelled_locally", stage, f"request {self.request_id} was cancelled before {stage}")
            if self.remaining <= max(0.0, minimum_seconds):
                self._blocked[stage] += 1
                self._cancelled = True
                self._cancel_source = "deadline"
                raise ExecutionStopped("deadline_exceeded", stage, f"request {self.request_id} deadline expired before {stage}")

    def dispatch(self, stage: str, *, minimum_seconds: float = 0.0) -> None:
        self.stop(stage, minimum_seconds=minimum_seconds)
        with self._lock:
            self._dispatches[stage] += 1
            self._outstanding_calls += 1

    def complete_dispatch(self) -> None:
        with self._lock:
            if self._outstanding_calls:
                self._outstanding_calls -= 1

    def terminal(self, status: str) -> bool:
        """Set terminal status once; late provider completions cannot overwrite it."""
        with self._lock:
            if self._terminal_status is not None:
                return False
            self._terminal_status = status
            return True

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "request_id": self.request_id,
                "deadline_seconds": self.deadline_seconds,
                "remaining_seconds": round(self.remaining, 6),
                "cancelled": self._cancelled,
                "cancellation_source": self._cancel_source,
                "terminal_status": self._terminal_status,
                "downstream_dispatches": dict(sorted(self._dispatches.items())),
                "blocked_stages": dict(sorted(self._blocked.items())),
                "outstanding_local_calls": self._outstanding_calls,
                "remote_cancellation": "unconfirmed" if self._dispatches else "not_attempted",
            }
