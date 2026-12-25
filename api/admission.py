"""
Bounded Admission Controller with Explicit Queue Capacity, Decoupled Lifetimes & Backpressure.
Protects shared GPU and CPU search resources by bounding concurrent executions
and rejecting excess traffic with HTTP 429 rather than allowing unbounded queueing.

Decouples Client Request Lifetime from Backend Worker Execution Lifetime:
If an HTTP client times out (HTTP 504) or disconnects, the execution permit remains charged
until the synchronous backend worker actually completes.
"""

import asyncio
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Deque, Optional
from api.errors import AdmissionRejectedError


class AdmissionPermit:
    """
    Represents an acquired execution slot with queue wait metrics and decoupled lifetime.
    Capacity is held until the backend execution actually completes.
    """

    def __init__(self, controller: "AdmissionController", queue_wait_ms: float):
        self._controller = controller
        self.queue_wait_ms = queue_wait_ms
        self.is_timed_out: bool = False
        self._released: bool = False

    def mark_timed_out(self) -> None:
        """Marks that the client has timed out or disconnected, while the worker is still finishing."""
        if not self.is_timed_out and not self._released:
            self.is_timed_out = True
            self._controller._record_timed_out_start()

    def release(self) -> None:
        """Releases the execution slot when backend worker finishes."""
        if not self._released:
            self._released = True
            if self.is_timed_out:
                self._controller._record_timed_out_end()
            self._controller._release_slot()

    async def __aenter__(self) -> "AdmissionPermit":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class AdmissionController:
    """
    Coordinates bounded request admission and backend execution capacity:
    - max_active_requests: Max concurrent running agent tasks.
    - max_queued_requests: Max requests waiting in admission queue.
    """

    def __init__(
        self,
        max_active_requests: Optional[int] = None,
        max_queued_requests: Optional[int] = None,
    ):
        self._max_active_requests = int(
            max_active_requests
            if max_active_requests is not None
            else os.getenv("MAX_ACTIVE_REQUESTS", "8")
        )
        self._max_queued_requests = int(
            max_queued_requests
            if max_queued_requests is not None
            else os.getenv("MAX_QUEUED_REQUESTS", "16")
        )

        self._backend_active_count: int = 0
        self._timed_out_active_count: int = 0
        self._http_requests_active: int = 0
        self._waiters: Deque[asyncio.Event] = deque()
        self._rejected_count: int = 0
        self._lock = asyncio.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._ensure_executor()

    @property
    def max_active_requests(self) -> int:
        return self._max_active_requests

    @max_active_requests.setter
    def max_active_requests(self, val: int) -> None:
        self._max_active_requests = int(val)
        self._ensure_executor()

    @property
    def max_queued_requests(self) -> int:
        return self._max_queued_requests

    @max_queued_requests.setter
    def max_queued_requests(self, val: int) -> None:
        self._max_queued_requests = int(val)

    @property
    def executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._ensure_executor()
        return self._executor

    def _ensure_executor(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False)
            except Exception:
                pass
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, self._max_active_requests),
            thread_name_prefix="search_worker",
        )

    def shutdown(self) -> None:
        """Cleanly releases worker executor on API shutdown."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    @property
    def active_requests(self) -> int:
        """Alias for backend_executions_active for backward compatibility with P8."""
        return self._backend_active_count

    @property
    def backend_executions_active(self) -> int:
        """Current number of active backend worker executions occupying capacity."""
        return self._backend_active_count

    @property
    def timed_out_backend_executions_active(self) -> int:
        """Current number of backend executions whose client has timed out but worker is still running."""
        return self._timed_out_active_count

    @property
    def requests_active(self) -> int:
        """Current number of active HTTP client connections in-flight."""
        return self._http_requests_active

    @property
    def queued_requests(self) -> int:
        """Number of requests currently waiting in the admission queue."""
        return len(self._waiters)

    @property
    def rejected_requests_total(self) -> int:
        """Total requests rejected by admission control (HTTP 429)."""
        return self._rejected_count

    def record_http_request_start(self) -> None:
        self._http_requests_active += 1

    def record_http_request_end(self) -> None:
        if self._http_requests_active > 0:
            self._http_requests_active -= 1

    def _record_timed_out_start(self) -> None:
        self._timed_out_active_count += 1

    def _record_timed_out_end(self) -> None:
        if self._timed_out_active_count > 0:
            self._timed_out_active_count -= 1

    async def acquire(self, timeout_seconds: Optional[float] = None) -> AdmissionPermit:
        """
        Acquires an admission slot.
        If active < max_active, enters immediately.
        If active >= max_active and queued < max_queued, waits in queue up to timeout_seconds.
        If queued >= max_queued, raises AdmissionRejectedError immediately (HTTP 429).
        """
        t_start = time.time()
        event: Optional[asyncio.Event] = None

        async with self._lock:
            if self._backend_active_count < self._max_active_requests:
                self._backend_active_count += 1
                return AdmissionPermit(self, queue_wait_ms=0.0)

            if len(self._waiters) >= self._max_queued_requests:
                self._rejected_count += 1
                raise AdmissionRejectedError(
                    message=f"Server busy: active concurrency ({self._backend_active_count}/{self._max_active_requests}) "
                    f"and queue capacity ({len(self._waiters)}/{self._max_queued_requests}) exceeded"
                )

            event = asyncio.Event()
            self._waiters.append(event)

        # Wait for a released slot
        try:
            if timeout_seconds is not None and timeout_seconds > 0:
                await asyncio.wait_for(event.wait(), timeout=timeout_seconds)
            else:
                await event.wait()
        except asyncio.TimeoutError:
            async with self._lock:
                if event in self._waiters:
                    self._waiters.remove(event)
                elif event.is_set():
                    # Race condition safety: if slot was granted right as timeout fired, pass slot forward
                    self._release_slot_locked()
                self._rejected_count += 1
            raise AdmissionRejectedError(message="Queue wait deadline exceeded before execution slot became available")
        except asyncio.CancelledError:
            # Cancellation is not overload. Remove only this waiter and let
            # the framework propagate the cancellation; do not turn a client
            # disconnect into a misleading 429.
            async with self._lock:
                if event in self._waiters:
                    self._waiters.remove(event)
                elif event.is_set():
                    self._release_slot_locked()
            raise

        queue_wait_ms = (time.time() - t_start) * 1000.0
        return AdmissionPermit(self, queue_wait_ms=queue_wait_ms)

    def _release_slot(self) -> None:
        """Called by AdmissionPermit when backend execution concludes."""
        # Find next waiting request in FIFO order
        while self._waiters:
            next_event = self._waiters.popleft()
            if not next_event.is_set():
                next_event.set()
                return

        # If no waiters, decrement backend active count
        if self._backend_active_count > 0:
            self._backend_active_count -= 1

    def _release_slot_locked(self) -> None:
        """Internal release helper called when self._lock is already held."""
        self._release_slot()

    def reset(self) -> None:
        """Resets admission state for testing."""
        self._backend_active_count = 0
        self._timed_out_active_count = 0
        self._http_requests_active = 0
        self._waiters.clear()
        self._rejected_count = 0
        self._ensure_executor()


# Global singleton instance
global_admission_controller = AdmissionController()
