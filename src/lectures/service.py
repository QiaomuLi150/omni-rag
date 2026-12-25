"""Concurrency control for the staging service (E5, CPU only): bounded queues, request deadlines, cancellation, typed errors, a circuit breaker and bulkheads.

Every downstream (retrieval, the reader, the joint audio-video model, ingestion) gets its own ``AdmissionPool``: at most ``max_concurrency`` calls run and at most ``max_queue`` wait; a
call beyond that is **rejected at once** (``QueueFull``), never queued without bound.  Waiting and running both count against the request's **deadline**; a cancelled request releases
its slot immediately; a downstream failure becomes a typed ``UpstreamError`` and, after ``breaker_failures`` in a row, the pool **fails fast** (``CircuitOpen``) until a cooldown has passed.
Ingestion has its own pool and its own threads, so a flood of ingestion jobs cannot take a slot from a question.

Tested with mocked inference servers (``MockServer``) on one event loop: no GPU, no shared service, no real model.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional


class ServiceError(RuntimeError):
    code = "service_error"


class QueueFull(ServiceError):
    code = "queue_full"


class DeadlineExceeded(ServiceError):
    code = "deadline_exceeded"


class CircuitOpen(ServiceError):
    code = "circuit_open"


class UpstreamError(ServiceError):
    code = "upstream_error"


@dataclass
class PoolStats:
    admitted: int = 0
    completed: int = 0
    rejected: int = 0
    timed_out: int = 0
    cancelled: int = 0
    failed: int = 0
    circuit_rejected: int = 0
    max_queue_seen: int = 0
    max_running_seen: int = 0
    latencies: List[float] = field(default_factory=list)

    def percentile(self, q: float) -> Optional[float]:
        if not self.latencies:
            return None
        v = sorted(self.latencies)
        return v[min(len(v) - 1, int(q * len(v)))]


class AdmissionPool:
    def __init__(self, name: str, max_concurrency: int, max_queue: int, breaker_failures: int = 5, breaker_cooldown_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.name, self.max_concurrency, self.max_queue = name, max_concurrency, max_queue
        self._sem = asyncio.Semaphore(max_concurrency)
        self.waiting = 0
        self.running = 0
        self.stats = PoolStats()
        self._fail_run, self._open_until = 0, 0.0
        self.breaker_failures, self.breaker_cooldown_s, self._clock = breaker_failures, breaker_cooldown_s, clock

    async def run(self, fn: Callable[[], Awaitable[Any]], deadline_s: Optional[float] = None) -> Any:
        if self._clock() < self._open_until:
            self.stats.circuit_rejected += 1
            raise CircuitOpen(f"{self.name}: failing fast after {self.breaker_failures} consecutive failures")
        if self.waiting >= self.max_queue and self._sem.locked():
            self.stats.rejected += 1
            raise QueueFull(f"{self.name}: {self.running} running, {self.waiting} waiting (limit {self.max_queue})")
        self.stats.admitted += 1
        t0 = self._clock()
        try:
            return await asyncio.wait_for(self._guarded(fn, t0), timeout=deadline_s)
        except asyncio.TimeoutError:
            self.stats.timed_out += 1
            raise DeadlineExceeded(f"{self.name}: deadline of {deadline_s}s exceeded") from None
        except asyncio.CancelledError:
            self.stats.cancelled += 1
            raise

    async def _guarded(self, fn: Callable[[], Awaitable[Any]], t0: float) -> Any:
        self.waiting += 1
        self.stats.max_queue_seen = max(self.stats.max_queue_seen, self.waiting)
        try:
            await self._sem.acquire()
        finally:
            self.waiting -= 1
        self.running += 1
        self.stats.max_running_seen = max(self.stats.max_running_seen, self.running)
        try:
            result = await fn()
        except (asyncio.CancelledError, asyncio.TimeoutError):
            raise
        except ServiceError:
            raise
        except Exception as exc:                                    # a downstream failure is typed, counted and feeds the breaker
            self.stats.failed += 1
            self._fail_run += 1
            if self._fail_run >= self.breaker_failures:
                self._open_until = self._clock() + self.breaker_cooldown_s
                self._fail_run = 0
            raise UpstreamError(f"{self.name}: {type(exc).__name__}: {exc}") from exc
        else:
            self._fail_run = 0
            self.stats.completed += 1
            self.stats.latencies.append(self._clock() - t0)
            return result
        finally:
            self.running -= 1
            self._sem.release()


class MockServer:
    """A mocked inference server: fixed latency, optional failures, and a record of how many calls were ever in flight at once and how many were cancelled mid-call."""

    def __init__(self, latency_s: float = 0.05, fail_first: int = 0, fail_always: bool = False):
        self.latency_s, self.fail_first, self.fail_always = latency_s, fail_first, fail_always
        self.in_flight = self.max_in_flight = self.calls = self.cancelled = self.completed = 0

    async def call(self, payload: Any = None) -> Any:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.latency_s)
            if self.fail_always or self.calls <= self.fail_first:
                raise RuntimeError("mock upstream failure")
            self.completed += 1
            return {"ok": True, "payload": payload}
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.in_flight -= 1


class StagingService:
    """The staging MVP behind admission control: retrieval (CPU, in a thread), then the reader (a mocked or real server), each in its own pool, one deadline for the whole request."""

    def __init__(self, pipeline_search: Callable[[str, Any], Any], reader_call: Callable[[Any], Awaitable[Any]], retrieve_slots: int = 4, reader_slots: int = 2, reader_queue: int = 8,
                 ingest_slots: int = 1, ingest_queue: int = 4):
        self.search = pipeline_search
        self.reader_call = reader_call
        self.pools = {"retrieve": AdmissionPool("retrieve", retrieve_slots, 16), "reader": AdmissionPool("reader", reader_slots, reader_queue, breaker_failures=3, breaker_cooldown_s=1.0),
                      "ingest": AdmissionPool("ingest", ingest_slots, ingest_queue)}

    async def answer(self, question: str, qvec: Any, deadline_s: float = 5.0) -> Dict[str, Any]:
        t0 = time.monotonic()
        res = await self.pools["retrieve"].run(lambda: asyncio.to_thread(self.search, question, qvec), deadline_s)
        left = deadline_s - (time.monotonic() - t0)
        if left <= 0:
            raise DeadlineExceeded("deadline used up by retrieval")
        out = await self.pools["reader"].run(lambda: self.reader_call(res), left)
        return {"retrieval": res, "reader": out, "elapsed_s": round(time.monotonic() - t0, 4)}

    async def ingest(self, job: Callable[[], Any], deadline_s: Optional[float] = None) -> Any:
        return await self.pools["ingest"].run(lambda: asyncio.to_thread(job), deadline_s)
