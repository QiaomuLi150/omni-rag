"""Discrete-event simulation of the serving path for load scenarios before any shared-GPU test (SDD 12.2, 12.5).

Nothing here calls a model or sleeps: a virtual clock, one pool per service (concurrency, bounded queue, per-call budget, circuit breaker)
and latency distributions *assumed* from stored measurements (reasoner 3.6 s median generation, rerank 0.9 s, MiniCPM-o serial 3.3 s for
audio answers, embedding 0.1 s; lognormal with sigma 0.3).  The simulation shows whether the admission-control design isolates failures and
bounds queues; it says nothing about the real services until the bounded shared test checks the service model (the scenario numbers are
design checks, not capacity claims).

Request path: embed -> rerank -> reader.  Degradation ladder: embed fails or is saturated -> BM25-only (flagged); rerank fails -> RRF order
(flagged); reader (reasoner) fails -> typed 503; an ``AV`` request goes to MiniCPM-o (one in flight) and, when that is busy, down or its
breaker is open, falls back to the labelled TF_FALLBACK on the reasoner (or a 503 when fallback is not allowed).  Ingestion work uses the
embedding pool only while interactive work is not waiting and at most ``ingest_max`` slots are busy; it never queues ahead of a request.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

SIGMA = 0.3


def lognormal(median_s: float, sigma: float = SIGMA) -> Callable[[random.Random], float]:
    mu = math.log(median_s)
    return lambda rng: rng.lognormvariate(mu, sigma)


def percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class Engine:
    def __init__(self) -> None:
        self.now = 0.0
        self._heap: List[Tuple[float, int, Callable[[], None]]] = []
        self._seq = 0

    def at(self, delay: float, fn: Callable[[], None]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (self.now + max(0.0, delay), self._seq, fn))

    def run(self, until: float = float("inf")) -> None:
        while self._heap and self._heap[0][0] <= until:
            self.now, _, fn = heapq.heappop(self._heap)
            fn()


class Breaker:
    """Opens after ``k`` consecutive failures or when the p95 of the last ``window`` calls exceeds ``p95_limit``; half-open probe after ``open_s``."""

    def __init__(self, k: int = 5, open_s: float = 10.0, p95_limit: float = float("inf"), window: int = 20):
        self.k, self.open_s, self.p95_limit = k, open_s, p95_limit
        self.fails = 0
        self.opened_at: Optional[float] = None
        self.recent: Deque[float] = deque(maxlen=window)
        self.opened_count = 0
        self.probing = False

    def allow(self, now: float) -> bool:
        if self.opened_at is None:
            return True
        if now - self.opened_at >= self.open_s and not self.probing:
            self.probing = True                  # half-open: exactly one probe
            return True
        return False

    def record(self, ok: bool, latency: float, now: float) -> None:
        self.recent.append(latency)
        if ok:
            self.fails = 0
            if self.probing or self.opened_at is not None:
                self.opened_at, self.probing = None, False
        else:
            self.fails += 1
        trip = self.fails >= self.k or (len(self.recent) == self.recent.maxlen and percentile(list(self.recent), 0.95) > self.p95_limit)
        if self.probing and not ok:
            self.opened_at, self.probing = now, False
            self.opened_count += 1
        elif trip and self.opened_at is None:
            self.opened_at = now
            self.opened_count += 1


@dataclass
class PoolStats:
    started: int = 0
    rejected: int = 0
    timeouts: int = 0
    failures: int = 0
    breaker_blocked: int = 0
    max_queue: int = 0
    waits: List[float] = field(default_factory=list)


class Pool:
    def __init__(self, eng: Engine, name: str, concurrency: int, queue_limit: int, budget_s: float, sampler: Callable[[random.Random], float], rng: random.Random,
                 fail_prob: float = 0.0, breaker: Optional[Breaker] = None):
        self.eng, self.name, self.concurrency, self.queue_limit, self.budget_s = eng, name, concurrency, queue_limit, budget_s
        self.sampler, self.rng, self.fail_prob, self.breaker = sampler, rng, fail_prob, breaker
        self.active = 0
        self.queue: Deque[Tuple[float, Callable[[str, float], None], float]] = deque()
        self.stats = PoolStats()
        self.slow: List[Tuple[float, float, float]] = []       # (t0, t1, factor): a stuck service
        self.down: List[Tuple[float, float]] = []

    def is_down(self) -> bool:
        return any(a <= self.eng.now < b for a, b in self.down)

    def _factor(self) -> float:
        f = 1.0
        for a, b, k in self.slow:
            if a <= self.eng.now < b:
                f *= k
        return f

    def submit(self, done: Callable[[str, float], None], interactive: bool = True, ingest_max: int = 0, scale: float = 1.0) -> None:
        """``done(status, wait_plus_service)`` with status ok | rejected | timeout | failed | blocked."""
        if self.breaker is not None and not self.breaker.allow(self.eng.now):
            self.stats.breaker_blocked += 1
            self.eng.at(0, lambda: done("blocked", 0.0))
            return
        if not interactive:                                       # ingestion: leftover capacity only, never ahead of a waiting request
            if self.queue or self.active >= max(0, min(self.concurrency - 1, ingest_max)):
                self.eng.at(0, lambda: done("rejected", 0.0))
                return
        elif self.active >= self.concurrency:
            if len(self.queue) >= self.queue_limit:
                self.stats.rejected += 1
                self.eng.at(0, lambda: done("rejected", 0.0))
                return
            self.queue.append((self.eng.now, done, scale))
            self.stats.max_queue = max(self.stats.max_queue, len(self.queue))
            return
        self._start(self.eng.now, done, scale)

    def _start(self, queued_at: float, done: Callable[[str, float], None], scale: float = 1.0) -> None:
        self.active += 1
        self.stats.started += 1
        self.stats.waits.append(self.eng.now - queued_at)
        service = self.sampler(self.rng) * self._factor() * scale
        status = "ok"
        if self.is_down() or self.rng.random() < self.fail_prob:
            service, status = min(service, 0.2), "failed"
            self.stats.failures += 1
        elif service > self.budget_s:
            service, status = self.budget_s, "timeout"
            self.stats.timeouts += 1
        waited = self.eng.now - queued_at

        def finish() -> None:
            self.active -= 1
            if self.breaker is not None:
                self.breaker.record(status == "ok", service, self.eng.now)
            done(status, waited + service)
            while self.queue and self.active < self.concurrency:
                t0, cb, sc = self.queue.popleft()
                self._start(t0, cb, sc)

        self.eng.at(service, finish)


@dataclass
class Outcome:
    kind: str                       # T | TV | AV
    status: str                     # ok | degraded | rejected_429 | error_503 | timeout
    latency: float
    flags: List[str] = field(default_factory=list)
    mode: str = ""


@dataclass
class SimConfig:
    seed: int = 1
    deadline_s: float = 60.0
    gateway_active: int = 8
    gateway_queue: int = 16
    embed: Tuple[int, int, float, float] = (4, 16, 2.0, 0.1)          # concurrency, queue, budget, median
    rerank: Tuple[int, int, float, float] = (2, 8, 3.0, 0.9)
    reasoner: Tuple[int, int, float, float] = (6, 12, 12.0, 3.6)
    minicpm: Tuple[int, int, float, float] = (1, 4, 25.0, 3.3)
    tv_extra_s: float = 1.0                                             # assumed extra reader time for ~1.8k image tokens
    allow_fallback: bool = True
    ingest_max_embed: int = 2


class Simulation:
    def __init__(self, cfg: SimConfig = SimConfig()):
        self.cfg = cfg
        self.eng = Engine()
        self.rng = random.Random(cfg.seed)
        mk = lambda name, spec, **kw: Pool(self.eng, name, spec[0], spec[1], spec[2], lognormal(spec[3]), random.Random(self.rng.random()), **kw)
        self.embed = mk("embed", cfg.embed, breaker=Breaker(5, 10.0))
        self.rerank = mk("rerank", cfg.rerank, breaker=Breaker(5, 10.0))
        self.reasoner = mk("reasoner", cfg.reasoner, breaker=Breaker(5, 10.0))
        self.minicpm = mk("minicpm", cfg.minicpm, breaker=Breaker(3, 15.0, p95_limit=cfg.minicpm[2] * 0.8))
        self.pools = {p.name: p for p in (self.embed, self.rerank, self.reasoner, self.minicpm)}
        self.outcomes: List[Outcome] = []
        self.gateway_active = 0
        self.gateway_rejected = 0
        self.ingest_done: List[float] = []
        self.ingest_skipped = 0
        self.ingest_calls = 0

    # -- interactive requests ----------------------------------------------
    def request(self, kind: str = "T") -> None:
        t0 = self.eng.now
        if self.gateway_active >= self.cfg.gateway_active + self.cfg.gateway_queue:
            self.gateway_rejected += 1
            self.outcomes.append(Outcome(kind, "rejected_429", 0.0, ["gateway_full"]))
            return
        self.gateway_active += 1
        flags: List[str] = []

        def finish(status: str, mode: str = "") -> None:
            self.gateway_active -= 1
            latency = self.eng.now - t0
            if status == "ok" and flags:
                status = "degraded"
            if latency > self.cfg.deadline_s and status in ("ok", "degraded"):
                status = "timeout"
            self.outcomes.append(Outcome(kind, status, latency, list(flags), mode))

        def reader() -> None:
            if kind == "AV":
                def on_av(st: str, _lat: float) -> None:
                    if st == "ok":
                        finish("ok", "AV_JOINT")
                        return
                    if not self.cfg.allow_fallback:
                        finish("error_503", "AV_JOINT_UNAVAILABLE")
                        return
                    flags.append("TF_FALLBACK")
                    text_reader("TF_FALLBACK")
                self.minicpm.submit(on_av)
                return
            text_reader("TV" if kind == "TV" else "T")

        def text_reader(mode: str) -> None:
            extra = self.cfg.tv_extra_s if mode in ("TV", "TF_FALLBACK") else 0.0

            def on_reason(st: str, _lat: float) -> None:
                finish("ok" if st == "ok" else ("rejected_429" if st == "rejected" else "error_503"), mode)
            if extra:
                self.eng.at(extra, lambda: self.reasoner.submit(on_reason))
            else:
                self.reasoner.submit(on_reason)

        def after_embed(st: str, _lat: float) -> None:
            if st != "ok":
                flags.append("BM25_ONLY")
            self.rerank.submit(after_rerank)

        def after_rerank(st: str, _lat: float) -> None:
            if st != "ok":
                flags.append("RRF_ORDER")
            reader()

        self.embed.submit(after_embed)

    # -- ingestion -----------------------------------------------------------
    def ingestion_job(self, calls: int, pace_s: float = 0.0, call_scale: float = 8.0, bulkhead: bool = True) -> None:
        """A job issuing ``calls`` embedding calls (``call_scale`` x a query embed: frames are heavier than queries).  With the bulkhead they run at low
        priority in leftover capacity and wait and retry when there is none; without it (the control) they share the interactive queue."""
        state = {"left": calls}

        def one() -> None:
            if state["left"] <= 0:
                self.ingest_done.append(self.eng.now)
                return

            def done(st: str, _lat: float) -> None:
                if st == "ok":
                    state["left"] -= 1
                    self.ingest_calls += 1
                else:
                    self.ingest_skipped += 1
                self.eng.at(pace_s if st == "ok" else 0.5, one)
            if bulkhead:
                self.embed.submit(done, interactive=False, ingest_max=self.cfg.ingest_max_embed, scale=call_scale)
            else:
                self.embed.submit(done, interactive=True, scale=call_scale)
        one()

    # -- load ------------------------------------------------------------------
    def poisson(self, rate_per_s: float, duration_s: float, mix: Dict[str, float]) -> None:
        t = 0.0
        kinds, weights = list(mix), list(mix.values())
        arrivals = random.Random(self.cfg.seed + 1000)          # the arrival process is the same in every scenario of one seed
        while True:
            t += arrivals.expovariate(rate_per_s)
            if t >= duration_s:
                break
            kind = arrivals.choices(kinds, weights)[0]
            self.eng.at(t - self.eng.now, lambda k=kind: self.request(k))

    def report(self, kinds: Optional[List[str]] = None) -> Dict[str, Any]:
        rows = [o for o in self.outcomes if kinds is None or o.kind in kinds]
        served = [o.latency for o in rows if o.status in ("ok", "degraded")]
        n = max(1, len(rows))
        by_status: Dict[str, int] = {}
        for o in rows:
            by_status[o.status] = by_status.get(o.status, 0) + 1
        return {"requests": len(rows), "p50": round(percentile(served, 0.5), 2), "p95": round(percentile(served, 0.95), 2), "p99": round(percentile(served, 0.99), 2),
                "by_status": by_status, "rejection_rate": round(by_status.get("rejected_429", 0) / n, 3), "degraded_rate": round(by_status.get("degraded", 0) / n, 3),
                "flags": sorted({f for o in rows for f in o.flags}), "max_queue": {k: p.stats.max_queue for k, p in self.pools.items()},
                "breaker_opens": {k: p.breaker.opened_count for k, p in self.pools.items() if p.breaker}}


def run_scenario(name: str, cfg: SimConfig = SimConfig(), rate: float = 0.5, duration_s: float = 600.0, mix: Optional[Dict[str, float]] = None) -> Tuple[Simulation, Dict[str, Any]]:
    mix = mix or {"T": 0.6, "TV": 0.3, "AV": 0.1}
    sim = Simulation(cfg)
    if name == "baseline":
        pass
    elif name in ("ingest_burst", "ingest_burst_no_bulkhead"):
        for _ in range(6):               # six lectures ingested at once: more jobs than the embedding pool has slots
            sim.eng.at(60.0, lambda: sim.ingestion_job(100, call_scale=12.0, bulkhead=(name == "ingest_burst")))
    elif name == "minicpm_stuck":
        sim.minicpm.slow.append((100.0, duration_s, 30.0))
    elif name == "reranker_down":
        sim.rerank.down.append((100.0, duration_s))
    elif name == "embed_down":
        sim.embed.down.append((100.0, duration_s))
    elif name == "reasoner_down":
        sim.reasoner.down.append((100.0, 200.0))
    elif name == "overload":
        pass
    else:
        raise ValueError(name)
    sim.poisson(rate, duration_s, mix)
    sim.eng.run(until=duration_s + 300.0)
    return sim, sim.report()
