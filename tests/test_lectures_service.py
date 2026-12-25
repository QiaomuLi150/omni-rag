"""E5: CPU-only concurrency tests with mocked inference servers: bounded queues, deadlines, cancellation, typed errors, the breaker and ingestion isolation."""

import asyncio
import time

import pytest

from src.lectures import service as sv


def run(coro):
    return asyncio.run(coro)


def test_a_full_queue_rejects_at_once_and_the_server_never_sees_more_than_its_slots():
    async def main():
        pool, server = sv.AdmissionPool("reader", 1, 2), sv.MockServer(0.15)
        tasks = [asyncio.create_task(pool.run(lambda: server.call(i))) for i in range(5)]
        await asyncio.sleep(0)
        res = await asyncio.gather(*tasks, return_exceptions=True)
        return pool, server, res

    pool, server, res = run(main())
    assert sum(isinstance(r, sv.QueueFull) for r in res) == 2 and sum(isinstance(r, dict) for r in res) == 3
    assert server.max_in_flight == 1 and pool.stats.max_queue_seen <= 2 and pool.stats.rejected == 2
    assert all(r.code == "queue_full" for r in res if isinstance(r, sv.QueueFull))


def test_a_deadline_covers_waiting_and_running_and_frees_the_slot():
    async def main():
        pool, server = sv.AdmissionPool("reader", 1, 4), sv.MockServer(0.2)
        first = asyncio.create_task(pool.run(lambda: server.call(1)))
        await asyncio.sleep(0.01)
        waited = await asyncio.gather(pool.run(lambda: server.call(2), deadline_s=0.05), return_exceptions=True)
        slow = await asyncio.gather(pool.run(lambda: server.call(3), deadline_s=0.05), return_exceptions=True)
        await first
        after = await pool.run(lambda: server.call(4), deadline_s=1.0)
        return pool, waited[0], slow[0], after

    pool, waited, slow, after = run(main())
    assert isinstance(waited, sv.DeadlineExceeded) and isinstance(slow, sv.DeadlineExceeded) and after["ok"] and pool.stats.timed_out == 2 and pool.running == 0


def test_cancelling_a_running_request_cancels_the_call_and_releases_the_slot():
    async def main():
        pool, server = sv.AdmissionPool("reader", 1, 2), sv.MockServer(1.0)
        t = asyncio.create_task(pool.run(lambda: server.call("x")))
        await asyncio.sleep(0.05)
        server.latency_s = 0.01                                    # the call in flight keeps its 1 s; the next one is quick
        queued = asyncio.create_task(pool.run(lambda: server.call("y")))
        await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        out = await asyncio.wait_for(queued, 1.0)
        return pool, server, out

    pool, server, out = run(main())
    assert server.cancelled == 1 and out["ok"] and pool.running == 0 and pool.stats.cancelled == 1, "the queued request took the freed slot"


def test_downstream_failures_are_typed_and_the_breaker_fails_fast_then_recovers():
    async def main():
        now = [0.0]
        pool, server = sv.AdmissionPool("reader", 1, 2, breaker_failures=3, breaker_cooldown_s=5.0, clock=lambda: now[0]), sv.MockServer(0.0, fail_first=3)
        errs = []
        for _ in range(3):
            try:
                await pool.run(lambda: server.call())
            except sv.ServiceError as e:
                errs.append(e)
        try:
            await pool.run(lambda: server.call())
        except sv.ServiceError as e:
            errs.append(e)
        calls_when_open = server.calls
        now[0] = 6.0
        ok = await pool.run(lambda: server.call())
        return errs, calls_when_open, server.calls, ok, pool

    errs, calls_open, calls_after, ok, pool = run(main())
    assert [type(e) for e in errs] == [sv.UpstreamError] * 3 + [sv.CircuitOpen] and calls_open == 3, "an open circuit sends nothing downstream"
    assert ok["ok"] and calls_after == 4 and pool.stats.circuit_rejected == 1 and errs[0].code == "upstream_error" and "mock upstream failure" in str(errs[0])


def test_ingestion_cannot_take_a_slot_from_questions():
    async def main(flood: bool):
        server = sv.MockServer(0.02)

        def search(q, v):
            time.sleep(0.01)
            return {"q": q}

        svc = sv.StagingService(search, lambda res: server.call(res), retrieve_slots=4, reader_slots=2, reader_queue=16, ingest_slots=1, ingest_queue=2)
        jobs = []
        if flood:
            jobs = [asyncio.create_task(svc.ingest(lambda: time.sleep(0.3))) for _ in range(8)]
            await asyncio.sleep(0.02)
        lat = []

        async def one(i):
            t = time.monotonic()
            await svc.answer(f"q{i}", None, deadline_s=3.0)
            lat.append(time.monotonic() - t)

        await asyncio.gather(*[one(i) for i in range(10)])
        res = await asyncio.gather(*jobs, return_exceptions=True)
        return sorted(lat)[-1], res, svc

    quiet, _, _ = run(main(False))
    busy, res, svc = run(main(True))
    assert busy < quiet * 2 + 0.1, f"questions slowed by ingestion: {quiet:.3f}s -> {busy:.3f}s"
    assert sum(isinstance(r, sv.QueueFull) for r in res) >= 4, "the ingestion flood is bounded and rejected beyond its own queue"
    assert svc.pools["reader"].stats.rejected == 0 and svc.pools["ingest"].stats.rejected >= 4


def test_the_staging_service_enforces_one_deadline_and_bounded_reader_concurrency():
    async def main():
        server = sv.MockServer(0.1)
        svc = sv.StagingService(lambda q, v: {"q": q}, lambda r: server.call(r), reader_slots=2, reader_queue=3)
        ok = await asyncio.gather(*[svc.answer(f"q{i}", None, deadline_s=2.0) for i in range(5)], return_exceptions=True)
        over = await asyncio.gather(*[svc.answer(f"q{i}", None, deadline_s=2.0) for i in range(8)], return_exceptions=True)
        tight = await asyncio.gather(*[svc.answer(f"t{i}", None, deadline_s=0.12) for i in range(4)], return_exceptions=True)
        return server, ok, over, tight

    server, ok, over, tight = run(main())
    assert all(isinstance(r, dict) for r in ok) and server.max_in_flight == 2
    assert sum(isinstance(r, sv.QueueFull) for r in over) >= 3 and all(isinstance(r, (dict, sv.QueueFull)) for r in over)
    assert any(isinstance(r, sv.DeadlineExceeded) for r in tight) and all(isinstance(r, (dict, sv.ServiceError)) for r in tight)
