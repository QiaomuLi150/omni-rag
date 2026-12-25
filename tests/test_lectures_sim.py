"""Load scenarios on simulated endpoints: isolation (bulkheads), bounded queues, degradation ladder, circuit breakers.  No model, no sleeping."""

import pytest

from src.lectures import sim as sm

CFG = sm.SimConfig(seed=3)


def test_engine_pool_and_breaker_basics():
    eng = sm.Engine()
    rng = __import__("random").Random(0)
    pool = sm.Pool(eng, "p", 1, 1, 5.0, lambda r: 2.0, rng)
    got = []
    for i in range(3):
        pool.submit(lambda st, lat, i=i: got.append((i, st, round(lat, 1))))
    eng.run()
    assert got == [(2, "rejected", 0.0), (0, "ok", 2.0), (1, "ok", 4.0)], "second waits, third is rejected at once (queue of 1)"
    slow = sm.Pool(eng, "s", 1, 1, 1.0, lambda r: 3.0, rng)
    out = []
    slow.submit(lambda st, lat: out.append((st, lat)))
    eng.run()
    assert out == [("timeout", 1.0)], "a call is cut at its budget"
    b = sm.Breaker(k=2, open_s=10.0)
    b.record(False, 1, 0.0); b.record(False, 1, 1.0)
    assert not b.allow(5.0) and b.allow(12.0) and not b.allow(12.1), "half-open lets exactly one probe through"
    b.record(True, 1, 13.0)
    assert b.allow(13.5) and b.opened_count == 1


def test_baseline_meets_the_latency_targets_of_the_design():
    sim, rep = sm.run_scenario("baseline", CFG, rate=0.4, duration_s=900)
    t = sim.report(["T"])
    assert rep["rejection_rate"] == 0 and t["p50"] <= 5.5 and t["p95"] <= 9.0, t
    assert sim.report(["TV"])["p95"] <= 12.0 and sim.report(["AV"])["p95"] <= 25.0
    assert rep["degraded_rate"] < 0.15, "AV serial queue may force an occasional fallback, not routine"


def test_ingestion_burst_does_not_move_interactive_p95_more_than_ten_percent_and_the_control_shows_the_test_can_fail():
    base, _ = sm.run_scenario("baseline", CFG, rate=1.0, duration_s=600)
    burst, _ = sm.run_scenario("ingest_burst", CFG, rate=1.0, duration_s=600)
    control, _ = sm.run_scenario("ingest_burst_no_bulkhead", CFG, rate=1.0, duration_s=600)
    for kinds in (["T"], ["TV"], ["T", "TV", "AV"]):
        b, x = base.report(kinds)["p95"], burst.report(kinds)["p95"]
        assert x <= b * 1.10 + 1e-9, (kinds, b, x)
    assert sm.percentile(burst.embed.stats.waits, 0.95) <= 0.05, "interactive embeds never wait behind ingestion"
    assert burst.ingest_calls == 600 and len(burst.ingest_done) == 6, "the ingestion jobs still finish, in leftover capacity"
    assert sm.percentile(control.embed.stats.waits, 0.95) > 0.5 and control.embed.stats.max_queue > burst.embed.stats.max_queue, \
        "control: the same burst without the bulkhead does queue interactive embeds"
    assert control.report()["p95"] > burst.report()["p95"]


def test_a_stuck_minicpmo_degrades_only_av_and_opens_its_breaker():
    sim, rep = sm.run_scenario("minicpm_stuck", CFG, rate=0.5, duration_s=600)
    base, _ = sm.run_scenario("baseline", CFG, rate=0.5, duration_s=600)
    assert rep["breaker_opens"]["minicpm"] >= 1 and "TF_FALLBACK" in rep["flags"]
    assert sim.report(["T"])["p95"] <= base.report(["T"])["p95"] * 1.10 + 1e-9, "T is isolated from the stuck service"
    assert sim.report(["TV"])["p95"] <= base.report(["TV"])["p95"] * 1.10 + 1e-9
    av = [o for o in sim.outcomes if o.kind == "AV" and o.latency and o.status in ("ok", "degraded")]
    assert all(o.latency <= 60 for o in av)
    strict = sm.SimConfig(seed=3, allow_fallback=False)
    s2, rep2 = sm.run_scenario("minicpm_stuck", strict, rate=0.5, duration_s=600)
    assert any(o.status == "error_503" and o.kind == "AV" for o in s2.outcomes) and all(o.status != "error_503" for o in s2.outcomes if o.kind != "AV")


def test_degradation_ladder_reranker_embedding_and_reasoner():
    _, rr = sm.run_scenario("reranker_down", CFG, rate=0.3, duration_s=400)
    assert "RRF_ORDER" in rr["flags"] and rr["by_status"].get("error_503", 0) == 0
    _, er = sm.run_scenario("embed_down", CFG, rate=0.3, duration_s=400)
    assert "BM25_ONLY" in er["flags"] and er["by_status"].get("error_503", 0) == 0
    sim, zr = sm.run_scenario("reasoner_down", CFG, rate=0.3, duration_s=400)
    assert zr["by_status"].get("error_503", 0) > 0, "no reader: a typed error, not a hang"
    late = [o for o in sim.outcomes if o.status == "ok"]
    assert late, "service recovers after the outage window"


def test_overload_is_shed_with_429_and_queues_stay_bounded():
    sim, rep = sm.run_scenario("overload", CFG, rate=6.0, duration_s=300, mix={"T": 1.0})
    assert rep["rejection_rate"] > 0.3
    assert rep["max_queue"]["reasoner"] <= 12 and rep["max_queue"]["rerank"] <= 8 and rep["max_queue"]["embed"] <= 16
    assert rep["p99"] <= sim.cfg.deadline_s, "admitted requests finish inside the deadline"
    assert sim.gateway_active == 0, "nothing is left in flight once the load stops"
