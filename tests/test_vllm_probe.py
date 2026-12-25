"""bench.vllm_probe: parsing a real metrics page and attributing differences to one request.  No server."""

from pathlib import Path

import pytest

from bench import vllm_probe as vp

SAMPLE = (Path(__file__).parent / "fixtures" / "vllm_metrics_sample.txt").read_text()


def page(**kw):
    """A minimal page with the counters this module reads."""
    d = dict(success=10, prompt=1000, cached=200, gen=500, pq=1000, ph=200, mq=4, mh=2, comp=800, running=0, waiting=0,
             queue=0.5, ttft=6.0, decode=4.0, e2e=11.0, n=10)
    d.update(kw)
    return "\n".join([
        f'vllm:request_success_total{{engine="0",finished_reason="stop"}} {d["success"]}',
        f'vllm:request_success_total{{engine="0",finished_reason="error"}} 0',
        f'vllm:prompt_tokens_total{{engine="0"}} {d["prompt"]}',
        f'vllm:prompt_tokens_cached_total{{engine="0"}} {d["cached"]}',
        f'vllm:generation_tokens_total{{engine="0"}} {d["gen"]}',
        f'vllm:prefix_cache_queries_total{{engine="0"}} {d["pq"]}',
        f'vllm:prefix_cache_hits_total{{engine="0"}} {d["ph"]}',
        f'vllm:mm_cache_queries_total{{engine="0"}} {d["mq"]}',
        f'vllm:mm_cache_hits_total{{engine="0"}} {d["mh"]}',
        f'vllm:request_prefill_kv_computed_tokens_sum{{engine="0"}} {d["comp"]}',
        f'vllm:request_prefill_kv_computed_tokens_count{{engine="0"}} {d["n"]}',
        f'vllm:request_queue_time_seconds_sum{{engine="0"}} {d["queue"]}',
        f'vllm:request_queue_time_seconds_count{{engine="0"}} {d["n"]}',
        f'vllm:time_to_first_token_seconds_sum{{engine="0"}} {d["ttft"]}',
        f'vllm:time_to_first_token_seconds_count{{engine="0"}} {d["n"]}',
        f'vllm:request_decode_time_seconds_sum{{engine="0"}} {d["decode"]}',
        f'vllm:request_decode_time_seconds_count{{engine="0"}} {d["n"]}',
        f'vllm:e2e_request_latency_seconds_sum{{engine="0"}} {d["e2e"]}',
        f'vllm:e2e_request_latency_seconds_count{{engine="0"}} {d["n"]}',
        f'vllm:num_requests_running{{engine="0"}} {d["running"]}',
        f'vllm:num_requests_waiting{{engine="0"}} {d["waiting"]}',
        f'vllm:kv_cache_usage_perc{{engine="0"}} 0.0',
    ])


def test_a_real_page_parses_and_sums_labels():
    r = vp.reading(SAMPLE)
    assert r["requests"] == 17418 + 1197 + 324                      # every finished_reason label
    assert r["prompt_tokens"] > r["cached_tokens"] > 0
    assert r["mm_queries"] >= r["mm_hits"] > 0
    assert r["e2e_s_count"] == r["ttft_s_count"] == r["queue_s_count"]
    assert 0 <= r["kv_usage"] <= 1


def test_the_defective_prefill_histogram_is_not_read():
    assert "prefill_time" not in " ".join(vp.reading(SAMPLE))
    assert "request_prefill_time_seconds_sum" in SAMPLE            # it is on the page, and absurd
    assert vp.parse(SAMPLE)["vllm:request_prefill_time_seconds_sum"] > 1e8


def test_comments_and_malformed_lines_are_skipped():
    assert vp.parse("# HELP x y\n# TYPE x counter\nnot a metric line\nx 3\n") == {"x": 3.0}


def test_one_request_is_attributed_exactly():
    before = vp.reading(page())
    after = vp.reading(page(success=11, prompt=8000, cached=7000, gen=580, pq=8000, ph=7000, mq=5, mh=3, comp=1800, queue=0.52, ttft=6.9, decode=5.2, e2e=12.4, n=11))
    d = vp.delta(before, after, expected_requests=1)
    assert d["attributable"] and d["requests"] == 1
    assert d["prompt_tokens"] == 7000 and d["cached_tokens"] == 6800 and d["generation_tokens"] == 80
    assert d["mm_queries"] == 1 and d["mm_hits"] == 1                # the one image was found in the multimodal cache
    assert d["prefill_s"] == pytest.approx(0.9 - 0.02)             # ttft delta minus queue delta
    assert d["decode_s"] == pytest.approx(1.2) and d["e2e_s"] == pytest.approx(1.4)
    s = vp.cache_summary(d)
    assert s["cached_share"] == pytest.approx(6800 / 7000, abs=1e-4) and s["computed_tokens"] == 1000


def test_traffic_from_someone_else_makes_the_difference_unusable():
    before = vp.reading(page())
    after = vp.reading(page(success=13, n=13))
    d = vp.delta(before, after, expected_requests=1)
    assert not d["attributable"] and "3 requests finished" in d["reason"]
    assert vp.cache_summary(d)["attributable"] is False


def test_a_busy_server_at_the_first_reading_is_not_attributable():
    d = vp.delta(vp.reading(page(running=2)), vp.reading(page(success=11, n=11)))
    assert not d["attributable"] and "busy" in d["reason"]


def test_unreadable_metrics_and_absurd_sums_are_refused():
    assert vp.delta(None, vp.reading(page()))["attributable"] is False
    d = vp.delta(vp.reading(page()), vp.reading(page(success=11, n=11, e2e=2.0e9)))
    assert not d["attributable"] and "credible" in d["reason"]


def test_probe_returns_none_when_the_fetch_fails():
    def boom():
        raise OSError("down")
    assert vp.Probe(boom).read() is None
    assert vp.Probe(lambda: page()).read()["requests"] == 10
