"""Per-request readings from a vLLM server's Prometheus page, by before/after difference.

The counters on ``/metrics`` are cumulative over the server's life and the reasoner is shared, so a
single reading says nothing about one request.  Two readings around a request do, provided nobody
else used the server in between: the difference in the number of finished requests says so.  A row
whose difference does not equal the number of requests we sent is marked ``attributable = False`` and
is never used for a latency or cache statement.

Read-only: one HTTP GET per reading.  Nothing here sends a prompt, starts, stops or configures a server.

What is read (names as vLLM 0.28 prints them):

* requests finished (all ``finished_reason`` labels), prompt tokens, tokens served from the prefix cache,
  tokens actually computed in prefill, generated tokens;
* prefix-cache queries and hits (tokens), multimodal-input cache queries and hits (items, i.e. images);
* sums of the per-request histograms: queue time, time to first token, decode time, end-to-end time;
* gauges: requests running and waiting, KV-cache usage.

Known defect in the server build in use: ``request_prefill_time_seconds`` and ``request_inference_time_seconds``
report sums near 2e9 s (a bad timestamp), so they are not read.  Prefill is taken as time to first token minus queue time.
"""

from __future__ import annotations

import re
import urllib.request
from typing import Any, Callable, Dict, Optional

URL = "http://127.0.0.1:8003/metrics"

# plain counters: output key -> metric name (summed over all label sets)
COUNTERS = {
    "requests": "vllm:request_success_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "cached_tokens": "vllm:prompt_tokens_cached_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "mm_queries": "vllm:mm_cache_queries_total",
    "mm_hits": "vllm:mm_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
# histograms read through their _sum and _count
HISTOGRAMS = {
    "queue_s": "vllm:request_queue_time_seconds",
    "ttft_s": "vllm:time_to_first_token_seconds",
    "decode_s": "vllm:request_decode_time_seconds",
    "e2e_s": "vllm:e2e_request_latency_seconds",
    "computed_tokens": "vllm:request_prefill_kv_computed_tokens",
}
GAUGES = {"running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting", "kv_usage": "vllm:kv_cache_usage_perc"}

_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|[-+]Inf)\s*$")


def parse(text: str) -> Dict[str, float]:
    """Every sample on the page, summed over label sets, by metric name."""
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line.strip())
        if not m:
            continue
        try:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
        except ValueError:
            continue
    return out


def reading(text: str) -> Dict[str, float]:
    """The numbers this module uses, from one page."""
    page = parse(text)
    out: Dict[str, float] = {}
    for key, name in COUNTERS.items():
        out[key] = page.get(name, 0.0)
    for key, name in HISTOGRAMS.items():
        out[key + "_sum"] = page.get(name + "_sum", 0.0)
        out[key + "_count"] = page.get(name + "_count", 0.0)
    for key, name in GAUGES.items():
        out[key] = page.get(name, float("nan"))
    return out


def fetch(url: str = URL, timeout: float = 3.0) -> str:
    return urllib.request.urlopen(url, timeout=timeout).read().decode()


class Probe:
    """Takes readings; ``fetch`` is injectable so tests and offline runs need no server."""

    def __init__(self, fetcher: Optional[Callable[[], str]] = None):
        self._fetch = fetcher or fetch

    def read(self) -> Optional[Dict[str, float]]:
        try:
            return reading(self._fetch())
        except Exception:
            return None


def delta(before: Optional[Dict[str, float]], after: Optional[Dict[str, float]], expected_requests: int = 1) -> Dict[str, Any]:
    """What happened on the server between two readings.

    ``attributable`` is true only when exactly ``expected_requests`` requests finished in between and none was
    running at the first reading, i.e. the difference is ours alone.  Per-request figures are then exact,
    not averages; with more than one request they are means and say so (``requests``)."""
    if before is None or after is None:
        return {"attributable": False, "reason": "metrics unreadable"}
    n = after["requests"] - before["requests"]
    out: Dict[str, Any] = {"requests": n, "attributable": False}
    for key in ("prompt_tokens", "cached_tokens", "generation_tokens", "prefix_queries", "prefix_hits", "mm_queries", "mm_hits", "preemptions"):
        out[key] = after[key] - before[key]
    for key in HISTOGRAMS:
        out[key] = after[key + "_sum"] - before[key + "_sum"]
        out[key + "_n"] = after[key + "_count"] - before[key + "_count"]
    out["prefill_s"] = out["ttft_s"] - out["queue_s"]            # the build's own prefill-time metric is unusable (see module doc)
    out["running_before"], out["waiting_before"] = before["running"], before["waiting"]
    if n != expected_requests:
        out["reason"] = f"{n:g} requests finished on the server, {expected_requests} sent by this run"
    elif before["running"] and before["running"] > 0:
        out["reason"] = "the server was busy at the first reading"
    else:
        out["attributable"] = True
    # a spoiled histogram (the prefill/inference time defect) would show up as an absurd sum; refuse to report it
    if out["e2e_s"] > 3600 * max(1, n):
        out["attributable"], out["reason"] = False, "end-to-end time sum is not credible"
    return out


def cache_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    """The few figures a latency argument needs, from an attributable delta."""
    if not d.get("attributable"):
        return {"attributable": False, "reason": d.get("reason")}
    prompt = d["prompt_tokens"]
    return {
        "attributable": True,
        "prompt_tokens": prompt, "cached_tokens": d["cached_tokens"], "computed_tokens": d["computed_tokens"],
        "cached_share": round(d["cached_tokens"] / prompt, 4) if prompt else None,
        "mm_items": d["mm_queries"], "mm_hits": d["mm_hits"],
        "queue_s": round(d["queue_s"], 4), "prefill_s": round(d["prefill_s"], 4), "decode_s": round(d["decode_s"], 4),
        "e2e_s": round(d["e2e_s"], 4), "generation_tokens": d["generation_tokens"],
    }
