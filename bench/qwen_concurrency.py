"""Small exploratory concurrency test of the EXISTING Qwen3-VL-8B text-plus-frames reader path (:8003).  Not production throughput certification.

``prepare``  (offline, 0 requests): rebuild the 12 recorded Stage C reader inputs from the saved question vectors, check that they are identical to what the Stage C run sent, and write
             ``requests.json``.
``plan``     (offline, 0 requests): print the request budget, the plan hash, the stopping conditions and the local pre-flight (read-only ``nvidia-smi`` / ``ps``; nothing is sent anywhere).
``run``      (needs the owner's authorization of the exact plan hash and counts): closed-loop load at concurrency 1, 2 and 4, 12 requests per level, 36 POSTs in all to :8003 only, hard HTTP cap, retries off.

No embedding, no :8001, no :8004, no restart, no configuration change.  Every request is the reader's own call (``VLLMProvider.generate``: the frames, then the packed prompt, ``max_tokens`` 640,
temperature 0), so the load is the reader path as it is served.  A short per-request line is put in front of the prompt text so that the server's prefix cache cannot answer a repeated prompt
(the same 12 prompts are used at every level); it adds a few tokens and changes nothing else.  A p95 is NOT reported: 12 requests per level cannot support one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENDPOINT = "http://127.0.0.1:8003"
LEVELS = (1, 2, 4)
PER_LEVEL = 12
MAX_TOKENS = 640                      # the reader's own limit (reader.READER_MAX_TOKENS)
TIMEOUT_S = 60.0                      # the provider's own default request timeout
SAMPLE_S = 1.0

# stopping conditions (checked between requests; requests already in flight are allowed to finish)
STOP_ERRORS_TOTAL = 3                 # errors or timeouts in the whole run
STOP_CONSECUTIVE_FAILURES = 2
STOP_TIMEOUTS = 2
ESCALATE_ONLY_IF_PREVIOUS_MAX_LATENCY_S = 30.0
GPU_PRE_UTIL_MAX = 30.0               # % mean of 5 samples before the run
GPU_MEM_FRACTION_MAX = 0.95
GPU_TEMP_MAX_C = 85.0
SERVER_WAITING_MAX = 8                # vLLM waiting queue: something other than this test is loading :8003
WALL_BUDGET_S = 900.0


# ---------------------------------------------------------------- inputs
def prepare(set_path: Path, vectors: Path, report: Path, out: Path) -> Dict[str, Any]:
    from research.experiments.l15_replay import load_inputs

    qs, replayed, check = load_inputs(set_path, vectors, report)
    if not check["identical"]:
        raise SystemExit(f"refused: the replay does not reproduce the recorded inputs: {check['differences']}")
    rows = {r["id"]: r for r in json.loads(report.read_text())["rows"]}
    reqs = []
    for q in qs:
        r = rows[q["id"]]
        reqs.append({"id": q["id"], "category": q["category"], "prompt": replayed[q["id"]]["prompt"], "frames": replayed[q["id"]]["frames"],
                     "stage_c": {"prompt_tokens": r["reader"].get("prompt_tokens"), "completion_tokens": r["reader"].get("completion_tokens"), "latency_s": r.get("latency_s"),
                                 "packed_text_tokens": r["packed"]["text_tokens"], "packed_image_tokens": r["packed"]["image_tokens"], "images": len(replayed[q["id"]]["frames"])}})
    out.mkdir(parents=True, exist_ok=True)
    doc = {"source_report": str(report), "replay_identical_to_stage_c": True, "requests": reqs}
    (out / "requests.json").write_text(json.dumps(doc, indent=1))
    return doc


def load_requests(path: Path) -> List[Dict[str, Any]]:
    doc = json.loads(path.read_text())
    if not doc.get("replay_identical_to_stage_c"):
        raise SystemExit("refused: requests.json was not checked against the Stage C record")
    return doc["requests"]


def plan_hash(requests_path: Path, levels, per_level: int, nonce: bool) -> str:
    h = hashlib.sha256()
    h.update(Path(requests_path).read_bytes())
    h.update(json.dumps({"levels": list(levels), "per_level": per_level, "nonce": nonce, "max_tokens": MAX_TOKENS, "timeout_s": TIMEOUT_S, "endpoint": ENDPOINT, "posts_per_request": 1, "resend_on_500": False}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def level_order(requests: List[Dict[str, Any]], level: int, per_level: int) -> List[Dict[str, Any]]:
    """The same inputs at every level, in a different (seeded) order, so concurrent requests are a varied mix of short and long ones."""
    order = list(requests)[:per_level]
    random.Random(1000 + level).shuffle(order)
    return order


def build_prompt(req: Dict[str, Any], run_id: str, level: int, i: int, nonce: bool) -> str:
    return (f"[load-test {run_id} level {level} item {i}]\n" if nonce else "") + req["prompt"]


# ---------------------------------------------------------------- provider with a hard, thread-safe cap
def counted_provider(cap: int, timeout_s: float = TIMEOUT_S):
    from src.gateway.base import ModelUnavailableError
    from src.gateway.vllm_provider import VLLMProvider

    class _P(VLLMProvider):
        def __init__(self):
            super().__init__(max_retries=0, timeout_sec=timeout_s, resend_on_500=False)        # one POST per logical request: no library retry, no resend
            self.cap, self.http, self.status = cap, 0, {}
            self._lock = threading.Lock()

        def _post_with_retry(self, url, payload, request_id, timeout=None):
            with self._lock:
                if "/v1/" not in url or not url.startswith(ENDPOINT) or self.http >= self.cap:
                    raise ModelUnavailableError(f"the authorized request cap ({self.cap} POSTs to {ENDPOINT}) is used up or the endpoint is not authorized: {url}")
                self.http += 1
            resp = super()._post_with_retry(url, payload, request_id, timeout)
            with self._lock:
                self.status[resp.status_code] = self.status.get(resp.status_code, 0) + 1
            return resp

    return _P()


# ---------------------------------------------------------------- local, read-only probes (nothing is sent to any service)
def _run(cmd: List[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def qwen_server_gpu() -> Dict[str, Any]:
    """Which GPU hosts the :8003 server: the GPU whose compute processes belong to the process tree of ``vllm serve ... --port 8003``.  Read-only (``ps``, ``nvidia-smi``)."""
    ps = [l.split(None, 2) for l in _run(["ps", "-eo", "pid,ppid,args"]).splitlines()[1:] if l.strip()]
    root = [int(p[0]) for p in ps if len(p) == 3 and "vllm serve" in p[2] and "--port 8003" in p[2]]
    kids = {}
    for p in ps:
        if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
            kids.setdefault(int(p[1]), []).append(int(p[0]))
    tree, todo = set(root), list(root)
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in tree:
                tree.add(k)
                todo.append(k)
    gpus = {}
    for l in _run(["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in l.split(",")]
        if len(f) == 3:
            gpus[f[1]] = {"index": int(f[0]), "memory_total_mib": float(f[2])}
    apps = []
    for l in _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in l.split(",")]
        if len(f) == 3 and f[1].isdigit():
            apps.append({"uuid": f[0], "pid": int(f[1]), "mib": float(f[2] or 0)})
    mine = {a["uuid"] for a in apps if a["pid"] in tree}
    if len(mine) != 1:
        return {"found": False, "reason": f"expected exactly one GPU for the :8003 server, found {len(mine)}", "server_pids": sorted(tree)}
    uuid = next(iter(mine))
    return {"found": True, "index": gpus[uuid]["index"], "uuid": uuid, "memory_total_mib": gpus[uuid]["memory_total_mib"], "server_pids": sorted(tree),
            "other_processes": [a for a in apps if a["uuid"] == uuid and a["pid"] not in tree]}


def gpu_sample(gpu: Dict[str, Any]) -> Dict[str, Any]:
    f = [x.strip() for x in _run(["nvidia-smi", "-i", str(gpu["index"]), "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]).strip().split(",")]
    num = lambda s: float(s) if re.fullmatch(r"[0-9.]+", s or "") else None
    ok = len(f) == 4
    others = []
    for l in _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]).splitlines():
        g = [x.strip() for x in l.split(",")]
        if len(g) == 2 and g[0] == gpu.get("uuid") and g[1].isdigit() and int(g[1]) not in set(gpu.get("server_pids", [])):
            others.append(int(g[1]))
    return {"util": num(f[0]) if ok else None, "mem_mib": num(f[1]) if ok else None, "temp_c": num(f[2]) if ok else None, "power_w": num(f[3]) if ok else None, "t": time.time(), "others": others}


def preflight(gpu_info: Optional[Dict[str, Any]] = None, probe: Callable = gpu_sample, n: int = 5) -> Dict[str, Any]:
    """Refuse to start unless the GPU of the :8003 server is quiet and carries no other tenant.  Local and read-only."""
    gpu = gpu_info or qwen_server_gpu()
    if not gpu.get("found"):
        return {"ok": False, "reason": gpu.get("reason", "no GPU found"), "gpu": gpu}
    samples = []
    for _ in range(n):
        samples.append(probe(gpu))
        time.sleep(0 if n == 1 or probe is not gpu_sample else SAMPLE_S)
    utils = [s["util"] for s in samples if s["util"] is not None]
    mems = [s["mem_mib"] for s in samples if s["mem_mib"] is not None]
    temps = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
    problems = []
    if temps and max(temps) > GPU_TEMP_MAX_C:
        problems.append(f"GPU temperature {max(temps)} C > {GPU_TEMP_MAX_C} C")
    if not utils:
        problems.append("no GPU utilization reading")
    elif statistics.mean(utils) > GPU_PRE_UTIL_MAX:
        problems.append(f"the GPU is already busy (mean utilization {statistics.mean(utils):.0f}% > {GPU_PRE_UTIL_MAX:.0f}%)")
    if mems and max(mems) > GPU_MEM_FRACTION_MAX * gpu["memory_total_mib"]:
        problems.append(f"GPU memory above {GPU_MEM_FRACTION_MAX:.0%}")
    if gpu.get("other_processes"):
        problems.append(f"other processes use this GPU: {[p['pid'] for p in gpu['other_processes']]}")
    return {"ok": not problems, "problems": problems, "gpu": gpu, "samples": len(samples), "util_mean": round(statistics.mean(utils), 1) if utils else None, "mem_mib_max": max(mems) if mems else None, "temp_c_max": max(temps) if temps else None,
            "power_w_last": samples[-1].get("power_w")}


METRIC_RE = re.compile(r"^(vllm:[A-Za-z0-9_:]*(?:prefix_cache_(?:hits|queries)|num_requests_(?:running|waiting)|kv_cache_usage_perc)[A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", re.M)


def parse_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, val in METRIC_RE.findall(text):
        try:
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            pass
    return out


def fetch_metrics(timeout: float = 2.0) -> Optional[Dict[str, float]]:
    import requests

    try:
        r = requests.get(ENDPOINT + "/metrics", timeout=timeout)
        return parse_metrics(r.text) if r.status_code == 200 else None
    except Exception:
        return None


# ---------------------------------------------------------------- the load
class Sampler(threading.Thread):
    """GPU (local nvidia-smi) and, if authorized, the server's /metrics (GET, counted and capped), once per second, until stopped.  Raises the abort flag on a GPU/queue guard."""

    def __init__(self, gpu, probe, metrics_fn, max_gets: int, abort: threading.Event, reasons: List[str], period: float = SAMPLE_S):
        super().__init__(daemon=True)
        self.gpu, self.probe, self.metrics_fn, self.max_gets, self.abort, self.reasons, self.period = gpu, probe, metrics_fn, max_gets, abort, reasons, period
        self.stop_flag = threading.Event()
        self.gpu_samples: List[Dict[str, Any]] = []
        self.metric_samples: List[Dict[str, Any]] = []
        self.gets = 0
        self._glock = threading.Lock()

    def take_get(self) -> bool:
        with self._glock:
            if self.gets >= self.max_gets:
                return False
            self.gets += 1
            return True

    def run(self):
        while not self.stop_flag.is_set():
            s = self.probe(self.gpu)
            self.gpu_samples.append(s)
            if s.get("temp_c") and s["temp_c"] > GPU_TEMP_MAX_C:
                self._trip(f"GPU temperature {s['temp_c']} C > {GPU_TEMP_MAX_C} C")
            if s.get("mem_mib") and s["mem_mib"] > GPU_MEM_FRACTION_MAX * self.gpu["memory_total_mib"]:
                self._trip("GPU memory above the guard")
            if s.get("others"):
                self._trip(f"another process appeared on the :8003 GPU: {s['others']}")
            if self.metrics_fn and self.take_get():
                m = self.metrics_fn()
                if m is not None:
                    m = dict(m, t=time.time())
                    self.metric_samples.append(m)
                    w = max((v for k, v in m.items() if "num_requests_waiting" in k), default=0)
                    if w > SERVER_WAITING_MAX:
                        self._trip(f"the server's waiting queue is {w:.0f} (> {SERVER_WAITING_MAX}): something else is loading :8003")
            self.stop_flag.wait(self.period)

    def _trip(self, why: str):
        if why not in self.reasons:
            self.reasons.append(why)
        self.abort.set()


def run_load(provider, requests_: List[Dict[str, Any]], levels=LEVELS, per_level: int = PER_LEVEL, nonce: bool = True, run_id: str = "r", out: Optional[Path] = None,
             gpu: Optional[Dict[str, Any]] = None, probe: Callable = gpu_sample, metrics_fn: Optional[Callable] = None, max_gets: int = 0, sample_period: float = SAMPLE_S,
             clock: Callable[[], float] = time.perf_counter) -> Dict[str, Any]:
    abort, reasons = threading.Event(), []
    state = {"errors": 0, "timeouts": 0, "consecutive": 0}
    lock = threading.Lock()
    log: List[Dict[str, Any]] = []
    levels_out: List[Dict[str, Any]] = []
    sampler = Sampler(gpu or {"index": 0, "memory_total_mib": 1e12}, probe, metrics_fn, max_gets, abort, reasons, sample_period) if (gpu is not None or metrics_fn) else None
    t_run = clock()
    if sampler:
        sampler.start()
    try:
        for li, c in enumerate(levels):
            if abort.is_set():
                break
            if levels_out and levels_out[-1]["latency_s"]["max"] is not None and levels_out[-1]["latency_s"]["max"] > ESCALATE_ONLY_IF_PREVIOUS_MAX_LATENCY_S:
                reasons.append(f"not escalating to concurrency {c}: the previous level's slowest request took {levels_out[-1]['latency_s']['max']} s")
                break
            if levels_out and levels_out[-1]["errors"]:
                reasons.append(f"not escalating to concurrency {c}: the previous level had errors")
                break
            order = level_order(requests_, c, per_level)
            inflight = {"now": 0, "peak": 0}
            recs: List[Dict[str, Any]] = []
            g0, m0 = (len(sampler.gpu_samples), len(sampler.metric_samples)) if sampler else (0, 0)
            metrics_before = metrics_fn() if (metrics_fn and sampler and sampler.take_get()) else None
            t_level = clock()

            def one(i_req):
                i, req = i_req
                if out and (out / "STOP").exists() and not abort.is_set():
                    reasons.append("stopped: STOP file")
                    abort.set()
                if abort.is_set() or clock() - t_run > WALL_BUDGET_S:
                    return {"id": req["id"], "i": i, "status": "not_sent", "latency_s": None}
                with lock:
                    inflight["now"] += 1
                    inflight["peak"] = max(inflight["peak"], inflight["now"])
                t0 = clock()
                rec = {"id": req["id"], "i": i, "level": c, "start_offset_s": round(t0 - t_level, 3)}
                try:
                    g = provider.generate(build_prompt(req, run_id, c, i, nonce), media=list(req["frames"]), max_tokens=MAX_TOKENS)
                    rec.update(status="ok", latency_s=round(clock() - t0, 3), prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens, finish_reason=g.finish_reason, answer_chars=len(g.text or ""), text=g.text)
                    with lock:
                        state["consecutive"] = 0
                except Exception as exc:                                # reported, never hidden
                    msg = f"{type(exc).__name__}: {exc}"[:300]
                    timed_out = "timed out" in msg.lower()
                    rec.update(status="timeout" if timed_out else "error", latency_s=round(clock() - t0, 3), error=msg)
                    with lock:
                        state["errors"] += 1
                        state["timeouts"] += int(timed_out)
                        state["consecutive"] += 1
                        if state["errors"] >= STOP_ERRORS_TOTAL or state["consecutive"] >= STOP_CONSECUTIVE_FAILURES or state["timeouts"] >= STOP_TIMEOUTS:
                            reasons.append(f"stopped: {state['errors']} errors/timeouts ({state['timeouts']} timeouts), {state['consecutive']} in a row")
                            abort.set()
                        if "cap" in msg and "used up" in msg:
                            reasons.append("the authorized HTTP cap was reached")
                            abort.set()
                finally:
                    with lock:
                        inflight["now"] -= 1
                return rec

            with ThreadPoolExecutor(max_workers=c) as ex:
                recs = list(ex.map(one, list(enumerate(order))))
            wall = clock() - t_level
            metrics_after = metrics_fn() if (metrics_fn and sampler and sampler.take_get()) else None
            levels_out.append(_summarize_level(c, recs, wall, inflight["peak"], sampler, g0, m0, metrics_before, metrics_after))
            log += recs
    finally:
        if sampler:
            sampler.stop_flag.set()
            sampler.join(timeout=5)
    rep = {"run_id": run_id, "levels": levels_out, "stop_reasons": reasons, "completed_all_levels": len(levels_out) == len(levels) and not reasons,
           "one_post_per_request": (getattr(provider, "http", None) == sum(1 for r in log if r["status"] != "not_sent")),
           "requests_sent": sum(1 for r in log if r["status"] != "not_sent"), "http_posts": getattr(provider, "http", None), "http_status_counts": getattr(provider, "status", None),
           "metrics_gets": sampler.gets if sampler else 0, "wall_s": round(clock() - t_run, 2), "nonce_prefix_used": nonce, "max_tokens": MAX_TOKENS, "timeout_s": TIMEOUT_S,
           "caveats": ["exploratory, 12 requests per level; not production throughput certification; no p95 is reported (n=12 per level)",
                       "the same 12 prompts are used at every level, in a different order, each with a unique first line so a prefix cache cannot serve a repeated prompt",
                       "the first request of the run is cold; no warm-up request is sent (the budget is exactly the 36 measured requests)",
                       ":8003 is shared: other clients may load it during the test; the server's running/waiting counts (if sampled) show it",
                       "client-side queueing is zero by construction (closed loop with exactly `concurrency` requests in flight); server-side queueing is visible only through the sampled /metrics"]}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "concurrency_report.json").write_text(json.dumps(rep, indent=1, default=str))
        with open(out / "requests_log.jsonl", "w") as f:
            for r in log:
                f.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
        with open(out / "outputs.jsonl", "w") as f:
            for r in log:
                f.write(json.dumps({"level": r.get("level"), "id": r["id"], "i": r["i"], "text": r.get("text")}) + "\n")
        (out / "CONCURRENCY_REPORT.md").write_text(render_md(rep))
    return rep


def _stats(xs: List[float]) -> Dict[str, Optional[float]]:
    return {"n": len(xs), "min": round(min(xs), 3), "median": round(statistics.median(xs), 3), "mean": round(statistics.mean(xs), 3), "max": round(max(xs), 3)} if xs else {"n": 0, "min": None, "median": None, "mean": None, "max": None}


def _summarize_level(c, recs, wall, peak, sampler, g0, m0, mb, ma) -> Dict[str, Any]:
    ok = [r for r in recs if r["status"] == "ok"]
    sent = [r for r in recs if r["status"] != "not_sent"]
    lat = [r["latency_s"] for r in ok]
    ptok, ctok = sum(r["prompt_tokens"] or 0 for r in ok), sum(r["completion_tokens"] or 0 for r in ok)
    d = {"concurrency": c, "requests_planned": len(recs), "requests_sent": len(sent), "ok": len(ok), "errors": [{"id": r["id"], "status": r["status"], "error": r.get("error")} for r in sent if r["status"] in ("error", "timeout")],
         "timeouts": sum(1 for r in sent if r["status"] == "timeout"), "peak_inflight_observed": peak, "wall_s": round(wall, 3),
         "throughput_req_per_s": round(len(ok) / wall, 3) if wall > 0 else None, "completion_tokens_total": ctok, "prompt_tokens_total": ptok,
         "completion_tokens_per_s": round(ctok / wall, 2) if wall > 0 else None, "prompt_tokens_per_s": round(ptok / wall, 1) if wall > 0 else None,
         "latency_s": _stats(lat), "p95": "not reported: 12 requests per level cannot support it", "finish_reasons": {k: sum(1 for r in ok if r["finish_reason"] == k) for k in {r["finish_reason"] for r in ok}},
         "latency_per_request": [{"id": r["id"], "latency_s": r["latency_s"], "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"), "start_offset_s": r.get("start_offset_s")} for r in ok]}
    if sampler:
        gs = sampler.gpu_samples[g0:]
        u = [s["util"] for s in gs if s.get("util") is not None]
        d["gpu"] = {"samples": len(gs), "util_mean": round(statistics.mean(u), 1) if u else None, "util_max": max(u) if u else None,
                    "mem_mib_max": max((s["mem_mib"] for s in gs if s.get("mem_mib") is not None), default=None), "temp_c_max": max((s["temp_c"] for s in gs if s.get("temp_c") is not None), default=None),
                    "power_w_max": max((s["power_w"] for s in gs if s.get("power_w") is not None), default=None), "note": "sampled once per second: a short level may have few samples"}
        ms = sampler.metric_samples[m0:]
        if ms or mb or ma:
            run = [max((v for k, v in m.items() if "num_requests_running" in k), default=None) for m in ms]
            wait = [max((v for k, v in m.items() if "num_requests_waiting" in k), default=None) for m in ms]
            d["server_queue"] = {"samples": len(ms), "running_max": max([x for x in run if x is not None], default=None), "waiting_max": max([x for x in wait if x is not None], default=None)}
            if mb and ma:
                hits = sum(v for k, v in ma.items() if "prefix_cache_hits" in k) - sum(v for k, v in mb.items() if "prefix_cache_hits" in k)
                qs = sum(v for k, v in ma.items() if "prefix_cache_queries" in k) - sum(v for k, v in mb.items() if "prefix_cache_queries" in k)
                d["prefix_cache"] = {"hit_tokens": hits, "queried_tokens": qs, "hit_fraction": round(hits / qs, 3) if qs else None}
    return d


def render_md(rep: Dict[str, Any]) -> str:
    L = ["# Qwen3-VL-8B text+frames reader: small exploratory concurrency test", "", "**Exploratory, 12 requests per level, shared GPU/service: NOT production throughput certification. No p95 is reported.**", "",
         "| concurrency | sent | ok | errors | timeouts | wall s | req/s | completion tok/s | prompt tok/s | latency min / median / mean / max (s) | GPU util mean/max % | server running/waiting max |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for l in rep["levels"]:
        s, g, q = l["latency_s"], l.get("gpu") or {}, l.get("server_queue") or {}
        L.append(f"| {l['concurrency']} | {l['requests_sent']}/{l['requests_planned']} | {l['ok']} | {len(l['errors'])} | {l['timeouts']} | {l['wall_s']} | {l['throughput_req_per_s']} | {l['completion_tokens_per_s']} | {l['prompt_tokens_per_s']} | "
                 f"{s['min']} / {s['median']} / {s['mean']} / {s['max']} | {g.get('util_mean', 'n/a')}/{g.get('util_max', 'n/a')} | {q.get('running_max', 'n/a')}/{q.get('waiting_max', 'n/a')} |")
    L += ["", f"HTTP POSTs to :8003: {rep['http_posts']} (status counts {rep['http_status_counts']}); one POST per request: {rep.get('one_post_per_request')}; /metrics GETs: {rep['metrics_gets']} ({rep.get('metrics_endpoint', 'n/a')}); requests sent {rep['requests_sent']}; wall {rep['wall_s']} s.",
          f"Stop reasons: {rep['stop_reasons'] or 'none (all levels completed)'}", "", "Caveats:"] + [f"- {c}" for c in rep["caveats"]]
    for l in rep["levels"]:
        if l["errors"]:
            L += ["", f"Errors at concurrency {l['concurrency']}: {l['errors']}"]
        if l.get("prefix_cache"):
            L += ["", f"Prefix cache at concurrency {l['concurrency']}: {l['prefix_cache']}"]
    return "\n".join(L)


# ---------------------------------------------------------------- command line
def budget_text(requests_: List[Dict[str, Any]], levels, per_level: int, max_gets: int, nonce: bool, phash: str) -> str:
    use = requests_[:per_level]
    pt = sum((r["stage_c"]["prompt_tokens"] or 0) for r in use)
    ct = sum((r["stage_c"]["completion_tokens"] or 0) for r in use)
    imgs = sum(r["stage_c"]["images"] for r in use)
    return "\n".join([
        f"Plan hash: {phash}", f"Levels: {list(levels)}; {per_level} requests per level; total POSTs to {ENDPOINT}/v1/chat/completions: {len(levels) * per_level} (hard cap {len(levels) * per_level}, library retries off)",
        f"Other services: :8001 0, :8004 0, :8002 0. Optional read-only GET {ENDPOINT}/metrics: at most {max_gets} (0 = none).",
        f"Per level (the 12 recorded Stage C inputs, server-reported by that run): prompt tokens {pt}, completion tokens {ct} (up to {MAX_TOKENS} each), images {imgs}; x{len(levels)} levels",
        "One POST per logical request: no library retry and no resend on HTTP 500 (the provider's image-cache-drift resend is switched off for this test). A failed request is recorded as a failure and is not replaced or retried; the cap counts every POST attempted, successful or not.",
        f"Unique first line on each prompt (prefix-cache guard): {'yes' if nonce else 'no'}; request timeout {TIMEOUT_S:.0f} s; wall-clock budget {WALL_BUDGET_S:.0f} s",
        "Stopping conditions: HTTP cap reached; >= %d errors/timeouts in the run; %d failures in a row; %d timeouts; previous level had any error or a request slower than %.0f s (no escalation); "
        "GPU temperature > %.0f C or memory > %.0f%%; another process appears on the :8003 GPU; the server's waiting queue > %d (if /metrics is sampled); a file named STOP in the output folder; wall budget."
        % (STOP_ERRORS_TOTAL, STOP_CONSECUTIVE_FAILURES, STOP_TIMEOUTS, ESCALATE_ONLY_IF_PREVIOUS_MAX_LATENCY_S, GPU_TEMP_MAX_C, GPU_MEM_FRACTION_MAX * 100, SERVER_WAITING_MAX)])


def main(argv=None, provider=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["prepare", "plan", "run"])
    ap.add_argument("--set", type=Path)
    ap.add_argument("--vectors", type=Path)
    ap.add_argument("--report", type=Path, help="the Stage C mit_demo_report.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--per-level", type=int, default=PER_LEVEL)
    ap.add_argument("--no-nonce", action="store_true")
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--max-requests", type=int, default=0, help="the authorized number of POSTs to :8003 (must equal levels x per-level)")
    ap.add_argument("--max-metrics-gets", type=int, default=0, help="authorized read-only GETs of :8003/metrics (0 = none)")
    ap.add_argument("--plan-hash", default="", help="the plan hash the owner authorized")
    a = ap.parse_args(argv)
    levels = tuple(int(x) for x in a.levels.split(","))
    nonce = not a.no_nonce
    if a.command == "prepare":
        doc = prepare(a.set, a.vectors, a.report, a.out)
        print(f"wrote {a.out / 'requests.json'}: {len(doc['requests'])} inputs, replay identical to the Stage C record")
        return 0
    rpath = a.out / "requests.json"
    reqs = load_requests(rpath)
    ph = plan_hash(rpath, levels, a.per_level, nonce)
    print(budget_text(reqs, levels, a.per_level, a.max_metrics_gets, nonce, ph))
    pf = preflight()
    print("Pre-flight (local, read-only):", json.dumps({k: v for k, v in pf.items() if k != "gpu"}), "| GPU:", {k: pf["gpu"].get(k) for k in ("index", "memory_total_mib", "found")})
    if a.command == "plan":
        return 0 if pf["ok"] else 1
    total = len(levels) * a.per_level
    if not a.authorized_by.strip() or a.max_requests != total or a.plan_hash != ph:
        print(f"refused: --authorized-by NAME, --max-requests {total} and --plan-hash {ph} (the authorized plan) are required", file=sys.stderr)
        return 2
    if not pf["ok"]:
        print(f"refused: pre-flight failed: {pf.get('problems') or pf.get('reason')}", file=sys.stderr)
        return 3
    provider = provider or counted_provider(total)
    metrics_fn, gets_left, probe_gets, metrics_note = None, a.max_metrics_gets, 0, "not requested"
    if a.max_metrics_gets > 0:                                           # one read-only GET decides whether /metrics is supported; it counts against the authorized GETs
        probe_gets = 1
        gets_left = a.max_metrics_gets - 1
        if fetch_metrics() is not None:
            metrics_fn, metrics_note = fetch_metrics, "supported"
        else:
            metrics_note = "not supported or unreachable: no further GET was sent"
    rep = run_load(provider, reqs, levels, a.per_level, nonce, run_id=time.strftime("%H%M%S"), out=a.out, gpu=pf["gpu"], metrics_fn=metrics_fn, max_gets=gets_left)
    rep["metrics_gets"] += probe_gets
    rep["metrics_endpoint"] = metrics_note
    rep["authorized_by"], rep["plan_hash"] = a.authorized_by, ph
    (a.out / "concurrency_report.json").write_text(json.dumps(rep, indent=1, default=str))
    (a.out / "CONCURRENCY_REPORT.md").write_text(render_md(rep))
    names = ["concurrency_report.json", "CONCURRENCY_REPORT.md", "requests_log.jsonl", "outputs.jsonl"]
    (a.out / "FROZEN.sha256").write_text("".join(f"{hashlib.sha256((a.out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    for n in names + ["FROZEN.sha256"]:
        (a.out / n).chmod(0o444)
    print(render_md(rep))
    return 0 if rep["completed_all_levels"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
