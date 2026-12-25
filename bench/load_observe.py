"""Run a mixed load against a gateway and observe where requests wait.

While the load runs, once a second:
  - the gateway process: CPU use (100% = one core) and thread count;
  - each vLLM server: requests running, requests waiting (and how many wait
    for lack of KV-cache room), KV-cache use, preemptions, prompt tokens;
  - MiniCPM-o: busy, requests waiting.
Afterwards, per kind of request: total time, time waiting for an admission
slot, and the controller's stage times.

Usage (from the core_system folder):
    python -m bench.load_observe --gateway http://127.0.0.1:8170 --clients 16 --requests 108
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.dev_bench import RESULTS_DIR, build_request, load_cases  # noqa: E402

DEFAULT_MIX = (
    ("NFCorpus", 8), ("ViDoRe", 6), ("DocVQA", 6), ("ChartQA", 6), ("Clotho", 6),
    ("Common Voice", 6), ("FinQA", 6), ("COCO", 6), ("MSR-VTT", 4),
)
STAGES = ("queue_wait_ms", "routing_ms", "asr_ms", "retrieval_total_ms", "reranking_ms", "generation_ms")
VLLM = {"embedding": "http://127.0.0.1:8001", "reranker": "http://127.0.0.1:8002", "reasoner": "http://127.0.0.1:8003"}
METRIC = re.compile(r'^(vllm:[a-z_]+)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)$')


def _get(url: str, timeout: float = 2.0) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except Exception:
        return None


def vllm_sample(base: str) -> Dict[str, float]:
    text = _get(f"{base}/metrics") or ""
    out: Dict[str, float] = {}
    for line in text.splitlines():
        m = METRIC.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        if name == "vllm:num_requests_waiting_by_reason" and 'reason="capacity"' in labels:
            out["waiting_capacity"] = value
        elif name in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
                      "vllm:num_preemptions_total", "vllm:prompt_tokens_total"):
            out[name.split(":", 1)[1]] = value
    return out


def process_cpu_seconds(pid: int) -> Optional[float]:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return None


def thread_count(pid: int) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def gateway_pid(port: int) -> Optional[int]:
    path = ROOT / "runtime" / f"gateway_{port}.pid"
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class Sampler(threading.Thread):
    def __init__(self, pid: Optional[int], minicpm: List[str], interval: float = 1.0):
        super().__init__(daemon=True)
        self.pid, self.minicpm, self.interval = pid, minicpm, interval
        self.samples: List[Dict[str, Any]] = []
        self.stop_event = threading.Event()

    def run(self) -> None:
        last_cpu = process_cpu_seconds(self.pid) if self.pid else None
        last_t = time.time()
        while not self.stop_event.wait(self.interval):
            now = time.time()
            row: Dict[str, Any] = {"t": now}
            if self.pid:
                cpu = process_cpu_seconds(self.pid)
                if cpu is not None and last_cpu is not None:
                    row["gateway_cpu_pct"] = 100.0 * (cpu - last_cpu) / max(1e-6, now - last_t)
                last_cpu, last_t = cpu, now
                row["gateway_threads"] = thread_count(self.pid)
            for name, base in VLLM.items():
                row[name] = vllm_sample(base)
            mc = []
            for url in self.minicpm:
                body = _get(f"{url}/health")
                try:
                    data = json.loads(body) if body else {}
                except ValueError:
                    data = {}
                mc.append({"busy": bool(data.get("busy")), "waiting": int(data.get("waiting_requests") or 0)})
            row["minicpm"] = mc
            self.samples.append(row)


def run_load(gateway: str, clients: int, n: int, mix) -> List[Dict[str, Any]]:
    pool = []
    for dataset, k in mix:
        pool += [(dataset, build_request(c, "production")) for c in load_cases((dataset,), 0)[100:100 + k]]
    jobs = [pool[i % len(pool)] for i in range(n)]

    def one(job):
        dataset, body = job
        started = time.time()
        tries = 0
        while True:
            tries += 1
            req = urllib.request.Request(f"{gateway}/v1/search", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data = json.loads(resp.read())
                    code = resp.status
            except urllib.error.HTTPError as exc:
                code, data = exc.code, {}
                if code == 429 and tries < 200:
                    time.sleep(float(exc.headers.get("Retry-After", "1")))
                    continue
            timings = dict(data.get("timings_ms") or {})
            return {"dataset": dataset, "code": code, "seconds": time.time() - started, "tries": tries,
                    "status": data.get("status"), "timings": timings}

    with ThreadPoolExecutor(clients) as ex:
        return list(ex.map(one, jobs))


def summarise(rows: List[Dict[str, Any]], samples: List[Dict[str, Any]], wall: float) -> Dict[str, Any]:
    report: Dict[str, Any] = {"requests": len(rows), "wall_s": round(wall, 1), "req_per_s": round(len(rows) / wall, 2),
                              "codes": dict(collections.Counter(r["code"] for r in rows)),
                              "retried_429": sum(r["tries"] - 1 for r in rows)}
    per = collections.defaultdict(list)
    for r in rows:
        per[r["dataset"]].append(r)
    report["per_dataset"] = {}
    for dataset, rs in per.items():
        entry = {"n": len(rs), "total_s": round(statistics.fmean(r["seconds"] for r in rs), 2)}
        for stage in STAGES:
            entry[stage.replace("_ms", "_s")] = round(statistics.fmean(float(r["timings"].get(stage) or 0) for r in rs) / 1000, 2)
        report["per_dataset"][dataset] = entry

    def agg(values):
        values = [v for v in values if v is not None]
        return {"mean": round(statistics.fmean(values), 2), "max": round(max(values), 2)} if values else None

    report["gateway"] = {"cpu_pct": agg([s.get("gateway_cpu_pct") for s in samples]),
                         "threads": agg([s.get("gateway_threads") for s in samples])}
    report["vllm"] = {}
    for name in VLLM:
        series = [s[name] for s in samples if s.get(name)]
        if not series:
            continue
        tokens = [s.get("prompt_tokens_total") for s in series if s.get("prompt_tokens_total") is not None]
        report["vllm"][name] = {
            "running": agg([s.get("num_requests_running") for s in series]),
            "waiting": agg([s.get("num_requests_waiting") for s in series]),
            "waiting_for_cache_room": agg([s.get("waiting_capacity") for s in series]),
            "kv_cache_usage": agg([s.get("kv_cache_usage_perc") for s in series]),
            "preemptions": (series[-1].get("num_preemptions_total", 0) - series[0].get("num_preemptions_total", 0)),
            "prompt_tokens_per_s": round((tokens[-1] - tokens[0]) / max(1.0, wall), 0) if len(tokens) > 1 else None,
        }
    mc = [s["minicpm"] for s in samples if s.get("minicpm")]
    if mc:
        report["minicpm"] = {
            "busy_share": round(statistics.fmean(sum(i["busy"] for i in row) / len(row) for row in mc), 2),
            "waiting": agg([sum(i["waiting"] for i in row) for row in mc]),
        }
    return report


def print_report(rep: Dict[str, Any]) -> None:
    print(f"{rep['requests']} requests in {rep['wall_s']} s = {rep['req_per_s']} req/s; codes {rep['codes']}; 429 retries {rep['retried_429']}")
    head = "total   queue  routing    asr  retriev rerank  generat"
    print(f"{'dataset':13s} {head}")
    for dataset, e in rep["per_dataset"].items():
        print(f"{dataset:13s} {e['total_s']:5.2f}  " + "  ".join(f"{e[s.replace('_ms', '_s')]:5.2f}" for s in STAGES))
    g = rep["gateway"]
    print(f"gateway CPU % (100 = one core): {g['cpu_pct']}  threads: {g['threads']}")
    for name, v in rep["vllm"].items():
        print(f"{name:9s} running {v['running']} waiting {v['waiting']} (for cache room {v['waiting_for_cache_room']}) "
              f"kv-cache {v['kv_cache_usage']} preemptions {v['preemptions']} prompt tokens/s {v['prompt_tokens_per_s']}")
    if "minicpm" in rep:
        print(f"minicpm   busy {rep['minicpm']['busy_share'] * 100:.0f}% of samples, waiting {rep['minicpm']['waiting']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--requests", type=int, default=108)
    parser.add_argument("--mix", default="", help='JSON list of [dataset, count], e.g. [["ViDoRe", 10], ["NFCorpus", 10]]')
    parser.add_argument("--minicpm", default=os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004"))
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    mix = [tuple(x) for x in json.loads(args.mix)] if args.mix else DEFAULT_MIX
    port = int(args.gateway.rsplit(":", 1)[1].split("/")[0])
    sampler = Sampler(gateway_pid(port), [u.strip() for u in args.minicpm.split(",") if u.strip()])
    sampler.start()
    started = time.time()
    rows = run_load(args.gateway, args.clients, args.requests, mix)
    wall = time.time() - started
    sampler.stop_event.set()
    sampler.join(timeout=5)
    rep = summarise(rows, sampler.samples, wall)
    print_report(rep)
    if args.label:
        out = RESULTS_DIR / args.label
        out.mkdir(parents=True, exist_ok=True)
        (out / "load.json").write_text(json.dumps(rep, indent=1))
        print(f"-> {out / 'load.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
