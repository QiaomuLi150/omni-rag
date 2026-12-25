"""End-to-end integration run of the Omni-RAG MVP over HTTP: an isolated gateway (loopback, its own port) with the lecture route, behind bounded forwarding proxies, driven by a small fixed set of cases.

    python -m bench.e2e_smoke plan   --phase all                                  # offline: budgets, plan hash, local GPU pre-flight (nothing is sent)
    python -m bench.e2e_smoke rehearse --phase all --out DIR                        # PHASE 0: the whole stack against local FAKE model servers (no shared service, no GPU)
    python -m bench.e2e_smoke run --phase A --authorized-by NAME --plan-hash H --max-calls 8001=6,8003=6,8004=0 --out DIR    # LIVE: needs the owner's authorization of the exact plan

Stack per phase: fake or real upstreams <- proxies (hard per-service caps, call logs, fault injection) <- the isolated gateway (``api.main`` with ``MMR_LECTURE_ENABLED=1``, loopback, an outbound
guard that allows only the proxy ports, Qdrant and :8002 mapped to proxies with cap 0) <- this driver.  The lecture index is the real isolated local index built from the stored vectors; the shared
Qdrant is never contacted.  Phases: A Qwen text, B Qwen text+image, C MiniCPM-o native, D mixed (modest concurrency, with injected faults and invalid inputs).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from bench.e2e_proxy import Proxy  # noqa: E402

CORPUS = ROOT / "data/lectures/ocw_6006_s2020"
INPUTS = CORPUS / "_e2e_inputs"
LIVE_PORTS = {"embedding": 8001, "reranker": 8002, "reasoner": 8003, "minicpmo": 8004}
PROXY_PORTS = {"embedding": 18001, "reranker": 18002, "reasoner": 18003, "minicpmo": 18004, "qdrant": 16333}
GATEWAY_PORT = 8010
PY = sys.executable

# ------------------------------------------------------------------------------------------------- cases (fixed; none was used to tune anything)
Q = {
    "T1": "In the merge sort SRT BOT description in the notes, what are the subproblems S(i, j) and what is the base case?",
    "T2": "Which kind of recursive-call graph does the notes' table associate with divide and conquer, and which with dynamic programming?",
    "T3": "What does the lecture say makes it efficient to brute-force the question about a subproblem?",
    "T4": "Which sorting algorithms and graph algorithms are listed among the problems you already know how to solve?",
    "T5": "What does the lecturer say about the worst-case running time of quicksort?",
    "T6": "What does the lecture say about the Floyd-Warshall algorithm?",
    "I1": "What does this board show, and where in the lecture is it explained?",
    "I2": "What is shown in this picture, and does the lecture discuss it?",
    "I3": "What does the code on this board do first?",
    "M1": "Summarize what the speaker is explaining in this clip.",
    "M2": "What is the lecturer doing and saying in this clip?",
    "M3": "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?",
    "F1": "What did the lecturer say while the words 'Big Idea: Memoization' were on the board, in brief? [fault-test-F1]",
    "F2": "What does the lecture say makes it efficient to brute-force the question about a subproblem? [fault-test-F2]",
}
PHASES = {"A": ["T1", "T2", "T3", "T4", "T5", "T6"], "B": ["I1", "I2", "I3"], "C": ["M1", "M2", "M3"],
          "D": ["T1", "T2", "M1", "I1", "T4", "I3", "T5", "M3", "F1", "F2", "X1", "X2", "X3"]}
# hard caps per phase: POST (and GET where a service is probed) per service; :8002 and Qdrant are always 0.  (planned / cap are the same numbers the owner authorizes)
CAPS = {"A": {"embedding": {"POST": 6}, "reasoner": {"POST": 6}, "minicpmo": {}},
        "B": {"embedding": {"POST": 2}, "reasoner": {"POST": 3}, "minicpmo": {}},
        "C": {"embedding": {"POST": 1}, "reasoner": {"POST": 2}, "minicpmo": {"POST": 8}},            # M1 1 + M2 5 (4 speech segments recognised, then the video) + M3 1 = 7, cap 8
        "D": {"embedding": {"POST": 8}, "reasoner": {"POST": 11}, "minicpmo": {"POST": 4}}}           # M1 1 + M3 1 + F1 1 (injected) = 3, cap 4 (the 30 s video is not in the mixed phase: it costs 5 requests)
CONCURRENCY = {"A": 1, "B": 1, "C": 1, "D": 4}
WALL_BUDGET_S = 20 * 60
STOP_ERRORS, STOP_TIMEOUTS = 3, 2


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def request_for(case: str) -> Dict[str, Any]:
    """The HTTP request of one case: (method, path, json body)."""
    f = INPUTS
    if case in ("T1", "T2", "T3", "T4", "T5", "T6", "M3", "F1", "F2"):
        return {"path": "/v1/lecture/ask", "json": {"query": Q[case]}}
    if case == "I1":
        return {"path": "/v1/lecture/ask", "json": {"query": Q[case], "image": data_uri(f / "board_frame_phone.jpg", "image/jpeg")}}
    if case == "I2":
        return {"path": "/v1/lecture/ask", "json": {"query": Q[case], "image": data_uri(f / "original_diagram.png", "image/png")}}
    if case == "I3":
        return {"path": "/v1/search", "json": {"query": Q[case], "image": data_uri(f / "board_frame_phone.jpg", "image/jpeg")}}
    if case == "M1":
        return {"path": "/v1/search", "json": {"query": Q[case], "audio": str(f / "l15_audio_880_900.wav")}}
    if case == "M2":
        return {"path": "/v1/search", "json": {"query": Q[case], "video": str(f / "l15_video_946_976.mp4")}}
    if case == "X1":
        return {"path": "/v1/lecture/ask", "json": {"query": "   "}}
    if case == "X2":
        return {"path": "/v1/lecture/ask", "json": {"query": "What is on this image?", "image": "/etc/hostname"}}
    if case == "X3":
        return {"path": "/v1/search", "json": {"query": "What is said here?", "audio": "/etc/hostname"}}
    raise KeyError(case)


def expected_calls(case: str) -> Dict[str, Any]:
    """Planned model calls per service for a case (POSTs); the cap table is the sum of these plus fallback slack."""
    return {"T1": (1, 1, 0), "T2": (1, 1, 0), "T3": (1, 1, 0), "T4": (1, 1, 0), "T5": (1, 1, 0), "T6": (1, 1, 0), "I1": (1, 1, 0), "I2": (1, 1, 0), "I3": (0, 1, 0), "M1": (0, 0, 1), "M2": (0, 0, 5),
            "M3": (1, 1, 1), "F1": (1, 2, 1), "F2": (1, 1, 0), "X1": (0, 0, 0), "X2": (0, 0, 0), "X3": (0, 0, 0)}[case]


CODE_FILES = ["api/routes/lecture.py", "api/main.py", "api/outbound_guard.py", "src/lectures/http_service.py", "src/lectures/mvp.py", "src/lectures/avsync.py", "src/lectures/reader.py", "bench/e2e_proxy.py", "bench/e2e_smoke.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def plan_hash(phases: List[str]) -> str:
    h = hashlib.sha256(code_hash().encode())                                    # the authorization names the exact code as well as the inputs and caps
    fx = INPUTS / "fixtures.json"
    h.update(fx.read_bytes() if fx.exists() else b"no-fixtures")
    aw = CORPUS / "approved_av_windows.json"
    h.update(aw.read_bytes() if aw.exists() else b"no-windows")
    h.update(json.dumps({"q": Q, "phases": {p: PHASES[p] for p in phases}, "caps": {p: CAPS[p] for p in phases}, "conc": CONCURRENCY, "wall": WALL_BUDGET_S, "stop": [STOP_ERRORS, STOP_TIMEOUTS],
                         "proxy_ports": PROXY_PORTS, "gateway_port": GATEWAY_PORT}, sort_keys=True).encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------- GPU watch (live only; local nvidia-smi, read-only)
def _run(cmd: List[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=8).stdout
    except Exception:
        return ""


def service_gpus() -> Dict[str, Dict[str, Any]]:
    """The GPU of each service (by the service's own process tree), and which other processes are on those GPUs.  Read-only."""
    ps = [l.split(None, 2) for l in _run(["ps", "-eo", "pid,ppid,args"]).splitlines()[1:] if l.strip()]
    kids: Dict[int, List[int]] = {}
    for p in ps:
        if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
            kids.setdefault(int(p[1]), []).append(int(p[0]))

    def tree(match) -> set:
        roots = [int(p[0]) for p in ps if len(p) == 3 and match(p[2])]
        t, todo = set(roots), list(roots)
        while todo:
            for k in kids.get(todo.pop(), []):
                if k not in t:
                    t.add(k)
                    todo.append(k)
        return t

    trees = {"embedding": tree(lambda a: "vllm serve" in a and "--port 8001" in a), "reranker": tree(lambda a: "vllm serve" in a and "--port 8002" in a),
             "reasoner": tree(lambda a: "vllm serve" in a and "--port 8003" in a), "minicpmo": tree(lambda a: "deploy/minicpmo45/server.py" in a)}
    gpus = {}
    for l in _run(["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in l.split(",")]
        if len(f) == 3:
            gpus[f[1]] = {"index": int(f[0]), "total": float(f[2])}
    apps = []
    for l in _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in l.split(",")]
        if len(f) == 3 and f[1].isdigit():
            apps.append((f[0], int(f[1])))
    ours = set().union(*trees.values())
    out: Dict[str, Dict[str, Any]] = {}
    for name, t in trees.items():
        u = {a[0] for a in apps if a[1] in t}
        if len(u) == 1:
            uid = next(iter(u))
            out[name] = {"index": gpus[uid]["index"], "uuid": uid, "total_mib": gpus[uid]["total"], "other": sorted(a[1] for a in apps if a[0] == uid and a[1] not in ours)}
        else:
            out[name] = {"index": None, "problem": f"expected one GPU for {name}, found {len(u)}"}
    return out


def gpu_sample(idx: int) -> Dict[str, Optional[float]]:
    f = [x.strip() for x in _run(["nvidia-smi", "-i", str(idx), "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]).strip().split(",")]
    num = lambda s: float(s) if re.fullmatch(r"[0-9.]+", s or "") else None
    return {"util": num(f[0]), "mem_mib": num(f[1]), "temp_c": num(f[2]), "power_w": num(f[3])} if len(f) == 4 else {}


def preflight(gpus: Dict[str, Dict[str, Any]], allow_shared: bool = False) -> Dict[str, Any]:
    """``allow_shared`` (owner's explicit choice, off by default): other users' processes on a service GPU are recorded but are not a problem; utilization, memory and temperature guards still apply."""
    problems = []
    for name, g in gpus.items():
        if g.get("index") is None:
            problems.append(g.get("problem"))
            continue
        s = [gpu_sample(g["index"]) for _ in range(3)]
        if g.get("other") and not allow_shared:
            problems.append(f"{name}: other processes on GPU {g['index']}: {g['other']}")
        if any((x.get("util") or 0) > 30 for x in s) or any((x.get("mem_mib") or 0) > 0.95 * g["total_mib"] for x in s) or any((x.get("temp_c") or 0) > 85 for x in s):
            problems.append(f"{name}: GPU {g['index']} busy, full or hot: {s[-1]}")
        time.sleep(0.5)
    return {"ok": not problems, "problems": problems, "gpus": {k: {kk: vv for kk, vv in v.items() if kk != "uuid"} for k, v in gpus.items()}}


class Watch(threading.Thread):
    """1 Hz GPU samples for the services' GPUs; raises ``abort`` on another process, temperature > 85 C or memory > 95 %."""

    def __init__(self, gpus, abort: threading.Event, reasons: List[str], allow_shared: bool = False):
        super().__init__(daemon=True)
        self.gpus, self.abort, self.reasons, self.stop_flag, self.allow_shared = gpus, abort, reasons, threading.Event(), allow_shared
        self.others: Dict[str, set] = {k: set(v.get("other") or []) for k, v in gpus.items()}          # other users' pids seen on each service GPU (reported)
        self.samples: Dict[str, List[Dict[str, Any]]] = {k: [] for k in gpus}

    def run(self):
        while not self.stop_flag.is_set():
            cur = service_gpus()
            for name, g in self.gpus.items():
                if g.get("index") is None:
                    continue
                s = gpu_sample(g["index"])
                self.samples[name].append(s)
                self.others[name] |= set(cur.get(name, {}).get("other") or [])
                if cur.get(name, {}).get("other") and not self.allow_shared:
                    self._trip(f"another process appeared on the {name} GPU: {cur[name]['other']}")
                if (s.get("temp_c") or 0) > 85 or (s.get("mem_mib") or 0) > 0.95 * g["total_mib"]:
                    self._trip(f"{name} GPU temperature or memory above the guard: {s}")
            self.stop_flag.wait(1.0)

    def _trip(self, why: str):
        if why not in self.reasons:
            self.reasons.append(why)
        self.abort.set()

    def summary(self) -> Dict[str, Any]:
        out = {}
        for name, xs in self.samples.items():
            g = lambda k: [x[k] for x in xs if x.get(k) is not None]
            out[name] = {"gpu_index": self.gpus[name].get("index"), "samples": len(xs), "util_mean": round(sum(g("util")) / len(g("util")), 1) if g("util") else None, "util_max": max(g("util"), default=None),
                         "mem_mib_max": max(g("mem_mib"), default=None), "temp_c_max": max(g("temp_c"), default=None), "power_w_max": max(g("power_w"), default=None), "other_pids_seen": sorted(self.others.get(name, ())), "shared_gpu_allowed": self.allow_shared}
        return out


# ------------------------------------------------------------------------------------------------- the stack
class Stack:
    def __init__(self, phase: str, out: Path, rehearsal: bool, gateway_port: int, extra_env: Optional[Dict[str, str]] = None, upstream_ports: Optional[Dict[str, int]] = None,
                 caps: Optional[Dict[str, Dict[str, int]]] = None):
        self.phase, self.out, self.rehearsal, self.gw_port = phase, out, rehearsal, gateway_port
        self.extra_env = extra_env or {}
        caps = caps or CAPS[phase]
        up = upstream_ports or LIVE_PORTS
        self.proxies: Dict[str, Proxy] = {
            "embedding": Proxy("embedding", PROXY_PORTS["embedding"] if not rehearsal else 0, ("127.0.0.1", up["embedding"]), caps["embedding"]),
            "reasoner": Proxy("reasoner", PROXY_PORTS["reasoner"] if not rehearsal else 0, ("127.0.0.1", up["reasoner"]), caps["reasoner"]),
            "minicpmo": Proxy("minicpmo", PROXY_PORTS["minicpmo"] if not rehearsal else 0, ("127.0.0.1", up["minicpmo"]), caps["minicpmo"]),
            "reranker": Proxy("reranker", PROXY_PORTS["reranker"] if not rehearsal else 0, None, {}),               # not budgeted: cap 0, nothing forwarded
            "qdrant": Proxy("qdrant", PROXY_PORTS["qdrant"] if not rehearsal else 0, None, {"GET": 4},                  # the shared Qdrant is never contacted: only the client's constructor-time
                            local={("GET", "/"): (200, {"title": "qdrant - vector search engine", "version": "1.9.0"})})}       # version probe is answered here, from a fixed document
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = out / f"gateway_{phase}.log"

    def start(self) -> None:
        for p in self.proxies.values():
            p.start()
        env = dict(os.environ)
        env.update({"API_HOST": "127.0.0.1", "API_PORT": str(self.gw_port), "MMR_LECTURE_ENABLED": "1", "MMR_LECTURE_ROOT": str(CORPUS), "MMR_MEDIA_ROOTS": str(CORPUS), "MMR_LECTURE_AUDIT_DIR": str(self.out / "audit"),
                    "EMBEDDING_SERVICE_URL": f"http://127.0.0.1:{self.proxies['embedding'].port}", "GENERATION_SERVICE_URL": f"http://127.0.0.1:{self.proxies['reasoner'].port}",
                    "RERANKER_SERVICE_URL": f"http://127.0.0.1:{self.proxies['reranker'].port}", "MMR_MINICPMO_BASE_URL": f"http://127.0.0.1:{self.proxies['minicpmo'].port}",
                    "MMR_LECTURE_AV_ENDPOINT": f"http://127.0.0.1:{self.proxies['minicpmo'].port}", "QDRANT_URL": f"http://127.0.0.1:{self.proxies['qdrant'].port}", "MMR_ASR_BACKEND": "minicpm",
                    "MMR_OUTBOUND_ALLOW_PORTS": ",".join(str(p.port) for p in self.proxies.values()), "MMR_RUNTIME_ENV": str(self.out / "e2e_isolated.env")})
        env["MMR_LECTURE_WARM_AUDIO"] = "background" if self.phase in ("C", "D") else "0"   # only the phases that use native audio-video decode the lecture audio, in the background
        env.update(self.extra_env)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "e2e_isolated.env").write_text("# isolated test gateway: no settings from the live runtime.env\n")
        self.logf = open(self.log_path, "w")
        self.proc = subprocess.Popen([PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(self.gw_port), "--log-level", "info"], cwd=str(ROOT), env=env, stdout=self.logf, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 180:
            txt = self.log_path.read_text()
            if "Lecture service ready" in txt:
                return
            if "Lecture service NOT available" in txt or self.proc.poll() is not None:
                raise RuntimeError("the isolated gateway did not start its lecture service:\n" + txt[-1500:])
            time.sleep(0.5)
        raise RuntimeError("the isolated gateway did not become ready in 180 s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for p in self.proxies.values():
            p.stop()

    def attempts(self) -> Dict[str, Dict[str, int]]:
        return {n: dict(p.attempts) for n, p in self.proxies.items()}

    def arm_faults(self) -> None:
        self.proxies["minicpmo"].inject(1, 503, method="POST", body_contains=b"fault-test-F1")
        self.proxies["reasoner"].inject(1, 503, method="POST", body_contains=b"fault-test-F2")


def send(base: str, case: str) -> Dict[str, Any]:
    spec = request_for(case)
    t0 = time.perf_counter()
    rec: Dict[str, Any] = {"case": case, "endpoint": spec["path"]}
    try:
        r = requests.post(base + spec["path"], json=spec["json"], timeout=75)
        rec["http_status"] = r.status_code
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text[:300]}
        rec["body"] = body
    except Exception as exc:
        rec.update(http_status=None, error=f"{type(exc).__name__}: {exc}"[:200], body={})
    rec["client_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return rec


def summarize_request(rec: Dict[str, Any]) -> Dict[str, Any]:
    b = rec["body"]
    out = {"case": rec["case"], "endpoint": rec["endpoint"], "http_status": rec["http_status"], "client_ms": rec["client_ms"]}
    if rec["endpoint"] == "/v1/lecture/ask" and rec["http_status"] == 200:
        out.update(status=b["status"], outcome=b["outcome"], route=b["route"], answer=b["answer"], timings_ms=b["timings_ms"], calls_by_service=b["calls_by_service"], calls=b["calls"],
                   citations=[{k: c.get(k) for k in ("moment_id", "time", "section", "page", "delivered", "via_time_tag", "av_delivered_segments")} for c in b["citations"]],
                   invalid_citations=b["invalid_citations"], uncited_sentences=len(b["uncited_sentences"]), fallbacks=b["fallbacks"], failures=b["failures"], modalities=b["modalities"],
                   evidence={"moments": [m["moment_id"] for m in b["evidence"]["moments"]], "frames_sent": [f["unit_id"] for f in b["evidence"]["frames_sent"]], "user_image": b["evidence"]["user_image"]},
                   av=None if not b["av"] else {"segments": b["av"]["clip"]["segments"], "anchors": b["av"]["clip"].get("anchors"), "citation_resolution": b["av"].get("citation_resolution")},
                   exclusion_check=b["exclusion_check"], temp_files=b["temp_files"], audio_init=b.get("audio_init"))
    elif rec["endpoint"] == "/v1/search" and rec["http_status"] == 200:
        out.update(status=b.get("status"), outcome=b.get("outcome"), route=b.get("route"), answer=b.get("answer"), timings_ms=b.get("timings_ms"), citations=[c.get("evidence_id") or c.get("id") for c in b.get("citations", [])],
                   primary_failure_reason=b.get("primary_failure_reason"), usage=b.get("usage"), telemetry_route_reason=(b.get("telemetry") or {}).get("route_reason"))
    else:
        out.update(error_code=b.get("error_code"), message=b.get("message"), details=b.get("details"), error=rec.get("error"))
    return out


def verify_fixtures() -> Dict[str, Any]:
    """Before any request: every fixture is byte-identical to the one that was checked offline (SHA-256), and each clip's recorded interval still lies inside an approved window and clear of the protected
    audience interval.  A mismatch refuses the run: nothing prohibited can be sent as an attachment."""
    from bench.e2e_prepare_inputs import APPROVED_AV_WINDOWS, LECTURE, PROTECTED

    fx = json.loads((INPUTS / "fixtures.json").read_text())
    bad = []
    for name, info in fx["files"].items():
        f = INPUTS / name
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != info["sha256"]:
            bad.append(f"{name}: missing or changed since it was checked")
        if info.get("interval_s"):
            a, b = info["interval_s"]
            if not any(w0 <= a and b <= w1 for w0, w1 in APPROVED_AV_WINDOWS[LECTURE]) or not (b <= PROTECTED[0] or a >= PROTECTED[1]):
                bad.append(f"{name}: interval {a}-{b} s is not inside an approved window and clear of the protected interval")
    aw = CORPUS / "approved_av_windows.json"
    if not aw.exists() or hashlib.sha256(aw.read_bytes()).hexdigest() != fx["approved_av_windows_file"]["sha256"]:
        bad.append("approved_av_windows.json missing or changed")
    if bad:
        raise SystemExit("refused before any request: " + "; ".join(bad))
    return {"fixtures_checked": len(fx["files"])}


def run_phase(phase: str, out: Path, rehearsal: bool, gateway_port: int, upstream_ports=None, extra_env=None, gpus=None, metrics_gets: int = 0, allow_shared: bool = False) -> Dict[str, Any]:
    verify_fixtures()
    stack = Stack(phase, out, rehearsal, gateway_port, extra_env, upstream_ports)
    abort, reasons = threading.Event(), []
    watch = Watch(gpus, abort, reasons, allow_shared) if gpus else None
    results: List[Dict[str, Any]] = []
    t_phase = time.perf_counter()
    stack.start()
    base = f"http://127.0.0.1:{gateway_port}"
    try:
        if watch:
            watch.start()
        if phase == "D":
            stack.arm_faults()
        cases = PHASES[phase]
        errors = {"n": 0, "timeouts": 0}
        lock = threading.Lock()
        per_request_calls: Dict[str, Dict[str, Any]] = {}

        def one(case: str):
            if abort.is_set() or any(p.breach.is_set() for p in stack.proxies.values()) or (out / "STOP").exists() or time.perf_counter() - t_phase > WALL_BUDGET_S:
                return None
            before = stack.attempts()
            rec = send(base, case)
            after = stack.attempts()
            s = summarize_request(rec)
            if CONCURRENCY[phase] == 1:                                           # sequential: the proxies' delta is exactly this request's outbound calls
                s["proxy_calls"] = {n: {m: after[n].get(m, 0) - before[n].get(m, 0) for m in after[n]} for n in after if after[n] != before[n]}
            expected_5xx = {"F2": 503}                                                 # the one request whose 5xx is the injected, expected outcome (the reader fails and nothing recovers it)
            bad = s["http_status"] is None or (s["http_status"] >= 500 and s["http_status"] != expected_5xx.get(case))
            with lock:
                if s["http_status"] is None or s["http_status"] == 504:
                    errors["timeouts"] += 1
                if bad:
                    errors["n"] += 1
                if errors["n"] >= STOP_ERRORS or errors["timeouts"] >= STOP_TIMEOUTS:
                    reasons.append(f"stopped: {errors['n']} unexplained errors, {errors['timeouts']} timeouts")
                    abort.set()
            return s

        if CONCURRENCY[phase] > 1:
            order = list(cases)
            random.Random(7).shuffle(order)
            with ThreadPoolExecutor(max_workers=CONCURRENCY[phase]) as ex:
                results = [r for r in ex.map(one, order) if r is not None]
        else:
            for c in cases:
                r = one(c)
                if r is None:
                    break
                results.append(r)
    finally:
        if watch:
            watch.stop_flag.set()
            watch.join(timeout=5)
        snap = {n: p.snapshot() for n, p in stack.proxies.items()}
        stack.stop()
    breaches = [n for n, p in snap.items() if p["refused_over_cap"]]
    if breaches:
        reasons.append(f"a proxy refused requests over its cap or to an unbudgeted service: {breaches}")
    rep = {"phase": phase, "rehearsal": rehearsal, "cases": PHASES[phase], "concurrency": CONCURRENCY[phase], "requests": results, "proxies": {n: {k: v for k, v in s.items() if k != "log"} for n, s in snap.items()},
           "proxy_logs": {n: s["log"] for n, s in snap.items()}, "gpu": watch.summary() if watch else None, "stop_reasons": reasons, "wall_s": round(time.perf_counter() - t_phase, 2),
           "clean": not reasons and len(results) == len(PHASES[phase])}
    return rep


def render_md(rep: Dict[str, Any]) -> str:
    L = [f"# End-to-end phase {rep['phase']} ({'REHEARSAL with fake model servers' if rep['rehearsal'] else 'LIVE'})", "",
         f"Concurrency {rep['concurrency']}; clean: {rep['clean']}; stop reasons: {rep['stop_reasons'] or 'none'}; wall {rep['wall_s']} s.", "",
         "| case | endpoint | HTTP | status / outcome | route | client ms | stages (ms) | calls |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["requests"]:
        st = r.get("timings_ms") or {}
        stages = ", ".join(f"{k} {v}" for k, v in st.items() if k in ("validate", "route", "embed", "retrieve", "assemble_pack", "infer", "model_call", "postprocess", "total")) if "embed" in st else json.dumps(st)[:80]
        calls = r.get("calls_by_service") or r.get("proxy_calls") or {}
        L.append(f"| {r['case']} | {r['endpoint']} | {r['http_status']} | {r.get('status')} / {r.get('outcome') or r.get('error_code')} | {(r.get('route') or {}).get('reader') if isinstance(r.get('route'), dict) else r.get('route')} | {r['client_ms']} | {stages} | "
                 f"{ {k: (v.get('calls') if isinstance(v, dict) and 'calls' in v else v) for k, v in calls.items()} } |")
    L += ["", "## Per-service requests at the proxies (attempts per HTTP method vs cap)", ""]
    for n, p in rep["proxies"].items():
        L.append(f"- **{n}** ({p['upstream'] or 'not budgeted'}): attempts {p['attempts']} of caps {p['caps']}; forwarded {p['forwarded']}, injected faults {p['injected_faults']}, answered locally {p['answered_locally']}, refused over cap {p['refused_over_cap']}, max in flight {p['max_inflight']}")
    if rep.get("gpu"):
        L += ["", "## GPU (1 Hz, local nvidia-smi)", ""] + [f"- {n}: {g}" for n, g in rep["gpu"].items()]
    L += ["", "Correctness is not assessed here: this validates integration, routing, isolation, failure handling and provenance. AV is the provisional, unvalidated policy."]
    return "\n".join(L)


def write_report(rep: Dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"E2E_{rep['phase']}.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / f"E2E_{rep['phase']}.md").write_text(render_md(rep))


def start_fakes(extra_delay: float = 0.0):
    from bench.e2e_stubs import LectureVectors, embedding_stub, minicpmo_stub, reasoner_stub

    lv = LectureVectors(CORPUS, CORPUS / "_e1")
    stubs = {"embedding": embedding_stub(lv, delay_s=extra_delay).start(), "reasoner": reasoner_stub(lv, delay_s=extra_delay).start(), "minicpmo": minicpmo_stub(delay_s=0.2 + extra_delay).start()}
    return stubs, {k: v.port for k, v in stubs.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plan", "rehearse", "run"])
    ap.add_argument("--phase", default="all")
    ap.add_argument("--out", type=Path, default=CORPUS / "_e2e")
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--plan-hash", default="")
    ap.add_argument("--max-calls", default="")
    ap.add_argument("--allow-shared-gpu", action="store_true", help="owner's explicit choice: other users' processes may share a service GPU (recorded); utilization, memory and temperature guards still apply")
    a = ap.parse_args(argv)
    phases = list("ABCD") if a.phase == "all" else [a.phase]
    ph = plan_hash(list("ABCD"))                                                   # one hash for the whole plan, whichever phase is run
    total = {s: sum(CAPS[p][s].get("POST", 0) for p in phases) for s in ("embedding", "reasoner", "minicpmo")}
    print(f"plan hash {ph} (code {code_hash()}); per-phase POST caps {{{', '.join(f'{p}: ' + str({s: CAPS[p][s].get('POST', 0) for s in CAPS[p]}) for p in phases)}}}; totals (:8001/:8003/:8004) {total['embedding']}/{total['reasoner']}/{total['minicpmo']}; :8002 and Qdrant 0")
    if a.command == "plan":
        gp = service_gpus()
        print("GPU pre-flight (local, read-only):", json.dumps(preflight(gp, a.allow_shared_gpu)))
        return 0
    if a.command == "rehearse":
        from api import outbound_guard

        stubs, ports = start_fakes()
        outbound_guard.install([s.port for s in stubs.values()] + [GATEWAY_PORT + 1000])          # this process may talk only to the fakes and the rehearsal gateway
        ok = True
        for p in phases:
            rep = run_phase(p, a.out, True, GATEWAY_PORT + 1000, ports)
            write_report(rep, a.out)
            print(f"phase {p}: clean={rep['clean']} requests={len(rep['requests'])} stop={rep['stop_reasons']}")
            ok &= rep["clean"]
        for s in stubs.values():
            s.stop()
        return 0 if ok else 1
    # live
    if not a.authorized_by.strip() or a.plan_hash != ph:
        print(f"refused: --authorized-by NAME and --plan-hash {ph} are required", file=sys.stderr)
        return 2
    want = {k: int(v) for k, v in (x.split("=") for x in a.max_calls.split(",") if x)} if a.max_calls else {}
    if want != {"8001": total["embedding"], "8003": total["reasoner"], "8004": total["minicpmo"]}:
        print(f"refused: --max-calls must be 8001={total['embedding']},8003={total['reasoner']},8004={total['minicpmo']} for this plan", file=sys.stderr)
        return 2
    gp = service_gpus()
    pf = preflight(gp, a.allow_shared_gpu)
    print("pre-flight:", json.dumps(pf))
    if not pf["ok"]:
        print("refused: GPU pre-flight failed", file=sys.stderr)
        return 3
    for p in phases:
        prev = a.out / f"E2E_{chr(ord(p) - 1)}.json"
        if p != "A" and not (prev.exists() and json.loads(prev.read_text()).get("clean")):
            print(f"refused: phase {chr(ord(p) - 1)} has no clean report", file=sys.stderr)
            return 4
        rep = run_phase(p, a.out, False, GATEWAY_PORT, None, None, gp, 0, a.allow_shared_gpu)
        rep["authorized_by"], rep["plan_hash"] = a.authorized_by, ph
        write_report(rep, a.out)
        print(render_md(rep))
        if not rep["clean"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
