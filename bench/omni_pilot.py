"""M2 Stage 0-1: five input-contract probes (no model call) and six real DEV requests through the experimental Omni API, behind hard-capped counting proxies.

    python -m bench.omni_pilot preflight [--out DIR]                                  # offline: the six cases, files, scopes, labels, media access, budget fit, bypass audit; nothing is started
    python -m bench.omni_pilot rehearse  [--out DIR]                                  # the whole harness with NO upstream (every proxy refuses everything): proves counting, capture and the outbound guard
    python -m bench.omni_pilot run --authorized-by NAME [--out DIR]                    # LIVE: the owner's M2 authorization; caps below are constants, not options

Stack: this driver -> the omni app (own process, loopback port ``APP_PORT``, API key required) -> five PROXIES (hard total caps, Qdrant read-only) -> the shared services.  The app's outbound guard allows only
the proxy ports, so a path that tried to reach a service directly would fail (PermissionError, logged), not bypass the counters; ``CUDA_VISIBLE_DEVICES`` is empty for the app, so nothing can load a model on a
GPU in-process; ``MMR_ASR_BACKEND=minicpm`` removes the Whisper fallback.  One attempt per case, concurrency 1, no retries, no code change between cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from bench import dev_bench as db  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402
from bench.e2e_proxy import Proxy  # noqa: E402

PY = sys.executable
CASE_ORDER = ("TXT-RET-NFC", "IMG-RET-VID", "TXT-QA-FIN", "IMG-QA-DOC", "AUD-ASR-CV", "VID-FUN-MSR")          # the two MiniCPM-o cases last
# HARD CEILINGS authorised for Stage 1 (total requests of any method through each proxy; Qdrant: reads only).  Constants on purpose.
CAPS = {"embedding": 12, "reranker": 8, "qdrant": 24, "reasoner": 6, "minicpmo": 8}
LIVE_PORTS = {"embedding": 8001, "reranker": 8002, "reasoner": 8003, "minicpmo": 8004, "qdrant": 6333}
PROXY_PORTS = {"embedding": 18001, "reranker": 18002, "reasoner": 18003, "minicpmo": 18004, "qdrant": 16333}
APP_PORT = 18010
SMOKE_KEY = {"qdrant_reads": "qdrant", "embedding_8001": "embedding", "reranker_8002": "reranker", "generation_8003": "reasoner", "minicpmo_8004": "minicpmo"}
QDRANT_READ_SUFFIXES = ("/points/search", "/points/query", "/points/scroll", "/points/count", "/points/recommend", "/points/search/batch", "/points/query/batch", "/points/retrieve", "/points/discover",
                        "/points/search/groups", "/points/query/groups")
DEADLINE_S = 100


# ------------------------------------------------------------------------------------------------- proxies
def summarize_request(body: bytes) -> Dict[str, Any]:
    """What a model call carried: sizes, the part types that reached the model (text / image / audio / video), and the prompt text.  Media bytes are never stored."""
    out: Dict[str, Any] = {"bytes": len(body)}
    try:
        j = json.loads(body)
    except ValueError:
        return {**out, "json": False}
    parts: Counter = Counter()
    texts: List[str] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if isinstance(o.get("type"), str):
                parts[o["type"]] += 1
            for k, v in o.items():
                if k in ("text", "prompt", "query", "question") and isinstance(v, str):
                    texts.append(v)
                elif k in ("image", "images", "image_b64", "image_path", "audio", "audio_b64", "audio_path", "video", "video_path", "frames", "image_url", "input_audio", "video_url") and v:
                    parts["field:" + k] += len(v) if isinstance(v, list) else 1
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(j)
    out.update(json=True, keys=sorted(j)[:20] if isinstance(j, dict) else None, part_types=dict(parts), prompt_text="\n---\n".join(texts)[:6000], model=j.get("model") if isinstance(j, dict) else None,
               max_tokens=(j.get("max_tokens") or j.get("max_new_tokens")) if isinstance(j, dict) else None)
    return out


def response_text(data: bytes) -> str:
    try:
        j = json.loads(data)
    except ValueError:
        return data[:2000].decode("utf-8", "replace")
    if isinstance(j, dict):
        ch = j.get("choices")
        if isinstance(ch, list) and ch:
            m = ch[0].get("message") or {}
            return str(m.get("content") if m.get("content") is not None else ch[0].get("text"))
        for k in ("text", "response", "output", "answer", "generated_text", "result"):
            if isinstance(j.get(k), str):
                return j[k]
    return json.dumps(j)[:2000]


class PilotProxy(Proxy):
    """``Proxy`` plus (1) one TOTAL cap over every method, reserved atomically before a request is forwarded, (2) optionally read-only (Qdrant: GET, and POST only to search/query/scroll/count/retrieve paths),
    (3) optionally an audit of what each forwarded model call carried and returned."""

    def __init__(self, name: str, listen_port: int, upstream: Optional[Tuple[str, int]], total_cap: int, read_only: bool = False, audit: bool = False, timeout: float = 120.0):
        super().__init__(name, listen_port, upstream, {m: total_cap for m in ("GET", "POST", "HEAD", "OPTIONS")}, timeout=timeout)
        self.total_cap, self.read_only, self.audit = int(total_cap), read_only, audit
        self.reserved = 0
        self.write_refused = 0
        self.audits: List[Dict[str, Any]] = []

    def _refuse(self, h, note: str, status: int = 503) -> None:
        n = int(h.headers.get("Content-Length") or 0)
        if n:
            h.rfile.read(n)
        with self.lock:
            self.refused += 1
            self.breach.set()
            self.log.append({"t": time.time(), "method": h.command.upper(), "path": h.path.split("?")[0], "outcome": "refused", "status": status, "note": note, "ms": 0.0, "inflight": self.inflight})
        self._reply(h, status, {"error": "proxy_refused", "service": self.name, "note": note}, b"")

    def _serve(self, h) -> None:
        method, path = h.command.upper(), h.path.split("?")[0]
        if self.read_only and (method not in ("GET", "POST", "HEAD") or (method == "POST" and not path.endswith(QDRANT_READ_SUFFIXES))):
            with self.lock:
                self.write_refused += 1
            self._refuse(h, f"{self.name} is read-only: {method} {path} refused", 403)
            return
        with self.lock:
            over = self.reserved >= self.total_cap
            if not over:
                self.reserved += 1
        if over:
            self._refuse(h, f"total cap {self.total_cap} reached")
            return
        super()._serve(h)

    def _forward(self, method, h, body):
        status, data, headers = super()._forward(method, h, body)
        if self.audit:
            self.audits.append({"t": time.time(), "method": method, "path": h.path.split("?")[0], "status": status, "request": summarize_request(body), "response_text": response_text(data)[:6000]})
        return status, data, headers

    def total_attempts(self) -> int:
        with self.lock:
            return sum(self.attempts.values())


def make_proxies(live: bool, caps: Optional[Dict[str, int]] = None) -> Dict[str, PilotProxy]:
    """A service whose cap is 0 gets no upstream at all: anything that reaches it is refused and never forwarded."""
    caps = caps or CAPS
    up = (lambda n: ("127.0.0.1", LIVE_PORTS[n]) if live and caps[n] > 0 else None)
    return {n: PilotProxy(n, PROXY_PORTS[n], up(n), caps[n], read_only=(n == "qdrant"), audit=(n in ("reasoner", "minicpmo"))) for n in caps}


# ------------------------------------------------------------------------------------------------- the six cases
def pilot_cases() -> List[Tuple[sm.Row, Dict[str, Any], Dict[str, Any]]]:
    rows = {r.id: r for r in sm.MATRIX}
    out = []
    for rid in CASE_ORDER:
        r = rows[rid]
        c = sm.select(r.dataset, r.offset, 1)[0]
        out.append((r, c, sm.build_request(r, c, "production")))
    return out


def media_roots_for(cases) -> List[Path]:
    """Least privilege: only the folders that hold the pilot's attachments."""
    return sorted({Path(req[k]).resolve().parent for _, _, req in cases for k in ("image", "audio", "video") if req.get(k)})


def preflight_cases() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    cases = pilot_cases()
    plan = json.loads((ROOT / "docs" / "sdd" / "omni" / "smoke_plan.json").read_text())
    planned = {r["id"]: r for r in plan["rows"]}
    reg = json.loads((ROOT / "config" / "corpus_registry.json").read_text())["scopes"]
    reservation = json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text())
    roots = media_roots_for(cases)
    corpus_ids = {x["corpus_id"] for x in json.loads((db.BENCH_DIR / "corpus_manifest.json").read_text())}
    ceil = {k: 0 for k in CAPS}
    detail_rows = []
    for r, c, req in cases:
        p = planned[r.id]
        add(f"{r.id}: case id is the plan's first case", c["case_id"] == p["case_ids"][0], c["case_id"])
        add(f"{r.id}: request equals the planned request (sha256)", sm.req_hash(req) == p["request_sha256"][0], sm.req_hash(req)[:16])
        add(f"{r.id}: label present", sm.scorable(c), f"ground_truth type {type(c['ground_truth']).__name__}")
        lk = sm.leak_check(c, req)
        add(f"{r.id}: no gold in the request", not lk["errors"], lk)
        add(f"{r.id}: not a reserved FINAL case", c["case_id"] not in reservation.get("reserved_case_ids", []) and c["original_source_id"] not in reservation.get("reserved_source_ids", []),
            "reservation manifest is empty: disjointness cannot be proven, only DEV files are read")
        asset = Path(c["source_asset_path"])
        if req.get("image") or req.get("audio") or req.get("video"):
            add(f"{r.id}: attached file exists, is inside the pilot media roots and matches its recorded sha256",
                asset.is_file() and sm.under(asset, roots) and sm.sha256_file(asset) == c["source_asset_hash"], {"file": asset.name, "bytes": asset.stat().st_size if asset.is_file() else None})
        else:
            add(f"{r.id}: no attachment (retrieval or supplied context)", True)
        scope = req.get("corpus_scope")
        if r.kind == "retrieval":
            e = reg.get(scope or "")
            add(f"{r.id}: scope {scope!r} is selectable, explicit-only", bool(e) and e["request_selectable"] and e["authorization_mode"] == "explicit_scope_only",
                {"collection": (e or {}).get("collection_name"), "modality": (e or {}).get("modality")})
        else:
            add(f"{r.id}: no corpus scope sent", scope is None)
        add(f"{r.id}: every gold / source id exists in corpus_manifest", all(i in corpus_ids for i in c["relevant_corpus_ids"]), c["relevant_corpus_ids"][:3])
        prof = sm.CEILINGS[r.profile]
        for k, v in prof.items():
            ceil[SMOKE_KEY[k]] += v
        detail_rows.append({"id": r.id, "case_id": c["case_id"], "query": req["query"][:140], "attach": [k for k in ("image", "audio", "video") if req.get(k)], "scope": scope, "retrieval_only": bool(req.get("retrieval_only"))})
    # MiniCPM-o: the video case also costs one ASR window per 28 s of its audio track; the planning ceiling already assumes 2.  Check the real duration.
    import cv2

    vid = next(c for r, c, req in cases if r.id == "VID-FUN-MSR")
    cap = cv2.VideoCapture(vid["source_asset_path"])
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    cap.release()
    windows = int(dur // 28) + 1
    add("video case: ASR windows + 1 video call fit the MiniCPM-o planning ceiling", windows + 1 <= sm.CEILINGS["video_functional"]["minicpmo_8004"], {"duration_s": round(dur, 1), "asr_windows": windows})
    for k, v in ceil.items():
        add(f"planned ceiling for {k} ({v}) fits the hard cap ({CAPS[k]})", v <= CAPS[k], {"planned": v, "cap": CAPS[k]})
    return {"cases": detail_rows, "checks": checks, "ok": all(c["ok"] for c in checks), "planned_ceilings": ceil, "caps": dict(CAPS), "media_roots": [str(x) for x in roots]}


def bypass_audit(env: Dict[str, str]) -> Dict[str, Any]:
    """Every service endpoint the app can use is redirected by an environment variable to a proxy; the outbound guard (same env) must refuse the real ports.  Tested in a scratch process."""
    code = r"""
import json, socket, os
from api.outbound_guard import install_from_env
print(json.dumps({"installed": sorted(install_from_env() or [])}))
res = {}
for port in (8000, 8001, 8002, 8003, 8004, 6333, 6334):
    s = None
    try:
        s = socket.socket(); s.settimeout(0.2); s.connect(("127.0.0.1", port)); res[port] = "CONNECTED"
    except PermissionError as e:
        res[port] = "refused by guard"
    except Exception as e:
        res[port] = "other:" + type(e).__name__
    finally:
        if s is not None:
            s.close()
print(json.dumps(res))
"""
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=60)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    res = json.loads(lines[1]) if len(lines) > 1 else {}
    installed = json.loads(lines[0])["installed"] if lines else []
    return {"allowed_ports": installed, "real_ports_refused": {k: v for k, v in res.items()}, "ok": installed == sorted(PROXY_PORTS.values()) and bool(res) and all(v == "refused by guard" for v in res.values()),
            "redirected_by_env": ["EMBEDDING_SERVICE_URL", "RERANKER_SERVICE_URL", "GENERATION_SERVICE_URL", "MMR_MINICPMO_BASE_URL", "QDRANT_URL"], "stderr": r.stderr[-300:]}


OVERRIDE_BLOCK = re.compile(r"MEDIA_ROOTS|_URL$|_KEY|SECRET|TOKEN|PORT|HOST|^MMR_OUTBOUND|^MMR_RUNTIME_ENV|CUDA|ENDPOINT")        # an experiment override may never set these
PARITY_BLOCK = re.compile(r"MEDIA_ROOTS|_URL$|_KEY|SECRET|TOKEN|PORT|HOST|^MMR_OUTBOUND|^MMR_RUNTIME_ENV|CUDA|^MMR_LECTURE_|^MMR_OMNI_|^MMR_CORPUS_|ENDPOINT")


def production_settings() -> Dict[str, str]:
    """The ACTIVE (uncommented) settings of ``config/runtime.env`` -- what the live :8000 gateway runs with -- minus anything about paths, endpoints, ports, keys or the outbound guard.  The isolated omni app reads
    its own empty ``isolated.env`` instead, so without these it runs the controller's CODE defaults (M3-C found that differ from production in ``MMR_RERANK_IMAGES``)."""
    from src.runtime_config import DEFAULT_PATH, parse_env_text

    vals = parse_env_text(DEFAULT_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in vals.items() if not PARITY_BLOCK.search(k)}


def app_env(key: str, roots: List[Path], out: Path, record_dir: Optional[Path] = None, production_parity: bool = True, overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment of an isolated omni app.  ``production_parity`` (default ON, M4) overlays the live gateway's retrieval/reranking settings; ``production_parity=False`` runs the controller's code defaults and
    is an explicit experiment.  ``overrides`` are explicit experiment settings applied last (never an endpoint, key, port or media root: those keys are refused).  What was applied, blocked and overridden is
    written to ``MMR_OMNI_CONFIG_RECORD`` (read back by ``src.omni.parity`` and reported by ``/v1/omni/capabilities``) and to ``out/config_record.json``."""
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    (out / "isolated.env").write_text("# isolated omni pilot app: nothing from the live runtime.env\n")
    env.update({"MMR_RUNTIME_ENV": str(out / "isolated.env"), "MMR_API_KEYS": key, "MMR_OMNI_REQUIRE_AUTH": "1", "MMR_LECTURE_ENABLED": "0",
                "EMBEDDING_SERVICE_URL": f"http://127.0.0.1:{PROXY_PORTS['embedding']}", "RERANKER_SERVICE_URL": f"http://127.0.0.1:{PROXY_PORTS['reranker']}",
                "GENERATION_SERVICE_URL": f"http://127.0.0.1:{PROXY_PORTS['reasoner']}", "MMR_MINICPMO_BASE_URL": f"http://127.0.0.1:{PROXY_PORTS['minicpmo']}", "QDRANT_URL": f"http://127.0.0.1:{PROXY_PORTS['qdrant']}",
                "MMR_OUTBOUND_ALLOW_PORTS": ",".join(str(p) for p in PROXY_PORTS.values()), "MMR_ASR_BACKEND": "minicpm", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "2", "REQUEST_DEADLINE_SECONDS": str(DEADLINE_S), "MMR_MEDIA_ROOTS": ":".join(str(r) for r in roots)})
    if record_dir is not None:
        env["MMR_OMNI_RECORD_DIR"] = str(record_dir)
    applied: Dict[str, str] = {}
    blocked: List[str] = []
    source = None
    if production_parity:                              # the live gateway's retrieval / reranking settings, never its endpoints or paths
        from src.runtime_config import DEFAULT_PATH, parse_env_text

        source = str(DEFAULT_PATH)
        every = parse_env_text(DEFAULT_PATH.read_text(encoding="utf-8"))
        blocked = sorted(k for k in every if PARITY_BLOCK.search(k))
        applied = {k: v for k, v in every.items() if not PARITY_BLOCK.search(k)}
        env.update(applied)
    refused = sorted(k for k in (overrides or {}) if OVERRIDE_BLOCK.search(k))
    if refused:
        raise ValueError(f"experiment overrides may not set endpoints, ports, keys, media roots or the outbound guard: {refused}")
    env.update(overrides or {})
    record = {"production_parity": bool(production_parity), "source": source, "applied": applied, "blocked_keys": blocked, "explicit_overrides": dict(overrides or {})}
    env["MMR_OMNI_CONFIG_RECORD"] = json.dumps(record, sort_keys=True)
    (out / "config_record.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    return env


def port_free(port: int) -> bool:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)          # a port in TIME_WAIT from a previous run is free; one that is LISTENING is not
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


# ------------------------------------------------------------------------------------------------- the run
class Pilot:
    def __init__(self, out: Path, live: bool, authorized_by: str, caps: Optional[Dict[str, int]] = None):
        self.out, self.live, self.authorized_by = out, live, authorized_by
        self.key = secrets.token_urlsafe(24)
        self.caps = caps or CAPS
        self.proxies = make_proxies(live, self.caps)
        self.proc: Optional[subprocess.Popen] = None
        self.base = f"http://127.0.0.1:{APP_PORT}"
        self.stop_reasons: List[str] = []

    def headers(self, rid: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.key}", "X-Request-ID": rid, "X-Request-Timeout": str(DEADLINE_S)}

    def start_app(self, env: Dict[str, str]) -> None:
        for p in self.proxies.values():
            p.start()
        self.logf = open(self.out / "omni_app.log", "w")
        self.proc = subprocess.Popen([PY, "-m", "api.omni_app", "--port", str(APP_PORT)], cwd=str(ROOT), env=env, stdout=self.logf, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError("the omni app exited: " + (self.out / "omni_app.log").read_text()[-1500:])
            try:
                if requests.get(self.base + "/v1/omni/capabilities", headers=self.headers("pilot_ready"), timeout=3).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise RuntimeError("the omni app did not become ready in 120 s")

    def stop_all(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for p in self.proxies.values():
            p.stop()

    def counts(self) -> Dict[str, int]:
        return {n: p.total_attempts() for n, p in self.proxies.items()}

    def marks(self) -> Dict[str, Tuple[int, int]]:
        return {n: (len(p.log), len(p.audits)) for n, p in self.proxies.items()}

    def breached(self) -> List[str]:
        if not self.live:
            return []                                    # rehearsal: every proxy refuses everything by design
        out = []
        for n, p in self.proxies.items():
            if p.breach.is_set() or p.refused or p.write_refused:
                out.append(f"{n}: refused={p.refused} write_refused={p.write_refused}")
        log = (self.out / "omni_app.log").read_text() if (self.out / "omni_app.log").exists() else ""
        if "refused by MMR_OUTBOUND_ALLOW_PORTS" in log and self.live:
            out.append("the outbound guard refused a direct connection (a path tried to bypass the proxies)")
        return out

    def post(self, body: Dict[str, Any], rid: str) -> Tuple[int, Dict[str, Any], float]:
        t0 = time.perf_counter()
        try:
            r = requests.post(self.base + "/v1/omni/ask", json=body, headers=self.headers(rid), timeout=(5, DEADLINE_S + 20))
            try:
                js = r.json()
            except ValueError:
                js = {"non_json": r.text[:500]}
            return r.status_code, js, (time.perf_counter() - t0) * 1000.0
        except requests.RequestException as exc:
            return 0, {"client_error": f"{type(exc).__name__}: {exc}"[:300]}, (time.perf_counter() - t0) * 1000.0

    def delta(self, before: Dict[str, Tuple[int, int]]) -> Dict[str, Any]:
        out = {}
        for n, p in self.proxies.items():
            b_log, b_aud = before[n]
            new = p.log[b_log:]
            out[n] = {"calls": len(new), "by_outcome": dict(Counter(e["outcome"] for e in new)), "paths": [f"{e['method']} {e['path']} -> {e['status']} ({e['ms']} ms)" for e in new],
                      "audit": p.audits[b_aud:]}
        return out


def trace_record(row: sm.Row, case: Dict[str, Any], req: Dict[str, Any], status: int, body: Dict[str, Any], lat_ms: float, delta: Dict[str, Any]) -> Dict[str, Any]:
    ok = status == 200 and body.get("ok") is True
    scored = sm.evaluate(row, case, status, body, lat_ms)
    native = body.get("native") or {}
    tel = (native.get("metrics") or native.get("telemetry") or {}) if ok else {}
    ledger = tel.get("stage_ledger") or []
    gen = [a for s in ("reasoner", "minicpmo") for a in delta[s]["audit"]]
    rec = {
        "matrix_id": row.id, "dataset": row.dataset, "case_id": case["case_id"], "level": row.level, "task": row.task, "query": req["query"], "attached": [k for k in ("image", "audio", "video") if req.get(k)],
        "attached_file": Path(case["source_asset_path"]).name if any(req.get(k) for k in ("image", "audio", "video")) else None, "scope_sent": req.get("corpus_scope"), "retrieval_only_sent": bool(req.get("retrieval_only")),
        "http_status": status, "ok": ok, "error": None if ok else {k: body.get(k) for k in ("error_code", "message", "details", "client_error", "non_json")},
        "backend": body.get("backend") if ok else (body.get("details") or {}).get("backend") if isinstance(body.get("details"), dict) else None,
        "dispatch": body.get("dispatch") if ok else None, "route": body.get("route") if ok else None, "outcome_class": body.get("outcome_class") if ok else None, "outcome": body.get("outcome") if ok else None,
        "candidates": [{k: r.get(k) for k in ("candidate_id", "retrieval_tracks", "first_stage_rank", "first_stage_ranks", "first_stage_scores", "rrf_rank", "reranker_rank", "reranker_score", "selected_for_context", "cited", "citation_valid")}
                       for r in ledger],
        "selected_ids": (body.get("evidence") or {}).get("selected_ids") if ok else None, "delivered_ids": (body.get("evidence") or {}).get("delivered_ids") if ok else None,
        "candidate_ids_reported": (body.get("evidence") or {}).get("candidate_ids") if ok else None, "modalities_reported_by_backend": body.get("modalities") if ok else None,
        "reader_calls": [{"service": s, "path": a["path"], "status": a["status"], "request": {k: v for k, v in a["request"].items() if k != "json"}, "raw_response_text": a["response_text"]} for s in ("reasoner", "minicpmo") for a in delta[s]["audit"]],
        "answer_raw_model_output": gen[-1]["response_text"] if gen else None, "answer_returned": body.get("answer") if ok else None,
        "citations": body.get("citations") if ok else None, "citation_issues": body.get("citation_issues") if ok else None, "citation_verifier_status": tel.get("citation_verifier_status") if ok else None,
        "grounding_note": "citation validity is structural (cited ids were delivered); it says nothing about factual correctness",
        "abstained": body.get("abstained") if ok else None, "fallbacks": body.get("fallbacks") if ok else None, "failures": body.get("failures") if ok else None, "provenance_gaps": body.get("provenance_gaps") if ok else None,
        "timings_ms": {"client_total": round(lat_ms, 1), "omni": (body.get("timings_ms") or {}).get("omni") if ok else None, "backend": (body.get("timings_ms") or {}).get("backend") if ok else None},
        "service_calls": {n: {k: v for k, v in d.items() if k != "audit"} for n, d in delta.items()},
        "gold": case["relevant_corpus_ids"] if row.kind == "retrieval" else case.get("ground_truth"),
        "scoring": {"status": "scored" if (scored["retrieval"] or scored["answer"]) else ("functional_only" if row.kind == "video_functional" and ok else "pending"), "retrieval": scored["retrieval"], "answer": scored["answer"],
                    "scorer": "bench.omni_smoke (tested)", "note": "strict_correct is the legacy dev_bench matcher, kept as a secondary figure"},
    }
    return rec


def run(out: Path, live: bool, authorized_by: str) -> int:
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight_cases()
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    if not pre["ok"]:
        print("PREFLIGHT FAILED:", [c for c in pre["checks"] if not c["ok"]])
        return 2
    busy = [p for p in PROXY_PORTS.values() if not port_free(p)] + ([APP_PORT] if not port_free(APP_PORT) else [])
    if busy:
        print("ports already in use, not starting:", busy)
        return 2
    cases = pilot_cases()
    roots = media_roots_for(cases)
    pilot = Pilot(out, live, authorized_by)
    env = app_env(pilot.key, roots, out)
    audit = bypass_audit(env)
    (out / "bypass_audit.json").write_text(json.dumps(audit, indent=1))
    if not audit["ok"]:
        print("BYPASS AUDIT FAILED:", audit)
        return 2
    watch = None
    gpu_pre = None
    abort = threading.Event()
    reasons: List[str] = []
    if live:
        from bench.e2e_smoke import Watch, preflight as gpu_preflight, service_gpus

        gpus = service_gpus()
        gpu_pre = gpu_preflight(gpus, allow_shared=True)
        (out / "gpu_preflight.json").write_text(json.dumps(gpu_pre, indent=1))
        if not gpu_pre["ok"]:
            print("GPU PREFLIGHT FAILED:", gpu_pre["problems"])
            return 2
        watch = Watch(gpus, abort, reasons, allow_shared=True)
        watch.start()
    traces: List[Dict[str, Any]] = []
    stage0: List[Dict[str, Any]] = []
    started = time.time()
    try:
        pilot.start_app(env)
        # ---- Stage 0: five contract probes, no backend may be called
        assets = {"image": next(req["image"] for _, _, req in cases if req.get("image")), "audio": next(req["audio"] for _, _, req in cases if req.get("audio")),
                  "video": next(req["video"] for _, _, req in cases if req.get("video"))}
        before0 = pilot.counts()
        for p in sm.PROBES[:5]:
            body = {"query": "Compare what you see and hear." if len(p["attach"]) > 1 else "Describe it.", **{k: assets[k] for k in p["attach"]}, **p["extra"]}
            status, js, ms = pilot.post(body, "pilot_" + p["id"])
            exp = p["expect"]
            got = {"status": status, "error_code": js.get("error_code")}
            details = js.get("details") if isinstance(js.get("details"), dict) else {}
            stage0.append({"id": p["id"], "attach": p["attach"], "extra": p["extra"], "expected": exp, "got": got, "matches_contract": all(got.get(k) == v for k, v in exp.items()),
                           "error_names_every_attachment": sorted(details.get("attached", [])) == sorted(p["attach"]) if status >= 400 else None, "latency_ms": round(ms, 1)})
        s0_calls = {n: pilot.counts()[n] - before0[n] for n in CAPS}
        (out / "stage0.json").write_text(json.dumps({"probes": stage0, "backend_calls_during_stage0": s0_calls}, indent=1))
        if any(s0_calls.values()) or not all(s["matches_contract"] for s in stage0):
            pilot.stop_reasons.append(f"Stage 0 did not behave as a no-call contract test: calls={s0_calls}")
        # ---- Stage 1
        for row, case, req in cases:
            if pilot.stop_reasons or abort.is_set():
                break
            before, t0 = pilot.marks(), time.time()
            status, js, ms = pilot.post(req, "pilot_" + re.sub(r"\W", "_", case["case_id"])[:40])
            delta = pilot.delta(before)
            rec = trace_record(row, case, req, status, js, ms, delta)
            traces.append(rec)
            (out / f"raw_{row.id}.json").write_text(json.dumps({"request": req, "http_status": status, "response": js}, indent=1, default=str))
            problems = pilot.breached()
            if problems:
                pilot.stop_reasons.append(f"after {row.id}: " + "; ".join(problems))
            if abort.is_set():
                pilot.stop_reasons.append("GPU guard: " + "; ".join(reasons))
            if pilot.proc.poll() is not None:
                pilot.stop_reasons.append("the omni app process exited")
            print(f"{row.id:13s} HTTP {status} {rec['outcome_class'] or (rec['error'] or {}).get('error_code')} {ms / 1000:.1f}s calls=" +
                  ",".join(f"{n}:{d['calls']}" for n, d in delta.items() if d["calls"]), flush=True)
    finally:
        if watch is not None:
            watch.stop_flag.set()
        snap = {n: {k: v for k, v in p.snapshot().items() if k != "log"} | {"log": p.snapshot()["log"]} for n, p in pilot.proxies.items()}
        pilot.stop_all()
    log = (out / "omni_app.log").read_text()
    summary = {"authorized_by": authorized_by, "live": live, "caps": CAPS, "totals_used": {n: sum(s["attempts"].values()) for n, s in snap.items()}, "proxy_snapshots": snap,
               "stop_reasons": pilot.stop_reasons, "wall_s": round(time.time() - started, 1), "stage0": stage0, "bypass_audit": audit, "gpu_preflight": gpu_pre,
               "gpu_watch": watch.summary() if watch is not None else None, "app_log_guard_refusals": log.count("refused by MMR_OUTBOUND_ALLOW_PORTS"),
               "app_log_tracebacks": log.count("Traceback"), "traces": traces}
    (out / "pilot_traces.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used:", summary["totals_used"], "caps:", CAPS, "stop:", pilot.stop_reasons or "none")
    return 1 if pilot.stop_reasons else 0


def rescore(directory: Path) -> Dict[str, Any]:
    """Offline: score the SAVED raw responses again (no service is contacted); the original traces are left untouched."""
    t = json.loads((directory / "pilot_traces.json").read_text())
    rows = {r.id: r for r in sm.MATRIX}
    out = []
    for tr in t["traces"]:
        raw = json.loads((directory / f"raw_{tr['matrix_id']}.json").read_text())
        row = rows[tr["matrix_id"]]
        case = next(c for r, c, req in pilot_cases() if r.id == row.id)
        ev = sm.evaluate(row, case, raw["http_status"], raw["response"], tr["timings_ms"]["client_total"])
        out.append({"matrix_id": row.id, "case_id": case["case_id"], "retrieval": ev["retrieval"], "answer": ev["answer"], "answer_returned": raw["response"].get("answer"),
                    "answer_scored_text": sm.strip_citation_tags(raw["response"].get("answer")) if row.kind in ("qa", "asr") else None, "gold": tr["gold"]})
    res = {"note": "Re-scored offline from the saved raw responses after the scorer was corrected to strip [citation] tags (the first scoring of FinQA and DocVQA was wrong because of them). Original traces unchanged.", "rescored": out}
    (directory / "scoring_rescored.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "rehearse", "run", "rescore"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--authorized-by", required=True)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.cmd == "rescore":
        print(json.dumps(rescore(Path(a.out)), indent=1, default=str))
        return 0
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_pilot_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "preflight":
        pre = preflight_cases()
        (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
        for c in pre["checks"]:
            print(("ok   " if c["ok"] else "FAIL ") + c["check"])
        print("planned ceilings:", pre["planned_ceilings"], "caps:", pre["caps"], "->", "OK" if pre["ok"] else "NOT OK")
        return 0 if pre["ok"] else 2
    if a.cmd == "rehearse":
        return run(out, live=False, authorized_by="rehearsal (no upstream)")
    if not a.authorized_by.strip():
        ap.error("--authorized-by must name the authorizing person")
    return run(out, live=True, authorized_by=a.authorized_by)


if __name__ == "__main__":
    raise SystemExit(main())
