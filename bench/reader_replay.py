"""Replay the production answer path on frozen evidence, with one thing changed per arm.

The controller's ``execute`` runs unmodified: routing, relevance floor, evidence
assembly, prompt choice, the single page image, context fitting, the retry on a
clipped reply, the long-reply retry, and citation verification.  Only the three
calls that leave the process are replaced:

* retrieval  -> the frozen candidate pool of the case (read once, see ``snapshot``);
* embedding / reranker -> blocked (the frozen rerank stub returns the stored order);
* MiniCPM-o  -> blocked.

The reasoner is the real client, wrapped to record every attempt (max_tokens,
tokens, finish reason, seconds), so retries show up in the trace.  Anything else
the controller asks of the gateway raises ``ReplayBlocked`` (an AttributeError, so
``getattr(..., default)`` still works) instead of reaching a shared service.

Arms: A = as served;  D = the reviewer's oracle cells only (no page text, no image);
B, C = renderers in ``bench.table_render``;  E = the same five texts with the gold page's image
instead of the first page's (exploratory: isolates image selection);  E0 = the same texts, no image;
OS = order sensitivity, pages 2 to 5 in reverse order: not an inert change (the reader may answer differently to
a different order), so it measures how much the answer moves when nothing is added or removed, and is read as such.

Every reasoner request is fingerprinted from the exact body posted (``bench.payload_fingerprint``), retries
included, and, when the server's metrics page can be read, bracketed by two readings of it
(``bench.vllm_probe``) so cache use and queueing are measured per request instead of guessed.

    python -m bench.reader_replay snapshot --run long_reply_1 --cases ID [ID ...]   # read-only: embedding + Qdrant
    python -m bench.reader_replay preflight                                         # read-only: queue, host load, reasoner GPU
    python -m bench.reader_replay replay   --arm A --cases ID ... --repeats 1 --workers 1 --out LABEL
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import payload_fingerprint as pf  # noqa: E402
from bench import vllm_probe  # noqa: E402

RESULTS = ROOT / "bench" / "results"
FROZEN = RESULTS / "reader_dx_frozen" / "candidates.jsonl"
BOXES = RESULTS / "reader_dx_frozen" / "boxes.jsonl"   # cached grounding replies for arm C, written by a separate pass
SCOPE = "vidore_dev"
FLOOR_PASSING_SCORE = 0.95  # the frozen rerank stub scores the stored order from here down; the floor path is out of scope


class ReplayBlocked(AttributeError):
    """The replay refuses to reach a service it was not given."""


class _Blocked:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise ReplayBlocked(f"{self._name}.{attr} is blocked during a replay")


class ReplayServices:
    """Stands in for the model gateway: real ``generate`` (recorded), frozen rerank, nothing else.

    Every request body the real client posts is fingerprinted as it is posted (the provider's ``_post_with_retry``
    is wrapped in this process only), so the trace holds one fingerprint per HTTP post, retries included.  With a
    ``probe`` the server's metrics are read around each attempt.  With ``salt`` each request carries a ``cache_salt``
    unique to it, which keeps the server's prefix cache from serving it a prefix that an earlier request left behind
    (a documented difference from production, whose requests carry none)."""

    def __init__(self, reasoner: Any, probe: Optional[vllm_probe.Probe] = None, salt: Optional[str] = None, payload_dir: Optional[Path] = None):
        self._reasoner = reasoner
        self._local = threading.local()
        self._probe, self.salt, self._payload_dir = probe, salt, payload_dir
        self.salt_fn: Optional[Callable[[str, int], str]] = None      # (request key, attempt index) -> salt; replaces the per-request default
        self.hooked = self._hook(getattr(reasoner, "provider", None))

    def _hook(self, provider: Any) -> bool:
        post = getattr(provider, "_post_with_retry", None)
        if not callable(post):
            return False

        def wrapped(url, payload, request_id, timeout=None):
            if self.salt and str(url).endswith("/v1/chat/completions"):
                key, attempt = getattr(self._local, "key", ""), len(getattr(self._local, "attempts", []))
                payload = {**payload, "cache_salt": self.salt_fn(key, attempt) if self.salt_fn else f"{self.salt}:{key}:{attempt}"}
            record = {"url": str(url), "fingerprint": pf.fingerprint(payload), "source": "captured", "status": None}
            if self._payload_dir is not None:
                self._payload_dir.mkdir(parents=True, exist_ok=True)
                (self._payload_dir / f"{record['fingerprint']['payload']}.json").write_text(json.dumps(pf.canonical_payload(payload), ensure_ascii=False))
            started = time.time()
            try:
                resp = post(url, payload, request_id, timeout)
            except Exception as exc:
                record.update(error=f"{type(exc).__name__}: {exc}"[:300], seconds=round(time.time() - started, 3))
                self._local.posts.append(record)
                raise
            record.update(status=getattr(resp, "status_code", None), seconds=round(time.time() - started, 3))
            self._local.posts.append(record)
            return resp

        provider._post_with_retry = wrapped
        return True

    def bind(self, ranked_ids: List[str], key: str = "") -> None:
        self._local.ranked, self._local.attempts, self._local.posts, self._local.key = list(ranked_ids), [], [], key
        self._local.sequence = []

    @property
    def attempts(self) -> List[Dict[str, Any]]:
        return self._local.attempts

    @property
    def request_sequence(self) -> List[Dict[str, Any]]:
        """Fingerprints of every body posted for the bound question, in order, across all attempts."""
        return self._local.sequence

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        started = time.time()
        self._local.posts = []
        before = self._probe.read() if self._probe else None
        entry: Dict[str, Any] = {"max_tokens": max_tokens, "media": len(media or []), "media_files": [Path(str(m)).name for m in (media or [])]}
        try:
            result = self._reasoner.generate(prompt=prompt, media=media, max_tokens=max_tokens, temperature=temperature)
        except Exception as exc:
            entry.update(error=f"{type(exc).__name__}: {exc}"[:300], prompt_tokens=None, completion_tokens=None, finish_reason=None, seconds=round(time.time() - started, 3))
            self._finish(entry, before, prompt, media, max_tokens, temperature)
            raise
        entry.update(prompt_tokens=getattr(result, "prompt_tokens", None), completion_tokens=getattr(result, "completion_tokens", None),
                     finish_reason=getattr(result, "finish_reason", None), seconds=round(time.time() - started, 3))
        self._finish(entry, before, prompt, media, max_tokens, temperature)
        return result

    def _finish(self, entry, before, prompt, media, max_tokens, temperature) -> None:
        after = self._probe.read() if self._probe else None
        posts = list(self._local.posts)
        if not posts:                                    # no hook on this client: the body is rebuilt the way the provider builds it
            payload = pf.rebuild_payload(getattr(getattr(self._reasoner, "provider", None), "generation_model", "unknown"), prompt, media, max_tokens, temperature)
            posts = [{"url": "(rebuilt)", "fingerprint": pf.fingerprint(payload), "source": "reconstructed", "status": None}]
        ok = sum(1 for p in posts if p.get("status") == 200) if any(p["source"] == "captured" for p in posts) else 1
        entry["posts"] = [{"source": p["source"], "status": p.get("status"), "seconds": p.get("seconds"), "error": p.get("error"), "fingerprint": p["fingerprint"]} for p in posts]
        entry["payload_sha256"] = posts[-1]["fingerprint"]["payload"]
        if self._probe:
            entry["vllm"] = vllm_probe.cache_summary(vllm_probe.delta(before, after, expected_requests=ok))
        self._local.attempts.append(entry)
        self._local.sequence.extend(p["fingerprint"] for p in posts)

    def embed_text(self, *args, **kwargs):
        raise RuntimeError("embedding is blocked during a replay")

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        order = {cid: i for i, cid in enumerate(self._local.ranked)}
        ours = sorted(candidates, key=lambda c: order.get(str(c["id"]), len(order)))
        scored = [SimpleNamespace(id=str(c["id"]), score=round(FLOOR_PASSING_SCORE - 0.01 * i, 4)) for i, c in enumerate(ours)]
        return SimpleNamespace(candidates=scored, degraded=False)

    def __getattr__(self, name: str):
        if name.startswith("__") or name.startswith("_"):
            raise AttributeError(name)
        raise ReplayBlocked(f"gateway.{name} is blocked during a replay")


# ---------------------------------------------------------------------------
# Arms: what the reader is given instead of (or besides) the served evidence
# ---------------------------------------------------------------------------

def arm_a(case: Dict[str, Any], evidence: list, citations: list):
    return evidence, citations


def oracle_text(cells: List[Dict[str, Any]]) -> str:
    lines = []
    for c in cells:
        if "scale" in c:
            lines.append(f"Amounts are {c['scale']}.")
        else:
            lines.append(f"{c['row']} | {c['column']} | {c['printed']} {c['unit']}".rstrip())
    return "\n".join(lines)


def arm_d(case: Dict[str, Any], evidence: list, citations: list):
    """Only the verified cells, as one evidence block of the gold page; no page image."""
    gold = set(case.get("gold") or [])
    index = next((i for i, e in enumerate(evidence) if str(e.candidate_id).replace("vidore_", "") in gold), 0)
    ev = copy.copy(evidence[index])
    ev.text, ev.image_path = oracle_text(case["cells"]), None
    ev.metadata = {k: v for k, v in (ev.metadata or {}).items() if k not in ("image_path", "asset_path")}
    return [ev], [citations[index]]


def _gold_index(case: Dict[str, Any], evidence: list) -> Optional[int]:
    gold = set(case.get("gold") or [])
    return next((i for i, e in enumerate(evidence) if str(e.candidate_id).replace("vidore_", "") in gold), None)


def _only_image_of(evidence: list, keep: Optional[int]) -> list:
    """Copies of the evidence in the same order and with the same text; only item ``keep`` keeps its page image."""
    out = []
    for i, e in enumerate(evidence):
        e = copy.copy(e)
        if i != keep:
            e.image_path = None
            e.metadata = {k: v for k, v in (e.metadata or {}).items() if k not in ("image_path", "asset_path")}
        out.append(e)
    return out


def arm_e(case: Dict[str, Any], evidence: list, citations: list):
    """Image-selection oracle: the gold page's image is the one the reader sees; text and order are unchanged.
    The highest-ranked delivered gold page is used.  With no gold page delivered the evidence is left as served."""
    index = _gold_index(case, evidence)
    return (evidence if index is None else _only_image_of(evidence, index)), citations


def arm_os(case: Dict[str, Any], evidence: list, citations: list):
    """Order sensitivity: the same five pages with pages 2 to 5 in reverse order; first page (and so the image) and every text unchanged.
    Not an inert change: a different order is a different prompt and the reader may answer differently.  It measures how
    far the answer moves under a rerank-sized reorder that adds and removes nothing, as context for B, C and E, and is not
    subtracted from them as if it were a noise floor."""
    head, tail = list(zip(evidence, citations))[:1], list(zip(evidence, citations))[1:][::-1]
    pairs = head + tail
    return [e for e, _ in pairs], [c for _, c in pairs]


def arm_e0(case: Dict[str, Any], evidence: list, citations: list):
    """Text only: the same five pages, no image."""
    return _only_image_of(evidence, None), citations


def _lazy(name: str) -> Callable:
    def run(case, evidence, citations):
        try:
            module = __import__("bench.table_render", fromlist=["render"])
        except ImportError as exc:
            raise NotImplementedError(f"arm {name}: bench.table_render is not built yet") from exc
        return getattr(module, f"arm_{name.lower()}")(case, evidence, citations)
    return run


def _b2(case, evidence, citations):
    from bench import table_focus

    return table_focus.arm_b2(case, evidence, citations)


ARMS: Dict[str, Callable] = {"A": arm_a, "D": arm_d, "B": _lazy("B"), "C": _lazy("C"), "B2": _b2, "E": arm_e, "E0": arm_e0, "OS": arm_os}
# What a result of the arm may be used for.  E and E0 are not part of the pre-registered confirmatory family.
ARM_STATUS = {"A": "baseline", "B": "confirmatory", "C": "confirmatory", "D": "diagnostic", "E": "exploratory", "E0": "exploratory", "OS": "order-sensitivity", "B2": "draft (not frozen; outside the approved requests and the confirmatory family)"}


# ---------------------------------------------------------------------------
# Controller wiring and one replayed request
# ---------------------------------------------------------------------------

class Replayer:
    def __init__(self, controller: Any, frozen: Dict[str, Dict[str, Any]], cases: Dict[str, Dict[str, Any]],
                 probe: Optional[vllm_probe.Probe] = None, salt: Optional[str] = None, payload_dir: Optional[Path] = None):
        self.ctrl, self.frozen, self.cases = controller, frozen, cases
        self.local = threading.local()
        self.services = ReplayServices(controller.gateway, probe=probe, salt=salt, payload_dir=payload_dir)
        controller.gateway = self.services
        controller.minicpm = _Blocked("minicpm")
        controller._retrieve_document_candidates = self._retrieve
        assemble = controller._assemble_evidence

        def assembled(*args, **kwargs):
            evidence, citations = assemble(*args, **kwargs)
            evidence, citations = ARMS[self.local.arm](self.local.case, evidence, citations)
            self.local.evidence = pf.evidence_record(evidence)
            return evidence, citations

        controller._assemble_evidence = assembled

    def _retrieve(self, query, document_ids, filters, top_k=None, corpus_scope=None, m27_full_fusion_pool=False, **kwargs):
        return copy.deepcopy(self.local.frozen["pool"])

    def run(self, case_id: str, arm: str = "A", repeat: int = 0, label: str = "rr") -> Dict[str, Any]:
        frozen, case = self.frozen[case_id], dict(self.cases[case_id])
        self.local.frozen, self.local.case, self.local.arm = frozen, case, arm
        self.local.evidence = None
        self.services.bind(frozen["ranked"], key=f"{label}-{arm}-{repeat}-{case_id}")
        started = time.time()
        error = None
        try:
            resp = self.ctrl.execute(query=case["query"], corpus_scope=SCOPE, request_id=f"{label}-{arm}-{repeat}-{case_id}")
        except Exception as exc:  # recorded, not raised: a pilot should show every failure
            resp, error = None, f"{type(exc).__name__}: {exc}"
        seconds = time.time() - started
        metrics = (resp.metrics if resp is not None and isinstance(resp.metrics, dict) else {})
        attempts = self.services.attempts
        return {
            "case_id": case_id, "arm": arm, "arm_status": ARM_STATUS[arm], "repeat": repeat, "error": error,
            "media_files": attempts[-1]["media_files"] if attempts else [],
            "status": getattr(getattr(resp, "status", None), "value", str(getattr(resp, "status", None))),
            "answer": (resp.answer if resp is not None else "") or "",
            "failure_reason": metrics.get("primary_failure_reason"),
            "delivered": [str(x).replace("vidore_", "") for x in (metrics.get("evidence_candidate_ids") or [])],
            "attempts": attempts, "n_attempts": len(attempts),
            "evidence": self.local.evidence, "request_sequence_sha256": pf.sequence(self.services.request_sequence),
            "final_payload_sha256": attempts[-1].get("payload_sha256") if attempts else None, "salted": bool(self.services.salt), "n_failed_attempts": sum(1 for a in attempts if a.get("error")),
            "prompt_tokens_final": attempts[-1]["prompt_tokens"] if attempts else None,
            "completion_tokens_final": attempts[-1]["completion_tokens"] if attempts else None,
            "reasoner_seconds": round(sum(a["seconds"] for a in attempts), 3),
            "seconds": round(seconds, 3), "fallbacks": metrics.get("fallbacks", []),
            "route": metrics.get("route_selected") or metrics.get("route"),
        }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _load_frozen() -> Dict[str, Dict[str, Any]]:
    return {r["case_id"]: r for r in map(json.loads, open(FROZEN))}


def frozen_order(stored_row: Dict[str, Any]) -> List[str]:
    """The order to replay: the pages the answering call delivered, in the order it delivered them, then the rest.

    ``ranked`` in a ``page_qa`` row comes from a separate retrieval-only call whose reranker pass differs
    (the reranker is not deterministic), so it is not what the reader saw."""
    delivered = [str(p) for p in stored_row["delivered"]]
    return delivered + [str(p) for p in stored_row["ranked"] if str(p) not in delivered]


def snapshot(run: str, case_ids: List[str], fresh: bool = False) -> Path:
    """Read-only: one embedding call and one Qdrant search per case not yet frozen; no reranker, no reasoner.

    Cases already in the frozen file are kept as they are (``fresh`` starts the file over), so a later stage adds only
    the questions it needs."""
    import logging

    logging.disable(logging.WARNING)
    import bench.page_qa as pq
    from src.gateway.production_controller import get_production_controller

    stored = {r["case_id"]: r for r in map(json.loads, open(RESULTS / run / "per_query.jsonl"))}
    questions = {q["case_id"]: q for q in pq.questions()}
    kept = {} if fresh or not FROZEN.exists() else _load_frozen()
    todo = [c for c in case_ids if c not in kept]
    ctrl = get_production_controller() if todo else None
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    for cid in todo:
        q = questions[cid]
        pool = ctrl._retrieve_document_candidates(q["query"], None, None, top_k=ctrl.max_retrieval_candidates, corpus_scope=SCOPE)
        ids = {str(c["id"]).replace("vidore_", "") for c in pool}
        ranked = frozen_order(stored[cid])
        missing = set(stored[cid]["delivered"]) - ids
        if missing:
            problems.append(f"{cid}: delivered pages missing from the fresh pool: {sorted(missing)}")
        kept[cid] = {"case_id": cid, "run": run, "ranked": [f"vidore_{p}" for p in ranked], "delivered_stored": stored[cid]["delivered"], "pool": pool}
    FROZEN.write_text("".join(json.dumps(r) + "\n" for r in kept.values()))
    print(f"{len(todo)} cases frozen now ({len(case_ids) - len(todo)} already frozen); {len(kept)} in {FROZEN}")
    for p in problems:
        print("  PROBLEM", p)
    return FROZEN


REASONER_METRICS = os.environ.get("MMR_REPLAY_METRICS_URL", "http://127.0.0.1:8003/metrics")
REASONER_GPU = os.environ.get("MMR_REPLAY_GPU", "6")       # the reasoner's GPU index (config/model_services.yaml)
MAX_WAITING = int(os.environ.get("MMR_REPLAY_MAX_WAITING", "4"))      # requests queued at the reasoner before the replay stops
MAX_LOADAVG = float(os.environ.get("MMR_REPLAY_MAX_LOADAVG", "400"))  # host 1-minute load; the host ran at ~245 when the pilot was prepared
SLOW_SECONDS = float(os.environ.get("MMR_REPLAY_SLOW_SECONDS", "20"))  # about 3x the p95 of reasoner time per live request (v0.4.9)
MAX_CONSECUTIVE_ERRORS = 2
MAX_CONSECUTIVE_SLOW = 2
MAX_CONSECUTIVE_CACHED = 2          # salted requests in a row that were nevertheless served a cached prefix: the isolation is not working
CACHED_TOKENS_TOLERATED = 64        # a few KV blocks (16 tokens each) may match by accident


def reasoner_load() -> Dict[str, Optional[float]]:
    """Host load, the reasoner's queue and its GPU, read just before a request.

    One GET on the reasoner's metrics page and one ``nvidia-smi`` query: neither starts, stops or changes anything."""
    import re
    import subprocess
    import urllib.request

    out: Dict[str, Optional[float]] = {"loadavg1": None, "running": None, "waiting": None, "gpu_util": None, "gpu_mem_used_mib": None}
    try:
        out["loadavg1"] = float(open("/proc/loadavg").read().split()[0])
    except OSError:
        pass
    try:
        text = urllib.request.urlopen(REASONER_METRICS, timeout=3).read().decode()
        for key, name in (("running", "vllm:num_requests_running"), ("waiting", "vllm:num_requests_waiting")):
            m = re.search(rf"^{re.escape(name)}\{{[^}}]*\}}\s+([0-9.]+)", text, re.M)
            out[key] = float(m.group(1)) if m else None
    except Exception:
        pass
    try:
        smi = subprocess.run(["nvidia-smi", f"--id={REASONER_GPU}", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        out["gpu_util"], out["gpu_mem_used_mib"] = float(smi[0]), float(smi[1])
    except Exception:
        pass
    return out


class RunGuard:
    """The stop rules, kept apart from the model calls so they can be tested without any.

    Before a request: a reasoner queue above ``MAX_WAITING`` or a host load above ``MAX_LOADAVG`` stops the run.
    After a request: ``MAX_CONSECUTIVE_ERRORS`` errors in a row, or ``MAX_CONSECUTIVE_SLOW`` requests in a row whose
    reasoner time exceeds ``SLOW_SECONDS``, stop it; so do ``MAX_CONSECUTIVE_CACHED`` salted requests in a row whose
    own metrics (when attributable) show more than ``CACHED_TOKENS_TOLERATED`` prompt tokens served from the KV prefix cache.
    Image-cache hits are never counted, and a row flagged ``expect_cached`` (a deliberate same-salt repeat) is not a leak.
    Once stopped, no further request is sent."""

    def __init__(self):
        self.stop: Optional[str] = None
        self.errors = self.slow = self.cached = 0
        self._lock = threading.Lock()

    def before(self, load: Dict[str, Optional[float]], job: Any) -> bool:
        with self._lock:
            if self.stop:
                return False
            if load.get("waiting") is not None and load["waiting"] > MAX_WAITING:
                self.stop = f"reasoner queue {load['waiting']:.0f} > {MAX_WAITING} before {job}"
            elif load.get("loadavg1") is not None and load["loadavg1"] > MAX_LOADAVG:
                self.stop = f"host load {load['loadavg1']:.0f} > {MAX_LOADAVG:.0f} before {job}"
            return self.stop is None

    def after(self, row: Dict[str, Any]) -> None:
        with self._lock:
            self.errors = self.errors + 1 if row.get("error") else 0
            self.slow = self.slow + 1 if (row.get("reasoner_seconds") or 0) > SLOW_SECONDS else 0
            seen = [a["vllm"] for a in (row.get("attempts") or []) if (a.get("vllm") or {}).get("attributable")]
            # only KV-prefix tokens count, never image-cache hits (the salt does not isolate those); a request that is
            # *meant* to find its prefix (the same salt sent again: ``expect_cached``) is not a leak
            leaked = bool(row.get("salted")) and not row.get("expect_cached") and any(v["cached_tokens"] > CACHED_TOKENS_TOLERATED for v in seen)
            self.cached = self.cached + 1 if leaked else 0
            if self.errors >= MAX_CONSECUTIVE_ERRORS:
                self.stop = f"{self.errors} consecutive errors, last: {row['error']}"
            elif self.cached >= MAX_CONSECUTIVE_CACHED:
                self.stop = f"{self.cached} salted requests in a row were served cached prefixes: cache isolation is not working"
            elif self.slow >= MAX_CONSECUTIVE_SLOW:
                self.stop = f"{self.slow} consecutive requests slower than {SLOW_SECONDS:.0f} s of reasoner time"


def preflight() -> Dict[str, Any]:
    """Read-only check before a pilot: is the reasoner idle enough?  Prints the readings and a go / no-go."""
    load = reasoner_load()
    reasons = []
    if load["waiting"] is None:
        reasons.append("reasoner metrics unreadable")
    elif load["waiting"] > MAX_WAITING:
        reasons.append(f"queue {load['waiting']:.0f} > {MAX_WAITING}")
    if load["loadavg1"] is not None and load["loadavg1"] > MAX_LOADAVG:
        reasons.append(f"host load {load['loadavg1']:.0f} > {MAX_LOADAVG:.0f}")
    return {"load": load, "go": not reasons, "reasons": reasons}


def _git_sha() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return "unknown"


def replay(arm: str, case_ids: List[str], repeats: int, workers: int, out_label: str, labels_dir: Optional[Path] = None,
           cache_isolation: str = "none", probe: bool = True, save_payloads: bool = False) -> Path:
    import logging
    import uuid
    from concurrent.futures import ThreadPoolExecutor

    logging.disable(logging.WARNING)
    import bench.page_qa as pq
    from src.gateway.production_controller import get_production_controller

    questions = {q["case_id"]: q for q in pq.questions()}
    cases = {cid: {"query": questions[cid]["query"], "gold": sorted(questions[cid]["gold"])} for cid in case_ids}
    if arm == "D":
        from bench import review_labels

        labels = review_labels.load(labels_dir, strict=False)["cases"]
        for cid in case_ids:
            cases[cid]["cells"] = labels[cid]["cells"]
    if arm == "C":
        from bench import table_crop

        for cid in case_ids:
            cases[cid]["boxes"] = table_crop.load_boxes(BOXES, cid)
    out = RESULTS / out_label
    out.mkdir(parents=True, exist_ok=True)
    salt = f"{out_label}-{uuid.uuid4().hex[:8]}" if cache_isolation == "salt" else None
    rp = Replayer(get_production_controller(), _load_frozen(), cases, probe=vllm_probe.Probe() if probe else None, salt=salt,
                  payload_dir=out / "payloads" if save_payloads else None)
    (out / "manifest.json").write_text(json.dumps({
        "arm": arm, "cases": case_ids, "repeats": repeats, "workers": workers, "git": _git_sha(), "cache_isolation": cache_isolation,
        "probe": probe, "payloads_saved": save_payloads, "client_hooked": rp.services.hooked, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "guard": {"max_waiting": MAX_WAITING, "max_loadavg": MAX_LOADAVG, "slow_seconds": SLOW_SECONDS},
    }, indent=1) + "\n")
    jobs = [(cid, r) for r in range(repeats) for cid in case_ids]
    guard = RunGuard()

    def guarded(job):
        load = reasoner_load()
        if not guard.before(load, job):
            return None
        row = rp.run(job[0], arm, job[1], out_label)
        row["load_before"], row["load_after"] = load, reasoner_load()
        guard.after(row)
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(guarded, jobs) if r is not None]
    (out / "replay.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{len(rows)} of {len(jobs)} requests -> {out}; errors {sum(1 for r in rows if r['error'])}" + (f"; STOPPED: {guard.stop}" if guard.stop else ""))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot"); s.add_argument("--run", required=True); s.add_argument("--cases", nargs="+", required=True)
    s.add_argument("--fresh", action="store_true", help="start the frozen file over instead of adding to it")
    r = sub.add_parser("replay"); r.add_argument("--arm", default="A"); r.add_argument("--cases", nargs="+", required=True)
    r.add_argument("--repeats", type=int, default=1); r.add_argument("--workers", type=int, default=1); r.add_argument("--out", required=True)
    r.add_argument("--labels", type=Path)
    r.add_argument("--cache-isolation", choices=["none", "salt"], default="none", help="salt: every request carries its own cache_salt (not what production sends)")
    r.add_argument("--no-probe", action="store_true", help="do not read the server's metrics page around each request")
    r.add_argument("--save-payloads", action="store_true", help="store each request body (images as hashes) next to the rows")
    sub.add_parser("preflight")
    a = ap.parse_args(argv)
    if a.cmd == "preflight":
        print(json.dumps(preflight(), indent=1))
    elif a.cmd == "snapshot":
        snapshot(a.run, a.cases, a.fresh)
    else:
        replay(a.arm, a.cases, a.repeats, a.workers, a.out, a.labels, a.cache_isolation, not a.no_probe, a.save_payloads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
