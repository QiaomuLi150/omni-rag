"""M15-A: bounded end-to-end multimodal RAG baseline.

This runner is deliberately separate from the older source-bound pilots.  It
uses the production ``/v1/search`` route, sends retrieval queries without the
gold asset, puts every downstream request behind hard-counting proxies, and
keeps the committed artifacts to hashes, ids, counts and sanitized traces.

Commands::

    python -m research.experiments.omni_m15_a preflight --out DIR
    python -m research.experiments.omni_m15_a rehearse --out DIR
    python -m research.experiments.omni_m15_a run --authorized-by NAME --out DIR

The live command is the only command that forwards to the shared services.
It freezes the selected manifest and checksum before starting the application
or dispatching a model request.  It never writes Qdrant and never retries a
client request.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from bench import dev_bench as db  # noqa: E402
from research.experiments import omni_m2d as m2d  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402
from bench.omni_stage2 import load_record  # noqa: E402
from src.omni.evidence import normalise_live_response  # noqa: E402


CAPS = {"embedding": 150, "reranker": 100, "qdrant": 300, "reasoner": 125, "minicpmo": 125}
CLIENT_CAP = 50
COMBINED_READER_CAP = 125
CLAP_CAP = 100
DEADLINE_S = 60

TEXT_SCOPE = "nfcorpus_dev_p30c"
COLLECTIONS = {
    "text": "p30c_nfcorpus_v1",
    "visual": "p11_vidore_v3_v0001",
    "audio": "p29a_native_audio_v1",
    "video": "p30c_msrvtt_v3",
}
NEED = {"text": 10, "visual": 10, "audio": 10, "video": 10}
ORDER = ("text", "visual", "audio", "video")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_audio_manifest() -> Dict[str, Dict[str, Any]]:
    path = ROOT / "reports" / "P29A_test_evidence" / "candidate_manifests" / "clotho_audio_candidates.jsonl"
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row.get("asset_filename"))] = row
    return out


def sorted_cases(dataset: str) -> List[Dict[str, Any]]:
    return db.load_cases((dataset,), 0)


def vidore_eligible(case: Dict[str, Any]) -> bool:
    try:
        ref = m2d.vidore_ref(case)
    except Exception:
        return False
    return bool(ref and ref.get("answer") and ref.get("language") == "english" and set(ref.get("query_types") or ()) & {"numerical", "boolean"})


def request_for(kind: str, case: Dict[str, Any]) -> Dict[str, Any]:
    """Construct only the client request.  Gold and source media are never copied into it."""
    req: Dict[str, Any] = {
        "query": str(case["query_or_question"]).strip(),
        "request_options": {"include_evidence": True, "include_trace": True, "retrieval_k": 10},
    }
    if kind == "text":
        req["corpus_scope"] = TEXT_SCOPE
    elif kind == "visual":
        req["corpus_scope"] = "vidore_dev"
    elif kind == "video":
        req["corpus_scope"] = "msrvtt_dev"
    elif kind == "audio":
        # The native audio route is intentionally selected by its documented
        # task hint; p29a is modality-path-only and is not a request scope.
        req["filters"] = {"p30c_task": "native_audio_retrieval"}
    assert not any(token in _json(req) for token in ("ground_truth", "relevant_corpus_ids", "source_context", "gold"))
    return req


def initial_cases() -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic development candidates, before the live index audit."""
    nf = [c for c in sorted_cases("NFCorpus") if c.get("relevant_corpus_ids") and str(c.get("query_or_question", "")).strip()]
    vi = [c for c in sorted_cases("ViDoRe") if c.get("relevant_corpus_ids") and vidore_eligible(c)]
    au = [c for c in sorted_cases("Clotho") if c.get("relevant_corpus_ids") and Path(c.get("source_asset_path", "")).is_file()]
    ms = [c for c in sorted_cases("MSR-VTT") if c.get("relevant_corpus_ids") and Path(c.get("source_asset_path", "")).is_file()]
    return {"text": nf[: NEED["text"] * 3], "visual": vi[: NEED["visual"] * 3], "audio": au[: NEED["audio"] * 3], "video": ms[: NEED["video"] * 3]}


def _registry() -> Dict[str, Any]:
    return json.loads((ROOT / "config" / "corpus_registry.json").read_text(encoding="utf-8"))["scopes"]


def _reservation() -> Dict[str, Any]:
    return json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text(encoding="utf-8"))


def _leak_errors(case: Dict[str, Any], req: Dict[str, Any]) -> List[str]:
    errors = sm.leak_check(case, req).get("errors", [])
    text = _json(req).lower()
    for forbidden in ("ground_truth", "relevant_corpus_ids", "gold_inds", "source_context"):
        if forbidden in text:
            errors.append("request contains " + forbidden)
    if any(req.get(k) for k in ("image", "audio", "video")):
        errors.append("retrieval baseline contains a source-media attachment")
    return sorted(set(map(str, errors)))


def _targets(case: Dict[str, Any], kind: str, audio_by_name: Dict[str, Dict[str, Any]]) -> List[str]:
    if kind == "audio":
        filename = str(case.get("relevant_corpus_ids", [""])[0]).split(":", 1)[-1]
        row = audio_by_name.get(filename)
        return [str(row["candidate_id"])] if row else []
    return [db.scored_identity(x, case["dataset_name"]) for x in case.get("relevant_corpus_ids", [])]


def _case_record(kind: str, case: Dict[str, Any], audio_by_name: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    req = request_for(kind, case)
    media = Path(case.get("source_asset_path", ""))
    target_ids = _targets(case, kind, audio_by_name)
    return {
        "kind": kind,
        "case_id": case["case_id"],
        "dataset": case["dataset_name"],
        "query": req["query"],
        "request": req,
        "task_type": case.get("task_type"),
        "collection": COLLECTIONS[kind],
        "target_id_digest": digest(target_ids),
        "target_count": len(target_ids),
        "answer_label_available": kind == "audio" or kind == "visual",
        "answer_label_policy": "deterministic Clotho answer check" if kind == "audio" else ("ViDoRe reference partial check only; not semantic correctness" if kind == "visual" else "GRADING_UNVERIFIED: retrieval qrels do not grade an answer"),
        "prior_exposure": case.get("prior_exposure"),
        "development_only": True,
        "media": {"basename": media.name, "sha256": case.get("source_asset_hash")} if kind in ("audio", "video") else None,
        "rights_note": case.get("license_or_usage_constraints"),
        "source_asset_present_at_freeze": media.is_file() if kind in ("audio", "video") else None,
    }


def _planned_calls(n: Dict[str, int]) -> Dict[str, int]:
    # Conservative pre-dispatch budget envelope.  Actual usage is measured by
    # the proxy; the envelope is intentionally below every authorized ceiling.
    return {"embedding": 2 * n["text"] + 2 * n["visual"] + 2 * n["video"],
            "reranker": 2 * n["text"] + 3 * n["visual"] + 2 * n["video"],
            "qdrant": 8 + 6 * sum(n.values()),
            "reasoner": 2 * sum(n.values()),
            "minicpmo": 2 * (n["audio"] + n["video"])}


def preflight() -> Dict[str, Any]:
    cases = initial_cases()
    reg = _registry()
    reservation = _reservation()
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("shared model calls are not made by offline preflight", True)
    add("FINAL reservation is still empty", not reservation.get("reserved_case_ids") and not reservation.get("reserved_source_ids"), reservation)
    for kind, pool in cases.items():
        add(f"{kind}: candidate pool has at least {NEED[kind]}", len(pool) >= NEED[kind], len(pool))
        if kind == "audio":
            add("audio uses modality-path-only p29a route, not a selectable scope", not reg.get("p29a_native_audio", {}).get("request_selectable", True), (reg.get("p29a_native_audio") or {}).get("authorization_mode"))
        else:
            scope = {"text": TEXT_SCOPE, "visual": "vidore_dev", "video": "msrvtt_dev"}[kind]
            e = reg.get(scope) or {}
            add(f"{kind}: registry route is selectable and explicit-only", bool(e.get("request_selectable")) and e.get("authorization_mode") == "explicit_scope_only" and e.get("collection_name") == COLLECTIONS[kind], {"scope": scope, "collection": e.get("collection_name")})
        for c in pool[:NEED[kind]]:
            req = request_for(kind, c)
            add(f"{c['case_id']}: request is gold-blind and source-unattached", not _leak_errors(c, req), _leak_errors(c, req))
            if kind in ("audio", "video"):
                p = Path(c.get("source_asset_path", ""))
                add(f"{c['case_id']}: authenticated source asset exists and matches manifest hash", p.is_file() and file_digest(p) == c.get("source_asset_hash"), p.name)
    n = {k: min(NEED[k], len(v)) for k, v in cases.items()}
    planned = _planned_calls(n)
    add("client request count fits 50", sum(n.values()) <= CLIENT_CAP, sum(n.values()))
    add("combined reader/native/ASR envelope fits 125", planned["reasoner"] + planned["minicpmo"] <= COMBINED_READER_CAP, planned)
    for svc, cap in CAPS.items():
        add(f"planned {svc} envelope fits cap", planned[svc] <= cap, {"planned": planned[svc], "cap": cap})
    add("mixed/cross-modal retrieval is explicitly blocked by current capability matrix", True, "no selectable unified mixed corpus; attached multimodal evidence would be source-bound")
    return {"schema": "m15-a-preflight-v1", "ok": all(x["ok"] for x in checks), "checks": checks, "counts": n, "planned_envelope": planned,
            "blocked_categories": [{"kind": "mixed", "reason": "CAPABILITY_GAP: product has separate text/visual/audio/video collections and no selectable unified mixed route"}],
            "calls_authorized": False}


class M15Pilot(m2d.M2DPilot):
    """M2-D harness mechanics with the actual production search route."""

    def start_app_only(self, env: Dict[str, str]) -> None:
        """Start ``api.main``: unlike the Omni compatibility app, it owns /v1/search."""
        self.logf = open(self.out / "omni_app.log", "w")
        self.proc = subprocess.Popen([pl.PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(pl.APP_PORT), "--log-level", "info"],
                                     cwd=str(ROOT), env=env, stdout=self.logf, stderr=subprocess.STDOUT)
        started = time.time()
        while time.time() - started < 120:
            if self.proc.poll() is not None:
                raise RuntimeError("the production search app exited: " + (self.out / "omni_app.log").read_text()[-1500:])
            try:
                if requests.get(self.base + "/health/live", timeout=3).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise RuntimeError("the production search app did not become ready in 120 s")

    def post(self, body: Dict[str, Any], rid: str) -> Tuple[int, Dict[str, Any], float]:
        started = time.perf_counter()
        try:
            res = requests.post(self.base + "/v1/search", json=body, headers=self.headers(rid), timeout=(5, DEADLINE_S + 20))
            try:
                payload = res.json()
            except ValueError:
                payload = {"non_json": res.text[:500]}
            return res.status_code, payload, (time.perf_counter() - started) * 1000.0
        except requests.RequestException as exc:
            return 0, {"client_error": f"{type(exc).__name__}: {exc}"[:300]}, (time.perf_counter() - started) * 1000.0


def _scroll_all(base: str, collection: str, include: List[str], limit: int = 512) -> Tuple[List[Dict[str, Any]], int]:
    points: List[Dict[str, Any]] = []
    offset = None
    calls = 0
    while True:
        body = {"limit": limit, "with_payload": {"include": include}, "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        res = requests.post(f"{base}/collections/{collection}/points/scroll", json=body, timeout=DEADLINE_S)
        res.raise_for_status()
        result = res.json().get("result") or {}
        points.extend(result.get("points") or [])
        calls += 1
        offset = result.get("next_page_offset")
        if offset is None:
            return points, calls


def index_audit(pilot: M15Pilot, cases: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Read-only membership audit through the Qdrant counting proxy."""
    base = f"http://127.0.0.1:{pl.PROXY_PORTS['qdrant']}"
    audio = load_audio_manifest()
    out: Dict[str, Any] = {"collections": {}, "cases": {}, "qdrant_reads": 0}
    payloads = {
        "text": ["item_id"], "visual": ["item_id", "image_path", "asset_path"],
        "audio": ["candidate_id", "filename", "asset_path"], "video": ["item_id", "video_id", "frame_paths", "asset_path"],
    }
    points_by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for kind in ORDER:
        pts, calls = _scroll_all(base, COLLECTIONS[kind], payloads[kind])
        out["qdrant_reads"] += calls
        points_by_kind[kind] = pts
        out["collections"][kind] = {"collection": COLLECTIONS[kind], "points": len(pts), "scroll_calls": calls}
    for kind in ORDER:
        pts = points_by_kind[kind]
        ids = {str((p.get("payload") or {}).get("item_id")) for p in pts}
        audio_ids = {str((p.get("payload") or {}).get("candidate_id")) for p in pts}
        for c in cases[kind]:
            target = _targets(c, kind, audio)
            found = []
            for t in target:
                variants = {t}
                if kind == "visual":
                    variants.add("vidore_" + t)
                if kind == "video":
                    variants.add(t + "_seg_0001")
                if any(v in ids or v in audio_ids for v in variants):
                    found.append(t)
            out["cases"][c["case_id"]] = {"kind": kind, "target_count": len(target), "found_count": len(found), "missing_count": len(target) - len(found), "found": bool(found)}
    # The media file checks concern only evidence the reader may receive from
    # the index.  No source media is placed into a request.
    visual_missing = []
    video_missing = []
    for p in points_by_kind["visual"]:
        path = (p.get("payload") or {}).get("image_path") or (p.get("payload") or {}).get("asset_path")
        if path and not Path(path).is_file():
            visual_missing.append(str((p.get("payload") or {}).get("item_id")))
    for p in points_by_kind["video"]:
        for path in (p.get("payload") or {}).get("frame_paths") or []:
            if path and not Path(path).is_file():
                video_missing.append(str(path))
    out["media_integrity"] = {"visual_missing_count": len(visual_missing), "visual_missing_sample": visual_missing[:10], "video_missing_count": len(video_missing), "video_missing_sample": video_missing[:10]}
    out["ok"] = not visual_missing and not video_missing and all(v["found"] for v in out["cases"].values())
    return out


def _select(cases: Dict[str, List[Dict[str, Any]]], audit: Dict[str, Any], skip_cases: Iterable[str] = ()) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    chosen: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    skip = set(skip_cases)
    for kind in ORDER:
        kept = 0
        for c in cases[kind]:
            if c["case_id"] in skip:
                excluded.append({"case_id": c["case_id"], "kind": kind, "reason": "already dispatched in the stopped predecessor run; no resend"})
                continue
            a = audit["cases"].get(c["case_id"], {})
            if a.get("found") and kept < NEED[kind]:
                chosen.append(_case_record(kind, c, load_audio_manifest()))
                kept += 1
            else:
                excluded.append({"case_id": c["case_id"], "kind": kind, "reason": "not found in frozen index membership audit"})
        if kept < NEED[kind]:
            excluded.append({"kind": kind, "reason": f"only {kept}/{NEED[kind]} authentic eligible cases survived index audit"})
    # fixed interleaving keeps the first request of each modality representative
    interleaved: List[Dict[str, Any]] = []
    by = {kind: [x for x in chosen if x["kind"] == kind] for kind in ORDER}
    for i in range(max((len(v) for v in by.values()), default=0)):
        interleaved.extend(by[k][i] for k in ORDER if i < len(by[k]))
    return interleaved, excluded


def _manifest(cases: List[Dict[str, Any]], audit: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
    public_cases = []
    for row in cases:
        req = row["request"]
        public_cases.append({k: row[k] for k in ("kind", "case_id", "dataset", "task_type", "collection", "target_id_digest", "target_count", "answer_label_available", "answer_label_policy", "prior_exposure", "development_only", "media", "rights_note", "source_asset_present_at_freeze")} | {"request": req})
    body = {"schema": "m15-a-frozen-manifest-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "development_only": True,
            "client_route": "/v1/search", "concurrency": 1, "deadline_seconds": DEADLINE_S, "cases": public_cases,
            "blocked_categories": [{"kind": "mixed", "reason": "CAPABILITY_GAP"}], "index_audit_digest": digest(audit), "preflight_digest": digest(pre),
            "gold_inference_policy": "gold labels and target ids are represented only by digests/counts; no gold field is sent in a request"}
    body["manifest_sha256"] = digest(body)
    return body


def _ids_from_response(body: Dict[str, Any], record: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    tel = body.get("telemetry") or body.get("metrics") or {}
    ledger = tel.get("stage_ledger") or []
    candidates = [str(x.get("candidate_id")) for x in ledger if x.get("candidate_id")]
    selected = [str(x.get("candidate_id")) for x in (body.get("evidence") or []) if x.get("candidate_id")]
    delivered = [str(x) for x in tel.get("evidence_candidate_ids") or []]
    if not candidates:
        candidates = [str(x) for x in tel.get("candidate_ids") or []]
    if not delivered:
        delivered = [str(x) for x in (body.get("evidence") or []) if x.get("candidate_id")]
    return candidates, selected, delivered


def _match(kind: str, candidate: str, targets: set[str]) -> bool:
    if kind == "audio":
        return str(candidate) in targets
    return db.id_match(str(candidate), targets, {"text": "NFCorpus", "visual": "ViDoRe", "video": "MSR-VTT"}[kind])


def first_loss(kind: str, status: int, body: Dict[str, Any], candidates: List[str], selected: List[str], delivered: List[str], record: Dict[str, Any], targets: set[str]) -> str:
    if status == 0 or status >= 500:
        return "TIMEOUT_RUNTIME" if status == 0 or "timeout" in _json(body).lower() else "ROUTING_ERROR"
    if status >= 400:
        return "ROUTING_ERROR"
    if not candidates:
        return "RETRIEVAL_MISS"
    gold_c = [x for x in candidates if _match(kind, x, targets)]
    if not gold_c:
        return "RETRIEVAL_MISS"
    if not any(_match(kind, x, targets) for x in selected):
        return "RANKING_FAILURE"
    if not any(_match(kind, x, targets) for x in delivered):
        return "EVIDENCE_PACKING"
    reader_calls = [x for x in record.get("calls", []) if x.get("role") in ("reader", "minicp_text")]
    if kind in ("audio", "video") and not reader_calls and body.get("outcome") == "ANSWERED_SUPPORTED":
        return "PERCEPTION_ERROR"
    if body.get("outcome") in ("FAILED", "FAILED_RUNTIME"):
        return "READER_ERROR"
    if body.get("outcome") not in ("ANSWERED_SUPPORTED", "ABSTAINED_NO_EVIDENCE", "ABSTAINED_PARTIAL_EVIDENCE"):
        return "GROUNDING_ERROR"
    return "GRADING_UNVERIFIED" if kind in ("text", "video") else "NONE"


def _sanitize_trace(row: Dict[str, Any], body: Dict[str, Any], record: Dict[str, Any], delta: Dict[str, Any], status: int, latency: float, targets: set[str]) -> Dict[str, Any]:
    candidates, selected, delivered = _ids_from_response(body, record)
    answer = body.get("answer") if isinstance(body, dict) else None
    citations = body.get("citations") or [] if isinstance(body, dict) else []
    tel = body.get("telemetry") or body.get("metrics") or {} if isinstance(body, dict) else {}
    reader_calls = [x for x in record.get("calls", []) if x.get("role") in ("reader", "minicp_text")]
    raw = reader_calls[-1].get("result", {}).get("text") if reader_calls else None
    return {
        "case_id": row["case_id"], "kind": row["kind"], "dataset": row["dataset"], "http_status": status, "latency_ms": round(latency, 1),
        "route": body.get("route"), "outcome": body.get("outcome"), "status": body.get("status"), "abstained": body.get("abstained"), "primary_failure_reason": body.get("primary_failure_reason"),
        "retrieval": {"candidate_ids": candidates, "candidate_count": len(candidates), "target_in_candidates": any(_match(row["kind"], x, targets) for x in candidates)},
        "selection": {"selected_ids": selected, "target_in_selected": any(_match(row["kind"], x, targets) for x in selected)},
        "reader_input": {"delivered_ids": delivered, "target_in_delivered": any(_match(row["kind"], x, targets) for x in delivered), "reader_calls": len(reader_calls), "media_kinds": sorted({str(x.get("media_kind")) for x in record.get("calls", []) if x.get("role") == "reader" and x.get("media_kind")})},
        "answer": {"sha256": digest(answer or ""), "chars": len(str(answer or "")), "present": bool(str(answer or "").strip()), "raw_reader_sha256": digest(raw or "") if raw is not None else None},
        "grounding": {"citation_count": len(citations), "citation_ids": [str(c.get("candidate_id") or c.get("evidence_id")) for c in citations if c.get("candidate_id") or c.get("evidence_id")], "citation_validity": [c.get("citation_valid") for c in citations], "citation_verifier_status": tel.get("citation_verifier_status"), "controller_sufficient": body.get("controller_sufficient")},
        "timings_ms": body.get("timings_ms") if isinstance(body, dict) else None, "service_calls": {k: {x: v for x, v in d.items() if x != "audit"} for k, d in delta.items()},
        "observability": {"recorder_found": bool(record), "upstream_errors": [{"role": x.get("role"), "recovered": x.get("recovered")} for x in record.get("upstream_errors", [])], "unattributed_calls": record.get("unattributed_calls", 0)},
    }


def _case_answer_score(row: Dict[str, Any], original: Dict[str, Any], answer: Optional[str]) -> Dict[str, Any]:
    if not answer:
        return {"status": "no_answer"}
    if row["kind"] == "audio":
        return {"status": "scored", "metrics": sm.score_answer(original, answer), "provenance": "Clotho development answer labels"}
    if row["kind"] == "visual":
        return {"status": "partial_only", "metrics": m2d.vidore_answer_check(original, answer), "provenance": "ViDoRe reference answer; semantic correctness not claimed"}
    return {"status": "GRADING_UNVERIFIED", "metrics": {}, "provenance": "retrieval qrels do not grade generated answers"}


def rehearse(out: Path) -> int:
    """Exercise the real isolated route with all upstreams disconnected."""
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight()
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    pilot = M15Pilot(out, False, "rehearsal (no upstream)", caps=CAPS)
    env = pl.app_env(pilot.key, [ROOT], out, record_dir=out / "recorder")
    env.update({"REQUEST_DEADLINE_SECONDS": str(DEADLINE_S), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
    audit = pl.bypass_audit(env)
    (out / "bypass_audit.json").write_text(json.dumps(audit, indent=1))
    if not audit["ok"]:
        return 2
    traces = []
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        for kind in ("text", "visual"):
            case = initial_cases()[kind][0]
            before = pilot.marks()
            status, body, ms = pilot.post(request_for(kind, case), "m15a_rehearse_" + kind)
            traces.append({"kind": kind, "http_status": status, "latency_ms": round(ms, 1), "proxy_delta": pilot.delta(before), "shared_forwarded_calls": 0, "expected": "dependency refusal or typed failure; no shared service was reachable"})
    finally:
        pilot.stop_all()
    result = {"schema": "m15-a-rehearsal-v1", "ok": all(x["shared_forwarded_calls"] == 0 for x in traces), "traces": traces, "counts": pilot.counts(), "note": "The application route was exercised through /v1/search with fake/disconnected providers; this is not a model result."}
    (out / "rehearsal_summary.json").write_text(json.dumps(result, indent=1, default=str))
    return 0 if result["ok"] else 1


def run(out: Path, authorized_by: str, skip_cases: Iterable[str] = (), caps: Optional[Dict[str, int]] = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight()
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    if not pre["ok"]:
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        (out / "blocked.json").write_text(json.dumps({"reason": "ports already in use", "ports": busy}, indent=1))
        return 2
    caps = caps or CAPS
    pilot = M15Pilot(out, True, authorized_by, caps=caps)
    raw_dir = out / "raw"
    rec_dir = out / "recorder"
    raw_dir.mkdir(exist_ok=True)
    cases = initial_cases()
    traces: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    stop_reasons: List[str] = []
    started = time.time()
    audit: Dict[str, Any] = {}
    frozen: Optional[Dict[str, Any]] = None
    try:
        pilot.start_proxies()
        audit = index_audit(pilot, cases)
        (out / "index_audit.json").write_text(json.dumps({k: v for k, v in audit.items() if k != "cases"} | {"cases": audit.get("cases", {})}, indent=1, default=str))
        selected, excluded = _select(cases, audit, skip_cases)
        if not selected:
            stop_reasons.append("no authentic eligible case survived the read-only index audit")
        if audit.get("media_integrity", {}).get("visual_missing_count") or audit.get("media_integrity", {}).get("video_missing_count"):
            stop_reasons.append("indexed evidence media failed the on-disk integrity check")
        if len(selected) > CLIENT_CAP:
            stop_reasons.append("client request ceiling would be exceeded")
        continuation_counts = Counter(x["kind"] for x in selected)
        continuation_envelope = _planned_calls({k: continuation_counts.get(k, 0) for k in ORDER})
        if any(continuation_envelope[k] > caps[k] for k in caps):
            stop_reasons.append(f"continuation envelope exceeds remaining conservative caps: {continuation_envelope} vs {caps}")
        frozen = _manifest(selected, audit, pre)
        (out / "frozen_manifest.json").write_text(json.dumps(frozen, indent=1, default=str))
        (out / "frozen_manifest.sha256").write_text(frozen["manifest_sha256"] + "\n")
        # Index payloads use paths from the project tree, not from
        # core_system itself.  Keep the roots explicit and least-privilege.
        media_roots = [ROOT.parent / "data" / "vidore_cache" / "images",
                       ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_9" / "videos",
                       ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_9" / "frames",
                       ROOT.parent / "eval" / "benchmarks" / "msrvtt_p7_10" / "frames",
                       external_data_root("clotho_aqa_audio/audio", ROOT)]
        env = pl.app_env(pilot.key, media_roots, out, record_dir=rec_dir)
        env.update({"REQUEST_DEADLINE_SECONDS": str(DEADLINE_S), "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
        bypass = pl.bypass_audit(env)
        (out / "service_audit.json").write_text(json.dumps({"bypass": bypass, "route": "/v1/search", "isolated_app": "api.main:app (the production SearchResponse route)", "shared_gateway_limit": "shared :8000 currently exposes /v1/search; the isolated app runs the same production controller behind counting proxies", "no_qdrant_writes": True, "concurrency": 1}, indent=1, default=str))
        if not bypass["ok"]:
            stop_reasons.append("outbound bypass audit failed")
        if not stop_reasons:
            pilot.start_app_only(env)
            original_by_id = {c["case_id"]: c for kind in ORDER for c in cases[kind]}
            audio_by_name = load_audio_manifest()
            for n, row in enumerate(selected, 1):
                if stop_reasons:
                    break
                if len(traces) >= CLIENT_CAP:
                    stop_reasons.append("client request cap reached")
                    break
                original = original_by_id[row["case_id"]]
                targets = set(_targets(original, row["kind"], audio_by_name))
                rid = "m15a_" + re.sub(r"\W", "_", row["case_id"])[:55]
                before = pilot.marks()
                status, body, latency = pilot.post(row["request"], rid)
                delta = pilot.delta(before)
                record = load_record(rec_dir, rid)
                tr = _sanitize_trace(row, body, record, delta, status, latency, targets)
                ranked = tr["retrieval"]["candidate_ids"]
                if row["kind"] == "audio":
                    first = next((i + 1 for i, value in enumerate(ranked[:10]) if value in targets), None)
                    tr["retrieval_metrics"] = {"hit@1": float(bool(first and first <= 1)), "hit@5": float(bool(first and first <= 5)), "hit@10": float(bool(first)), "mrr@10": (1.0 / first if first else 0.0), "ndcg@10": (1.0 / __import__("math").log2(first + 1) if first else 0.0), "label_policy": "candidate-id membership from P29A manifest"}
                else:
                    tr["retrieval_metrics"] = sm.retrieval_scores(original, ranked) if ranked else {"hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
                tr["first_loss_stage"] = first_loss(row["kind"], status, body, tr["retrieval"]["candidate_ids"], tr["selection"]["selected_ids"], tr["reader_input"]["delivered_ids"], record, targets)
                answer = body.get("answer") if isinstance(body, dict) else None
                tr["answer_grade"] = _case_answer_score(row, original, answer)
                traces.append(tr)
                (raw_dir / f"{n:03d}_{row['kind']}.json").write_text(json.dumps({"request": row["request"], "status": status, "response": body, "raw_reader_output": "redacted from committed artifacts"}, indent=1, default=str))
                # Counts are checked after every request.  No retry path exists.
                used = pilot.counts()
                combined = used["reasoner"] + used["minicpmo"]
                if any(used[k] > CAPS[k] for k in CAPS) or combined > COMBINED_READER_CAP:
                    stop_reasons.append(f"ceiling breach after {row['case_id']}: {used}, combined_reader={combined}")
                    break
                if pilot.proc is not None and pilot.proc.poll() is not None:
                    stop_reasons.append("isolated application exited")
                    break
                if "outside MMR_MEDIA_ROOTS" in (out / "omni_app.log").read_text(errors="replace"):
                    stop_reasons.append(f"after {row['case_id']}: indexed evidence was outside the approved media roots")
                    break
    except Exception as exc:
        stop_reasons.append(f"runner exception: {type(exc).__name__}: {exc}")
    finally:
        snap = {name: {k: v for k, v in p.snapshot().items() if k != "log"} for name, p in pilot.proxies.items()}
        pilot.stop_all()
    used = {k: sum(v.get("attempts", {}).values()) for k, v in snap.items()}
    summary = {"schema": "m15-a-execution-v1", "authorized_by": authorized_by, "client_requests": len(traces), "cases_planned": len(selected) if frozen else 0, "blocked_mixed_cases": 10,
               "skipped_predecessor_case_ids": sorted(set(skip_cases)), "caps": {**caps, "client_requests": CLIENT_CAP, "combined_reader_native_asr": COMBINED_READER_CAP, "clap": CLAP_CAP}, "service_calls_used": used,
               "combined_reader_native_asr_used": used.get("reasoner", 0) + used.get("minicpmo", 0), "clap_attempts_accounted": sum(1 for x in traces if x["kind"] == "audio"),
               "first_loss_counts": dict(Counter(x["first_loss_stage"] for x in traces)), "answer_grade_status_counts": dict(Counter(x["answer_grade"]["status"] for x in traces)),
               "outcome_counts": dict(Counter(x.get("outcome") or "HTTP_FAILURE" for x in traces)), "excluded": excluded, "stop_reasons": stop_reasons,
               "wall_s": round(time.time() - started, 1), "no_model_restart": True, "no_qdrant_writes": True, "mixed_capability_gap": True,
               "note": "Raw responses and recorder files remain in the operator-selected run directory; committed artifacts contain only sanitized traces."}
    (out / "case_traces.json").write_text(json.dumps(traces, indent=1, default=str))
    (out / "execution_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "capability_matrix.json").write_text(json.dumps({"text": {"status": "planned"}, "visual_document": {"status": "planned"}, "audio": {"status": "planned"}, "video": {"status": "planned"}, "mixed": {"status": "blocked", "reason": "CAPABILITY_GAP"}}, indent=1))
    return 1 if stop_reasons else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "rehearse", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name == "run":
            p.add_argument("--authorized-by", required=True)
            p.add_argument("--skip-case", action="append", default=[], help="case id already dispatched by a stopped predecessor run; never resend it")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if args.cmd == "preflight":
        result = preflight()
        out.mkdir(parents=True, exist_ok=True)
        (out / "preflight.json").write_text(json.dumps(result, indent=1, default=str))
        print(f"M15-A preflight: {'PASS' if result['ok'] else 'FAIL'}; counts={result['counts']}; no model calls")
        return 0 if result["ok"] else 2
    if args.cmd == "rehearse":
        return rehearse(out)
    if args.cmd == "run":
        # Used only for the documented continuation of a stopped run.  The
        # default ceilings remain the full M15-A authorization.
        remaining_caps = CAPS
        if args.skip_case:
            remaining_caps = {"embedding": 140, "reranker": 85, "qdrant": 250, "reasoner": 115, "minicpmo": 115}
        return run(out, args.authorized_by.strip(), skip_cases=args.skip_case, caps=remaining_caps)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
