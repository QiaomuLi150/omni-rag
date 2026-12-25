"""M2-B Stage 2: the 32 predetermined retrieval-only DEV requests through the isolated omni app (recorder on) behind hard-capped counting proxies.

    python -m bench.omni_stage2 preflight [--out DIR]                     # offline: the 32 exact cases, files, scopes, labels, index/corpus consistency, budget fit
    python -m bench.omni_stage2 rehearse  [--out DIR]                     # the harness with NO upstream (everything refused): proves capture, caps and the guard
    python -m bench.omni_stage2 run --authorized-by NAME [--out DIR]       # LIVE: the owner's M2-B authorization; caps are constants

Stack and safeguards are those of ``bench.omni_pilot`` (own process on a loopback port, API key, outbound guard limited to the proxy ports, CUDA hidden, HF offline, Qdrant read-only), with these caps:
embedding 48, reranker 80, Qdrant reads 120 (writes impossible), Qwen generation 0, MiniCPM-o 0.  A zero-cap service has no upstream: any contact is refused, flagged as a breach and ends the run.
Concurrency 1; one attempt per case; no retry.  The first six requests are one case per dataset; usage so far is projected over all 32 and the run stops before the rest if the projection exceeds a cap.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import dev_bench as db  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench import omni_smoke as sm  # noqa: E402

CAPS2 = {"embedding": 48, "reranker": 80, "qdrant": 120, "reasoner": 0, "minicpmo": 0}
STAGE2_ROWS = ("TXT-RET-NFC", "TXT-RET-SCI", "TXT-RET-FIQ", "IMG-RET-COCO", "IMG-RET-VID", "VID-RET-MSR")
MEASURED_PER_REQUEST = {"embedding": 1, "reranker": 2, "qdrant": 3, "reasoner": 0, "minicpmo": 0}          # maxima over the two retrieval requests of the Stage 0-1 pilot
INDEX_COUNTS = {"NFCorpus": ("p30c_nfcorpus_v1", 3128), "SciFact": ("p30c_scifact_v1", 283), "FiQA": ("p30c_fiqa_v1", 1037)}
EMBED_DIM = 2048


def stage2_cases(only_rows: Optional[Tuple[str, ...]] = None, only_cases: Optional[Tuple[str, ...]] = None) -> List[Tuple[sm.Row, Dict[str, Any], Dict[str, Any]]]:
    rows = {r.id: r for r in sm.MATRIX}
    out = []
    for rid in (only_rows or STAGE2_ROWS):
        r = rows[rid]
        for c in sm.select(r.dataset, r.offset, r.n):
            if not only_cases or c["case_id"] in only_cases:
                out.append((r, c, sm.build_request(r, c, "production")))
    return out


def run_order(cases: List[Tuple[sm.Row, Dict[str, Any], Dict[str, Any]]]) -> List[int]:
    """Round 1: the first case of each dataset; then the rest in plan order."""
    first, seen = [], set()
    for i, (r, c, _) in enumerate(cases):
        if r.id not in seen:
            seen.add(r.id)
            first.append(i)
    return first + [i for i in range(len(cases)) if i not in first]


# ------------------------------------------------------------------------------------------------- preflight
def preflight(only_rows: Optional[Tuple[str, ...]] = None, caps: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    caps = caps or CAPS2
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    cases = stage2_cases(only_rows)
    plan = json.loads((ROOT / "docs" / "sdd" / "omni" / "smoke_plan.json").read_text())
    planned = {r["id"]: r for r in plan["rows"]}
    reg = json.loads((ROOT / "config" / "corpus_registry.json").read_text())["scopes"]
    reservation = json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text())
    manifest = json.loads((db.BENCH_DIR / "corpus_manifest.json").read_text())
    corpus_ids = {x["corpus_id"] for x in manifest}
    per_ds = Counter(x["dataset_name"] for x in manifest)
    add(f"{32 if not only_rows else sum(r.n for r in sm.MATRIX if r.id in only_rows)} cases selected", len(cases) == (32 if not only_rows else sum(r.n for r in sm.MATRIX if r.id in only_rows)), len(cases))
    by_row: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for r, c, q in cases:
        by_row[r.id].append((c, q))
    for rid in (only_rows or STAGE2_ROWS):
        p = planned[rid]
        got = [c["case_id"] for c, _ in by_row[rid]]
        add(f"{rid}: case ids equal the predetermined plan ({len(got)})", got == p["case_ids"], got[:2])
        add(f"{rid}: requests equal the planned requests (sha256)", [sm.req_hash(q) for _, q in by_row[rid]] == p["request_sha256"])
    ds_roles = {}
    for r, c, q in cases:
        add(f"{c['case_id']}: retrieval-only, no attachment, label present, no gold in request, not FINAL",
            q.get("retrieval_only") is True and not any(q.get(k) for k in ("image", "audio", "video")) and sm.scorable(c) and not sm.leak_check(c, q)["errors"]
            and c["case_id"] not in reservation.get("reserved_case_ids", []) and c["original_source_id"] not in reservation.get("reserved_source_ids", []))
        add(f"{c['case_id']}: every gold id is in corpus_manifest", all(i in corpus_ids for i in c["relevant_corpus_ids"]), len(c["relevant_corpus_ids"]))
        e = reg.get(q.get("corpus_scope") or "")
        ds_roles[r.dataset] = {"scope": q.get("corpus_scope"), "collection": (e or {}).get("collection_name"), "modality": (e or {}).get("modality")}
        add(f"{c['case_id']}: scope {q.get('corpus_scope')!r} selectable and explicit-only", bool(e) and e["request_selectable"] and e["authorization_mode"] == "explicit_scope_only")
    for ds, (coll, n) in INDEX_COUNTS.items():
        man = json.loads((ROOT / "data" / "indices" / coll / "manifest.json").read_text())
        add(f"{ds}: index {coll} was built from corpus_manifest (indexed {man['indexed_points']} == manifest {per_ds[ds]})", man["indexed_points"] == per_ds[ds] == n and man["source_dataset"] == ds)
    for k, v in MEASURED_PER_REQUEST.items():
        add(f"projected {k} ({v * len(cases)}) fits the cap ({caps[k]}) at the pilot's measured per-request maximum", v * len(cases) <= caps[k], {"per_request": v})
    add("Qwen and MiniCPM-o have cap 0 (no upstream)", caps["reasoner"] == 0 and caps["minicpmo"] == 0)
    note = {"corpus_note": "the p30c text collections hold only the DEV corpus_manifest documents (the union of the DEV queries' relevant documents, 3,128 / 283 / 1,037), so other queries' relevant documents are the distractors; "
                           "the MSR-VTT retrieval corpus has 30 videos, the COCO one 650 images"}
    return {"checks": checks, "ok": all(c["ok"] for c in checks), "caps": caps, "datasets": ds_roles, "n_cases": len(cases), **note}


# ------------------------------------------------------------------------------------------------- per-case analysis
def id_shape(x: str) -> str:
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", db.scored_identity(x, "")))


def lenient_hit(ranked: List[str], case: Dict[str, Any]) -> bool:
    """Evaluation cross-check: some top-5 id equals a gold id when both are reduced to lower-case alphanumerics after the last ':' / '_seg_' / 'vidore_' prefix."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).split(":")[-1].split("_seg_")[0].lower().replace("vidore_", ""))
    gold = {norm(g) for g in case["relevant_corpus_ids"]}
    return any(norm(r) in gold for r in ranked[:5])


def gold_trace(case: Dict[str, Any], cands: List[Dict[str, Any]], selected: List[str]) -> List[Dict[str, Any]]:
    ds, targets = case["dataset_name"], db.canonical_targets(case)
    sel = set(selected or [])
    out = []
    for pos, c in enumerate(cands, 1):
        if db.id_match(c["candidate_id"], targets, ds):
            out.append({"candidate_id": c["candidate_id"], "final_position_in_ledger": pos, "first_stage_rank": c.get("first_stage_rank"), "rrf_rank": c.get("rrf_rank"), "first_stage_ranks": c.get("first_stage_ranks"),
                        "first_stage_scores": c.get("first_stage_scores"), "reranker_rank": c.get("reranker_rank"), "reranker_score": c.get("reranker_score"), "selected": c["candidate_id"] in sel})
    return out


def classify(case: Dict[str, Any], rec: Dict[str, Any], recorder_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Failure category (1 mapping, 2 query embedding, 3 first-stage miss, 4 rerank/selection loss, 5 scoring/eval, 6 runtime) for a case whose top-5 holds no gold; ``hit@5`` otherwise."""
    if not rec["ok"]:
        return {"result": "failure", "category": 6, "label": "runtime or service failure", "evidence": rec["error"]}
    cands = rec["candidates"]
    ids = [c["candidate_id"] for c in cands]
    ds, targets = case["dataset_name"], db.canonical_targets(case)
    top5 = ids[:5]
    if any(db.id_match(i, targets, ds) for i in top5):
        return {"result": "hit@5", "category": None, "evidence": {"gold_in_top5": True}}
    emb = [c for c in recorder_calls if c["role"] == "embed"]
    failed_emb = [c for c in emb if c.get("error")]
    if failed_emb:                                      # the controller answered 200 / abstained although the embedding call failed: a service failure masked as an empty retrieval
        return {"result": "failure", "category": 6, "label": "runtime or service failure (embedding call failed; reported as an empty retrieval, not as an error)", "evidence": [c["error"] for c in failed_emb]}
    bad_vec = [{"dim": (c.get("result") or {}).get("dimension"), "zero_or_nan": (c.get("result") or {}).get("any_zero_or_nan")} for c in emb
               if (c.get("result") or {}).get("any_zero_or_nan") or (c.get("result") or {}).get("dimension") != EMBED_DIM]
    if not emb or bad_vec:
        return {"result": "failure", "category": 2, "label": "query embedding failure" if bad_vec else "no embedding call observed", "evidence": bad_vec or "recorder saw no embedding call"}
    if lenient_hit(ids, case):
        return {"result": "failure", "category": 5, "label": "scoring/evaluation error", "evidence": "a top-5 id equals a gold id after lenient normalisation but the metric did not match it"}
    shapes_c, shapes_g = {id_shape(i) for i in ids}, {id_shape(g) for g in case["relevant_corpus_ids"]}
    in_cand = gold_trace(case, cands, rec["selected_ids"])
    if not in_cand:
        if not (shapes_c & shapes_g):
            return {"result": "failure", "category": 1, "label": "index/corpus mapping problem (id namespaces differ)", "evidence": {"candidate_shapes": sorted(shapes_c)[:4], "gold_shapes": sorted(shapes_g)[:4]}}
        return {"result": "failure", "category": 3, "label": "first-stage retrieval miss (no gold among the candidates handed to the reranker)",
                "evidence": {"n_candidates": len(ids), "gold_count": len(case["relevant_corpus_ids"]), "id_namespace_consistent": True,
                             "note": "the gold ids are in corpus_manifest and the index was built from it; whether the corpus holds the gold item under this id was not looked up in Qdrant"}}
    best_first = min((g["rrf_rank"] if g["rrf_rank"] is not None else g["first_stage_rank"] or 10 ** 6) for g in in_cand)
    if best_first > 5:
        return {"result": "failure", "category": 3, "label": "first-stage retrieval weak (gold is a candidate but only at first-stage rank > 5; reranking cannot be blamed)", "evidence": in_cand}
    return {"result": "failure", "category": 4, "label": "reranking or selection loss (gold was in the first-stage top 5 and is not in the final top 5)", "evidence": in_cand}


def load_record(directory: Path, request_id: str) -> Dict[str, Any]:
    f = directory / (re.sub(r"[^A-Za-z0-9_.-]", "_", request_id)[:80] + ".json")
    return json.loads(f.read_text()) if f.is_file() else {}


def first_stage_scores(case: Dict[str, Any], cands: List[Dict[str, Any]]) -> Dict[str, float]:
    """The same metrics for the first-stage order (RRF rank), to show what reranking and selection did."""
    order = sorted(cands, key=lambda c: (c.get("rrf_rank") if c.get("rrf_rank") is not None else c.get("first_stage_rank") or 10 ** 6))
    return sm.retrieval_scores(case, [c["candidate_id"] for c in order])


# ------------------------------------------------------------------------------------------------- the run
def run(out: Path, live: bool, authorized_by: str, caps: Optional[Dict[str, int]] = None, only_rows: Optional[Tuple[str, ...]] = None, extra_roots: Tuple[str, ...] = (),
        only_cases: Optional[Tuple[str, ...]] = None) -> int:
    """``caps`` / ``only_rows`` / ``extra_roots`` exist for a documented re-run of some rows within what is left of the authorised totals; the defaults are the authorised first run."""
    caps = caps or CAPS2
    out.mkdir(parents=True, exist_ok=True)
    pre = preflight(only_rows, caps) if not only_cases else {"ok": True, "checks": [], "note": "subset re-run: the full preflight passed for these cases in the first run", "n_cases": len(only_cases)}
    (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
    if not pre["ok"]:
        print("PREFLIGHT FAILED:", [c for c in pre["checks"] if not c["ok"]][:5])
        return 2
    busy = [p for p in list(pl.PROXY_PORTS.values()) + [pl.APP_PORT] if not pl.port_free(p)]
    if busy:
        print("ports already in use, not starting:", busy)
        return 2
    cases = stage2_cases(only_rows, only_cases)
    pilot = pl.Pilot(out, live, authorized_by, caps=caps)
    rec_dir = out / "recorder"
    env = pl.app_env(pilot.key, [], out, record_dir=rec_dir)
    env["MMR_MEDIA_ROOTS"] = ":".join([str(db.BENCH_DIR), *extra_roots])             # no attachment is sent; BUT the gateway drops corpus media paths outside these roots (see the MSR-VTT frames finding)
    audit = pl.bypass_audit(env)
    (out / "bypass_audit.json").write_text(json.dumps(audit, indent=1))
    if not audit["ok"]:
        print("BYPASS AUDIT FAILED:", audit)
        return 2
    watch, gpu_pre, abort, reasons = None, None, threading.Event(), []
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
    started = time.time()
    order = run_order(cases)
    try:
        pilot.start_app(env)
        for n, i in enumerate(order):
            row, case, req = cases[i]
            if pilot.stop_reasons or abort.is_set():
                break
            if n == len({r.id for r, _, _ in cases}):                                  # round 1 done: project usage over all cases
                used = pilot.counts()
                proj = {k: round(used[k] / n * len(cases), 1) for k in used}
                over = {k: (proj[k], caps[k]) for k in used if proj[k] > caps[k]}
                (out / "projection_after_round1.json").write_text(json.dumps({"used": used, "projected_for_all": proj, "caps": caps, "over": over}, indent=1))
                if over:
                    pilot.stop_reasons.append(f"projected usage over a cap after round 1: {over}")
                    break
            rid = "s2_" + re.sub(r"\W", "_", case["case_id"])[:50]
            before = pilot.marks()
            status, js, ms = pilot.post(req, rid)
            delta = pilot.delta(before)
            tr = pl.trace_record(row, case, req, status, js, ms, delta)
            record = load_record(rec_dir, rid)
            calls = record.get("calls", [])
            tr["recorder"] = {"found": bool(record), "n_calls": len(calls), "modalities": (js.get("modalities") if tr["ok"] else None), "rerank_passes": record.get("rerank_passes"),
                              "unattributed_calls": record.get("unattributed_calls"), "embed_calls": [{k: c.get(k) for k in ("endpoint", "wall_ms", "error", "args", "result")} for c in calls if c["role"] == "embed"]}
            tr["rerank_score_by_candidate"] = (js.get("evidence") or {}).get("rerank_score_by_candidate") if tr["ok"] else None
            tr["gold_trace"] = gold_trace(case, tr["candidates"], tr["selected_ids"] or [])
            tr["first_stage_order_scores"] = first_stage_scores(case, tr["candidates"]) if tr["ok"] and tr["candidates"] else None
            tr["gold_ids"] = case["relevant_corpus_ids"]
            tr["gold_judged_relevant_count"] = len(case["relevant_corpus_ids"])
            tr["classification"] = classify(case, tr, calls)
            tr["answer_returned"], tr["citations"] = tr.get("answer_returned"), tr.get("citations")
            traces.append(tr)
            (out / f"raw_{n + 1:02d}_{row.id}.json").write_text(json.dumps({"request": req, "http_status": status, "response": js}, default=str))
            problems = pilot.breached()
            if problems:
                pilot.stop_reasons.append(f"after {case['case_id']}: " + "; ".join(problems))
            if abort.is_set():
                pilot.stop_reasons.append("GPU guard: " + "; ".join(reasons))
            if pilot.proc.poll() is not None:
                pilot.stop_reasons.append("the omni app process exited")
            print(f"{n + 1:2d} {row.dataset:8s} HTTP {status} {tr['classification']['result']:8s} {ms:7.0f} ms " + ",".join(f"{k}:{d['calls']}" for k, d in delta.items() if d["calls"]), flush=True)
    finally:
        if watch is not None:
            watch.stop_flag.set()
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    log = (out / "omni_app.log").read_text()
    summary = {"authorized_by": authorized_by, "live": live, "caps": caps, "media_roots": env["MMR_MEDIA_ROOTS"], "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "proxy_snapshots": snap, "stop_reasons": pilot.stop_reasons,
               "wall_s": round(time.time() - started, 1), "run_order": [cases[i][1]["case_id"] for i in order], "bypass_audit": audit, "gpu_preflight": gpu_pre, "gpu_watch": watch.summary() if watch else None,
               "app_log_guard_refusals": log.count("refused by MMR_OUTBOUND_ALLOW_PORTS"), "app_log_tracebacks": log.count("Traceback"), "app_log_media_outside_roots": log.count("outside MMR_MEDIA_ROOTS"), "recorder_dir_mode": oct((rec_dir.stat().st_mode & 0o777)) if rec_dir.exists() else None,
               "traces": traces}
    summary["datasets"] = summarize(traces)
    (out / "stage2_traces.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used:", summary["totals_used"], "caps:", caps, "stop:", pilot.stop_reasons or "none")
    return 1 if pilot.stop_reasons else 0


# ------------------------------------------------------------------------------------------------- aggregation
def pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 1)


def summarize(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by[t["dataset"]].append(t)
    for ds, ts in by.items():
        scored = [t["scoring"]["retrieval"] for t in ts if t["scoring"]["retrieval"]]
        names = ["hit@1", "hit@5", "hit@10", "hit@20", "mrr@10", "ndcg@10_graded", "recall@10"]
        fs = [t["first_stage_order_scores"] for t in ts if t.get("first_stage_order_scores")]
        lat = [t["timings_ms"]["client_total"] for t in ts]
        out[ds] = {"n": len(ts), "completed": sum(t["ok"] for t in ts), "metrics_mean": {k: round(statistics.fmean(s[k] for s in scored), 4) for k in names} if scored else None,
                   "first_stage_order_mean": {k: round(statistics.fmean(s[k] for s in fs), 4) for k in ("hit@1", "hit@5", "mrr@10", "ndcg@10_graded")} if fs else None,
                   "latency_ms": {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "max": round(max(lat), 1) if lat else None, "mean": round(statistics.fmean(lat), 1) if lat else None},
                   "results": dict(Counter(t["classification"]["result"] if t["classification"]["category"] is None else f"failure/{t['classification']['category']}" for t in ts)),
                   "judged_relevant_per_query": {"min": min(t["gold_judged_relevant_count"] for t in ts), "max": max(t["gold_judged_relevant_count"] for t in ts)}}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "rehearse", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--authorized-by", required=True)
            p.add_argument("--rows", default="", help="documented re-run of these rows only (comma-separated matrix ids)")
            p.add_argument("--caps", default="", help="caps for a re-run, e.g. embedding=16,reranker=44,qdrant=71 (must not exceed what is left of the authorised totals)")
            p.add_argument("--extra-roots", default="", help="extra media roots, colon-separated")
            p.add_argument("--cases", default="", help="re-run only these case ids (comma-separated)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_stage2_{a.cmd}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "preflight":
        pre = preflight()
        (out / "preflight.json").write_text(json.dumps(pre, indent=1, default=str))
        bad = [c for c in pre["checks"] if not c["ok"]]
        print(f"{len(pre['checks']) - len(bad)}/{len(pre['checks'])} checks ok;", "caps", pre["caps"])
        for c in bad:
            print("FAIL", c["check"], c["detail"])
        return 0 if pre["ok"] else 2
    if a.cmd == "rehearse":
        return run(out, live=False, authorized_by="rehearsal (no upstream)")
    if not a.authorized_by.strip():
        ap.error("--authorized-by must name the authorizing person")
    caps = dict(CAPS2)
    for item in filter(None, a.caps.split(",")):
        k, v = item.split("=")
        if int(v) > CAPS2[k]:
            ap.error(f"cap for {k} exceeds the authorised total")
        caps[k] = int(v)
    return run(out, live=True, authorized_by=a.authorized_by, caps=caps, only_rows=tuple(x for x in a.rows.split(",") if x) or None, extra_roots=tuple(x for x in a.extra_roots.split(":") if x),
               only_cases=tuple(x for x in a.cases.split(",") if x) or None)


if __name__ == "__main__":
    raise SystemExit(main())
