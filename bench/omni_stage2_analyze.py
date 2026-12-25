"""Offline analysis of the saved Stage 2 runs (no service is contacted): consolidated 32-case results, dataset metrics, latency distributions, pass-specific rerank diagnostics and failure classification.

    python -m bench.omni_stage2_analyze --run1 DIR --run2 DIR --run3 DIR --out FILE

run1 = the 32 authorised cases; run2 / run3 = the documented MSR-VTT re-runs.  Consolidation rule for MSR-VTT: a case run in run3 uses run3 (every candidate had its frames); the others use run2 and are flagged
``partial_frames`` (some candidates' frames were outside the media roots).  run1's MSR-VTT rows are kept in the file but excluded from the consolidated metrics (frames missing for every candidate).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench import dev_bench as db
from bench import omni_smoke as sm
from bench import omni_stage2 as s2


def load(d: str) -> Dict[str, Any]:
    return json.loads((Path(d) / "stage2_traces.json").read_text())


def pct(xs: List[float], q: float) -> Optional[float]:
    return s2.pct(xs, q)


def dist(xs: List[float]) -> Dict[str, Any]:
    return {"n": len(xs), "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "max": round(max(xs), 1) if xs else None, "mean": round(statistics.fmean(xs), 1) if xs else None}


def best_rank(gold_trace: List[Dict[str, Any]], key: str) -> Optional[int]:
    vals = [g[key] for g in gold_trace if g.get(key) is not None]
    return min(vals) if vals else None


def consolidate(r1: Dict[str, Any], r2: Dict[str, Any], r3: Dict[str, Any]) -> List[Dict[str, Any]]:
    run3 = {t["case_id"]: t for t in r3["traces"]}
    run2 = {t["case_id"]: t for t in r2["traces"]}
    out = []
    for t in r1["traces"]:
        if t["dataset"] != "MSR-VTT":
            out.append({**t, "source_run": "run1", "frames": "n/a"})
        elif t["case_id"] in run3:
            out.append({**run3[t["case_id"]], "source_run": "run3", "frames": "complete (20/20 candidates with frames)"})
        elif t["case_id"] in run2:
            out.append({**run2[t["case_id"]], "source_run": "run2", "frames": "partial_frames"})
    return out


def rerank_rows(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in traces:
        for p in (t["recorder"]["rerank_passes"] or []):
            sc = [o["score"] for o in p["output_order"]]
            tx = [c["text_chars"] for c in p["input_candidates"]]
            agg[f"{t['dataset']} pass {p['pass']}"].append({"n_input": p["n_input"], "images_sent": sum(c["image_sent"] for c in p["input_candidates"]), "declared": sorted({str(c["modality_declared"]) for c in p["input_candidates"]}),
                                                           "score_min": min(sc), "score_max": max(sc), "spread": max(sc) - min(sc), "text_chars_median": statistics.median(tx), "wall_ms": p["wall_ms"], "degraded": p["degraded"]})
    out = {}
    for k, v in agg.items():
        out[k] = {"passes": len(v), "n_input": sorted({x["n_input"] for x in v}), "images_sent_min_max": [min(x["images_sent"] for x in v), max(x["images_sent"] for x in v)], "declared_modality": v[0]["declared"],
                  "score_min_mean": round(statistics.fmean(x["score_min"] for x in v), 3), "score_max_mean": round(statistics.fmean(x["score_max"] for x in v), 3), "score_spread_mean": round(statistics.fmean(x["spread"] for x in v), 3),
                  "text_chars_median": v[0]["text_chars_median"], "wall_ms": dist([x["wall_ms"] for x in v]), "any_degraded": any(x["degraded"] for x in v)}
    return out


def vidore_pass_mix(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    """In the 2-pass ViDoRe ledgers: does a pass-1 score of a non-leader exceed a pass-2 score of a leader (i.e. are the ledger's scores mixed across passes)?"""
    n, mixed = 0, 0
    for t in traces:
        by = t.get("rerank_score_by_candidate") or {}
        lead = [e["passes"]["2"]["score"] if "2" in e["passes"] else None for e in by.values()]
        lead = [x for x in lead if x is not None]
        non = [e["passes"]["1"]["score"] for e in by.values() if "2" not in e["passes"] and "1" in e["passes"]]
        if lead and non:
            n += 1
            mixed += int(max(non) > min(lead))
    return {"two_pass_requests": n, "ledger_scores_not_monotone_across_pass_boundary": mixed}


def _frames(t: Dict[str, Any]) -> Dict[str, Any]:
    ps = (t.get("recorder") or {}).get("rerank_passes") or []
    p = ps[0] if ps else {"input_candidates": []}
    n, sent = len(p["input_candidates"]), sum(c["image_sent"] for c in p["input_candidates"])
    return {"candidates": n, "with_frames": sent, "status": "complete" if n and sent == n else ("none" if sent == 0 else "partial")}


def reconcile_msrvtt(r1: Dict[str, Any], r2: Dict[str, Any], r3: Dict[str, Any], logs: Dict[str, str]) -> Dict[str, Any]:
    """Which MSR-VTT results had complete frames, which partial, which none, from the recorded rerank passes (images actually sent to the reranker), per run.  The baseline is the COMPLETE-frame set only;
    partial-frame results are reported beside it and run 1 is excluded; nothing is averaged across the three."""
    def row(run: str, t: Dict[str, Any]) -> Dict[str, Any]:
        r = t["scoring"]["retrieval"] or {}
        return {"run": run, "case_id": t["case_id"], "frames": _frames(t), "hit@1": r.get("hit@1"), "hit@5": r.get("hit@5"), "mrr@10": r.get("mrr@10"), "ndcg@10_graded": r.get("ndcg@10_graded"),
                "first_stage_hit@1": (t.get("first_stage_order_scores") or {}).get("hit@1")}

    rows = {name: [row(name, t) for t in r["traces"] if t["dataset"] == "MSR-VTT"] for name, r in (("run1", r1), ("run2", r2), ("run3", r3))}
    mean = lambda xs, k: round(statistics.fmean(x[k] for x in xs), 3) if xs else None
    sets = {"complete_frames_run3": rows["run3"], "partial_frames_run2_cases_not_rerun": [x for x in rows["run2"] if x["case_id"] not in {y["case_id"] for y in rows["run3"]}]}
    summary = {k: {"n": len(v), "frames": dict(Counter(x["frames"]["status"] for x in v)), **{m: mean(v, m) for m in ("hit@1", "hit@5", "mrr@10", "ndcg@10_graded", "first_stage_hit@1")}} for k, v in sets.items()}
    superseded = [x for x in rows["run2"] if x["case_id"] in {y["case_id"] for y in rows["run3"]}]
    summary["run2_results_of_the_six_cases_later_re-run (superseded by run3, partial frames)"] = {"n": len(superseded), **{m: mean(superseded, m) for m in ("hit@1", "hit@5", "mrr@10", "ndcg@10_graded", "first_stage_hit@1")}}
    summary["run1_excluded_invalid_configuration"] = {"n": len(rows["run1"]), "frames": dict(Counter(x["frames"]["status"] for x in rows["run1"])), **{m: mean(rows["run1"], m) for m in ("hit@1", "hit@5", "mrr@10", "first_stage_hit@1")}}
    return {"rule": "The valid retrieval baseline for MSR-VTT is the complete-frame set (run 3, n=6): every candidate reached the reranker with its frames. Partial-frame results (run 2, the 4 cases not re-run; 17-19 of 20 "
                    "candidates had frames) are reported separately. Run 1 (no frames reached the reranker: MMR_MEDIA_ROOTS excluded the frames) is an invalid configuration and is excluded. The three sets are never averaged together.",
            "frames_measured_from": "images actually sent to the reranker, per recorded rerank pass (recorder), not from the log",
            "app_log_media_outside_roots_warnings": {k: v.count("outside MMR_MEDIA_ROOTS") for k, v in logs.items()}, "summary": summary, "rows": rows,
            "selection_note": "the six cases re-run in run 3 were chosen by LOWEST FRAME COVERAGE in run 2, not by outcome; they are a coverage-selected subset, not a random sample of the 10"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run1", required=True)
    ap.add_argument("--run2", required=True)
    ap.add_argument("--run3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reconcile-out", default=None, help="also write the MSR-VTT frame reconciliation here")
    a = ap.parse_args(argv)
    r1, r2, r3 = load(a.run1), load(a.run2), load(a.run3)
    cons = consolidate(r1, r2, r3)
    cases = {t["case_id"]: c for r, c, q in s2.stage2_cases() for t in [{"case_id": c["case_id"]}]}
    rows = []
    for t in cons:
        c = cases[t["case_id"]]
        cls = s2.classify(c, t, [{"role": "embed", "result": {"dimension": 2048, "any_zero_or_nan": False}}] if t["ok"] else [])       # re-derived from the saved candidates with the final rule
        r = t["scoring"]["retrieval"] or {}
        rows.append({"dataset": t["dataset"], "case_id": t["case_id"], "query": t["query"], "scope": t["scope_sent"], "route": (t["route"] or {}).get("backend_route"), "route_reason": (t["route"] or {}).get("backend_route_reason"),
                     "source_run": t["source_run"], "frames": t["frames"], "judged_relevant": t["gold_judged_relevant_count"], "n_candidates": len(t["candidates"]), "hit@1": r.get("hit@1"), "hit@5": r.get("hit@5"), "mrr@10": r.get("mrr@10"),
                     "ndcg@10_graded": r.get("ndcg@10_graded"), "recall@10": r.get("recall@10"), "best_gold_first_stage_rank": best_rank(t["gold_trace"], "rrf_rank"), "best_gold_final_position": best_rank(t["gold_trace"], "final_position_in_ledger"),
                     "first_stage_hit@1": (t.get("first_stage_order_scores") or {}).get("hit@1"), "result": cls["result"], "category": cls["category"], "label": cls.get("label"), "latency_ms": t["timings_ms"]["client_total"],
                     "backend_ms": {k: v for k, v in ((t["timings_ms"].get("backend") or {}).items()) if k in ("retrieval_total_ms", "reranking_ms", "request_total_ms")}})
    consolidated = s2.summarize([t for t in cons])
    lat_by_service: Dict[str, List[float]] = defaultdict(list)
    calls_by_service: Dict[str, Counter] = defaultdict(Counter)
    for run in (r1, r2, r3):
        for svc, snap in run["proxy_snapshots"].items():
            for e in snap["log"]:
                lat_by_service[f"{svc} {e['method']} {e['path'].split('/')[-1] or '/'}"].append(e["ms"])
            for m, n in snap["attempts"].items():
                calls_by_service[svc][m] += n
    used = {k: sum(r["totals_used"][k] for r in (r1, r2, r3)) for k in r1["totals_used"]}
    passes = rerank_rows([t for t in cons])
    run1_msr = [t for t in r1["traces"] if t["dataset"] == "MSR-VTT"]
    result = {
        "consolidation": "non-MSR-VTT from run1; MSR-VTT: 6 cases from run3 (frames complete) + 4 from run2 (partial frames); run1 MSR-VTT excluded (every frame outside the media roots)", "rows": rows, "datasets": consolidated,
        "service_use": {"cumulative_by_run": {"run1": r1["totals_used"], "run2": r2["totals_used"], "run3": r3["totals_used"]}, "cumulative_total": used, "caps": s2.CAPS2, "calls_by_method": {k: dict(v) for k, v in calls_by_service.items()}},
        "service_latency_ms": {k: dist(v) for k, v in sorted(lat_by_service.items())},
        "request_latency_ms": dist([t["timings_ms"]["client_total"] for t in cons]), "request_latency_by_dataset": {ds: s["latency_ms"] for ds, s in consolidated.items()},
        "rerank_passes": passes, "vidore_pass_mixing": vidore_pass_mix([t for t in cons if t["dataset"] == "ViDoRe"]),
        "run1_msrvtt_invalid": {"n": len(run1_msr), "hit@1": round(statistics.fmean(t["scoring"]["retrieval"]["hit@1"] for t in run1_msr), 3), "hit@5": round(statistics.fmean(t["scoring"]["retrieval"]["hit@5"] for t in run1_msr), 3),
                                "first_stage_hit@1": round(statistics.fmean(t["first_stage_order_scores"]["hit@1"] for t in run1_msr), 3), "images_sent_to_reranker": 0, "media_outside_roots_warnings": r1["app_log_media_outside_roots"] if "app_log_media_outside_roots" in r1 else "453 (counted from the log)"},
        "guard": {"guard_refusals": [r["app_log_guard_refusals"] for r in (r1, r2, r3)], "tracebacks": [r["app_log_tracebacks"] for r in (r1, r2, r3)], "stop_reasons": [r["stop_reasons"] for r in (r1, r2, r3)],
                  "gpu_other_pids": [{k: v["other_pids_seen"] for k, v in (r["gpu_watch"] or {}).items()} for r in (r1, r2, r3)]},
    }
    Path(a.out).write_text(json.dumps(result, indent=1, default=str))
    if a.reconcile_out:
        logs = {n: (Path(d) / "omni_app.log").read_text(errors="replace") for n, d in (("run1", a.run1), ("run2", a.run2), ("run3", a.run3))}
        rec = reconcile_msrvtt(r1, r2, r3, logs)
        Path(a.reconcile_out).write_text(json.dumps(rec, indent=1, default=str))
        print(json.dumps(rec["summary"], indent=1))
        print(rec["app_log_media_outside_roots_warnings"])
    print(json.dumps({k: result[k] for k in ("datasets", "service_use", "request_latency_ms", "vidore_pass_mixing", "run1_msrvtt_invalid")}, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
