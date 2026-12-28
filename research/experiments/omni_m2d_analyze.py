"""Offline analysis of a saved M2-D run (no service is contacted): per-request table, retrieval metrics by dataset, label coverage, floor decisions, delivery, grounding diagnostics, stage latency, resource use.

    python -m research.experiments.omni_m2d_analyze DIR [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench.omni_stage2 import pct

NAMES = ["hit@1", "hit@5", "hit@10", "hit@20", "mrr@10", "ndcg@10_graded", "recall@10"]


def dist(xs: List[float]) -> Dict[str, Any]:
    return {"n": len(xs), "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "max": round(max(xs), 1) if xs else None, "mean": round(statistics.fmean(xs), 1) if xs else None}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    run = json.loads((d / "m2d_traces.json").read_text())
    ts = run["traces"]
    rows = []
    for t in ts:
        ev = t.get("evidence_record") or {}
        fl = ev.get("relevance_floor") or {}
        passes = t.get("rerank_passes") or []
        be = (t["timings_ms"].get("backend") or {}) if t.get("ok") else {}
        rs = t.get("retrieval_scores") or {}
        fs = t.get("first_stage_order_scores") or {}
        sup = t.get("support") or {}
        rows.append({
            "n": t["n"], "dataset": t["dataset"], "case_id": t["case_id"], "question": t["query"], "scope": t["scope_sent"], "http": t["http_status"], "outcome_class": t.get("outcome_class"),
            "route": [(t.get("route") or {}).get("backend_route"), (t.get("route") or {}).get("backend_route_reason")], "corpus_searched": [(t.get("route") or {}).get("corpus_scope"), (t.get("route") or {}).get("corpus_collection")],
            "retrieval_signals": (t.get("retrieval") or {}).get("signals"), "n_gold": t["gold_judged_relevant_count"], "gold_in_index": (t.get("diagnosis") or {}).get("gold_in_index_before_run"),
            "n_candidates": len(t.get("candidates") or []), "gold_in_candidates": (t.get("diagnosis") or {}).get("gold_in_candidates"), "best_gold_first_stage_rank": (t.get("diagnosis") or {}).get("best_gold_first_stage_rank"),
            "retrieval": {k: rs.get(k) for k in NAMES}, "first_stage_hit@1": fs.get("hit@1"),
            "rerank_passes": [{"pass": p["pass"], "n_input": p["n_input"], "images_sent": sum(c["image_sent"] for c in p["input_candidates"]), "score_min": min((o["score"] for o in p["output_order"]), default=None),
                               "score_max": max((o["score"] for o in p["output_order"]), default=None), "wall_ms": p["wall_ms"], "degraded": p["degraded"]} for p in passes],
            "final_ranking_mixed_passes": (t.get("final_ranking") or {}).get("mixed_passes_in_final_ranking"), "floor": {k: fl.get(k) for k in ("floor", "floor_configured", "evaluated", "best_relevance_reported", "decision", "per_pass")},
            "selected": t.get("selected_ids"), "delivered": t.get("delivered_ids"), "reader_calls": (t.get("recorder") or {}).get("reader_calls"),
            "reader_endpoints": [(e.get("model"), e.get("endpoint"), e.get("calls")) for e in ((t.get("recorder") or {}).get("reader_endpoints") or [])],
            "reader_payload": t.get("reader_payload"), "reader_prompt_chars": [c.get("prompt_chars") for c in (t.get("recorder") or {}).get("reader_calls_detail", [])],
            "reader_finish": [c.get("finish_reason") for c in (t.get("recorder") or {}).get("reader_calls_detail", [])],
            "raw_model_output": t.get("raw_model_output"), "answer_returned": t.get("answer_returned"), "citations": [{"id": c.get("id"), "delivered": c.get("delivered"), "valid": c.get("valid")} for c in (t.get("citations") or [])],
            "support": {k: sup.get(k) for k in ("n_sentences", "uncited_sentences", "sentences_with_number_absent_from_all_delivered_evidence", "sentences_with_number_absent_from_cited_evidence")} if sup.get("available") else None,
            "answer_check": t.get("answer_check"), "diagnosis": t.get("diagnosis"),
            "latency_ms": {"client_total": t["timings_ms"]["client_total"], **{k: be.get(k) for k in ("retrieval_total_ms", "reranking_ms", "generation_ms", "request_total_ms") if be.get(k) is not None}},
            "calls_used": t.get("calls_used"), "abstention": ev.get("abstention"), "fallbacks": t.get("fallbacks"), "failures": t.get("failures"), "error": t.get("error"),
        })
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in ts:
        by_ds[t["dataset"]].append(t)
    retrieval = {}
    for ds, xs in by_ds.items():
        sc = [x["retrieval_scores"] for x in xs if x.get("retrieval_scores")]
        fs = [x["first_stage_order_scores"] for x in xs if x.get("first_stage_order_scores")]
        retrieval[ds] = {"n": len(xs), "completed": sum(1 for x in xs if x["ok"]), "metrics_mean": {k: round(statistics.fmean(s[k] for s in sc), 3) for k in NAMES} if sc else None,
                         "first_stage_order_mean": {k: round(statistics.fmean(s[k] for s in fs), 3) for k in ("hit@1", "hit@5", "mrr@10", "ndcg@10_graded")} if fs else None,
                         "outcomes": dict(Counter(x.get("outcome_class") or "request_failed" for x in xs)), "first_problem": dict(Counter(x["diagnosis"]["first_problem"] for x in xs)),
                         "judged_relevant_per_query": [min(x["gold_judged_relevant_count"] for x in xs), max(x["gold_judged_relevant_count"] for x in xs)]}
    lat_stage: Dict[str, List[float]] = defaultdict(list)
    for t in ts:
        if t.get("ok"):
            for k, v in (t["timings_ms"].get("backend") or {}).items():
                if k in ("retrieval_total_ms", "reranking_ms", "generation_ms", "request_total_ms") and v:
                    lat_stage[k].append(v)
    lat_call: Dict[str, List[float]] = defaultdict(list)
    methods: Dict[str, Dict[str, int]] = {}
    for svc, snap in run["proxy_snapshots"].items():
        methods[svc] = dict(snap["attempts"])
        for e in snap["log"]:
            lat_call[f"{svc} {e['method']} {e['path'].split('/')[-1] or '/'}"].append(e["ms"])
    out = {"run": {"authorized_by": run["authorized_by"], "wall_s": run["wall_s"], "stop_reasons": run["stop_reasons"], "caps": run["caps"], "totals_used": run["totals_used"], "calls_by_method": methods,
                   "code_version_before": run.get("code_version_before"), "code_version_after": run.get("code_version_after"), "media_roots": run.get("media_roots")},
           "notes": run["notes"], "rows": rows, "retrieval_by_dataset": retrieval, "latency": {"client_total": dist([t["timings_ms"]["client_total"] for t in ts if t.get("http_status")]),
                                                                                              "backend_stage_ms": {k: dist(v) for k, v in lat_stage.items()}, "service_call_ms": {k: dist(v) for k, v in sorted(lat_call.items())}},
           "floor_decisions": dict(Counter((r["floor"].get("decision"), r["floor"].get("floor_configured")) .__repr__() for r in rows if r["http"] == 200)),
           "first_problem": dict(Counter(r["diagnosis"]["first_problem"] for r in rows)),
           "runtime": {"failed": [{"case_id": r["case_id"], "error": r["error"]} for r in rows if r["http"] != 200], "fallbacks": [r["case_id"] for r in rows if r["fallbacks"]],
                       "app_log": {k: run[k] for k in ("app_log_guard_refusals", "app_log_tracebacks", "app_log_media_outside_roots", "app_log_whisper_loaded")},
                       "proxy_refused": {k: v["refused_over_cap"] for k, v in run["proxy_snapshots"].items()}, "gpu_other_pids": {k: v["other_pids_seen"] for k, v in (run["gpu_watch"] or {}).items()}}}
    path = Path(a.out) if a.out else d / "m2d_analysis.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("run", "retrieval_by_dataset", "latency", "floor_decisions", "first_problem", "runtime")}, indent=1, default=str)[:7000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
