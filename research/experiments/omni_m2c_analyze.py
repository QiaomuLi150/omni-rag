"""Offline analysis of a saved M2-C run (no service is contacted): results by modality and benchmark, per-case rows, routing and delivery observations, grounding, runtime issues, call counts and latency
distributions, predicted versus actual service use.

    python -m research.experiments.omni_m2c_analyze DIR [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m2c as m2c
from bench import omni_smoke as sm
from bench.omni_stage2 import pct

PRIMARY = {"TXT-QA-FIN": "numeric_match", "TXT-QA-TAT": "tatqa_correct", "IMG-QA-DOC": "anls", "IMG-QA-CHT": "relaxed_accuracy", "AUD-QA-CLO": "word_match", "AUD-ASR-CV": "wer"}


def dist(xs: List[float]) -> Dict[str, Any]:
    return {"n": len(xs), "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "max": round(max(xs), 1) if xs else None, "mean": round(statistics.fmean(xs), 1) if xs else None}


def ans(t: Dict[str, Any]) -> Dict[str, float]:
    return (t.get("scoring") or {}).get("answer") or {}


def row_summary(rid: str, ts: List[Dict[str, Any]], cases: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = len(ts)
    ok = [t for t in ts if t["ok"]]
    out: Dict[str, Any] = {"n": n, "completed_http200": len(ok), "outcome_classes": dict(Counter(t.get("outcome_class") or "request_failed" for t in ts)), "labels": dict(Counter(t["classification"]["label"] for t in ts))}
    k = lambda key: sum(1 for t in ts if ans(t).get(key) == 1.0)
    if rid == "TXT-QA-FIN":
        out["numeric_match"] = f"{k('numeric_match')}/{n}"
        out["numeric_any_secondary"] = f"{k('numeric_any')}/{n}"
    elif rid == "TXT-QA-TAT":
        out["tatqa_correct"] = f"{k('tatqa_correct')}/{n}"
        out["by_answer_type"] = {at: f"{sum(1 for t in ts if (cases[t['case_id']].get('metadata') or {}).get('answer_type') == at and ans(t).get('tatqa_correct') == 1.0)}/{sum(1 for t in ts if (cases[t['case_id']].get('metadata') or {}).get('answer_type') == at)}"
                                 for at in sorted({(cases[t['case_id']].get('metadata') or {}).get('answer_type') for t in ts})}
        out["token_f1_mean"] = round(statistics.fmean(ans(t).get("token_f1", 0.0) for t in ts), 3)
    elif rid == "IMG-QA-DOC":
        a = [ans(t).get("anls", 0.0) for t in ts]
        out.update(anls_mean=round(statistics.fmean(a), 3), anls_exact=f"{sum(1 for x in a if x == 1.0)}/{n}", anls_ge_0_5=f"{sum(1 for x in a if x >= 0.5)}/{n}", contains_gold_secondary=f"{k('contains_gold')}/{n}")
    elif rid == "IMG-QA-CHT":
        out.update(relaxed_accuracy=f"{k('relaxed_accuracy')}/{n}", whole_answer_secondary=f"{k('relaxed_accuracy_whole_answer')}/{n}", numeric_any_secondary=f"{k('numeric_any')}/{n}")
    elif rid == "AUD-QA-CLO":
        gold_yes = sum(1 for t in ts if str(cases[t["case_id"]]["ground_truth"][0]).lower() == "yes")
        out.update(word_match=f"{k('word_match')}/{n}", yes_no_parsed=f"{k('yes_no_parsed')}/{n}", gold_yes=gold_yes, gold_no=n - gold_yes, always_yes_baseline=f"{gold_yes}/{n}", always_no_baseline=f"{n - gold_yes}/{n}",
                   answers_yes=sum(1 for t in ts if (t.get("answer_scored_text") or "").lower().lstrip().startswith("yes")), answers_no=sum(1 for t in ts if (t.get("answer_scored_text") or "").lower().lstrip().startswith("no")))
    elif rid == "AUD-ASR-CV":
        w = [ans(t)["wer"] for t in ts if "wer" in ans(t)]
        c = [ans(t)["cer"] for t in ts if "cer" in ans(t)]
        ref_words = err_words = 0
        for t in ts:
            if t["ok"] and t.get("answer_scored_text") is not None:
                r = sm.asr_norm(cases[t["case_id"]]["ground_truth"]).split()
                ref_words += len(r)
                err_words += sm.asr_wer(cases[t["case_id"]]["ground_truth"], t["answer_scored_text"]) * len(r)
        out.update(wer_mean=round(statistics.fmean(w), 4) if w else None, wer_median=round(statistics.median(w), 4) if w else None, cer_mean=round(statistics.fmean(c), 4) if c else None,
                   wer_le_0_2=f"{sum(1 for x in w if x <= 0.2)}/{n}", wer_pooled=round(err_words / ref_words, 4) if ref_words else None, scored=len(w),
                   wer_legacy_clean_text_mean=round(statistics.fmean(ans(t)["wer_dev_bench_clean_text"] for t in ts if "wer_dev_bench_clean_text" in ans(t)), 4) if w else None)
    elif rid == "VID-FUN-MSR":
        out.update(completed_with_answer=sum(1 for t in ok if (t.get("answer_returned") or "").strip()), cited=sum(1 for t in ok if t["citations"]), native_video_to_reader=sum(1 for t in ts if (t.get("delivery") or {}).get("state") == "native_media_to_answering_model"),
                   asr_text_also_used=sum(1 for t in ts if (t.get("delivery") or {}).get("asr_derived_text_also_used")), scoring="functional only: the dataset has no answer labels (the DEV label is the retrieval caption id)")
    out["latency_ms"] = dist([t["timings_ms"]["client_total"] for t in ts if t.get("http_status")])
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    run = json.loads((d / "m2c_traces.json").read_text())
    traces = run["traces"]
    cases = {c["case_id"]: c for _, _, c, _ in m2c.m2c_cases()}
    pre = json.loads((d / "preflight.json").read_text())
    by_row: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by_row[t["matrix_id"]].append(t)
    rows = {rid: row_summary(rid, ts, cases) for rid, ts in by_row.items()}
    per_case = []
    for t in traces:
        c = cases[t["case_id"]]
        a_ = ans(t)
        per_case.append({"stage": t["stage"], "row": t["matrix_id"], "dataset": t["dataset"], "case_id": t["case_id"], "question": t["query"][:200], "attached": t.get("attached"), "http": t.get("http_status"), "outcome_class": t.get("outcome_class"),
                         "route": [(t.get("route") or {}).get("backend_route"), (t.get("route") or {}).get("backend_route_reason")], "reader_endpoints": (t["recorder"] or {}).get("reader_endpoints"),
                         "selected_ids": t.get("selected_ids"), "delivered_ids": t.get("delivered_ids"), "candidate_ids_n": len(t.get("candidates") or []),
                         "delivery": {k: v for k, v in (t.get("delivery") or {}).items() if k in ("state", "intended_input_delivered", "identity_verified_by_name_or_hash", "asr_derived_text_also_used", "native_media_items_to_reader", "media_items_to_asr", "evidence_ids_in_reader_prompt")},
                         "raw_model_output": t.get("raw_model_output"), "answer_returned": t.get("answer_returned"), "answer_scored_text": t.get("answer_scored_text"), "gold": t.get("gold_answer"), "scores": a_,
                         "classification": t["classification"], "citations": [{"id": x.get("id"), "delivered": x.get("delivered"), "valid": x.get("valid")} for x in (t.get("citations") or [])], "grounding": t.get("grounding"),
                         "relevance_floor_decision": ((t.get("evidence_record") or {}).get("relevance_floor") or {}).get("decision"), "abstention": (t.get("evidence_record") or {}).get("abstention"),
                         "fallbacks": t.get("fallbacks"), "failures": t.get("failures"), "error": t.get("error") and {k: v for k, v in (t["error"] or {}).items() if k in ("error_code", "message")},
                         "latency_ms": t["timings_ms"].get("client_total"), "stage_ms": {k: v for k, v in ((t["timings_ms"].get("backend")) or {}).items() if k.endswith("_ms") and v}, "service_calls": {n: v.get("calls") for n, v in (t.get("service_calls") or {}).items() if v.get("calls")},
                         "unexpected_service_use": t.get("unexpected_service_use")})
    # M2-D Part A: raw versus normalised (gold-blind extraction) for the document and chart rows.  The extraction rules were written AFTER these answers had been read, so this is a demonstration on seen data, not independent evidence.
    norm_rows: Dict[str, Any] = {}
    for rid, key in (("IMG-QA-DOC", "anls"), ("IMG-QA-CHT", "relaxed_accuracy")):
        both = [(t, sm.score_answer_both(cases[t["case_id"]], t["query"], t.get("answer_returned") or "")) for t in by_row.get(rid, []) if t["ok"]]
        if both:
            norm_rows[rid] = {"metric": key, "n": len(both), "raw_mean": round(statistics.fmean(b["raw"][key] for _, b in both), 3), "normalized_mean": round(statistics.fmean(b["normalized"][key] for _, b in both), 3),
                              "raw_exact_or_correct": sum(1 for _, b in both if b["raw"][key] == 1.0), "normalized_exact_or_correct": sum(1 for _, b in both if b["normalized"][key] == 1.0),
                              "rules": dict(Counter(b["normalization"]["rule"] for _, b in both)), "independent": False,
                              "note": "extraction rules were written after these answers were read: a demonstration, not independent evidence; raw scores are unchanged and remain the reported baseline"}
    # call counts / latency
    lat_by_call: Dict[str, List[float]] = defaultdict(list)
    methods: Dict[str, Dict[str, int]] = {}
    for svc, snap in run["proxy_snapshots"].items():
        methods[svc] = dict(snap["attempts"])
        for e in snap["log"]:
            lat_by_call[f"{svc} {e['method']} {e['path'].split('/')[-1] or '/'}"].append(e["ms"])
    used = run["totals_used"]
    exp = {k: sum(p["expected"][k] for p in pre["predicted_use"] if p["case_id"] in {t["case_id"] for t in traces}) for k in used}
    stages = {s: {"n": sum(1 for t in traces if t["stage"] == int(s)), "latency_ms": dist([t["timings_ms"]["client_total"] for t in traces if t["stage"] == int(s) and t.get("http_status")])} for s in ("3", "4")}
    result = {"run": {"authorized_by": run["authorized_by"], "live": run["live"], "wall_s": run["wall_s"], "stop_reasons": run["stop_reasons"], "caps": run["caps"], "totals_used": used, "expected_by_prediction": exp,
                      "calls_by_method": methods, "code_version_before": run.get("code_version_before"), "code_version_after": run.get("code_version_after")},
              "by_row": rows, "stages": stages, "per_case": per_case, "service_call_latency_ms": {k: dist(v) for k, v in sorted(lat_by_call.items())},
              "request_latency_ms": dist([t["timings_ms"]["client_total"] for t in traces if t.get("http_status")]),
              "routing": {rid: dict(Counter(tuple((t.get("route") or {}).get(k) for k in ("backend_route", "backend_route_reason")) and "|".join(str((t.get("route") or {}).get(k)) for k in ("backend_route", "backend_route_reason")) for t in ts)) for rid, ts in by_row.items()},
              "routing_deviations": [{"case_id": t["case_id"], **t["classification"]["routing_deviation"]} for t in traces if t["classification"].get("routing_deviation")],
              "delivery": {rid: dict(Counter((t.get("delivery") or {}).get("state") or ("text_context" if (t.get("delivery") or {}).get("intended_input_delivered") else "n/a") for t in ts)) for rid, ts in by_row.items()},
              "delivery_not_ok": [t["case_id"] for t in traces if (t.get("delivery") or {}).get("intended_input_delivered") is False],
              "grounding": {"answers_with_citations": sum(1 for t in traces if t["ok"] and t.get("citations")), "answers_without_citations": sum(1 for t in traces if t["ok"] and t.get("answer_returned") and not t.get("citations")),
                            "citations_all_delivered": sum(1 for t in traces if (t.get("grounding") or {}).get("all_cited_ids_were_delivered") is True),
                            "citations_all_valid": sum(1 for t in traces if (t.get("grounding") or {}).get("all_citations_valid_per_backend") is True),
                            "verifier_status": dict(Counter((t.get("grounding") or {}).get("verifier_status") for t in traces if t["ok"]))},
              "relevance_floor": dict(Counter(((t.get("evidence_record") or {}).get("relevance_floor") or {}).get("decision") for t in traces if t["ok"])),
              "abstentions": [{"case_id": t["case_id"], **(t.get("evidence_record") or {}).get("abstention", {})} for t in traces if t.get("outcome_class") == "abstained"],
              "runtime": {"failed_requests": [{"case_id": t["case_id"], "http": t.get("http_status"), "error": (t.get("error") or {}).get("error_code")} for t in traces if not t["ok"]], "fallbacks": [t["case_id"] for t in traces if t.get("fallbacks")],
                          "failures_listed": dict(Counter(f for t in traces for f in (t.get("failures") or []))), "proxy_non2xx": [t["case_id"] for t in traces if any(v for v in (t.get("proxy_error_statuses") or {}).values())],
                          "app_log": {k: run[k] for k in ("app_log_guard_refusals", "app_log_tracebacks", "app_log_media_outside_roots", "app_log_whisper_loaded")},
                          "unexpected_service_use": [{"case_id": t["case_id"], **t["unexpected_service_use"]} for t in traces if t.get("unexpected_service_use")], "gpu_other_pids": {k: v["other_pids_seen"] for k, v in (run["gpu_watch"] or {}).items()}},
              "normalized_rescore_m2d": norm_rows, "classification_counts": dict(Counter(t["classification"]["label"] for t in traces))}
    out = Path(a.out) if a.out else d / "m2c_analysis.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: result[k] for k in ("run", "by_row", "stages", "classification_counts", "routing_deviations", "delivery_not_ok", "grounding", "runtime")}, indent=1, default=str)[:9000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
