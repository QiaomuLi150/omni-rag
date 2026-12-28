"""M3-C: is the two-pass ViDoRe reranking policy worth keeping?  Collect retrieval-only traces for all 194 ViDoRe DEV text queries, then compare predefined ranking policies OFFLINE on the recorded passes.

    python -m research.experiments.omni_m3c run --authorized-by NAME [--out DIR] [--limit N]      # LIVE, retrieval only: embedding / reranker / Qdrant; Qwen and MiniCPM-o have no upstream
    python -m research.experiments.omni_m3c analyze DIR [--extra-runs JSON ...]                   # offline: policies, cases, image selection, cost, stability

Service caps (the owner's M3-C authorisation): embedding 230, reranker 440, Qdrant 700 reads (writes impossible), Qwen 0, MiniCPM-o 0.  One attempt per request, concurrency 1, no retry; nothing is raised.
Request = ``{query, corpus_scope: vidore_dev, retrieval_only: true}``; the app is the isolated omni app (recorder on, media root = the ViDoRe page-image folder only).  The recorded passes are the data: pass 1 (page TEXT,
the candidates handed to the reranker) and pass 2 (page IMAGES, the five leaders); no score is ever invented for a candidate the image pass did not score.

Policies (fixed before the run), all over the same candidates:
  P0 baseline         the order as served (pass-2 scores for the five leaders, then the rest)
  P1 text_first       order by pass 1; the page whose image is delivered is the pass-1 leader
  P2 fusion_leaders   the five pass-2 candidates reordered by reciprocal-rank fusion (k=60) of their pass-1 and pass-2 ranks (ties: pass 1), then the rest by pass 1; image page = the fused leader
  P3 text_pass_only   selection by pass 1 with NO image pass (same order as P1; the image pass and its call are dropped); image page = the pass-1 leader
Decision rule (fixed before the run, following the owner's criteria): a policy replaces the baseline only if (a) judged pages kept among the five selected are not fewer, (b) Hit@1 wins are not fewer than losses,
(c) it either wins Hit@1 by an exact two-sided McNemar test at p < 0.05, or it is CHEAPER (it drops a service call: only P3) and (b) holds, (d) it creates no new "wrong image" case (an image page that is not judged while
a judged page is among the five selected), and (e) the known cases (vidore_117, vidore_124) are not worse.  A marginal, non-significant aggregate gain alone never adopts a policy that costs the same; otherwise the baseline stays.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import dev_bench as db  # noqa: E402
from research.experiments import omni_m2d as m2d  # noqa: E402
from bench import omni_pilot as pl  # noqa: E402
from bench.omni_stage2 import load_record, pct  # noqa: E402

PAGES = ROOT.parent / "data" / "vidore_cache" / "images"
CAPS_M3C = {"embedding": 230, "reranker": 440, "qdrant": 700, "reasoner": 0, "minicpmo": 0}
POLICIES = ("baseline", "text_first", "fusion_leaders", "text_pass_only")
KNOWN = ("vidore_117", "vidore_124")


# ------------------------------------------------------------------------------------------------- live collection
def vidore_cases() -> List[Dict[str, Any]]:
    return db.load_cases(("ViDoRe",), 0)


def slim(case: Dict[str, Any], status: int, js: Dict[str, Any], ms: float, delta: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    ok = status == 200 and js.get("ok") is True
    ev = js.get("evidence") or {}
    native = js.get("native") or {}
    tel = (native.get("metrics") or native.get("telemetry") or {}) if ok else {}
    return {"case_id": case["case_id"], "query": case["query_or_question"], "language": (m2d.vidore_ref(case) or {}).get("language"), "http_status": status, "ok": ok,
            "error": None if ok else {k: js.get(k) for k in ("error_code", "message", "client_error")}, "route": (js.get("route") or {}) and {k: js["route"].get(k) for k in ("backend_route", "backend_route_reason", "retrieval_performed")} if ok else None,
            "gold_ids": case["relevant_corpus_ids"], "candidates": [{k: r.get(k) for k in ("candidate_id", "retrieval_tracks", "first_stage_rank", "first_stage_ranks", "first_stage_scores", "rrf_rank", "reranker_rank", "reranker_score", "selected_for_context")}
                                                                    for r in (tel.get("stage_ledger") or [])],
            "selected_ids": ev.get("selected_ids") if ok else None, "rerank_passes": ev.get("rerank_passes") if ok else None, "rerank_status": tel.get("rerank_status"),
            "timings_ms": {"client_total": round(ms, 1), "backend": {k: v for k, v in ((js.get("timings_ms") or {}).get("backend") or {}).items() if v}} if ok else {"client_total": round(ms, 1)},
            "calls": {k: d["calls"] for k, d in delta.items() if d["calls"]}, "paths": {k: d["paths"] for k, d in delta.items() if d["paths"]},
            "recorder_events": [e for e in record.get("events", [])], "unattributed_calls": record.get("unattributed_calls")}


def run(out: Path, authorized_by: str, limit: Optional[int]) -> int:
    from bench.e2e_smoke import Watch, service_gpus

    out.mkdir(parents=True, exist_ok=True)
    cases = vidore_cases()[: limit or None]
    pilot = m2d.M2DPilot(out, True, authorized_by, caps=CAPS_M3C)
    env = pl.app_env(pilot.key, [PAGES], out, record_dir=out / "recorder")
    env.update({"MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1", "MMR_OMNI_ASR_FAIL_CLOSED": "1"})
    abort, reasons = threading.Event(), []
    watch = Watch(service_gpus(), abort, reasons, allow_shared=True)            # temperature / memory trip only
    watch.start()
    traces: List[Dict[str, Any]] = []
    t0 = time.time()
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    try:
        pilot.start_proxies()
        pilot.start_app_only(env)
        for i, case in enumerate(cases, 1):
            if pilot.stop_reasons or abort.is_set():
                break
            if i == 11:                                              # after ten requests: project the whole run against the caps
                used = pilot.counts()
                proj = {k: round(used[k] / 10 * len(cases), 1) for k in used}
                over = {k: (proj[k], CAPS_M3C[k]) for k in used if proj[k] > CAPS_M3C[k]}
                (out / "projection_after_10.json").write_text(json.dumps({"used": used, "projected": proj, "caps": CAPS_M3C, "over": over}, indent=1))
                if over:
                    pilot.stop_reasons.append(f"projected usage over a cap after 10 requests: {over}")
                    break
            req = {"query": case["query_or_question"].strip(), "corpus_scope": "vidore_dev", "retrieval_only": True, "request_options": {}}
            rid = "m3c_" + re.sub(r"\W", "_", case["case_id"])[:40]
            before = pilot.marks()
            status, js, ms = pilot.post(req, rid)
            delta = pilot.delta(before)
            record = load_record(out / "recorder", rid)
            tr = slim(case, status, js, ms, delta, record)
            traces.append(tr)
            (raw / f"{i:03d}_{case['case_id']}.json").write_text(json.dumps({"case_id": case["case_id"], "request": req, "http_status": status, "response": {k: js.get(k) for k in ("ok", "route", "evidence", "timings_ms", "outcome_class", "error_code", "message")}}, default=str))
            probs = pilot.breached()
            if probs:
                pilot.stop_reasons.append(f"after {case['case_id']}: " + "; ".join(probs))
            if tr["unattributed_calls"]:
                pilot.stop_reasons.append(f"after {case['case_id']}: unattributed model call")
            if any(e["kind"] == "media_dropped_outside_roots" for e in tr["recorder_events"]):
                pilot.stop_reasons.append(f"after {case['case_id']}: corpus media dropped outside the media root")
            if i % 10 == 0 or not tr["ok"]:
                print(f"{i:3d}/{len(cases)} {case['case_id']:12s} HTTP {status} {ms / 1000:4.1f}s used={pilot.counts()}", flush=True)
    finally:
        watch.stop_flag.set()
        snap = {k: p.snapshot() for k, p in pilot.proxies.items()}
        pilot.stop_all()
    log = (out / "omni_app.log").read_text() if (out / "omni_app.log").exists() else ""
    summary = {"authorized_by": authorized_by, "caps": CAPS_M3C, "totals_used": {k: sum(s["attempts"].values()) for k, s in snap.items()}, "calls_by_method": {k: dict(s["attempts"]) for k, s in snap.items()},
               "refused": {k: s["refused_over_cap"] for k, s in snap.items()}, "stop_reasons": pilot.stop_reasons, "wall_s": round(time.time() - t0, 1), "n_requests": len(traces), "gpu_watch": watch.summary(),
               "app_log": {"guard_refusals": log.count("refused by MMR_OUTBOUND_ALLOW_PORTS"), "tracebacks": log.count("Traceback"), "media_outside_roots": log.count("outside MMR_MEDIA_ROOTS")}, "traces": traces}
    (out / "m3c_traces.json").write_text(json.dumps(summary, indent=1, default=str))
    print("totals used:", summary["totals_used"], "caps:", CAPS_M3C, "stop:", pilot.stop_reasons or "none", flush=True)
    return 1 if pilot.stop_reasons else 0


# ------------------------------------------------------------------------------------------------- policies (pure, offline)
def passes_of(tr: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    ps = tr.get("rerank_passes") or []
    return (ps[0]["output_order"], ps[1]["output_order"]) if len(ps) >= 2 else None


def policy_order(policy: str, tr: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    """(candidate order, the page whose native image would be delivered) for one recorded trace; only recorded scores are used."""
    served = [c["candidate_id"] for c in sorted(tr["candidates"], key=lambda c: c.get("reranker_rank") or 10 ** 6)]
    ps = passes_of(tr)
    if policy == "baseline" or ps is None:
        return served, (served[0] if served else None)
    p1, p2 = [o["id"] for o in ps[0]], [o["id"] for o in ps[1]]
    if policy in ("text_first", "text_pass_only"):
        return p1, p1[0]
    r1 = {i: k for k, i in enumerate(p1)}
    r2 = {i: k for k, i in enumerate(p2)}
    leaders = sorted(p2, key=lambda i: (-(1 / (60 + r1[i] + 1) + 1 / (60 + r2[i] + 1)), r1[i]))
    rest = [i for i in p1 if i not in set(leaders)]
    return leaders + rest, leaders[0]


def gold_set(tr: Dict[str, Any]) -> set:
    return {db.scored_identity(g, "ViDoRe") for g in tr["gold_ids"]}


def metrics(order: List[str], gold: set) -> Dict[str, float]:
    isg = lambda i: i.replace("vidore_", "") in gold
    rank = next((k + 1 for k, i in enumerate(order[:10]) if isg(i)), None)
    return {"hit@1": float(bool(order and isg(order[0]))), "hit@5": float(any(isg(i) for i in order[:5])), "mrr@10": 1.0 / rank if rank else 0.0, "gold_in_top5": float(sum(isg(i) for i in order[:5]))}


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b wins and c losses (discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def dist(xs: List[float]) -> Dict[str, Any]:
    return {"n": len(xs), "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "max": round(max(xs), 1) if xs else None, "mean": round(statistics.fmean(xs), 1) if xs else None}


def analyze(d: Path, extra: List[Path]) -> Dict[str, Any]:
    run_ = json.loads((d / "m3c_traces.json").read_text())
    tr = [t for t in run_["traces"] if t["ok"]]
    two = [t for t in tr if passes_of(t)]
    per: Dict[str, Dict[str, List[float]]] = {p: {} for p in POLICIES}
    img: Dict[str, Dict[str, Any]] = {p: {"image_page_is_judged": 0, "image_page_not_judged_while_a_judged_page_is_selected": [], "image_page_changed_vs_baseline": 0} for p in POLICIES}
    rows: List[Dict[str, Any]] = []
    sets_equal = 0
    for t in two:
        g = gold_set(t)
        base_order, base_img = policy_order("baseline", t)
        p1 = [o["id"] for o in passes_of(t)[0]]
        p2 = [o["id"] for o in passes_of(t)[1]]
        sets_equal += int(set(p1[:5]) == set(p2))
        row = {"case_id": t["case_id"], "language": t["language"], "n_gold": len(g), "baseline_hit1": None}
        for p in POLICIES:
            order, im = policy_order(p, t)
            m = metrics(order, g)
            for k, v in m.items():
                per[p].setdefault(k, []).append(v)
            sel_has_gold = any(i.replace("vidore_", "") in g for i in order[:5])
            img[p]["image_page_is_judged"] += int(bool(im) and im.replace("vidore_", "") in g)
            if im and sel_has_gold and im.replace("vidore_", "") not in g:
                img[p]["image_page_not_judged_while_a_judged_page_is_selected"].append(t["case_id"])
            img[p]["image_page_changed_vs_baseline"] += int(im != base_img)
            row[p] = {**m, "first_judged_rank": next((k + 1 for k, i in enumerate(order) if i.replace("vidore_", "") in g), None), "image_page": im, "top5": order[:5]}
        # pass 2 demoting a relevant page: the best judged page's rank is worse in the served order than in pass 1
        r1 = next((k + 1 for k, i in enumerate(p1) if i.replace("vidore_", "") in g), None)
        rs = next((k + 1 for k, i in enumerate(base_order) if i.replace("vidore_", "") in g), None)
        row["pass1_first_judged_rank"], row["served_first_judged_rank"] = r1, rs
        row["pass2_demotes_judged_page"] = bool(r1 and rs and rs > r1)
        row["pass2_promotes_judged_page"] = bool(r1 and rs and rs < r1)
        rows.append(row)
    n = len(two)
    summary = {p: {k: round(statistics.fmean(v), 4) for k, v in per[p].items()} | {"n": n} for p in POLICIES}
    paired = {}
    for p in POLICIES[1:]:
        b = sum(1 for r in rows if r[p]["hit@1"] > r["baseline"]["hit@1"])
        c = sum(1 for r in rows if r[p]["hit@1"] < r["baseline"]["hit@1"])
        paired[p] = {"hit1_wins_vs_baseline": b, "hit1_losses_vs_baseline": c, "unchanged": n - b - c, "mcnemar_exact_p": round(mcnemar(b, c), 4),
                     "gold_in_top5_not_fewer": sum(per[p]["gold_in_top5"]) >= sum(per["baseline"]["gold_in_top5"]),
                     "improved": [r["case_id"] for r in rows if r[p]["hit@1"] > r["baseline"]["hit@1"]], "regressed": [r["case_id"] for r in rows if r[p]["hit@1"] < r["baseline"]["hit@1"]]}
    known = {cid: {p: next((r[p] for r in rows if r["case_id"] == cid), None) for p in POLICIES} for cid in KNOWN}
    # latency / cost
    lat_p1 = [ps["wall_ms"] for t in two for ps in t["rerank_passes"][:1] if ps.get("wall_ms") is not None]
    lat_p2 = [ps["wall_ms"] for t in two for ps in t["rerank_passes"][1:2] if ps.get("wall_ms") is not None]
    stage = {k: dist([t["timings_ms"]["backend"][k] for t in tr if t["timings_ms"].get("backend", {}).get(k)]) for k in ("retrieval_total_ms", "reranking_ms", "request_total_ms")}
    result = {"run": {"totals_used": run_["totals_used"], "caps": run_["caps"], "calls_by_method": run_["calls_by_method"], "refused": run_["refused"], "stop_reasons": run_["stop_reasons"], "wall_s": run_["wall_s"],
                      "n_requests": run_["n_requests"], "n_ok": len(tr), "n_with_two_passes": n, "app_log": run_["app_log"], "gpu_watch": {k: {kk: vv for kk, vv in v.items() if kk in ("temp_c_max", "mem_mib_max", "other_pids_seen")} for k, v in (run_["gpu_watch"] or {}).items()}},
              "structure": {"pass2_candidates_equal_pass1_top5": f"{sets_equal}/{n}", "note": "when the five image-scored candidates are the text pass's top five, every policy selects the same five pages and only their ORDER (hence Hit@1, MRR and the image page) differs"},
              "policies": summary, "paired_vs_baseline": paired, "image_selection": img, "pass2_effect": {"demotes_a_judged_page": [r["case_id"] for r in rows if r["pass2_demotes_judged_page"]], "promotes_a_judged_page": [r["case_id"] for r in rows if r["pass2_promotes_judged_page"]]},
              "known_cases": known, "latency_ms": {"pass1_text_rerank_wall": dist(lat_p1), "pass2_image_rerank_wall": dist(lat_p2), "backend_stages": stage, "client_total": dist([t["timings_ms"]["client_total"] for t in tr])},
              "by_language": {lang: {p: round(statistics.fmean(r[p]["hit@1"] for r in rows if r["language"] == lang), 3) for p in POLICIES} | {"n": sum(1 for r in rows if r["language"] == lang)} for lang in sorted({r["language"] for r in rows})},
              "rows": rows}
    # selection stability across the earlier runs of the 17 English questions (same retrieval path, different arms / repeats)
    runs: Dict[str, Dict[str, Dict[str, Any]]] = {"m3c": {t["case_id"]: t for t in tr}}
    for path in extra:
        for t in json.loads(path.read_text())["traces"]:
            if t.get("ok") and t.get("rerank_passes") and len(t["rerank_passes"]) >= 2:
                runs.setdefault(path.stem, {})[t["case_id"]] = t
    common = sorted(set.intersection(*[set(v) for v in runs.values()])) if len(runs) > 1 else []
    stab = {}
    for p in POLICIES:
        top1_unstable = top5_unstable = 0
        for cid in common:
            tops = [policy_order(p, runs[r][cid]) for r in runs]
            top1_unstable += int(len({o[0][0] for o in tops}) > 1)
            top5_unstable += int(len({tuple(sorted(o[0][:5])) for o in tops}) > 1)
        stab[p] = {"questions": len(common), "runs": len(runs), "top1_changes_across_runs": top1_unstable, "top5_set_changes_across_runs": top5_unstable}
    result["stability"] = {"runs_compared": sorted(runs), "per_policy": stab, "note": "repeated runs of the same questions through the same retrieval path (M3 A/B arms); the image reranker is not bit-deterministic"}
    # decision under the pre-registered rule
    dec = {}
    base_img_bad = img["baseline"]["image_page_not_judged_while_a_judged_page_is_selected"]
    for p in POLICIES[1:]:
        pv = paired[p]
        wins = pv["hit1_wins_vs_baseline"] > pv["hit1_losses_vs_baseline"] and pv["mcnemar_exact_p"] < 0.05
        ties = pv["hit1_wins_vs_baseline"] >= pv["hit1_losses_vs_baseline"]               # "not worse" for the cheaper policy
        cheaper = p == "text_pass_only"                                                  # drops the image-reranker call
        new_bad = sorted(set(img[p]["image_page_not_judged_while_a_judged_page_is_selected"]) - set(base_img_bad))
        fixes_known = all((known[c][p] or {}).get("hit@1", 0) >= (known[c]["baseline"] or {}).get("hit@1", 0) for c in KNOWN)
        dec[p] = {"a_retention_not_fewer": pv["gold_in_top5_not_fewer"], "b_hit1_not_worse": pv["hit1_wins_vs_baseline"] >= pv["hit1_losses_vs_baseline"], "c_significant_win": wins, "c_not_worse_and_cheaper": bool(ties and cheaper),
                  "no_new_wrong_image_cases": not new_bad, "new_wrong_image_cases": new_bad, "known_cases_not_worse": fixes_known,
                  "adopt": bool(pv["gold_in_top5_not_fewer"] and pv["hit1_wins_vs_baseline"] >= pv["hit1_losses_vs_baseline"] and (wins or (ties and cheaper)) and not new_bad and fixes_known)}
    result["decision_rule"] = {"per_policy": dec, "retain_baseline": not any(v["adopt"] for v in dec.values())}
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--authorized-by", required=True)
    r.add_argument("--out", default=None)
    r.add_argument("--limit", type=int, default=None)
    an = sub.add_parser("analyze")
    an.add_argument("dir")
    an.add_argument("--extra-runs", nargs="*", default=[])
    an.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m3c_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        return run(out, a.authorized_by, a.limit)
    res = analyze(Path(a.dir), [Path(p) for p in a.extra_runs])
    Path(a.out or Path(a.dir) / "m3c_analysis.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("run", "structure", "policies", "paired_vs_baseline", "image_selection", "pass2_effect", "known_cases", "latency_ms", "stability", "decision_rule")}, indent=1, default=str)[:9000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
