"""Does reusing the routing probe's ranking save work without changing results?

Asks every DEV text question that sets off the routing probe (no corpus named,
keyword rules not TEXT_ONLY) twice, with and without MMR_ROUTE_PROBE_REUSE,
retrieval only, and compares the ranked items, reranker calls and times.

Usage (from the core_system folder):
    python -m bench.route_probe_reuse --label m2a_route_probe
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.dev_bench import RESULTS_DIR, load_cases  # noqa: E402

DATASETS = ("ViDoRe", "FinQA", "TAT-QA", "FiQA", "SciFact", "NFCorpus", "ChartQA", "DocVQA")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    import logging

    logging.disable(logging.WARNING)
    from src.gateway.hierarchical_router import L0Class
    from src.gateway.production_controller import get_production_controller

    ctrl = get_production_controller()
    l0 = ctrl.hierarchical_router.l0
    questions = []
    for dataset in DATASETS:
        for case in load_cases((dataset,), 0):
            query = str(case["query_or_question"])
            if l0.evaluate(query=query, filters=None)[0] != L0Class.L0_TEXT_ONLY:
                questions.append((dataset, case["case_id"], query))
    calls = threading.local()
    rerank = ctrl.gateway.rerank

    def counting_rerank(*a, **k):
        calls.n = getattr(calls, "n", 0) + 1
        return rerank(*a, **k)

    ctrl.gateway.rerank = counting_rerank

    def ask(item):
        calls.n = 0
        resp = ctrl.execute(query=item[2], retrieval_only=True, request_id=f"m2a-{item[1]}")
        m = resp.metrics
        return {"route": m["route_selected"], "reason": m["routing_reason"], "probe": m.get("route_probe", ""),
                "ranked": [e.candidate_id for e in resp.evidence], "rerank_calls": calls.n,
                "rerank_ms": m["timings"]["reranking_ms"], "total_ms": m["timings"]["request_total_ms"]}

    results = {}
    for mode in (False, True):
        ctrl.route_probe_reuse = mode
        with ThreadPoolExecutor(args.workers) as pool:
            results[mode] = list(pool.map(ask, questions))
    rows = []
    for item, off, on in zip(questions, results[False], results[True]):
        rows.append({"dataset": item[0], "case_id": item[1], "off": off, "on": on})
    probed = [r for r in rows if r["off"]["probe"]]
    reused = [r for r in rows if r["on"]["probe"] == "REUSED"]
    same = sum(r["off"]["ranked"] == r["on"]["ranked"] for r in reused)
    report = {
        "questions_setting_off_the_probe": len(rows),
        "probe_said_relevant_and_request_reranked": len(probed),
        "reused": len(reused),
        "identical_ranking_when_reused": same,
        "routes_identical": sum(r["off"]["route"] == r["on"]["route"] for r in rows),
        "rerank_calls": {"off": sum(r["off"]["rerank_calls"] for r in rows), "on": sum(r["on"]["rerank_calls"] for r in rows)},
        "reused_requests_rerank_ms_mean": {
            "off": round(statistics.fmean(r["off"]["rerank_ms"] for r in reused), 1) if reused else None,
            "on": round(statistics.fmean(r["on"]["rerank_ms"] for r in reused), 1) if reused else None},
        "reused_requests_total_ms_mean": {
            "off": round(statistics.fmean(r["off"]["total_ms"] for r in reused), 1) if reused else None,
            "on": round(statistics.fmean(r["on"]["total_ms"] for r in reused), 1) if reused else None},
        "by_dataset": {d: sum(1 for r in reused if r["dataset"] == d) for d in DATASETS},
    }
    out = RESULTS_DIR / args.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
