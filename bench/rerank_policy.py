"""M2-C shadow replay: could the reranker be skipped for some questions without losing relevant pages?

Pre-registered in ``docs/sdd/M2C_PREREGISTRATION.md``.  Two steps:

  collect   for each DEV question (and out-of-domain controls) take the
            first-stage pool the gateway would rerank, compute features that
            exist before the reranker runs, and rerank the pool three times
            (the reranker is not deterministic);
  evaluate  choose a skip rule on the tune half, judge it once on the holdout.

Usage (from the core_system folder):
    python -m bench.rerank_policy collect --label m2c_collect
    python -m bench.rerank_policy evaluate --label m2c_collect
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MMR_DEV_BENCH_DIR", str(ROOT.parent / "benchmarks" / "dev_unified_v2"))

from bench.dev_bench import RESULTS_DIR, load_cases  # noqa: E402
from bench.page_qa import SCOPE, page_id, questions, ranking_metrics  # noqa: E402

REPEATS = 3
DELIVERED = 5
FLOOR = 0.5
FEATURES = ("rrf_margin", "dense_margin", "sparse_margin", "agree_top1", "overlap_top3", "rrf_top1")


# ---------------------------------------------------------------------------
# Features known before the reranker runs
# ---------------------------------------------------------------------------

def _margin(values: List[float]) -> float:
    ordered = sorted(values, reverse=True)
    return ordered[0] - ordered[1] if len(ordered) > 1 else 0.0


def features(pool: List[Dict[str, Any]]) -> Dict[str, float]:
    dense = [float((c.get("first_stage_scores") or {}).get("dense", 0.0)) for c in pool if "dense" in (c.get("first_stage_scores") or {})]
    sparse = [float((c.get("first_stage_scores") or {}).get("sparse", 0.0)) for c in pool if "sparse" in (c.get("first_stage_scores") or {})]
    rrf = [float(c.get("rrf_score") or 0.0) for c in pool]
    top = [set(page_id(c["id"]) for c in pool if (c.get("first_stage_ranks") or {}).get(ch, 99) <= 3) for ch in ("dense", "sparse")]
    first = pool[0].get("first_stage_ranks") or {} if pool else {}
    return {
        "rrf_margin": (rrf[0] - rrf[1]) / rrf[0] if len(rrf) > 1 and rrf[0] else 0.0,
        "dense_margin": _margin(dense),
        "sparse_margin": _margin(sparse),
        "agree_top1": float(first.get("dense") == 1 and first.get("sparse") == 1),
        "overlap_top3": len(top[0] & top[1]) / 3.0,
        "rrf_top1": rrf[0] if rrf else 0.0,
    }


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------

def controls() -> List[Dict[str, Any]]:
    rows = []
    for dataset, count in (("DocVQA", 100), ("ChartQA", 50)):
        for case in load_cases((dataset,), count):
            rows.append({"case_id": case["case_id"], "query": str(case["query_or_question"]), "dataset": dataset})
    return rows


def collect(label: str, workers: int) -> Path:
    import logging

    logging.disable(logging.WARNING)
    from src.gateway.production_controller import get_production_controller

    ctrl = get_production_controller()
    items = [{"kind": "dev", **r} for r in questions()] + [{"kind": "control", **r} for r in controls()]

    def one(row: Dict[str, Any]) -> Dict[str, Any]:
        query = row["query"]
        pool = ctrl._retrieve_document_candidates(query, None, None, top_k=ctrl.max_retrieval_candidates, corpus_scope=SCOPE)
        pool = pool[: ctrl.max_reranked_candidates]
        runs = []
        for _ in range(REPEATS):
            started = time.time()
            ranked, degraded, status = ctrl._rerank_candidates(query, pool, "off", 10.0, image_mode="none")
            runs.append({
                "order": [page_id(c["id"]) for c in ranked],
                "scores": [round(float(c.get("rerank_score") or 0.0), 4) for c in ranked],
                "ms": round((time.time() - started) * 1000.0, 1),
                "status": status,
            })
        out = {k: row[k] for k in ("kind", "case_id", "query") if k in row}
        out.update({k: row[k] for k in ("split", "gold", "query_types", "content_types", "dataset") if k in row})
        out.update({"pool": [page_id(c["id"]) for c in pool], "features": features(pool), "runs": runs})
        return out

    with ThreadPoolExecutor(workers) as executor:
        results = list(executor.map(one, items))
    out_dir = RESULTS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "collected.jsonl").open("w") as handle:
        for r in results:
            handle.write(json.dumps(r) + "\n")
    print(f"collected {len(results)} questions ({sum(1 for r in results if r['kind'] == 'dev')} DEV) into {out_dir}")
    return out_dir


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def load(label: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in (RESULTS_DIR / label / "collected.jsonl").read_text().splitlines()]


def hit(order: List[str], gold: Dict[str, float]) -> float:
    return float(any(p in gold for p in order[:DELIVERED]))


def outcomes(row: Dict[str, Any]) -> Dict[str, float]:
    gold = row["gold"]
    full_hits = [hit(r["order"], gold) for r in row["runs"]]
    full_ndcg = [ranking_metrics(r["order"], gold)["ndcg@5"] for r in row["runs"]]
    return {
        "full_hit": statistics.fmean(full_hits),
        "fast_hit": hit(row["pool"], gold),
        "full_ndcg": statistics.fmean(full_ndcg),
        "fast_ndcg": ranking_metrics(row["pool"], gold)["ndcg@5"],
        "rerank_ms": statistics.fmean(r["ms"] for r in row["runs"]),
    }


def bootstrap(values: List[float], draws: int = 2000, seed: int = 7) -> Dict[str, float]:
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choice(values) for _ in values) for _ in range(draws))
    return {"mean": statistics.fmean(values), "lo": boots[int(0.025 * draws)], "hi": boots[int(0.975 * draws)]}


def rule_loss(rows: List[Dict[str, Any]], feature: str, threshold: float) -> Dict[str, Any]:
    losses, skipped = [], 0
    for r in rows:
        skip = r["features"][feature] >= threshold
        skipped += skip
        losses.append(r["o"]["full_hit"] - r["o"]["fast_hit"] if skip else 0.0)
    return {"skip_rate": skipped / len(rows), "losses": losses}


def choose(tune: List[Dict[str, Any]], tolerance: float = 0.005) -> Optional[Dict[str, Any]]:
    best = None
    for feature in FEATURES:
        for threshold in sorted({r["features"][feature] for r in tune}):
            res = rule_loss(tune, feature, threshold)
            loss = statistics.fmean(res["losses"])
            if loss <= tolerance and res["skip_rate"] > 0 and (best is None or res["skip_rate"] > best["skip_rate"]):
                best = {"feature": feature, "threshold": threshold, "skip_rate": res["skip_rate"], "loss": loss}
    return best


def evaluate(label: str) -> int:
    data = load(label)
    dev = [r for r in data if r["kind"] == "dev"]
    ctl = [r for r in data if r["kind"] == "control"]
    for r in dev:
        r["o"] = outcomes(r)
    tune = [r for r in dev if r["split"] == "tune"]
    hold = [r for r in dev if r["split"] == "holdout"]

    def line(name: str, rows: List[Dict[str, Any]]) -> None:
        o = [r["o"] for r in rows]
        print(f"{name:10s} n={len(rows):3d} hit@5 FULL {statistics.fmean(x['full_hit'] for x in o):.3f} FAST {statistics.fmean(x['fast_hit'] for x in o):.3f}"
              f"  nDCG@5 FULL {statistics.fmean(x['full_ndcg'] for x in o):.3f} FAST {statistics.fmean(x['fast_ndcg'] for x in o):.3f}"
              f"  rerank {statistics.fmean(x['rerank_ms'] for x in o):.0f} ms")

    print("== full reranking against first-stage order (3 reranker runs averaged)")
    line("all", dev); line("tune", tune); line("holdout", hold)
    agree = statistics.fmean(
        float(a["order"][:DELIVERED] == b["order"][:DELIVERED]) for r in dev for a, b in ((r["runs"][0], r["runs"][1]), (r["runs"][1], r["runs"][2]))
    )
    print(f"two reranker runs deliver the same 5 pages in the same order on {agree:.0%} of questions")

    print("\n== per-feature signal on tune: loss and skip rate at the best threshold with loss <= 0.5 points")
    for feature in FEATURES:
        sub = choose_one(tune, feature)
        print(f"  {feature:14s}" + (f" skip {sub['skip_rate']:.2f} at >= {sub['threshold']:.4f}, loss {sub['loss']*100:+.2f} pt" if sub else " no threshold within tolerance"))

    rule = choose(tune)
    result: Dict[str, Any] = {"label": label, "chosen_on_tune": rule}
    print("\n== rule chosen on tune:", json.dumps(rule))
    if rule is None:
        print("No rule skips any question within the 0.5-point tolerance on tune: the gate fails by construction.")
        (RESULTS_DIR / label / "evaluation.json").write_text(json.dumps({**result, "gate": "FAIL (no rule within tolerance on tune)"}, indent=1))
        return 0

    res = rule_loss(hold, rule["feature"], rule["threshold"])
    loss = bootstrap(res["losses"])
    gain = statistics.fmean(r["o"]["full_hit"] - r["o"]["fast_hit"] for r in hold)  # per-question loss if skipping everything
    random_loss = res["skip_rate"] * gain
    skipped_ctl = [r for r in ctl if r["features"][rule["feature"]] >= rule["threshold"]]
    declined = [r for r in ctl if statistics.fmean(run["scores"][0] if run["scores"] else 0.0 for run in r["runs"]) < FLOOR]
    leaked = [r for r in declined if r in skipped_ctl]
    mean_ms = statistics.fmean(r["o"]["rerank_ms"] for r in dev)
    print(f"holdout: skip rate {res['skip_rate']:.2f}; hit@5 loss {loss['mean']*100:+.2f} pt [{loss['lo']*100:+.2f}, {loss['hi']*100:+.2f}]")
    print(f"         random skipping at that rate would lose {random_loss*100:+.2f} pt")
    print(f"         estimated reranker time saved {res['skip_rate']*mean_ms:.0f} ms of {mean_ms:.0f} ms per request")
    print(f"controls: {len(ctl)} out-of-domain questions, FULL declines {len(declined)}; the rule skips {len(skipped_ctl)} of all and {len(leaked)} of the declined")
    gates = {
        "1 loss <= 1 pt and upper CI <= 3 pt": loss["mean"] <= 0.01 and loss["hi"] <= 0.03,
        "2 skip rate >= 25%": res["skip_rate"] >= 0.25,
        "3 at most 2 declined controls skipped": len(leaked) <= 2,
        "4 better than random skipping": loss["mean"] < random_loss,
    }
    for name, ok in gates.items():
        print(f"  gate {name}: {'PASS' if ok else 'FAIL'}")
    verdict = "PASS" if all(gates.values()) else "FAIL"
    print("GATE:", verdict)
    result.update({"holdout": {"skip_rate": res["skip_rate"], "loss": loss, "random_loss": random_loss, "controls_declined": len(declined),
                               "controls_skipped": len(skipped_ctl), "declined_skipped": len(leaked)},
                   "gates": gates, "gate": verdict})
    (RESULTS_DIR / label / "evaluation.json").write_text(json.dumps(result, indent=1))
    return 0


def choose_one(tune: List[Dict[str, Any]], feature: str, tolerance: float = 0.005) -> Optional[Dict[str, Any]]:
    best = None
    for threshold in sorted({r["features"][feature] for r in tune}):
        res = rule_loss(tune, feature, threshold)
        loss = statistics.fmean(res["losses"])
        if loss <= tolerance and res["skip_rate"] > 0 and (best is None or res["skip_rate"] > best["skip_rate"]):
            best = {"threshold": threshold, "skip_rate": res["skip_rate"], "loss": loss}
    return best


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--label", required=True)
    c.add_argument("--workers", type=int, default=3)
    e = sub.add_parser("evaluate")
    e.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(args.label, args.workers)
        return 0
    return evaluate(args.label)


if __name__ == "__main__":
    raise SystemExit(main())
