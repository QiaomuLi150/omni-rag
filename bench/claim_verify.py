"""Offline replay: does a reasoner's "is every claim supported?" separate wrong answers from right ones?

Pre-registered in docs/sdd/M3_PREREGISTRATION.md.  Reads the stored answers of
page_qa runs, shows the verifier the question, the text of the pages the answer
cites and the answer, and scores P(NO).  Nothing in the serving path is used.

    python -m bench.claim_verify collect long_reply_1 long_reply_2 --out m3_verify
    python -m bench.claim_verify evaluate m3_verify
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench.page_qa as pq  # noqa: E402
from src.gateway import claim_check  # noqa: E402

RESULTS = ROOT / "bench" / "results"
PAGE_CHARS = 2400
PROMPT = (
    "You check an answer against the evidence it cites.\n\n"
    "Question:\n{q}\n\nEvidence:\n{ev}\n\nAnswer:\n{a}\n\n"
    "Is every statement in the answer supported by the evidence? Reply with one word: YES or NO."
)


def verify(question: str, pages: list, answer: str) -> dict:
    ev = "\n\n".join(f"[page {i + 1}]\n{p[:PAGE_CHARS]}" for i, p in enumerate(pages))
    body = {
        "model": pq.JUDGE_MODEL, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
        "messages": [{"role": "user", "content": PROMPT.format(q=question, ev=ev, a=re.sub(r"\[[^\]]*\]", "", answer)[:2000])}],
    }
    req = urllib.request.Request(f"{pq.JUDGE_URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            break
        except Exception:
            if attempt == 2:
                return {"score": None, "error": True}
            time.sleep(2)
    top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    p = {"yes": 0.0, "no": 0.0}
    for t in top:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    total = p["yes"] + p["no"]
    return {"score": (p["no"] / total) if total else None, "seconds": round(time.time() - t0, 3), "prompt_tokens": data["usage"]["prompt_tokens"]}


def collect(labels: list, out: str, workers: int = 4) -> None:
    import glob as g
    md = {}
    for path in g.glob(str(pq.VIDORE / "corpus/*/*/*.arrow")):
        t = pq._arrow(path).select(["corpus_id", "markdown"])
        md.update(zip(map(str, t.column("corpus_id").to_pylist()), t.column("markdown").to_pylist()))
    qs = {q["case_id"]: q for q in pq.questions()}
    jobs = []
    for label in labels:
        for line in open(RESULTS / label / "per_query.jsonl"):
            r = json.loads(line)
            cited = list(dict.fromkeys(re.findall(r"vidore_(\d+)", r.get("answer") or "")))
            pages = [md[c] for c in cited if c in md]
            if r["status"] == "ANSWERED" and pages:
                jobs.append((label, r, qs[r["case_id"]], pages))

    def one(job):
        label, r, q, pages = job
        v = verify(q["query"], pages, r["answer"])
        num = claim_check.check_numbers(r["answer"], pages, question=q["query"])
        return {"run": label, "case_id": r["case_id"], "split": r["split"], "correct": r["correct"],
                "has_figures": bool(claim_check.figures(r["answer"])),
                "numeric_unfound": len(num.get("unfound", num.get("unsupported", []))) if isinstance(num, dict) else None, **v}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, jobs))
    d = RESULTS / out
    d.mkdir(parents=True, exist_ok=True)
    (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{len(rows)} verified, {sum(1 for r in rows if r['score'] is None)} errors -> {d}")


def auroc(pos: list, neg: list) -> float:
    """P(score of a random wrong answer > score of a random right one); ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(out: str) -> dict:
    rows = [json.loads(l) for l in open(RESULTS / out / "rows.jsonl")]
    rows = [r for r in rows if r["score"] is not None]
    faults = {r["case_id"] for r in csv.DictReader(open(ROOT / "docs/sdd/review/right_page_wrong_answer_model_adjudicated.csv"))
              if r["cause"].startswith("grader or reference")}

    def split(rs, s):
        return [r for r in rs if r["split"] == s]

    tune = split(rows, "tune")
    right = sorted(r["score"] for r in tune if r["correct"] >= 0.5)
    thr = right[min(len(right) - 1, int(math.ceil(0.95 * len(right))) - 1)]  # flags at most ~5% of right answers on tune

    def at(rs, thr_):
        wrong = [r for r in rs if r["correct"] < 0.5]
        ok = [r for r in rs if r["correct"] >= 0.5]
        flagged = [r for r in rs if r["score"] > thr_]
        return {
            "n": len(rs), "wrong": len(wrong), "flagged": len(flagged),
            "false_rejection": sum(r["score"] > thr_ for r in ok) / max(1, len(ok)),
            "recall": sum(r["score"] > thr_ for r in wrong) / max(1, len(wrong)),
            "precision": sum(r["correct"] < 0.5 for r in flagged) / max(1, len(flagged)),
        }

    def auc(rs):
        return auroc([r["score"] for r in rs if r["correct"] < 0.5], [r["score"] for r in rs if r["correct"] >= 0.5])

    hold = split(rows, "holdout")
    rng = random.Random(7)
    by_case = {}
    for r in hold:
        by_case.setdefault(r["case_id"], []).append(r)
    keys = list(by_case)
    boots = []
    for _ in range(2000):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in by_case[k]]
        boots.append(auc(sample))
    boots = sorted(b for b in boots if b == b)
    result = {
        "threshold": round(thr, 4), "tune_auroc": round(auc(tune), 3),
        "holdout_auroc": round(auc(hold), 3), "holdout_auroc_ci": [round(boots[int(.025 * len(boots))], 3), round(boots[int(.975 * len(boots))], 3)],
        "holdout": at(hold, thr), "tune": at(tune, thr),
        "holdout_auroc_without_faults": round(auc([r for r in hold if r["case_id"] not in faults]), 3),
        "all_auroc": round(auc(rows), 3),
        "with_figures_auroc": round(auc([r for r in rows if r["has_figures"]]), 3),
        "without_figures_auroc": round(auc([r for r in rows if not r["has_figures"]]), 3),
        "seconds_p50": round(statistics.median(r["seconds"] for r in rows if "seconds" in r), 3),
        "numeric_check": {"flags": sum(1 for r in rows if r.get("numeric_unfound")),
                          "of_wrong": sum(1 for r in rows if r.get("numeric_unfound") and r["correct"] < 0.5),
                          "wrong_total": sum(1 for r in rows if r["correct"] < 0.5)},
    }
    h = result["holdout"]
    result["gate"] = {
        "1 auroc>=0.70, ci lower>0.60": result["holdout_auroc"] >= 0.70 and result["holdout_auroc_ci"][0] > 0.60,
        "2 false rejection<=8%": h["false_rejection"] <= 0.08,
        "3 recall>=25% and precision>=65%": h["recall"] >= 0.25 and h["precision"] >= 0.65,
        "4 p50<=0.6s": result["seconds_p50"] <= 0.6,
    }
    (RESULTS / out / "evaluation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("labels", nargs="+"); c.add_argument("--out", required=True); c.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("evaluate"); e.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.labels, a.out, a.workers)
    else:
        evaluate(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
