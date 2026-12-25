"""How the structured scorer compares with the provisional LLM grader on the two stored live runs (194 questions each).

Both are heuristics or provisional; the comparison says where they differ, not which is right.  The independent reviewer's verdicts,
when frozen, are the check on both (``bench.review_labels grader``).

    python -m bench.structured_sanity
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from bench import structured_score as ss

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> int:
    import bench.page_qa as pq

    qs = {q["case_id"]: q for q in pq.questions()}
    conf, fails, shares = Counter(), Counter(), {True: [], False: []}
    unscored = 0
    for run in ("long_reply_1", "long_reply_2"):
        for r in map(json.loads, (RESULTS / run / "per_query.jsonl").read_text().splitlines()):
            q = qs[r["case_id"]]
            sc = ss.score(q["query"], q["reference"], r["answer"])
            if not sc["scored"]:
                unscored += 1
                continue
            conf[f"grader {'correct' if r['correct'] else 'wrong'} / structured {'correct' if sc['structured_correct'] else 'wrong'}"] += 1
            shares[bool(r["correct"])].append(sc["claim_share"])
            fails.update(sc["failures"])
    n = sum(conf.values())
    agree = conf["grader correct / structured correct"] + conf["grader wrong / structured wrong"]
    out = {"answers_scored": n, "answers_whose_reference_has_no_figure": unscored, "confusion": dict(conf), "agreement": round(agree / n, 3),
           "claim_failures_by_component": dict(fails),
           "mean_claim_share_when_grader_correct": round(sum(shares[True]) / len(shares[True]), 3), "mean_claim_share_when_grader_wrong": round(sum(shares[False]) / len(shares[False]), 3),
           "note": "grader = provisional same-family LLM; structured = deterministic heuristic; neither is a human judgement"}
    d = RESULTS / "structured_sanity"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
