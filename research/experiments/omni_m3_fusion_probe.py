"""M3, model-free: would a different way of combining the two recorded rerank passes (page TEXT over 20 candidates, page IMAGES over the 5 leaders) put a judged-relevant page first more often?  Uses the saved passes of
A/B arms (no service).  Rules over the five leaders: ``pass2`` (as served), ``pass1`` (the text order), ``rrf`` (reciprocal-rank fusion of the two orders, k=60; ties go to pass 2).  Only questions with a judged page
among the leaders count.  A probe for the evidence-fusion design, not a fix.

    python -m research.experiments.omni_m3_fusion_probe ARM_JSON [ARM_JSON ...]
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

from bench import dev_bench as db


def order(rule: str, p1: List[Dict[str, Any]], p2: List[Dict[str, Any]]) -> List[str]:
    leaders = [o["id"] for o in p2]
    r2 = {o["id"]: i for i, o in enumerate(p2)}
    r1 = {i: k for k, i in enumerate([o["id"] for o in p1 if o["id"] in leaders])}
    if rule == "pass2":
        return leaders
    if rule == "pass1":
        return sorted(leaders, key=lambda i: r1[i])
    return sorted(leaders, key=lambda i: (-(1 / (60 + r1[i] + 1) + 1 / (60 + r2[i] + 1)), r2[i]))


def main(paths: List[str]) -> int:
    cases = {c["case_id"]: c for c in db.load_cases(("ViDoRe",), 0)}
    for path in paths:
        tr = json.load(open(path))["traces"]
        res: Dict[str, List[int]] = {"pass2": [], "pass1": [], "rrf": []}
        flips = []
        for t in tr:
            ps = t.get("rerank_passes") or []
            if len(ps) < 2:
                continue
            gold = {db.scored_identity(g, "ViDoRe") for g in cases[t["case_id"]]["relevant_corpus_ids"]}
            leaders = [o["id"] for o in ps[1]["output_order"]]
            if not any(i.replace("vidore_", "") in gold for i in leaders):
                continue
            for rule in res:
                res[rule].append(int(order(rule, ps[0]["output_order"], ps[1]["output_order"])[0].replace("vidore_", "") in gold))
            if res["pass1"][-1] != res["pass2"][-1]:
                flips.append((t["case_id"], "pass1 better" if res["pass1"][-1] > res["pass2"][-1] else "pass2 better"))
        n = len(res["pass2"])
        print(f"{path.split('/')[-2]}/{path.split('/')[-1]}: questions with a judged page among the 5 leaders: {n}; judged page first -> " + ", ".join(f"{k} {sum(v)}/{n}" for k, v in res.items()), "| disagreements:", flips)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
