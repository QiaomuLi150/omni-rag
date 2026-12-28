"""M7: where each of the four Clotho normal requests lost its gold recording, and what the smallest opt-in change would have done to the SAVED retrieval lists (a counterfactual computed from the record; no query is re-run).

    python -m research.experiments.omni_m7_clotho [--out docs/sdd/omni/m7/clotho_decomposition.json]

Stages, as the owner listed them: (1) gold missing from retrieval; (2) gold retrieved by a space but lost in fusion/selection; (3) gold delivered as text only; (4) gold read natively but the event count is missing;
(5) a correct observation but a wrong final answer (cannot be decided without listening: reported as pending).  The counterfactual rule (degenerate-space guard: a space whose best-per-asset cosines span <= 0.02 casts no
rank vote) was fixed from the structure of the lists (recordings whose titles differ by an 8-hex hash) BEFORE it was applied here; it is not tuned on the gold and it is off by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "real"
RULE = 0.02


def asset(s: str) -> str:
    return s.split("@")[0]


def fused_assets(lists: Dict[str, List[Dict[str, Any]]], drop: Optional[List[str]] = None) -> List[str]:
    sc: Dict[str, float] = {}
    for sp, hs in lists.items():
        if drop and sp in drop:
            continue
        for h in hs:
            sc[h["segment_id"]] = sc.get(h["segment_id"], 0.0) + 1.0 / (60 + h["rank"])
    best: Dict[str, float] = {}
    for sid, v in sc.items():
        best[asset(sid)] = max(best.get(asset(sid), 0.0), v)
    return sorted(best, key=lambda a: -best[a])


def degenerate(lists: Dict[str, List[Dict[str, Any]]], rule: float = RULE) -> List[str]:
    out = []
    for sp, hs in lists.items():
        b: Dict[str, float] = {}
        for h in hs:
            b[asset(h["segment_id"])] = max(b.get(asset(h["segment_id"]), -1.0), h["score"])
        if len(b) >= 3 and max(b.values()) - min(b.values()) <= rule:
            out.append(sp)
    return out if len(out) < len(lists) else []


def decompose(real: Path = REAL) -> Dict[str, Any]:
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    amap = json.loads((real / "m6_run.json").read_text())["build"]["audio"]["asset_map"]
    rows = []
    for f in sorted((real / "records").glob("clotho*__normal.json")):
        r = json.loads(f.read_text())
        c = man[r["case"]]
        gold = amap[c["gold"]["corpus_ids"][0]]
        res = r["result"]
        det = res["channels"]["av"]["detail"]
        sl = det["space_lists"]
        ranks = {}
        for sp, hs in sl.items():
            assets: List[str] = []
            for h in hs:
                if asset(h["segment_id"]) not in assets:
                    assets.append(asset(h["segment_id"]))
            ranks[sp] = {"gold_asset_rank": assets.index(gold) + 1 if gold in assets else None, "assets_in_list": len(assets), "cosine_range_over_assets": round(max(x["score"] for x in hs) - min(x["score"] for x in hs), 4)}
        ents = {e["entry_id"]: e for e in res["manifest"]["entries"]}
        gold_entries = [e for e in ents.values() if e.get("source_id") == gold and e["origin"] == "original"]
        read = any(m["status"] == "read" and ents[m["entry_id"]]["source_id"] == gold for m in res["media_reading"])
        delivered = any(any(s["state"] == "delivered" and s["stage"] == "final_reader" for s in e["states"]) for e in gold_entries)
        oracle = json.loads((real / "records" / f.name.replace("__normal", "__oracle")).read_text())["result"]
        o_obs = [c2.get("raw_text") for c2 in oracle["reader_calls"] if c2["stage"] == "observer"]
        o_counts = bool(o_obs and o_obs[0] and any(ch.isdigit() for ch in o_obs[0]))
        if not gold_entries:
            stage = "2_retrieved_by_a_space_but_lost_in_fusion_selection" if any(v["gold_asset_rank"] and v["gold_asset_rank"] <= 3 for v in ranks.values()) else "1_gold_missing_from_retrieval"
        elif not read and delivered:
            stage = "3_delivered_as_text_only"
        elif read:
            stage = "4_read_natively_but_the_requested_count_or_action_is_not_in_the_observation" if not o_counts else "5_observation_present_final_answer_declined_or_wrong_pending_listening"
        else:
            stage = "other"
        deg = degenerate(sl)
        cf = fused_assets(sl, deg)
        cur = fused_assets(sl)
        rows.append({"case": r["case"], "question": c["query"], "gold_asset": gold, "first_failing_stage": stage, "space_ranks_of_gold": ranks, "fused_asset_rank_now": cur.index(gold) + 1 if gold in cur else None,
                     "degenerate_spaces_by_rule": deg, "counterfactual_fused_asset_rank_without_degenerate_spaces": cf.index(gold) + 1 if gold in cf else None, "gold_read_natively_in_the_normal_run": read,
                     "oracle_observation_of_gold": (o_obs[0] or "")[:400] if o_obs else None, "oracle_response": oracle.get("outcome_code")})
    now = [r["fused_asset_rank_now"] for r in rows]
    cfr = [r["counterfactual_fused_asset_rank_without_degenerate_spaces"] for r in rows]
    summ = {"gold_within_top3_assets": [sum(1 for x in now if x and x <= 3), sum(1 for x in cfr if x and x <= 3)], "gold_first": [sum(1 for x in now if x == 1), sum(1 for x in cfr if x == 1)], "gold_within_top2": [sum(1 for x in now if x and x <= 2), sum(1 for x in cfr if x and x <= 2)],
            "reading": "[now, counterfactual] of 4 cases; computed from the saved per-space lists with plain reciprocal-rank fusion over assets (the channel additionally caps windows per asset); exploratory, n=4"}
    return {"schema": "omni.m7_clotho/v1", "rule": f"degenerate-space guard: best-per-asset cosine range <= {RULE}", "cases": rows, "summary": summ}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m7" / "clotho_decomposition.json"))
    a = ap.parse_args(argv)
    d = decompose()
    Path(a.out).write_text(json.dumps(d, indent=1) + "\n")
    for r in d["cases"]:
        print(r["case"][:28], r["first_failing_stage"], "| gold rank per space", {k: v["gold_asset_rank"] for k, v in r["space_ranks_of_gold"].items()}, "| fused now", r["fused_asset_rank_now"], "-> cf", r["counterfactual_fused_asset_rank_without_degenerate_spaces"], r["degenerate_spaces_by_rule"])
    print(d["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
