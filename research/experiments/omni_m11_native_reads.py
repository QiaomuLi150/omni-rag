"""M11 B: the opportunity for one versus two native observations, measured on the FIXED M10 retrieval lists (cached; no inference).  Development evidence: the recordings were exposed to P29A and the reserved partition was run once in M10.

    python -m research.experiments.omni_m11_native_reads [--out docs/sdd/omni/m11/native_reads.json]

Stages, never merged (what a retrieval list can and cannot say):
  retrieved       gold asset in the top-k list (k = 3 is the audio channel's default quota, i.e. 'selected for fusion')
  selected        gold asset among the candidates the runner passes on (quota 3)
  read natively   gold asset is the recording handed to the observer: rank 1 with one native read; rank <= 2 with two reads (the second read is a policy NOT enabled by default)
  temporal window NOT MEASURABLE: Clotho captions describe a whole recording; there is no time-span label, so 'the correct window' cannot be scored
  answer correct  NOT MEASURABLE here: caption retrieval has no answer label; a native read of the right recording says nothing about whether an answer is correct (V2a: 0 of 8 counts, 3 of 5 actions read)
Recall@2 is an upper bound on the benefit of a second read, not an estimate of more correct answers.  The margin-triggered curve is DESCRIPTIVE (thresholds fixed in advance, none chosen).
Near-duplicate / alternative-valid limitation: for gold-not-first queries, a LEXICAL proxy asks whether the rank-1 recording's own captions are about as close to the query as the gold's other captions - it flags how many misses may be equally valid answers; it is not a verdict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments.omni_m10_caption_run import captions_of
from research.experiments.omni_m9_caption_retrieval import stem, words

ROOT = Path(__file__).resolve().parents[2]
M10 = ROOT / "docs" / "sdd" / "omni" / "m10" / "run"
OUT = ROOT / "docs" / "sdd" / "omni" / "m11"
MARGINS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
SELECTION_QUOTA = 3


def jaccard(a: str, b: str) -> float:
    x, y = {stem(w) for w in words(a)}, {stem(w) for w in words(b)}
    return len(x & y) / len(x | y) if x | y else 0.0


def table(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    c = lambda k: sum(1 for r in rows if r["rank"] <= k)
    return {"captions": n, "retrieved_top10": c(10), "retrieved_top50": c(50), "selected_top3": c(SELECTION_QUOTA), "read_natively_one_read": c(1), "read_natively_two_reads": c(2), "gain_second_read_points": round(100 * (c(2) - c(1)) / n, 1),
            "third_read_gain_points": round(100 * (c(3) - c(2)) / n, 1), "temporal_window": "not measurable (no time-span label)", "answer_correct": "not measurable (no answer label in caption retrieval)"}


def margin_curve(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for d in MARGINS:
        trig = [r for r in rows if len(r["top5"]) >= 2 and r["top5"][0][1] - r["top5"][1][1] < d]
        hit2 = sum(1 for r in trig if r["rank"] == 2)
        already = sum(1 for r in trig if r["rank"] == 1)
        out.append({"margin_below": d, "reads_triggered": len(trig), "share_of_queries": round(len(trig) / len(rows), 3), "extra_correct_native": hit2, "extra_gain_points": round(100 * hit2 / len(rows), 1),
                    "triggered_but_already_correct": already, "extra_reads_per_extra_correct": round(len(trig) / hit2, 1) if hit2 else None})
    return out


def alt_valid_proxy(rows: List[Dict[str, Any]], caps: Dict[str, Any], threshold: float = 0.5) -> Dict[str, Any]:
    miss = [r for r in rows if 2 <= r["rank"] <= 5]
    flagged = 0
    for r in miss:
        top = r["top5"][0][0]
        tc = [c for _, c in caps[top]["captions"]] if top in caps else []
        flagged += int(any(jaccard(r["text"], c) >= threshold for c in tc))
    return {"misses_rank_2_to_5": len(miss), "top1_has_a_caption_with_jaccard_ge_0.5_to_the_query": flagged, "share": round(flagged / len(miss), 3) if miss else 0.0,
            "caveat": "lexical overlap of content-word stems; a flag for possible equally valid recordings, not a judgement"}


def build() -> Dict[str, Any]:
    out: Dict[str, Any] = {"schema": "omni.m11_native_reads/v1", "status": "development evidence on cached M10 lists; no inference", "selection_quota": SELECTION_QUOTA}
    allfiles = set()
    res = {p: json.loads((M10 / f"{p}_results.json").read_text()) for p in ("prototype", "unseen")}
    for p, r in res.items():
        allfiles |= {n for x in r["rows"] for n, _ in x["top5"]} | {x["file"] for x in r["rows"]}
    caps = captions_of(sorted(allfiles))
    for p, r in res.items():
        rows = r["rows"]
        out[p] = {"stages": table(rows), "margin_triggered_second_read": margin_curve(rows), "alternative_valid_proxy": alt_valid_proxy(rows, caps)}
        out[p]["recording_level"] = {"any_caption_rank1": r["macro"]["recording_any_caption@1"], "any_caption_top2_reads": sum(1 for f in {x["file"] for x in rows} if min(y["rank"] for y in rows if y["file"] == f) <= 2), "recordings": r["macro"]["recordings"]}
    out["cost_of_a_second_read"] = {"observer_latency_ms_median_v2a": 8939.9, "added_to_every_request_if_unconditional": "about 9 s on a 13.4 s median audio request (+67 %)", "calls_per_request": "1 -> 2 (MiniCPM-o), final reader unchanged"}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "native_reads.json"))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    r = build()
    Path(a.out).write_text(json.dumps(r, indent=1))
    for p in ("prototype", "unseen"):
        print(p, json.dumps(r[p]["stages"]))
        print("  alt-valid proxy", r[p]["alternative_valid_proxy"])
        for m in r[p]["margin_triggered_second_read"]:
            print("  ", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
