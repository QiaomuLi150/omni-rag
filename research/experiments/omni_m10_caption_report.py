"""M10: the report tables of the pure-acoustic caption-to-audio retrieval evaluation, from the SAVED results only (CPU; reads captions for failure examples AFTER the one reserved run; changes nothing)."""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from typing import Any, Dict, List

from research.experiments import omni_m5a_accept as A
from research.experiments.omni_m9_caption_retrieval import KS, wilson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m10"


def duration_s(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return float("nan")


def stratum(x: float) -> str:
    return "low (<0.25)" if x < 0.25 else "high (>=0.5)" if x >= 0.5 else "mid"


def rate_table(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    t: Dict[str, Any] = {"captions": n}
    for k in (1, 5, 10, 50):
        c = sum(1 for r in rows if r["rank"] <= k)
        t[f"recall@{k}"] = {"count": c, "of": n, "rate": round(c / n, 4) if n else 0.0, "wilson95": wilson(c, n)}
    return t


def report(run_dir: Path = OUT / "run") -> Dict[str, Any]:
    part = json.loads((ROOT / "docs/sdd/omni/m9/caption_retrieval/partition.json").read_text())
    ov = {r["file"]: r for r in part["unseen"]["recordings"] + part["prototype"]["recordings"]}
    caps = {}
    from research.experiments.omni_m10_caption_run import captions_of

    out: Dict[str, Any] = {"schema": "omni.m10_caption_report/v1"}
    for p in ("prototype", "unseen"):
        res = json.loads((run_dir / f"{p}_results.json").read_text())
        rows = res["rows"]
        files = sorted({r["file"] for r in rows})
        dur = {f: duration_s(Path(A.CLOTHO) / f) for f in files}
        t: Dict[str, Any] = {"caption_level": {k: v for k, v in res["caption_level"].items()}, "macro": res["macro"], "latency": res["latency"], "ledger": res["ledger"], "within_ceilings": res["within_ceilings"]}
        t["by_keyword_overlap_stratum (descriptive only; keywords are NOT indexed)"] = {s: rate_table([r for r in rows if stratum(ov[r["file"]]["keyword_overlap_mean"]) == s]) | {"recordings": len({r["file"] for r in rows if stratum(ov[r["file"]]["keyword_overlap_mean"]) == s})} for s in ("low (<0.25)", "mid", "high (>=0.5)")}
        buckets = {"<=10 s (excerpt = whole)": lambda d: d <= 10.0, "10-20 s": lambda d: 10.0 < d <= 20.0, ">20 s (excerpt < half)": lambda d: d > 20.0}
        t["by_recording_duration"] = {b: rate_table([r for r in rows if f(dur[r["file"]])]) | {"recordings": len({r["file"] for r in rows if f(dur[r["file"]])})} for b, f in buckets.items()}
        ranks = [r["rank"] for r in rows]
        t["upper_bounds_for_native_reads"] = {f"gold within top {k}": {"count": sum(1 for x in ranks if x <= k), "of": len(ranks), "rate": round(sum(1 for x in ranks if x <= k) / len(ranks), 4)} for k in (1, 2, 3, 5)}
        t["gain_of_a_second_native_read_points"] = round(100 * (sum(1 for x in ranks if x <= 2) - sum(1 for x in ranks if x <= 1)) / len(ranks), 1)
        t["rank_distribution"] = {"median": sorted(ranks)[len(ranks) // 2], "mean": round(sum(ranks) / len(ranks), 1), "worst": max(ranks), "not_in_top50": sum(1 for x in ranks if x > 50)}
        out[p] = t
        if p == "unseen":
            first = {f: captions_of([f])[f]["captions"] for f in files}
            allcap = captions_of(sorted({n for r in rows for n, _ in r["top5"]} | set(files)))
            ex = lambda r: {"query": r["text"], "gold_file": r["file"], "gold_rank": r["rank"], "gold_other_caption": next((c for k, c in first[r["file"]] if k != r["caption_key"]), None),
                            "top3": [{"file": n, "score": s, "caption_1": allcap[n]["captions"][0][1] if n in allcap and allcap[n]["captions"] else None} for n, s in r["top5"][:3]]}
            far = sorted((r for r in rows if r["rank"] > 50), key=lambda r: (-r["rank"], r["query_id"]))[:6]
            near = sorted((r for r in rows if 2 <= r["rank"] <= 5), key=lambda r: hashlib.sha256(r["query_id"].encode()).hexdigest())[:6]
            out["unseen_failure_examples"] = {"far_misses_rank_gt_50": [ex(r) for r in far], "near_misses_rank_2_to_5": [ex(r) for r in near]}
    out["note"] = "caption-level (5 captions per recording, same gold) with Wilson 95% intervals; macro per recording; the unseen partition was run once; P29A exposure and the proxy nature of the 10-s excerpt qualify every claim"
    return out


if __name__ == "__main__":
    r = report()
    (OUT / "caption_report.json").write_text(json.dumps(r, indent=1, default=str))
    u = r["unseen"]
    print(json.dumps({k: u[k] for k in ("by_keyword_overlap_stratum (descriptive only; keywords are NOT indexed)", "by_recording_duration", "upper_bounds_for_native_reads", "gain_of_a_second_native_read_points", "rank_distribution")}, indent=1, default=str)[:5000])
