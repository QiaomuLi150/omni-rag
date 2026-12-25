"""M11: uncertainty of the centred-vs-windows differences, from the saved ranks only (CPU).  A paired bootstrap over RECORDINGS (resampling a recording's five captions together; 2,000 resamples; seed fixed) because captions of one
recording are not independent.  Reporting only: nothing here selects or tunes anything."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "sdd" / "omni" / "m11"


def boot(delta_by_rec, B: int = 2000, seed: int = 20261105):
    rng = np.random.RandomState(seed)
    recs = list(delta_by_rec)
    vals = np.array([np.mean(delta_by_rec[r]) for r in recs])
    w = np.array([len(delta_by_rec[r]) for r in recs], float)
    est = float(np.sum(vals * w) / np.sum(w))
    bs = []
    for _ in range(B):
        idx = rng.randint(0, len(recs), len(recs))
        bs.append(float(np.sum(vals[idx] * w[idx]) / np.sum(w[idx])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"estimate": round(est, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "excludes_zero": bool(lo > 0 or hi < 0)}


def main() -> int:
    ev = json.loads((OUT / "window_eval.json").read_text())
    m10 = {p: json.loads((ROOT / f"docs/sdd/omni/m10/run/{p}_results.json").read_text())["rows"] for p in ("prototype", "unseen")}
    res = {}
    for part in ("prototype", "unseen", "all"):
        cen = m10["prototype"] + m10["unseen"] if part == "all" else m10[part]
        win = ev["prototype"]["rows_windows"] + ev["unseen"]["rows_windows"] if part == "all" else ev[part]["rows_windows"]
        assert [r["query_id"] for r in cen] == [r["query_id"] for r in win]
        out = {}
        for name, f in (("recall@1", lambda r: float(r <= 1)), ("recall@10", lambda r: float(r <= 10)), ("mrr", lambda r: 1.0 / r)):
            d = {}
            for a, b in zip(cen, win):
                d.setdefault(a["file"], []).append(f(b["rank"]) - f(a["rank"]))
            out[name] = boot(d)
        res[part] = out
    (OUT / "window_stats.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
