"""Paired comparison of two ``bench.dev_bench`` runs.

Usage (from the ``core_system`` folder)::

    python -m bench.compare <baseline-label> <candidate-label>

Only cases present in both runs are compared.  For each dataset the primary
metric is reported for both runs together with the number of cases that got
better or worse, so a small average change cannot hide a large reshuffle.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

from bench.dev_bench import ALL_DATASETS, PRIMARY, RESULTS_DIR

LOWER_IS_BETTER = {"wer", "cer"}


def _load(label: str) -> Dict[str, Dict[str, Any]]:
    path = RESULTS_DIR / label / "cases.jsonl"
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["case_id"]] = row
    return rows


def compare(base_label: str, cand_label: str) -> List[Dict[str, Any]]:
    base, cand = _load(base_label), _load(cand_label)
    shared = [cid for cid in base if cid in cand]
    report: List[Dict[str, Any]] = []
    for dataset in ALL_DATASETS:
        ids = [cid for cid in shared if base[cid]["dataset"] == dataset]
        if not ids:
            continue
        metric = PRIMARY[dataset]
        sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
        b = [float(base[cid]["metrics"].get(metric, 0.0)) for cid in ids]
        c = [float(cand[cid]["metrics"].get(metric, 0.0)) for cid in ids]
        better = sum(1 for x, y in zip(b, c) if sign * (y - x) > 1e-9)
        worse = sum(1 for x, y in zip(b, c) if sign * (y - x) < -1e-9)
        report.append({
            "dataset": dataset,
            "metric": metric,
            "n": len(ids),
            "base": round(statistics.fmean(b), 4),
            "cand": round(statistics.fmean(c), 4),
            "delta": round(statistics.fmean(c) - statistics.fmean(b), 4),
            "better": better,
            "worse": worse,
            "base_ms": round(statistics.fmean(base[cid]["latency_ms"] for cid in ids), 0),
            "cand_ms": round(statistics.fmean(cand[cid]["latency_ms"] for cid in ids), 0),
            "base_err": sum(1 for cid in ids if base[cid].get("error")),
            "cand_err": sum(1 for cid in ids if cand[cid].get("error")),
        })
    return report


def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    report = compare(argv[0], argv[1])
    print(f"{'dataset':13s} {'metric':8s} {'n':>4s} {argv[0][:14]:>14s} {argv[1][:14]:>14s} {'delta':>8s} {'better':>6s} {'worse':>5s} {'ms before':>9s} {'ms after':>8s} {'err':>7s}")
    for row in report:
        print(
            f"{row['dataset']:13s} {row['metric']:8s} {row['n']:4d} {row['base']:14.4f} {row['cand']:14.4f} {row['delta']:+8.4f} "
            f"{row['better']:6d} {row['worse']:5d} {row['base_ms']:9.0f} {row['cand_ms']:8.0f} {row['base_err']:3d}/{row['cand_err']:<3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
