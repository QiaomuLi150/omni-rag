"""M4: model-free check of ``headwindow`` under production parity on the English ViDoRe DEV cases, from the recorded M3-C retrieval responses (no service is called).

    python -m research.experiments.omni_m4_headwindow --raw DIR_WITH_M3C_raw_JSON [--out FILE]

Under production parity (text-pass-only reranking) the reader receives the page texts of the selected evidence in the controller's order, each cut to the controller's per-block budget.  For each case the
reference answer's figures (from the dataset, used ONLY for scoring) are looked up in (a) the first ``budget`` characters of each delivered page (baseline) and (b) the ``headwindow`` text.  Presence of the
figures is necessary, not sufficient, for a correct answer; it says whether the reader could have seen them.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from research.experiments import omni_m2d as m2d
from research.experiments import omni_m3_ab as ab
from src.omni import evidence_adapter as ea


def figures(ref: str) -> List[str]:
    return [n.replace(",", "") for n in re.findall(r"\d[\d,.]*\d|\d", ref or "")]


def check(raw_dir: Path) -> Dict[str, Any]:
    cases = {c["case_id"]: c for c in ab.english_cases()}
    rows = []
    for f in sorted(glob.glob(str(raw_dir / "*.json"))):
        d = json.load(open(f))
        c = cases.get(d["case_id"])
        if c is None:
            continue
        ref = m2d.vidore_ref(c)["answer"]
        items = d["response"]["evidence"]["items"]
        per = ea.per_block_budget(len(items))
        nums = figures(ref)
        base = " ".join((i["text"] or "")[:per] for i in items).replace(",", "")
        hw = " ".join(ea.query_window(i["text"] or "", c["query_or_question"], per, head=ea.HEAD_CHARS)[0] for i in items).replace(",", "")
        full = " ".join((i["text"] or "") for i in items).replace(",", "")
        rows.append({"case_id": d["case_id"], "figures": nums, "in_selected_pages": all(n in full for n in nums) if nums else None, "in_baseline_delivery": all(n in base for n in nums) if nums else None,
                     "in_headwindow_delivery": all(n in hw for n in nums) if nums else None, "n_pages": len(items), "block_budget": per})
    num = [r for r in rows if r["figures"]]
    return {"setting": "production parity (text-pass-only; selected pages in controller order)", "cases": rows, "n_cases": len(rows), "n_with_figures": len(num),
            "baseline_delivers_figures": sum(bool(r["in_baseline_delivery"]) for r in num), "headwindow_delivers_figures": sum(bool(r["in_headwindow_delivery"]) for r in num),
            "regressions": [r["case_id"] for r in num if r["in_baseline_delivery"] and not r["in_headwindow_delivery"]], "fixed": [r["case_id"] for r in num if r["in_headwindow_delivery"] and not r["in_baseline_delivery"]],
            "figures_not_in_any_selected_page": [r["case_id"] for r in num if not r["in_selected_pages"]],
            "note": "model-free; figure presence is necessary, not sufficient; the same selected pages in both arms by construction"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = check(Path(a.raw))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "cases"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
