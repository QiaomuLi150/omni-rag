"""M3, model-free: how often does the reference's primary figure reach the reader's TEXT under each packing strategy?  Uses the saved evidence of a baseline A/B arm (5 pages per question) and the source reference answer
(evaluator side).  Strategies: ``prefix`` (as served: first ``per`` characters of each page), ``window`` (best question window), ``headwindow`` (first 600 characters + best question window).  No model, no service.

    python -m research.experiments.omni_m3_packing DIR [--out FILE]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench import dev_bench as db
from bench import omni_figures as of
from research.experiments import omni_m2d as m2d
from src.omni.evidence_adapter import HEAD_CHARS, per_block_budget, query_window


def deliver(strategy: str, text: str, query: str, per: int) -> str:
    text = text.strip()
    if len(text) <= per:
        return text
    if strategy == "prefix":
        return text[:per]
    return query_window(text, query, per, head=HEAD_CHARS if strategy == "headwindow" else 0)[0]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir", help="an A/B arm directory holding raw/*.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cases = {c["case_id"]: c for c in db.load_cases(("ViDoRe",), 0)}
    rows = []
    for f in sorted(glob.glob(str(Path(a.dir) / "raw" / "*.json"))):
        r = json.load(open(f))
        c = cases[r["case_id"]]
        ref = m2d.vidore_ref(c)["answer"]
        ev = r["response"]["native"]["evidence"]
        q = r["request"]["query"]
        qfigs = {x.raw for x in of.key_figures(q)}
        ref_figs = [x for x in of.key_figures(ref) if x.raw not in qfigs]
        if not ref_figs:
            continue
        primary = ref_figs[0]
        gold = {db.scored_identity(g, "ViDoRe") for g in c["relevant_corpus_ids"]}
        per = per_block_budget(len(ev))
        row: Dict[str, Any] = {"case_id": r["case_id"], "primary": primary.raw, "n_pages": len(ev)}
        full = {e["candidate_id"]: any(of.figures_match(primary, x) for x in of.figures(e["text"] or "")) for e in ev}
        row["figure_in_source_of_any_delivered_page"] = any(full.values())
        row["figure_in_source_of_gold_page"] = any(v for k, v in full.items() if k.replace("vidore_", "") in gold)
        for s in ("prefix", "window", "headwindow"):
            hit = {e["candidate_id"]: any(of.figures_match(primary, x) for x in of.figures(deliver(s, e["text"] or "", q, per))) for e in ev}
            row[s] = {"any_page": any(hit.values()), "gold_page": any(v for k, v in hit.items() if k.replace("vidore_", "") in gold)}
        rows.append(row)
    summary = {"n_questions_with_a_reference_figure": len(rows), "figure_in_the_source_of_a_delivered_page": sum(r["figure_in_source_of_any_delivered_page"] for r in rows),
               "figure_in_the_source_of_a_gold_page": sum(r["figure_in_source_of_gold_page"] for r in rows)}
    for s in ("prefix", "window", "headwindow"):
        summary[s] = {"figure_reaches_the_reader_text": sum(r[s]["any_page"] for r in rows), "on_a_gold_page": sum(r[s]["gold_page"] for r in rows)}
    out = {"summary": summary, "rows": rows}
    Path(a.out or Path(a.dir) / "packing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(f"{r['case_id']:12s} {r['primary']:16s} source:any={r['figure_in_source_of_any_delivered_page']!s:5} gold={r['figure_in_source_of_gold_page']!s:5} | prefix {r['prefix']['any_page']!s:5} window {r['window']['any_page']!s:5} headwindow {r['headwindow']['any_page']!s:5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
