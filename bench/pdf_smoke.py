"""Smoke test of page-and-element corpora built from a real PDF, on pre-registered questions.

``bench/pdf_smoke/questions.json`` holds 24 questions (12 about tables, 12 about
figures) of one 10-page paper, written before any element variant of the corpus
was built, each with its gold page and gold element.  For each corpus ("scope")
this reports, through the retrieval code the gateway uses:

  - page hit@1, hit@3 and MRR of the gold page in the first-stage ranking and
    after the reranker (the pages the reasoner would be given);
  - for corpora that have elements: hit@3 of the gold element (table or figure)
    among the elements alone, which says how well the elements locate what a
    question is about.

Usage (from the core_system folder):
    MMR_CORPUS_REGISTRY=<registry> python -m bench.pdf_smoke --scopes A=m1a,B=m1b --label pdf_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.dev_bench import RESULTS_DIR  # noqa: E402

QUESTIONS = ROOT / "bench" / "pdf_smoke" / "questions.json"


PAPER = "safeprune_v46.pdf"


def is_gold(candidate: Dict[str, Any], page: int) -> bool:
    """The candidate is the gold page of the paper (other documents in the corpus may have a page with that number)."""
    return str(candidate.get("source_id") or "").endswith(PAPER) and candidate.get("page") == page


def rank_of(candidates: List[Dict[str, Any]], page: int) -> Optional[int]:
    return next((i + 1 for i, c in enumerate(candidates) if is_gold(c, page)), None)


def summarise(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    ranks = [r[key] for r in rows]
    return {
        "hit@1": round(sum(1 for r in ranks if r == 1) / len(ranks), 3),
        "hit@3": round(sum(1 for r in ranks if r is not None and r <= 3) / len(ranks), 3),
        "mrr": round(statistics.fmean(1.0 / r if r else 0.0 for r in ranks), 3),
    }


def evaluate(scope: str, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import logging

    logging.disable(logging.WARNING)
    from src.gateway.production_controller import get_production_controller

    ctrl = get_production_controller()
    spec = ctrl.corpus_registry.resolve(scope)
    rows = []
    for q in questions:
        pool = ctrl._retrieve_document_candidates(q["q"], None, None, top_k=ctrl.max_retrieval_candidates, corpus_scope=scope)
        reranked, _, _ = ctrl._rerank_candidates(q["q"], pool, "off", 10.0, image_mode="none")
        row: Dict[str, Any] = {
            "id": q["id"], "kind": q["kind"], "page": q["page"],
            "first_stage_rank": rank_of(pool, q["page"]), "reranked_rank": rank_of(reranked, q["page"]),
            "pool_size": len(pool),
        }
        if spec.collapse_by:
            vector = ctrl._embed_query(q["q"], instruction=spec.query_instruction)
            hits = ctrl._query_qdrant(spec.collection_name, vector, spec.dense_vector_name, 10, {}, "elements", element_type="element")
            hits = [h for h in hits if str(h.get("source_id") or "").endswith(PAPER)]  # the paper's own elements
            labels = [(h.get("metadata") or {}).get("label") or "" for h in hits]
            row["element_labels_top3"] = labels[:3]
            row["element_rank"] = next((i + 1 for i, l in enumerate(labels) if l in q["elements"]), None)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scopes", required=True, help="NAME=scope,NAME=scope")
    parser.add_argument("--label", default="pdf_smoke")
    args = parser.parse_args()
    spec = json.loads(QUESTIONS.read_text())
    questions = spec["questions"]
    results: Dict[str, Any] = {}
    for item in args.scopes.split(","):
        name, scope = item.split("=")
        rows = evaluate(scope, questions)
        results[name] = {"scope": scope, "rows": rows}
        print(f"== {name} ({scope}), {len(rows)} questions")
        for part, subset in (("all", rows), ("tables", [r for r in rows if r["kind"] == "table"]), ("figures", [r for r in rows if r["kind"] == "figure"])):
            line = f"  {part:8s} first stage {summarise(subset, 'first_stage_rank')}  reranked {summarise(subset, 'reranked_rank')}"
            if "element_rank" in subset[0]:
                ranks = [r["element_rank"] for r in subset]
                line += f"  element hit@3 {sum(1 for r in ranks if r is not None and r <= 3) / len(ranks):.3f}"
            print(line)
    names = list(results)
    if len(names) >= 2:
        base = results[names[0]]["rows"]
        for name in names[1:]:
            better = sum(1 for a, b in zip(base, results[name]["rows"]) if (b["reranked_rank"] or 99) < (a["reranked_rank"] or 99))
            worse = sum(1 for a, b in zip(base, results[name]["rows"]) if (b["reranked_rank"] or 99) > (a["reranked_rank"] or 99))
            print(f"{name} against {names[0]} after reranking: gold page ranked higher in {better}, lower in {worse} of {len(base)} questions")
    out = RESULTS_DIR / args.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"registry": os.environ.get("MMR_CORPUS_REGISTRY"), "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
