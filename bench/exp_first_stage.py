"""First-stage retrieval experiment on the DEV retrieval datasets.

For each dataset this measures how often a relevant item is among the first
5, 20 and 50 candidates, before any reranking, for

* dense retrieval with different query instructions, and
* the same fused with BM25 where the collection has a sparse vector.

The depth-50 figure is the ceiling a reranker can reach from that pool, so
the table shows both whether an instruction helps and how much a deeper
rerank pool could gain.  Nothing is written to the vector store.

Usage (from the ``core_system`` folder)::

    python -m bench.exp_first_stage [--per-dataset 0] [--datasets ViDoRe,NFCorpus]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench.dev_bench import RESULTS_DIR, ROOT, canonical_targets, id_match, load_cases

# dataset -> corpus scope registered in config/corpus_registry.json
SCOPES = {
    "NFCorpus": "nfcorpus_dev_p30c",
    "SciFact": "scifact_dev",
    "FiQA": "fiqa_dev",
    "COCO": "coco_dev",
    "MSR-VTT": "msrvtt_dev",
    "ViDoRe": "vidore_dev",
}

INSTRUCTIONS: Dict[str, Optional[str]] = {
    "none": None,
    "vl_generic": "Retrieve images or text relevant to the user's query.",
    "web_search": "Given a web search query, retrieve relevant passages that answer the query.",
    "task": "__per_dataset__",
}
TASK_INSTRUCTION = {
    "NFCorpus": "Given a question, retrieve relevant documents that best answer the question.",
    "SciFact": "Given a scientific claim, retrieve documents that support or refute the claim.",
    "FiQA": "Given a financial question, retrieve user replies that best answer the question.",
    "COCO": "Find an image that matches the given caption.",
    "MSR-VTT": "Find a video that matches the given description.",
    "ViDoRe": "Find a document page that answers the given question.",
}
DEPTHS = (5, 20, 50)


def _hits(ranked: List[str], case: Dict[str, Any]) -> Dict[int, float]:
    targets = canonical_targets(case)
    dataset = case["dataset_name"]
    return {k: 1.0 if any(id_match(x, targets, dataset) for x in ranked[:k]) else 0.0 for k in DEPTHS}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-dataset", type=int, default=0)
    parser.add_argument("--datasets", default=",".join(SCOPES))
    parser.add_argument("--variants", default="none,vl_generic,web_search,task")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--label", default="exp_first_stage")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.disable(logging.WARNING)
    try:
        from src.runtime_config import load_runtime_env

        load_runtime_env()
    except ImportError:  # measuring a version that predates the settings file
        pass
    from src.gateway.canonical_evidence import canonical_candidate_id
    from src.gateway.production_controller import get_production_controller

    ctrl = get_production_controller()
    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    depth = max(DEPTHS)
    report: Dict[str, Any] = {}

    for dataset in datasets:
        scope = ctrl.corpus_registry.get_registered(SCOPES[dataset])
        bm25 = ctrl._load_bm25(scope.bm25_path) if scope.sparse_vector_name and scope.bm25_path else None
        cases = load_cases((dataset,), args.per_dataset)
        report[dataset] = {"n": len(cases), "collection": scope.collection_name, "variants": {}}

        def sparse_hits(case: Dict[str, Any]) -> List[Dict[str, Any]]:
            if bm25 is None:
                return []
            vec = bm25.transform_query(str(case["query_or_question"]))
            if not vec.indices:
                return []
            return ctrl._query_qdrant(
                scope.collection_name, {"indices": vec.indices, "values": vec.values},
                scope.sparse_vector_name, depth, None, "sparse",
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            sparse_all = list(pool.map(sparse_hits, cases))

        for variant in variants:
            instruction = INSTRUCTIONS[variant]
            if instruction == "__per_dataset__":
                instruction = TASK_INSTRUCTION[dataset]

            def run(pair):
                case, sparse = pair
                vector = ctrl._embed_query(str(case["query_or_question"]), instruction=instruction)
                dense = ctrl._query_qdrant(scope.collection_name, vector, scope.dense_vector_name, depth, None, "dense")
                dense_ids = [canonical_candidate_id(c) for c in dense]
                out = {"dense": _hits(dense_ids, case)}
                if bm25 is not None:
                    fused = ctrl._rrf_fusion({"dense": dense, "sparse": sparse}, k=60)
                    out["hybrid"] = _hits([canonical_candidate_id(c) for c in fused], case)
                return out

            started = time.time()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(run, zip(cases, sparse_all)))
            entry: Dict[str, Any] = {"seconds": round(time.time() - started, 1)}
            for mode in ("dense", "hybrid"):
                if mode in rows[0]:
                    entry[mode] = {f"hit@{k}": round(statistics.fmean(r[mode][k] for r in rows), 4) for k in DEPTHS}
            report[dataset]["variants"][variant] = entry
            line = "  ".join(
                f"{mode}: " + " ".join(f"@{k}={entry[mode][f'hit@{k}']:.4f}" for k in DEPTHS)
                for mode in ("dense", "hybrid") if mode in entry
            )
            print(f"{dataset:9s} n={len(cases):4d} {variant:11s} {line}")
        print()

    out_dir = RESULTS_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
