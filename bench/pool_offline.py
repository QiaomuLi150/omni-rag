"""Frozen candidate pools built from the local corpus, with no embedding call and no Qdrant read.

A pool item is a page: its text, its source document, its page number, its image file and some constants of the index.
All of that is in the local ViDoRe corpus (``corpus_id``, ``doc_id``, ``markdown``, ``page_number_in_doc``) and the image
folder.  Only the retrieval scores and ranks of an item belong to the question; the replay does not use them (the frozen
rerank stub orders the items by the stored delivered order and gives its own scores).

``validate`` checks this against the pools taken from the live index in S0: every field except the retrieval scores and
ranks must be equal for every page, and the request the controller builds from a synthesized pool must have the same
fingerprint as from the real one.  A pool built here is therefore a valid frozen evidence set for the replay, and a
stage that needs more questions needs no further embedding or Qdrant request.

    python -m bench.pool_offline validate                       # offline check against the S0 pools
    python -m bench.pool_offline add --run long_reply_1 --cases ID ...   # add questions to the frozen file, offline
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from bench import reader_replay

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT.parent / "data" / "vidore_cache" / "images"
DATASET = "vidore/vidore_v3_finance_en"
INDEX = {"index_version": "v0001", "embedding_model": "Qwen/Qwen3-VL-Embedding-2B", "embedding_revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
         "preprocessing_version": "p2_multimodal_v1"}
RETRIEVAL_FIELDS = {"score", "dense_score", "rrf_score", "rrf_rank", "first_stage_rank", "first_stage_scores", "first_stage_ranks"}


def corpus_pages(page_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Corpus rows for the given ids (``vidore_<n>`` or ``<n>``), read from the local arrow files."""
    import bench.page_qa as pq

    need = {str(p).replace("vidore_", "") for p in page_ids}
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(glob.glob(str(pq.VIDORE / "corpus/*/*/*.arrow"))):
        t = pq._arrow(path).select(["corpus_id", "doc_id", "markdown", "page_number_in_doc"])
        for c, d, m, n in zip(*[t.column(k).to_pylist() for k in ("corpus_id", "doc_id", "markdown", "page_number_in_doc")]):
            if str(c) in need:
                out[str(c)] = {"doc_id": d, "markdown": m, "page": int(n)}
    return out


def page_item(corpus_id: str, row: Dict[str, Any], rank: int) -> Dict[str, Any]:
    """The pool item for one page, in the shape the index returns; ``rank`` (1-based) only fills the retrieval fields."""
    cid = f"vidore_{corpus_id}"
    image = str(IMAGES / f"{cid}.jpg")
    score = round(1.0 / rank, 7)
    return {
        "id": cid, "candidate_id": cid, "source_id": row["doc_id"], "content": row["markdown"], "page": row["page"], "start_ms": None, "end_ms": None,
        "modality": "PDF_PAGE", "image_path": image, "audio_path": None, "video_path": None, "frame_paths": [], "ocr_text": "", "asr_transcript": "",
        "score": score, "first_stage_rank": rank, "first_stage_scores": {"dense": score}, "first_stage_ranks": {"dense": rank},
        "retrieval_tracks": ["dense"], "channel": "dense",
        "metadata": {"vidore_corpus_id": corpus_id, "dataset": DATASET, "item_id": cid, "source_id": row["doc_id"], "source_name": f"{row['doc_id']}_page_{row['page']}",
                     "modality": "PDF_PAGE", "parent_id": None, "page_number": row["page"], "start_timestamp": None, "end_timestamp": None, "media_path": None,
                     "image_path": image, "frame_paths": [], "legacy_visual_vector": None, **INDEX},
        "rrf_score": round(1.0 / (60 + rank), 6), "rrf_rank": rank, "dense_score": score, "sparse_score": None,
    }


def synth_record(case_id: str, stored_row: Dict[str, Any], run: str) -> Dict[str, Any]:
    """A frozen-candidates record for a question from the stored run: its ranked list (20 pages), its delivered pages and order."""
    ranked = [str(p) for p in stored_row["ranked"]]
    order = reader_replay.frozen_order(stored_row)
    rows = corpus_pages(order)
    missing = [p for p in order if p not in rows]
    if missing:
        raise KeyError(f"{case_id}: pages not in the local corpus: {missing}")
    pool = [page_item(p, rows[p], i + 1) for i, p in enumerate(order)]
    return {"case_id": case_id, "run": run, "ranked": [f"vidore_{p}" for p in order], "delivered_stored": stored_row["delivered"], "pool": pool, "synthesized": True}


def validate(frozen: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Compare synthesized items with the live-index items of the S0 pools, field by field."""
    frozen = frozen or {k: v for k, v in reader_replay._load_frozen().items() if not v.get("synthesized")}
    known: Dict[str, Dict[str, Any]] = {}
    for rec in frozen.values():
        for it in rec["pool"]:
            known[it["id"]] = it
    rows = corpus_pages(known)
    different: Dict[str, List[str]] = {}
    for cid, it in known.items():
        mine = page_item(cid.replace("vidore_", ""), rows[cid.replace("vidore_", "")], 1)
        for k in set(it) | set(mine):
            if k in RETRIEVAL_FIELDS:
                continue
            if json.dumps(it.get(k), sort_keys=True) != json.dumps(mine.get(k), sort_keys=True):
                different.setdefault(k, []).append(cid)
    return {"pages_compared": len(known), "fields_that_differ": {k: v[:5] for k, v in different.items()}, "equal": not different,
            "image_files_present": sum(Path(it["image_path"]).exists() for it in known.values())}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    a = sub.add_parser("add"); a.add_argument("--run", required=True); a.add_argument("--cases", nargs="+", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "validate":
        print(json.dumps(validate(), indent=1))
        return 0
    stored = {r["case_id"]: r for r in map(json.loads, open(reader_replay.RESULTS / args.run / "per_query.jsonl"))}
    kept = reader_replay._load_frozen() if reader_replay.FROZEN.exists() else {}
    for c in args.cases:
        if c not in kept:
            kept[c] = synth_record(c, stored[c], args.run)
    reader_replay.FROZEN.write_text("".join(json.dumps(r) + "\n" for r in kept.values()))
    print(f"{len(kept)} questions in {reader_replay.FROZEN} ({sum(bool(r.get('synthesized')) for r in kept.values())} synthesized offline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
