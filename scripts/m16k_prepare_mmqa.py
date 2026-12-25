#!/usr/bin/env python3
"""Freeze an untouched, query-only MultiModalQA M16-K cohort.

The cohort is selected from the official labeled development split after
removing every M16-J question and every source identity used by the M16-J
corpus.  Gold answers, support IDs, modality labels, and intermediate answers
are retained only in the evaluator manifest; gateway requests contain query
text and a storage-scope marker only.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import gzip
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = eval_data_root(ROOT) / "m16j" / "mmqa_raw"
DEFAULT_PRIOR = eval_data_root(ROOT) / "m16j" / "frozen_v2"
DEFAULT_OUTPUT = eval_data_root(ROOT) / "m16k" / "frozen_v1"
DEFAULT_ARCHIVE = Path("/tmp/m16j_mmqa_images.zip")
BUCKETS = ("image_text", "image_table")
PER_BUCKET = 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl_gz(path: Path) -> List[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_jsonl(path: Path) -> List[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def bucket(row: Mapping[str, Any]) -> str | None:
    modalities = frozenset(str(value).lower() for value in (row.get("metadata") or {}).get("modalities", []))
    if modalities == frozenset(("image", "table")):
        return "image_table"
    if modalities == frozenset(("image", "text")):
        return "image_text"
    return None


def support_keys(row: Mapping[str, Any]) -> Set[Tuple[str, str]]:
    return {(str(item.get("doc_part") or ""), str(item.get("doc_id") or "")) for item in row.get("supporting_context") or []}


def table_text(row: Mapping[str, Any]) -> str:
    table = row.get("table") or {}
    title = str(row.get("title") or "")
    table_name = str(table.get("table_name") or "")
    header = [str(item.get("column_name") or "") for item in table.get("header") or []]
    lines = [f"Table title: {title}"]
    if table_name:
        lines.append(f"Table name: {table_name}")
    if header:
        lines.append(" | ".join(header))
    for cells in table.get("table_rows") or []:
        lines.append(" | ".join(str(cell.get("text") or "") for cell in cells))
    return "\n".join(line for line in lines if line.strip())


def _context_keys(row: Mapping[str, Any]) -> Set[Tuple[str, str]]:
    metadata = row.get("metadata") or {}
    keys = {("text", str(doc_id)) for doc_id in metadata.get("text_doc_ids") or []}
    if metadata.get("table_id"):
        keys.add(("table", str(metadata["table_id"])))
    keys.update(("image", str(doc_id)) for doc_id in metadata.get("image_doc_ids") or [])
    return keys


def _select_rows(
    dev: Sequence[Mapping[str, Any]],
    prior: Sequence[Mapping[str, Any]],
    prior_exposure: Set[Tuple[str, str]],
) -> List[dict[str, Any]]:
    prior_qids = {str(row.get("qid")) for row in prior}
    candidates: dict[str, list[dict[str, Any]]] = {}
    for name in BUCKETS:
        candidates[name] = sorted(
            [
                dict(row)
                for row in dev
                if str(row.get("qid")) not in prior_qids
                and bucket(row) == name
                and not support_keys(row).intersection(prior_exposure)
            ],
            key=lambda row: str(row.get("qid")),
        )
    selected: List[dict[str, Any]] = []
    selected_support: Set[Tuple[str, str]] = set()
    # image_text is the scarcer eligible bucket in the official development
    # split, so reserve it before consuming any shared source identities.
    for name in ("image_text", "image_table"):
        for row in candidates[name]:
            if len([item for item in selected if bucket(item) == name]) >= PER_BUCKET:
                break
            row_support = support_keys(row)
            if row_support.intersection(selected_support):
                continue
            selected.append(row)
            selected_support.update(row_support)
    counts = {name: sum(bucket(row) == name for row in selected) for name in BUCKETS}
    if counts != {name: PER_BUCKET for name in BUCKETS}:
        raise RuntimeError(f"independent cohort cannot satisfy balanced selection: {counts}")
    if len({str(row.get("qid")) for row in selected}) != len(selected):
        raise RuntimeError("independent cohort contains duplicate question IDs")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--prior-frozen", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    raw = args.raw_dir.expanduser().resolve()
    prior_root = args.prior_frozen.expanduser().resolve()
    output = args.output.expanduser().resolve()
    archive = args.archive.expanduser().resolve(strict=True)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty freeze directory: {output}")
    required = ["MMQA_dev.jsonl.gz", "MMQA_tables.jsonl.gz", "MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz"]
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        raise SystemExit(f"missing official MMQA files: {missing}")

    prior_rows = load_jsonl(prior_root / "frozen_evaluator.jsonl")
    prior_corpus = load_jsonl(prior_root / "corpus_manifest.jsonl")
    dev = load_jsonl_gz(raw / "MMQA_dev.jsonl.gz")
    prior_corpus_keys = {(str(row.get("modality") or "").lower(), str(row.get("source_id") or "")) for row in prior_corpus}
    selected = _select_rows(dev, prior_rows, prior_corpus_keys)
    selected_qids = {str(row["qid"]) for row in selected}
    prior_qids = {str(row["qid"]) for row in prior_rows}
    support_keys_selected = set().union(*(support_keys(row) for row in selected))
    if selected_qids.intersection(prior_qids):
        raise RuntimeError("question ID overlap with M16-J")
    prior_support = {key for row in prior_rows for key in support_keys(row)}
    if support_keys_selected.intersection(prior_support):
        raise RuntimeError("supporting source overlap with M16-J")
    if len(support_keys_selected) != sum(len(support_keys(row)) for row in selected):
        raise RuntimeError("selected supporting sources are not source-disjoint")

    tables = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_tables.jsonl.gz")}
    texts = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_texts.jsonl.gz")}
    images = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_images.jsonl.gz")}
    all_context_keys: Set[Tuple[str, str]] = set().union(*(_context_keys(row) for row in selected))
    # Keep authentic distractors from each selected question, except for
    # identities already present in the M16-J corpus.  This makes prior corpus
    # exposure explicit rather than silently sharing a source across runs.
    context_keys = {key for key in all_context_keys if key not in prior_corpus_keys}
    source_maps = {"text": texts, "table": tables, "image": images}
    for modality, doc_id in sorted(context_keys):
        if doc_id not in source_maps[modality]:
            raise RuntimeError(f"missing {modality} context {doc_id}")
    if not all((part, doc_id) in context_keys for part, doc_id in support_keys_selected):
        raise RuntimeError("selected supporting context is absent from the independent corpus")

    image_output = output / "images"
    image_paths: dict[str, str] = {}
    with zipfile.ZipFile(archive) as archive_handle:
        names = set(archive_handle.namelist())
        for modality, doc_id in sorted(context_keys):
            if modality != "image":
                continue
            relative = str(images[doc_id]["path"])
            member = f"final_dataset_images/{relative}"
            if member not in names:
                raise RuntimeError(f"image archive is missing {member}")
            destination = image_output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive_handle.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            image_paths[doc_id] = str(destination)

    evaluator_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    for row in sorted(selected, key=lambda item: str(item["qid"])):
        metadata = row.get("metadata") or {}
        evaluator_rows.append({
            "qid": str(row["qid"]),
            "split": "independent_held_out",
            "question": row["question"],
            "question_type": metadata.get("type"),
            "required_modalities": sorted(set(metadata.get("modalities") or [])),
            "metadata_context_ids": {
                "text": [str(value) for value in metadata.get("text_doc_ids") or []],
                "table": str(metadata.get("table_id")) if metadata.get("table_id") else None,
                "image": [str(value) for value in metadata.get("image_doc_ids") or []],
            },
            "supporting_context": row.get("supporting_context") or [],
            "answers": row.get("answers") or [],
            "intermediate_answers": metadata.get("intermediate_answers") or [],
            "prior_m16j_question_overlap": False,
            "prior_m16j_support_overlap": False,
            "gold_scope": "evaluator_only_not_sent_to_gateway",
        })
        # Deliberately omit required_modalities, question_type, context IDs,
        # answers, and intermediate answers from request material.
        request_rows.append({
            "qid": str(row["qid"]),
            "split": "independent_held_out",
            "question": row["question"],
            "request_material_scope": "query_only_no_answers_support_ids_modalities_or_question_type",
        })

    corpus_rows: list[dict[str, Any]] = []
    for modality, doc_id in sorted(context_keys):
        source = source_maps[modality][doc_id]
        if modality == "text":
            content = str(source.get("text") or "")
            corpus_rows.append({
                "item_id": f"text:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TEXT", "content": content, "source_url": source.get("url"),
                "evidence_modalities": ["text"], "source_hash_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            })
        elif modality == "table":
            content = table_text(source)
            table = source.get("table") or {}
            corpus_rows.append({
                "item_id": f"table:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TABLE", "content": content, "table": table, "source_url": source.get("url"),
                "evidence_modalities": ["text"], "table_identity": {"table_id": doc_id, "row_count": len(table.get("table_rows") or []), "column_count": len(table.get("header") or [])},
                "source_hash_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            })
        else:
            image_path = Path(image_paths[doc_id])
            corpus_rows.append({
                "item_id": f"image:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "IMAGE", "content": "", "image_path": str(image_path), "archive_path": source.get("path"),
                "source_url": source.get("url"), "evidence_modalities": ["visual"], "source_hash_sha256": sha256_file(image_path),
            })

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "frozen_evaluator.jsonl", evaluator_rows)
    write_jsonl(output / "frozen_requests.jsonl", request_rows)
    write_jsonl(output / "corpus_manifest.jsonl", corpus_rows)
    summary = {
        "schema": "omni-rag-m16k-mmqa-independent-freeze-v1",
        "official_repository": "https://github.com/allenai/multimodalqa",
        "official_image_archive": "https://multimodalqa-images.s3-us-west-2.amazonaws.com/final_dataset_images/final_dataset_images.zip",
        "source_archive_sha256": sha256_file(archive),
        "source_archive_bytes": archive.stat().st_size,
        "prior_m16j_freeze": str(prior_root),
        "prior_m16j_question_count": len(prior_qids),
        "independent_question_count": len(selected),
        "independent_questions_by_bucket": {name: sum(bucket(row) == name for row in selected) for name in BUCKETS},
        "question_id_overlap_with_m16j": sorted(selected_qids.intersection(prior_qids)),
        "supporting_source_overlap_with_m16j": sorted(support_keys_selected.intersection(prior_support)),
        "supporting_source_overlap_within_independent_cohort": [],
        "corpus_source_overlap_with_m16j": sorted((str(row.get("modality") or "").lower(), str(row.get("source_id") or "")) for row in corpus_rows if (str(row.get("modality") or "").lower(), str(row.get("source_id") or "")) in prior_corpus_keys),
        "corpus_context_count": len(corpus_rows),
        "corpus_context_counts_by_modality": {modality: sum(1 for row in corpus_rows if row["modality"] == modality) for modality in ("TEXT", "TABLE", "IMAGE")},
        "selected_image_count": len(image_paths),
        "request_manifest_fields": sorted({key for row in request_rows for key in row}),
        "request_manifest_scope": "query_only_no_answers_support_ids_modalities_or_question_type",
        "gold_storage": "frozen_evaluator.jsonl only; never sent to gateway",
    }
    write_json(output / "freeze_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
