#!/usr/bin/env python3
"""Freeze an authentic, source-disjoint MultiModalQA M16-J workload.

The output deliberately separates evaluator-only labels from request material.
It extracts only image members referenced by the frozen questions; the full
official archive remains an external acquisition artifact and is never copied
into the repository.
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
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = eval_data_root(ROOT) / "m16j" / "mmqa_raw"
DEFAULT_OUTPUT = eval_data_root(ROOT) / "m16j" / "frozen"
DEFAULT_ARCHIVE = Path("/tmp/m16j_mmqa_images.zip")
BUCKETS = ("image_table", "image_text")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def bucket(row: dict[str, Any]) -> str | None:
    modalities = frozenset(str(value).lower() for value in row.get("metadata", {}).get("modalities", []))
    if modalities == frozenset(("image", "table")):
        return "image_table"
    if modalities == frozenset(("image", "text")):
        return "image_text"
    if modalities == frozenset(("table", "text")):
        return "table_text"
    return None


def support_keys(row: dict[str, Any]) -> set[tuple[str, str]]:
    return {(str(item["doc_part"]), str(item["doc_id"])) for item in row.get("supporting_context", [])}


def select_rows(train: list[dict[str, Any]], dev: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 60 dev rows balanced across two-modality combinations, then 20 train rows.

    The development/evaluation group is selected first.  Training/development
    rows are then required to have disjoint supporting source identities from
    the held-out group; if the official corpus made that impossible, the
    script would fail rather than silently weakening the split.
    """
    by_bucket = {
        name: sorted((row for row in dev if bucket(row) == name), key=lambda row: str(row["qid"]))
        for name in BUCKETS
    }
    if any(len(by_bucket[name]) < 30 for name in BUCKETS):
        raise RuntimeError(f"dev split cannot supply 30 cases per bucket: { {k: len(v) for k, v in by_bucket.items()} }")
    held_out = [by_bucket[name][index] for index in range(30) for name in BUCKETS]
    held_out_sources = set().union(*(support_keys(row) for row in held_out))

    train_by_bucket = {
        name: sorted(
            (row for row in train if bucket(row) == name and support_keys(row).isdisjoint(held_out_sources)),
            key=lambda row: str(row["qid"]),
        )
        for name in BUCKETS
    }
    development: list[dict[str, Any]] = []
    for index in range(10):
        for name in BUCKETS:
            if len(development) >= 20:
                break
            if index < len(train_by_bucket[name]):
                development.append(train_by_bucket[name][index])
    if len(development) != 20:
        raise RuntimeError(f"train split cannot supply 20 source-disjoint cases: { {k: len(v) for k, v in train_by_bucket.items()} }")
    development_sources = set().union(*(support_keys(row) for row in development))
    if held_out_sources & development_sources:
        raise RuntimeError("source-disjoint freeze failed")
    return development, held_out


def table_text(row: dict[str, Any]) -> str:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    raw = args.raw_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    archive = args.archive.expanduser().resolve(strict=True)
    required = ["MMQA_train.jsonl.gz", "MMQA_dev.jsonl.gz", "MMQA_tables.jsonl.gz", "MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz"]
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        raise SystemExit(f"missing official MMQA files: {missing}")

    train = load_jsonl_gz(raw / "MMQA_train.jsonl.gz")
    dev = load_jsonl_gz(raw / "MMQA_dev.jsonl.gz")
    development, held_out = select_rows(train, dev)
    selected = [("development", row) for row in development] + [("held_out", row) for row in held_out]

    tables = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_tables.jsonl.gz")}
    texts = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_texts.jsonl.gz")}
    images = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_images.jsonl.gz")}
    context_keys: set[tuple[str, str]] = set()
    for split, row in selected:
        metadata = row.get("metadata") or {}
        context_keys.update(("text", str(doc_id)) for doc_id in metadata.get("text_doc_ids") or [])
        if metadata.get("table_id"):
            context_keys.add(("table", str(metadata["table_id"])))
        context_keys.update(("image", str(doc_id)) for doc_id in metadata.get("image_doc_ids") or [])

    for modality, doc_id in sorted(context_keys):
        source = {"text": texts, "table": tables, "image": images}[modality]
        if doc_id not in source:
            raise RuntimeError(f"missing {modality} context {doc_id}")

    image_output = output / "images"
    image_output.mkdir(parents=True, exist_ok=True)
    image_paths: dict[str, str] = {}
    with zipfile.ZipFile(archive) as archive_handle:
        names = set(archive_handle.namelist())
        for _modality, doc_id in sorted(context_keys):
            if _modality != "image":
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
    for split, row in selected:
        metadata = row.get("metadata") or {}
        evaluator_rows.append({
            "qid": str(row["qid"]),
            "split": split,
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
            "gold_scope": "evaluator_only_not_sent_to_gateway",
        })
        request_rows.append({
            "qid": str(row["qid"]),
            "split": split,
            "question": row["question"],
            "required_modalities": sorted(set(metadata.get("modalities") or [])),
            "question_type": metadata.get("type"),
            "request_material_scope": "query_only_no_answers_or_support_ids",
        })

    corpus_rows: list[dict[str, Any]] = []
    for modality, doc_id in sorted(context_keys):
        if modality == "text":
            source = texts[doc_id]
            corpus_rows.append({
                "item_id": f"text:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TEXT", "content": source.get("text") or "", "source_url": source.get("url"),
                "evidence_modalities": ["text"], "source_hash_sha256": hashlib.sha256(str(source.get("text") or "").encode("utf-8")).hexdigest(),
            })
        elif modality == "table":
            source = tables[doc_id]
            content = table_text(source)
            corpus_rows.append({
                "item_id": f"table:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TABLE", "content": content, "table": source.get("table") or {}, "source_url": source.get("url"),
                "evidence_modalities": ["text"], "table_identity": {"table_id": doc_id, "row_count": len((source.get("table") or {}).get("table_rows") or []), "column_count": len((source.get("table") or {}).get("header") or [])},
                "source_hash_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            })
        else:
            source = images[doc_id]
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
    raw_hashes = {name: sha256_file(raw / name) for name in required}
    summary = {
        "schema": "omni-rag-m16j-mmqa-freeze-v1",
        "official_repository": "https://github.com/allenai/multimodalqa",
        "official_image_archive": "https://multimodalqa-images.s3-us-west-2.amazonaws.com/final_dataset_images/final_dataset_images.zip",
        "source_archive_sha256": sha256_file(archive),
        "source_archive_bytes": archive.stat().st_size,
        "bounded_archive_ceiling_bytes": 2_500_000_000,
        "raw_file_sha256": raw_hashes,
        "development_count": len(development),
        "held_out_count": len(held_out),
        "source_disjoint_supporting_contexts": True,
        "development_supporting_source_count": len(set().union(*(support_keys(row) for row in development))),
        "held_out_supporting_source_count": len(set().union(*(support_keys(row) for row in held_out))),
        "corpus_context_count": len(corpus_rows),
        "corpus_context_counts_by_modality": {
            modality: sum(1 for row in corpus_rows if row["modality"] == modality)
            for modality in ("TEXT", "TABLE", "IMAGE")
        },
        "selected_image_count": len(image_paths),
        "gold_storage": "frozen_evaluator.jsonl only; never sent to gateway",
        "request_storage": "frozen_requests.jsonl contains no answers, intermediate answers or supporting context IDs",
    }
    write_json(output / "freeze_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
