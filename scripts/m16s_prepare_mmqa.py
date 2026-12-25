#!/usr/bin/env python3
"""Freeze the fresh, source-disjoint M16-S MultiModalQA cohort.

This is preparation only.  The selection uses the official training split and
support identities solely to enforce the predeclared source-disjointness
constraint against earlier cohorts and within this cohort.  It does not rank
questions by answerability, image availability, retrieval success, or
anticipated cap-five behavior.  Answers and support labels are written only to
the evaluator manifest; request and corpus manifests are label-free.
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
PROJECT_ROOT = project_root(ROOT)
DEFAULT_RAW = PROJECT_ROOT / "evaluation-data" / "m16j" / "mmqa_raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation-data" / "m16s" / "frozen_v1"
DEFAULT_ARCHIVE = Path("/tmp/m16j_mmqa_images.zip")
TARGET_PER_BUCKET = 75


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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
    modalities = frozenset(str(value).lower() for value in (row.get("metadata") or {}).get("modalities", []))
    if modalities == frozenset(("image", "table")):
        return "image_table"
    if modalities == frozenset(("image", "text")):
        return "image_text"
    return None


def support_keys(row: dict[str, Any]) -> set[tuple[str, str]]:
    return {(str(item.get("doc_part") or ""), str(item.get("doc_id") or "")) for item in row.get("supporting_context") or []}


def prior_rows(project_root: Path) -> list[dict[str, Any]]:
    paths = (
        "evaluation-data/m16j/frozen/frozen_evaluator.jsonl",
        "evaluation-data/m16j/frozen_v2/frozen_evaluator.jsonl",
        "evaluation-data/m16k/frozen_v1/frozen_evaluator.jsonl",
        "evaluation-data/m16o/frozen_v1/frozen_evaluator.jsonl",
        "evaluation-data/m16o/live_eval_v1/evaluator_heldout100.jsonl",
        "evaluation-data/m16p/frozen_v1/frozen_evaluator.jsonl",
    )
    rows: list[dict[str, Any]] = []
    for relative in paths:
        path = project_root / relative
        if path.is_file():
            rows.extend(load_jsonl(path))
    return rows


def select_cohort(train: list[dict[str, Any]], previous: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    previous_sources = set().union(*(support_keys(row) for row in previous)) if previous else set()
    previous_questions = {str(row.get("qid")) for row in previous if row.get("qid")}
    candidates = {
        name: sorted(
            (
                row for row in train
                if bucket(row) == name
                and str(row.get("qid")) not in previous_questions
                and support_keys(row).isdisjoint(previous_sources)
            ),
            key=lambda row: str(row.get("qid")),
        )
        for name in ("image_table", "image_text")
    }
    selected: list[dict[str, Any]] = []
    selected_sources = set(previous_sources)
    per_bucket: dict[str, int] = {}
    for name in ("image_table", "image_text"):
        count = 0
        for row in candidates[name]:
            if count >= TARGET_PER_BUCKET:
                break
            row_sources = support_keys(row)
            if row_sources.isdisjoint(selected_sources):
                selected.append(row)
                selected_sources.update(row_sources)
                count += 1
        per_bucket[name] = count
    if any(value != TARGET_PER_BUCKET for value in per_bucket.values()):
        raise RuntimeError(
            f"M16-S target unavailable without relaxing source disjointness: {per_bucket}; "
            f"target_per_bucket={TARGET_PER_BUCKET}"
        )
    if len({str(row["qid"]) for row in selected}) != 2 * TARGET_PER_BUCKET:
        raise RuntimeError("M16-S question IDs are not unique")
    selected_support = set().union(*(support_keys(row) for row in selected))
    if selected_support & previous_sources:
        raise RuntimeError("M16-S support source overlaps prior evaluation cohorts")
    return sorted(selected, key=lambda row: str(row["qid"])), {
        "previous_question_count": len(previous_questions),
        "previous_support_source_count": len(previous_sources),
        "eligible_by_bucket": {name: len(rows) for name, rows in candidates.items()},
        "selected_by_bucket": per_bucket,
    }


def table_text(row: dict[str, Any]) -> str:
    table = row.get("table") or {}
    lines = [f"Table title: {row.get('title') or ''}"]
    if table.get("table_name"):
        lines.append(f"Table name: {table['table_name']}")
    header = [str(item.get("column_name") or "") for item in table.get("header") or []]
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
    archive = args.archive.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    required = ["MMQA_train.jsonl.gz", "MMQA_tables.jsonl.gz", "MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz"]
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        raise SystemExit(f"missing official MMQA files: {missing}")

    train = load_jsonl_gz(raw / "MMQA_train.jsonl.gz")
    previous = prior_rows(PROJECT_ROOT)
    selected, selection = select_cohort(train, previous)

    tables = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_tables.jsonl.gz")}
    texts = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_texts.jsonl.gz")}
    images = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_images.jsonl.gz")}
    context_keys: set[tuple[str, str]] = set()
    for row in selected:
        metadata = row.get("metadata") or {}
        context_keys.update(("text", str(doc_id)) for doc_id in metadata.get("text_doc_ids") or [])
        if metadata.get("table_id"):
            context_keys.add(("table", str(metadata["table_id"])))
        context_keys.update(("image", str(doc_id)) for doc_id in metadata.get("image_doc_ids") or [])
    sources = {"text": texts, "table": tables, "image": images}
    for modality, doc_id in sorted(context_keys):
        if doc_id not in sources[modality]:
            raise RuntimeError(f"missing {modality} context {doc_id}")

    image_output = output / "images"
    image_output.mkdir(parents=True, exist_ok=True)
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
            if not destination.is_file():
                with archive_handle.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
            image_paths[doc_id] = str(destination)

    evaluator_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    for row in selected:
        metadata = row.get("metadata") or {}
        evaluator_rows.append({
            "qid": str(row["qid"]),
            "split": "independent",
            "question": row["question"],
            "question_type": metadata.get("type"),
            "required_modalities": sorted(set(metadata.get("modalities") or [])),
            "metadata_context_ids": {
                "text": [str(value) for value in metadata.get("text_doc_ids") or []],
                "table": str(metadata["table_id"]) if metadata.get("table_id") else None,
                "image": [str(value) for value in metadata.get("image_doc_ids") or []],
            },
            "supporting_context": row.get("supporting_context") or [],
            "answers": row.get("answers") or [],
            "intermediate_answers": metadata.get("intermediate_answers") or [],
            "gold_scope": "evaluator_only_not_sent_to_gateway_or_reader",
        })
        request_rows.append({
            "qid": str(row["qid"]),
            "split": "independent",
            "question": row["question"],
            "required_modalities": sorted(set(metadata.get("modalities") or [])),
            "question_type": metadata.get("type"),
            "request_material_scope": "query_only_no_answers_or_support_ids",
        })

    corpus_rows: list[dict[str, Any]] = []
    for modality, doc_id in sorted(context_keys):
        source = sources[modality][doc_id]
        if modality == "text":
            content = str(source.get("text") or "")
            corpus_rows.append({
                "item_id": f"text:{doc_id}", "source_id": doc_id,
                "source_name": source.get("title") or doc_id, "modality": "TEXT",
                "content": content, "source_url": source.get("url"),
                "evidence_modalities": ["text"],
                "source_hash_sha256": hashlib.sha256(content.encode()).hexdigest(),
            })
        elif modality == "table":
            content = table_text(source)
            table = source.get("table") or {}
            corpus_rows.append({
                "item_id": f"table:{doc_id}", "source_id": doc_id,
                "source_name": source.get("title") or doc_id, "modality": "TABLE",
                "content": content, "table": table, "source_url": source.get("url"),
                "evidence_modalities": ["text"],
                "table_identity": {"table_id": doc_id, "row_count": len(table.get("table_rows") or []),
                                    "column_count": len(table.get("header") or [])},
                "source_hash_sha256": hashlib.sha256(content.encode()).hexdigest(),
            })
        else:
            image_path = Path(image_paths[doc_id])
            corpus_rows.append({
                "item_id": f"image:{doc_id}", "source_id": doc_id,
                "source_name": source.get("title") or doc_id, "modality": "IMAGE",
                "content": "", "image_path": str(image_path), "archive_path": source.get("path"),
                "source_url": source.get("url"), "evidence_modalities": ["visual"],
                "source_hash_sha256": sha256_file(image_path),
            })

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "frozen_evaluator.jsonl", evaluator_rows)
    write_jsonl(output / "frozen_requests.jsonl", request_rows)
    write_jsonl(output / "corpus_manifest.jsonl", corpus_rows)
    previous_sources = set().union(*(support_keys(row) for row in previous)) if previous else set()
    selected_sources = set().union(*(support_keys(row) for row in selected))
    summary = {
        "schema": "omni-rag-m16s-mmqa-freeze-v1",
        "official_repository": "https://github.com/allenai/multimodalqa",
        "official_split": "train_for_fresh_bounded_evaluation_source_disjoint_m16j_to_m16r",
        "raw_file_sha256": {name: sha256_file(raw / name) for name in required},
        "source_archive_sha256": sha256_file(archive),
        "source_archive_bytes": archive.stat().st_size,
        "question_count": len(selected),
        "bucket_counts": {name: sum(bucket(row) == name for row in selected) for name in ("image_table", "image_text")},
        "previous_question_count": selection["previous_question_count"],
        "previous_support_source_count": selection["previous_support_source_count"],
        "eligible_by_bucket_after_prior_exclusion": selection["eligible_by_bucket"],
        "selected_support_source_count": len(selected_sources),
        "support_source_overlap_with_prior": bool(selected_sources & previous_sources),
        "question_id_overlap_with_prior": bool({str(row["qid"]) for row in selected} & {str(row.get("qid")) for row in previous}),
        "selection_policy": "qid_ascending_within_predeclared_modality_buckets_and_support-source-disjointness_only",
        "not_selected_by": ["gold_answerability", "retrieval_success", "native_payload_availability", "cap_five_expectation"],
        "corpus_context_count": len(corpus_rows),
        "corpus_context_counts_by_modality": {modality: sum(row["modality"] == modality for row in corpus_rows) for modality in ("TEXT", "TABLE", "IMAGE")},
        "request_material": "query_only_no_answers_or_support_ids",
        "gold_storage": "frozen_evaluator.jsonl_only",
        "cohort_sha256": sha256_json([row["qid"] for row in evaluator_rows]),
    }
    write_json(output / "freeze_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
