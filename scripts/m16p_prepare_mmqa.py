#!/usr/bin/env python3
"""Freeze a fresh, source-disjoint MultiModalQA M16-P cohort.

The cohort is drawn from the official MMQA training split, which was not used
as the M16-J/M16-K evaluation population.  Gold labels remain evaluator-only;
the request and corpus manifests contain no answers or supporting-context
labels.  Corpus construction uses each selected question's original
candidate-context inventory, not its gold support IDs.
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
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation-data" / "m16p" / "frozen_v1"
DEFAULT_ARCHIVE = Path("/tmp/m16j_mmqa_images.zip")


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


def prior_support_keys(project_root: Path) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for relative in (
        "evaluation-data/m16j/frozen/frozen_evaluator.jsonl",
        "evaluation-data/m16j/frozen_v2/frozen_evaluator.jsonl",
        "evaluation-data/m16k/frozen_v1/frozen_evaluator.jsonl",
        "evaluation-data/m16o/frozen_v1/frozen_evaluator.jsonl",
    ):
        path = project_root / relative
        if not path.is_file():
            continue
        for row in load_jsonl(path):
            result.update(support_keys(row))
    return result


def prior_question_ids(project_root: Path) -> set[str]:
    result: set[str] = set()
    for relative in (
        "evaluation-data/m16j/frozen/frozen_requests.jsonl",
        "evaluation-data/m16j/frozen_v2/frozen_requests.jsonl",
        "evaluation-data/m16k/frozen_v1/frozen_requests.jsonl",
        "evaluation-data/m16o/frozen_v1/frozen_requests.jsonl",
    ):
        path = project_root / relative
        if not path.is_file():
            continue
        result.update(str(row.get("qid")) for row in load_jsonl(path) if row.get("qid"))
    return result


def select_cohort(
    train: list[dict[str, Any]],
    prior_sources: set[tuple[str, str]],
    prior_questions: set[str] | None = None,
    development_count: int = 20,
    evaluation_count: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Greedily select stable balanced rows with disjoint support sources."""
    required_by_bucket = {
        "image_table": (development_count // 2, evaluation_count // 2),
        "image_text": (development_count // 2, evaluation_count // 2),
    }
    candidates = {
        name: sorted(
            (
                row for row in train
                if bucket(row) == name
                and support_keys(row).isdisjoint(prior_sources)
                and str(row.get("qid")) not in (prior_questions or set())
            ),
            key=lambda row: str(row["qid"]),
        )
        for name in required_by_bucket
    }
    development: list[dict[str, Any]] = []
    development_sources = set(prior_sources)
    for name, (dev_count, _eval_count) in required_by_bucket.items():
        for row in candidates[name]:
            if len([item for item in development if bucket(item) == name]) >= dev_count:
                break
            if support_keys(row).isdisjoint(development_sources):
                development.append(row)
                development_sources.update(support_keys(row))

    evaluation: list[dict[str, Any]] = []
    evaluation_sources = set(development_sources)
    for name, (_dev_count, eval_count) in required_by_bucket.items():
        for row in candidates[name]:
            if len([item for item in evaluation if bucket(item) == name]) >= eval_count:
                break
            if str(row["qid"]) in {str(item["qid"]) for item in development}:
                continue
            if support_keys(row).isdisjoint(evaluation_sources):
                evaluation.append(row)
                evaluation_sources.update(support_keys(row))

    expected_dev = sum(item[0] for item in required_by_bucket.values())
    expected_eval = sum(item[1] for item in required_by_bucket.values())
    if len(development) != expected_dev or len(evaluation) != expected_eval:
        raise RuntimeError(
            f"unable to construct source-disjoint cohort: development={len(development)}/{expected_dev}, "
            f"evaluation={len(evaluation)}/{expected_eval}"
        )
    if set(str(row["qid"]) for row in development) & set(str(row["qid"]) for row in evaluation):
        raise RuntimeError("development/evaluation question overlap")
    if set().union(*(support_keys(row) for row in development)) & set().union(*(support_keys(row) for row in evaluation)):
        raise RuntimeError("development/evaluation supporting-source overlap")
    return sorted(development, key=lambda row: str(row["qid"])), sorted(evaluation, key=lambda row: str(row["qid"]))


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
    required = ["MMQA_train.jsonl.gz", "MMQA_tables.jsonl.gz", "MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz"]
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        raise SystemExit(f"missing official MMQA files: {missing}")

    train = load_jsonl_gz(raw / "MMQA_train.jsonl.gz")
    prior = prior_support_keys(PROJECT_ROOT)
    prior_questions = prior_question_ids(PROJECT_ROOT)
    development, evaluation = select_cohort(train, prior, prior_questions=prior_questions)
    selected = [("development", row) for row in development] + [("held_out", row) for row in evaluation]

    tables = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_tables.jsonl.gz")}
    texts = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_texts.jsonl.gz")}
    images = {str(row["id"]): row for row in load_jsonl_gz(raw / "MMQA_images.jsonl.gz")}
    context_keys: set[tuple[str, str]] = set()
    for _split, row in selected:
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
                "table": str(metadata["table_id"]) if metadata.get("table_id") else None,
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
            content = source.get("text") or ""
            corpus_rows.append({
                "item_id": f"text:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TEXT", "content": content, "source_url": source.get("url"),
                "evidence_modalities": ["text"], "source_hash_sha256": hashlib.sha256(str(content).encode("utf-8")).hexdigest(),
            })
        elif modality == "table":
            source = tables[doc_id]
            content = table_text(source)
            table = source.get("table") or {}
            corpus_rows.append({
                "item_id": f"table:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id,
                "modality": "TABLE", "content": content, "table": table, "source_url": source.get("url"),
                "evidence_modalities": ["text"], "table_identity": {
                    "table_id": doc_id,
                    "row_count": len(table.get("table_rows") or []),
                    "column_count": len(table.get("header") or []),
                }, "source_hash_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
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
    summary = {
        "schema": "omni-rag-m16p-mmqa-freeze-v1",
        "official_repository": "https://github.com/allenai/multimodalqa",
        "official_split": "train_for_fresh_bounded_evaluation_source_disjoint_m16j_to_m16o",
        "raw_file_sha256": {name: sha256_file(raw / name) for name in required},
        "source_archive_sha256": sha256_file(archive),
        "source_archive_bytes": archive.stat().st_size,
        "development_count": len(development),
        "evaluation_count": len(evaluation),
        "development_bucket_counts": {name: sum(bucket(row) == name for row in development) for name in ("image_table", "image_text")},
        "evaluation_bucket_counts": {name: sum(bucket(row) == name for row in evaluation) for name in ("image_table", "image_text")},
        "previous_m16j_m16k_support_overlap": False,
        "previous_m16o_support_overlap": False,
        "development_evaluation_support_overlap": False,
        "question_id_overlap_with_prior": False,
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
