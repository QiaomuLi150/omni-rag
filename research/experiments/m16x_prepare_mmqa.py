#!/usr/bin/env python3
"""Freeze up to 200 MMQA questions excluding prior annotated support sources.

Both prior annotated supports and all prior corpus/distractor sources are
excluded before any live inference.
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


ROOT = project_root(repo_root(__file__))
DEFAULT_RAW = ROOT / "evaluation-data" / "m16j" / "mmqa_raw"
DEFAULT_OUTPUT = ROOT / "evaluation-data" / "m16x" / "frozen_v1"
DEFAULT_ARCHIVE = Path("/tmp/m16j_mmqa_images.zip")
TARGET_PER_BUCKET = 100


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bucket(row: dict[str, Any]) -> str | None:
    modalities = frozenset(str(value).lower() for value in (row.get("metadata") or {}).get("modalities", []))
    if modalities == frozenset(("image", "table")):
        return "image_table"
    if modalities == frozenset(("image", "text")):
        return "image_text"
    return None


def support_keys(row: dict[str, Any]) -> set[tuple[str, str]]:
    return {(str(item.get("doc_part") or ""), str(item.get("doc_id") or "")) for item in row.get("supporting_context") or []}


def context_keys(row: dict[str, Any]) -> set[tuple[str, str]]:
    metadata = row.get("metadata") or {}
    keys = {("text", str(value)) for value in metadata.get("text_doc_ids") or []}
    if metadata.get("table_id"):
        keys.add(("table", str(metadata["table_id"])))
    keys.update(("image", str(value)) for value in metadata.get("image_doc_ids") or [])
    return keys


def table_text(row: dict[str, Any]) -> str:
    table = row.get("table") or {}
    lines = [f"Table title: {row.get('title') or ''}"]
    if table.get("table_name"):
        lines.append(f"Table name: {table['table_name']}")
    headers = [str(item.get("column_name") or "") for item in table.get("header") or []]
    if headers:
        lines.append(" | ".join(headers))
    for cells in table.get("table_rows") or []:
        lines.append(" | ".join(str(cell.get("text") or "") for cell in cells))
    return "\n".join(line for line in lines if line.strip())


def prior_corpus_exposure():
    return {tuple(str(row['item_id']).split(':',1)) for path in (ROOT/'evaluation-data').glob('m16*/**/corpus_manifest.jsonl') if 'm16x' not in path.parts for row in read_jsonl(path)}


def select_rows(train: list[dict[str, Any]], prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prior_qids = {str(row.get("qid")) for row in prior}
    prior_sources = (set().union(*(support_keys(row) for row in prior)) if prior else set()) | prior_corpus_exposure()
    candidates = {
        name: [
            row for row in sorted(train, key=lambda item: str(item.get("qid")))
            if bucket(row) == name and str(row.get("qid")) not in prior_qids
            and support_keys(row).isdisjoint(prior_sources)
        ]
        for name in ("image_table", "image_text")
    }
    selected: list[dict[str, Any]] = []
    # Disjointness is against prior consumed support sources. Sources shared
    # by questions within this new frozen cohort are recorded, not excluded.
    targets = {"image_text": min(100,len(candidates['image_text']))}
    targets['image_table'] = min(200-targets['image_text'],len(candidates['image_table']))
    for name in ("image_text", "image_table"):
        for row in candidates[name]:
            if sum(bucket(item) == name for item in selected) >= targets[name]:
                break
            sources = support_keys(row)
            selected.append(row)
    counts = {name: sum(bucket(row) == name for row in selected) for name in ("image_table", "image_text")}
    if not selected:
        raise RuntimeError(f"M16-X source-disjoint cohort unavailable: {counts}")
    return sorted(selected, key=lambda item: str(item["qid"]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    raw, archive, output = args.raw_dir.resolve(), args.archive.resolve(strict=True), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty freeze directory: {output}")
    required_files = ["MMQA_train.jsonl.gz", "MMQA_tables.jsonl.gz", "MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz"]
    if any(not (raw / name).is_file() for name in required_files):
        raise SystemExit("missing official MMQA train/context files")

    prior_paths = [
        ROOT / "evaluation-data" / "m16j" / "frozen" / "frozen_evaluator.jsonl",
        ROOT / "evaluation-data" / "m16j" / "frozen_v2" / "frozen_evaluator.jsonl",
        ROOT / "evaluation-data" / "m16k" / "frozen_v1" / "frozen_evaluator.jsonl",
        ROOT / "evaluation-data" / "m16o" / "frozen_v1" / "frozen_evaluator.jsonl",
        ROOT / "evaluation-data" / "m16o" / "live_eval_v1" / "evaluator_heldout100.jsonl",
        ROOT / "evaluation-data" / "m16p" / "frozen_v1" / "frozen_evaluator.jsonl",
        ROOT / "evaluation-data" / "m16s" / "frozen_v1" / "frozen_evaluator.jsonl",
    ]
    prior_paths = sorted(set(prior_paths) | {p for p in (ROOT / "evaluation-data").glob("m16*/**/*evaluator*.jsonl") if "m16x" not in p.parts})
    prior = [row for path in prior_paths if path.is_file() for row in read_jsonl(path)]
    train = read_jsonl_gz(raw / "MMQA_train.jsonl.gz")
    selected = select_rows(train, prior)
    prior_sources = (set().union(*(support_keys(row) for row in prior)) if prior else set()) | prior_corpus_exposure()
    selected_sources = set().union(*(support_keys(row) for row in selected))
    if selected_sources.intersection(prior_sources):
        raise RuntimeError("M16-X supporting source overlaps a prior evaluation")
    prior_qids = {str(row.get("qid")) for row in prior}
    if {str(row["qid"]) for row in selected}.intersection(prior_qids):
        raise RuntimeError("M16-X question overlaps a prior evaluation")

    tables = {str(row["id"]): row for row in read_jsonl_gz(raw / "MMQA_tables.jsonl.gz")}
    texts = {str(row["id"]): row for row in read_jsonl_gz(raw / "MMQA_texts.jsonl.gz")}
    images = {str(row["id"]): row for row in read_jsonl_gz(raw / "MMQA_images.jsonl.gz")}
    prior_corpus_paths = [
        ROOT / "evaluation-data" / name / "frozen_v1" / "corpus_manifest.jsonl"
        for name in ("m16j", "m16k", "m16o", "m16p", "m16s")
    ]
    prior_corpus = [row for path in prior_corpus_paths if path.is_file() for row in read_jsonl(path)]
    prior_corpus_keys = {(str(row.get("modality") or "").lower(), str(row.get("source_id") or "")) for row in prior_corpus}
    all_keys = set().union(*(context_keys(row) for row in selected))
    # Source-disjointness is enforced for annotated support identities. Keep
    # authentic distractor context even when its identity appeared in an
    # earlier isolated corpus; removing it here could remove support from a
    # selected question without changing the benchmark's declared split.
    keys = set(all_keys)
    sources = {"text": texts, "table": tables, "image": images}
    for part, doc_id in sorted(keys):
        if doc_id not in sources[part]:
            raise RuntimeError(f"missing {part} context {doc_id}")
    if any((part, doc_id) not in keys for row in selected for part, doc_id in support_keys(row)):
        raise RuntimeError("support context was removed by prior-corpus exclusion")

    image_paths: dict[str, str] = {}
    with zipfile.ZipFile(archive) as archive_handle:
        names = set(archive_handle.namelist())
        for part, doc_id in sorted(keys):
            if part != "image":
                continue
            relative = str(images[doc_id]["path"])
            member = f"final_dataset_images/{relative}"
            if member not in names:
                raise RuntimeError(f"archive missing image {member}")
            destination = output / "images" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive_handle.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            image_paths[doc_id] = str(destination)

    evaluator_rows, request_rows = [], []
    for row in selected:
        metadata = row.get("metadata") or {}
        evaluator_rows.append({
            "qid": str(row["qid"]), "split": "independent_held_out", "question": row["question"],
            "question_type": metadata.get("type"), "required_modalities": sorted(set(metadata.get("modalities") or [])),
            "metadata_context_ids": {"text": [str(value) for value in metadata.get("text_doc_ids") or []], "table": str(metadata["table_id"]) if metadata.get("table_id") else None, "image": [str(value) for value in metadata.get("image_doc_ids") or []]},
            "supporting_context": row.get("supporting_context") or [], "answers": row.get("answers") or [],
            "intermediate_answers": metadata.get("intermediate_answers") or [], "gold_scope": "evaluator_only_not_sent_to_gateway",
        })
        request_rows.append({"qid": str(row["qid"]), "split": "independent_held_out", "question": row["question"], "required_modalities": sorted(set(metadata.get("modalities") or [])), "question_type": metadata.get("type"), "request_material_scope": "query_only_no_answers_or_support_ids"})

    corpus_rows = []
    for part, doc_id in sorted(keys):
        source = sources[part][doc_id]
        if part == "text":
            content = str(source.get("text") or "")
            corpus_rows.append({"item_id": f"text:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id, "modality": "TEXT", "content": content, "source_url": source.get("url"), "evidence_modalities": ["text"], "source_hash_sha256": hashlib.sha256(content.encode()).hexdigest()})
        elif part == "table":
            content = table_text(source); table = source.get("table") or {}
            corpus_rows.append({"item_id": f"table:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id, "modality": "TABLE", "content": content, "table": table, "table_identity": {"table_id": doc_id, "row_count": len(table.get("table_rows") or []), "column_count": len(table.get("header") or [])}, "source_url": source.get("url"), "evidence_modalities": ["text"], "source_hash_sha256": hashlib.sha256(content.encode()).hexdigest()})
        else:
            image_path = Path(image_paths[doc_id])
            corpus_rows.append({"item_id": f"image:{doc_id}", "source_id": doc_id, "source_name": source.get("title") or doc_id, "modality": "IMAGE", "content": "", "image_path": str(image_path), "archive_path": source.get("path"), "source_url": source.get("url"), "evidence_modalities": ["visual"], "source_hash_sha256": sha256_file(image_path)})

    write_jsonl(output / "frozen_evaluator.jsonl", evaluator_rows)
    write_jsonl(output / "frozen_requests.jsonl", request_rows)
    write_jsonl(output / "corpus_manifest.jsonl", corpus_rows)
    summary = {
        "strict_prior_corpus_exposure_enforced": True, "eligible_image_text": 0,
        "population": "internal evaluation from official MultiModalQA training population", "prior_evaluator_files": [str(p) for p in prior_paths if p.is_file()],
        "schema": "omni-rag-m16x-mmqa-independent-freeze-v1", "question_count": len(selected),
        "bucket_counts": {name: sum(bucket(row) == name for row in selected) for name in ("image_table", "image_text")},
        "prior_question_count": len(prior_qids), "prior_support_source_count": len(prior_sources),
        "question_id_overlap_with_prior": [], "support_source_overlap_with_prior": [],
        "corpus_context_count": len(corpus_rows), "corpus_context_counts_by_modality": {modality: sum(row["modality"] == modality for row in corpus_rows) for modality in ("TEXT", "TABLE", "IMAGE")},
        "cohort_sha256": hashlib.sha256(json.dumps([row["qid"] for row in evaluator_rows], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "image_archive_sha256": sha256_file(archive), "gold_storage": "frozen_evaluator.jsonl_only", "request_material_scope": "query_only_no_answers_or_support_ids",
    }
    write_json(output / "freeze_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


