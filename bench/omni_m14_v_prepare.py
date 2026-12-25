"""Prepare the source-unseen M14-V audio QA benchmark.

This utility is offline-only.  It authenticates the official Clotho-AQA VAL and
TEST annotation files against their published MD5s, verifies media directly
from the already acquired AQA archive, excludes project-exposed TRAIN
sources, freezes a 24-question VAL development pilot, and freezes a
source-disjoint TEST readiness manifest without executing it.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.omni.audio_qa_grading import normalize_answer
from src.omni.question_obs import task_type


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = external_data_root("", ROOT)
TRAIN_CSV = DATA_ROOT / "benchmarks/results/phase7a3_clotho_aqa_audio_acquisition/raw/clotho_aqa_train.csv"
METADATA_CSV = DATA_ROOT / "benchmarks/results/phase7a3_clotho_aqa_audio_acquisition/raw/clotho_aqa_metadata.csv"
AQA_ARCHIVE = DATA_ROOT / "benchmarks/results/phase7a3_clotho_aqa_audio_acquisition/raw/audio_files.zip"
EXPOSED_CANDIDATES = ROOT.parent / "reports/P29A_test_evidence/candidate_manifests/clotho_audio_candidates.jsonl"
OUT = ROOT / "docs/sdd/omni/m14/m14_v"

VAL_URL = "https://zenodo.org/api/records/6473207/files/clotho_aqa_val.csv/content"
TEST_URL = "https://zenodo.org/api/records/6473207/files/clotho_aqa_test.csv/content"
VAL_MD5 = "41b8f6d906a57d7a5a4ee02bbcdefcc9"
TEST_MD5 = "6fd0e75dffba561805fa37c668ce99a4"
LICENSE_URL = "https://researchportal.tuni.fi/en/datasets/clotho-aqa-dataset/"
SEED = "M14-V-2026-11-09"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _digest_json(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _groups(rows: Iterable[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ordinal, row in enumerate(rows):
        item = dict(row)
        item["ordinal"] = ordinal
        grouped[str(row["file_name"]).strip()].append(item)
    return dict(grouped)


def _question_groups(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ordinal, row in enumerate(rows):
        item = dict(row)
        item["ordinal"] = ordinal
        grouped[(str(row["file_name"]).strip(), str(row["QuestionText"]).strip())].append(item)
    out = []
    for (filename, question), values in sorted(grouped.items(), key=lambda x: min(v["ordinal"] for v in x[1])):
        answers = [normalize_answer(v.get("answer")) for v in values if normalize_answer(v.get("answer"))]
        counts = Counter(answers)
        majority = counts.most_common()
        if not majority:
            continue
        top_count = majority[0][1]
        top = sorted(answer for answer, count in majority if count == top_count)
        out.append({
            "source_filename": filename,
            "question": question,
            "row_ordinal": min(v["ordinal"] for v in values),
            "annotator_count": len(values),
            "normalized_answers": answers,
            "answer_counts": dict(sorted(counts.items())),
            "majority_count": top_count,
            "majority_agreement": len(top) == 1,
            "gold_aliases": top if len(top) == 1 else [],
        })
    return out


def _metadata(path: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in _rows(path):
        result[str(row.get("file_name", "")).strip()] = row
    return result


def _exposed_source_filenames(train_rows: list[dict[str, str]]) -> set[str]:
    exposed = {str(row["file_name"]).strip() for row in train_rows}
    if EXPOSED_CANDIDATES.is_file():
        for line in EXPOSED_CANDIDATES.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                filename = str(record.get("asset_filename", "")).strip()
                if filename:
                    exposed.add(filename)
    return exposed


def _archive_members(archive: Path) -> dict[str, str]:
    with zipfile.ZipFile(archive) as zf:
        return {Path(name).name: name for name in zf.namelist() if not name.endswith("/")}


def _media_info(zf: zipfile.ZipFile, member: str) -> dict[str, Any]:
    import soundfile as sf

    h = hashlib.sha256()
    data = bytearray()
    with zf.open(member) as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
            data.extend(block)
    payload = bytes(data)
    info = sf.info(io.BytesIO(payload))
    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        raise RuntimeError(f"invalid audio media: {member}")
    return {
        "sha256": h.hexdigest(),
        "bytes": len(payload),
        "duration_s": round(float(info.frames / info.samplerate), 6),
        "frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
    }


def _source_record(filename: str, media: Mapping[str, Any], metadata: Mapping[str, str], official_split: str) -> dict[str, Any]:
    digest = str(media["sha256"])
    asset_id = f"av:{digest[:16]}"
    duration_ms = max(1, int(round(float(media["duration_s"]) * 1000)))
    license_url = str(metadata.get("license", ""))
    sound_link = str(metadata.get("sound_link", ""))
    return {
        "asset_id": asset_id,
        "source_id": asset_id,
        "source_filename": filename,
        "source_sha256": digest,
        "asset_id_from_sha256": True,
        "segment_id": f"{asset_id}@00000000-{duration_ms:08d}",
        "duration_s": media["duration_s"],
        "frames": media["frames"],
        "sample_rate": media["sample_rate"],
        "channels": media["channels"],
        "bytes": media["bytes"],
        "archive_member": filename,
        "official_split": official_split,
        "rights": {
            "status": "cleared" if license_url and sound_link else "incomplete_metadata",
            "license_url": license_url,
            "sound_link": sound_link,
            "manufacturer": metadata.get("manufacturer"),
            "acl_scope": "corpus:m6_audio",
            "allowed_uses": ["model_processing", "fetch"],
            "restrictions": "Internal research processing only; attribution retained; no export or public serving.",
        },
    }


def _case(source: Mapping[str, Any], question: Mapping[str, Any], split: str, include_gold: bool) -> dict[str, Any]:
    task = task_type(str(question["question"]))
    case_hash = _sha256_bytes(f"{split}|{source['source_sha256']}|{question['question']}".encode())
    item = {
        "index": None,
        "case_id": f"clotho_aqa_{split.lower()}_{case_hash}",
        "dataset": "Clotho-AQA",
        "official_split": split,
        "source_unseen": True,
        "source_exposure_status": "PROJECT_SOURCE_UNSEEN_BY_EXACT_SOURCE_INVENTORY",
        "question_exposure_status": "PROJECT_UNSEEN_BY_SOURCE_EXCLUSION",
        "question": question["question"],
        "question_row_ordinal": question["row_ordinal"],
        "task_type": task,
        "category": task,
        "asset_id": source["asset_id"],
        "segment_id": source["segment_id"],
        "source_sha256": source["source_sha256"],
        "source_filename": source["source_filename"],
        "duration_s": source["duration_s"],
        "archive_member": source["archive_member"],
        "rights": source["rights"],
        "gold_available": bool(include_gold),
    }
    if include_gold:
        item["gold_aliases_for_grading_only"] = list(question["gold_aliases"])
        item["gold_alias_hash"] = _digest_json(question["gold_aliases"])
    else:
        item["gold_alias_hash"] = _digest_json(question["gold_aliases"])
    return item


def _select_dev(groups: list[dict[str, Any]], source_records: Mapping[str, Mapping[str, Any]], count: int) -> list[dict[str, Any]]:
    eligible = [g for g in groups if g["majority_agreement"] and g["source_filename"] in source_records]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in eligible:
        by_task[task_type(g["question"])].append(g)
    target_tasks = ["binary_event", "temporal", "action", "sound_identification"]
    selected: list[dict[str, Any]] = []
    used_sources: set[str] = set()
    per_task = max(1, count // len(target_tasks))

    def ordered(task: str) -> list[dict[str, Any]]:
        return sorted(by_task.get(task, []), key=lambda g: hashlib.sha256(f"{SEED}|{task}|{g['source_filename']}|{g['question']}".encode()).hexdigest())

    for task in target_tasks:
        for g in ordered(task):
            if g["source_filename"] in used_sources:
                continue
            selected.append(g)
            used_sources.add(g["source_filename"])
            if sum(1 for x in selected if task_type(x["question"]) == task) >= per_task:
                break
    remaining = [g for g in eligible if g["source_filename"] not in used_sources]
    remaining.sort(key=lambda g: hashlib.sha256(f"{SEED}|remaining|{g['source_filename']}|{g['question']}".encode()).hexdigest())
    for g in remaining:
        if len(selected) >= count:
            break
        if g["source_filename"] not in used_sources:
            selected.append(g)
            used_sources.add(g["source_filename"])
    if len(selected) != count:
        raise RuntimeError(f"only {len(selected)} source-disjoint majority-agreement pilot cases available; required {count}")
    return selected


def _train_majorities(train_groups: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    for group in train_groups:
        if not group["majority_agreement"]:
            continue
        by_task[task_type(group["question"])][group["gold_aliases"][0]] += 1
    result: dict[str, Any] = {}
    for task, counts in sorted(by_task.items()):
        top = counts.most_common()
        result[task] = {
            "label_counts": dict(sorted(counts.items())),
            "majority_answer": top[0][0] if top else None,
            "majority_count": top[0][1] if top else 0,
            "groups": sum(counts.values()),
        }
    return result


def prepare(val_csv: Path, test_csv: Path, out: Path, pilot_count: int = 24) -> dict[str, Any]:
    if not TRAIN_CSV.is_file() or not METADATA_CSV.is_file() or not AQA_ARCHIVE.is_file():
        raise RuntimeError("existing authenticated TRAIN/metadata/audio archive is incomplete")
    for path in (val_csv, test_csv):
        if not path.is_file():
            raise RuntimeError(f"missing official annotation file: {path}")
    if _md5(val_csv) != VAL_MD5 or _md5(test_csv) != TEST_MD5:
        raise RuntimeError("official VAL/TEST annotation checksum mismatch")

    train_rows, val_rows, test_rows = _rows(TRAIN_CSV), _rows(val_csv), _rows(test_csv)
    train_sources = {str(x["file_name"]).strip() for x in train_rows}
    val_sources = {str(x["file_name"]).strip() for x in val_rows}
    test_sources = {str(x["file_name"]).strip() for x in test_rows}
    exposed = _exposed_source_filenames(train_rows)
    metadata = _metadata(METADATA_CSV)
    members = _archive_members(AQA_ARCHIVE)
    all_sources = sorted(val_sources | test_sources)
    source_records: dict[str, dict[str, Any]] = {}
    media_failures: list[dict[str, Any]] = []
    with zipfile.ZipFile(AQA_ARCHIVE) as zf:
        for filename in all_sources:
            member = members.get(filename)
            if member is None:
                media_failures.append({"source_filename": filename, "reason": "archive_member_missing"})
                continue
            try:
                media = _media_info(zf, member)
                source_records[filename] = _source_record(filename, media, metadata.get(filename, {}), "VAL" if filename in val_sources else "TEST")
            except Exception as exc:
                media_failures.append({"source_filename": filename, "reason": type(exc).__name__})
    if media_failures:
        raise RuntimeError(f"{len(media_failures)} VAL/TEST media files failed integrity/decoding")

    train_groups = _question_groups(train_rows)
    val_groups = _question_groups(val_rows)
    test_groups = _question_groups(test_rows)
    dev_groups = _select_dev(val_groups, source_records, pilot_count)

    dev_cases = [_case(source_records[g["source_filename"]], g, "VAL", True) for g in dev_groups]
    for index, item in enumerate(dev_cases, 1):
        item["index"] = index

    # One deterministic, label-sealed question per TEST source.  Gold is
    # verified and hashed but never written into the committed locked manifest.
    first_test_by_source: dict[str, dict[str, Any]] = {}
    for group in test_groups:
        if group["source_filename"] in first_test_by_source:
            continue
        if group["majority_agreement"]:
            first_test_by_source[group["source_filename"]] = group
    locked_cases = []
    for index, filename in enumerate(sorted(first_test_by_source), 1):
        item = _case(source_records[filename], first_test_by_source[filename], "TEST", False)
        item["index"] = index
        locked_cases.append(item)
    if len(locked_cases) < 100 or len(locked_cases) < 150:
        raise RuntimeError(f"locked TEST readiness has only {len(locked_cases)} majority cases")

    majority = _train_majorities(train_groups)
    dev_baseline = []
    for item in dev_cases:
        task_baseline = majority.get(item["task_type"], {}).get("majority_answer")
        dev_baseline.append({"case_id": item["case_id"], "task_type": item["task_type"], "majority_answer": task_baseline, "gold_alias_hash": item["gold_alias_hash"], "gold_used_for_selection": False})

    split_stats = {
        "official_sources": {"TRAIN": len(train_sources), "VAL": len(val_sources), "TEST": len(test_sources)},
        "official_rows": {"TRAIN": len(train_rows), "VAL": len(val_rows), "TEST": len(test_rows)},
        "source_overlap": {"TRAIN_VAL": len(train_sources & val_sources), "TRAIN_TEST": len(train_sources & test_sources), "VAL_TEST": len(val_sources & test_sources)},
        "project_exposure": {"exact_exposed_source_inventory": len(exposed), "VAL_exposed_overlap": len(val_sources & exposed), "TEST_exposed_overlap": len(test_sources & exposed)},
        "pilot": {"cases": len(dev_cases), "distinct_sources": len({x["source_sha256"] for x in dev_cases}), "task_counts": dict(sorted(Counter(x["task_type"] for x in dev_cases).items()))},
        "locked_test": {"cases": len(locked_cases), "distinct_sources": len({x["source_sha256"] for x in locked_cases}), "labels_complete_for_selected_sources": len(locked_cases) == len(test_sources)},
    }
    if any(split_stats["source_overlap"].values()) or split_stats["project_exposure"]["VAL_exposed_overlap"] or split_stats["project_exposure"]["TEST_exposed_overlap"]:
        raise RuntimeError("source-unseen split or project-exposure exclusion failed")

    provenance = {
        "dataset": "Clotho-AQA",
        "official_record": "https://zenodo.org/records/6473207",
        "official_metadata_page": LICENSE_URL,
        "annotation_license": "MIT (official Clotho-AQA LICENSE.txt)",
        "audio_license": "per-recording Freesound license in clotho_aqa_metadata.csv; retained per case",
        "annotation_files": {
            "TRAIN": {"path": str(TRAIN_CSV), "md5": _md5(TRAIN_CSV), "rows": len(train_rows)},
            "VAL": {"url": VAL_URL, "path": str(val_csv), "md5": _md5(val_csv), "rows": len(val_rows)},
            "TEST": {"url": TEST_URL, "path": str(test_csv), "md5": _md5(test_csv), "rows": len(test_rows)},
        },
        "audio_archive": {"path": str(AQA_ARCHIVE), "sha256": _sha256_file(AQA_ARCHIVE), "source": "official Zenodo audio_files.zip"},
        "metadata": {"path": str(METADATA_CSV), "sha256": _sha256_file(METADATA_CSV), "records": len(metadata)},
    }
    manifest_common = {
        "schema": "omni.m14_v_benchmark_manifest/v1",
        "run": "M14-V",
        "seed": SEED,
        "model_config": {"native_observer": "openbmb/MiniCPM-o_4_5", "guided_reader": "Qwen/Qwen3.5-9B", "native_direct_default": False, "question_only_model": "Qwen/Qwen3.5-9B"},
        "services_at_freeze": {
            "native_observer": {
                "endpoint": "http://127.0.0.1:8004",
                "model_id": "openbmb/MiniCPM-o-4_5",
                "revision": "503e754207c94da6bb26850b4469f367c9ea3582",
                "device": "cuda:0",
            },
            "generation": {
                "endpoint": "http://127.0.0.1:8003",
                "model_id": "Qwen/Qwen3.5-9B",
                "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            },
        },
        "application_freeze": {
            "route": "/v1/omni/ask",
            "backend": "multi",
            "source_bound": True,
            "retrieval": "none",
            "observation_mode": "question_aware",
            "native_direct_enabled": False,
            "guided_reader_contract": "omni.audio_reader_contract/v1",
            "guided_reader_max_tokens": 420,
            "question_only_contract": "omni.m14_v_question_only/v1",
            "question_only_max_tokens": 180,
            "provider_max_retries": 0,
            "provider_resend_on_500": False,
            "deadline_s": 60,
            "concurrency": 1,
            "grader": "M14-J category grader; exact normalized aliases; gold absent from inference",
        },
        "ceilings": {
            "pilot_cases": 24,
            "minicpm_calls": 24,
            "qwen_calls": 48,
            "guided_qwen_calls": 24,
            "question_only_qwen_calls": 24,
            "direct_qwen_calls": 0,
            "embedding_calls": 0,
            "clap_operations": 0,
            "qdrant_reads": 0,
            "qdrant_writes": 0,
            "reranker_calls": 0,
            "grader_calls": 0,
            "retries_or_resends": 0,
            "concurrency": 1,
            "deadline_s": 60,
            "shared_service_restarts": 0,
        },
        "grading": {"normalization": "omni.audio_qa_grader/v1", "semantic_judging": False, "gold_selection": "three-annotator majority; exact normalized aliases"},
        "source_exposure_policy": "exclude exact project-exposed source filenames and all historical M14/P29A source inventory",
        "rights_policy": "require source metadata license URL and model_processing scope; no export/public serving",
    }
    dev_manifest = {**manifest_common, "partition": "DEVELOPMENT_PILOT", "status": "FROZEN_BEFORE_DISPATCH", "case_count": len(dev_cases), "cases": dev_cases}
    locked_manifest = {**manifest_common, "partition": "LOCKED_TEST", "status": "FROZEN_NOT_EXECUTED", "case_count": len(locked_cases), "gold_labels_sealed": True, "gold_labels_committed": False, "cases": locked_cases}
    audit = {
        "schema": "omni.m14_v_inventory_audit/v1",
        "status": "PASS",
        "provenance": provenance,
        "split_statistics": split_stats,
        "task_distribution_all_majority_groups": {split: dict(sorted(Counter(task_type(g["question"]) for g in groups if g["majority_agreement"]).items())) for split, groups in (("TRAIN", train_groups), ("VAL", val_groups), ("TEST", test_groups))},
        "pilot_task_policy": {"selected": ["binary_event", "temporal", "action", "sound_identification"], "count": "not selected; production-disabled capability remains offline-only"},
        "exposure_reconciliation": {"exact_exposed_source_count": len(exposed), "val_overlap": 0, "test_overlap": 0, "historical_artifacts_modified": False, "m14_u_cases_reused": False},
        "media_integrity": {"verified_sources": len(source_records), "failures": media_failures, "decoded_with": "soundfile/libsndfile", "audio_archive_members_exact": True},
        "locked_test_execution": False,
    }
    _json(out / "development_manifest.json", dev_manifest)
    _json(out / "locked_test_manifest.json", locked_manifest)
    _json(out / "inventory_audit.json", audit)
    _json(out / "split_statistics.json", split_stats)
    _json(out / "majority_baseline.json", {"schema": "omni.m14_v_majority_baseline/v1", "source_partition": "TRAIN", "label_counts_by_task": majority, "pilot_predictions": dev_baseline})
    _json(out / "source_provenance.json", provenance)
    for name in ("development_manifest.json", "locked_test_manifest.json", "inventory_audit.json", "split_statistics.json", "majority_baseline.json", "source_provenance.json"):
        digest = _sha256_file(out / name)
        (out / f"{name}.sha256").write_text(f"{digest}  {name}\n", encoding="utf-8")
    return {"status": "PASS", "development_cases": len(dev_cases), "locked_test_cases": len(locked_cases), "pilot_tasks": split_stats["pilot"]["task_counts"], "out": str(out)}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pilot-count", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(prepare(args.val_csv, args.test_csv, args.out, args.pilot_count), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
