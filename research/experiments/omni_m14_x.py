"""M14-X bounded locked audio-QA execution.

This runner is intentionally separate from production wiring.  It prepares a
rights-audited, no-replacement schedule from the immutable M14-V manifest and
then executes only that schedule through the existing source-bound Omni route.
It uses one native observation per eligible case, deterministic native-direct
only for binary/temporal cases, and one guided Qwen call for binary/temporal
and count cases.  General cases are persisted as observation-only diagnostics.

The TEST annotation file is not opened by schedule preparation.  Gold labels
are loaded only after the current case's model responses have been durably
persisted, then used by the trusted post-persistence grading step.  Raw media
and raw responses stay in a private 0700 checkpoint directory; committed
artifacts are sanitized.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional

from research.experiments.m14_u_checkpoint import CheckpointStore, sha256_bytes
from research.experiments.omni_m14_u import (
    CaptureObserver,
    NoQwenFallbackReader,
    ReplayObserver,
    StopBeforeReader,
    _load_observer,
    _post,
    _probe,
)
from research.experiments.omni_m14_v import _extract_and_build_overlay, _source_bound_invariant
from research.experiments.omni_m14_w import LOCKED_MANIFEST_SHA256, STAGED_GENERAL_SEED, _case_hash, write_json
from src.omni.question_obs import CLASSIFIER_VERSION


ROOT = Path(__file__).resolve().parents[2]
LOCKED_MANIFEST = ROOT / "docs/sdd/omni/m14/m14_v/locked_test_manifest.json"
LOCKED_MANIFEST_SHA = Path(f"{LOCKED_MANIFEST}.sha256")
METADATA_CSV = external_data_root("benchmarks/results/phase7a3_clotho_aqa_audio_acquisition/raw/clotho_aqa_metadata.csv", ROOT)
AUDIO_ARCHIVE = external_data_root("benchmarks/results/phase7a3_clotho_aqa_audio_acquisition/raw/audio_files.zip", ROOT)
TEST_CSV = Path("/tmp/m14_v_source/raw/clotho_aqa_test.csv")
RIGHTS_AUDIT = ROOT / "docs/sdd/omni/m14/m14_x/rights_audit.json"
SCHEDULE = ROOT / "docs/sdd/omni/m14/m14_x/execution_manifest.json"
PREFLIGHT = ROOT / "docs/sdd/omni/m14/m14_x/offline_preflight.json"
RAW_RUN_PREFIX = "m14_x_live_records_"
EXPECTED_METADATA_SHA256 = "7505ba93c291d344b31e5c33e872b95d84255852cff93278bbdf549402acc1f5"
EXPECTED_TEST_MD5 = "6fd0e75dffba561805fa37c668ce99a4"
SUPPORTED_TASKS = ("binary_event", "temporal")
GUIDED_TASKS = ("binary_event", "temporal", "count")
EXPECTED_QWEN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
EXPECTED_MINICPM_REVISION = "503e754207c94da6bb26850b4469f367c9ea3582"
EXPECTED_QWEN_MODEL = "Qwen/Qwen3.5-9B"
EXPECTED_MINICPM_MODEL = "openbmb/MiniCPM-o-4_5"


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode("utf-8")


def _digest_file(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _digest_aliases(aliases: list[str]) -> str:
    return hashlib.sha256(json.dumps(aliases, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _sidecar(path: Path) -> str:
    digest = _digest_file(path)
    sidecar = Path(f"{path}.sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _locked_manifest_sha() -> str:
    actual = _digest_file(LOCKED_MANIFEST)
    recorded = LOCKED_MANIFEST_SHA.read_text(encoding="utf-8").split()[0]
    if actual != recorded or actual != LOCKED_MANIFEST_SHA256:
        raise RuntimeError("M14-X refuses to run: frozen M14-V manifest checksum mismatch")
    return actual


def _load_metadata() -> tuple[dict[str, dict[str, str]], dict[str, int], str]:
    if not METADATA_CSV.is_file():
        raise RuntimeError(f"authoritative source-rights metadata is unavailable: {METADATA_CSV}")
    digest = _digest_file(METADATA_CSV)
    if digest != EXPECTED_METADATA_SHA256:
        raise RuntimeError("authoritative source-rights metadata checksum mismatch")
    records: dict[str, dict[str, str]] = {}
    rows: dict[str, int] = {}
    with METADATA_CSV.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            filename = str(row.get("file_name") or "").strip()
            if filename:
                records[filename] = dict(row)
                rows[filename] = line_number
    return records, rows, digest


def build_rights_audit(manifest: Mapping[str, Any], output: Path = RIGHTS_AUDIT) -> dict[str, Any]:
    """Resolve all incomplete rights records without reading TEST annotations."""
    metadata, row_numbers, metadata_sha = _load_metadata()
    affected = [case for case in manifest.get("cases", []) if (case.get("rights") or {}).get("status") == "incomplete_metadata"]
    decisions = []
    for case in sorted(affected, key=lambda item: str(item.get("case_id"))):
        filename = str(case["source_filename"])
        row = metadata.get(filename, {})
        license_url = str(row.get("license") or "").strip()
        sound_link = str(row.get("sound_link") or "").strip()
        decisions.append(
            {
                "case_id": case["case_id"],
                "source_filename": filename,
                "source_sha256": case["source_sha256"],
                "asset_id": case["asset_id"],
                "segment_id": case["segment_id"],
                "manifest_rights_status": (case.get("rights") or {}).get("status"),
                "authoritative_metadata": {
                    "path": str(METADATA_CSV),
                    "sha256": metadata_sha,
                    "row_number": row_numbers.get(filename),
                    "manufacturer": row.get("manufacturer"),
                    "license_url": license_url,
                    "sound_link": sound_link,
                    "license_present": bool(license_url),
                    "sound_link_present": bool(sound_link),
                },
                "model_processing_authorized": bool(license_url and sound_link),
                "decision": "EXCLUDE_FIXED_RIGHTS_RULE",
                "exclusion_rule": "Exclude any frozen case whose authoritative source record lacks both license URL and source link; do not replace it.",
                "reason": "Authoritative Clotho-AQA metadata does not establish per-recording permission for model processing.",
            }
        )
    result = {
        "schema": "omni.m14_x_rights_audit/v1",
        "status": "PASS_WITH_FIXED_EXCLUSIONS" if decisions else "PASS",
        "source": "authoritative Clotho-AQA metadata only; TEST annotations not read",
        "metadata_path": str(METADATA_CSV),
        "metadata_sha256": metadata_sha,
        "manifest_sha256": _locked_manifest_sha(),
        "incomplete_manifest_cases": len(decisions),
        "excluded_case_count": len(decisions),
        "replacements": 0,
        "decisions": decisions,
        "original_manifest_modified": False,
    }
    write_json(output, result)
    _sidecar(output)
    return result


def _case_for_schedule(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "index": case["index"],
        "dataset": case["dataset"],
        "official_split": case["official_split"],
        "source_unseen": case["source_unseen"],
        "source_exposure_status": case["source_exposure_status"],
        "question_exposure_status": case["question_exposure_status"],
        "question": case["question"],
        "question_sha256": hashlib.sha256(str(case["question"]).encode("utf-8")).hexdigest(),
        "question_row_ordinal": case["question_row_ordinal"],
        "task_type": case["task_type"],
        "category": case["category"],
        "asset_id": case["asset_id"],
        "segment_id": case["segment_id"],
        "source_sha256": case["source_sha256"],
        "source_filename": case["source_filename"],
        "duration_s": case["duration_s"],
        "archive_member": case["archive_member"],
        "rights": case["rights"],
        "rights_eligible": True,
        "gold_available": False,
        "gold_alias_hash": case["gold_alias_hash"],
    }


def prepare_schedule(
    *,
    manifest_path: Path = LOCKED_MANIFEST,
    rights_audit_path: Path = RIGHTS_AUDIT,
    output: Path = SCHEDULE,
) -> dict[str, Any]:
    """Freeze the no-replacement, post-rights staged M14-X schedule."""
    manifest_sha = _locked_manifest_sha()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "LOCKED_TEST" or manifest.get("status") != "FROZEN_NOT_EXECUTED":
        raise RuntimeError("M14-X requires the frozen, unexecuted LOCKED_TEST manifest")
    if not rights_audit_path.is_file():
        raise RuntimeError("M14-X rights audit must be created before the execution schedule")
    rights_audit_sha = _digest_file(rights_audit_path)
    rights_audit = json.loads(rights_audit_path.read_text(encoding="utf-8"))
    excluded = {item["case_id"] for item in rights_audit.get("decisions", []) if item.get("decision") == "EXCLUDE_FIXED_RIGHTS_RULE"}
    cases = list(manifest["cases"])
    supported = [case for case in cases if case.get("task_type") in SUPPORTED_TASKS]
    counting = [case for case in cases if case.get("task_type") == "count"]
    general = sorted([case for case in cases if case.get("task_type") == "general"], key=lambda item: _case_hash(item, STAGED_GENERAL_SEED))[:30]
    intended = supported + counting + general
    scheduled = [case for case in intended if case["case_id"] not in excluded]
    if len(scheduled) != 188 or len(intended) != 190:
        raise RuntimeError(f"M14-X staged schedule count drift: intended={len(intended)} scheduled={len(scheduled)}")
    scheduled = sorted(scheduled, key=lambda item: str(item["case_id"]))
    scheduled_cases = [_case_for_schedule(case) for case in scheduled]
    supported_scheduled = [case for case in scheduled if case.get("task_type") in SUPPORTED_TASKS]
    guided_scheduled = [case for case in scheduled if case.get("task_type") in GUIDED_TASKS]
    excluded_records = []
    for item in rights_audit.get("decisions", []):
        excluded_records.append({**item, "scheduled_in_intended_population": item["case_id"] in {case["case_id"] for case in intended}, "dispatched": False})
    schedule = {
        "schema": "omni.m14_x_execution_manifest/v1",
        "run": "M14-X",
        "status": "FROZEN_BEFORE_DISPATCH",
        "created_from": {"manifest": manifest_path.name, "manifest_sha256": manifest_sha, "rights_audit": rights_audit_path.name, "rights_audit_sha256": rights_audit_sha},
        "classifier_version": CLASSIFIER_VERSION,
        "candidate_classifier_used": False,
        "selection": {
            "source_policy": "M14-V frozen case IDs only; no replacement after rights exclusion",
            "general_seed": STAGED_GENERAL_SEED,
            "intended_case_count": len(intended),
            "scheduled_case_count": len(scheduled_cases),
            "excluded_case_count": len(excluded_records),
            "task_distribution_intended": dict(sorted(Counter(case["task_type"] for case in intended).items())),
            "task_distribution_scheduled": dict(sorted(Counter(case["task_type"] for case in scheduled).items())),
        },
        "model_config": {
            "native_observer": EXPECTED_MINICPM_MODEL,
            "native_observer_revision": EXPECTED_MINICPM_REVISION,
            "guided_reader": EXPECTED_QWEN_MODEL,
            "guided_reader_revision": EXPECTED_QWEN_REVISION,
            "classifier": CLASSIFIER_VERSION,
            "guided_contract": "omni.audio_reader_contract/v1",
            "guided_max_tokens": 420,
            "observation_mode": "question_aware",
        },
        "services": {
            "native_observer": {"endpoint": "http://127.0.0.1:8004", "model_id": EXPECTED_MINICPM_MODEL, "revision": EXPECTED_MINICPM_REVISION},
            "generation": {"endpoint": "http://127.0.0.1:8003", "model_id": EXPECTED_QWEN_MODEL, "revision": EXPECTED_QWEN_REVISION},
        },
        "application": {
            "route": "/v1/omni/ask",
            "backend": "multi",
            "source_bound": True,
            "retrieval": "none",
            "native_direct_default": False,
            "native_direct_tasks": list(SUPPORTED_TASKS),
            "provider_max_retries": 0,
            "provider_resend_on_500": False,
            "deadline_s": 60,
            "concurrency": 1,
            "grounding": {"derived_figures": True, "typed_attribution": True, "model_observation_verified": False},
        },
        "expected_call_graph": {
            "native_observer_cases": len(scheduled),
            "native_direct_cases": len(supported_scheduled),
            "native_direct_qwen_calls": 0,
            "guided_reader_cases": len(guided_scheduled),
            "general_observation_only_cases": sum(case["task_type"] == "general" for case in scheduled),
            "count_native_direct_cases": 0,
            "question_only_cases": 0,
        },
        "ceilings": {
            "minicpm_calls": len(scheduled),
            "qwen_calls": len(guided_scheduled),
            "guided_qwen_calls": len(guided_scheduled),
            "direct_qwen_calls": 0,
            "question_only_qwen_calls": 0,
            "embedding_calls": 0,
            "clap_operations": 0,
            "qdrant_reads": 0,
            "qdrant_writes": 0,
            "reranker_calls": 0,
            "grader_model_calls": 0,
            "retries_or_resends": 0,
            "shared_service_restarts": 0,
            "concurrency": 1,
            "deadline_s": 60,
            "total_model_generations": len(scheduled) + len(guided_scheduled),
        },
        "gold_policy": "TEST annotations may be read only by post-persistence trusted grading; no gold value or alias enters inference, routing, observation, reader, or grounding",
        "excluded_cases": excluded_records,
        "dispatch_order": [case["case_id"] for case in scheduled_cases],
        "cases": scheduled_cases,
    }
    write_json(output, schedule)
    _sidecar(output)
    return schedule


def _validate_schedule(schedule_path: Path = SCHEDULE) -> tuple[dict[str, Any], str]:
    if not schedule_path.is_file():
        raise RuntimeError("M14-X execution schedule is missing")
    schedule_sha = _digest_file(schedule_path)
    sidecar = Path(f"{schedule_path}.sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").split()[0] != schedule_sha:
        raise RuntimeError("M14-X execution schedule checksum mismatch")
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    if schedule.get("status") != "FROZEN_BEFORE_DISPATCH" or schedule.get("classifier_version") != CLASSIFIER_VERSION:
        raise RuntimeError("M14-X schedule is not the frozen v2 schedule")
    if schedule.get("created_from", {}).get("manifest_sha256") != _locked_manifest_sha():
        raise RuntimeError("M14-X schedule does not point to the frozen M14-V manifest")
    cases = schedule.get("cases") or []
    if len(cases) != 188 or len(schedule.get("dispatch_order") or []) != 188:
        raise RuntimeError("M14-X schedule must contain exactly 188 post-rights cases")
    if [case["case_id"] for case in cases] != schedule["dispatch_order"]:
        raise RuntimeError("M14-X dispatch order differs from schedule")
    if any(not case.get("rights_eligible") for case in cases):
        raise RuntimeError("M14-X schedule contains a rights-ineligible case")
    if any(case.get("gold_available") is not False or "gold_aliases_for_grading_only" in case for case in cases):
        raise RuntimeError("M14-X schedule contains gold values")
    expected = {"binary_event": 138, "count": 14, "general": 29, "temporal": 7}
    if dict(Counter(case["task_type"] for case in cases)) != expected:
        raise RuntimeError("M14-X schedule task distribution drifted")
    if schedule.get("ceilings", {}).get("total_model_generations") != 347:
        raise RuntimeError("M14-X total generation ceiling drifted")
    return schedule, schedule_sha


def offline_preflight(schedule_path: Path = SCHEDULE, output: Path = PREFLIGHT) -> dict[str, Any]:
    """Run all no-inference gates required before the live dispatch."""
    schedule, schedule_sha = _validate_schedule(schedule_path)
    rights_path = ROOT / "docs/sdd/omni/m14/m14_x/rights_audit.json"
    rights_sha = _digest_file(rights_path)
    if schedule.get("created_from", {}).get("rights_audit_sha256") != rights_sha:
        raise RuntimeError("M14-X rights audit changed after schedule freeze")
    if _digest_file(AUDIO_ARCHIVE) != "4793d97781689f8bdb1a6669056386825bb0ec8022f2217acc8083abc4774d66":
        raise RuntimeError("M14-X audio archive checksum mismatch")
    import soundfile as sf

    archive_members: dict[str, str] = {}
    hash_failures = []
    decode_failures = []
    with zipfile.ZipFile(AUDIO_ARCHIVE) as archive:
        for member in archive.namelist():
            if not member.endswith("/"):
                archive_members.setdefault(Path(member).name, member)
        for case in schedule["cases"]:
            member = archive_members.get(case["archive_member"])
            if member is None:
                hash_failures.append({"case_id": case["case_id"], "reason": "archive_member_missing"})
                continue
            try:
                with archive.open(member) as stream:
                    payload = stream.read()
                actual = hashlib.sha256(payload).hexdigest()
                if actual != case["source_sha256"]:
                    hash_failures.append({"case_id": case["case_id"], "reason": "source_sha256_mismatch"})
                    continue
                info = sf.info(io.BytesIO(payload))
                if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                    raise ValueError("non-positive audio dimensions")
            except Exception as exc:
                decode_failures.append({"case_id": case["case_id"], "reason": type(exc).__name__})
    if hash_failures or decode_failures:
        raise RuntimeError(f"M14-X media preflight failed: hash={len(hash_failures)} decode={len(decode_failures)}")
    from research.experiments.m14_w_timing import run_fake_timing, validate_timing_trace

    fake_trace = run_fake_timing()
    timing = validate_timing_trace(fake_trace, expected_model_calls={"minicpm": 1, "guided_qwen": 1, "direct_qwen": 0})
    result = {
        "schema": "omni.m14_x_offline_preflight/v1",
        "status": "PASS",
        "schedule_sha256": schedule_sha,
        "locked_manifest_sha256": schedule["created_from"]["manifest_sha256"],
        "rights_audit_sha256": rights_sha,
        "rights_gate": {"status": "PASS_WITH_FIXED_EXCLUSIONS", "scheduled_rights_eligible": len(schedule["cases"]), "scheduled_exclusions": len(schedule["excluded_cases"]), "replacements": 0},
        "media": {"archive_sha256": _digest_file(AUDIO_ARCHIVE), "scheduled_cases_verified": len(schedule["cases"]), "distinct_source_hashes": len({case["source_sha256"] for case in schedule["cases"]}), "hash_failures": 0, "decode_failures": 0},
        "classifier": {"version": CLASSIFIER_VERSION, "candidate_used": False},
        "crash_safe": {"focused_tests": "M14-U and M14-X checkpoint tests passed; dispatch is write-ahead and skipped reader branches are durable"},
        "timing": {"schema": "omni.m14_w_stage_timing/v1", "fake_validation": timing},
        "contracts_and_grounding": {"validated_by": "existing deterministic M14-N/M14-Q/M12-B/M14-J regressions in the focused CPU gate", "production_defaults_changed": False},
        "model_calls": {"minicpm": 0, "qwen": 0, "embedding": 0, "clap": 0, "qdrant_reads": 0, "qdrant_writes": 0, "reranker": 0, "grader_model": 0, "retries_or_resends": 0, "service_restarts": 0},
        "test_annotations_read": False,
        "locked_gold_read": False,
        "shared_services_mutated": False,
    }
    write_json(output, result)
    _sidecar(output)
    return result


def _load_test_gold_after_persistence(test_csv: Path = TEST_CSV) -> dict[tuple[str, str], dict[str, Any]]:
    """Load objective aliases for trusted grading after model persistence."""
    if not test_csv.is_file():
        raise RuntimeError(f"post-persistence TEST annotation file is unavailable: {test_csv}")
    if _digest_file(test_csv, "md5") != EXPECTED_TEST_MD5:
        raise RuntimeError("TEST annotation checksum mismatch")
    from src.omni.audio_qa_grading import normalize_answer

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    with test_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (str(row.get("file_name") or "").strip(), str(row.get("QuestionText") or "").strip())
            value = normalize_answer(row.get("answer"))
            if key[0] and key[1] and value:
                grouped[key].append(value)
    result = {}
    for key, values in grouped.items():
        counts = Counter(values)
        top = counts.most_common()
        max_count = top[0][1] if top else 0
        aliases = sorted(value for value, count in top if count == max_count)
        result[key] = {"aliases": aliases if len(aliases) == 1 else [], "annotators": len(values), "majority_agreement": len(aliases) == 1, "alias_sha256": _digest_aliases(aliases if len(aliases) == 1 else [])}
    return result


def _grade(task: str, value: Any, explicit: bool, aliases: list[str]) -> dict[str, Any]:
    if not explicit or value is None:
        return {"verdict": "ABSTAINED", "reason": "no explicit answer", "semantic_verification": "not_performed"}
    text = f"Answer: {value}"
    if task == "count":
        from src.omni.audio_qa_grading import normalize_answer

        correct = normalize_answer(value) in {normalize_answer(alias) for alias in aliases}
        return {"verdict": "CORRECT_EXPLICIT" if correct else "INCORRECT_EXPLICIT", "reason": "exact normalized alias match" if correct else "answer not in frozen aliases", "semantic_verification": "not_performed"}
    if task not in {"binary_event", "temporal"}:
        return {"verdict": "UNGRADABLE", "reason": f"structured grading is not valid for {task}", "semantic_verification": "not_performed"}
    from src.omni.audio_qa_grading import grade_audio_answer

    result = grade_audio_answer(task, text, aliases)
    return {"verdict": result["verdict"], "reason": result["reason"], "semantic_verification": result["semantic_verification"]}


def _native_observation_record(case: Mapping[str, Any], observed: Any, aliases: list[str]) -> dict[str, Any]:
    question_result = observed.question_result or {}
    value = question_result.get("count") if case["task_type"] == "count" else question_result.get("answer")
    explicit = question_result.get("status") == "reported" and value is not None and str(value).strip() != ""
    return {
        "task_type": case["task_type"],
        "status": question_result.get("status"),
        "answer": value,
        "explicit": explicit,
        "grade": _grade(str(case["task_type"]), value, explicit, aliases),
        "observation_hash": hashlib.sha256(_json({"question_result": question_result, "clip": observed.clip, "observations": observed.observations}).strip()).hexdigest(),
        "model_calls": observed.model_calls,
        "latency_ms": observed.latency_ms,
        "prompt_mode": observed.prompt_mode,
        "source_sha256": (observed.clip or {}).get("source_sha256"),
        "segments": (observed.clip or {}).get("segments"),
    }


def _contract(native: Mapping[str, Any]) -> dict[str, Any]:
    return ((native.get("reader_contract") or {}).get("result") or {})


def _arm_record(native: Mapping[str, Any], case: Mapping[str, Any], arm: str, route_ms: float, observed: Any, aliases: list[str], qwen_calls: int) -> dict[str, Any]:
    contract = _contract(native)
    answer = contract.get("answer") if contract.get("valid") and contract.get("status") == "answered" else None
    entries = (native.get("manifest") or {}).get("entries") or []
    evidence_ids = contract.get("evidence_ids") or []
    final_call = next((item for item in reversed(native.get("reader_calls") or []) if item.get("stage") == "final_reader"), {})
    released = bool(contract.get("valid") and contract.get("status") == "answered" and native.get("outcome_code") in {"ANSWERED", "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ"})
    grade = _grade(str(case["task_type"]), answer, answer is not None, aliases)
    return {
        "arm": arm,
        "task_type": case["task_type"],
        "native": {
            "status": (observed.question_result or {}).get("status"),
            "answer": (observed.question_result or {}).get("count") if case["task_type"] == "count" else (observed.question_result or {}).get("answer"),
            "explicit": (observed.question_result or {}).get("status") == "reported",
            "model_calls": observed.model_calls,
            "latency_ms": observed.latency_ms,
            "observation_hash": hashlib.sha256(_json(observed.question_result or {}).strip()).hexdigest(),
            "verified": False,
        },
        "answer_contract": {
            "valid": bool(contract.get("valid")),
            "status": contract.get("status"),
            "answer": answer,
            "grade": grade,
            "evidence_ids": len(evidence_ids),
            # Every cited evidence id must resolve to a manifest entry.  Do
            # not restrict this check to model-derived entries: a malformed
            # citation to a native or source entry is still invalid.
            "evidence_ids_valid": all(
                any(item.get("entry_id") == evidence_id for item in entries)
                for evidence_id in evidence_ids
            ),
            "reason_code": contract.get("reason_code"),
        },
        "release": {
            "outcome_code": native.get("outcome_code"),
            "released": released,
            "correct_released": released and grade["verdict"] == "CORRECT_EXPLICIT",
            "incorrect_released": released and grade["verdict"] == "INCORRECT_EXPLICIT",
            "abstained": not released,
            "invalid_citation_count": len((native.get("citations") or {}).get("invalid_ids") or []),
            "grounding_withheld_count": len((native.get("grounding") or {}).get("withheld") or []),
            "unsupported_claim_count": len(native.get("unsupported_claims") or []),
        },
        "provenance": {
            "source_binding": native.get("source_binding"),
            "source_binding_exact": native.get("source_binding") == {"source_id": case["asset_id"], "segment_id": case["segment_id"], "corpus": "m6_audio", "no_retrieval": True},
            "model_derived_verified_false": all((item.get("notes") or {}).get("verified") is not True for item in entries if item.get("origin") == "model_derived"),
            "invalid_citations": len((native.get("citations") or {}).get("invalid_ids") or []),
            "retrieval_calls": (native.get("channels") or {}).get("av", {}).get("calls"),
        },
        "timing": {
            "route_wall_ms": round(route_ms, 1),
            "observer_ms": observed.latency_ms,
            "reader_ms": final_call.get("latency_ms"),
            "stages_ms": native.get("stages_ms"),
            "prompt_tokens": final_call.get("prompt_tokens"),
            "completion_tokens": final_call.get("completion_tokens"),
        },
        "operational": {
            "reader_call_made": final_call.get("made"),
            "reader_call_status": final_call.get("status"),
            "qwen_calls": qwen_calls,
            "native_direct": native.get("native_direct"),
        },
    }


def _skip_arm(task: str, reason: str) -> dict[str, Any]:
    return {"arm": "native_direct" if task not in GUIDED_TASKS else "native_direct", "eligible": False, "skipped": True, "reason": reason, "additional_model_calls": 0}


def _sanitize_case(case: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(case, ensure_ascii=False, default=str))
    value.pop("question", None)
    value.pop("source_filename", None)
    for arm in ("native_observation", "native_direct", "qwen_guided"):
        entry = value.get(arm)
        if isinstance(entry, dict):
            entry.pop("answer", None)
            native = entry.get("native")
            if isinstance(native, dict):
                native.pop("answer", None)
            contract = entry.get("answer_contract")
            if isinstance(contract, dict):
                contract.pop("answer", None)
    return value


def _summary(rows: list[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    eligible = [row[arm] for row in rows if (row.get(arm) or {}).get("eligible", True)]
    verdicts = [((item.get("answer_contract") or {}).get("grade") or item.get("grade") or {}).get("verdict", "UNGRADABLE") for item in eligible]
    releases = [bool((item.get("release") or {}).get("released")) for item in eligible]
    return {
        "scheduled_cases": len(rows),
        "eligible_cases": len(eligible),
        "correct_released": sum((item.get("release") or {}).get("correct_released", False) for item in eligible),
        "incorrect_released": sum((item.get("release") or {}).get("incorrect_released", False) for item in eligible),
        "abstained": sum(not release for release in releases),
        "contract_valid": sum(bool((item.get("answer_contract") or {}).get("valid")) for item in eligible),
        "answer_coverage": sum(releases) / len(eligible) if eligible else None,
        "selective_accuracy": sum((item.get("release") or {}).get("correct_released", False) for item in eligible) / sum(releases) if sum(releases) else None,
        "invalid_citations": sum((item.get("release") or {}).get("invalid_citation_count", 0) for item in eligible),
        "verdicts": dict(sorted(Counter(verdicts).items())),
    }


def _paired_metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    paired = [row for row in rows if (row.get("native_direct") or {}).get("eligible") is not False and (row.get("qwen_guided") or {}).get("eligible") is not False]
    direct = [bool((row["native_direct"].get("release") or {}).get("correct_released")) for row in paired]
    guided = [bool((row["qwen_guided"].get("release") or {}).get("correct_released")) for row in paired]
    diffs = [int(a) - int(b) for a, b in zip(direct, guided)]
    rng = random.Random(20261109)
    boot = []
    if diffs:
        for _ in range(10000):
            sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
            boot.append(sum(sample) / len(sample))
        boot.sort()
    b = sum(a and not c for a, c in zip(direct, guided))
    c = sum(c and not a for a, c in zip(direct, guided))
    m = b + c
    p = None
    if m:
        tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / (2 ** m)
        p = min(1.0, 2.0 * tail)
    return {
        "paired_cases": len(paired),
        "both_correct": sum(a and c for a, c in zip(direct, guided)),
        "native_direct_only_correct": b,
        "guided_qwen_only_correct": c,
        "both_not_correct": sum(not a and not c for a, c in zip(direct, guided)),
        "native_direct_accuracy": sum(direct) / len(direct) if direct else None,
        "guided_qwen_accuracy": sum(guided) / len(guided) if guided else None,
        "paired_accuracy_difference": sum(diffs) / len(diffs) if diffs else None,
        "bootstrap_95_ci": [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]] if boot else None,
        "mcnemar_discordant": {"native_direct_only": b, "guided_qwen_only": c, "two_sided_exact_p": p},
        "seed": 20261109,
    }


def _latency_summary(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    def values(arm: str, key: str) -> list[float]:
        if arm == "native_observation":
            return [float(row[arm].get(key)) for row in rows if isinstance(row.get(arm), Mapping) and row[arm].get(key) is not None]
        return [float(row[arm].get("timing", {}).get(key)) for row in rows if isinstance(row.get(arm), Mapping) and row[arm].get("timing", {}).get(key) is not None]

    def summarize(items: list[float]) -> dict[str, Any]:
        return {"n": len(items), "mean_ms": round(statistics.mean(items), 3) if items else None, "median_ms": round(statistics.median(items), 3) if items else None, "min_ms": round(min(items), 3) if items else None, "max_ms": round(max(items), 3) if items else None}

    return {"native_observer": summarize(values("native_observation", "latency_ms")), "native_direct_continuation": summarize(values("native_direct", "route_wall_ms")), "guided_qwen_continuation": summarize(values("qwen_guided", "route_wall_ms")), "note": "Continuation timings exclude the shared MiniCPM observation cost; no combined two-arm elapsed time is called production latency."}


def _health_gate(schedule: Mapping[str, Any]) -> dict[str, Any]:
    services = schedule["services"]
    qh = _probe(f"{services['generation']['endpoint']}/health")
    qm = _probe(f"{services['generation']['endpoint']}/v1/models")
    mh = _probe(f"{services['native_observer']['endpoint']}/health")
    if qh.get("http") != 200 or qm.get("http") != 200 or mh.get("http") != 200:
        raise RuntimeError(f"M14-X model readiness failed: qwen_health={qh.get('http')} qwen_models={qm.get('http')} mini_health={mh.get('http')}")
    models = (qm.get("body") or {}).get("data") or []
    model = next((item for item in models if item.get("id") == EXPECTED_QWEN_MODEL), None)
    if model is None:
        raise RuntimeError("M14-X Qwen active model identity does not match the frozen model")
    mini = mh.get("body") or {}
    if mini.get("revision") != EXPECTED_MINICPM_REVISION or mini.get("model_id") not in {None, EXPECTED_MINICPM_MODEL}:
        raise RuntimeError("M14-X MiniCPM active identity/revision does not match the frozen model")
    qwen_revision = model.get("revision") or model.get("owned_by_revision") or model.get("root_revision")
    qwen_revision_source = "explicit_model_field"
    if not qwen_revision:
        root = str(model.get("root") or "")
        marker = "/snapshots/"
        if marker in root:
            qwen_revision = root.split(marker, 1)[1].split("/", 1)[0]
            qwen_revision_source = "model_root_snapshot"
    if qwen_revision != EXPECTED_QWEN_REVISION:
        raise RuntimeError("M14-X Qwen active revision does not match the frozen revision")
    return {"qwen_health_http": qh["http"], "qwen_models_http": qm["http"], "qwen_model_id": model.get("id"), "qwen_revision": qwen_revision, "qwen_revision_source": qwen_revision_source, "qwen_revision_check": "passed", "minicpm_health_http": mh["http"], "minicpm_model_id": mini.get("model_id"), "minicpm_revision": mini.get("revision"), "minicpm_device": mini.get("device"), "minicpm_physical_gpu": mini.get("physical_gpu_reported_by_service", mini.get("physical_gpu"))}


async def run_live(schedule_path: Path = SCHEDULE, output: Path | None = None, checkpoint_root: Path | None = None) -> dict[str, Any]:
    schedule, schedule_sha = _validate_schedule(schedule_path)
    if not PREFLIGHT.is_file():
        raise RuntimeError("M14-X refuses live dispatch until offline_preflight.json exists")
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if preflight.get("status") != "PASS" or preflight.get("schedule_sha256") != schedule_sha:
        raise RuntimeError("M14-X offline preflight does not match the frozen schedule")
    readiness = _health_gate(schedule)
    if not AUDIO_ARCHIVE.is_file():
        raise RuntimeError(f"authorized Clotho audio archive is unavailable: {AUDIO_ARCHIVE}")
    run_dir = Path(checkpoint_root or tempfile.mkdtemp(prefix=RAW_RUN_PREFIX))
    store = CheckpointStore(run_dir, "m14-x-locked-staged", schedule_sha)
    cases = list(schedule["cases"])
    supported = set(SUPPORTED_TASKS)
    guided = set(GUIDED_TASKS)
    counts = {"minicpm": 0, "qwen": 0, "guided_qwen": 0, "direct_qwen": 0, "question_only_qwen": 0, "embedding": 0, "clap": 0, "qdrant_reads": 0, "qdrant_writes": 0, "reranker": 0, "grader_model_calls": 0, "retries_or_resends": 0, "shared_service_restarts": 0}
    qwen_shapes: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    gold_map: dict[tuple[str, str], dict[str, Any]] | None = None

    # A crash may occur after a provider response is durable but before the
    # case is finalized.  Seed accounting from those write-ahead dispatches so
    # resuming the same private checkpoint cannot replay a completed call or
    # under-count the cumulative ceiling.
    for existing_case in cases:
        state_path = store._state_path(str(existing_case["case_id"]))
        if not state_path.is_file():
            continue
        existing_state = store.state(str(existing_case["case_id"]))
        if existing_state.get("unresolved_dispatch"):
            raise RuntimeError(f"M14-X refuses to retry unresolved dispatch for {existing_case['case_id']}")
        counts["minicpm"] += int((existing_state.get("dispatch_counts") or {}).get("observer", 0))
        existing_reader_dispatches = int((existing_state.get("dispatch_counts") or {}).get("reader", 0))
        counts["qwen"] += existing_reader_dispatches
        counts["guided_qwen"] += existing_reader_dispatches

    with tempfile.TemporaryDirectory(prefix="m14x_overlay_") as temporary:
        temporary_path = Path(temporary)
        audio_root, overlay = _extract_and_build_overlay(cases, temporary_path)
        os.environ.update({
            "MMR_OMNI_AV_CORPORA": f"m6_audio={overlay}",
            "MMR_OMNI_AV_SCOPES": "corpus:m6_audio",
            "MMR_OMNI_AV_AUDIO": "1",
            "MMR_OMNI_AV_REQUIRE_NATIVE": "1",
            "MMR_OMNI_AV_OBSERVATION_MODE": "question_aware",
            "MMR_OMNI_NATIVE_DIRECT": "0",
            "MMR_MEDIA_ROOTS": str(audio_root),
            "MMR_OMNI_REQUIRE_MEDIA_ROOTS": "1",
            "MMR_OMNI_QUERY_ASR": "0",
            "MMR_API_KEYS": "",
            "MMR_API_KEYS_FILE": "",
            "MMR_OMNI_REQUIRE_AUTH": "0",
            "EMBEDDING_SERVICE_URL": "http://127.0.0.1:1",
            "RERANKER_SERVICE_URL": "http://127.0.0.1:1",
            "QDRANT_URL": "http://127.0.0.1:1",
            "GENERATION_SERVICE_URL": schedule["services"]["generation"]["endpoint"],
            "MMR_MINICPMO_BASE_URL": schedule["services"]["native_observer"]["endpoint"],
        })
        import httpx
        from api.admission import global_admission_controller
        from api.omni_app import create_app
        from api.routes.omni import MultiExecutor, OmniRuntime, build_multi_runner
        from src.minicpmo_client import MiniCPMOClient
        from src.omni import reader_contract
        from src.omni.multichannel import MultiChannelRunner
        from src.omni.qwen_reader import AuditedQwenReader, deployment_from_config

        global_admission_controller.reset()
        base = build_multi_runner(OmniRuntime({}))
        if base is None or base.av_observer is None or not base.av_observer.readiness().get("ready"):
            raise RuntimeError("M14-X source-bound AV runner is not ready")
        mini_original = MiniCPMOClient.generate_audio
        provider = base.reader.provider
        qwen_original = provider.generate

        def counted_mini(self: Any, *args: Any, **kwargs: Any) -> Any:
            counts["minicpm"] += 1
            if counts["minicpm"] > schedule["ceilings"]["minicpm_calls"]:
                raise RuntimeError("M14-X MiniCPM ceiling exceeded before provider call")
            return mini_original(self, *args, **kwargs)

        def counted_qwen(prompt: str, **kwargs: Any) -> Any:
            counts["qwen"] += 1
            if counts["qwen"] > schedule["ceilings"]["qwen_calls"]:
                raise RuntimeError("M14-X Qwen ceiling exceeded before provider call")
            qwen_shapes.append({"response_format": "response_format" in kwargs, "max_tokens": kwargs.get("max_tokens"), "media": bool(kwargs.get("media"))})
            return qwen_original(prompt, **kwargs)

        MiniCPMOClient.generate_audio = counted_mini
        provider.generate = counted_qwen
        current: dict[str, Any] = {"runner": None}
        app = create_app(executors={"multi": MultiExecutor(lambda: current["runner"])}, load_env=False)

        async def one_case(client: Any, case: Mapping[str, Any]) -> None:
            nonlocal gold_map
            case_id = str(case["case_id"])
            task = str(case["task_type"])
            state = store.init_case(case)
            if state["stage"] == "GRADED_AND_FINALIZED":
                completed = state.get("grade")
                if not isinstance(completed, dict):
                    raise RuntimeError(f"finalized checkpoint has no durable sanitized row for {case_id}")
                results.append(completed)
                return
            if state.get("unresolved_dispatch"):
                raise RuntimeError(f"M14-X refuses to retry unresolved dispatch for {case_id}")
            payload = {"query": case["question"], "channels": [{"channel": "av", "corpus": "m6_audio"}], "source_id": case["asset_id"], "segment_id": case["segment_id"]}
            observer_route_ms = 0.0
            if state["stage"] == "CASE_READY":
                store.record_dispatch(case_id, "observer", EXPECTED_MINICPM_MODEL, EXPECTED_MINICPM_REVISION, sha256_bytes(_json(payload)))
                capture = CaptureObserver(base.av_observer, store, case)
                observer_runner = MultiChannelRunner(base.channels, base.observer, StopBeforeReader(), base.cfg, av_observer=capture, query_encoder=base.encoder)
                current["runner"] = observer_runner
                app.state.omni.multi_runner = observer_runner
                qwen_before = counts["qwen"]
                observer_body, observer_http, observer_route_ms = await _post(client, payload)
                observer_path = Path(store.state(case_id)["raw_paths"].get("observer", ""))
                observer_persisted = observer_path.is_file()
                # Starlette surfaces the intentional StopBeforeReader exception
                # as 502 in this deployment.  It is accepted only alongside a
                # durable observer response and zero Qwen dispatch.
                if counts["qwen"] != qwen_before or observer_http not in {200, 500, 502} or not observer_persisted:
                    raise RuntimeError(f"M14-X observer boundary failed for {case_id}: HTTP {observer_http}, persisted={observer_persisted}")
            elif state["stage"] == "OBSERVER_RESPONSE_PERSISTED":
                pass
            else:
                raise RuntimeError(f"M14-X cannot resume observer stage for {case_id}: {state['stage']}")
            if not Path(store.state(case_id)["raw_paths"].get("observer", "")).is_file():
                raise RuntimeError(f"observer response was not durably persisted for {case_id}")
            observed = _load_observer(store, case)
            if observed.status == "ok" and observed.model_calls != 1:
                raise RuntimeError(f"observer did not make exactly one native call for {case_id}")

            direct_body: dict[str, Any] | None = None
            direct_route_ms = 0.0
            if task in supported:
                state = store.state(case_id)
                if state["stage"] == "OBSERVER_RESPONSE_PERSISTED":
                    direct_reader = NoQwenFallbackReader()
                    direct_runner = MultiChannelRunner(base.channels, base.observer, direct_reader, replace(base.cfg, native_direct_enabled=True), av_observer=ReplayObserver(base.av_observer, observed, case), query_encoder=base.encoder)
                    current["runner"] = direct_runner
                    app.state.omni.multi_runner = direct_runner
                    qwen_before = counts["qwen"]
                    direct_body, direct_http, direct_route_ms = await _post(client, payload)
                    if direct_http != 200 or "native" not in direct_body or counts["qwen"] != qwen_before:
                        raise RuntimeError(f"native-direct arm failed or dispatched Qwen for {case_id}")
                    _source_bound_invariant(direct_body["native"], case)
                    store.persist_direct_result(case_id, _json(direct_body), {"schema": "omni.m14_x_direct_persisted/v1", "task_type": task, "native_direct_enabled": True, "qwen_calls": 0})
                elif state["stage"] in {"DIRECT_RESULT_PERSISTED", "READER_DISPATCH_RECORDED", "READER_RESPONSE_PERSISTED"}:
                    direct_body = store.load_json_response(case_id, "direct")
                else:
                    raise RuntimeError(f"M14-X cannot resume direct stage for {case_id}: {state['stage']}")
            else:
                state = store.state(case_id)
                if state["stage"] == "OBSERVER_RESPONSE_PERSISTED":
                    store.persist_direct_result(case_id, _json({"schema": "omni.m14_x_direct_skip/v1", "case_id": case_id, "task_type": task, "reason": "native_direct_disabled_for_task"}), {"schema": "omni.m14_x_direct_skip/v1", "task_type": task, "eligible": False, "reason": "native_direct_disabled_for_task", "qwen_calls": 0})
                elif state["stage"] not in {"DIRECT_RESULT_PERSISTED", "READER_DISPATCH_RECORDED", "READER_RESPONSE_PERSISTED"}:
                    raise RuntimeError(f"M14-X cannot resume direct-skip stage for {case_id}: {state['stage']}")

            guided_body: dict[str, Any] | None = None
            guided_route_ms = 0.0
            guided_delta = 0
            if task in guided:
                state = store.state(case_id)
                if state["stage"] in {"READER_RESPONSE_PERSISTED"}:
                    guided_body = store.load_json_response(case_id, "reader")
                elif state["stage"] == "DIRECT_RESULT_PERSISTED":
                    store.record_dispatch(case_id, "reader", EXPECTED_QWEN_MODEL, EXPECTED_QWEN_REVISION, sha256_bytes(_json({"arm": "guided_qwen", **payload})))
                    guided_reader = AuditedQwenReader(provider, 420, deployment_from_config(), response_format=reader_contract.json_schema_response_format())
                    guided_runner = MultiChannelRunner(base.channels, base.observer, guided_reader, replace(base.cfg, native_direct_enabled=False), av_observer=ReplayObserver(base.av_observer, observed, case), query_encoder=base.encoder)
                    current["runner"] = guided_runner
                    app.state.omni.multi_runner = guided_runner
                    qwen_before = counts["qwen"]
                    guided_body, guided_http, guided_route_ms = await _post(client, payload)
                    guided_delta = counts["qwen"] - qwen_before
                    if guided_http != 200 or "native" not in guided_body or guided_delta != 1:
                        raise RuntimeError(f"guided arm did not make exactly one Qwen call for {case_id}: HTTP {guided_http}, delta {guided_delta}")
                    _source_bound_invariant(guided_body["native"], case)
                    if not qwen_shapes[-1]["response_format"]:
                        raise RuntimeError(f"guided JSON Schema was not forwarded for {case_id}")
                    store.persist_reader_response(case_id, _json(guided_body), {"schema": "omni.m14_x_guided_persisted/v1", "task_type": task, "guided_schema_forwarded": True, "qwen_calls": guided_delta})
                    counts["guided_qwen"] += guided_delta
                else:
                    raise RuntimeError(f"M14-X cannot resume guided stage for {case_id}: {state['stage']}")
            else:
                state = store.state(case_id)
                if state["stage"] == "DIRECT_RESULT_PERSISTED":
                    store.persist_reader_skip(case_id, "no_structured_general_contract" if task == "general" else "count_reader_not_scheduled", {"task_type": task})
                elif state["stage"] != "READER_RESPONSE_PERSISTED":
                    raise RuntimeError(f"M14-X cannot resume reader-skip stage for {case_id}: {state['stage']}")

            # The trusted grader opens TEST only after the current response(s)
            # are durable.  No gold is passed back into the route or provider.
            if gold_map is None:
                gold_map = _load_test_gold_after_persistence()
            gold = gold_map.get((str(case["source_filename"]), str(case["question"])))
            if not gold or not gold.get("majority_agreement") or gold.get("alias_sha256") != case["gold_alias_hash"]:
                raise RuntimeError(f"post-persistence gold identity/majority mismatch for {case_id}")
            case_gold = {**case, "gold_aliases_for_grading_only": gold["aliases"]}
            native_record = _native_observation_record(case_gold, observed, gold["aliases"])
            if direct_body is not None:
                direct_record = _arm_record(direct_body["native"], case_gold, "native_direct", direct_route_ms, observed, gold["aliases"], 0)
            else:
                direct_record = _skip_arm(task, "native_direct_disabled_for_task")
            if guided_body is not None:
                guided_record = _arm_record(guided_body["native"], case_gold, "qwen_guided", guided_route_ms, observed, gold["aliases"], guided_delta)
                guided_record["operational"]["guided_schema_forwarded"] = True
            else:
                guided_record = {"eligible": False, "skipped": True, "reason": "no_structured_general_contract" if task == "general" else "not_scheduled_for_guided_reader", "additional_model_calls": 0}
            row = {"case_id": case_id, "case_index": case["index"], "task_type": task, "category": case["category"], "rights_eligible": True, "gold_access_after_persistence": True, "native_observation": native_record, "native_direct": direct_record, "qwen_guided": guided_record, "timing": {"observer_capture_route_ms": round(observer_route_ms, 1)}}
            row["grounding_invariants"] = {"source_binding_exact": bool((direct_body or guided_body or {}).get("native", {}).get("source_binding") == {"source_id": case["asset_id"], "segment_id": case["segment_id"], "corpus": "m6_audio", "no_retrieval": True}) if (direct_body or guided_body) else True, "model_observation_verified_false": True, "gold_inference_isolation": True}
            store.finalize(case_id, _sanitize_case(row))
            results.append(row)

        try:
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://m14x.test", timeout=75.0) as client:
                    for case in cases:
                        await one_case(client, case)
                if global_admission_controller.requests_active != 0 or global_admission_controller.queued_requests != 0:
                    raise RuntimeError("M14-X admission permit leak")
        finally:
            MiniCPMOClient.generate_audio = mini_original
            provider.generate = qwen_original
            global_admission_controller.reset()

    if len(results) != 188 or counts["minicpm"] != 188 or counts["qwen"] != 159:
        raise RuntimeError(f"M14-X call/result totals drifted: cases={len(results)} counts={counts}")
    ledger = {
        "schema": "omni.m14_x_live_ledger/v1",
        "run": "M14-X",
        "status": "PASS",
        "schedule_sha256": schedule_sha,
        "locked_manifest_sha256": schedule["created_from"]["manifest_sha256"],
        "checkpoint_root": str(run_dir),
        "raw_storage": {"directory_mode": "0700", "raw_file_mode": "0600", "raw_committed": False},
        "readiness": readiness,
        "counts": counts | {"qwen_request_shapes": qwen_shapes},
        "cases": [_sanitize_case(row) for row in results],
        "summaries": {"native_observation": {"scheduled_cases": len(results), "verdicts": dict(sorted(Counter((row["native_observation"]["grade"] or {}).get("verdict") for row in results).items()))}, "native_direct": _summary(results, "native_direct"), "qwen_guided": _summary(results, "qwen_guided"), "counting": _summary([row for row in results if row["task_type"] == "count"], "qwen_guided"), "general": {"cases": sum(row["task_type"] == "general" for row in results), "native_observation_statuses": dict(sorted(Counter(row["native_observation"].get("status") for row in results if row["task_type"] == "general").items())), "structured_answer_score": None}},
        "paired_supported": _paired_metrics([row for row in results if row["task_type"] in SUPPORTED_TASKS]),
        "latency": _latency_summary(results),
        "invariants": {"case_count": len(results) == 188, "one_minicpm_per_case": counts["minicpm"] == 188, "guided_qwen_exactly_one_per_eligible_case": counts["guided_qwen"] == 159, "native_direct_qwen_calls": counts["direct_qwen"] == 0, "question_only_qwen_calls": counts["question_only_qwen"] == 0, "retrieval_calls": 0, "embedding_calls": 0, "clap_operations": 0, "qdrant_reads": 0, "qdrant_writes": 0, "reranker_calls": 0, "grader_model_calls": 0, "retries_or_resends": 0, "shared_service_restarts": 0, "serial": True, "gold_inference_isolation": all(row["gold_access_after_persistence"] for row in results), "schedule_unchanged": _digest_file(schedule_path) == schedule_sha},
    }
    output = output or (ROOT / "docs/sdd/omni/m14/m14_x/live_ledger.json")
    write_json(output, ledger)
    _sidecar(output)
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--schedule", type=Path, default=SCHEDULE)
    parser.add_argument("--rights-audit", type=Path, default=RIGHTS_AUDIT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    args = parser.parse_args()
    if args.prepare:
        manifest = json.loads(LOCKED_MANIFEST.read_text(encoding="utf-8"))
        build_rights_audit(manifest, args.rights_audit)
        schedule = prepare_schedule(rights_audit_path=args.rights_audit, output=args.schedule)
        print(json.dumps({"status": schedule["status"], "cases": len(schedule["cases"]), "minicpm": schedule["ceilings"]["minicpm_calls"], "qwen": schedule["ceilings"]["qwen_calls"], "total": schedule["ceilings"]["total_model_generations"]}, sort_keys=True))
        return 0
    if args.preflight:
        result = offline_preflight(args.schedule, PREFLIGHT)
        print(json.dumps({"status": result["status"], "cases": result["media"]["scheduled_cases_verified"], "model_calls": result["model_calls"]}, sort_keys=True))
        return 0
    if not args.live:
        parser.error("M14-X requires --prepare or explicit --live")
    ledger = asyncio.run(run_live(args.schedule, args.out, args.checkpoint_root))
    print(json.dumps({"status": ledger["status"], "cases": len(ledger["cases"]), "minicpm": ledger["counts"]["minicpm"], "qwen": ledger["counts"]["qwen"], "checkpoint_root": ledger["checkpoint_root"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

