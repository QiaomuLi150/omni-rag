"""Offline M14-W task audit and locked-evaluation protocol helpers.

This module reads TRAIN/VAL annotations only.  It never accepts a TEST CSV,
never loads locked gold labels, and never calls a model or service.  The
candidate classifier is deliberately not wired into production: it records a
small, deterministic v3 proposal so the existing v2 task labels remain the
immutable basis of the M14-V locked manifest until separately reviewed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.omni.question_obs import CLASSIFIER_VERSION, task_type


AUDIT_VERSION = "omni.m14_w_classifier_audit/v1"
CANDIDATE_CLASSIFIER_VERSION = "omni.audio_task_classifier/v3_candidate"
SUPPORTED_CLOSED_FORM_TASKS = ("binary_event", "temporal", "sound_identification")
LOCKED_PARTITION = "LOCKED_TEST"
LOCKED_MANIFEST_SHA256 = "006825869223fa11d0d237ac5c44662963f0266a40d4938760bb48fd74d6a174"
STAGED_GENERAL_SEED = "M14-W-general-stage-2026-11-09"

_YES_NO = re.compile(r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have)\b", re.I)
_SOUND_ID = re.compile(
    r"\bwhat\s+(?:kind|type|species)\s+of\s+(?:animal|sound|noise|instrument|tool|object|source|siren|alarm|voice)\b|"
    r"\bwhat\s+(?:instrument|tool|object|animal|sound|noise|source)\b|"
    r"\bwhat\s+(?:species|kind|type)\s+of\s+animal\b|"
    r"\bwhat\s+can\s+be\s+heard\b|"
    r"\bwhat\b[^?]{0,40}\b(?:instrument|siren|alarm|animal|sound|noise|source)\b",
    re.I,
)
_TEMPORAL_EXTENSION = re.compile(
    r"\b(?:halfway\s+through|towards?\s+the\s+end|as\s+time\s+(?:moves|goes)\s+on|"
    r"get\s+(?:closer|farther|further)|more\s+\w+\s+as\s+time)\b",
    re.I,
)
_EVENT_PREDICATE = re.compile(
    r"\b(?:animal|animals|bird|birds|children|conversation|conversation|outside|inside|"
    r"audible|heard|hear|sound|noise|music|radio|rain|raining|scream|screaming|"
    r"squawk|squawking|talk|talking|speak|speaking|sing|singing|swim|swimming|"
    r"ride|riding|bike|bark|barking|play|playing|work|working|drop|dropped|"
    r"crash|crashing|move|moving|pour|pouring|slosh|sloshing|siren|alarm|wind|"
    r"present|person|people|one|more|many|several|only)\b",
    re.I,
)


REVIEWED_TRAIN_VAL_EXAMPLES: tuple[dict[str, str], ...] = (
    {"question": "Are there more than one bird squawking?", "expected": "binary_event", "reason": "yes/no sound-event presence"},
    {"question": "Is there a person screaming?", "expected": "binary_event", "reason": "yes/no audible event"},
    {"question": "Is it raining?", "expected": "binary_event", "reason": "yes/no environmental sound/event"},
    {"question": "Can people be heard talking?", "expected": "binary_event", "reason": "yes/no speech event"},
    {"question": "Are children playing a game?", "expected": "binary_event", "reason": "yes/no audible activity"},
    {"question": "What species of animal can be heard?", "expected": "sound_identification", "reason": "sound-source identity"},
    {"question": "What kind of siren is sounding?", "expected": "sound_identification", "reason": "sound-source identity"},
    {"question": "What instrument is being played?", "expected": "sound_identification", "reason": "instrument identity"},
    {"question": "Does a car get closer?", "expected": "temporal", "reason": "change over time"},
    {"question": "Does the movement get more gentle as time moves on?", "expected": "temporal", "reason": "change over time"},
    {"question": "What is heard briefly towards the end of the song?", "expected": "temporal", "reason": "time-position question"},
)


def candidate_task_type(question: str) -> str:
    """Return the conservative offline-only v3 candidate classification.

    Existing v2 classifications win.  Only questions that v2 calls general
    are reconsidered, and only with explicit lexical forms demonstrated in
    the fixed TRAIN/VAL review set above.  This function is not imported by
    production routing and must not be used to rewrite the locked manifest.
    """
    current = task_type(question)
    if current != "general":
        return current
    q = (question or "").strip()
    if _SOUND_ID.search(q):
        return "sound_identification"
    if _TEMPORAL_EXTENSION.search(q):
        return "temporal"
    if _YES_NO.match(q) and _EVENT_PREDICATE.search(q):
        return "binary_event"
    return "general"


def _rows(path: Path) -> list[dict[str, str]]:
    if "test" in path.name.casefold():
        raise ValueError("M14-W classifier audit accepts TRAIN/VAL only; TEST input is prohibited")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _groups(rows: Iterable[Mapping[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("file_name", "")).strip(), str(row.get("QuestionText", "")).strip())].append(row)
    return [
        {
            "source_filename": source,
            "question": question,
            "annotator_rows": len(values),
        }
        for (source, question), values in sorted(grouped.items())
    ]


def _question_shape(question: str) -> str:
    q = question.strip()
    if _YES_NO.match(q):
        return "yes_no"
    if re.match(r"^\s*(?:what|which|who|where|when|how)\b", q, re.I):
        return "wh_or_how"
    return "other"


def _general_reason(question: str, candidate: str) -> str:
    if candidate != "general":
        return "recoverable_v2_lexical_gap"
    if _YES_NO.match(question):
        return "yes_no_predicate_not_in_v2_event_lexicon"
    if re.search(r"\b(?:species|kind|type|instrument|animal|sound|noise)\b", question, re.I):
        return "sound_identity_wording_not_in_v2_lexicon"
    if re.search(r"\b(?:beginning|start|end|middle|before|after|later|earlier|order|halfway|closer)\b", question, re.I):
        return "temporal_wording_not_in_v2_lexicon"
    return "open_or_ambiguous_general_fallback"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _audit_split(name: str, path: Path, sample_size: int) -> dict[str, Any]:
    rows = _rows(path)
    groups = _groups(rows)
    current = Counter(task_type(g["question"]) for g in groups)
    candidate = Counter(candidate_task_type(g["question"]) for g in groups)
    general_rows = []
    reasons = Counter()
    for group in groups:
        current_type = task_type(group["question"])
        if current_type != "general":
            continue
        candidate_type = candidate_task_type(group["question"])
        reason = _general_reason(group["question"], candidate_type)
        reasons[reason] += 1
        general_rows.append(
            {
                "question_sha256": _digest(group["question"]),
                "source_filename_sha256": _digest(group["source_filename"]),
                "shape": _question_shape(group["question"]),
                "v2": current_type,
                "v3_candidate": candidate_type,
                "reason": reason,
            }
        )
    general_rows.sort(key=lambda item: hashlib.sha256(f"{name}|M14-W|{item['question_sha256']}".encode()).hexdigest())
    return {
        "annotation_file": str(path),
        "rows": len(rows),
        "question_groups": len(groups),
        "v2_counts": dict(sorted(current.items())),
        "v3_candidate_counts": dict(sorted(candidate.items())),
        "general_reason_counts": dict(sorted(reasons.items())),
        "general_sample": general_rows[:sample_size],
    }

def audit(train_csv: Path, val_csv: Path, *, sample_size: int = 32) -> dict[str, Any]:
    train = _audit_split("TRAIN", train_csv, sample_size)
    val = _audit_split("VAL", val_csv, sample_size)
    reviewed = []
    for item in REVIEWED_TRAIN_VAL_EXAMPLES:
        current = task_type(item["question"])
        candidate = candidate_task_type(item["question"])
        reviewed.append({
            "question_sha256": _digest(item["question"]),
            "expected_category": item["expected"],
            "v2": current,
            "v3_candidate": candidate,
            "reason": item["reason"],
        })
    return {
        "schema": AUDIT_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "candidate_classifier_version": CANDIDATE_CLASSIFIER_VERSION,
        "input_policy": "TRAIN and VAL annotations only; TEST CSV and TEST gold are prohibited",
        "manual_review_policy": "fixed lexical review examples from TRAIN/VAL; no LLM labels and no TEST-derived rules",
        "candidate_is_production_default": False,
        "candidate_is_locked_manifest_classifier": False,
        "supported_closed_form_policy": list(SUPPORTED_CLOSED_FORM_TASKS),
        "splits": {"TRAIN": train, "VAL": val},
        "reviewed_examples": reviewed,
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_locked_manifest(
    manifest_path: Path,
    *,
    sidecar_path: Path | None = None,
    expected_sha256: str = LOCKED_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Verify the frozen TEST manifest without reading gold values.

    The verifier intentionally examines only partition metadata, source
    identity/exposure fields, rights metadata, and the *presence* of hashed
    grading metadata.  It never reads a question or a gold alias value and it
    rejects committed gold-label fields.  This is a readiness check, not an
    evaluation runner.
    """
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = sidecar_path or Path(f"{manifest_path}.sha256")
    if not sidecar.exists():
        raise ValueError(f"locked manifest sidecar is missing: {sidecar}")
    recorded = sidecar.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise ValueError("locked manifest does not match its committed sidecar")
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("locked manifest differs from the committed M14-V baseline")
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("locked manifest must be a JSON object")
    if manifest.get("partition") != LOCKED_PARTITION or manifest.get("status") != "FROZEN_NOT_EXECUTED":
        raise ValueError("locked manifest is not the frozen, unexecuted TEST partition")
    if manifest.get("gold_labels_sealed") is not True or manifest.get("gold_labels_committed") is not False:
        raise ValueError("locked gold-label seal state is not the M14-V freeze")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or manifest.get("case_count") != len(cases) or len(cases) != 473:
        raise ValueError("locked manifest case count is not 473")
    if any(not isinstance(case, dict) for case in cases):
        raise ValueError("locked manifest contains a non-object case")
    forbidden_gold_keys = {"gold_labels", "gold_aliases", "gold_aliases_for_grading_only", "gold_answers", "answers"}
    if any(forbidden_gold_keys.intersection(case) for case in cases):
        raise ValueError("locked manifest contains committed gold values")
    case_ids = [case.get("case_id") for case in cases]
    source_hashes = [case.get("source_sha256") for case in cases]
    if len(set(case_ids)) != 473 or len(set(source_hashes)) != 473:
        raise ValueError("locked case or source identities are not unique")
    if any(
        case.get("official_split") != "TEST"
        or case.get("source_unseen") is not True
        or case.get("source_exposure_status") != "PROJECT_SOURCE_UNSEEN_BY_EXACT_SOURCE_INVENTORY"
        or case.get("question_exposure_status") != "PROJECT_UNSEEN_BY_SOURCE_EXCLUSION"
        or case.get("gold_available") is not False
        or not isinstance(case.get("gold_alias_hash"), str)
        or len(case["gold_alias_hash"]) != 64
        for case in cases
    ):
        raise ValueError("locked source-unseen or sealed grading metadata invariant failed")
    rights_incomplete = 0
    for case in cases:
        rights = case.get("rights") or {}
        allowed = rights.get("allowed_uses") or []
        if not rights.get("acl_scope") or not rights.get("license_url") or "model_processing" not in allowed:
            rights_incomplete += 1
    categories = Counter(str(case.get("task_type")) for case in cases)
    expected_categories = {"binary_event": 139, "count": 14, "general": 313, "temporal": 7}
    if dict(categories) != expected_categories:
        raise ValueError("locked task distribution differs from the M14-V freeze")
    return {
        "schema": "omni.m14_w_locked_integrity/v1",
        "manifest": manifest_path.name,
        "manifest_sha256": digest,
        "sidecar_sha256": recorded,
        "baseline_sha256": expected_sha256,
        "partition": LOCKED_PARTITION,
        "status": manifest["status"],
        "case_count": len(cases),
        "distinct_source_count": len(set(source_hashes)),
        "task_distribution": dict(sorted(categories.items())),
        "source_unseen_all": True,
        "gold_values_read": False,
        "gold_alias_values_read": False,
        "gold_labels_committed": False,
        "gold_alias_hashes_present": True,
        "rights_acl_metadata_complete": rights_incomplete == 0,
        "rights_incomplete_case_count": rights_incomplete,
        "historical_exposure_status": "M9/M11 exposure exclusions remain recorded in committed historical artifacts; no seal or case identity changed",
    }


def _case_hash(case: Mapping[str, Any], seed: str) -> str:
    return hashlib.sha256(f"{seed}|{case.get('case_id', '')}".encode("utf-8")).hexdigest()


def _task_counts(cases: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(case.get("task_type")) for case in cases).items()))


def build_evaluation_protocol(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Build the M14-W pre-registration from a frozen manifest only.

    Population B is selected by the frozen task/capability policy before any
    observation or grading result exists.  Case IDs are used only to derive a
    deterministic staged sample and are not emitted in the protocol artifact.
    """
    cases = list(manifest.get("cases") or [])
    if len(cases) != 473:
        raise ValueError("protocol requires the 473-case frozen manifest")
    supported = [case for case in cases if case.get("task_type") in SUPPORTED_CLOSED_FORM_TASKS]
    count_cases = [case for case in cases if case.get("task_type") == "count"]
    general_cases = [case for case in cases if case.get("task_type") == "general"]
    staged_general = sorted(general_cases, key=lambda case: _case_hash(case, STAGED_GENERAL_SEED))[:30]
    staged_cases = supported + count_cases + staged_general
    staged_cases = sorted(staged_cases, key=lambda case: str(case.get("case_id")))
    staged_guided = supported + count_cases
    full_n = len(cases)
    staged_n = len(staged_cases)
    return {
        "schema": "omni.m14_w_evaluation_protocol/v1",
        "status": "PRE_REGISTERED_NOT_EXECUTED",
        "locked_partition": LOCKED_PARTITION,
        "classifier_version_for_locked_selection": CLASSIFIER_VERSION,
        "candidate_classifier_version": CANDIDATE_CLASSIFIER_VERSION,
        "selection_is_outcome_independent": True,
        "population_a": {
            "definition": "all cases in the frozen LOCKED_TEST manifest",
            "case_count": full_n,
            "task_distribution": _task_counts(cases),
        },
        "population_b": {
            "definition": "cases whose frozen task_type is binary_event, temporal, or sound_identification; selected before inference",
            "policy_tasks": list(SUPPORTED_CLOSED_FORM_TASKS),
            "case_count": len(supported),
            "task_distribution": _task_counts(supported),
        },
        "arms": {
            "native_observation": "MiniCPM question-aware native observation; one serial call per scheduled case",
            "native_direct": "deterministic native-direct evaluation from the persisted observation; zero Qwen calls; only enabled task policy",
            "guided_qwen": "structured reader over the persisted observation; no retrieval or fallback; general-task contract gate remains open",
            "majority_baseline": "TRAIN-derived deterministic label-frequency baseline; no model call",
            "question_only_baseline": "pre-registered diagnostic only; not authorized for this execution and zero calls",
        },
        "metrics": {
            "primary": ["exact_normalized_answer_accuracy", "explicit_coverage", "abstention_rate"],
            "secondary": ["task_stratified_accuracy", "earliest_loss_stage", "source_binding_integrity", "citation_validity", "wall_time_by_stage"],
            "grading": "frozen M14-J exact normalized aliases and three-annotator majority; semantic judging disabled",
            "unsupported_or_unresolved": "reported separately; never counted as correct",
        },
        "full_plan": {
            "cases": full_n,
            "native_observation_calls": full_n,
            "native_direct_evaluations": len(supported),
            "guided_qwen_calls": full_n,
            "majority_evaluations": full_n,
            "question_only_calls": 0,
            "model_calls_total": full_n * 2,
            "contract_gate": "general cases require a separately approved structured reader contract before their guided result is interpreted",
        },
        "staged_plan": {
            "selection_seed": STAGED_GENERAL_SEED,
            "cases": staged_n,
            "task_distribution": _task_counts(staged_cases),
            "native_observation_calls": staged_n,
            "native_direct_evaluations": len(supported),
            "guided_qwen_calls": len(staged_guided),
            "majority_evaluations": staged_n,
            "question_only_calls": 0,
            "model_calls_total": staged_n + len(staged_guided),
            "general_cases_are_diagnostic_only": True,
        },
        "ceilings": {
            "minicpm_calls_full": full_n,
            "qwen_calls_full": full_n,
            "minicpm_calls_staged": staged_n,
            "qwen_calls_staged": len(staged_guided),
            "direct_qwen_calls": 0,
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
        },
        "timing_estimate": {
            "basis": "M14-V development pilot means; estimate only, not a new measurement",
            "native_observation_mean_ms": 4595.5,
            "guided_qwen_route_mean_ms": 2502.9,
            "full_serial_compute_minutes_estimate": round((full_n * (4595.5 + 2502.9)) / 60000, 1),
            "staged_serial_compute_minutes_estimate": round((staged_n * 4595.5 + len(staged_guided) * 2502.9) / 60000, 1),
        },
    }
