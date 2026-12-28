"""Build the M12-F offline evidence diagnostic inventory.

This tool reads only committed M9/V2a exports and the already-recorded M12
freeze artifacts.  It never calls a model, a retriever, or a service.  The
inventory is intentionally conservative: saved answer grades are reported as
answer-correctness labels, not as relevance or semantic-sufficiency labels.
Unavailable intermediate stages remain ``STAGE_UNRESOLVED``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

# Allow direct execution from the repository root without changing the
# project's runtime environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.omni.evidence_diagnostics import diagnose


REPO = Path(__file__).resolve().parents[2]
GRADES = REPO / "docs/sdd/omni/m9/v2a_real/v2a_grades_grader2.json"
RECORDS = REPO / "docs/sdd/omni/m9/v2a_real/records"
VALIDATION = REPO / "docs/sdd/omni/m9/validation_manifest.json"
EXPOSURE = REPO / "docs/sdd/omni/m12/exposure_integrity.json"
FUNNEL = REPO / "docs/sdd/omni/m12/evidence_funnel.json"
RELEVANCE = REPO / "docs/sdd/omni/m6/relevance_recorded.json"

STAGE_UNRESOLVED = "STAGE_UNRESOLVED"
RETRIEVAL_MISS = "RETRIEVAL_MISS"
SELECTION_MISS = "SELECTION_MISS"
NATIVE_OBSERVATION_MISS = "NATIVE_OBSERVATION_MISS"
READER_EVIDENCE_MISSING = "READER_EVIDENCE_MISSING"
READER_UNSUPPORTED_ABSTENTION = "READER_UNSUPPORTED_ABSTENTION"
GROUNDING_REMOVED_SUPPORTED_ANSWER = "GROUNDING_REMOVED_SUPPORTED_ANSWER"
CORRECT_ABSTENTION = "CORRECT_ABSTENTION"
UNSUPPORTED_CONFIDENT_ANSWER = "UNSUPPORTED_CONFIDENT_ANSWER"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha256(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def short_record_id(rid: str) -> str:
    for prefix in ("negative_new__", "negative_old__", "oracle_new__", "oracle_old__", "doc__"):
        if rid.startswith(prefix):
            return rid[len(prefix):]
    return rid


def state_ids(entries: list[Mapping[str, Any]], state: str) -> list[str]:
    return [str(e["entry_id"]) for e in entries if state in (e.get("state_set") or [])]


def source_ids(entries: list[Mapping[str, Any]]) -> list[str]:
    return [
        str(e["entry_id"])
        for e in entries
        if e.get("origin") == "original" and e.get("channel") != "query"
    ]


def compact_native_calls(calls: Any) -> list[dict[str, Any]]:
    result = []
    for call in calls or []:
        if not isinstance(call, Mapping):
            continue
        result.append({
            "stage": call.get("stage"),
            "made": bool(call.get("made")),
            "status": call.get("status"),
            "model": call.get("model"),
            "prompt_mode": call.get("prompt_mode"),
            "raw_chars": len(str(call.get("raw_text") or "")),
            "question_result_status": (call.get("question_result") or {}).get("status"),
        })
    return result


def compact_manifest_entries(entries: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Preserve stage/provenance metadata without source text or raw output."""
    result = []
    for entry in entries:
        states = entry.get("state_set") or []
        result.append({
            "id": entry.get("entry_id"),
            "source_id": entry.get("source_id"),
            "channel": entry.get("channel"),
            "origin": entry.get("origin"),
            "native_modality": entry.get("native_modality"),
            "acl_scope": entry.get("acl_scope"),
            "license_status": entry.get("license_status"),
            "states": list(states),
            "selected": "selected" in states,
            "delivered": "delivered" in states,
            "derived_from": list(entry.get("derived_from") or []),
            "producer": entry.get("producer"),
            "media_read": (entry.get("notes") or {}).get("media_read"),
            "media_not_read_reason": (entry.get("notes") or {}).get("media_not_read_reason"),
        })
    return result


def classify_first_loss(
    *,
    record: Mapping[str, Any],
    case: Mapping[str, Any] | None,
    entries: list[Mapping[str, Any]],
    native_calls: list[Mapping[str, Any]],
    historical_row: Mapping[str, Any] | None,
) -> tuple[str | None, str]:
    """Classify only a structurally demonstrable loss.

    A final answer, citation, or score is not used to infer a semantic stage.
    The saved M12 funnel export is authoritative for known historical
    unobservability; all other non-structural cases remain unresolved.
    """
    if historical_row:
        old_loss = historical_row.get("first_loss")
        if old_loss is None and historical_row.get("outcome_code") == "ANSWERED":
            return None, "historical_funnel_answered_no_first_loss"
        if str(old_loss).startswith("unobservable:"):
            return STAGE_UNRESOLVED, "saved_export_did_not_preserve_complete_funnel"
        if old_loss in {"guard_changed_or_qualified_text"}:
            return STAGE_UNRESOLVED, "guard_change_was_preserved_but_support_was_not_objectively_labeled"

    retrieved = state_ids(entries, "retrieved")
    selected = state_ids(entries, "selected")
    delivered_source = [
        str(e["entry_id"])
        for e in entries
        if e.get("origin") == "original" and "delivered" in (e.get("state_set") or [])
    ]
    gold_ids = set((case or {}).get("gold", {}).get("corpus_ids") or [])
    known_gold_entry = any(e.get("entry_id") in gold_ids or e.get("source_id") in gold_ids for e in entries)
    required = (case or {}).get("required_native_modality")
    observer_calls = [c for c in native_calls if c.get("stage") in {"observer", "native_observer"}]

    if gold_ids and not known_gold_entry and not retrieved:
        return RETRIEVAL_MISS, "gold evidence is explicit but no retrieved entry was preserved"
    if gold_ids and not known_gold_entry and retrieved and not selected:
        return SELECTION_MISS, "retrieved entries exist but no selected entry was preserved"
    if required and selected and observer_calls and not any(c.get("status") == "ok" for c in observer_calls):
        return NATIVE_OBSERVATION_MISS, "required native stage was selected but saved observer status was not ok"
    if selected and not delivered_source:
        return READER_EVIDENCE_MISSING, "selected original evidence was not delivered to the final reader"

    outcome = record.get("result", {}).get("outcome_code")
    if outcome == "ABSTAINED_NO_SUPPORT" and delivered_source:
        return STAGE_UNRESOLVED, "delivered evidence exists but the saved export lacks semantic reader-support labels"
    if outcome == "ANSWERED" and historical_row and historical_row.get("guard_changed_text"):
        return STAGE_UNRESOLVED, "guard changed text but the saved export does not establish supported-answer removal"
    return STAGE_UNRESOLVED, "first demonstrable loss is not available from preserved artifacts"


def build_outcome_grade_cross_tab(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Report outcome/grade cells without collapsing multi-arm case records.

    The saved V2a export has one row per historical arm/record, while several
    rows can share a case ID.  The row-level cells preserve the exact 38-row
    denominator.  The case-level pattern table then reports how many unique
    case IDs have each *set* of outcomes and grade verdicts, rather than
    inventing a single verdict for a mixed-arm case.
    """
    row_cells: Counter[tuple[str, str]] = Counter()
    cell_cases: dict[tuple[str, str], set[str]] = {}
    by_case: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        outcome = str(row["stage_inventory"]["guarded_answer"].get("outcome_code") or "UNLABELED")
        grade = str(row["answer_grade"].get("verdict") or "UNLABELED")
        case_id = str(row.get("case_id") or "UNKNOWN_CASE")
        cell = (outcome, grade)
        row_cells[cell] += 1
        cell_cases.setdefault(cell, set()).add(case_id)
        by_case.setdefault(case_id, []).append(row)

    cells = [
        {
            "outcome_code": outcome,
            "answer_grade_verdict": grade,
            "historical_row_count": row_cells[(outcome, grade)],
            "unique_case_id_count": len(cell_cases[(outcome, grade)]),
        }
        for outcome, grade in sorted(row_cells)
    ]

    patterns: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
    pattern_rows: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
    for case_rows in by_case.values():
        outcomes = tuple(sorted({
            str(row["stage_inventory"]["guarded_answer"].get("outcome_code") or "UNLABELED")
            for row in case_rows
        }))
        grades = tuple(sorted({
            str(row["answer_grade"].get("verdict") or "UNLABELED")
            for row in case_rows
        }))
        pattern = (outcomes, grades)
        patterns[pattern] += 1
        pattern_rows[pattern] += len(case_rows)

    case_patterns = [
        {
            "outcome_codes": list(outcomes),
            "answer_grade_verdicts": list(grades),
            "unique_case_id_count": patterns[(outcomes, grades)],
            "historical_row_count": pattern_rows[(outcomes, grades)],
        }
        for outcomes, grades in sorted(patterns)
    ]
    return {
        "unit": "historical V2a record row (one arm/record)",
        "historical_row_denominator": len(rows),
        "unique_case_id_denominator": len(by_case),
        "row_level_cells": cells,
        "case_level_patterns": case_patterns,
        "interpretation": (
            "Rows sharing a case ID are not collapsed: mixed-arm cases retain a set-valued "
            "outcome/grade pattern so no semantic label is invented."
        ),
    }


def build_row(
    grade_row: Mapping[str, Any],
    record: Mapping[str, Any],
    case: Mapping[str, Any] | None,
    exposure: Mapping[str, Any],
    old_funnel_row: Mapping[str, Any] | None,
) -> dict[str, Any]:
    result = record.get("result") or {}
    manifest = result.get("manifest") or {}
    entries = list(manifest.get("entries") or [])
    rid = str(grade_row["rid"])
    case_id = str(grade_row.get("case") or short_record_id(rid))
    source_entries = source_ids(entries)
    selected = state_ids(entries, "selected")
    delivered = state_ids(entries, "delivered")
    delivered_source = [
        i for i in delivered
        if next((e for e in entries if str(e.get("entry_id")) == i), {}).get("origin") == "original"
    ]
    native_calls = compact_native_calls(result.get("reader_calls"))
    old_row = old_funnel_row or {}
    exposure_ids = set(exposure.get("m9_affected_case_ids") or [])
    if case_id in exposure_ids:
        exposure_status = "post_seal_artifact_exposed"
        exposure_sources = exposure.get("current_target_artifact_paths", {}).get(case_id, [])
    else:
        exposure_status = "historical_v2a_artifact_not_a_held_out_claim"
        exposure_sources = []

    required = (case or {}).get("required_native_modality")
    covered = set()
    if delivered_source:
        covered.add((case or {}).get("modality") or "unknown")
    if any(c.get("stage") == "observer" and c.get("status") == "ok" for c in native_calls):
        covered.add(required or (case or {}).get("modality") or "unknown")
    diagnostic = diagnose(
        entries=entries,
        selected_ids=selected,
        delivered_ids=delivered,
        required_modality_coverage={required: "required"} if required else {},
        covered_modalities=sorted(covered),
        channel_coverage=result.get("coverage"),
        missing_channels=result.get("missing_channels"),
        outcome_code=result.get("outcome_code"),
        question_available=bool((case or {}).get("query") or result.get("query")),
    )
    first_loss, first_loss_basis = classify_first_loss(
        record=record,
        case=case,
        entries=entries,
        native_calls=native_calls,
        historical_row=old_row,
    )
    raw = grade_row.get("answer_raw")
    kept = grade_row.get("answer_kept_m9")
    return {
        "record_id": rid,
        "case_id": case_id,
        "arm": rid.split("__", 1)[0] if "__" in rid else "document",
        "paired": bool(grade_row.get("paired")),
        "dataset": (case or {}).get("dataset"),
        "question_type": grade_row.get("qtype") or (case or {}).get("question_type") or (case or {}).get("task_type"),
        "modality": (case or {}).get("modality"),
        "required_native_modality": required,
        "historical_exposure": {
            "status": exposure_status,
            "current_artifact_sources": list(exposure_sources),
            "eligible_for_future_validation": case_id not in exposure_ids,
        },
        "sealed_case": {
            "stratum": (case or {}).get("stratum"),
            "label_kind": (case or {}).get("label_kind"),
            "label_provenance": (case or {}).get("label_provenance"),
            "gold_answer_present": bool((case or {}).get("gold")),
            "gold_evidence_ids": list((case or {}).get("gold", {}).get("corpus_ids") or []),
            "gold_answer_label_source": (case or {}).get("gold", {}).get("label_source"),
        },
        "stage_inventory": {
            "retrieved_evidence_ids": state_ids(entries, "retrieved"),
            "selected_evidence_ids": selected,
            "native_observation": native_calls,
            "reader_input": {
                "delivered_evidence_ids": delivered,
                "delivered_source_evidence_ids": delivered_source,
                "preserved": bool(result.get("delivered_to_final_reader") or delivered),
                "entry_metadata": compact_manifest_entries(entries),
            },
            "raw_answer": {
                "present": raw is not None and bool(str(raw)),
                "chars": len(str(raw or "")),
                "sha256": text_sha256(raw),
            },
            "guarded_answer": {
                "present": kept is not None and bool(str(kept)),
                "chars": len(str(kept or "")),
                "sha256": text_sha256(kept),
                "outcome_code": result.get("outcome_code"),
                "guard_changed_text": bool(old_row.get("guard_changed_text")),
            },
        },
        "diagnostic": diagnostic,
        "answer_grade": {
            "kind": "answer_correctness_only",
            "verdict": (grade_row.get("grade_kept_m9") or {}).get("verdict"),
            "reference_present": bool(grade_row.get("reference")),
            "not_a_relevance_or_sufficiency_label": True,
        },
        "first_demonstrable_failure": {
            "stage": first_loss,
            "basis": first_loss_basis,
            "historical_funnel_classification": old_row.get("classification"),
        },
        "preservation_gaps": {
            "retrieval_selection_prompt_funnel_complete": bool(old_row.get("retrieved_evidence_preserved") and old_row.get("selected_evidence_preserved")),
            "native_text_preserved": bool(old_row.get("native_text_preserved")),
            "stage_unresolved_required_when_missing": first_loss == STAGE_UNRESOLVED,
        },
    }


def build_inventory() -> dict[str, Any]:
    grades_doc = read_json(GRADES)
    validation_doc = read_json(VALIDATION)
    exposure_doc = read_json(EXPOSURE)
    funnel_doc = read_json(FUNNEL)
    relevance_doc = read_json(RELEVANCE)
    cases = {str(c["id"]): c for c in validation_doc.get("cases", [])}
    old_funnel = {str(row["record_id"]): row for row in funnel_doc.get("rows", [])}
    records = {}
    for path in sorted(RECORDS.glob("*.json")):
        record = read_json(path)
        records[str(record.get("rid"))] = record

    rows = []
    missing_records = []
    missing_cases = []
    for grade_row in grades_doc.get("rows", []):
        rid = str(grade_row["rid"])
        record = records.get(rid)
        if record is None:
            missing_records.append(rid)
            continue
        case_id = str(grade_row.get("case") or short_record_id(rid))
        case = cases.get(case_id)
        if case is None:
            missing_cases.append(case_id)
        rows.append(build_row(grade_row, record, case, exposure_doc, old_funnel.get(rid)))

    stage_counts = Counter(row["first_demonstrable_failure"]["stage"] or "NOT_APPLICABLE" for row in rows)
    relevance_counts = Counter(row["diagnostic"]["relevance"]["status"] for row in rows)
    sufficiency_counts = Counter(row["diagnostic"]["sufficiency"]["status"] for row in rows)
    outcome_counts = Counter(row["stage_inventory"]["guarded_answer"]["outcome_code"] for row in rows)
    grade_counts = Counter(row["answer_grade"]["verdict"] for row in rows)
    exposed = [row["case_id"] for row in rows if row["historical_exposure"]["status"] == "post_seal_artifact_exposed"]
    return {
        "schema": "omni.m12_f_diagnostic/v1",
        "tool": "research/experiments/omni_m12_f_diagnostic.py",
        "model_or_service_calls": 0,
        "historical_records_contain_model_outputs": True,
        "privacy": {
            "raw_user_queries_included": False,
            "raw_source_text_included": False,
            "raw_answers_included": False,
            "answer_and_observation_hashes_are_sha256": True,
        },
        "sources": {
            "grades": {
                "path": str(GRADES.relative_to(REPO)),
                "sha256": sha256(GRADES),
                "grader": grades_doc.get("grader"),
                "outcome_field": "rows[].outcome_code",
                "answer_grade_field": "rows[].grade_kept_m9.verdict",
            },
            "records": {"path": str(RECORDS.relative_to(REPO)), "count": len(records)},
            "validation_manifest": {"path": str(VALIDATION.relative_to(REPO)), "sha256": sha256(VALIDATION)},
            "exposure_integrity": {"path": str(EXPOSURE.relative_to(REPO)), "sha256": sha256(EXPOSURE)},
            "historical_funnel": {"path": str(FUNNEL.relative_to(REPO)), "sha256": sha256(FUNNEL)},
            "fixed_relevance_controls": {"path": str(RELEVANCE.relative_to(REPO)), "sha256": sha256(RELEVANCE)},
        },
        "historical_freeze": {
            "classification": exposure_doc.get("classification"),
            "original_seals_unchanged": exposure_doc.get("original_seals_unchanged"),
            "m9_affected_case_ids": list(exposure_doc.get("m9_affected_case_ids") or []),
            "future_eligibility": exposure_doc.get("future_eligibility", {}).get("m9_affected"),
            "not_rewritten": list(exposure_doc.get("not_rewritten") or []),
            "inventory_exposed_case_ids": exposed,
        },
        "fixed_controls": {
            "source_decision_rule": relevance_doc.get("decision_rule"),
            "n_positive": relevance_doc.get("n_positive"),
            "n_negative": relevance_doc.get("n_negative"),
            "threshold_table": relevance_doc.get("table"),
            "reference": relevance_doc.get("reference"),
            "activation": "OFF; exploratory controls are not calibrated and do not gate production",
        },
        "acceptance_rules": {
            "relevance_statuses": ["RELEVANT", "IRRELEVANT", "UNKNOWN", "NOT_EVALUATED"],
            "sufficiency_statuses": ["SUFFICIENT", "PARTIAL", "INSUFFICIENT", "UNKNOWN", "NOT_EVALUATED"],
            "answer_grade_is_not_semantic_support": True,
            "citation_is_not_semantic_support": True,
            "model_derived_is_not_original": True,
            "unavailable_stage_must_be_stage_unresolved": True,
        },
        "summary": {
            "records": len(rows),
            "unique_case_ids": len({row["case_id"] for row in rows}),
            "missing_record_files": missing_records,
            "missing_validation_cases": sorted(set(missing_cases)),
            "outcome_codes": dict(sorted(outcome_counts.items())),
            "answer_grade_verdicts": dict(sorted(grade_counts.items())),
            "first_demonstrable_failure": dict(sorted(stage_counts.items())),
            "relevance_statuses": dict(sorted(relevance_counts.items())),
            "sufficiency_statuses": dict(sorted(sufficiency_counts.items())),
            "post_seal_exposed_rows": len(exposed),
        },
        "outcome_grade_cross_tabulation": build_outcome_grade_cross_tab(rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPO / "docs/sdd/omni/m12/m12_f_diagnostic.json")
    args = parser.parse_args()
    inventory = build_inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(inventory["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
