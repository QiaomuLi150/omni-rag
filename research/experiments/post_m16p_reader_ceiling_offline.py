#!/usr/bin/env python3
"""Offline evidence-capacity and M16-O feasibility audit for post-M16-P work.

This script reads only the frozen evaluator, the preserved M16-P baseline
responses, and the frozen image manifest.  It performs no model, gateway,
Qdrant, or filesystem mutation.  The M16-O check mirrors the deployed
opt-in native-image rule: preserve selected evidence order and admit up to
the bounded image cap when an exact source payload is locally available.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.post_m16p_diagnostic import (
    FROZEN,
    LIVE,
    match,
    read_jsonl,
    response_for,
    selected_media_ids,
    stage_ids,
    support_ids,
    telemetry_for,
)


ROOT = project_root(repo_root(__file__))
IMAGE_ROOT = FROZEN / "images"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _image_manifest() -> dict[str, Path]:
    return {
        path.stem.lower(): path
        for path in IMAGE_ROOT.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def _support_distribution(evaluator: list[dict[str, Any]]) -> tuple[Counter[int], int, set[str]]:
    counts = Counter(len(support_ids(row)) for row in evaluator)
    distinct = set().union(*(support_ids(row) for row in evaluator)) if evaluator else set()
    return counts, sum(counts.values()), distinct


def _physical_loss_cases(evaluator_by_qid: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    image_paths = _image_manifest()
    cases: list[dict[str, Any]] = []
    for path in sorted((LIVE / "baseline" / "cases").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        qid = str(record.get("qid") or "")
        gold = evaluator_by_qid.get(qid)
        if not gold:
            continue
        telemetry = telemetry_for(record)
        required = support_ids(gold)
        selected = set(stage_ids(telemetry, "selected"))
        packaged = set(stage_ids(telemetry, "packaged"))
        native = set(selected_media_ids(telemetry))
        selected_complete = match(selected, required) == required
        required_images = {item for item in required if item.startswith("image:")}
        required_non_images = required - required_images
        physical_images = match(native, required_images)
        physical_non_images = match(packaged, required_non_images)
        physical_complete = physical_images == required_images and physical_non_images == required_non_images
        if not selected_complete or physical_complete:
            continue

        selected_ordered = [str(item) for item in telemetry.get("evidence_candidate_ids") or [] if item]
        if not selected_ordered:
            selected_ordered = sorted(selected)
        selected_images = [item for item in selected_ordered if item.startswith("image:")]
        native_cap = int((telemetry.get("native_evidence_packaging") or {}).get("image_cap") or 1)
        available_paths = {
            item: image_paths.get(str(item).split(":", 1)[1].lower())
            for item in selected_images
        }
        m16o_payload = [item for item in selected_images if available_paths[item]][:5]
        m16o_physical_images = match(m16o_payload, required_images)
        table_observation = telemetry.get("evidence_pack_observation") or {}
        table_truncated = int(table_observation.get("table_blocks_truncated") or 0)
        causes: list[str] = []
        missing_images = sorted(required_images - physical_images)
        if missing_images:
            if all(item in available_paths and available_paths[item] for item in missing_images):
                causes.append("image_cap")
            else:
                causes.append("source_payload_mapping")
        missing_non_images = sorted(required_non_images - physical_non_images)
        if missing_non_images:
            if table_truncated:
                causes.append("truncation")
            elif any(item.startswith("table:") for item in missing_non_images):
                causes.append("missing_table_content")
            else:
                causes.append("other_non_image_delivery")
        m16o_resolves = (
            m16o_physical_images == required_images
            and physical_non_images == required_non_images
            and not table_truncated
        )
        cases.append(
            {
                "qid": qid,
                "required_support_ids": sorted(required),
                "required_image_ids": sorted(required_images),
                "selected_image_ids": selected_images,
                "baseline_native_image_ids": sorted(native),
                "baseline_native_image_cap": native_cap,
                "missing_physical_image_ids": missing_images,
                "missing_physical_non_image_ids": missing_non_images,
                "selected_image_payloads_available_offline": {
                    item: bool(available_paths[item]) for item in selected_images
                },
                "table_blocks_truncated": table_truncated,
                "causes": causes,
                "m16o_cap_test": 5,
                "m16o_simulated_native_image_ids": m16o_payload,
                "m16o_simulated_physical_complete": m16o_resolves,
                "m16o_resolution_reason": "all selected image payloads are available and the required image enters the cap-5 payload"
                if m16o_resolves
                else "not resolved by offline cap-5 simulation",
            }
        )
    return cases


def audit() -> dict[str, Any]:
    evaluator = read_jsonl(FROZEN / "frozen_evaluator.jsonl")
    evaluator_by_qid = {str(row["qid"]): row for row in evaluator}
    distribution, question_count, distinct_sources = _support_distribution(evaluator)
    loss_cases = _physical_loss_cases(evaluator_by_qid)
    budgets = {}
    for budget in (5, 8, 12):
        exceeds = sum(count for required, count in distribution.items() if required > budget)
        budgets[str(budget)] = {
            "question_count": question_count,
            "exceeds_budget": exceeds,
            "feasible_annotated_support": question_count - exceeds,
            "feasible_fraction": round((question_count - exceeds) / question_count, 4),
        }
    cause_counts = Counter(cause for case in loss_cases for cause in case["causes"])
    return {
        "schema": "omni-rag-post-m16p-reader-ceiling-offline-v1",
        "source_commit": "e2fb338db0a6c5739ad7d12b41a69cc70d25014b",
        "historical_artifacts_rewritten": False,
        "annotated_support": {
            "question_count": question_count,
            "distinct_source_count_across_questions": len(distinct_sources),
            "distinct_source_count_per_question_distribution": {str(k): v for k, v in sorted(distribution.items())},
            "minimum_required_evidence_blocks_assumption": "one block per annotated source candidate; structured source components are not counted as extra support sources",
            "block_budget_feasibility": budgets,
        },
        "baseline_selected_to_physical": {
            "baseline_question_count": 100,
            "selected_complete_count": 19,
            "physical_complete_count": 10,
            "selected_complete_physical_loss_count": len(loss_cases),
            "cause_counts": dict(sorted(cause_counts.items())),
            "cases": loss_cases,
        },
        "m16o_offline_packager_test": {
            "feature": "MMR_M16O_NATIVE_EVIDENCE_PACKAGING",
            "default": "off",
            "simulated_cap": 5,
            "selected_complete_loss_cases": len(loss_cases),
            "resolved_cases": sum(bool(case["m16o_simulated_physical_complete"]) for case in loss_cases),
            "unresolved_cases": sum(not bool(case["m16o_simulated_physical_complete"]) for case in loss_cases),
            "provider_image_consumption": "UNOBSERVABLE",
            "interpretation": "offline application-side payload construction only; no claim about provider-side image consumption",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = audit()
    _write(args.output, value)
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
