#!/usr/bin/env python3
"""Audit every persisted M16-P gold-support reader replay.

This is an offline-only audit of the restricted evaluator-side replay records.
It deliberately does not call a model, modify benchmark data, or apply a gold
answer transformation.  It records what the historical replay actually
serialized and what the existing M16-P scorer received.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.experiments.post_m16p_reader_contract_sanity import (
    digest,
    jsonl,
    parse_blocks,
    _media_identity,
)
from research.experiments.post_m16p_reader_diagnostic import score


ROOT = project_root(repo_root(__file__))
M16P = ROOT / "evaluation-data" / "m16p"
FROZEN = M16P / "frozen_v1"
PRIVATE_DEFAULT = Path("/tmp/post_m16p_reader_private")
SUMMARY = ROOT / "Production_Project/AI_Search_Agent/RAG_system/core_system/docs/sdd/omni/post_m16p/reader_diagnostic/summary.json"


# These labels are an audit taxonomy for the preserved outputs, not runtime
# policies.  They are intentionally case-specific only because the task is to
# classify this fixed 13-record historical inventory.
CLASSIFICATION = {
    "05ebd29262e621c850d17f493c6a8b70": "GENUINE_VISUAL_TABLE_REASONING_MISMATCH",
    "05f55966061f165f88c498e845946f5d": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "069ef1b804d676700a3adc0031f2ac74": "GENUINE_COMPARISON_REASONING_MISMATCH",
    "06df29ff562cc3a18efc80097bd086c9": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "06fe6cdfe55cebfece8fa486c7d3c8af": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "1fb2f703d22e753bec82f0dd471311af": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "2033624ae004ea71bbf38eab31d36abc": "UNSUPPORTED_OR_EXCESSIVE_ABSTENTION",
    "20a2999b3dd7eb109f8e49f5e1250ad4": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "21abb41be5016667da271a8a9d6ab43f": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "21efe6a55211d7dedfbd4170bdc378cc": "ANSWER_INCOMPLETE_OR_NONCANONICAL_LONG_FORM",
    "2218f9b9c3abf47ae806ee781f3dfac5": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "22b6cb15d13082f8aa434a5b096a061b": "LEGACY_RELEASE_FORMAT_CONTAMINATION_VALUE_PRESENT",
    "253800991c9289da1e2d07feb845dbea": "GENUINE_COMPARISON_REASONING_MISMATCH",
}


def support_ids(gold: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            f"{str(item.get('doc_part', '')).lower()}:{item.get('doc_id')}"
            for item in gold.get("supporting_context") or []
        )
    )


def answer_values(gold: dict[str, Any]) -> list[str]:
    values = []
    for item in gold.get("answers") or []:
        values.append(str(item.get("answer") if isinstance(item, dict) else item))
    return values


def inspect(private_dir: Path) -> dict[str, Any]:
    evaluator = {
        str(row["qid"]): row
        for row in jsonl(FROZEN / "frozen_evaluator.jsonl")
    }
    requests = {
        str(row["qid"]): row
        for row in jsonl(FROZEN / "frozen_requests.jsonl")
    }
    manifest = {
        str(row.get("item_id")): row
        for row in jsonl(FROZEN / "corpus_manifest.jsonl")
        if row.get("item_id")
    }
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    summary_by_hash = {
        row.get("qid_sha256"): row
        for row in summary.get("records") or []
        if row.get("arm") == "gold_support_only"
    }

    paths = sorted(private_dir.glob("post_m16p_reader_gold_support_only_*.json"))
    cases: list[dict[str, Any]] = []
    for private_path in paths:
        qid = private_path.stem.replace("post_m16p_reader_gold_support_only_", "", 1)
        if qid not in evaluator:
            raise ValueError(f"private replay has no frozen evaluator row: {qid}")
        gold = evaluator[qid]
        request = requests[qid]
        private = json.loads(private_path.read_text(encoding="utf-8"))
        dispatches = private.get("dispatches") or []
        if len(dispatches) != 1:
            raise ValueError(f"expected one reader dispatch for {qid}, got {len(dispatches)}")
        dispatch = dispatches[0]
        summary_row = summary_by_hash.get(digest(qid))
        if summary_row is None:
            raise ValueError(f"no persisted summary row for {qid}")

        raw_prompt = str(dispatch.get("prompt") or "")
        blocks = parse_blocks(raw_prompt, manifest)
        block_ids = {str(block.get("candidate_id")) for block in blocks}
        required = support_ids(gold)
        media_items = [str(value) for value in dispatch.get("media_items") or []]
        media_ids = [_media_identity(value) for value in media_items]
        image_support = [item for item in required if item.startswith("image:")]
        non_image_support = [item for item in required if not item.startswith("image:")]
        physical_image_complete = all(
            item in block_ids and item in media_ids for item in image_support
        )
        physical_text_complete = all(item in block_ids for item in non_image_support)
        media_files_exist = all(Path(value).is_file() for value in media_items)
        physical_complete = physical_image_complete and physical_text_complete and media_files_exist

        raw_answer = str(private.get("model_answer_before_release_validation") or "")
        em, f1 = score(raw_answer, gold)
        sanitized_blocks = []
        for block in blocks:
            sanitized_blocks.append(
                {
                    key: block.get(key)
                    for key in (
                        "candidate_id",
                        "document",
                        "modality",
                        "manifest_source_name",
                        "manifest_image_path",
                        "table_title",
                        "table_name",
                        "content_chars",
                        "content_sha256",
                    )
                }
            )

        cases.append(
            {
                "qid": qid,
                "question": request["question"],
                "question_type": gold.get("question_type"),
                "expected_answers": answer_values(gold),
                "annotated_support_identities": required,
                "reader_route_and_contract": {
                    "historical_prompt_kind": private.get("prompt_kind"),
                    "historical_request_kind": summary_row.get("request_kind"),
                    "typed_contract": "NOT_ACTIVE_IN_HISTORICAL_REPLAY",
                    "canonical_answer_release": "NOT_ACTIVE_IN_HISTORICAL_REPLAY",
                    "citation_verifier": "NOT_PERSISTED_IN_HISTORICAL_REPLAY",
                    "evidence_scope": private.get("raw_material_scope"),
                },
                "reader_input_associations": sanitized_blocks,
                "native_media_payloads": [
                    {
                        "payload_identity": identity,
                        "path": value,
                        "exists": Path(value).is_file(),
                    }
                    for value, identity in zip(media_items, media_ids)
                ],
                "application_physical_support_complete": physical_complete,
                "physical_support_checks": {
                    "required_image_ids_in_blocks_and_media": physical_image_complete,
                    "required_non_image_ids_in_blocks": physical_text_complete,
                    "all_dispatched_media_files_exist": media_files_exist,
                },
                "provider_media_consumption": "UNOBSERVABLE",
                "raw_reader_output": raw_answer,
                "exact_value_supplied_to_official_scorer": raw_answer,
                "typed_parser_result": "NOT_EXECUTED_IN_HISTORICAL_REPLAY",
                "canonical_public_answer": "NOT_AVAILABLE; LEGACY ANSWER WITH CITATIONS WAS SCORED",
                "citation_verification_status": "NOT_PERSISTED_IN_HISTORICAL_REPLAY",
                "official_scorer": {
                    "name": "m16p_existing_scorer_v1",
                    "em": bool(em),
                    "f1": float(f1),
                    "persisted_summary_em": bool(summary_row.get("answer_em")),
                    "persisted_summary_f1": float(summary_row.get("answer_f1") or 0.0),
                },
                "summary_outcome": summary_row.get("outcome"),
                "abstained": bool(summary_row.get("abstained")),
                "reader_provider_calls": summary_row.get("provider_reader_calls"),
                "failure_classification": CLASSIFICATION[qid],
            }
        )

    if len(cases) != 13:
        raise ValueError(f"expected 13 persisted gold-support cases, found {len(cases)}")
    if any(not case["application_physical_support_complete"] for case in cases):
        raise ValueError("historical replay unexpectedly lacks application-side complete support")
    return {
        "schema": "omni-rag-post-m16p-reader-integrity-audit-v1",
        "offline_only": True,
        "historical_arm": "gold_support_only",
        "record_count": len(cases),
        "source_records": {
            "private_directory": str(private_dir),
            "summary": str(SUMMARY),
            "frozen_evaluator": str(FROZEN / "frozen_evaluator.jsonl"),
            "frozen_requests": str(FROZEN / "frozen_requests.jsonl"),
        },
        "m16n_activation_finding": {
            "typed_contract_active": False,
            "canonical_release_active": False,
            "reason": "The preserved records contain only legacy grounded prompts and citation-bearing raw answers; typed parser, release, and verifier fields are absent from both the private schema and persisted summary.",
            "historical_results_unchanged": True,
        },
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.private_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"record_count": result["record_count"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
