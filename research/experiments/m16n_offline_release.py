#!/usr/bin/env python3
"""Replay persisted M16-M typed responses through canonical answer release.

This script is deliberately offline.  It reconstructs the parsed typed value
from the persisted post-release response because the original private Qwen
completion was not retained in the M16-M durable public artifacts.  It never
reads gold data into a request and never calls a model or gateway.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping

from research.experiments.m16k_forensics import (
    gold_answers,
    local_em,
    local_f1,
    official_list_em,
    official_list_f1,
    read_jsonl,
)
from src.gateway.citations import strip_citations
from src.gateway.typed_answer_contract import (
    CONTRACT_ANSWER_CITATIONS,
    TypedAnswer,
    canonical_answer_for_release,
)


def _read_cases(root: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for path in sorted((root / "cases").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("state") == "completed" and int(record.get("http_status") or 0) == 200:
            cases.append(record)
    return cases


def _typed_value(record: Mapping[str, Any]) -> Dict[str, Any]:
    response = record.get("response") or {}
    telemetry = response.get("telemetry") or {}
    contract = telemetry.get("typed_contract") or {}
    status = str(contract.get("status") or "")
    citations = [str(value) for value in contract.get("citations") or []]
    public_answer = str(response.get("answer") or "")

    if bool(contract.get("enabled")) and status == "answered":
        # M16-M retained the public answer after citation attachment, not the
        # private JSON completion.  Removing only identifier-style citation
        # markers reconstructs the parsed answer value without using gold.
        parsed_answer = strip_citations(public_answer)
        typed = TypedAnswer(
            answer=parsed_answer,
            status=status,
            citations=tuple(citations),
            contract=CONTRACT_ANSWER_CITATIONS,
        )
        canonical = canonical_answer_for_release(typed)
        return {
            "original_public_answer": public_answer,
            "reconstructed_typed": {
                "answer": parsed_answer,
                "citations": citations,
                "status": status,
            },
            "canonical_answer": canonical,
            "release_mode": "TYPED_CANONICAL_VALUE_REPLAY",
        }

    return {
        "original_public_answer": public_answer,
        "reconstructed_typed": {
            "answer": "",
            "citations": citations,
            "status": status or "NOT_APPLICABLE",
        },
        "canonical_answer": "",
        "release_mode": "ABSTENTION_OR_NON_TYPED",
    }


def replay(live_root: Path, evaluator_path: Path, output_path: Path) -> Dict[str, Any]:
    evaluator = {str(row["qid"]): row for row in read_jsonl(evaluator_path)}
    rows: List[Dict[str, Any]] = []
    for record in _read_cases(live_root):
        qid = str(record.get("qid"))
        if qid not in evaluator:
            continue
        value = _typed_value(record)
        gold = gold_answers(evaluator[qid])
        raw = str((record.get("response") or {}).get("answer") or "")
        canonical = str(value["canonical_answer"])
        raw_em = official_list_em(raw, gold)
        canonical_em = official_list_em(canonical, gold)
        local_value = any(local_em(canonical, answer) for answer in gold)
        if not (record.get("response") or {}).get("abstained") and not raw_em and canonical_em:
            classification = "FORMATTING_ONLY_CITATION_RELEASE"
        elif (record.get("response") or {}).get("abstained"):
            classification = "ABSTAINED_NO_PRODUCED_ANSWER"
        elif local_value and not canonical_em:
            classification = "OVERPERMISSIVE_LOCAL_LIST_SCORING"
        elif canonical_em:
            classification = "ALREADY_EXACT_AFTER_RELEASE"
        else:
            classification = "GENUINE_ANSWER_MISMATCH"
        rows.append({
            "qid": qid,
            "question": evaluator[qid].get("question"),
            "gold_answers": gold,
            "gold_answer_cardinality": len(gold),
            "original_public_answer": value["original_public_answer"],
            "reconstructed_typed": value["reconstructed_typed"],
            "canonical_answer": canonical,
            "release_mode": value["release_mode"],
            "official_raw_em": bool(raw_em),
            "official_raw_f1": round(official_list_f1(raw, gold), 4),
            "canonical_em": bool(canonical_em),
            "canonical_f1": round(official_list_f1(canonical, gold), 4),
            "canonical_local_em": bool(local_value),
            "canonical_local_f1": round(max((local_f1(canonical, answer) for answer in gold), default=0.0), 4),
            "classification": classification,
            "outcome": (record.get("response") or {}).get("outcome"),
            "abstained": bool((record.get("response") or {}).get("abstained")),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    answered = [row for row in rows if not row["abstained"]]
    summary = {
        "schema": "omni-rag-m16n-offline-canonical-release-v1",
        "live_root": str(live_root),
        "evaluator": str(evaluator_path),
        "records": len(rows),
        "answered_records": len(answered),
        "official_historical_raw_em": sum(row["official_raw_em"] for row in rows),
        "official_historical_raw_f1_mean": round(sum(row["official_raw_f1"] for row in rows) / max(1, len(rows)), 4),
        "canonical_em": sum(row["canonical_em"] for row in rows),
        "canonical_f1_mean": round(sum(row["canonical_f1"] for row in rows) / max(1, len(rows)), 4),
        "canonical_local_em": sum(row["canonical_local_em"] for row in rows),
        "canonical_local_f1_mean": round(sum(row["canonical_local_f1"] for row in rows) / max(1, len(rows)), 4),
        "formatting_only_false_negatives_repaired": sum(row["classification"] == "FORMATTING_ONLY_CITATION_RELEASE" for row in rows),
        "genuine_answer_mismatches": sum(row["classification"] == "GENUINE_ANSWER_MISMATCH" for row in rows),
        "correctness_not_established_from_produced_answer": sum(row["classification"] == "ABSTAINED_NO_PRODUCED_ANSWER" for row in rows),
        "classifications": dict(Counter(row["classification"] for row in rows)),
        "gold_blind": True,
        "model_calls": 0,
        "rows_path": str(output_path),
    }
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-root", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.live_root, args.evaluator, args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
