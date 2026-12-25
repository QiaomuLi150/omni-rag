"""Run the fixed M12-B numerical mutation suite without model calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.omni.grounding import ground_answer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/sdd/omni/m12/mutation_results.json"

DOC = {
    "doc:finqa": {
        "text": "Net revenues from debt securities and loans were $1,947 million; total net revenues were $7,018 million.",
        "channel": "document",
        "origin": "original",
        "kind": None,
    },
    "doc:unrelated": {
        "text": "Unrelated company figures: $1,947 million and $7,018 million.",
        "channel": "document",
        "origin": "original",
        "kind": None,
    },
}
QUESTION = "What share of total net revenues came from debt securities and loans?"
BASE_PREFIX = "The share was "
BASE = "(1,947 / 7,018) × 100 = 27.7%"


def run_case(name: str, mutation_type: str, answer: str, expected: str, delivered: Dict[str, Any] = DOC) -> Dict[str, Any]:
    result = ground_answer(answer, QUESTION, delivered, derived=True, typed_attribution=True)
    claim = result["claims"][-1]
    deriv = claim.get("derived_figures") or {}
    arithmetic = "verified" if "27.7" in deriv else "not_verified"
    return {
        "source_case": "m12_numeric_share_finqa_fixture",
        "mutation": name,
        "mutation_type": mutation_type,
        "answer": answer,
        "expected": expected,
        "actual": {
            "status": claim["status"],
            "keep": claim["keep"],
            "arithmetic_consistency": arithmetic,
            "operand_selection": (claim.get("support_layers") or {}).get("operand_selection"),
            "reason": claim.get("reason"),
        },
        "passed": (
            (expected == "rejected" and not claim["keep"] and arithmetic == "not_verified")
            or (expected == "not_fully_verified" and claim["keep"] and arithmetic == "verified" and (claim.get("support_layers") or {}).get("operand_selection") == "not_performed")
        ),
    }


def build() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    rows.append(run_case("changed_operand", "operand_value", BASE_PREFIX + "(1,111 / 7,018) × 100 = 15.8% [doc:finqa].", "rejected"))
    rows.append(run_case("changed_result", "result_value", BASE_PREFIX + "(1,947 / 7,018) × 100 = 31.2% [doc:finqa].", "rejected"))
    rows.append(run_case("changed_unit_or_scale", "unit_scale", BASE_PREFIX + "(1,947 / 7,018) × 100 = 27.7 million [doc:finqa].", "rejected"))
    rows.append(run_case("reversed_operation", "operation_order", BASE_PREFIX + "(7,018 / 1,947) × 100 = 27.7% [doc:finqa].", "rejected"))
    rows.append(run_case("denominator_mismatch", "denominator_value", BASE_PREFIX + "(1,947 / 7,000) × 100 = 27.8% [doc:finqa].", "rejected"))
    rows.append(run_case("unsupported_precision", "rounding_precision", BASE_PREFIX + "(1,947 / 7,018) × 100 = 27.7429% [doc:finqa].", "rejected"))
    rows.append(run_case("removed_operand_source", "source_removed", BASE_PREFIX + "(1,947 / 7,018) × 100 = 27.7% [doc:only-one].", "rejected", {"doc:only-one": DOC["doc:finqa"] | {"text": "Net revenues from debt securities and loans were $1,947 million."}}))
    rows.append(run_case("replaced_with_unrelated_valid_citation", "citation_substitution", BASE_PREFIX + "(1,947 / 7,018) × 100 = 27.7% [doc:unrelated].", "not_fully_verified"))
    rows.append(run_case("unrelated_cited_source_numbers", "operand_relevance", BASE_PREFIX + "(1,947 / 7,018) × 100 = 27.7% [doc:unrelated].", "not_fully_verified"))
    rows.append(run_case("valid_arithmetic_control", "control", BASE + " [doc:finqa].", "not_fully_verified"))
    return {
        "schema": "omni.m12_numeric_mutations/v1",
        "model_or_service_calls": 0,
        "policy": "arithmetic consistency is separate from operand relevance; the latter remains not_performed",
        "rows": rows,
        "passed": all(r["passed"] for r in rows),
    }


def main() -> int:
    report = build()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": report["passed"], "rows": len(report["rows"])}, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
