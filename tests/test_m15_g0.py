"""Deterministic, offline contracts for the M15-G0 audit."""

import json
from pathlib import Path

from research.experiments.omni_m15_g0 import (
    alias_containment_diagnostic,
    alias_exact_match,
    exact_mcnemar,
    reference_anls,
    release_funnel,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs/sdd/omni/m15/m15_g0"


def test_reference_anls_normalization_aliases_and_empty_values():
    assert reference_anls("  A   B ", ["a b"]) == 1.0
    assert reference_anls("wrong", ["a", "right"]) == 0.0
    assert reference_anls("", [""]) == 1.0
    assert reference_anls("", ["nonempty"]) == 0.0


def test_reference_anls_is_not_substring_containment():
    verbose = "The requested identifier in the supplied record is ZX-2048"
    assert reference_anls(verbose, ["ZX-2048"]) == 0.0
    assert alias_containment_diagnostic(verbose, ["ZX-2048"])
    assert not alias_exact_match(verbose, ["ZX-2048"])


def test_reference_anls_partial_words_and_structured_answers_are_not_silently_extracted():
    assert reference_anls("a", ["ab"]) == 0.0  # NLD == tau is rejected by DocVQA.
    assert reference_anls({"answer": "42"}, ["42"]) == 0.0


def test_release_funnel_counts_and_unknowns_are_explicit():
    rows = [
        {"case_id": "a", "abstained": False, "grade": {"label": "CORRECT"}, "reader_input": {"target_delivered": True}, "grounding": {"citation_validity": [True], "citation_verifier_status": "VERIFIED"}},
        {"case_id": "b", "abstained": False, "grade": {"label": "INCORRECT"}, "reader_input": {"target_delivered": False}, "grounding": {"citation_validity": [True], "citation_verifier_status": "VERIFIED"}},
        {"case_id": "c", "abstained": True, "grade": {"label": "ABSTAINED"}, "reader_input": {"target_delivered": False}, "grounding": {"citation_validity": []}},
        {"case_id": "d", "abstained": False, "grade": {}, "reader_input": {"target_delivered": None}, "grounding": {}},
    ]
    result = release_funnel(rows)
    assert result["n"] == 4
    assert result["counts"] == {"correct": 1, "incorrect": 1, "abstained": 1, "released": 2}
    assert any(row["answer_grade"] == "UNKNOWN" and row["target_delivered"] is None for row in result["case_rows"])
    assert result["metrics"]["factual_support_from_evidence"] is None


def test_wilson_and_exact_mcnemar_handle_zero_denominators_and_no_discordance():
    assert wilson_interval(0, 0)["proportion"] is None
    assert exact_mcnemar(0, 0)["two_sided_p"] == 1.0
    assert exact_mcnemar(1, 0)["two_sided_p"] == 1.0
    assert exact_mcnemar(2, 1)["two_sided_p"] == 1.0


def test_sanitized_audit_artifacts_do_not_copy_restricted_fields():
    forbidden = ("query_or_question", "ground_truth", "source_asset_path", "raw_prompt")
    for path in AUDIT.glob("*.json"):
        text = path.read_text(encoding="utf-8").lower()
        assert not any(field in text for field in forbidden), path


def test_audit_represents_unavailable_metrics_as_null_with_reason():
    scoring = json.loads((AUDIT / "scoring_audit.json").read_text(encoding="utf-8"))
    for run in ("m15d", "m15f"):
        assert scoring[run]["official_continuous_anls"] is None
        assert scoring[run]["official_continuous_anls_missing_reason"] == "NOT_RECOMPUTABLE_MISSING_PREDICTION"
    ocr = json.loads((AUDIT / "ocr_inventory.json").read_text(encoding="utf-8"))
    assert ocr["coverage"] is None
    assert ocr["coverage_missing_reason"]
