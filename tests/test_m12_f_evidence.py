"""M12-F CPU-only evidence relevance/sufficiency diagnostics."""

from __future__ import annotations

from src.omni.evidence_diagnostics import (
    INSUFFICIENT,
    NOT_EVALUATED,
    PARTIAL,
    RELEVANT,
    SUFFICIENT,
    UNKNOWN,
    diagnose,
)


def _entry(entry_id: str = "doc:p1", **extra):
    return {
        "entry_id": entry_id,
        "channel": "document",
        "origin": "original",
        "native_modality": "TEXT",
        "text_shadow_kind": "source_text",
        "acl_scope": "tenant:a",
        "license_status": "cleared",
        **extra,
    }


def test_no_evidence_is_structurally_insufficient_but_not_lexically_irrelevant():
    d = diagnose(entries=[], outcome_code="NO_EVIDENCE_RETRIEVED")
    assert d["relevance"]["status"] == NOT_EVALUATED
    assert d["sufficiency"]["status"] == INSUFFICIENT
    assert d["missing_information_category"] == "no_authorized_source_evidence_delivered"
    assert d["safety"]["score_or_keyword_is_not_sufficiency"] is True


def test_delivered_evidence_does_not_become_sufficient_from_a_valid_id():
    d = diagnose(entries=[_entry()], selected_ids=["doc:p1"], delivered_ids=["doc:p1"])
    assert d["relevance"]["status"] == UNKNOWN
    assert d["sufficiency"]["status"] == UNKNOWN
    assert d["sufficiency"]["basis"] == "semantic_completeness_not_objectively_evaluated"
    assert d["source_evidence_ids"] == ["doc:p1"]


def test_explicit_offline_labels_are_separate_and_preserve_provenance():
    d = diagnose(
        entries=[_entry()],
        selected_ids=["doc:p1"],
        delivered_ids=["doc:p1"],
        objective={"relevance": "relevant", "sufficiency": "sufficient", "basis": "benchmark_grounded", "source": "fixed_dev_label"},
    )
    assert d["relevance"] == {"status": RELEVANT, "basis": "benchmark_grounded", "decision_layer": "offline_label"}
    assert d["sufficiency"] == {"status": SUFFICIENT, "basis": "benchmark_grounded", "decision_layer": "offline_label"}
    assert d["objective_label_source"] == "fixed_dev_label"


def test_missing_required_modality_is_partial_or_insufficient_not_sufficient():
    d = diagnose(
        entries=[_entry()],
        selected_ids=["doc:p1"],
        delivered_ids=["doc:p1"],
        required_modality_coverage={"audio": "required", "text": "complete"},
        covered_modalities=["text"],
    )
    assert d["sufficiency"]["status"] == PARTIAL
    assert d["missing_required_modalities"] == ["audio"]
    assert d["missing_information_category"] == "missing_required_modality"


def test_unauthorized_evidence_cannot_be_promoted_by_a_benchmark_label():
    d = diagnose(
        entries=[_entry(authorized=False)],
        selected_ids=["doc:p1"],
        delivered_ids=["doc:p1"],
        objective={"relevance": "relevant", "sufficiency": "sufficient", "basis": "benchmark_grounded"},
    )
    assert d["relevance"]["status"] == RELEVANT
    assert d["sufficiency"]["status"] == INSUFFICIENT
    assert d["unauthorized_evidence_ids"] == ["doc:p1"]
