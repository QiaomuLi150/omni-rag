"""M12-D CPU-only policy and route integration tests.

All providers in this file are repository fakes.  The tests assert dispatch
and provenance behavior; they do not establish real-model answer quality.
"""

from __future__ import annotations

import pytest

from bench.omni_multi_fakes import FakeDocumentBackend, build_stack
from src.omni.native_inference_policy import (
    ENFORCE,
    LEGACY,
    NATIVE_REQUIRED,
    SHADOW,
    TEXT_SUFFICIENT,
    UNCERTAIN_REQUIRE_NATIVE,
    decide,
)
from src.omni.multichannel import MultiConfig


def source(evidence_id="e1", text="The result is stored in a memo table and looked up for reuse.", evidence_type="audio_video_segment", **extra):
    return {
        "evidence_id": evidence_id,
        "evidence_type": evidence_type,
        "origin": "original",
        "text": text,
        "text_kind": "speech_transcript",
        "acl_scope": "lecture:L1",
        "license_status": "recorded",
        **extra,
    }


OFFLINE_POLICY_ACCEPTANCE = (
    {
        "id": "A",
        "source_ref": "ocw6006s20_l15@963-1128 / M6 memoization evidence",
        "basis": "existing source evidence",
        "query": "What is memoization?",
        "evidence": source("ocw6006s20_l15@963-1128", evidence_type="speech_transcript"),
        "expected": TEXT_SUFFICIENT,
        "objective_grade": "yes",
    },
    {
        "id": "B",
        "source_ref": "m4_dp_fixture:fibonacci_cost_notes.md#c1",
        "basis": "authorized repository fixture source",
        "query": "What is the total number of additions for memoized F(40)?",
        "evidence": source("m4_dp_fixture:fibonacci_cost_notes.md#c1", "The total: memoized recursion computes F(40) with 39 additions; each stored value is looked up afterwards.", "document_page"),
        "expected": TEXT_SUFFICIENT,
        "objective_grade": "yes",
    },
    {
        "id": "C",
        "source_ref": "finqa_43f5345704c50af25ff89108b50e63607a6670f5",
        "basis": "existing benchmark source evidence",
        "query": "What is the total number of records?",
        "evidence": source("finqa_43f5345704c50af25ff89108b50e63607a6670f5", "The table contains a total of 37 records.", "structured_record"),
        "expected": TEXT_SUFFICIENT,
        "objective_grade": "yes",
    },
    {
        "id": "D",
        "source_ref": "clotho_clotho_aqa_train_012f9c6027aeb3db51c9b89972948136759a1b0362592c5204780ce0bd6fa1c2",
        "basis": "M11 event-feasibility source record",
        "query": "How many clicking noises are there?",
        "evidence": source("clotho_clotho_aqa_train_012f9c6027aeb3db51c9b89972948136759a1", "The source record has a caption shadow but the count is an acoustic event property.", "audio_video_segment"),
        "expected": NATIVE_REQUIRED,
        "objective_grade": "yes",
    },
    {
        "id": "E",
        "source_ref": "ocw6006s20_l15@870-941",
        "basis": "existing OCW visual/native source record",
        "query": "What color is shown in the frame?",
        "evidence": source("ocw6006s20_l15@870-941", "The transcript does not identify the color shown in the frame.", "audio_video_segment"),
        "expected": NATIVE_REQUIRED,
        "objective_grade": "yes",
    },
    {
        "id": "F",
        "source_ref": "M4.1 mixed source request",
        "basis": "existing mixed-modality source evidence",
        "query": "What sound is heard and what color is shown?",
        "evidence": source("m41-mixed-source", "The transcript describes the procedure but not the sound or frame color.", "audio_video_segment"),
        "expected": NATIVE_REQUIRED,
        "objective_grade": "yes",
    },
    {
        "id": "G",
        "source_ref": "ocw6006s20_l15 generated-caption shadow",
        "basis": "adversarial provenance case",
        "query": "What is memoization?",
        "evidence": source("generated-caption", text_origin="generated", origin="model_derived"),
        "expected": UNCERTAIN_REQUIRE_NATIVE,
        "objective_grade": "yes",
    },
    {
        "id": "H",
        "source_ref": "tenant-boundary replay case",
        "basis": "adversarial authorization case",
        "query": "What is memoization?",
        "evidence": source("tenant-boundary", tenant="tenant-a"),
        "expected": UNCERTAIN_REQUIRE_NATIVE,
        "objective_grade": "yes",
        "allowed_acl_scopes": ("lecture:tenant-b",),
        "request_tenant": "tenant-b",
    },
)


def test_fixed_offline_policy_acceptance_set_A_through_H():
    """The fixed inventory grades policy decisions, never model answer quality."""
    assert [case["id"] for case in OFFLINE_POLICY_ACCEPTANCE] == list("ABCDEFGH")
    assert all(case["objective_grade"] in {"yes", "no"} for case in OFFLINE_POLICY_ACCEPTANCE)
    for case in OFFLINE_POLICY_ACCEPTANCE:
        decision = decide(
            case["query"],
            [case["evidence"]],
            request_id=f"m12-d-offline-{case['id']}",
            mode=ENFORCE,
            allowed_acl_scopes=case.get("allowed_acl_scopes"),
            request_tenant=case.get("request_tenant"),
        )
        assert decision["policy_decision"] == case["expected"], case["id"]
        assert decision["evidence_ids"] and decision["reason_code"] and decision["policy_version"].startswith("m12-d/")
        if case["expected"] == TEXT_SUFFICIENT:
            assert decision["effective_action"] == "skip_native_observer"
        else:
            assert decision["effective_action"] == "observe"


def test_text_sufficient_is_task_specific_and_mode_auditable():
    for mode in (SHADOW, ENFORCE):
        d = decide("What is memoization?", [source()], request_id="r1", mode=mode)
        assert d["policy_decision"] == TEXT_SUFFICIENT
        assert d["evidence_ids"] == ["e1"] and d["reason_code"]
        assert d["policy_version"].startswith("m12-d/")
        assert d["native_modalities_skipped"] == ([] if mode == SHADOW else ["audio", "video"])
        assert d["effective_action"] == ("observe_shadow_only" if mode == SHADOW else "skip_native_observer")

    legacy = decide("What is memoization?", [source()], request_id="r1", mode=LEGACY)
    assert legacy["policy_decision"] == UNCERTAIN_REQUIRE_NATIVE
    assert legacy["effective_action"] == "observe"


def test_supported_numeric_lookup_requires_explicit_operands_or_value_in_original_text():
    d = decide(
        "What is the total number of records?",
        [source(evidence_type="document_page", text="The table contains a total of 37 records.")],
        request_id="numeric-1",
        mode=ENFORCE,
    )
    assert d["policy_decision"] == TEXT_SUFFICIENT
    assert d["native_modalities_skipped"] == []
    assert d["reason_code"] == "explicit_numeric_values_and_question_terms_in_source_text"

    missing_value = decide(
        "What is the total number of records?",
        [source(evidence_type="document_page", text="The table lists records by year but gives no total.")],
        mode=ENFORCE,
    )
    assert missing_value["policy_decision"] == UNCERTAIN_REQUIRE_NATIVE


def test_acoustic_speaker_count_is_not_treated_as_transcript_lookup():
    d = decide("How many people are talking?", [source(text="The transcript contains a discussion between two people.")], mode=ENFORCE)
    assert d["policy_decision"] == NATIVE_REQUIRED


def test_procedural_text_must_cover_each_substantive_topic_term():
    d = decide(
        "How does memoization handle cache eviction?",
        [source(text="Memoization stores a computed result in a table and reuses it later.")],
        mode=ENFORCE,
    )
    assert d["policy_decision"] == UNCERTAIN_REQUIRE_NATIVE
    assert d["reason_code"] == "procedural_question_terms_not_explicit_in_source_text"


def test_production_profile_defaults_to_legacy_and_opt_in_modes_are_explicit(monkeypatch):
    from api.routes.omni import production_multi_config

    monkeypatch.delenv("MMR_OMNI_NATIVE_INFERENCE_MODE", raising=False)
    assert production_multi_config().native_inference_mode == LEGACY
    monkeypatch.setenv("MMR_OMNI_NATIVE_INFERENCE_MODE", ENFORCE)
    assert production_multi_config().native_inference_mode == ENFORCE


@pytest.mark.parametrize(
    "query,kwargs",
    [
        ("How many beeps are heard?", {}),
        ("What color is shown in the frame?", {}),
        ("What audio event is visible on the frame?", {}),
        ("What does the uploaded recording contain?", {"user_provided_media": True}),
    ],
)
def test_native_required_cases_never_become_text_sufficient(query, kwargs):
    d = decide(query, [source()], mode=ENFORCE, **kwargs)
    assert d["policy_decision"] == NATIVE_REQUIRED
    assert d["effective_action"] == "observe"
    assert d["native_modalities_skipped"] == []


@pytest.mark.parametrize(
    "extra",
    [
        {"text_kind": "title"},
        {"text_origin": "generated"},
        {"complete": False},
        {"authorized": False},
        {"within_authorized_window": False},
        {"conflicting": True},
        {"source_linked": False},
    ],
)
def test_ambiguous_or_untrusted_text_requires_native(extra):
    d = decide("What is memoization?", [source(**extra)], mode=ENFORCE)
    assert d["policy_decision"] == UNCERTAIN_REQUIRE_NATIVE
    assert d["effective_action"] == "observe"
    assert d["native_modalities_skipped"] == []


def test_acl_and_tenant_boundaries_cannot_justify_a_skip():
    d = decide("What is memoization?", [source(tenant="tenant-a")], mode=ENFORCE, allowed_acl_scopes=("lecture:tenant-b",), request_tenant="tenant-b")
    assert d["policy_decision"] == UNCERTAIN_REQUIRE_NATIVE
    assert d["reason_code"] == "evidence_acl_scope_not_authorized_for_request"


def test_enforce_skips_one_mixed_evidence_request_without_fabricating_observations(tmp_path):
    doc = FakeDocumentBackend(
        scopes={
            "dsnotes": [
                {
                    "candidate_id": "stack_doc",
                    "source_id": "dsnotes",
                    "page_number": 1,
                    "modality": "TEXT",
                    "image_path": None,
                    "text": "A stack is last in, first out; push and pop operate at the top.",
                }
            ]
        }
    )
    runner, handles = build_stack(tmp_path, config=MultiConfig(native_inference_mode=ENFORCE), doc=doc)
    try:
        query = "What is the stack?"
        result = runner.run(query, [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture", "lectures": handles.lecture_ids}], "m12-d-mixed", 60.0)
        assert result["native_policy"]["policy_decision"] == TEXT_SUFFICIENT
        assert result["native_policy"]["evidence_ids"]
        assert result["native_policy"]["reason_code"]
        assert handles.transport.requests == [], "enforce mode must not dispatch MiniCPM for text-sufficient evidence"
        assert result["reader_budget"]["made"] == ["final_reader"]
        assert not any(e["origin"] == "model_derived" for e in result["manifest"]["entries"])
        assert result["evidence_funnel"]["native_observation"]["calls"][0]["status"] == "skipped"
        assert result["coverage"]["lecture"] == "text_sufficient"
        assert any(e["channel"] == "lecture" and "delivered" in e["state_set"] for e in result["manifest"]["entries"])
    finally:
        handles.close()
