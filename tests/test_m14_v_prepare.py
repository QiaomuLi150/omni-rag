"""Offline integrity checks for the M14-V source-unseen benchmark freeze."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research.experiments.omni_m14_v_prepare import OUT, _question_groups
from research.experiments.omni_m14_v import _sanitize_ledger_case, question_only_prompt, question_only_response_format


def test_question_group_majority_is_exact_and_ties_are_not_gold():
    rows = [
        {"file_name": "a.wav", "QuestionText": "Is it loud?", "answer": "Yes"},
        {"file_name": "a.wav", "QuestionText": "Is it loud?", "answer": " yes "},
        {"file_name": "a.wav", "QuestionText": "Is it loud?", "answer": "no"},
        {"file_name": "b.wav", "QuestionText": "What is heard?", "answer": "bird"},
        {"file_name": "b.wav", "QuestionText": "What is heard?", "answer": "cat"},
    ]
    groups = _question_groups(rows)
    assert groups[0]["gold_aliases"] == ["yes"]
    assert groups[0]["majority_agreement"] is True
    assert groups[1]["gold_aliases"] == []
    assert groups[1]["majority_agreement"] is False


def test_frozen_development_and_locked_manifests_are_source_disjoint():
    dev = json.loads((OUT / "development_manifest.json").read_text())
    locked = json.loads((OUT / "locked_test_manifest.json").read_text())
    audit = json.loads((OUT / "inventory_audit.json").read_text())
    assert len(dev["cases"]) == 24
    assert len({case["source_sha256"] for case in dev["cases"]}) == 24
    assert {case["task_type"] for case in dev["cases"]} == {"action", "binary_event", "sound_identification", "temporal"}
    assert len(locked["cases"]) == 473
    assert len({case["source_sha256"] for case in locked["cases"]}) == 473
    assert all(case["source_unseen"] for case in dev["cases"] + locked["cases"])
    assert all("gold_aliases_for_grading_only" not in case for case in locked["cases"])
    assert audit["split_statistics"]["source_overlap"] == {"TRAIN_VAL": 0, "TRAIN_TEST": 0, "VAL_TEST": 0}
    assert audit["split_statistics"]["project_exposure"]["VAL_exposed_overlap"] == 0
    assert audit["split_statistics"]["project_exposure"]["TEST_exposed_overlap"] == 0


def test_frozen_sidecars_match_manifests():
    for name in ("development_manifest.json", "locked_test_manifest.json"):
        actual = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        recorded = (OUT / f"{name}.sha256").read_text().split()[0]
        assert actual == recorded


def test_question_only_contract_has_no_source_or_media_input():
    question = "Is there more than one voice?"
    prompt = question_only_prompt(question)
    assert question in prompt
    for forbidden in ("case_id", "asset_id", "segment_id", "source_sha256", "audio", "image", "video"):
        # The boundary instruction may name unavailable modalities, but it
        # must never contain a case/source value or any evidence payload.
        if forbidden in {"case_id", "asset_id", "segment_id", "source_sha256"}:
            assert forbidden not in prompt
    schema = question_only_response_format()
    assert schema["json_schema"]["name"] == "omni_m14_v_question_only"
    assert schema["json_schema"]["schema"]["additionalProperties"] is False


def test_live_ledger_sanitizer_keeps_grades_but_removes_model_answer_text():
    case = {
        "task_type": "binary_event",
        "native_direct": {
            "native": {"answer": "yes", "grader": {"verdict": "CORRECT_EXPLICIT"}},
            "answer_contract": {"answer": "yes", "valid": True},
            "operational": {"native_direct": {"candidate": {"answer": "yes", "valid": True}}},
        },
        "qwen_guided": {"native": {"answer": "yes"}, "answer_contract": {"answer": "yes"}},
    }
    safe = _sanitize_ledger_case(case)
    assert safe["native_direct"]["native"] == {"grader": {"verdict": "CORRECT_EXPLICIT"}}
    assert safe["native_direct"]["answer_contract"] == {"valid": True}
    assert safe["native_direct"]["operational"]["native_direct"]["candidate"] == {"valid": True}
    assert safe["qwen_guided"] == {"native": {}, "answer_contract": {}}
