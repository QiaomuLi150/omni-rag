"""Offline M14-W capability-audit, freeze, and timing regressions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from research.experiments.m14_w_timing import REQUIRED_STAGES, run_fake_timing, validate_timing_trace
from research.experiments.omni_m14_w import (
    CANDIDATE_CLASSIFIER_VERSION,
    LOCKED_MANIFEST_SHA256,
    audit,
    build_evaluation_protocol,
    candidate_task_type,
    verify_locked_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "docs/sdd/omni/m14/m14_v/locked_test_manifest.json"
LOCKED_SIDEcar = Path(f"{LOCKED}.sha256")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Are there more than one bird squawking?", "binary_event"),
        ("Is there a person screaming?", "binary_event"),
        ("Is it raining?", "binary_event"),
        ("Can people be heard talking?", "binary_event"),
        ("Are children playing a game?", "binary_event"),
        ("What species of animal can be heard?", "sound_identification"),
        ("What kind of siren is sounding?", "sound_identification"),
        ("What instrument is being played?", "sound_identification"),
        ("Does a car get closer?", "temporal"),
        ("Does the movement get more gentle as time moves on?", "temporal"),
        ("What is heard briefly towards the end of the song?", "temporal"),
    ],
)
def test_candidate_classifier_repairs_only_demonstrated_general_gaps(question, expected):
    assert candidate_task_type(question) == expected
    assert CANDIDATE_CLASSIFIER_VERSION.endswith("candidate")


def test_candidate_classifier_does_not_replace_production_classifier():
    from src.omni.question_obs import CLASSIFIER_VERSION, task_type

    assert CLASSIFIER_VERSION == "omni.audio_task_classifier/v2"
    assert task_type("Are there more than one bird squawking?") == "general"
    assert candidate_task_type("Are there more than one bird squawking?") == "binary_event"


def test_audit_reads_train_val_and_sanitizes_question_samples(tmp_path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    rows = [
        {"file_name": "a.wav", "QuestionText": "Are people talking?", "answer": "yes"},
        {"file_name": "a.wav", "QuestionText": "Are people talking?", "answer": "yes"},
        {"file_name": "b.wav", "QuestionText": "What species of animal can be heard?", "answer": "bird"},
    ]
    for path in (train, val):
        path.write_text(
            "file_name,QuestionText,answer\n" + "\n".join(
                f"{row['file_name']},{row['QuestionText']},{row['answer']}" for row in rows
            ) + "\n",
            encoding="utf-8",
        )
    result = audit(train, val, sample_size=10)
    assert result["splits"]["TRAIN"]["question_groups"] == 2
    assert result["splits"]["TRAIN"]["rows"] == 3
    assert sum(result["splits"]["TRAIN"]["v2_counts"].values()) == 2
    assert all("question" not in item and "source_filename" not in item for item in result["splits"]["TRAIN"]["general_sample"])
    assert all("answer" not in json.dumps(item) for item in result["splits"]["TRAIN"]["general_sample"])


def test_audit_rejects_test_input(tmp_path):
    path = tmp_path / "clotho_test.csv"
    path.write_text("file_name,QuestionText\na.wav,Is it loud?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="TEST input is prohibited"):
        audit(path, path)


def test_locked_manifest_integrity_is_read_only_and_gold_value_free():
    result = verify_locked_manifest(LOCKED, sidecar_path=LOCKED_SIDEcar)
    assert result["manifest_sha256"] == LOCKED_MANIFEST_SHA256
    assert result["case_count"] == 473
    assert result["distinct_source_count"] == 473
    assert result["task_distribution"] == {"binary_event": 139, "count": 14, "general": 313, "temporal": 7}
    assert result["gold_values_read"] is False
    assert result["gold_alias_values_read"] is False
    assert result["rights_acl_metadata_complete"] is False
    assert result["rights_incomplete_case_count"] == 3


def test_locked_manifest_drift_is_rejected(tmp_path):
    changed = tmp_path / "locked_test_manifest.json"
    changed.write_bytes(LOCKED.read_bytes() + b"\n")
    sidecar = Path(f"{changed}.sha256")
    sidecar.write_text(f"{hashlib.sha256(changed.read_bytes()).hexdigest()}  {changed.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="committed M14-V baseline"):
        verify_locked_manifest(changed, sidecar_path=sidecar)


def test_protocol_is_outcome_independent_and_deterministic():
    manifest = json.loads(LOCKED.read_text(encoding="utf-8"))
    first = build_evaluation_protocol(manifest)
    second = build_evaluation_protocol(manifest)
    assert first == second
    assert first["population_a"]["case_count"] == 473
    assert first["population_b"]["case_count"] == 146
    assert first["population_b"]["task_distribution"] == {"binary_event": 139, "temporal": 7}
    assert first["staged_plan"]["cases"] == 190
    assert first["staged_plan"]["task_distribution"] == {"binary_event": 139, "count": 14, "general": 30, "temporal": 7}
    assert first["staged_plan"]["model_calls_total"] == 350
    assert first["staged_plan"]["question_only_calls"] == 0
    assert first["ceilings"]["direct_qwen_calls"] == 0


def test_fake_timing_has_all_stages_and_separate_direct_accounting():
    trace = run_fake_timing({"audio_preparation": 0.001, "guided_dispatch": 0.001})
    assert [event["stage"] for event in trace["events"]] == list(REQUIRED_STAGES)
    assert trace["model_calls"] == {"minicpm": 1, "guided_qwen": 1, "direct_qwen": 0}
    assert validate_timing_trace(trace, expected_model_calls={"minicpm": 1, "guided_qwen": 1, "direct_qwen": 0})["valid"]


def test_timing_rejects_hidden_direct_qwen_call():
    trace = run_fake_timing()
    trace["events"][5]["model_call_delta"]["direct_qwen"] = 1
    trace["model_calls"]["direct_qwen"] = 1
    with pytest.raises(ValueError, match="direct Qwen"):
        validate_timing_trace(trace)
