"""CPU-only M15-C corpus, isolation and opt-in-plan contracts."""

from __future__ import annotations

import json
from pathlib import Path

from research.experiments import omni_m15_c as m15c
from src.gateway.multimodal_plan import linked_source_for, prioritize_required_modalities
from src.gateway.production_controller import ProductionMultimodalController


def test_m15c_audit_freezes_authenticated_corpus_without_gold_text(tmp_path: Path):
    result = m15c.audit(tmp_path)
    assert result["preflight"]["source_rights_acl"] == "PASS"
    assert result["preflight"]["exclusion_policy"]["windows_clear"] is True
    assert len(result["frozen"]["cross_modal_diagnostic_cases"]) == 6
    raw = (tmp_path / "frozen_evaluation_manifest.json").read_text(encoding="utf-8")
    assert "reference_answer" not in raw
    assert "gold_alias" not in raw
    assert "gold_isolation" in raw


def test_m15c_lecture_questions_are_not_answer_eligible():
    rows = m15c._lecture_questions()
    assert {row["case_id"] for row in rows} == set(m15c.CROSS_MODAL_IDS)
    assert all(not row["answer_grade_eligibility"] for row in rows)
    assert all(row["answer_grade_status"] == "UNVERIFIED_NO_COMPLETED_HUMAN_GRADE" for row in rows)
    assert all(row["modality_necessity_status"].startswith("UNVERIFIED") for row in rows)


def test_m15c_plan_is_bounded_and_rejects_gold_injection():
    plan = {
        "requested_modalities": ["text", "video"],
        "retrieval_channels": ["video"],
        "scopes": {"video": "msrvtt_dev"},
        "per_channel_k": 5,
        "max_candidates": 8,
        "reader_evidence_budget": 2,
    }
    normalized, error = ProductionMultimodalController._normalize_multimodal_plan(plan)
    assert error is None and normalized is not None
    bad = dict(plan, source_filters={"qrels": ["not-runtime"]})
    _, bad_error = ProductionMultimodalController._normalize_multimodal_plan(bad)
    assert bad_error == "M15B_EVALUATION_DATA_IN_REQUEST"


def test_m15c_required_modality_selection_preserves_complementary_evidence():
    candidates = [
        {"candidate_id": "text-1", "source_id": "src-1", "channel": "text", "modality": "TEXT"},
        {"candidate_id": "video-1", "source_id": "src-1", "channel": "video", "modality": "VIDEO", "video_path": "clip.mp4"},
        {"candidate_id": "text-2", "source_id": "src-2", "channel": "text", "modality": "TEXT"},
    ]
    assert linked_source_for(candidates, ["text", "video"]) == "src-1"
    selected = prioritize_required_modalities(candidates, ["text", "video"], 2)
    assert {row["candidate_id"] for row in selected} == {"text-1", "video-1"}


def test_m15c_live_caps_are_exact_prompt_caps():
    assert m15c.LIVE_CAPS == {
        "gateway_requests": 32,
        "reader_native_asr": 80,
        "embedding": 120,
        "reranker": 80,
        "clap": 40,
        "qdrant_reads": 200,
        "qdrant_writes": 0,
        "grader": 0,
        "retries": 0,
        "concurrency": 1,
        "deadline_seconds": 60,
    }
