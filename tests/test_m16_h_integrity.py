"""Offline M16-H integrity and native AV-path regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.schemas import AgentOutcome, StopReason
from src.gateway.production_controller import (
    ProductionMultimodalController,
    PrimaryFailureReason,
    ProductionRoute,
    RequestTelemetry,
    StageTimings,
    _private_reader_record_target,
)
from src.gateway.temporal_video_handoff import TemporalVideoHandoff


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))


def test_repeated_request_ids_get_distinct_private_record_paths(tmp_path):
    first = _private_reader_record_target(tmp_path, "m16g/baseline/8", "first")
    first.write_text("first", encoding="utf-8")
    second = _private_reader_record_target(tmp_path, "m16g/baseline/8", "second")
    assert first.name == "m16g_baseline_8.json"
    assert second != first
    assert second.name.startswith("m16g_baseline_8__collision_second")


def test_paired_harness_request_ids_are_case_indexed_on_recovery(tmp_path):
    from research.experiments.m16g_run_paired_videoqa import _one_arm

    row = {"qid": "8", "video_id": "video-8"}
    arm_path = tmp_path / "arm.json"
    arm_path.write_text('{"state": "started"}\n', encoding="utf-8")
    recovered = _one_arm("http://127.0.0.1:1", row, "baseline", arm_path, 0.1, 17)
    assert recovered["state"] == "unresolved"
    assert recovered["request_id"] == "m16g_baseline_case_017"


def test_temporal_handoff_and_dispatch_counts_survive_abstention():
    telemetry = RequestTelemetry(
        request_id="m16h-test",
        timestamp="now",
        route_selected="MINICPM_AV",
        routing_reason="test",
        input_modality="VIDEO",
        query_length=1,
        retrieval_channels=[],
        temporal_video_handoff={"enabled": True, "status": "REFUSED", "reason": "test"},
        joint_av_delivery={"enabled": False, "status": "DISABLED"},
        reader_physical_dispatch_count=1,
        reader_provider_call_count=1,
        inference_dispatches={"physical_dispatch_count": 1},
    )
    response = ProductionMultimodalController._build_abstention_response(
        ProductionMultimodalController.__new__(ProductionMultimodalController),
        "m16h-test",
        "question",
        "unsupported",
        StopReason.ABSTENTION_REQUESTED,
        AgentOutcome.ABSTAINED_NO_EVIDENCE,
        PrimaryFailureReason.UNSUPPORTED_ANSWER,
        telemetry,
        StageTimings(),
        0.0,
    )
    metrics = response.metrics
    assert metrics["temporal_video_handoff"]["status"] == "REFUSED"
    assert metrics["reader_physical_dispatch_count"] == 1
    assert metrics["reader_provider_call_count"] == 1


class _JointFake:
    def __init__(self):
        self.joint_calls = []
        self.video_calls = []

    def generate_joint_video(self, prompt, **kwargs):
        self.joint_calls.append({"prompt": prompt, **kwargs})
        return {
            "text": "The sound and image agree [video_seg_1]",
            "frames_sampled": 2,
            "video_seconds": 2.0,
            "audio_seconds": 2.0,
            "joint_av_delivery": {
                "status": "VERIFIED_INPUT",
                "steps": 2,
                "frames": 2,
                "audio_parts": 2,
                "timestamp_mapping": [
                    {"step_index": 0, "source_frame_timestamp_s": 0.5, "audio_start_s": 0.0, "audio_end_s": 1.0},
                    {"step_index": 1, "source_frame_timestamp_s": 1.5, "audio_start_s": 1.0, "audio_end_s": 2.0},
                ],
            },
        }

    def generate_video(self, *args, **kwargs):
        self.video_calls.append((args, kwargs))
        raise AssertionError("explicit joint AV must not silently use the frame-only endpoint")


def _video_evidence(path: Path):
    from src.agent.schemas import SearchEvidence

    return SearchEvidence(
        evidence_id="video_seg_1",
        candidate_id="video_seg_1",
        source_id="video-1",
        source_name="video-1",
        modality="VIDEO_SEGMENT",
        text="selected visual evidence",
        start_timestamp=0.0,
        end_timestamp=2.0,
        citation_token="[video_seg_1]",
        metadata={"video_path": str(path), "parent_id": "video-1"},
    )


def test_native_joint_av_is_explicit_and_default_off(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"placeholder")
    fake = _JointFake()
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.minicpm = fake
    controller.max_sampled_video_frames = 2
    controller.max_model_calls = 4
    controller.max_generation_tokens = 128
    monkeypatch.setenv("MMR_NATIVE_JOINT_AV", "1")
    answer, meta = controller._generate_answer(
        "What happened?", ProductionRoute.MINICPM_AV, [_video_evidence(source)], 30.0
    )
    assert answer.startswith("The sound and image")
    assert len(fake.joint_calls) == 1
    assert not fake.video_calls
    assert meta["joint_av_delivery"]["status"] == "VERIFIED_INPUT"


def test_explicit_joint_av_without_joint_client_fails_closed(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"placeholder")
    class VideoOnly:
        def generate_video(self, *args, **kwargs):
            raise AssertionError("must not fall back")

    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.minicpm = VideoOnly()
    controller.max_sampled_video_frames = 2
    controller.max_model_calls = 4
    controller.max_generation_tokens = 128
    monkeypatch.setenv("MMR_NATIVE_JOINT_AV", "1")
    with pytest.raises(Exception, match="joint audio-visual client path"):
        controller._generate_answer(
            "What happened?", ProductionRoute.MINICPM_AV, [_video_evidence(source)], 30.0
        )


def test_existing_video_endpoint_is_not_a_joint_contract():
    from src.lectures.avsync import server_contract

    contract = server_contract(Path("deploy/minicpmo45/server.py"))
    assert "image_url" in contract["part_types"]
    assert "audio_url" in contract["part_types"]
    assert "video_url" not in contract["part_types"]
    assert contract["omni_mode_forwarded"] is False
