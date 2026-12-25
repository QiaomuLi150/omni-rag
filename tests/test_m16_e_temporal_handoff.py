"""M16-E deterministic temporal evidence handoff tests.

These tests create local media and use a fake MiniCPM client.  They do not
contact Qdrant or any model service.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.agent.schemas import SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.gateway.request_media import MediaSettings
from src.gateway.temporal_video_handoff import (
    TemporalHandoffError,
    build_temporal_handoff,
    normalize_intervals,
    prepare_temporal_handoff_from_evidence,
)


def _video(path: Path, *, frames: int = 24, fps: float = 6.0) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48)
    )
    assert writer.isOpened()
    for index in range(frames):
        frame = (index * 9 % 255, index * 17 % 255, index * 31 % 255)
        image = np.full((48, 64, 3), frame, dtype="uint8")
        writer.write(image)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def _evidence(video: Path, start: float = 0.5, end: float = 1.5, parent: str = "nextgqa-video") -> SearchEvidence:
    return SearchEvidence(
        evidence_id="video_seg_1",
        candidate_id="video_seg_1",
        source_id=parent,
        source_name=parent,
        modality="VIDEO_SEGMENT",
        text="selected visual evidence",
        start_timestamp=start,
        end_timestamp=end,
        citation_token="[video_seg_1]",
        metadata={"video_path": str(video), "parent_id": parent},
    )


def test_temporal_handoff_delivers_only_selected_frames_and_maps_source_time(tmp_path):
    source = _video(tmp_path / "source.mp4")
    handoff = build_temporal_handoff(
        str(source),
        [(0.5, 1.5), (2.5, 3.0)],
        workdir=tmp_path / "handoffs",
        allowed_roots=[tmp_path],
        max_frames=6,
        max_intervals=4,
        max_total_s=10,
        source_id="video-1",
    )

    assert handoff.source_path == str(source.resolve())
    assert handoff.clip_path != handoff.source_path
    assert Path(handoff.clip_path).is_file()
    assert len(handoff.frame_times_s) == 6
    assert all(0.5 <= t <= 1.5 or 2.5 <= t <= 3.0 for t in handoff.frame_times_s)
    assert handoff.intervals == ((0.5, 1.5), (2.5, 3.0))
    assert handoff.to_dict()["delivered_frame_count"] == 6
    assert len(handoff.to_dict()["timestamp_mapping"]) == 6

    clip = cv2.VideoCapture(handoff.clip_path)
    try:
        assert int(clip.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    finally:
        clip.release()


def test_temporal_handoff_rejects_unauthorized_and_corrupt_sources(tmp_path):
    outside = _video(tmp_path / "outside.mp4")
    with pytest.raises(TemporalHandoffError, match="outside"):
        build_temporal_handoff(
            str(outside), [(0.1, 0.4)], workdir=tmp_path / "h", allowed_roots=[tmp_path / "other"]
        )

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    with pytest.raises(TemporalHandoffError, match="decode|frame rate"):
        build_temporal_handoff(
            str(corrupt), [(0.1, 0.4)], workdir=tmp_path / "h2", allowed_roots=[tmp_path]
        )


def test_interval_validation_is_strict_and_preserves_multiple_windows():
    assert normalize_intervals(
        [(1.0, 2.0), (3.0, 3.5)], duration_s=5.0, max_intervals=4, max_total_s=10
    ) == ((1.0, 2.0), (3.0, 3.5))
    with pytest.raises(TemporalHandoffError, match="outside"):
        normalize_intervals([(4.9, 5.2)], duration_s=5.0)
    with pytest.raises(TemporalHandoffError, match="interval limit"):
        normalize_intervals([(0, 0.5), (1, 1.5), (2, 2.5)], duration_s=5, max_intervals=2)


def test_evidence_handoff_rejects_multiple_parent_sources(tmp_path):
    first = _video(tmp_path / "first.mp4")
    second = _video(tmp_path / "second.mp4")
    with pytest.raises(TemporalHandoffError, match="multiple source paths"):
        prepare_temporal_handoff_from_evidence(
            [_evidence(first), _evidence(second, 1.0, 1.5)],
            input_video=None,
            workdir=tmp_path / "handoffs",
            allowed_roots=[tmp_path],
        )


class _FakeMiniCPM:
    def __init__(self):
        self.video_calls = []

    def generate_video(self, prompt, video_path=None, **kwargs):
        self.video_calls.append({"prompt": prompt, "video_path": video_path, "kwargs": kwargs})
        return {"text": "The selected action is visible [video_seg_1]"}

    def generate_text(self, *args, **kwargs):
        raise AssertionError("temporal video handoff should not fall back to text")


def _controller(tmp_path: Path, minicpm: _FakeMiniCPM) -> ProductionMultimodalController:
    controller = ProductionMultimodalController(minicpm_client=minicpm)
    controller.media_settings = MediaSettings(roots=[tmp_path.resolve()], max_bytes={})
    controller.max_sampled_video_frames = 6
    return controller


def test_normal_minicpm_route_is_unchanged_when_temporal_handoff_is_off(tmp_path, monkeypatch):
    source = _video(tmp_path / "source.mp4")
    client = _FakeMiniCPM()
    controller = _controller(tmp_path, client)
    monkeypatch.delenv("MMR_TEMPORAL_VIDEO_HANDOFF", raising=False)
    answer, meta = controller._generate_answer(
        "What happens?",
        ProductionRoute.MINICPM_AV,
        [_evidence(source)],
        deadline_sec=30,
    )
    assert answer.startswith("The selected action")
    assert client.video_calls[0]["video_path"] == str(source)
    assert meta["temporal_video_handoff"]["status"] == "DISABLED"


def test_opt_in_minicpm_route_sends_the_bounded_clip_once(tmp_path, monkeypatch):
    source = _video(tmp_path / "source.mp4")
    client = _FakeMiniCPM()
    controller = _controller(tmp_path, client)
    monkeypatch.setenv("MMR_TEMPORAL_VIDEO_HANDOFF", "1")
    monkeypatch.setenv("MMR_TEMPORAL_HANDOFF_DIR", str(tmp_path / "handoffs"))
    answer, meta = controller._generate_answer(
        "What happens?",
        ProductionRoute.MINICPM_AV,
        [_evidence(source)],
        deadline_sec=30,
    )
    delivered = Path(client.video_calls[0]["video_path"])
    assert answer.startswith("The selected action")
    assert delivered.is_file()
    assert delivered != source
    assert meta["temporal_video_handoff"]["status"] == "APPLIED"
    assert meta["temporal_video_handoff"]["delivered_frame_count"] == 6
    assert len(client.video_calls) == 1
    assert "bounded temporal excerpt" in client.video_calls[0]["prompt"]
