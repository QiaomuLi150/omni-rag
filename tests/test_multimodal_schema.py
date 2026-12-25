from __future__ import annotations

import pytest
from src.multimodal_schema import ModalityType, MultimodalUnit


def test_multimodal_unit_creation_and_defaults():
    unit = MultimodalUnit(
        item_id="chunk_001",
        source_id="doc_a",
        source_name="doc_a.txt",
        modality=ModalityType.TEXT_CHUNK,
        text="Hello multimodal world",
    )
    assert unit.item_id == "chunk_001"
    assert unit.source_name == "doc_a.txt"
    assert unit.modality == ModalityType.TEXT_CHUNK
    assert unit.searchable_text == "Hello multimodal world"
    payload = unit.to_payload()
    assert payload["item_id"] == "chunk_001"
    assert payload["modality"] == "TEXT_CHUNK"
    assert payload["text"] == "Hello multimodal world"


def test_multimodal_unit_media_references():
    unit = MultimodalUnit(
        item_id="video_seg_01",
        source_id="video_01",
        source_name="meeting.mp4",
        modality=ModalityType.VIDEO_SEGMENT,
        start_timestamp=10.0,
        end_timestamp=15.0,
        frame_paths=["data/frames/f0.jpg", "data/frames/f1.jpg"],
        asr_transcript="Let us discuss architecture.",
    )
    assert unit.start_timestamp == 10.0
    assert unit.end_timestamp == 15.0
    assert len(unit.frame_paths) == 2
    assert "Let us discuss architecture." in unit.searchable_text
    assert unit.searchable_text == "ASR: Let us discuss architecture."
    payload = unit.to_payload()
    assert payload["start_timestamp"] == 10.0
    assert payload["frame_paths"] == ["data/frames/f0.jpg", "data/frames/f1.jpg"]


def test_modality_enum_values():
    assert ModalityType.TEXT_CHUNK.value == "TEXT_CHUNK"
    assert ModalityType.IMAGE.value == "IMAGE"
    assert ModalityType.PDF_PAGE.value == "PDF_PAGE"
    assert ModalityType.VIDEO_SEGMENT.value == "VIDEO_SEGMENT"
    assert ModalityType.AUDIO_SEGMENT.value == "AUDIO_SEGMENT"
