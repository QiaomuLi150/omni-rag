from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class ModalityType(str, Enum):
    TEXT_CHUNK = "TEXT_CHUNK"
    IMAGE = "IMAGE"
    PDF_PAGE = "PDF_PAGE"
    AUDIO_SEGMENT = "AUDIO_SEGMENT"
    VIDEO_SEGMENT = "VIDEO_SEGMENT"


@dataclass
class MultimodalUnit:
    item_id: str
    source_id: str
    source_name: str
    modality: ModalityType
    parent_id: Optional[str] = None
    page_number: Optional[int] = None
    start_timestamp: Optional[float] = None  # in seconds
    end_timestamp: Optional[float] = None    # in seconds
    text: str = ""
    asr_transcript: Optional[str] = None
    ocr_text: Optional[str] = None
    media_path: Optional[str] = None
    image_path: Optional[str] = None
    frame_paths: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    legacy_visual_vector: Optional[List[float]] = None
    index_version: str = "v0001"
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B"
    embedding_revision: str = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
    preprocessing_version: str = "p2_multimodal_v1"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["modality"] = self.modality.value
        return d

    def to_payload(self) -> Dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MultimodalUnit:
        data_copy = dict(data)
        if "modality" in data_copy and isinstance(data_copy["modality"], str):
            data_copy["modality"] = ModalityType(data_copy["modality"])
        return cls(**data_copy)

    @property
    def searchable_text(self) -> str:
        """Combine all textual evidence for BM25 / dense text search."""
        parts = []
        if self.text and self.text.strip():
            parts.append(self.text.strip())
        if self.asr_transcript and self.asr_transcript.strip():
            parts.append(f"ASR: {self.asr_transcript.strip()}")
        if self.ocr_text and self.ocr_text.strip():
            parts.append(f"OCR: {self.ocr_text.strip()}")
        return "\n".join(parts)
