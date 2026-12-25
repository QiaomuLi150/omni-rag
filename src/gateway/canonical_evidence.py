"""Canonical evidence identity and provenance for the production gateway.

P30B requires one persistent candidate identity to survive retrieval, fusion,
reranking, evidence packaging, generation, and citation verification.  This
module is intentionally small: it adapts the repository's existing candidate
dictionaries and ``SearchEvidence`` objects without introducing a second
retrieval model or a learned routing policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def canonical_candidate_id(candidate: Dict[str, Any]) -> str:
    """Return the persistent candidate identity or fail closed.

    ``item_id`` is the stable identity used by the Qdrant production payloads;
    media indexes use ``candidate_id``/``id``.  Evidence and citation IDs are
    never synthesized here from rank, source, or page number.
    """

    for key in ("candidate_id", "item_id", "id"):
        value = candidate.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise ValueError("candidate is missing a persistent canonical identity")


@dataclass
class CanonicalEvidence:
    """One evidence candidate with stable identity and stage provenance."""

    candidate_id: str
    source_document_id: Optional[str]
    page_number: Optional[int]
    modality: str
    text: Optional[str] = None
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    video_path: Optional[str] = None
    frame_references: List[str] = field(default_factory=list)
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    reranker_score: Optional[float] = None
    first_stage_rank: int = 0
    first_stage_ranks: Dict[str, int] = field(default_factory=dict)
    first_stage_scores: Dict[str, float] = field(default_factory=dict)
    retrieval_tracks: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.candidate_id = str(self.candidate_id).strip()
        if not self.candidate_id:
            raise ValueError("CanonicalEvidence requires a non-empty candidate_id")
        self.modality = str(self.modality or "TEXT").upper()

    @property
    def citation_token(self) -> str:
        """Deterministic token the reasoner is allowed to emit."""

        return f"[{self.candidate_id}]"

    @classmethod
    def from_candidate(cls, candidate: Dict[str, Any], fallback_rank: int = 0) -> "CanonicalEvidence":
        cid = canonical_candidate_id(candidate)
        metadata = dict(candidate.get("metadata") or {})
        page = candidate.get("page", candidate.get("page_number", metadata.get("page_number")))
        start_ms = candidate.get("start_ms")
        end_ms = candidate.get("end_ms")
        if start_ms is None and candidate.get("start_timestamp") is not None:
            start_ms = int(float(candidate["start_timestamp"]) * 1000)
        if end_ms is None and candidate.get("end_timestamp") is not None:
            end_ms = int(float(candidate["end_timestamp"]) * 1000)

        first_stage_ranks = dict(candidate.get("first_stage_ranks") or {})
        first_stage_scores = dict(candidate.get("first_stage_scores") or {})
        tracks = list(candidate.get("retrieval_tracks") or [])
        if not tracks and candidate.get("channel"):
            tracks = [str(candidate["channel"])]
        modality_value = str(candidate.get("modality") or metadata.get("modality") or "TEXT").upper()
        asset_path = candidate.get("asset_path")

        return cls(
            candidate_id=cid,
            source_document_id=(candidate.get("source_id") or candidate.get("source_document_id") or candidate.get("asset_id")),
            page_number=int(page) if page is not None and str(page).strip() else None,
            modality=modality_value,
            text=(candidate.get("content") or candidate.get("text") or candidate.get("content_text") or candidate.get("ocr_text") or candidate.get("asr_transcript")),
            image_path=candidate.get("image_path") or metadata.get("image_path"),
            audio_path=candidate.get("audio_path") or (asset_path if modality_value == "AUDIO" else None) or metadata.get("audio_path"),
            video_path=candidate.get("video_path") or (asset_path if modality_value in {"VIDEO", "VIDEO_SEGMENT"} else None) or metadata.get("video_path"),
            frame_references=list(candidate.get("frame_paths") or candidate.get("frame_references") or metadata.get("frame_paths") or []),
            start_ms=int(start_ms) if start_ms is not None else None,
            end_ms=int(end_ms) if end_ms is not None else None,
            dense_score=_optional_float(candidate.get("dense_score")),
            sparse_score=_optional_float(candidate.get("sparse_score")),
            rrf_score=_optional_float(candidate.get("rrf_score")),
            reranker_score=_optional_float(candidate.get("rerank_score", candidate.get("reranker_score"))),
            first_stage_rank=int(candidate.get("first_stage_rank", candidate.get("rrf_rank", fallback_rank)) or 0),
            first_stage_ranks={str(k): int(v) for k, v in first_stage_ranks.items()},
            first_stage_scores={str(k): float(v) for k, v in first_stage_scores.items()},
            retrieval_tracks=tracks,
            metadata=metadata,
        )

    def to_prompt_block(self) -> str:
        """Serialize evidence for a reasoner without losing its identity."""

        display = self.source_document_id or self.candidate_id
        lines = [
            "<EVIDENCE>",
            f"citation_id: {self.citation_token}",
            f"candidate_id: {self.candidate_id}",
            f"document: {display}",
            f"page: {self.page_number if self.page_number is not None else 'n/a'}",
            f"modality: {self.modality}",
        ]
        if self.start_ms is not None or self.end_ms is not None:
            start = f"{self.start_ms / 1000.0:.3f}s" if self.start_ms is not None else "n/a"
            end = f"{self.end_ms / 1000.0:.3f}s" if self.end_ms is not None else "n/a"
            lines.append(f"time: {start}–{end}")
        lines.extend(["", "content:", (self.text or "").strip(), "</EVIDENCE>"])
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_document_id": self.source_document_id,
            "page_number": self.page_number,
            "modality": self.modality,
            "text": self.text,
            "image_path": self.image_path,
            "audio_path": self.audio_path,
            "video_path": self.video_path,
            "frame_references": list(self.frame_references),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
            "reranker_score": self.reranker_score,
            "first_stage_rank": self.first_stage_rank,
            "first_stage_ranks": dict(self.first_stage_ranks),
            "first_stage_scores": dict(self.first_stage_scores),
            "retrieval_tracks": list(self.retrieval_tracks),
            "citation_token": self.citation_token,
            "metadata": dict(self.metadata),
        }


def _optional_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None
