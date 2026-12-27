"""
src/gateway/production_controller.py

Milestone P24: Unified Production Multimodal Search Controller.
Integrates:
- Request capability check & deterministic L0 hard policy rules
- Route selection: QWEN_TEXT, QWEN_IMAGE, ASR_QWEN, MINICPM_AUDIO, MINICPM_AV, MULTIMODAL_TEMPORAL, ABSTAIN
- Selected channel retrieval & Reciprocal Rank Fusion (RRF k=60)
- Cross-encoder reranking (:8002) with graceful fallback to retrieval ranking
- Structured evidence assembly bounded by configurable ceilings
- Dual-model reasoning dispatch: Qwen3.8-27B (text) vs MiniCPM-o 4.5 (:8004)
- Strict grounding & citation verification
- Request lifecycle tracking & comprehensive telemetry (stage latencies, tokens, GPU compute)
- Standardized failure taxonomy (single primary failure reason)
"""

from __future__ import annotations

import base64
import hmac
import io
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
import urllib.error
import urllib.request
from array import array
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace as dataclass_replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.agent.schemas import (
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    EvidenceCitation,
    FailureType,
    SearchEvidence,
    StopReason,
)
from src.gateway.base import GatewayError, ModelUnavailableError, MultimodalInputItem, SecurityValidationError
from src.gateway.canonical_evidence import CanonicalEvidence, canonical_candidate_id
from src.gateway.prompt_boundary import for_prompt
from src.gateway.native_delivery import (
    NativeDelivery, excerpt_note, is_transcript, arrange_pictured, arrange_spoken, as_delivered, candidate_milliseconds, held_ms, overlap_ms, passage_without_its_sound, plan_native_delivery, without_excerpt, without_unseen,
)
from src.prototype.av_transcripts import TRANSCRIPT_KIND
from src.gateway.speech_evidence import NO_SPEECH, speech_evidence
from src.gateway.multimodal_plan import (
    PLAN_CHANNELS,
    PLAN_MODALITIES,
    candidate_modalities,
    linked_source_for,
    prioritize_required_modalities,
)
from src.gateway.model_gateway import ModelGateway
from src.gateway.dispatch_fence import DispatchFenceError, DispatchLedger
from src.gateway.provider_attempt_receipts import ProviderAttemptReceiptHook, ReceiptError
from src.gateway.reader_accounting import apply_failure_observation
from src.gateway.reader_delivery import ATTACHED_IMAGE_NOTE, ReaderDelivery, needs_handoff, plan_reader_delivery, shortened_rows
from src.gateway.native_audio import NativeAudioRetriever, NativeAudioUnavailable
from src.minicpmo_client import (
    MiniCPMOClient,
    parse_endpoints,
    MiniCPMOError,
    MiniCPMOTimeoutError,
)
from src.search.engine import PersistentSearchEngine
from src.search.bm25 import BM25Model
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError, registry_file
from src.search.retrieval_errors import RetrievalUnavailableError
from src.search.runtime_paths import indices_dir as runtime_indices_dir
from src.omni.execution import ExecutionStopped
from src.gateway.evidence_selectors import (
    select_evidence,
    select_cross_source,
    select_source_aware,
    evaluate_adaptive_evidence_budget,
    evaluate_audio_evidence_budget,
    _word_tokens,
    _jaccard_similarity,
)
from src.gateway.m27_text_evidence import (
    build_text_selection_pool,
    text_evidence_recovery_enabled,
)
from src.gateway.hierarchical_router import (
    HierarchicalRouter,
    L0DeterministicRouter,
    ProductionRoute as HierarchicalRoute,
    RoutingTier,
    L0Class,
    RoutingDecision,
)
from src.gateway.context_budget import TokenAwareEvidencePackager
from src.gateway.citation_handles import CitationHandles, dispatching
from src.gateway import answer_prompts
from src.gateway.answer_canonicalizer import canonicalize_answer
from src.gateway.calculation import apply_calculations, validate_grounded_difference
from src.gateway.claim_check import check_numbers
from src.gateway.typed_answer_contract import (
    ANSWERED as TYPED_ANSWERED,
    CONTRACT_ANSWER_CITATIONS,
    TypedContractError,
    attach_authorized_citations,
    canonical_answer_for_release,
    parse as parse_typed_answer,
    response_format as typed_response_format,
    schema_digest as typed_schema_digest,
)
from src.gateway.evidence_handles import (
    EvidenceHandleError,
    build_evidence_handle_registry,
    render_evidence_with_handles,
    resolve_evidence_handles,
)
from src.gateway.query_language import QueryTranslator
from src.gateway.citations import (
    bracket_terminal_known_citation,
    declines_to_answer,
    parse_citations,
    strip_citations,
)
from src.gateway.request_media import (
    MEDIA_TOO_LONG,
    AttachmentError,
    MediaSettings,
    RequestMedia,
    media_candidate,
    media_duration_seconds,
    speech_dominates,
    transcript_candidates,
    wants_transcription,
)
from src.gateway.temporal_video_handoff import (
    TemporalHandoffError,
    video_duration,
    TemporalVideoHandoff,
    prepare_temporal_handoff_from_evidence,
)

logger = logging.getLogger("production_controller")

# Paths are server-side references, not ordinary source metadata. Keeping a
# rejected path in metadata lets later canonicalization undo the media-root
# decision, so these keys must only be represented by checked candidate fields.
_MEDIA_PATH_METADATA_KEYS = frozenset({
    "image_path", "audio_path", "video_path", "frame_paths",
    "frame_references", "asset_path", "media_path",
})
_NAMED_BY_FILE = ("AUDIO", "VIDEO", "VIDEO_SEGMENT", "AUDIO_VIDEO_SEGMENT")
_SINGLE_MEDIA_KEYS = ("image_path", "audio_path", "video_path", "media_path", "asset_path")
_FRAME_KEYS = ("frame_paths", "frame_references")
_TEXT_KEYS = ("content", "text", "ocr_text", "asr_transcript")

# The attachments of the request being served.  Each was checked when it was
# loaded; an upload lives in a temporary folder that no corpus root covers.
_ACTIVE_REQUEST_MEDIA: ContextVar[Optional[RequestMedia]] = ContextVar("mmr_active_request_media", default=None)


def _is_request_attachment(real: Path) -> bool:
    """True when ``real`` (resolved) is a file attached to the current request."""
    media = _ACTIVE_REQUEST_MEDIA.get()
    return media is not None and any(
        item.path is not None and Path(item.path).resolve() == real for item in media.items.values()
    )


def _media_problem(state: Any) -> bool:
    """True when a media status says the file was refused or could not be found."""
    return isinstance(state, dict) and (state.get("authorization") == "DENIED" or state.get("availability") == "MISSING")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "p22_cache"
INDICES_DIR = ROOT / "data" / "indices"

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def release_public_answer(
    answer_with_citations: str,
    typed_contract: Mapping[str, Any],
    canonical_answer: Any,
) -> str:
    """Release typed value and structured citations as separate fields."""
    if (
        typed_contract.get("enabled") is True
        and typed_contract.get("status") == TYPED_ANSWERED
        and isinstance(canonical_answer, str)
    ):
        return canonical_answer
    return answer_with_citations


def _m16o_native_image_cap(max_image_pages: int) -> int:
    """Return the bounded image cap for the opt-in M16-O packager."""
    try:
        requested = int(os.environ.get("MMR_M16O_NATIVE_IMAGE_CAP", "5"))
    except (TypeError, ValueError):
        requested = 5
    return max(1, min(int(max_image_pages), requested))


def _calc_evidence_redundancy(evidence_items: List[SearchEvidence]) -> float:
    if len(evidence_items) <= 1:
        return 0.0
    tokens = [_word_tokens(e.text or "") for e in evidence_items]
    sims = []
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens)):
            sims.append(_jaccard_similarity(tokens[i], tokens[j]))
    return float(math.fsum(sims) / len(sims)) if sims else 0.0


def _private_reader_record_target(directory: Path, request_id: str, instance_id: Optional[str] = None) -> Path:
    """Return a non-overwriting restricted reader-record path.

    The first record keeps the historical request-ID filename so existing
    evaluators can load it.  Repeated caller IDs receive an explicit suffix;
    no prior raw record is replaced.
    """
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", str(request_id))[:120]
    target = Path(directory) / (stem + ".json")
    if target.exists():
        suffix = str(instance_id or uuid.uuid4().hex)[:12]
        target = Path(directory) / (stem + "__collision_" + suffix + ".json")
    return target


def _to_ms(value: Any) -> Optional[int]:
    if value is None:
        return None
    numeric = float(value)
    return int(round(numeric * 1000.0))


COMPARISON_PATTERN = re.compile(
    r"\b(compare|compared|comparing|comparison|versus|vs|between|both|difference|differ|relative|higher|lower|growth|increase|increased|decrease|decreased|more|less|change|changed|and)\b",
    re.IGNORECASE
)

# The reasoner's context (max_model_len in config/model_services.yaml).
REASONER_CONTEXT_TOKENS = int(os.environ.get("MMR_REASONER_CONTEXT_TOKENS", "16384"))
LONG_REPLY_TOKENS = 384  # second try for a grounded reply that stopped at its limit
_CONTEXT_OVERFLOW = re.compile(r"Input length \((\d+)\) exceeds model's maximum context length")
_NO_ROOM_TO_ANSWER = re.compile(r"max_tokens must be at least 1, got 0")

# M15-F keeps retrieval diagnostics and the candidate-depth correction out of
# the normal serving path. The benchmark harness enables these explicitly on
# its isolated app process; production defaults preserve the historical
# response shape and retrieval budget.
M15F_TRACE_ENV = "MMR_RETRIEVAL_TRACE"
M15F_DEPTH_ENV = "MMR_M15F_VISUAL_RETRIEVAL"
M15F_MAX_CANDIDATE_DEPTH = 20
M16P_RETRIEVAL_ENV = "MMR_M16P_MODALITY_AWARE_RETRIEVAL"
M16P_SOURCE_AWARE_SELECTOR_ENV = "MMR_M16P_SOURCE_AWARE_SELECTOR"
M16T_CROSS_SOURCE_SELECTOR_ENV = "MMR_M16T_CROSS_SOURCE_SELECTOR"
M16P_MAX_CHANNEL_K = 20


def visual_candidate_depth(requested_k: int, enabled: bool = False) -> int:
    """Return the bounded visual-page candidate depth for an opt-in run."""
    requested = max(1, int(requested_k))
    if not enabled:
        return requested
    return min(M15F_MAX_CANDIDATE_DEPTH, max(requested, requested * 2))


def _m15f_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes"}


def _m16p_modality_aware_flag() -> bool:
    """Return whether the isolated M16-P retrieval allocation is enabled."""
    return os.environ.get(M16P_RETRIEVAL_ENV, "0").strip().lower() in {"1", "true", "yes", "on"}


def _m16p_source_aware_selector_flag() -> bool:
    """Enable the selector only for an explicit isolated M16 evaluation."""
    requested = os.environ.get(M16P_SOURCE_AWARE_SELECTOR_ENV, "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    isolated = os.environ.get("MMR_M16J_EVAL", "0").strip().lower() in {"1", "true", "yes", "on"}
    return requested and isolated


def _m16t_cross_source_selector_flag() -> bool:
    """Enable the M16-T selector only for an explicit isolated evaluation."""
    requested = os.environ.get(M16T_CROSS_SOURCE_SELECTOR_ENV, "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    isolated = os.environ.get("MMR_M16T_EVAL", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    return requested and isolated


def m16p_retrieval_budget(plan: Mapping[str, Any], channel: str) -> Tuple[int, int, bool]:
    """Return bounded per-channel and fused candidate budgets for M16-P.

    The default path is byte-for-byte budget-equivalent to the existing M15-B
    plan.  The explicit M16-P opt-in gives the visual channel more first-stage
    depth and raises only the pre-selection fusion pool; the reader budget is
    not changed here.
    """
    requested_k = max(1, int(plan.get("per_channel_k", 5)))
    requested_fusion = max(2, int(plan.get("max_candidates", 12)))
    if not _m16p_modality_aware_flag():
        return requested_k, requested_fusion, False
    requested_k = min(M16P_MAX_CHANNEL_K, requested_k)
    requested_fusion = min(40, requested_fusion)
    if channel == "visual":
        target = os.environ.get("MMR_M16P_VISUAL_K", "20")
    else:
        target = os.environ.get("MMR_M16P_TEXT_K", str(requested_k))
    try:
        channel_k = max(requested_k, int(target))
    except (TypeError, ValueError):
        channel_k = requested_k
    channel_k = min(M16P_MAX_CHANNEL_K, channel_k)
    try:
        fusion_target = int(os.environ.get("MMR_M16P_MAX_CANDIDATES", "20"))
    except (TypeError, ValueError):
        fusion_target = 20
    fusion_k = max(requested_fusion, min(40, fusion_target))
    return channel_k, fusion_k, True


def _retrieval_trace_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep stable ranking identities and scores without text, media, or query data."""
    traced: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        item: Dict[str, Any] = {
            "candidate_id": str(row.get("candidate_id") or row.get("id") or ""),
            "source_id": str(row.get("source_id") or ""),
            "page": row.get("page"),
            "rank": int(row.get("first_stage_rank") or index),
        }
        for key in ("score", "rrf_score", "dense_score", "sparse_score"):
            if row.get(key) is not None:
                try:
                    item[key] = round(float(row[key]), 8)
                except (TypeError, ValueError):
                    pass
        for key in ("first_stage_ranks", "first_stage_scores"):
            values = row.get(key)
            if isinstance(values, dict):
                sanitized: Dict[str, Any] = {}
                for channel, value in values.items():
                    try:
                        sanitized[str(channel)] = int(value) if key == "first_stage_ranks" else round(float(value), 8)
                    except (TypeError, ValueError):
                        continue
                if sanitized:
                    item[key] = sanitized
        tracks = row.get("retrieval_tracks") or []
        if tracks:
            item["retrieval_tracks"] = [str(track) for track in tracks]
        traced.append(item)
    return traced


def _pages_of_elements(hits: List[Dict[str, Any]], parent_field: str) -> List[Dict[str, Any]]:
    """Element hits as a ranking of their pages: the best-ranked element of each page stands for it.

    The page itself is loaded later (``_resolve_to_parents``); what matched is
    kept as ``matched_element`` so the answer can point to it.
    """
    seen = set()
    pages = []
    for hit in hits:
        parent = str((hit.get("metadata") or {}).get(parent_field) or "")
        if not parent or parent in seen:
            continue
        seen.add(parent)
        meta = hit.get("metadata") or {}
        pages.append({
            **{k: v for k, v in hit.items() if k not in ("content", "ocr_text", "image_path", "metadata")},
            "id": parent, "candidate_id": parent, "content": "", "ocr_text": "", "image_path": None,
            "metadata": {"parent_id": parent, "matched_element": canonical_candidate_id(hit),
                         "matched_element_type": meta.get("element_type"), "matched_bbox": meta.get("bbox"),
                         "matched_label": meta.get("label")},
        })
    return pages


class _ReplyClipped(ModelUnavailableError):
    """The reasoner cut its reply short because the prompt left no room for it."""


def _clipped_by_context(result: Any, max_tokens: int) -> Optional[int]:
    """Prompt tokens when the reply stopped for lack of context, else None.

    The server accepts a prompt that fits and then stops the reply when the
    context is full (``finish_reason`` "length" with fewer completion tokens
    than asked for), so the closing citation never arrives.
    """
    if getattr(result, "finish_reason", "stop") != "length":
        return None
    prompt, completion = getattr(result, "prompt_tokens", None), getattr(result, "completion_tokens", None)
    if not prompt or completion is None or completion >= max_tokens:
        return None
    return int(prompt) if prompt + max_tokens > REASONER_CONTEXT_TOKENS else None


def _context_overflow_tokens(exc: Exception) -> Optional[int]:
    """The input length the reasoner reported when it refused a too-long request."""
    match = _CONTEXT_OVERFLOW.search(str(exc))
    if match:
        return int(match.group(1))
    # An input that exactly fills the context leaves no room for the answer.
    return REASONER_CONTEXT_TOKENS if _NO_ROOM_TO_ANSWER.search(str(exc)) else None


# =============================================================================
# Enums: Routes, Lifecycle, Failure Taxonomy
# =============================================================================

class ProductionRoute(str, Enum):
    QWEN_TEXT = "QWEN_TEXT"
    QWEN_IMAGE = "QWEN_IMAGE"
    ASR_QWEN = "ASR_QWEN"
    MINICPM_AUDIO = "MINICPM_AUDIO"
    MINICPM_AV = "MINICPM_AV"
    MULTIMODAL_TEMPORAL = "MULTIMODAL_TEMPORAL"
    RETRIEVAL_ONLY = "RETRIEVAL_ONLY"
    ABSTAIN = "ABSTAIN"


class RequestLifecycleState(str, Enum):
    RECEIVED = "RECEIVED"
    VALIDATED = "VALIDATED"
    ROUTED = "ROUTED"
    RETRIEVING = "RETRIEVING"
    RERANKING = "RERANKING"
    ASSEMBLING_EVIDENCE = "ASSEMBLING_EVIDENCE"
    GENERATING = "GENERATING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"
    ABSTAINED = "ABSTAINED"


class PrimaryFailureReason(str, Enum):
    NONE = "NONE"
    INVALID_REQUEST = "INVALID_REQUEST"
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY"
    RETRIEVAL_INSUFFICIENT = "RETRIEVAL_INSUFFICIENT"
    RERANKER_FAILED = "RERANKER_FAILED"
    ASR_FAILED = "ASR_FAILED"
    MEDIA_PROCESSING_FAILED = "MEDIA_PROCESSING_FAILED"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    MODEL_ERROR = "MODEL_ERROR"
    GPU_OOM = "GPU_OOM"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    CITATION_FAILURE = "CITATION_FAILURE"
    UNSUPPORTED_ANSWER = "UNSUPPORTED_ANSWER"
    SAFE_ABSTENTION = "SAFE_ABSTENTION"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# =============================================================================
# Telemetry Data Structures
# =============================================================================

@dataclass
class StageTimings:
    request_total_ms: float = 0.0
    queue_wait_ms: float = 0.0
    preprocess_ms: float = 0.0
    ocr_ms: float = 0.0
    routing_ms: float = 0.0
    asr_ms: float = 0.0
    retrieval_text_ms: float = 0.0
    retrieval_visual_ms: float = 0.0
    retrieval_audio_ms: float = 0.0
    retrieval_total_ms: float = 0.0
    fusion_ms: float = 0.0
    second_stage_retrieval_ms: float = 0.0
    expansion_ms: float = 0.0
    reranking_ms: float = 0.0
    evidence_assembly_ms: float = 0.0
    selection_latency_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    query_translation_ms: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {k: round(v, 2) for k, v in asdict(self).items()}


@dataclass
class TokenUsageTelemetry:
    input_tokens: Optional[int] = 0
    output_tokens: Optional[int] = 0
    total_tokens: Optional[int] = 0
    evidence_tokens: int = 0
    estimated: bool = False
    usage_status: str = 'NOT_DISPATCHED'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MediaComputeTelemetry:
    audio_seconds: float = 0.0
    video_seconds: float = 0.0
    video_frames: int = 0
    images_count: int = 0
    media_decoding_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RequestTelemetry:
    request_id: str
    timestamp: str
    route_selected: str
    routing_reason: str
    input_modality: str
    query_length: int
    retrieval_channels: List[str]
    candidate_count_before_fusion: int = 0
    candidate_count_after_fusion: int = 0
    candidate_count_after_reranking: int = 0
    reasoner_model: str = ""
    reasoner_gpu: str = ""
    gpu_seconds: float = 0.0
    vram_process_mb: int = 0
    fallbacks: List[str] = field(default_factory=list)
    primary_failure_reason: str = PrimaryFailureReason.NONE.value
    final_status: str = "ok"
    timings: StageTimings = field(default_factory=StageTimings)
    tokens: TokenUsageTelemetry = field(default_factory=TokenUsageTelemetry)
    media: MediaComputeTelemetry = field(default_factory=MediaComputeTelemetry)
    lifecycle_states: List[Dict[str, Any]] = field(default_factory=list)
    # P26 Observability additions
    initial_K: int = 20
    final_K: int = 20
    adaptive_k_triggered: bool = False
    adaptive_k_reason: str = "DISABLED"
    anchor_pages: List[int] = field(default_factory=list)
    expanded_pages: List[int] = field(default_factory=list)
    expanded_candidate_count: int = 0
    reranker_candidate_count: int = 0
    final_evidence_pages: List[int] = field(default_factory=list)
    # Items handed to the reasoner, kept when the answer is then withheld.
    evidence_candidate_ids: List[str] = field(default_factory=list)
    expansion_latency_ms: float = 0.0
    second_stage_retrieval_latency_ms: float = 0.0
    # P26-R Observability additions
    evidence_selector: str = "vanilla"
    evidence_selection_diagnostics: Dict[str, Any] = field(default_factory=dict)
    evidence_budget_requested: int = 5
    evidence_budget_used: int = 5
    adaptive_budget_triggered: bool = False
    adaptive_budget_reason: str = "DISABLED"
    distinct_selected_pages: int = 0
    distinct_selected_documents: int = 0
    expanded_neighbors_selected: int = 0
    mean_selected_pairwise_similarity: float = 0.0
    selection_latency_ms: float = 0.0
    rerank_status: str = "UNSET"
    # M15-G6 opt-in optimization telemetry.  The cache is disabled by
    # default and only stores reranker scores/order, never source payloads.
    rerank_cache_status: str = "DISABLED"
    rerank_cache_key_sha256: Optional[str] = None
    # M15-G7 privacy-safe reader dispatch identity. The digest is keyed in
    # the child gateway and is never accompanied by prompt, media, or source
    # text in ordinary telemetry.
    reader_input_fingerprint: Optional[str] = None
    reader_input_fingerprint_status: str = "UNAVAILABLE"
    reader_input_fingerprint_dispatch_count: int = 0
    # M16-H media-delivery and call-accounting fields.  These remain
    # structural: no raw media, prompt, or source text is emitted.
    temporal_video_handoff: Dict[str, Any] = field(default_factory=dict)
    joint_av_delivery: Dict[str, Any] = field(default_factory=dict)
    reader_physical_dispatch_count: int = 0
    reader_provider_call_count: int = 0
    reader_execution: Dict[str, Any] = field(default_factory=dict)
    citation_verifier_status: str = "UNSET"
    # Isolated M16 paired-evaluation evidence replay. This is intentionally
    # empty for ordinary production requests and never authorizes new IDs.
    evidence_replay: Dict[str, Any] = field(default_factory=dict)
    # P30C first-stage observability. These values are audit-only and do not
    # participate in retrieval, fusion, reranking, or evidence selection.
    first_stage_score_summary: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    first_stage_top1_score: Optional[float] = None
    first_stage_top2_score: Optional[float] = None
    first_stage_top1_top2_margin: Optional[float] = None
    stage_ledger: List[Dict[str, Any]] = field(default_factory=list)
    # M15-F opt-in retrieval funnel trace. It is omitted from default response
    # telemetry when empty so ordinary production responses remain unchanged.
    retrieval_trace: Dict[str, Any] = field(default_factory=dict)
    # P30E-R serving-contract observability. Corpus selection is explicit and
    # intentionally independent from modality routing.
    corpus_scope: str = "default"
    corpus_collection: str = ""
    corpus_selection: str = "default_omitted"
    corpus_dense_vector: str = ""
    corpus_bm25_enabled: bool = False
    # P30G generator-input observability. The default preserves the historical
    # E0 path; the bounded packager is opt-in and fail-closed.
    context_budget_mode: str = "E0_CURRENT"
    context_budget_status: str = "NOT_APPLIED"
    context_model_limit: int = 16384
    context_generation_reservation: int = 128
    context_estimated_input_tokens: int = 0
    context_estimated_total_tokens: int = 0
    context_images_constructed: int = 0
    context_images_delivered: int = 0
    context_images_rejected: int = 0
    # Candidate identities corresponding to the image payload actually sent
    # to the generator.  This is audit-only telemetry; it never affects
    # routing, retrieval, selection, or verification.
    context_image_candidate_ids: List[str] = field(default_factory=list)
    context_truncated_candidate_ids: List[str] = field(default_factory=list)
    context_omitted_candidate_ids: List[str] = field(default_factory=list)
    # P30O evaluation-only ChartQA intervention. It is request-scoped and
    # remains disabled unless explicitly enabled for the ChartQA benchmark.
    chartqa_structured_ocr_enabled: bool = False
    chartqa_structured_ocr_status: str = "DISABLED"
    # Which answer prompt was used (grounded, attachment or table) and the
    # arithmetic that was computed for the answer instead of being guessed.
    answer_prompt: str = ""
    typed_contract: Dict[str, Any] = field(default_factory=dict)
    calculations: List[Dict[str, Any]] = field(default_factory=list)
    # Best reranker score among the candidates, when the relevance check ran.
    best_relevance: Optional[float] = None
    # "" (no routing probe), "COMPUTED" or "REUSED" (its ranking served the request).
    route_probe: str = ""
    # How the question was searched: ASKED, SAME_LANGUAGE, TRANSLATED, CACHED or FAILED ("" = not a corpus search).
    query_translation: str = ""
    # Shadow check of the answer's figures against the cited evidence (MMR_CLAIM_CHECK=shadow).
    claim_check: Optional[Dict[str, Any]] = None
    # M15-B opt-in linked cross-modal retrieval. These fields are empty for
    # every historical single-modality request.
    multimodal_plan: Dict[str, Any] = field(default_factory=dict)
    multimodal_channel_stats: Dict[str, Any] = field(default_factory=dict)
    multimodal_required_modalities: List[str] = field(default_factory=list)
    multimodal_delivered_modalities: List[str] = field(default_factory=list)
    # What the reader was given of each modality a plan asked for; the field above records what was selected.
    modality_delivery: Dict[str, Any] = field(default_factory=dict)
    # For a question about spoken words: whether the recording sent for it has speech.
    speech_evidence: Dict[str, Any] = field(default_factory=dict)
    multimodal_linked_source_id: Optional[str] = None
    # M15-G4 application dispatch accounting.  This records authorized
    # logical steps and physical controller dispatch reservations; provider
    # transport attempts remain a separate provider concern.
    inference_dispatches: Dict[str, Any] = field(default_factory=dict)
    # M15-I-C opt-in reader contract observability. Entries contain only
    # structural IDs, lengths, truncation flags, keyed identities and terminal
    # dispatch state; prompt/source/answer contents are never emitted here.
    reader_dispatches: List[Dict[str, Any]] = field(default_factory=list)
    # M15-I-L deterministic, gold-blind representation normalization. Empty
    # unless the explicitly opt-in mechanism ran for this request.
    answer_canonicalization: Dict[str, Any] = field(default_factory=dict)
    # Typed answers release the canonical value separately from authorized
    # citations. Empty for legacy/untyped responses.
    answer_release: Dict[str, Any] = field(default_factory=dict)
    # M16-O opt-in native-evidence packaging diagnostics. Structural only:
    # candidate IDs, counts, lengths and table-presence flags.
    native_evidence_packaging: Dict[str, Any] = field(default_factory=dict)
    evidence_pack_observation: Dict[str, Any] = field(default_factory=dict)
    # Low-cardinality, path-free summary of selected native-media state.
    media_integrity: Dict[str, Any] = field(default_factory=dict)
    # Set only when an image was handed to the vision reader or selected
    # evidence could not be given to the reader.  Candidate IDs and reasons.
    reader_delivery: Dict[str, Any] = field(default_factory=dict)
    # Plain sentences for the caller, e.g. a named corpus the answer does not draw on.
    warnings: List[str] = field(default_factory=list)
    # What the audio and video reader was actually given: which representation, of which file and times.
    media_delivery: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["timings"] = self.timings.to_dict()
        res["tokens"] = self.tokens.to_dict()
        res["media"] = self.media.to_dict()
        if not res.get("media_integrity"):
            res.pop("media_integrity", None)
        if not res.get("retrieval_trace"):
            res.pop("retrieval_trace", None)
        if not res.get("evidence_selection_diagnostics"):
            res.pop("evidence_selection_diagnostics", None)
        if not res.get("reader_dispatches"):
            res.pop("reader_dispatches", None)
        if not res.get("answer_canonicalization"):
            res.pop("answer_canonicalization", None)
        if not res.get("answer_release"):
            res.pop("answer_release", None)
        if not res.get("native_evidence_packaging"):
            res.pop("native_evidence_packaging", None)
        if not res.get("evidence_pack_observation"):
            res.pop("evidence_pack_observation", None)
        if not res.get("reader_delivery"):
            res.pop("reader_delivery", None)
        if not res.get("warnings"):
            res.pop("warnings", None)
        for name in ("media_delivery", "modality_delivery", "speech_evidence"):
            if not res.get(name):
                res.pop(name, None)
        return res


# =============================================================================
# Production Multimodal Controller
# =============================================================================

# Corpora built by ingestion (command line or prototype), and the kind of corpus each plan channel can search.
# Corpora that can hold images beside passages and tables, and how many images are searched for on their own.
_PICTURE_AND_TEXT_CORPORA = frozenset({"visual_document_page", "text_and_visual_documents"})
_IMAGE_POOL = 3
_OWN_CORPUS_ROLES = frozenset({"ingested_corpus", "prototype_ingested_corpus"})
_PLAN_CHANNEL_CORPUS = {"text": "text", "visual": "image", "audio": "audio", "video": "video"}


# The forms in which the content of each modality can reach the reader.  A caption or page text is not the picture.
_CARRIES = {
    "text": {"TEXT", "SPEECH_TEXT"},
    "visual": {"NATIVE_IMAGE"},
    "audio": {"NATIVE_AUDIO", "SPEECH_TEXT"},
    "video": {"NATIVE_VIDEO", "SPEECH_TEXT"},
}


def _modality_delivery(requested: Sequence[str], delivered_items: Sequence[Any]) -> Dict[str, Any]:
    """Which of the requested modalities reached the reader, judged from what was put into its request."""
    given = set()
    for item in delivered_items:
        metadata = item.metadata or {}
        forms = set(str(metadata.get("delivered_as") or "").split("+"))
        channel = metadata.get("m15b_channel")
        if channel in _CARRIES and forms & _CARRIES[channel]:
            given.add(channel)
    missing = sorted(set(requested) - given)
    return {
        "requested": sorted(requested),
        "delivered": sorted(set(requested) & given),
        "missing": missing,
        "status": "PARTIAL" if missing else "COMPLETE",
    }


def _is_own_corpus(registry: Optional[CorpusRegistry], scope: str, channel: str) -> bool:
    """Whether a plan may search ``scope``: one of the operator's own, selectable corpora, of the channel's kind."""
    if registry is None:
        return False
    try:
        spec = registry.resolve(scope)
    except CorpusScopeError:
        return False
    return spec.serving_role in _OWN_CORPUS_ROLES and spec.modality == _PLAN_CHANNEL_CORPUS[channel]


class ProductionMultimodalController:
    """
    Unified Production Controller for Multimodal Search.
    Governs request capability checks, deterministic hard policy rules,
    two-model capability routing, controlled retrieval, cross-encoder reranking,
    grounded generation, citation checks, and comprehensive telemetry.
    """

    def __init__(
        self,
        model_gateway: Optional[ModelGateway] = None,
        minicpm_client: Optional[MiniCPMOClient] = None,
        search_agent: Optional[Any] = None,
        # Bounded expensive operations limits (Section 12)
        max_retrieval_candidates: int = 20,
        max_reranked_candidates: int = 20,
        max_evidence_segments: int = 5,
        max_image_pages: int = 10,
        max_video_duration_sec: float = 300.0,
        max_sampled_video_frames: int = 16,
        max_audio_duration_sec: float = 300.0,
        max_generation_tokens: int = 256,
        max_model_calls: int = 4,
        default_deadline_seconds: float = 60.0,
        enable_adaptive_k: bool = False,
        enable_page_expansion: bool = False,
        adaptive_k_base: int = 20,
        adaptive_k_target: int = 50,
        enable_adaptive_budget: bool = False,
        evidence_selector: str = "vanilla",
        mmr_lambda: float = 0.7,
        redundancy_threshold: float = 0.45,
        max_siblings_per_doc: int = 2,
        routing_mode: str = "R4",
        enable_context_budget: bool = False,
    ):
        # Service addresses come from the same settings the health checks read,
        # so what is reported healthy is what requests are sent to.
        # One or more MiniCPM-o instances (comma-separated); the client spreads
        # requests over them, the router and probes use the first.
        minicpm_urls = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
        self.minicpm_base_url = parse_endpoints(minicpm_urls)[0]
        self.gateway = model_gateway or ModelGateway(
            embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
            reranker_url=os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
            generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
            timeout_sec=default_deadline_seconds,
        )
        self.minicpm = minicpm_client or MiniCPMOClient(base_url=minicpm_urls, timeout=default_deadline_seconds)
        self.search_agent = search_agent
        self.enable_context_budget = bool(enable_context_budget) or os.environ.get("P30G_CONTEXT_BUDGET_ENABLED", "0") == "1"
        self.context_packager = TokenAwareEvidencePackager()
        self._init_caches()
        self._init_media_settings()

        # P30E-R finite corpus contract. Unknown or diagnostic-only scopes are
        # rejected before retrieval; the default scope preserves the existing
        # p11 alias behavior.
        self.corpus_registry = CorpusRegistry.from_default(ROOT)

        # Ceilings
        self.max_retrieval_candidates = max_retrieval_candidates
        self.max_reranked_candidates = max_reranked_candidates
        self.max_evidence_segments = max_evidence_segments
        self.max_image_pages = max_image_pages
        self.max_video_duration_sec = max_video_duration_sec
        self.max_sampled_video_frames = max_sampled_video_frames
        self.max_audio_duration_sec = max_audio_duration_sec
        self.max_generation_tokens = max_generation_tokens
        # M15-I-I uses this evaluation-only opt-in to fence the isolated
        # gateway at two application reader generations per request.  The
        # production default remains the constructor's existing value.
        evaluation_call_cap = os.environ.get("MMR_EVAL_MAX_MODEL_CALLS", "").strip()
        self.max_model_calls = int(evaluation_call_cap) if evaluation_call_cap else max_model_calls
        self.default_deadline_seconds = default_deadline_seconds
        # Longest attached recording or video accepted, in seconds (0 = no limit).
        self.max_attached_seconds = {
            "audio": float(os.environ.get("MMR_MAX_AUDIO_SECONDS", max_audio_duration_sec)),
            "video": float(os.environ.get("MMR_MAX_VIDEO_SECONDS", max_video_duration_sec)),
        }

        # P26 Adaptive & Multi-Page Configuration
        self.enable_adaptive_k = enable_adaptive_k
        self.enable_page_expansion = enable_page_expansion
        self.adaptive_k_base = adaptive_k_base
        self.adaptive_k_target = adaptive_k_target

        # P26-R Evidence Packaging & Diversity Configuration
        self.enable_adaptive_budget = enable_adaptive_budget
        self.evidence_selector = evidence_selector
        self.mmr_lambda = mmr_lambda
        self.redundancy_threshold = redundancy_threshold
        self.max_siblings_per_doc = max_siblings_per_doc

        # P27 Hierarchical Fast-Path Router (Default: R4 - L0 Deterministic + L2 MiniCPM Fallback)
        self.routing_mode = routing_mode
        try:
            self.hierarchical_router = HierarchicalRouter(
                mode=routing_mode,
                minicpm_url=f"{self.minicpm_base_url}/generate_text"
            )
        except Exception as e:
            logger.warning("Could not initialize HierarchicalRouter: %s", e)
            self.hierarchical_router = None

        # Keep the remote Qdrant client lazy. Attachment-only and supplied-
        # evidence requests do not need it, so constructing the controller
        # must not probe Qdrant on those paths. Retrieval initializes the
        # engine at its first actual database operation below.
        self.document_search_engine = None

        # In-memory index of certified media test items for deterministic retrieval
        self._media_manifest: Dict[str, Dict[str, Any]] = {}
        # The production default remains the certified P29A collection.  An
        # isolated evaluation gateway may point the same adapter at a
        # separately registered collection without changing the shared
        # production registry or the public scope authorization contract.
        native_audio_collection = os.environ.get(
            "MMR_NATIVE_AUDIO_COLLECTION", NativeAudioRetriever.COLLECTION
        ).strip() or NativeAudioRetriever.COLLECTION
        self.native_audio = NativeAudioRetriever(
            qdrant_url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
            collection=native_audio_collection,
        )
        self._load_certified_media_manifest()

    def _init_media_settings(self) -> None:
        """Read how attached media is handled.

        MMR_ATTACHMENT_EVIDENCE=0 restores the older behaviour in which an
        attachment only steers retrieval.  MMR_ATTACHMENT_CORPUS_RETRIEVAL
        decides whether a request with an attachment also searches a corpus:
        ``auto`` (only when the request names a corpus or documents),
        ``always`` or ``never``.
        """
        self.media_settings = MediaSettings.from_env()
        self.attachment_evidence_enabled = os.environ.get("MMR_ATTACHMENT_EVIDENCE", "1").strip().lower() not in ("0", "false", "no")
        mode = os.environ.get("MMR_ATTACHMENT_CORPUS_RETRIEVAL", "auto").strip().lower()
        self.attachment_corpus_retrieval = mode if mode in ("auto", "always", "never") else "auto"
        # Benchmark conveniences that a locked-down deployment should turn off:
        # a caller-chosen route (filters.p30c_task) and caller-supplied evidence
        # (source_context).  Both stay on by default for compatibility.
        self.allow_route_hints = os.environ.get("MMR_ALLOW_ROUTE_HINTS", "1").strip().lower() not in ("0", "false", "no")
        self.allow_source_context = os.environ.get("MMR_ALLOW_SOURCE_CONTEXT", "1").strip().lower() not in ("0", "false", "no")
        # A reply that opens by saying the evidence does not answer the
        # question is reported as an abstention, not as an answer.
        self.honor_model_abstention = os.environ.get("MMR_HONOR_MODEL_ABSTENTION", "1").strip().lower() not in ("0", "false", "no")
        # Answer prompts.  A question about an attachment is put to the model
        # directly (MMR_ATTACHMENT_PROMPT=0 restores the evidence-block
        # wording).  MMR_CALCULATION_PROMPT chooses when the reasoner may hand
        # arithmetic to the calculator: ``auto`` (evidence supplied with the
        # request, or a question about a quantity over evidence with figures),
        # ``always`` or ``never``.
        self.attachment_prompt_enabled = os.environ.get("MMR_ATTACHMENT_PROMPT", "1").strip().lower() not in ("0", "false", "no")
        calculation_mode = os.environ.get("MMR_CALCULATION_PROMPT", "auto").strip().lower()
        self.calculation_prompt = calculation_mode if calculation_mode in ("auto", "always", "never") else "auto"
        # Reranking pages that come with their text: judge the images of the
        # ``leaders`` only (default), of ``all`` candidates, or of ``none``.
        image_mode = os.environ.get("MMR_RERANK_IMAGES", "leaders").strip().lower()
        self.rerank_images = image_mode if image_mode in ("leaders", "all", "none") else "leaders"
        self.rerank_image_leaders = max(1, int(os.environ.get("MMR_RERANK_IMAGE_LEADERS", "5")))
        # When the routing probe already reranked exactly the pool the request
        # retrieves, use its ranking instead of reranking it again.
        self.route_probe_reuse = os.environ.get("MMR_ROUTE_PROBE_REUSE", "0").strip().lower() in ("1", "true", "yes")
        # Questions in another language than the corpus are searched with a
        # translation (registry "query_language"; MMR_QUERY_LANGUAGE overrides
        # it for every corpus, "off" disables it).
        self.query_translator = QueryTranslator(lambda: self.gateway)
        # "shadow": report whether the answer's figures are in the evidence it
        # cites (telemetry.claim_check); the answer is never changed.  "off".
        self.claim_check = "shadow" if os.environ.get("MMR_CLAIM_CHECK", "off").strip().lower() == "shadow" else "off"
        # Name evidence E1, E2, … in reader prompts.  Off only to rerun an
        # experiment that was defined on prompts carrying canonical IDs.
        self.citation_labels = True
        # Longest spoken recording the audio model is asked about in one piece;
        # a longer one is transcribed and answered from the transcript.
        self.audio_direct_seconds = max(1.0, float(os.environ.get("MMR_AUDIO_DIRECT_SECONDS", "30")))

    def _task_hint(self, filters: Optional[Dict[str, Any]]) -> str:
        """The caller's route hint, or an empty string when hints are switched off."""
        if not getattr(self, "allow_route_hints", True):
            return ""
        return str((filters or {}).get("p30c_task") or "").strip().lower()

    @staticmethod
    def _normalize_multimodal_plan(
        plan: Optional[Dict[str, Any]], registry: Optional[CorpusRegistry] = None
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Validate the controller-facing form of the M15-B opt-in plan.

        API requests are already Pydantic-validated, but the controller is
        also used directly by deterministic tests and internal callers.  The
        second validation layer keeps those callers on the same fail-closed
        contract and prevents arbitrary collection names from becoming a
        serving-side query surface.
        """
        if plan is None:
            return None, None
        if hasattr(plan, "model_dump"):
            plan = plan.model_dump(exclude_none=True)
        if not isinstance(plan, dict):
            return None, "M15B_INVALID_PLAN"
        if not bool(plan.get("enabled", True)):
            return None, None

        requested = [str(x).lower() for x in (plan.get("requested_modalities") or [])]
        channels = [str(x).lower() for x in (plan.get("retrieval_channels") or [])]
        if len(requested) < 2 or len(requested) > 4 or len(set(requested)) != len(requested):
            return None, "M15B_INVALID_REQUIRED_MODALITIES"
        if not set(requested) <= PLAN_MODALITIES or not channels or not set(channels) <= PLAN_CHANNELS:
            return None, "M15B_INVALID_CHANNELS_OR_MODALITIES"
        if len(set(channels)) != len(channels):
            return None, "M15B_DUPLICATE_CHANNELS"
        try:
            per_channel_k = max(1, min(20, int(plan.get("per_channel_k", 5))))
            max_candidates = max(2, min(40, int(plan.get("max_candidates", 12))))
            reader_budget = max(2, min(10, int(plan.get("reader_evidence_budget", 5))))
        except (TypeError, ValueError):
            return None, "M15B_INVALID_BUDGET"
        if reader_budget > max_candidates:
            return None, "M15B_READER_BUDGET_EXCEEDS_CANDIDATE_BUDGET"
        linkage_mode = str(plan.get("linkage_mode", "linked_source")).lower()
        if linkage_mode not in {"linked_source", "cross_source"}:
            return None, "M15B_INVALID_LINKAGE_MODE"
        if linkage_mode == "cross_source" and os.environ.get("MMR_M16J_EVAL", "0").strip().lower() not in {"1", "true", "yes"}:
            return None, "M16J_CROSS_SOURCE_EVAL_ONLY"

        scopes = dict(plan.get("scopes") or {})
        allowed_scopes = {
            "text": {"nfcorpus_dev_p30c", "fiqa_dev", "scifact_dev"},
            "visual": {"vidore_dev", "docvqa_cert", "coco_dev"},
            "video": {"msrvtt_dev"},
            # This is an internal channel path, not a request-selectable API
            # corpus.  It remains non-selectable in corpus_registry.json.
            "audio": {"p29a_native_audio"},
        }
        # M16-J uses a copied registry and isolated Qdrant collections.  These
        # scope names are admitted only when the evaluation process explicitly
        # opts in; production traffic cannot discover or activate them.
        if os.environ.get("MMR_M16J_EVAL", "0").strip().lower() in {"1", "true", "yes"}:
            for channel, env_name in (("text", "MMR_M16J_TEXT_SCOPE"), ("visual", "MMR_M16J_VISUAL_SCOPE")):
                evaluation_scope = os.environ.get(env_name, "").strip()
                if evaluation_scope:
                    allowed_scopes[channel].add(evaluation_scope)
        own_corpora = False
        for channel, scope in scopes.items():
            if channel not in PLAN_CHANNELS or channel not in channels:
                return None, "M15B_SCOPE_CHANNEL_MISMATCH"
            if scope not in allowed_scopes[channel]:
                if not _is_own_corpus(registry, scope, channel):
                    return None, "M15B_UNAUTHORIZED_SCOPE"
                own_corpora = True
        # A channel without a scope searches a shared collection, which has no
        # place among the operator's own corpora.
        if own_corpora and set(scopes) != set(channels):
            return None, "M15B_OWN_CORPUS_PLAN_NEEDS_EVERY_SCOPE"

        source_filters = dict(plan.get("source_filters") or {})
        forbidden = {"gold", "ground_truth", "relevant_corpus_ids", "qrels", "answer", "answer_aliases"}
        serialized = json.dumps(source_filters, ensure_ascii=False, sort_keys=True, default=str).lower()
        if any(token in serialized for token in forbidden):
            return None, "M15B_EVALUATION_DATA_IN_REQUEST"

        normalized = {
            "enabled": True,
            "requested_modalities": requested,
            "retrieval_channels": channels,
            "scopes": scopes,
            "source_filters": source_filters,
            "per_channel_k": per_channel_k,
            "max_candidates": max_candidates,
            "reader_evidence_budget": reader_budget,
            "require_all_modalities": bool(plan.get("require_all_modalities", True)),
            "linkage_mode": linkage_mode,
            "rerank": bool(plan.get("rerank", True)),
        }
        return normalized, None

    @staticmethod
    def _multimodal_route(plan: Dict[str, Any]) -> Tuple[ProductionRoute, str, List[str]]:
        modalities = frozenset(plan.get("requested_modalities") or ())
        supported = {
            frozenset(("text", "visual")): (ProductionRoute.QWEN_IMAGE, "M15B_EXPLICIT_TEXT_VISUAL_PLAN"),
            frozenset(("text", "video")): (ProductionRoute.MINICPM_AV, "M15B_EXPLICIT_TEXT_VIDEO_PLAN"),
            frozenset(("text", "audio")): (ProductionRoute.MINICPM_AUDIO, "M15B_EXPLICIT_TEXT_AUDIO_PLAN"),
        }
        selected = supported.get(modalities)
        if selected is None:
            return ProductionRoute.ABSTAIN, "M15B_UNSUPPORTED_READER_MODALITY_COMBINATION", []
        return selected[0], selected[1], list(plan.get("retrieval_channels") or [])

    def _init_caches(self) -> None:
        """Create the small in-process caches; requests run on worker threads."""
        self._cache_lock = threading.Lock()
        self._bm25_cache: Dict[str, Tuple[int, BM25Model]] = {}
        self._query_vector_cache: "OrderedDict[Tuple[str, str], array]" = OrderedDict()
        self._query_vector_cache_size = max(0, int(os.environ.get("MMR_QUERY_EMBED_CACHE_SIZE", "2048")))
        self._m15g6_optimization = os.environ.get("MMR_M15G6_OPTIMIZATION", "off").strip().lower()
        try:
            configured_rerank_cache_size = int(os.environ.get("MMR_M15G6_RERANK_CACHE_SIZE", "128"))
        except ValueError:
            configured_rerank_cache_size = 128
        self._rerank_result_cache_size = max(0, configured_rerank_cache_size) if self._m15g6_optimization == "rerank_cache" else 0
        self._rerank_result_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _load_bm25(self, path: Path) -> BM25Model:
        """Load a BM25 model once per file version instead of once per request."""
        key = str(path)
        mtime = path.stat().st_mtime_ns
        with self._cache_lock:
            cached = self._bm25_cache.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        model = BM25Model.load(path)
        with self._cache_lock:
            self._bm25_cache[key] = (mtime, model)
        return model

    def _embed_query(self, query: str, instruction: Optional[str] = None) -> List[float]:
        """Embed a text query once and reuse the vector for identical queries.

        One request used to embed the same text once per retrieval channel.
        Vectors are kept as float32 (what the index stores) and the same
        rounded values are returned on a hit and on a miss.
        """
        key = (instruction or "", query)
        if self._query_vector_cache_size:
            with self._cache_lock:
                cached = self._query_vector_cache.get(key)
                if cached is not None:
                    self._query_vector_cache.move_to_end(key)
                    return cached.tolist()
        if instruction:
            raw = self.gateway.embed_text([query], instruction=instruction).vectors[0]
        else:
            raw = self.gateway.embed_text([query]).vectors[0]
        packed = array("f", raw)
        if self._query_vector_cache_size:
            with self._cache_lock:
                self._query_vector_cache[key] = packed
                while len(self._query_vector_cache) > self._query_vector_cache_size:
                    self._query_vector_cache.popitem(last=False)
        return packed.tolist()

    def _load_certified_media_manifest(self):
        """Loads certified Media-EN-P22-R2 manifest for media candidate matching."""
        # P22 query annotations are evaluation-only and must not drive serving.
        self._media_manifest.clear()
        return
        manifest_path = ROOT / "reports" / "P22_R2_test_evidence" / "test_manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r") as f:
                    data = json.load(f)
                    for q in data.get("queries", []):
                        self._media_manifest[q["query_id"]] = q
                        self._media_manifest[q["query_text"].lower().strip()] = q
            except Exception as e:
                logger.warning("Could not load P22_R2 test_manifest: %s", e)

    def execute(self, query: str, *args: Any, **kwargs: Any) -> AgentResponse:
        """
        Main execution entrypoint for a search request.
        Governed by the 10-state request lifecycle.

        Attached media is loaded into a per-request holder; files written for
        uploads are removed when the request ends, whatever its outcome.
        """
        self._refresh_corpus_registry()
        from src.gateway.minicpm_budget import budget_scope
        execution = kwargs.pop('execution', None)
        with budget_scope(kwargs.get('request_id') or f'minicpm_{uuid.uuid4().hex[:12]}',
                          execution=execution, deadline_seconds=kwargs.get('custom_deadline_seconds') or self.default_deadline_seconds) as budget:
            with RequestMedia(self.media_settings) as media:
                active_media = _ACTIVE_REQUEST_MEDIA.set(media)
                try:
                    response = self._execute_request(media, query, *args, **kwargs)
                finally:
                    _ACTIVE_REQUEST_MEDIA.reset(active_media)
        # Early terminal paths (validation failure, retrieval-only response,
        # or insufficient evidence) return before the request-local ledger is
        # copied into telemetry. A completed controller response on those
        # paths has not entered the reader stage, so expose an explicit zero
        # dispatch ledger instead of letting the public API fall back to an
        # ambiguous legacy counter.
        response_metrics = response.metrics if isinstance(response.metrics, dict) else None
        if response_metrics is not None and not response_metrics.get("inference_dispatches"):
            zero_dispatch_ledger = {
                "schema": "omni-rag-dispatch-ledger-v1",
                "physical_dispatches": [],
                "physical_dispatch_count": 0,
                "completed_generation_count": 0,
                "unresolved_generation_count": 0,
                "terminal_status": None,
                "cancellation_source": None,
                "remote_cancellation": "not_attempted",
                "authorized_logical_steps": [],
                "authorized_step_count": 0,
            }
            response_metrics["inference_dispatches"] = zero_dispatch_ledger
            if isinstance(response.signals, dict):
                response.signals["inference_dispatches"] = zero_dispatch_ledger
        observation = budget.snapshot()
        response.metrics['minicpm_request_budget'] = observation
        response.signals['minicpm_request_budget'] = observation
        return response

    def _refresh_corpus_registry(self) -> None:
        """Pick up corpora added to config/corpus_registry.json while running.

        The file is looked at no more than every two seconds; a registry that
        fails to load leaves the previous one in service.
        """
        now = time.time()
        if now - getattr(self, "_registry_checked_at", 0.0) < 2.0:
            return
        self._registry_checked_at = now
        path = registry_file(ROOT)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return
        known = getattr(self, "_registry_mtime", None)
        self._registry_mtime = mtime
        if known is None or mtime == known:
            return
        try:
            self.corpus_registry = CorpusRegistry.from_default(ROOT)
            logger.info("Corpus registry reloaded: %d corpora", len(self.corpus_registry.scopes()))
        except Exception as exc:
            logger.error("Corpus registry changed but could not be loaded; keeping the previous one: %s", exc)

    def _execute_request(
        self,
        media: RequestMedia,
        query: str,
        document_ids: Optional[List[str]] = None,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        source_context: Optional[Dict[str, Any]] = None,
        retrieval_only: bool = False,
        custom_deadline_seconds: Optional[float] = None,
        request_id: Optional[str] = None,
        reranker_bypass_mode: str = "off",
        enable_adaptive_k: Optional[bool] = None,
        enable_page_expansion: Optional[bool] = None,
        retrieval_k: Optional[int] = None,
        max_evidence_segments: Optional[int] = None,
        enable_adaptive_budget: Optional[bool] = None,
        enable_audio_adaptive_budget: Optional[bool] = None,
        evidence_selector: Optional[str] = None,
        mmr_lambda: Optional[float] = None,
        redundancy_threshold: Optional[float] = None,
        max_siblings_per_doc: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        enable_context_budget: Optional[bool] = None,
        context_budget_mode: Optional[str] = None,
        chartqa_structured_ocr_enabled: bool = False,
        evidence_replay_ids: Optional[List[str]] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        prefer_retrieved_audio_for_reader: bool = False,
    ) -> AgentResponse:
        t0_total = time.time()
        req_id = request_id or f"req_{int(time.time()*1000)}"
        deadline_sec = custom_deadline_seconds or self.default_deadline_seconds
        t_deadline = t0_total + deadline_sec
        dispatch_ledger = DispatchLedger(req_id, total_budget=self.max_model_calls, deadline_at=t_deadline)
        reader_execution: Dict[str, Any] = {}
        selected_corpus = self.corpus_registry.resolve(corpus_scope)
        # A text question, or for retrieval alone an attached recording, on an
        # audio corpus: searched by sound, whether or not an answer is generated.
        audio_corpus_search = bool(
            corpus_scope
            and selected_corpus.modality == "audio"
            and not (image or video)
            and (not audio or retrieval_only)
            and not source_context
            and not multi_modal_plan
        )
        audio_corpus_qa = audio_corpus_search and not audio and not retrieval_only
        if audio_corpus_qa:
            # An explicit audio corpus plus a text question means retrieve an
            # audio segment with the CLAP text tower and answer from that
            # selected segment through the existing MiniCPM audio route.
            prefer_retrieved_audio_for_reader = True
        if prefer_retrieved_audio_for_reader:
            if (
                (not audio and not audio_corpus_qa)
                or not corpus_scope
                or selected_corpus.modality != "audio"
                or retrieval_only
                or source_context
                or multi_modal_plan
            ):
                raise CorpusScopeError(
                    "retrieved-audio reader mode requires an explicit audio corpus scope and either a text question or an audio search attachment",
                    "AUDIO_RAG_SCOPE_INVALID",
                )
        caller_supplied_evidence = bool(source_context)
        normalized_plan, plan_error = self._normalize_multimodal_plan(multi_modal_plan, self.corpus_registry)
        replay_ids = [str(value).strip() for value in (evidence_replay_ids or []) if str(value).strip()]
        if replay_ids:
            if os.environ.get("MMR_EVIDENCE_REPLAY", "0").strip().lower() not in {"1", "true", "yes", "on"}:
                raise CorpusScopeError(
                    "evidence_replay_ids is available only on an explicitly isolated evaluation gateway",
                    "EVIDENCE_REPLAY_DISABLED",
                )
            if len(replay_ids) != len(set(replay_ids)):
                raise CorpusScopeError(
                    "evidence_replay_ids must not contain duplicates",
                    "EVIDENCE_REPLAY_DUPLICATE_ID",
                )
            if len(replay_ids) > int(max_evidence_segments or self.max_evidence_segments):
                raise CorpusScopeError(
                    "evidence_replay_ids exceeds the request evidence budget",
                    "EVIDENCE_REPLAY_OVER_BUDGET",
                )
            if not normalized_plan or normalized_plan.get("linkage_mode") != "cross_source":
                raise CorpusScopeError(
                    "evidence replay requires the isolated cross-source evaluation plan",
                    "EVIDENCE_REPLAY_SCOPE_INVALID",
                )
            telemetry_replay = {
                "requested_ids": list(replay_ids),
                "status": "PENDING",
            }
        else:
            telemetry_replay = {}

        # Load and check attached media before anything reads it.  A problem
        # is reported at the validation step below; from here on ``image``,
        # ``audio`` and ``video`` are local file paths (or None).
        media_error: Optional[AttachmentError] = None
        try:
            for media_kind, media_value in (("image", image), ("audio", audio), ("video", video)):
                media.add(media_kind, media_value)
        except AttachmentError as exc:
            media_error = exc
        image = media.local_path("image")
        audio = media.local_path("audio")
        video = media.local_path("video")
        use_context_budget = self.enable_context_budget if enable_context_budget is None else bool(enable_context_budget)
        effective_context_mode = str(context_budget_mode or ("text_only" if use_context_budget else "E0_CURRENT"))

        # P30O-A: only an explicit ChartQA evaluation request may activate
        # structured OCR. This cannot alter unrelated visual traffic because
        # both the flag and the benchmark gate are required.
        chartqa_eval_request = str((filters or {}).get("benchmark_dataset") or "").strip().lower() == "chartqa"
        chartqa_ocr_active = bool(chartqa_structured_ocr_enabled and chartqa_eval_request and image and not source_context)
        chartqa_ocr_status = "DISABLED"
        chartqa_ocr_ms = 0.0
        if chartqa_structured_ocr_enabled and not chartqa_eval_request:
            chartqa_ocr_status = "REJECTED_NON_CHARTQA_SCOPE"
        elif chartqa_ocr_active:
            ocr_started = time.time()
            source_context, chartqa_ocr_status = self._build_chartqa_structured_ocr_context(image)
            chartqa_ocr_ms = (time.time() - ocr_started) * 1000.0

        # Resolve P26 per-request treatment options
        use_adaptive_k = self.enable_adaptive_k if enable_adaptive_k is None else enable_adaptive_k
        use_page_expansion = self.enable_page_expansion if enable_page_expansion is None else enable_page_expansion
        req_retrieval_k = self.max_retrieval_candidates if retrieval_k is None else retrieval_k
        req_evidence_segments = self.max_evidence_segments if max_evidence_segments is None else max_evidence_segments

        # Resolve P26-R evidence selection options
        use_adaptive_budget = self.enable_adaptive_budget if enable_adaptive_budget is None else enable_adaptive_budget
        use_audio_adaptive_budget = bool(enable_audio_adaptive_budget)
        eff_evidence_selector = self.evidence_selector if evidence_selector is None else evidence_selector
        eff_mmr_lambda = self.mmr_lambda if mmr_lambda is None else mmr_lambda
        eff_redundancy_thresh = self.redundancy_threshold if redundancy_threshold is None else redundancy_threshold
        eff_max_siblings = self.max_siblings_per_doc if max_siblings_per_doc is None else max_siblings_per_doc

        timings = StageTimings(ocr_ms=chartqa_ocr_ms)
        telemetry = RequestTelemetry(
            request_id=req_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            route_selected="UNSET",
            routing_reason="INITIAL",
            input_modality="TEXT",
            query_length=len(query),
            retrieval_channels=[],
            corpus_scope=selected_corpus.scope_id,
            corpus_collection=selected_corpus.collection_name,
            corpus_selection="default_omitted" if corpus_scope is None else "explicit_request",
            corpus_dense_vector=selected_corpus.dense_vector_name,
            corpus_bm25_enabled=bool(selected_corpus.sparse_vector_name) and selected_corpus.sparse_weight > 0,
            context_budget_mode=effective_context_mode,
        )
        if normalized_plan:
            telemetry.multimodal_plan = dict(normalized_plan)
            telemetry.multimodal_required_modalities = list(normalized_plan["requested_modalities"])
        telemetry.chartqa_structured_ocr_enabled = chartqa_ocr_active
        telemetry.chartqa_structured_ocr_status = chartqa_ocr_status
        telemetry.evidence_replay = telemetry_replay

        def record_state(state: RequestLifecycleState, details: Optional[Dict[str, Any]] = None):
            telemetry.lifecycle_states.append({
                "state": state.value,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round((time.time() - t0_total) * 1000, 2),
                "details": details or {},
            })

        def remaining_budget() -> float:
            return max(0.0, t_deadline - time.time())

        def check_deadline():
            if time.time() > t_deadline:
                telemetry.primary_failure_reason = PrimaryFailureReason.DEADLINE_EXCEEDED.value
                record_state(RequestLifecycleState.TIMED_OUT, {"reason": "Global request deadline exceeded"})
                raise TimeoutError(f"Request {req_id} exceeded deadline of {deadline_sec:.1f}s")

        def record_reader_delivery(record: Dict[str, Any]) -> None:
            if telemetry.reader_delivery:
                return
            telemetry.reader_delivery = record
            if record.get("handed_to_vision_reader"):
                telemetry.fallbacks.append("IMAGE_EVIDENCE_HANDED_TO_VISION_READER")
            if record.get("withheld"):
                telemetry.fallbacks.append("EVIDENCE_WITHHELD_FROM_READER")

        def sync_dispatch_telemetry() -> None:
            noted = reader_execution.pop("reader_delivery", None)  # not part of the dispatch observation
            if noted:
                record_reader_delivery(noted)
            telemetry.inference_dispatches = dispatch_ledger.snapshot()
            telemetry.reader_physical_dispatch_count = int(
                telemetry.inference_dispatches.get("physical_dispatch_count", 0) or 0
            )
            apply_failure_observation(telemetry, reader_execution)

        # ---------------------------------------------------------------------
        # 1. State: RECEIVED
        # ---------------------------------------------------------------------
        record_state(RequestLifecycleState.RECEIVED, {"query": query})

        # ---------------------------------------------------------------------
        # 2. State: VALIDATED & L0 Hard Policy Rules
        # ---------------------------------------------------------------------
        t_val = time.time()
        q_clean = query.strip()
        if not q_clean:
            telemetry.primary_failure_reason = PrimaryFailureReason.INVALID_REQUEST.value
            record_state(RequestLifecycleState.FAILED, {"reason": "Query is empty"})
            return self._build_abstention_response(
                req_id, query, "Query must contain at least one non-whitespace character.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.INVALID_REQUEST,
                telemetry, timings, t0_total
            )

        # Validate media properties
        if media_error is not None:
            telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_MEDIA.value
            record_state(RequestLifecycleState.FAILED, {"reason": media_error.message, "media_error_code": media_error.code})
            return self._build_abstention_response(
                req_id, query, media_error.message,
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.UNSUPPORTED_MEDIA,
                telemetry, timings, t0_total
            )
        if caller_supplied_evidence and not getattr(self, "allow_source_context", True):
            telemetry.primary_failure_reason = PrimaryFailureReason.INVALID_REQUEST.value
            record_state(RequestLifecycleState.FAILED, {"reason": "source_context is switched off"})
            return self._build_abstention_response(
                req_id, query, "This server does not accept evidence supplied in the request (source_context).",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.INVALID_REQUEST,
                telemetry, timings, t0_total
            )
        has_image = bool(image)
        has_audio = bool(audio)
        has_video = bool(video)

        # The length limit holds however the recording will be used (as
        # evidence, as a search cue, or beside supplied context).
        if has_audio or has_video:
            too_long = self._attachment_too_long(media)
            if too_long is not None:
                telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_MEDIA.value
                record_state(RequestLifecycleState.FAILED, {"reason": too_long.message, "media_error_code": too_long.code})
                return self._build_abstention_response(
                    req_id, query, too_long.message,
                    StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.UNSUPPORTED_MEDIA,
                    telemetry, timings, t0_total
                )

        # Set input modality
        if has_video:
            telemetry.input_modality = "VIDEO"
        elif has_audio and has_image:
            telemetry.input_modality = "AUDIO_VISUAL"
        elif has_audio:
            telemetry.input_modality = "AUDIO"
        elif has_image:
            telemetry.input_modality = "IMAGE"
        else:
            telemetry.input_modality = "TEXT"

        timings.preprocess_ms = (time.time() - t_val) * 1000.0
        record_state(RequestLifecycleState.VALIDATED, {"input_modality": telemetry.input_modality})
        check_deadline()

        # ---------------------------------------------------------------------
        # 3. State: ROUTED (Deterministic Policy + Ambiguity Resolution)
        # ---------------------------------------------------------------------
        t_route = time.time()
        # Attached media is evidence in its own right: the answer is produced
        # from the attachment (and its transcript), not from whatever a corpus
        # search for the question text happens to return.  What is attached
        # then also decides the route, so the keyword router is not consulted
        # (a benchmark route hint, or an image and audio together, still is).
        # A recording sent to search an audio corpus is a query, not evidence.
        attachment_mode = (
            bool(media.items) and self.attachment_evidence_enabled and not retrieval_only and not source_context
            and not prefer_retrieved_audio_for_reader
        )
        # A collection of recordings cannot be searched with a picture or a video.
        # Answering refuses that further on; a retrieval-only request would
        # instead fall through to the shared default collections.
        if (retrieval_only and corpus_scope is not None and not multi_modal_plan
                and selected_corpus.modality == "audio" and (has_image or has_video)):
            raise CorpusScopeError(
                self._unsearchable_corpus(selected_corpus, corpus_scope), "ATTACHMENT_CORPUS_UNSUPPORTED"
            )
        task_hint = self._task_hint(filters)
        route_by_attachment = attachment_mode and not task_hint and (has_video or not (has_image and has_audio))
        text_only = not (has_image or has_audio or has_video)
        scope_decides = corpus_scope is not None and selected_corpus.modality in (
            "text", "visual_document_page", "image", "audio", "video"
        )
        route_probe: Dict[str, Any] = {}  # this request's routing probe, if one runs
        # A text question is searched in the corpus's language; routing and
        # the answer use the question as asked.
        search_query = q_clean
        if text_only and not source_context and not attachment_mode:
            t_tr = time.time()
            search_query, telemetry.query_translation = self.query_translator.search_text(
                q_clean, self._query_language(selected_corpus)
            )
            timings.query_translation_ms = (time.time() - t_tr) * 1000.0
        if plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        elif prefer_retrieved_audio_for_reader or audio_corpus_search:
            route, route_reason, activated_channels = ProductionRoute.MINICPM_AUDIO, "AUTHORIZED_AUDIO_SCOPE", ["audio_dense"]
        elif route_by_attachment:
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "PENDING_ATTACHMENT_ROUTE", []
        elif text_only and not task_hint and (source_context or scope_decides):
            # What the request names (supplied evidence, a corpus of one kind)
            # fixes the route below; asking the router first only costs time,
            # and its model tier waits behind every audio request.
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "AUTHORIZED_DOCUMENT_SCOPE", ["text_dense", "bm25"]
        elif text_only and not task_hint and self._default_corpus_answers(
            search_query, corpus_scope, document_ids, filters, selected_corpus, remaining_budget(), keep=route_probe,
            routing_query=q_clean,
        ):
            # Keyword cues pointed at media (or were ambiguous), but the
            # document corpus holds evidence for the question.
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "DEFAULT_CORPUS_RELEVANT", ["text_dense", "bm25"]
        else:
            route, route_reason, activated_channels = self._determine_route(
                q_clean, has_image, has_audio, has_video, filters, document_ids, remaining_budget()
            )
        # An explicitly selected text corpus is authoritative for text-only
        # requests.  This prevents the dynamic multimodal router from
        # selecting an incompatible route after corpus authorization.
        if plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            # The explicit plan is authoritative for this request only.  It
            # does not alter the legacy keyword router or any default scope.
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        elif selected_corpus.modality == "text" and not (has_image or has_audio or has_video):
            route = ProductionRoute.QWEN_TEXT
            route_reason = "AUTHORIZED_TEXT_CORPUS_SCOPE"
            activated_channels = ["text_dense", "bm25"]
        # Evidence supplied with the request is text.  Whatever words the
        # question contains ("say", "picture", "sound"), it is answered from
        # that text by the text reasoner.
        if source_context and not normalized_plan and not task_hint and not (has_image or has_audio or has_video):
            route = ProductionRoute.QWEN_TEXT
            route_reason = "REQUEST_SOURCE_CONTEXT"
            activated_channels = ["source_context"]
        # An explicitly authorized visual-document corpus is itself a
        # modality declaration.  This scope-local override lets blind
        # DocVQA questions (which often contain no visual keyword) use the
        # normal Qwen multimodal evidence path without changing default E0
        # routing or hardcoding benchmark question IDs.
        if (
            not normalized_plan
            and corpus_scope is not None
            and selected_corpus.modality == "visual_document_page"
            and not has_audio
            and not has_video
            and not retrieval_only
        ):
            route = ProductionRoute.QWEN_IMAGE
            route_reason = "AUTHORIZED_VISUAL_DOCUMENT_SCOPE"
            activated_channels = ["visual_dense", "text_dense"]
        # An explicitly selected image or video corpus declares its modality.
        # Serve it from that corpus alone, whatever keywords the query holds;
        # otherwise the text and audio channels mix in unrelated collections.
        if not normalized_plan and corpus_scope is not None and not has_audio:
            scoped_target = {
                "image": (ProductionRoute.QWEN_IMAGE, "AUTHORIZED_IMAGE_SCOPE"),
                "video": (ProductionRoute.MINICPM_AV, "AUTHORIZED_VIDEO_SCOPE"),
            }.get(selected_corpus.modality)
            if scoped_target and (route, activated_channels) != (scoped_target[0], ["visual_dense"]):
                route, route_reason = scoped_target
                activated_channels = ["visual_dense"]

        attachment_only = False
        transcription_request = False
        corpus_searched = False
        if attachment_mode:
            if has_audio or has_video:
                transcription_request = wants_transcription(q_clean)
            names_corpus = corpus_scope is not None or bool(document_ids)
            searches = self.attachment_corpus_retrieval == "always" or (
                self.attachment_corpus_retrieval == "auto" and names_corpus
            )
            corpus_channels: List[str] = []
            if searches:
                corpus_channels = [c for c in activated_channels if c != "asr"]
                # An explicitly selected text corpus is complementary context
                # for an attached image/audio/video. Search that authorized
                # scope; never substitute the unrelated shared p28f_text pool.
                if corpus_scope is not None and selected_corpus.modality == "text":
                    corpus_channels = ["scoped_text"]
            corpus_searched = any(c not in ("attachment", "asr") for c in corpus_channels)
            # Decided here, so that a refused request costs no model call.
            if names_corpus and not corpus_searched and route != ProductionRoute.ABSTAIN and not normalized_plan:
                if self.attachment_corpus_retrieval == "never" or transcription_request:
                    telemetry.warnings.append(
                        f"Corpus '{selected_corpus.scope_id}' was not searched: the request was answered from the attachment only."
                    )
                else:
                    raise CorpusScopeError(
                        self._unsearchable_corpus(selected_corpus, corpus_scope), "ATTACHMENT_CORPUS_UNSUPPORTED"
                    )
            speech_chunks: List[Any] = []
            if has_audio or has_video:
                try:
                    speech_chunks = self._inspect_attached_recording(media, transcription_request, query=q_clean)
                except Exception as exc:
                    sync_dispatch_telemetry()
                    telemetry.fallbacks.append('MINICPM_STAGE_PLAN_FAILED:' + str(getattr(exc, 'code', type(exc).__name__)))
                    record_state(RequestLifecycleState.FAILED, {'reason': 'Required MiniCPM stage plan could not complete', 'code': getattr(exc, 'code', type(exc).__name__)})
                    return self._build_abstention_response(
                        req_id, query, 'The required audio/video inference stages could not complete within the authorized allocation or deadline.',
                        StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.ASR_FAILED,
                        telemetry, timings, t0_total,
                    )
            if transcription_request:
                route = ProductionRoute.ASR_QWEN
                route_reason = "ATTACHED_VIDEO_TRANSCRIPTION" if has_video else "ATTACHED_AUDIO_TRANSCRIPTION"
            elif route_by_attachment:
                route, route_reason = self._route_for_attachments(q_clean, media, route, route_reason)
            request_channels = ["attachment"] + (["asr"] if speech_chunks else [])
            if searches:
                activated_channels = list(dict.fromkeys(request_channels + corpus_channels))
            else:
                activated_channels = request_channels
                attachment_only = True
                telemetry.corpus_selection = "request_attachment_only"
                telemetry.corpus_collection = ""
        if normalized_plan and (has_image or has_audio or has_video or source_context):
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, "M15B_PLAN_REQUIRES_TEXT_QUERY_ONLY", []
        elif plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        # A corpus built with transcripts is also searched by what was said,
        # except where an attached recording is itself the search query.
        if (
            not normalized_plan
            and corpus_scope is not None
            and selected_corpus.modality in ("audio", "video")
            and selected_corpus.transcript_vector_name
            and any(channel in ("audio_dense", "visual_dense") for channel in activated_channels)
            and not (selected_corpus.modality == "audio" and has_audio)
        ):
            activated_channels = activated_channels + ["transcript"]
        if (
            corpus_scope is not None
            and selected_corpus.untranscribed_files
            and any(channel in ("audio_dense", "visual_dense") for channel in activated_channels)
        ):
            names = ", ".join(selected_corpus.untranscribed_files[:5])
            telemetry.warnings.append(
                f"Speech in {names} was not fully transcribed, so parts of it can only be found by sound or picture."
            )
        timings.routing_ms = (time.time() - t_route) * 1000.0

        telemetry.route_selected = route.value
        telemetry.routing_reason = route_reason
        if prefer_retrieved_audio_for_reader and (
            route != ProductionRoute.MINICPM_AUDIO or "audio_dense" not in activated_channels
        ):
            raise CorpusScopeError(
                "retrieved-audio reader mode requires the native audio retrieval route",
                "AUDIO_RAG_ROUTE_INVALID",
            )
        scoped_text_attachment = (
            attachment_mode
            and not attachment_only
            and corpus_scope is not None
            and selected_corpus.modality == "text"
            and "scoped_text" in activated_channels
        )
        if (
            corpus_scope is not None
            and selected_corpus.modality == "text"
            and route != ProductionRoute.QWEN_TEXT
            and not normalized_plan
            and not scoped_text_attachment
            and not (attachment_mode and attachment_only)
        ):
            raise CorpusScopeError(
                f"Corpus scope '{selected_corpus.scope_id}' is text-only and cannot serve route '{route.value}'",
                "CORPUS_MODALITY_MISMATCH",
            )
        if route == ProductionRoute.ASR_QWEN and audio and not attachment_mode:
            activated_channels = list(dict.fromkeys([*activated_channels, "asr"]))
        telemetry.retrieval_channels = activated_channels
        record_state(RequestLifecycleState.ROUTED, {
            "route": route.value,
            "reason": route_reason,
            "channels": activated_channels
        })
        check_deadline()

        # Handle Immediate Safe Abstention (e.g. native acoustic requested but MiniCPM is offline)
        if route == ProductionRoute.ABSTAIN:
            telemetry.primary_failure_reason = PrimaryFailureReason.SAFE_ABSTENTION.value
            if route_reason == "M15B_UNSUPPORTED_READER_MODALITY_COMBINATION":
                telemetry.fallbacks.append("UNSUPPORTED_MODALITY_COMBINATION")
            record_state(RequestLifecycleState.ABSTAINED, {"reason": route_reason})
            return self._build_abstention_response(
                req_id, query, route_reason,
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.SAFE_ABSTENTION, telemetry, timings, t0_total
            )

        # ---------------------------------------------------------------------
        # 4. State: RETRIEVING (Selected Channel Retrieval)
        # ---------------------------------------------------------------------
        t_ret = time.time()
        record_state(RequestLifecycleState.RETRIEVING, {"channels": activated_channels})

        initial_k = self.adaptive_k_base if use_adaptive_k else req_retrieval_k
        telemetry.initial_K = initial_k
        telemetry.final_K = initial_k

        m27_text_recovery_active = bool(
            text_evidence_recovery_enabled()
            and route == ProductionRoute.QWEN_TEXT
            and selected_corpus.modality == "text"
            and not normalized_plan
            and not replay_ids
            and not use_adaptive_k
            and not use_page_expansion
        )

        candidates, retrieval_info = self._retrieve_candidates(
            search_query, route, activated_channels, document_ids, filters, remaining_budget(),
            image=image, audio=audio, video=video,
            retrieval_k=initial_k,
            corpus_scope=corpus_scope,
            source_context=source_context,
            media=media if attachment_mode else None,
            multi_modal_plan=normalized_plan,
            m27_full_fusion_pool=m27_text_recovery_active,
            exclude_request_media_candidates=prefer_retrieved_audio_for_reader,
        )
        t_ret_end = time.time()
        timings.retrieval_total_ms = (t_ret_end - t_ret) * 1000.0
        timings.retrieval_text_ms = retrieval_info.get("text_ms", 0.0)
        timings.retrieval_visual_ms = retrieval_info.get("visual_ms", 0.0)
        timings.retrieval_audio_ms = retrieval_info.get("audio_ms", 0.0)
        timings.asr_ms = retrieval_info.get("asr_ms", 0.0)
        telemetry.fallbacks.extend(retrieval_info.get("fallbacks", []))
        if any(c.get("channel") == "local_degraded" for c in candidates):
            telemetry.fallbacks.append("DOCUMENT_LOCAL_FALLBACK")
        timings.fusion_ms = retrieval_info.get("fusion_ms", 0.0)
        telemetry.retrieval_trace = dict(retrieval_info.get("retrieval_trace") or {})

        # Adaptive-K evaluation for document route
        if use_adaptive_k and route == ProductionRoute.QWEN_TEXT and candidates:
            trig_bool, trig_reason = self._evaluate_adaptive_k_trigger(candidates, search_query, remaining_budget())
            if trig_bool:
                t_esc = time.time()
                escalated_cands = self._retrieve_document_candidates(
                    search_query, document_ids, filters, top_k=self.adaptive_k_target,
                    corpus_scope=corpus_scope,
                )
                timings.second_stage_retrieval_ms = (time.time() - t_esc) * 1000.0
                telemetry.second_stage_retrieval_latency_ms = timings.second_stage_retrieval_ms
                telemetry.adaptive_k_triggered = True
                telemetry.adaptive_k_reason = trig_reason
                telemetry.final_K = self.adaptive_k_target
                candidates = escalated_cands
            else:
                telemetry.adaptive_k_triggered = False
                telemetry.adaptive_k_reason = trig_reason

        # Multi-page candidate expansion for document route
        # A linked multi-modal plan draws on several scopes, so there is no one
        # corpus whose neighbouring pages could be added.
        if use_page_expansion and route == ProductionRoute.QWEN_TEXT and candidates and not normalized_plan:
            t_exp = time.time()
            candidates, exp_meta = self._expand_document_page_neighbors(
                candidates, remaining_budget(), max_anchors=5,
                corpus_scope=corpus_scope, document_ids=document_ids, filters=filters,
            )
            timings.expansion_ms = (time.time() - t_exp) * 1000.0
            telemetry.expansion_latency_ms = timings.expansion_ms
            telemetry.anchor_pages = exp_meta.get("anchor_pages", [])
            telemetry.expanded_pages = exp_meta.get("expanded_pages", [])
            telemetry.expanded_candidate_count = exp_meta.get("expanded_candidate_count", 0)
            if exp_meta.get("status") == "EXPANSION_SKIPPED_DEADLINE":
                telemetry.fallbacks.append("EXPANSION_SKIPPED_DEADLINE")
            elif exp_meta.get("status") == "PAGE_EXPANSION_FAILED":
                telemetry.fallbacks.append("PAGE_EXPANSION_FAILED")

        # One media policy for everything that will be ranked or read, however
        # it was obtained.  What has neither approved media nor text left is not
        # evidence and is withheld.
        candidates = [self._authorize_candidate_media(c) for c in candidates]
        # When the answer must come from the selected recording, a refused one
        # keeps its rank so that the request abstains instead of moving on to
        # the next recording.
        usable = [c for c in candidates if not self._has_no_evidence_left(c)]
        if len(usable) != len(candidates) and not prefer_retrieved_audio_for_reader:
            telemetry.fallbacks.append("UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD")
            candidates = usable

        telemetry.candidate_count_before_fusion = retrieval_info.get("raw_count", len(candidates))
        telemetry.candidate_count_after_fusion = len(candidates)
        if normalized_plan:
            telemetry.multimodal_channel_stats = dict(retrieval_info.get("multimodal_channel_stats") or {})
            telemetry.multimodal_linked_source_id = retrieval_info.get("multimodal_linked_source_id")
            telemetry.multimodal_required_modalities = list(normalized_plan["requested_modalities"])
            telemetry.multimodal_delivered_modalities = list(retrieval_info.get("multimodal_covered_modalities") or [])
            if normalized_plan.get("require_all_modalities", True) and retrieval_info.get("multimodal_missing_modalities"):
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                record_state(RequestLifecycleState.ABSTAINED, {
                    "reason": "linked evidence does not cover every requested modality",
                    "missing_modalities": retrieval_info["multimodal_missing_modalities"],
                })
                return self._build_abstention_response(
                    req_id, query,
                    "The requested modalities are not covered by one authorized linked evidence source.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.PARTIAL_RETRIEVAL_EVIDENCE,
                )
        telemetry.first_stage_score_summary = self._first_stage_score_summary(candidates)
        # Use one score per candidate for the headline margin. Some adapters
        # expose both an adapter-native and controller channel name for the
        # same hit; counting both would manufacture a zero margin.
        aggregate_scores = []
        for candidate in candidates:
            values = []
            for value in (candidate.get("first_stage_scores") or {}).values():
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    continue
            if values:
                aggregate_scores.append(max(values))
        if aggregate_scores:
            telemetry.first_stage_top1_score = max(aggregate_scores)
            if len(aggregate_scores) > 1:
                telemetry.first_stage_top2_score = sorted(aggregate_scores, reverse=True)[1]
                telemetry.first_stage_top1_top2_margin = round(
                    telemetry.first_stage_top1_score - telemetry.first_stage_top2_score, 8
                )
        check_deadline()

        if not candidates:
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_EMPTY.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Zero retrieval candidates found"})
            return self._build_abstention_response(
                req_id, query, "No relevant documents or media segments found in corpus.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_EMPTY, telemetry, timings, t0_total
            )

        # A request for the transcript itself is answered with the recognised
        # words, in order and unedited; a language model would only paraphrase.
        if attachment_mode and transcription_request:
            return self._build_transcript_response(
                req_id, query, route, route_reason, media, telemetry, timings, t0_total, record_state
            )

        # ---------------------------------------------------------------------
        # 5. State: RERANKING (Cross-Encoder Scoring :8002)
        # ---------------------------------------------------------------------
        t_rerank = time.time()
        record_state(RequestLifecycleState.RERANKING)
        rerank_cache_observation: Dict[str, Any] = {}
        if m27_text_recovery_active:
            # Preserve the historical reranker request size. The selector-only
            # overflow remains in the same preselection pool and is never
            # submitted as an additional reranker request.
            rerank_pool_limit = min(max(1, int(req_retrieval_k)), self.max_reranked_candidates)
        else:
            rerank_pool_limit = 30 if (use_page_expansion or use_adaptive_k or req_retrieval_k > 20) else self.max_reranked_candidates
        telemetry.reranker_candidate_count = min(len(candidates), rerank_pool_limit)
        rerank_cache_context = {
            "corpus_scope": selected_corpus.scope_id,
            "collection": selected_corpus.collection_name,
            "source_revision": getattr(selected_corpus, "dense_revision", ""),
            "authorization_filters": filters or {},
            "rerank_config": {
                "image_mode": getattr(self, "rerank_images", "leaders"),
                "image_leaders": int(getattr(self, "rerank_image_leaders", 5)),
                "min_text_chars": int(self._RERANK_MIN_TEXT_CHARS),
                "limit": int(rerank_pool_limit),
                "bypass": reranker_bypass_mode,
            },
        }
        attachment_items = sum(1 for c in candidates if (c.get("metadata") or {}).get("attachment")) if attachment_mode else 0
        if len(candidates) <= 1 or (attachment_only and len(candidates) <= req_evidence_segments + attachment_items):
            # Every candidate will be delivered, so there is nothing to choose between.
            reranked_candidates = [dict(c) for c in candidates]
            for position, candidate in enumerate(reranked_candidates, start=1):
                candidate["rerank_rank"] = position
                candidate["rerank_status"] = "NOT_NEEDED"
            rerank_degraded, rerank_status = False, "NOT_NEEDED"
            telemetry.reranker_candidate_count = 0
        else:
            reused = None
            if route_probe:
                telemetry.route_probe = "COMPUTED"
                if getattr(self, "route_probe_reuse", False):
                    reused = self._reuse_route_probe(route_probe, candidates, rerank_pool_limit, reranker_bypass_mode)
            if reused is not None:
                reranked_candidates, rerank_degraded, rerank_status = reused, False, route_probe["status"]
                telemetry.route_probe = "REUSED"
            else:
                reranked_candidates, rerank_degraded, rerank_status = self._rerank_candidates(
                    search_query, candidates, reranker_bypass_mode, remaining_budget(), max_candidates=rerank_pool_limit,
                    cache_observation=rerank_cache_observation, cache_context=rerank_cache_context,
                )
        if attachment_items:
            # The attachment itself stays first, whatever the reranker made of it.
            reranked_candidates.sort(key=lambda c: 0 if (c.get("metadata") or {}).get("attachment") else 1)
        timings.reranking_ms = (time.time() - t_rerank) * 1000.0
        telemetry.candidate_count_after_reranking = len(reranked_candidates)
        telemetry.rerank_cache_status = str(rerank_cache_observation.get("status") or "DISABLED")
        telemetry.rerank_cache_key_sha256 = rerank_cache_observation.get("key_sha256")
        if rerank_degraded:
            telemetry.fallbacks.append("RERANKER_FALLBACK_TO_RRF")
        telemetry.rerank_status = rerank_status
        if telemetry.retrieval_trace:
            trace = telemetry.retrieval_trace
            trace["reranker"] = {
                "status": rerank_status,
                "input_candidate_ids": [canonical_candidate_id(c) for c in candidates[:rerank_pool_limit]],
                "input_count": min(len(candidates), rerank_pool_limit),
                "truncated_before_reranker_ids": [
                    canonical_candidate_id(c) for c in candidates[rerank_pool_limit:]
                ],
                "output_candidate_ids": [canonical_candidate_id(c) for c in reranked_candidates],
                "output_ranks": {
                    canonical_candidate_id(c): int(c.get("rerank_rank") or index)
                    for index, c in enumerate(reranked_candidates, start=1)
                },
                "output_scores": {
                    canonical_candidate_id(c): {
                        "rerank_score": round(float(c.get("rerank_score", 0.0)), 8),
                        "rerank_text_score": (
                            round(float(c["rerank_text_score"]), 8)
                            if c.get("rerank_text_score") is not None else None
                        ),
                    }
                    for c in reranked_candidates
                },
            }
        check_deadline()

        if normalized_plan:
            reranked_candidates = prioritize_required_modalities(
                reranked_candidates,
                normalized_plan["requested_modalities"],
                normalized_plan["max_candidates"],
            )

        selection_candidates = (
            build_text_selection_pool(reranked_candidates, candidates)
            if m27_text_recovery_active
            else reranked_candidates
        )

        if replay_ids:
            available_ids = {canonical_candidate_id(candidate) for candidate in reranked_candidates}
            missing_ids = [candidate_id for candidate_id in replay_ids if candidate_id not in available_ids]
            if missing_ids:
                telemetry.evidence_replay = {
                    **telemetry_replay,
                    "status": "REJECTED_MISSING_CANDIDATE",
                    "missing_ids": missing_ids,
                }
                raise CorpusScopeError(
                    f"evidence replay candidate(s) are absent from this arm's authorized reranked pool: {missing_ids}",
                    "EVIDENCE_REPLAY_CANDIDATE_MISSING",
                )
            telemetry.evidence_replay = {
                **telemetry_replay,
                "status": "APPLIED",
                "available_candidate_count": len(available_ids),
            }

        # A question the searched corpus has nothing for is declined here
        # rather than answered from whatever items scored highest.
        floor = self._relevance_floor(selected_corpus, route, corpus_scope, attachment_mode, source_context, retrieval_only)
        if floor is not None and rerank_status in ("APPLIED", "APPLIED_PARTIAL"):
            # The image pass rescales the leaders' scores; either judgement counts.
            best = max(
                (max(float(c.get("rerank_score") or 0.0), float(c.get("rerank_text_score") or 0.0)) for c in reranked_candidates),
                default=0.0,
            )
            telemetry.best_relevance = round(best, 4)
            if best < floor:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                telemetry.citation_verifier_status = "NOT_RELEVANT_TO_CORPUS"
                record_state(RequestLifecycleState.ABSTAINED, {"reason": "No relevant evidence", "best_relevance": best, "floor": floor})
                return self._build_abstention_response(
                    req_id, query,
                    f"Nothing in the searched collection ({selected_corpus.scope_id}) is relevant to this question.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.NO_RETRIEVAL_EVIDENCE,
                )

        # ---------------------------------------------------------------------
        # 6. State: ASSEMBLING_EVIDENCE (Bounded Diversity Packaging)
        # ---------------------------------------------------------------------
        t_ev = time.time()
        record_state(RequestLifecycleState.ASSEMBLING_EVIDENCE)

        # Determine effective evidence budget
        if use_audio_adaptive_budget and route == ProductionRoute.MINICPM_AUDIO:
            computed_budget, budget_reason = evaluate_audio_evidence_budget(
                reranked_candidates,
                default_budget=req_evidence_segments,
                expanded_budget=min(10, self.max_evidence_segments * 2),
            )
            target_evidence_budget = computed_budget
            telemetry.adaptive_budget_triggered = computed_budget > req_evidence_segments
            telemetry.adaptive_budget_reason = budget_reason
        elif use_adaptive_budget and route == ProductionRoute.QWEN_TEXT:
            computed_budget, budget_reason = evaluate_adaptive_evidence_budget(search_query, reranked_candidates)
            target_evidence_budget = computed_budget
            telemetry.adaptive_budget_triggered = (computed_budget > 5)
            telemetry.adaptive_budget_reason = budget_reason
        else:
            target_evidence_budget = req_evidence_segments
            telemetry.adaptive_budget_triggered = False
            telemetry.adaptive_budget_reason = "DISABLED"

        target_evidence_budget += attachment_items
        source_aware_selector_active = bool(
            _m16p_source_aware_selector_flag()
            and normalized_plan
            and route == ProductionRoute.QWEN_IMAGE
        )
        cross_source_selector_active = bool(
            _m16t_cross_source_selector_flag()
            and normalized_plan
            and route == ProductionRoute.QWEN_IMAGE
        )
        m27_text_selector_active = bool(m27_text_recovery_active and len(selection_candidates) > len(reranked_candidates))
        if source_aware_selector_active:
            # The intervention is intentionally request-process scoped and
            # cannot activate on ordinary traffic or on replay-fixed IDs.
            eff_evidence_selector = "source_aware"
        elif cross_source_selector_active:
            # M16-T is isolated and default-off; it only changes selection
            # after the existing fused/reranked pool has been produced.
            eff_evidence_selector = "cross_source"
        elif m27_text_selector_active:
            # M27 keeps the original retrieval channels and reranker request,
            # then exposes the bounded fusion overflow to the existing
            # deterministic source-relationship selector.
            eff_evidence_selector = "m27_cross_source_text"
        telemetry.evidence_selector = eff_evidence_selector
        telemetry.evidence_budget_requested = req_evidence_segments
        telemetry.evidence_budget_used = target_evidence_budget

        selection_diagnostics: Dict[str, Any] = {}
        if "transcript" in activated_channels and not replay_ids:
            if selected_corpus.modality == "audio":
                selection_candidates = self._add_spoken_window(selection_candidates, selected_corpus)
            selection_candidates = arrange_spoken(selection_candidates, target_evidence_budget)
        elif not normalized_plan and not replay_ids and any(c.get("mixed_corpus") for c in selection_candidates):
            selection_candidates = arrange_pictured(selection_candidates, target_evidence_budget)
        evidence_items, citations = self._assemble_evidence(
            selection_candidates,
            route,
            max_segments=(normalized_plan["reader_evidence_budget"] if normalized_plan else target_evidence_budget),
            query=search_query,
            evidence_selector=eff_evidence_selector,
            mmr_lambda=eff_mmr_lambda,
            redundancy_threshold=eff_redundancy_thresh,
            max_siblings_per_doc=eff_max_siblings,
            fixed_candidate_ids=replay_ids or None,
            required_modalities=(normalized_plan or {}).get("requested_modalities") if normalized_plan else None,
            native_image_limit=(
                _m16o_native_image_cap(self.max_image_pages)
                if os.environ.get("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", "0").strip().lower()
                in {"1", "true", "yes", "on"}
                else 1
            ),
            selection_diagnostics=selection_diagnostics,
        )
        timings.evidence_assembly_ms = (time.time() - t_ev) * 1000.0
        timings.selection_latency_ms = timings.evidence_assembly_ms
        telemetry.selection_latency_ms = timings.evidence_assembly_ms
        telemetry.evidence_budget_used = len(evidence_items)
        if selection_diagnostics:
            telemetry.evidence_selection_diagnostics = dict(selection_diagnostics)
        telemetry.evidence_candidate_ids = [str(e.candidate_id) for e in evidence_items]
        media_status_counts: Dict[str, Dict[str, int]] = {}
        for item in evidence_items:
            observed = (item.metadata or {}).get("media_integrity") or {}
            for modality_name in ("image", "audio", "video", "frames"):
                state = observed.get(modality_name) or {}
                authorization = str(state.get("authorization", "NOT_DECLARED"))
                availability = str(state.get("availability", "NOT_PRESENT"))
                if authorization == "DENIED" or availability == "MISSING":
                    reason = str(state.get("reason_code") or (
                        "MEDIA_OUTSIDE_ALLOWED_ROOTS" if authorization == "DENIED" else "MEDIA_FILE_MISSING"
                    ))
                    media_status_counts.setdefault(modality_name, {}).setdefault(reason, 0)
                    media_status_counts[modality_name][reason] += 1
        telemetry.media_integrity = {
            "schema": "omni-media-integrity-summary-v1",
            "selected_evidence_count": len(evidence_items),
            "selected_media_failures": media_status_counts,
            "reader_boundary": {"status": "NOT_DISPATCHED", "provider_consumption": "UNOBSERVABLE"},
        }
        if telemetry.retrieval_trace:
            selected_ids = [str(e.candidate_id) for e in evidence_items]
            selected_set = set(selected_ids)
            reason_by_id = {
                str(item.get("candidate_id")): str(item.get("reason") or "selected")
                for item in selection_diagnostics.get("selected", [])
                if item.get("candidate_id")
            }
            excluded_reason_by_id = {
                str(item.get("candidate_id")): str(item.get("reason") or "excluded")
                for item in selection_diagnostics.get("excluded", [])
                if item.get("candidate_id")
            }
            removed = []
            for candidate in selection_candidates:
                cid = canonical_candidate_id(candidate)
                if cid in selected_set:
                    continue
                removed.append({
                    "candidate_id": cid,
                    "reason": excluded_reason_by_id.get(cid, "evidence_budget_or_selector"),
                })
            telemetry.retrieval_trace["evidence_selection"] = {
                "selector": eff_evidence_selector,
                "budget": int(target_evidence_budget),
                "selected_ids": selected_ids,
                "delivered_ids": selected_ids,
                "selected_reasons": reason_by_id,
                "removed": removed,
                "capacity_refusals": list(selection_diagnostics.get("capacity_refusals") or []),
            }
        if normalized_plan:
            delivered = set()
            for item in evidence_items:
                delivered.update(candidate_modalities({
                    "candidate_id": item.candidate_id,
                    "source_id": item.source_id,
                    "modality": item.modality,
                    "content": item.text,
                    "metadata": item.metadata,
                    "channel": (item.metadata or {}).get("m15b_channel"),
                }))
            telemetry.multimodal_delivered_modalities = sorted(delivered)
            missing_delivered = sorted(set(normalized_plan["requested_modalities"]) - delivered)
            if normalized_plan.get("require_all_modalities", True) and missing_delivered:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                record_state(RequestLifecycleState.ABSTAINED, {
                    "reason": "evidence selection did not preserve requested modalities",
                    "missing_modalities": missing_delivered,
                })
                return self._build_abstention_response(
                    req_id, query,
                    "The selected evidence did not preserve every requested modality.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.PARTIAL_RETRIEVAL_EVIDENCE,
                )
        telemetry.final_evidence_pages = [
            e.page_number for e in evidence_items if e.page_number is not None
        ]
        telemetry.distinct_selected_pages = len(set(e.page_number for e in evidence_items if e.page_number is not None))
        telemetry.distinct_selected_documents = len(set(str(e.source_id) for e in evidence_items if e.source_id))
        telemetry.expanded_neighbors_selected = sum(1 for e in evidence_items if e.metadata.get("expanded"))
        telemetry.mean_selected_pairwise_similarity = round(_calc_evidence_redundancy(evidence_items), 4)
        check_deadline()

        if prefer_retrieved_audio_for_reader:
            # In audio-RAG mode the attachment is a retrieval cue, never QA
            # evidence.  Only a selected corpus recording that survived the
            # existing media-root gate may be sent to MiniCPM.
            selected_audio_paths = [
                str(item.metadata.get("audio_path"))
                for item in evidence_items
                if str(item.modality).upper() == "AUDIO"
                and item.metadata.get("audio_path")
                and Path(str(item.metadata["audio_path"])).is_file()
                and self._media_in_roots(str(item.metadata["audio_path"]))
            ]
            if not selected_audio_paths:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                telemetry.citation_verifier_status = "NOT_DISPATCHED_NO_AUTHORIZED_RETRIEVED_AUDIO"
                record_state(RequestLifecycleState.ABSTAINED, {"reason": "No selected authorized corpus audio"})
                return self._build_abstention_response(
                    req_id,
                    query,
                    "No selected, authorized corpus recording was available to the audio reader.",
                    StopReason.ABSTENTION_REQUESTED,
                    AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT,
                    telemetry,
                    timings,
                    t0_total,
                )

        # If retrieval_only is set, bypass generation
        if retrieval_only:
            telemetry.rerank_status = rerank_status
            telemetry.citation_verifier_status = "NOT_APPLICABLE_RETRIEVAL_ONLY"
            telemetry.stage_ledger = self._build_stage_ledger(
                evidence_items,
                reranked_candidates,
                {c.candidate_id or c.evidence_id for c in citations},
                citation_valid=True,
            )
            record_state(RequestLifecycleState.COMPLETED, {"mode": "retrieval_only"})
            timings.request_total_ms = (time.time() - t0_total) * 1000.0
            return self._build_retrieval_only_response(
                req_id, query, evidence_items, citations, telemetry, timings, t0_total
            )

        # ---------------------------------------------------------------------
        # 7. State: GENERATING (Dispatched Reasoner :8003 vs :8004)
        # ---------------------------------------------------------------------
        t_gen = time.time()
        record_state(RequestLifecycleState.GENERATING, {"route": route.value})

        temporary_files: List[str] = []  # video excerpts, removed once the reader has answered
        try:
            answer_text, reasoner_meta = self._generate_answer(
                q_clean, route, evidence_items, remaining_budget(),
                input_image=image, input_audio=audio, input_video=video,
                prefer_retrieved_audio_for_reader=prefer_retrieved_audio_for_reader,
                context_budget_mode=effective_context_mode if use_context_budget else "E0_CURRENT",
                dispatch_ledger=dispatch_ledger,
                execution_observation=reader_execution,
                temporary_files=temporary_files,
            )
        except DispatchFenceError as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append(f"INFERENCE_DISPATCH_FENCED:{exc.code}")
            record_state(RequestLifecycleState.FAILED, {"reason": "Inference dispatch policy blocked an additional model call", "dispatch_code": exc.code})
            logger.warning("Inference dispatch fenced for request %s: %s", req_id, exc)
            # The refused call may be the second try of a reply that ran out of tokens.  Say so: nothing is wrong
            # with the model, and the incomplete reply is not released.
            cut = bool(reader_execution.get("completion_length_exhausted"))
            if cut:
                telemetry.fallbacks.append("REPLY_CUT_AT_OUTPUT_LIMIT")
            return self._build_abstention_response(
                req_id, query,
                "The reader's reply reached its length limit and the request allows no further model call, "
                "so no answer is released."
                if cut else "The request reached its authorized inference budget before a supported answer was produced.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )
        except (MiniCPMOTimeoutError, TimeoutError) as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_TIMEOUT.value
            telemetry.fallbacks.append("REASONER_TIMEOUT")
            record_state(RequestLifecycleState.TIMED_OUT, {"reason": "Reasoner timed out"})
            logger.warning("Reasoner timeout for request %s: %s", req_id, exc)
            return self._build_abstention_response(
                req_id, query, "The selected reasoner timed out before producing a grounded answer.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_TIMEOUT, telemetry, timings, t0_total,
            )
        except (MiniCPMOError, ModelUnavailableError, ConnectionError) as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append("REASONER_UNAVAILABLE")
            record_state(RequestLifecycleState.FAILED, {"reason": "Reasoner request failed"})
            logger.warning("Reasoner failure for request %s: %s", req_id, exc)
            return self._build_abstention_response(
                req_id, query, "The selected reasoner was unavailable or returned an invalid response.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )
        except Exception as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.INTERNAL_ERROR.value
            telemetry.fallbacks.append("REASONER_INTERNAL_ERROR")
            record_state(RequestLifecycleState.FAILED, {"reason": "Unexpected reasoner error"})
            logger.exception("Unexpected reasoner failure for request %s", req_id)
            return self._build_abstention_response(
                req_id, query, "The reasoner failed before producing a grounded answer.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.INTERNAL_ERROR, telemetry, timings, t0_total,
            )
        finally:
            self._remove_excerpts(temporary_files)
        timings.generation_ms = (time.time() - t_gen) * 1000.0
        sync_dispatch_telemetry()

        # Only evidence the reader was given can support or be cited.
        delivery_record = dict(reasoner_meta.get("reader_delivery") or {})
        withheld = {row["candidate_id"]: row["reason"] for row in delivery_record.get("withheld", [])}
        if delivery_record:
            record_reader_delivery(delivery_record)
            for item in evidence_items:
                if item.candidate_id in withheld:
                    item.metadata["reader_delivery"] = {"status": "WITHHELD", "reason": withheld[item.candidate_id]}
        unsent: Dict[str, List[str]] = {}
        causes: Dict[str, str] = {}
        for row in delivery_record.get("partial", []):
            unsent.setdefault(row["candidate_id"], []).append(row["reason"])
            causes.setdefault(row["candidate_id"], row["cause"])
        shortened = {row["candidate_id"]: row for row in delivery_record.get("truncated", [])}
        for item in evidence_items:
            note: Dict[str, Any] = {}
            if item.candidate_id in unsent:
                note.update(not_sent=unsent[item.candidate_id], cause=causes[item.candidate_id])
            if item.candidate_id in shortened:
                row = shortened[item.candidate_id]
                note["text_truncated"] = True
                note.update({k: row[k] for k in ("source_text_chars", "delivered_text_chars") if k in row})
            if note:
                item.metadata["reader_delivery"] = {"status": "PARTIAL", **note}
        video_items = (reasoner_meta.get("delivered_video") or {}).get("items") or []
        if video_items:
            # The retrieved segments give way to the intervals the reader was shown.
            replaced = set(reasoner_meta["delivered_video"]["replaced"])
            at = next((i for i, e in enumerate(evidence_items) if e.candidate_id in replaced), len(evidence_items))
            evidence_items = [e for e in evidence_items if e.candidate_id not in replaced]
            evidence_items[at:at] = video_items
            template = next((c for c in citations if str(c.candidate_id or c.evidence_id) in replaced), None)
            citations = [c for c in citations if str(c.candidate_id or c.evidence_id) not in replaced]
            if template is not None:
                citations += [dataclass_replace(
                    template, citation_id=item.candidate_id, evidence_id=item.evidence_id,
                    candidate_id=item.candidate_id, citation_token=item.citation_token,
                    start_timestamp=item.start_timestamp, end_timestamp=item.end_timestamp,
                ) for item in video_items]
            telemetry.evidence_candidate_ids = [str(e.candidate_id) for e in evidence_items]
        delivered_items = [e for e in evidence_items if e.candidate_id not in withheld]
        citations = [c for c in citations if str(c.candidate_id or c.evidence_id) not in withheld]
        if (
            attachment_mode and (corpus_scope is not None or document_ids) and corpus_searched
            and all(str(e.source_id) == "request_attachment" for e in delivered_items)
        ):
            telemetry.warnings.append(
                f"Nothing from corpus '{selected_corpus.scope_id}' was given to the reader; only the attachment was."
            )
        never_dispatched = answer_text == "INSUFFICIENT_EVIDENCE" and reasoner_meta.get("dispatch_count") == 0
        if reasoner_meta.get("no_readable_evidence") or never_dispatched:
            telemetry.temporal_video_handoff = dict(reasoner_meta.get("temporal_video_handoff") or {})
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "No selected evidence could be given to the reader"})
            telemetry.speech_evidence = dict(reasoner_meta.get("speech_evidence") or {})
            return self._build_abstention_response(
                req_id, query,
                "No speech was detected in the recording, so what is said in it cannot be reported."
                if telemetry.speech_evidence.get("status") == NO_SPEECH
                else "The selected evidence could not be presented to the reader.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
            )

        if reasoner_meta.get("reader_reply_empty"):
            # A reader that returned nothing failed; that is not a statement about the evidence.
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append("REASONER_EMPTY_REPLY")
            record_state(RequestLifecycleState.FAILED, {"reason": "Reasoner returned an empty reply"})
            return self._build_abstention_response(
                req_id, query, "The selected reasoner returned an empty response.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )

        telemetry.reasoner_model = reasoner_meta.get("model", "unknown")
        telemetry.reasoner_gpu = reasoner_meta.get("gpu", "unknown")
        telemetry.reader_input_fingerprint = reasoner_meta.get("reader_input_fingerprint")
        telemetry.reader_input_fingerprint_status = str(reasoner_meta.get("reader_input_fingerprint_status", "UNAVAILABLE"))
        telemetry.reader_input_fingerprint_dispatch_count = int(reasoner_meta.get("reader_input_fingerprint_dispatch_count", 0) or 0)
        telemetry.reader_dispatches = list(reasoner_meta.get("reader_dispatches") or [])
        telemetry.temporal_video_handoff = dict(reasoner_meta.get("temporal_video_handoff") or {})
        telemetry.joint_av_delivery = dict(reasoner_meta.get("joint_av_delivery") or {})
        telemetry.media_delivery = dict(reasoner_meta.get("media_delivery") or {})
        telemetry.speech_evidence = dict(reasoner_meta.get("speech_evidence") or {})
        telemetry.reader_provider_call_count = sum(
            int(item.get("provider_call_count", 0) or 0)
            for item in telemetry.reader_dispatches
        )
        if not reader_execution.get('dispatches'):
            telemetry.tokens.input_tokens = reasoner_meta.get("input_tokens", 0)
            telemetry.tokens.output_tokens = reasoner_meta.get("output_tokens", 0)
            telemetry.tokens.total_tokens = telemetry.tokens.input_tokens + telemetry.tokens.output_tokens
            if telemetry.reader_physical_dispatch_count:
                telemetry.tokens.usage_status = 'ESTIMATED' if reasoner_meta.get('tokens_estimated') else 'AVAILABLE'
        telemetry.tokens.evidence_tokens = reasoner_meta.get("evidence_tokens", 0)
        telemetry.tokens.estimated = bool(reasoner_meta.get("tokens_estimated", False))
        telemetry.gpu_seconds = reasoner_meta.get("gpu_seconds", round(timings.generation_ms / 1000.0, 3))
        telemetry.vram_process_mb = reasoner_meta.get("vram_mb", 0)
        telemetry.answer_prompt = str(reasoner_meta.get("answer_prompt") or "")
        telemetry.typed_contract = dict(reasoner_meta.get("typed_contract") or {})
        telemetry.answer_canonicalization = dict(reasoner_meta.get("answer_canonicalization") or {})
        telemetry.native_evidence_packaging = dict(reasoner_meta.get("native_evidence_packaging") or {})
        telemetry.evidence_pack_observation = dict(reasoner_meta.get("evidence_pack_observation") or {})
        serialized_image_parts = reasoner_meta.get("reader_native_image_parts_serialized")
        if reasoner_meta.get("native_route_text_only"):
            telemetry.fallbacks.append("NATIVE_ROUTE_TEXT_ONLY_FALLBACK")
            reader_boundary_status = "TEXT_ONLY"
        elif serialized_image_parts is None:
            reader_boundary_status = "PROVIDER_SERIALIZATION_UNOBSERVED"
        elif int(serialized_image_parts) == int(reasoner_meta.get("images_count", 0) or 0):
            reader_boundary_status = "NATIVE_MEDIA_SERIALIZED" if int(serialized_image_parts) else "TEXT_ONLY"
        else:
            reader_boundary_status = "PARTIAL_NATIVE_MEDIA_SERIALIZATION"
        telemetry.media_integrity["reader_boundary"] = {
            "status": reader_boundary_status,
            "application_image_parts": int(reasoner_meta.get("images_count", 0) or 0),
            "provider_bound_image_parts": serialized_image_parts,
            "candidate_ids": list(reasoner_meta.get("context_image_candidate_ids", []) or []),
            "provider_consumption": "UNOBSERVABLE",
        }
        typed_release_answer = reasoner_meta.get("_canonical_answer_for_release")
        telemetry.calculations = [
            {"expression": item["expression"], "value": item["value"]} for item in reasoner_meta.get("calculations") or []
        ]
        if reasoner_meta.get("calculation_failures"):
            # The expression could not be computed and stands in the answer as written.
            telemetry.fallbacks.append("CALCULATION_NOT_COMPUTED")
        if reasoner_meta.get("answer_reasked"):
            telemetry.fallbacks.append("ANSWER_REASKED_PLAIN")
        reply_incomplete = bool(reasoner_meta.get("reply_incomplete"))
        if reply_incomplete:
            telemetry.fallbacks.append("REPLY_CUT_AT_OUTPUT_LIMIT")
        if reasoner_meta.get("context_overflow_retries"):
            telemetry.fallbacks.append("EVIDENCE_SHORTENED_TO_FIT_CONTEXT")

        # Media telemetry
        attached_recording = media.cache.get("transcript") or {}
        telemetry.media.audio_seconds = float(attached_recording.get("duration") or reasoner_meta.get("audio_seconds", 0.0) or 0.0)
        telemetry.media.video_seconds = float(media.cache.get("video_seconds") or reasoner_meta.get("video_seconds", 0.0) or 0.0)
        telemetry.media.video_frames = reasoner_meta.get("video_frames", 0)
        telemetry.media.images_count = int(
            reasoner_meta.get("images_count", reasoner_meta.get("context_images_delivered", 0)) or 0
        )
        telemetry.context_budget_status = reasoner_meta.get("context_budget_status", telemetry.context_budget_status)
        telemetry.context_model_limit = int(reasoner_meta.get("context_model_limit", telemetry.context_model_limit) or telemetry.context_model_limit)
        telemetry.context_generation_reservation = int(reasoner_meta.get("context_generation_reservation", telemetry.context_generation_reservation) or telemetry.context_generation_reservation)
        telemetry.context_estimated_input_tokens = int(reasoner_meta.get("context_estimated_input_tokens", 0) or 0)
        telemetry.context_estimated_total_tokens = int(reasoner_meta.get("context_estimated_total_tokens", 0) or 0)
        telemetry.context_images_constructed = int(reasoner_meta.get("context_images_constructed", 0) or 0)
        telemetry.context_images_delivered = int(reasoner_meta.get("context_images_delivered", 0) or 0)
        telemetry.context_images_rejected = int(reasoner_meta.get("context_images_rejected", 0) or 0)
        telemetry.context_image_candidate_ids = list(reasoner_meta.get("context_image_candidate_ids", []) or [])
        telemetry.context_truncated_candidate_ids = list(reasoner_meta.get("context_truncated_candidate_ids", []) or [])
        telemetry.context_omitted_candidate_ids = list(reasoner_meta.get("context_omitted_candidate_ids", []) or [])
        if telemetry.reader_physical_dispatch_count and not telemetry.media_delivery:
            # Text and image routes: what the application put into the request, not what the model used.  Kept on
            # the evidence, which only an answer releases, so that an abstention names no item.
            images = {str(i) for i in telemetry.context_image_candidate_ids}
            omitted = {str(i) for i in telemetry.context_omitted_candidate_ids}
            for item in delivered_items:
                if str(item.candidate_id) not in omitted:
                    forms = [form for form, sent in (("NATIVE_IMAGE", str(item.candidate_id) in images),
                                                     ("TEXT", bool(str(item.text or "").strip()))) if sent]
                    if forms:
                        item.metadata["delivered_as"] = "+".join(forms)
        if normalized_plan:
            telemetry.modality_delivery = _modality_delivery(normalized_plan["requested_modalities"], delivered_items)
            if telemetry.modality_delivery["missing"]:
                telemetry.fallbacks.append(
                    "MODALITY_NOT_DELIVERED:" + ",".join(telemetry.modality_delivery["missing"])
                )
        check_deadline()

        # ---------------------------------------------------------------------
        # 8. State: VERIFYING (Grounding & Citation Checking)
        # ---------------------------------------------------------------------
        t_ver = time.time()
        record_state(RequestLifecycleState.VERIFYING)
        is_supported, verified_citations, ver_reason, answer_text = self._verify_answer(
            answer_text, citations, delivered_items
        )
        timings.verification_ms = (time.time() - t_ver) * 1000.0
        telemetry.citation_verifier_status = ver_reason
        cited_candidate_ids = {c.candidate_id or c.evidence_id for c in verified_citations}
        if is_supported and getattr(self, "claim_check", "off") == "shadow":
            # Reported only: are the answer's figures in the evidence it cites?
            telemetry.claim_check = check_numbers(
                answer_text,
                [e.text or "" for e in delivered_items if e.candidate_id in cited_candidate_ids],
                computed=[float(c["value"]) for c in telemetry.calculations if c.get("value") is not None],
                question=q_clean,
            )
        telemetry.stage_ledger = self._build_stage_ledger(
            evidence_items, reranked_candidates, cited_candidate_ids,
            citation_valid=is_supported,
        )
        check_deadline()

        # ---------------------------------------------------------------------
        # 9. State: COMPLETED or ABSTAINED
        # ---------------------------------------------------------------------
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings

        declined = self.honor_model_abstention and declines_to_answer(answer_text, q_clean)
        if declined:
            # The reasoner looked at the evidence and reported that it does not
            # answer the question.  Pass its explanation on as an abstention.
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
            telemetry.citation_verifier_status = f"{ver_reason}_MODEL_DECLINED"
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Reasoner reported insufficient evidence"})
            return self._build_abstention_response(
                req_id, query, strip_citations(answer_text) or "The evidence does not answer the question.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                failure_type=FailureType.EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT,
            )
        if not is_supported:
            # Kept in the server log only: an answer that cites nothing must not reach the client.
            logger.info("Request %s: answer withheld (%s): %r", req_id, ver_reason, answer_text[:500])
            telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_ANSWER.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Answer unsupported by evidence"})
            return self._build_abstention_response(
                req_id, query,
                "The reader's reply reached its length limit before it was complete, so no answer is released."
                if reply_incomplete else "The retrieved evidence was insufficient to verify an exact answer.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.UNSUPPORTED_ANSWER, telemetry, timings, t0_total
            )

        record_state(RequestLifecycleState.COMPLETED)
        telemetry.final_status = "ok"
        public_answer = release_public_answer(answer_text, telemetry.typed_contract, typed_release_answer)
        if public_answer != answer_text and telemetry.typed_contract.get("enabled") is True:
            telemetry.answer_release = {
                "mode": "TYPED_CANONICAL_VALUE",
                "citations_separate": True,
                "changed": public_answer != answer_text,
            }

        # Build Public Trace Step
        trace_step = AgentTraceStep(
            step=1,
            action=f"ROUTE_{route.value}",
            reason_code=route_reason,
            latency_ms=timings.request_total_ms,
            candidates_returned=len(candidates),
            new_evidence_count=len(evidence_items),
            degraded=rerank_degraded,
        )
        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[trace_step],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=public_answer,
            citations=verified_citations,
            evidence=evidence_items,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )

    # =========================================================================
    # P26 Adaptive-K and Multi-Page Completion Logic
    # =========================================================================

    def _evaluate_adaptive_k_trigger(
        self, candidates: List[Dict[str, Any]], query: str, remaining_budget_sec: float
    ) -> Tuple[bool, str]:
        """
        P26 Adaptive-K trigger evaluation.
        Evaluates cheap observable signals from initial K=20 candidates:
        - top1_score < 0.585
        - distinct_sources_10 >= 4 and has_comparison_terms
        """
        if not candidates:
            return False, "NO_CANDIDATES"

        if remaining_budget_sec < 2.0:
            return False, "ESCALATION_SKIPPED_DEADLINE"

        top1_score = float(candidates[0].get("score", 0.0))
        sources_10 = set()
        for c in candidates[:10]:
            src = c.get("source_id") or "doc"
            sources_10.add(src)
        distinct_sources_10 = len(sources_10)

        has_comparison = bool(COMPARISON_PATTERN.search(query))

        if top1_score < 0.585:
            return True, f"LOW_TOP1_CONFIDENCE(score={top1_score:.4f}<0.585)"

        if distinct_sources_10 >= 4 and has_comparison:
            return True, f"MULTI_DOC_SCATTER(sources={distinct_sources_10}>=4,comp=True)"

        return False, "CONFIDENT_FAST_PATH"

    def _expand_document_page_neighbors(
        self,
        candidates: List[Dict[str, Any]],
        remaining_budget_sec: float,
        max_anchors: int = 5,
        corpus_scope: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        P26 Multi-Page Evidence Completion:
        For top anchor pages (up to max_anchors), inspects adjacent pages p-1 and p+1
        from the exact same source document. Never crosses document boundaries.
        Deduplicates against already present candidates.
        Returns: (merged_candidates, expansion_meta)
        """
        expansion_meta: Dict[str, Any] = {
            "anchor_pages": [],
            "expanded_pages": [],
            "expanded_candidate_count": 0,
            "status": "OK",
            "provenance_records": [],
        }

        if remaining_budget_sec < 1.5:
            expansion_meta["status"] = "EXPANSION_SKIPPED_DEADLINE"
            return candidates, expansion_meta

        if self.document_search_engine is None or self.document_search_engine.client is None:
            expansion_meta["status"] = "PAGE_EXPANSION_FAILED_NO_ENGINE"
            return candidates, expansion_meta

        client = self.document_search_engine.client
        from qdrant_client import models

        # Neighbours come from the corpus that was searched and pass the same
        # restrictions as the search, so expansion adds nothing the request
        # could not have retrieved.
        collection, restrictions, pages_only = "p11_vidore_v3_current", [], False
        excluded = None
        registry = getattr(self, "corpus_registry", None)
        if registry is not None:
            scope = registry.resolve(corpus_scope)
            collection = scope.collection_alias if scope.uses_persistent_engine else scope.collection_name
            limits = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
            if document_ids:
                limits["item_id"] = document_ids
            pages_only = bool(scope.collapse_by)
            if pages_only and "item_id" in limits:
                limits[scope.collapse_by] = limits.pop("item_id")
            if limits:
                base = self.document_search_engine._build_filter(limits)
                restrictions = list(getattr(base, "must", None) or [])
                excluded = getattr(base, "must_not", None)

        seen_doc_pages = set()
        existing_ids = set()
        for idx, c in enumerate(candidates):
            cid = str(c.get("id"))
            existing_ids.add(cid)
            src = c.get("source_id")
            pg = c.get("page")
            if src and pg is not None:
                try:
                    seen_doc_pages.add((src, int(pg)))
                except (ValueError, TypeError):
                    pass
            # Tag initial candidates with provenance
            c["anchor_page"] = pg
            c["expansion_relation"] = "SELF"
            c["expanded"] = False
            c["original_rank"] = idx + 1

        anchors = []
        for c in candidates:
            src = c.get("source_id")
            pg = c.get("page")
            if src and pg is not None:
                try:
                    pg_int = int(pg)
                    if (src, pg_int) not in [(a[0], a[1]) for a in anchors]:
                        anchors.append((src, pg_int, c))
                        if len(anchors) >= max_anchors:
                            break
                except (ValueError, TypeError):
                    pass

        expansion_meta["anchor_pages"] = [a[1] for a in anchors]
        expanded_items: List[Dict[str, Any]] = []

        try:
            for src, pg, anchor_c in anchors:
                if remaining_budget_sec < 0.5:
                    break
                for offset, rel in [(-1, "PREV_PAGE"), (1, "NEXT_PAGE")]:
                    target_page = pg + offset
                    if target_page < 1 or (src, target_page) in seen_doc_pages:
                        continue
                    seen_doc_pages.add((src, target_page))

                    neighbour_filter = models.Filter(must=restrictions + [
                        models.FieldCondition(key="source_id", match=models.MatchValue(value=src)),
                        models.FieldCondition(key="page_number", match=models.MatchValue(value=target_page))
                    ], must_not=excluded)
                    pts, _ = client.scroll(
                        collection_name=collection,
                        scroll_filter=self._with_element_type(neighbour_filter, "page" if pages_only else None),
                        limit=1,
                        with_payload=True
                    )
                    if pts:
                        pt = pts[0]
                        payload = pt.payload or {}
                        cand_id = payload.get("item_id") or str(pt.id)
                        if cand_id in existing_ids:
                            continue
                        existing_ids.add(cand_id)

                        # The same fields a retrieved page is read from.
                        item_text = (payload.get("text") or payload.get("content_text") or payload.get("ocr_text")
                                     or payload.get("asr_transcript") or "")
                        meta = dict(payload.get("metadata") or {})
                        meta["source_id"] = src
                        meta["page_number"] = target_page

                        new_cand = {
                            "id": cand_id,
                            "source_id": src,
                            "content": item_text,
                            "page": target_page,
                            "modality": "DOCUMENT_TEXT",
                            "score": float(anchor_c.get("score", 0.0)) * 0.95,
                            "image_path": payload.get("image_path"),
                            "metadata": meta,
                            "anchor_page": pg,
                            "expansion_relation": rel,
                            "expanded": True,
                            "original_rank": None,
                        }
                        expanded_items.append(self._authorize_candidate_media(new_cand))
                        expansion_meta["expanded_pages"].append(target_page)
        except Exception as e:
            logger.warning("Document page expansion exception: %s", e)
            expansion_meta["status"] = "PAGE_EXPANSION_FAILED"

        expansion_meta["expanded_candidate_count"] = len(expanded_items)
        merged = list(candidates) + expanded_items
        return merged, expansion_meta

    # =========================================================================
    # Routing Logic (Section 5 & 6)
    # =========================================================================

    def _determine_route(
        self,
        query: str,
        has_image: bool,
        has_audio: bool,
        has_video: bool,
        filters: Optional[Dict[str, Any]],
        document_ids: Optional[List[str]],
        deadline_sec: float,
    ) -> Tuple[ProductionRoute, str, List[str]]:
        """
        Determines execution route and activated retrieval channels using the
        promoted HierarchicalRouter (R4: L0 deterministic safe fast-path with L2 MiniCPM-o fallback),
        preserving full backward compatibility.
        """
        # Public task hints are used only for benchmark requests whose query
        # text is intentionally ambiguous. They carry no gold IDs, labels, or
        # ranking information and are ignored for ordinary requests.
        task_hint = self._task_hint(filters)
        hinted_routes = {
            "text_retrieval": (ProductionRoute.QWEN_TEXT, "P30C_TEXT_RETRIEVAL_HINT", ["text_dense", "bm25"]),
            "financial_table_qa": (ProductionRoute.QWEN_TEXT, "P30C_FINANCIAL_TABLE_QA_HINT", ["text_dense", "bm25"]),
            "table_qa": (ProductionRoute.QWEN_TEXT, "P30C_TABLE_QA_HINT", ["text_dense", "bm25"]),
            "visual_document_retrieval": (ProductionRoute.QWEN_IMAGE, "P30C_VISUAL_DOCUMENT_RETRIEVAL_HINT", ["visual_dense", "text_dense"]),
            "visual_document_qa": (ProductionRoute.QWEN_IMAGE, "P30C_VISUAL_DOCUMENT_QA_HINT", ["visual_dense", "text_dense"]),
            "chart_qa": (ProductionRoute.QWEN_IMAGE, "P30C_CHART_QA_HINT", ["visual_dense", "text_dense"]),
            "audio_qa": (ProductionRoute.MINICPM_AUDIO, "P30C_AUDIO_QA_HINT", ["audio_dense"]),
            "speech_asr": (ProductionRoute.ASR_QWEN, "P30C_PUBLIC_SPEECH_ASR_HINT", ["asr"]),
            "image_retrieval": (ProductionRoute.QWEN_IMAGE, "P30C_PUBLIC_IMAGE_RETRIEVAL_HINT", ["visual_dense"]),
            "native_audio_retrieval": (ProductionRoute.MINICPM_AUDIO, "P30C_PUBLIC_NATIVE_AUDIO_HINT", ["audio_dense"]),
            "video_retrieval": (ProductionRoute.MINICPM_AV, "P30C_PUBLIC_VIDEO_RETRIEVAL_HINT", ["visual_dense"]),
            "temporal_localization": (ProductionRoute.MINICPM_AV, "P30C_PUBLIC_TEMPORAL_HINT", ["visual_dense"]),
        }
        if task_hint in hinted_routes:
            return hinted_routes[task_hint]
        if getattr(self, "hierarchical_router", None) is not None:
            dec = self.hierarchical_router.route_request(
                query=query,
                has_image=has_image,
                has_audio=has_audio,
                has_video=has_video,
                document_ids=document_ids,
                filters=filters,
                remaining_deadline_sec=deadline_sec,
            )
            try:
                route_enum = ProductionRoute(dec.route.value)
            except (ValueError, KeyError):
                route_enum = ProductionRoute.QWEN_TEXT
            return route_enum, dec.reason, dec.retrieval_channels

        q_lower = query.lower()

        # Acoustic keyword patterns
        acoustic_keywords = [
            "applause", "cheering", "clapping", "alarm", "siren", "bell", "chime",
            "knocking", "door knock", "engine", "motor", "horn", "honk", "whistle",
            "screech", "music", "techno", "electronic", "melody", "soundtrack", "koto",
            "acoustic", "sound effect", "audio event", "barking", "explosion", "bang", "noise"
        ]
        # Speech semantic keyword patterns
        speech_keywords = [
            "say", "said", "saying", "speak", "speaker", "discussed", "discussion",
            "talk", "talked", "talking", "transcript", "dialogue", "speech", "mention",
            "lecture", "interview", "podcast", "comment", "announcement"
        ]
        # Visual keyword patterns
        visual_keywords = [
            "look like", "color", "appearance", "wearing", "shown", "visual", "screen",
            "clothing", "background", "visible", "display", "graphic", "chart", "table",
            "diagram", "slide", "image", "photo", "face", "gesture", "action"
        ]

        is_acoustic = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in acoustic_keywords)
        is_speech = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in speech_keywords)
        is_visual = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in visual_keywords) or has_image

        # 1. Document / Structured Table route
        if document_ids or (filters and filters.get("source_dataset") in ("beir_nfcorpus", "vidore", "finance_en")):
            return ProductionRoute.QWEN_TEXT, "DOCUMENT_CORPUS_TARGETED", ["text_dense", "bm25"]

        # 2. Combined Audio-Visual / Temporal query (has both visual and audio/speech/video)
        if (has_video or (is_visual and (is_acoustic or is_speech))) and not document_ids:
            if not self._check_minicpm_ready():
                # Fallback to Qwen visual+ASR if MiniCPM down
                return ProductionRoute.ASR_QWEN, "FALLBACK_QWEN_AV_DEGRADED", ["visual_dense", "text_dense"]
            return ProductionRoute.MINICPM_AV, "AUDIO_VISUAL_TEMPORAL_DISPATCH", ["visual_dense", "audio_dense", "text_dense"]

        # 3. Pure Image / Visual route
        if (has_image or is_visual) and not has_audio and not has_video and not is_acoustic and not is_speech:
            return ProductionRoute.QWEN_IMAGE, "IMAGE_MEDIA_ATTACHED", ["visual_dense", "text_dense"]

        # 4. Native Audio / Acoustic query
        if is_acoustic and not is_speech and not is_visual:
            # Check MiniCPM availability
            if not self._check_minicpm_ready():
                # L0 Rule: Unsupported native acoustic with MiniCPM unavailable -> safe abstention
                return ProductionRoute.ABSTAIN, "Native acoustic reasoning is unavailable as MiniCPM-o service (:8004) is offline.", []
            return ProductionRoute.MINICPM_AUDIO, "ACOUSTIC_EVENT_DISPATCH", ["audio_dense"]

        # 5. Speech semantic query
        if is_speech and not is_acoustic and not is_visual:
            return ProductionRoute.ASR_QWEN, "SPEECH_SEMANTIC_ASR_QWEN_DISPATCH", ["text_dense"]

        # 6. Ambiguity Resolution: Query MiniCPM-o router on :8004
        if self._check_minicpm_ready() and deadline_sec > 2.0:
            try:
                router_route, channels = self._call_minicpm_router(query)
                return router_route, "MINICPM_DYNAMIC_QUERY_ROUTING", channels
            except Exception as e:
                logger.warning("Dynamic router call failed: %s, falling back to deterministic QWEN_TEXT", e)

        # Default: Pure text search
        return ProductionRoute.QWEN_TEXT, "DETERMINISTIC_TEXT_FALLBACK", ["text_dense", "bm25"]

    def _call_minicpm_router(self, query: str) -> Tuple[ProductionRoute, List[str]]:
        """Invokes MiniCPM-o query-only routing prompt certified in P23A-1R."""
        prompt = (
            "You are a multimodal search query router. Analyze the user query and determine which modalities are strictly required.\n"
            "Respond ONLY with a JSON object with keys: text_required, visual_required, speech_required, native_audio_required (booleans).\n\n"
            f'Query: "{query}"\nJSON:'
        )
        res = self.minicpm.generate_text(prompt, max_new_tokens=64, temperature=0.0)
        raw_text = res.get("text", "")
        m = re.search(r"\{.*?\}", raw_text, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            is_t = bool(data.get("text_required", False))
            is_v = bool(data.get("visual_required", False))
            is_s = bool(data.get("speech_required", False))
            is_a = bool(data.get("native_audio_required", False))

            channels = []
            if is_t:
                channels.append("text_dense")
            if is_v:
                channels.append("visual_dense")
            if is_a:
                channels.append("audio_dense")
            if not channels:
                channels = ["text_dense"]

            if is_a and not is_s and not is_v:
                return ProductionRoute.MINICPM_AUDIO, channels
            elif is_v and (is_a or is_s):
                return ProductionRoute.MINICPM_AV, channels
            elif is_s and not is_a:
                return ProductionRoute.ASR_QWEN, channels
            elif is_v:
                return ProductionRoute.QWEN_IMAGE, channels

        return ProductionRoute.QWEN_TEXT, ["text_dense", "bm25"]

    def _check_minicpm_ready(self) -> bool:
        """Fast check if MiniCPM-o service is responsive."""
        try:
            base_url = getattr(self, "minicpm_base_url", "http://127.0.0.1:8004")
            req = urllib.request.Request(f"{base_url}/health", headers={"User-Agent": "HealthProbe"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    # =========================================================================
    # Retrieval & RRF Fusion (Section 10)
    # =========================================================================

    # =========================================================================
    # Attached media as evidence
    # =========================================================================

    def _default_corpus_answers(
        self, query: str, corpus_scope: Optional[str], document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]], corpus: Any, deadline_sec: float,
        keep: Optional[Dict[str, Any]] = None, routing_query: Optional[str] = None,
    ) -> bool:
        """For a text-only question the keyword rules would send away from the
        document corpus (or cannot place): does that corpus hold evidence?

        Checked only when the corpus has a relevance floor.  One search and a
        text-only rerank (about 0.3 s) instead of the model router, which waits
        behind every audio request.  MMR_ROUTE_BY_RELEVANCE=0 turns it off.
        ``keep`` (request-local) receives the pool and its ranking so the
        request can use them instead of reranking the same pool again.
        ``query`` is the search text; ``routing_query`` (default: the same)
        is what the keyword rules read.
        """
        if os.environ.get("MMR_ROUTE_BY_RELEVANCE", "1").strip().lower() in ("0", "false", "no"):
            return False
        floor = getattr(corpus, "min_relevance", None)
        keyword_rules = getattr(getattr(self, "hierarchical_router", None), "l0", None)
        if floor is None or keyword_rules is None or document_ids:
            return False
        l0_class = keyword_rules.evaluate(query=routing_query or query, filters=filters)[0]
        if l0_class == L0Class.L0_TEXT_ONLY:
            return False  # already routed to the documents
        try:
            pool = self._retrieve_document_candidates(query, None, filters, top_k=self.max_retrieval_candidates, corpus_scope=corpus_scope)
            ranked, degraded, status = self._rerank_candidates(query, pool, "off", min(deadline_sec, 10.0), image_mode="none")
        except Exception as exc:
            logger.warning("Corpus relevance check failed: %s", exc)
            return False
        if degraded or status not in ("APPLIED", "APPLIED_PARTIAL"):
            return False
        if keep is not None:
            keep.update({
                "pool_ids": [canonical_candidate_id(c) for c in pool[: self.max_reranked_candidates]],
                "ranked": ranked, "status": status, "limit": self.max_reranked_candidates,
            })
        return max((float(c.get("rerank_score") or 0.0) for c in ranked), default=0.0) >= floor

    def _answer_tokens(self, prompt_kind: str, citation_tokens: Sequence[str]) -> int:
        """Longest reply the reasoner may write for this prompt.

        The cap is for the answer.  A reply is withheld when it is cut off
        before its closing citation, and a long citation ID takes tokens that
        the answer then lacks; so the cap grows by the tokens two citations
        need beyond a 12-character ID (``vidore_10``), which costs nothing for
        IDs that short.
        """
        cap = answer_prompts.MAX_TOKENS[prompt_kind]
        if citation_tokens:
            average = sum(len(t) for t in citation_tokens) / len(citation_tokens)
            cap += min(48, max(0, math.ceil(2 * (average - 14) / 3)))  # 14 = the ID plus its brackets
        return min(self.max_generation_tokens, cap)

    @staticmethod
    def _query_language(corpus: Any) -> Optional[str]:
        """The language a question is searched in for this corpus, or None to search it as asked."""
        override = os.environ.get("MMR_QUERY_LANGUAGE", "").strip().lower()
        if override:
            return None if override in ("off", "0", "none") else override
        return getattr(corpus, "query_language", None)

    def _reuse_route_probe(
        self, probe: Dict[str, Any], candidates: List[Dict[str, Any]], pool_limit: int, reranker_bypass_mode: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """The routing probe's ranking, when this request would rerank exactly the same pool the same way.

        Reused only when the pool holds the same candidates in the same order,
        the pool size and bypass mode match, and the request's rerank would
        also be text-only.  Otherwise None and the request reranks as usual.
        """
        if (
            not probe or reranker_bypass_mode != "off" or pool_limit != probe.get("limit")
            or getattr(self, "rerank_images", "leaders") != "none"
            or [canonical_candidate_id(c) for c in candidates[:pool_limit]] != probe.get("pool_ids")
        ):
            return None
        by_id = {canonical_candidate_id(c): c for c in candidates[:pool_limit]}
        reused = []
        for ranked in probe["ranked"]:
            candidate = dict(by_id[canonical_candidate_id(ranked)])
            candidate.update({k: v for k, v in ranked.items() if k.startswith("rerank_")})
            reused.append(candidate)
        return reused

    def _relevance_floor(
        self, corpus: Any, route: "ProductionRoute", corpus_scope: Optional[str],
        attachment_mode: bool, source_context: Optional[Dict[str, Any]], retrieval_only: bool,
    ) -> Optional[float]:
        """The reranker score a candidate must reach for the corpus to count as answering.

        Applies only when the evidence comes from the corpus itself: not to
        attachments, caller-supplied evidence or retrieval-only requests, and
        only on the routes that search the document corpus.
        MMR_RELEVANCE_FLOOR overrides the registry for every corpus; 0 turns
        the check off.
        """
        if attachment_mode or source_context or retrieval_only:
            return None
        searches_corpus = route == ProductionRoute.QWEN_TEXT or (
            corpus_scope is not None and route == ProductionRoute.QWEN_IMAGE
            and corpus.modality in ("visual_document_page", "text_and_visual_documents")
        )
        if not searches_corpus:
            return None
        override = os.environ.get("MMR_RELEVANCE_FLOOR", "").strip()
        if override:
            value = float(override)
            return value if value > 0 else None
        return getattr(corpus, "min_relevance", None)

    def _attachment_too_long(self, media: RequestMedia) -> Optional[AttachmentError]:
        """The reason an attached recording or video is refused for its length, if it is.

        The length is read from the file header, before anything is decoded.
        """
        limits = getattr(self, "max_attached_seconds", None) or {}
        for kind in ("audio", "video"):
            limit = float(limits.get(kind) or 0.0)
            if limit <= 0 or media.get(kind) is None:
                continue
            seconds = media_duration_seconds(media.local_path(kind))
            media.cache[f"{kind}_seconds"] = seconds
            if seconds is not None and seconds > limit:
                return AttachmentError(
                    MEDIA_TOO_LONG,
                    f"The attached {kind} is {seconds:.0f} s long; this server accepts up to {limit:.0f} s per request.",
                )
        return None

    def _inspect_attached_recording(self, media: RequestMedia, transcription_request: bool, query: str = "") -> List[Any]:
        """Measure the attached recording and transcribe it when that is needed.

        A cheap probe gives its length and how much of it is speech.  It is
        transcribed when the caller asked for the transcript, when it is a
        long spoken recording (too long for the audio model to hear in one
        piece), or when it is the spoken soundtrack of a video (the video
        model is only shown frames).  Returns the transcript chunks to use as
        evidence; details are kept on ``media.cache["transcript"]``.
        """
        kind = "audio" if media.get("audio") is not None else "video"
        path = media.local_path(kind)
        started = time.time()
        duration = speech_seconds = None
        try:
            from src.audio import probe_speech

            probe = probe_speech(path)
            duration, speech_seconds = probe.get("duration"), probe.get("speech_seconds")
        except Exception as exc:
            logger.warning("Could not inspect the attached %s: %s", kind, exc)
        dominant = speech_dominates(duration, speech_seconds)
        long_recording = bool(duration and duration > getattr(self, "audio_direct_seconds", 30.0))

        from src.gateway.minicpm_budget import current_budget
        budget = current_budget()
        asks_about_sound = bool(L0DeterministicRouter.ACOUSTIC_PATTERN.search(query)) and not bool(L0DeterministicRouter.SPEECH_PATTERN.search(query))
        # Reserve the possible native fallback as well: empty ASR can route
        # long spoken audio back to the native reader. Never spend that slot
        # before the branch is known. Qwen-only release cancels it unused.
        if budget is not None and not transcription_request:
            endpoint = '/generate_audio'
            if kind == 'video':
                endpoint = '/v1/chat/completions' if os.environ.get('MMR_NATIVE_JOINT_AV', '0').lower() in {'1','true','yes','on'} else '/generate_video'
            conditional = kind == 'audio' and dominant and long_recording and not asks_about_sound
            budget.final(endpoint, kind='conditional_native_fallback' if conditional else 'native_reader')

        chunks: List[Any] = []
        status = "NOT_TRANSCRIBED"
        if transcription_request or (dominant and (long_recording or kind == "video")):
            try:
                from src.audio import transcribe_audio_path

                chunks, status = transcribe_audio_path(
                    path, media.get(kind).name, retry_without_vad=transcription_request,
                )
            except Exception as exc:
                if budget is not None:
                    raise
                status = f"ASR failed: {exc}"
                logger.warning("Transcription of the attached %s failed: %s", kind, exc)
        spoken = [
            chunk for chunk in chunks
            if (getattr(chunk, "metadata", None) or {}).get("chunker") != "audio_status_fallback"
            and str(getattr(chunk, "text", "") or "").strip()
        ]
        media.cache["transcript"] = {
            "kind": kind,
            "chunks": spoken,
            "status": status,
            "duration": duration,
            "speech_seconds": speech_seconds,
            "speech_dominant": dominant,
            "long_recording": long_recording,
            "asr_ms": (time.time() - started) * 1000.0,
        }
        return spoken

    @staticmethod
    def _unsearchable_corpus(corpus: Any, corpus_scope: Optional[str]) -> str:
        """Why a request with an attachment cannot search the collection it names, and what to do instead."""
        if corpus_scope is None:
            return ("document_ids cannot be searched beside an attachment: select the corpus with corpus_scope, "
                    "or leave out document_ids")
        if corpus.modality == "audio":
            return (f"corpus '{corpus.scope_id}' holds recordings: set request_options.prefer_retrieved_audio_for_reader "
                    "to search it with an attached recording, or leave out corpus_scope to ask about the attachment")
        return (f"corpus '{corpus.scope_id}' ({corpus.modality}) cannot be searched with this attachment: leave out "
                "the attachment to ask the corpus, or corpus_scope to ask about the attachment")

    def _route_for_attachments(
        self,
        query: str,
        media: RequestMedia,
        route: ProductionRoute,
        reason: str,
    ) -> Tuple[ProductionRoute, str]:
        """Choose the route from what is attached rather than from query keywords."""
        has_image = media.get("image") is not None
        has_audio = media.get("audio") is not None
        has_video = media.get("video") is not None
        if has_video:
            return ProductionRoute.MINICPM_AV, "ATTACHED_VIDEO"
        if has_audio and not has_image:
            # The audio model hears speech and other sounds alike, so a
            # recording it can take in one piece goes straight to it.  A long
            # spoken recording is answered from its transcript instead, unless
            # the question is about the sounds rather than the words.
            transcript = media.cache.get("transcript") or {}
            asks_about_sound = bool(L0DeterministicRouter.ACOUSTIC_PATTERN.search(query)) and not bool(
                L0DeterministicRouter.SPEECH_PATTERN.search(query)
            )
            if transcript.get("chunks") and transcript.get("long_recording") and not asks_about_sound:
                return ProductionRoute.ASR_QWEN, "ATTACHED_AUDIO_LONG_SPEECH"
            return ProductionRoute.MINICPM_AUDIO, "ATTACHED_AUDIO"
        if has_image and not has_audio:
            return ProductionRoute.QWEN_IMAGE, "ATTACHED_IMAGE"
        return route, reason

    def _request_candidates(self, media: RequestMedia, channels: List[str]) -> List[Dict[str, Any]]:
        """Evidence candidates that come from the request itself."""
        candidates: List[Dict[str, Any]] = []
        if "attachment" in channels:
            for kind in ("image", "audio", "video"):
                item = media.get(kind)
                if item is not None:
                    candidates.append(media_candidate(item, media.local_path(kind), rank=len(candidates) + 1))
        transcript = media.cache.get("transcript") or {}
        if "asr" in channels and transcript.get("chunks"):
            kind = str(transcript.get("kind") or "audio")
            candidates.extend(transcript_candidates(transcript["chunks"], kind, media.get(kind).name))
        return candidates

    def _retrieve_candidates(
        self,
        query: str,
        route: ProductionRoute,
        channels: List[str],
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        retrieval_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        source_context: Optional[Dict[str, Any]] = None,
        media: Optional[RequestMedia] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        m27_full_fusion_pool: bool = False,
        exclude_request_media_candidates: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Collect evidence candidates from the request's attachments and from the corpus.

        ``media`` is passed only when attachments act as evidence.  Their
        candidates come first; corpus candidates follow when any corpus
        channel is active.
        """
        request_candidates = (
            self._request_candidates(media, channels)
            if media is not None and not exclude_request_media_candidates
            else []
        )
        if media is None:
            corpus_channels = list(channels)
        else:
            corpus_channels = [channel for channel in channels if channel not in ("attachment", "asr")]
        asr_ms = float(((media.cache.get("transcript") or {}).get("asr_ms") or 0.0)) if media is not None else 0.0

        if media is not None and not corpus_channels:
            return request_candidates, {"raw_count": len(request_candidates), "asr_ms": asr_ms}

        candidates, retrieval_info = self._retrieve_corpus_candidates(
            query, route, corpus_channels, document_ids, filters, deadline_sec,
            image=image, audio=audio, video=video, retrieval_k=retrieval_k,
            corpus_scope=corpus_scope, source_context=source_context,
            multi_modal_plan=multi_modal_plan,
            m27_full_fusion_pool=m27_full_fusion_pool,
        )
        if request_candidates:
            taken = {canonical_candidate_id(c) for c in request_candidates}
            candidates = request_candidates + [c for c in candidates if canonical_candidate_id(c) not in taken]
            retrieval_info["raw_count"] = retrieval_info.get("raw_count", 0) + len(request_candidates)
            retrieval_info["asr_ms"] = asr_ms
        return candidates, retrieval_info

    def _retrieve_corpus_candidates(
        self,
        query: str,
        route: ProductionRoute,
        channels: List[str],
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        retrieval_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        source_context: Optional[Dict[str, Any]] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        m27_full_fusion_pool: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes selected channel retrieval and fuses results via Reciprocal Rank Fusion (RRF k=60).
        """
        t0 = time.time()
        retrieval_info: Dict[str, Any] = {}
        target_k = retrieval_k or self.max_retrieval_candidates

        # Structured/table QA supplies the authorized source representation
        # directly.  Convert it to a bounded evidence candidate so the
        # reasoner receives the actual table/paragraph context without
        # requiring evaluator IDs or qrels in the request.
        if source_context:
            context_text = self._serialize_source_context(source_context)
            if context_text:
                digest = hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:16]
                return [{
                    "id": f"request_context_{digest}",
                    "candidate_id": f"request_context_{digest}",
                    "source_id": "authorized_request_context",
                    "content": context_text,
                    "modality": "TEXT",
                    "score": 1.0,
                    "first_stage_rank": 1,
                    "first_stage_ranks": {"source_context": 1},
                    "first_stage_scores": {"source_context": 1.0},
                    "retrieval_tracks": ["source_context"],
                    "channel": "source_context",
                    "metadata": {
                        "source_context": True,
                        "source_context_component_summary": self._source_context_component_summary(source_context),
                    },
                }], {"text_ms": (time.time() - t0) * 1000.0, "raw_count": 1}

        if multi_modal_plan:
            return self._retrieve_multimodal_plan(
                query=query,
                plan=multi_modal_plan,
                filters=filters,
                deadline_sec=deadline_sec,
                image=image,
                audio=audio,
                video=video,
            )

        # An explicitly authorized visual-document scope uses the normal
        # document hybrid retrieval machinery, then dispatches the selected
        # page image to Qwen.  It remains isolated from the media benchmark
        # collections used by the default multimodal router.
        scoped_visual = False
        if corpus_scope is not None:
            scoped_visual = self.corpus_registry.resolve(corpus_scope).modality == "visual_document_page"
        if scoped_visual:
            t_t0 = time.time()
            candidates = self._retrieve_document_candidates(
                query, document_ids, filters, top_k=target_k, corpus_scope=corpus_scope,
                m27_full_fusion_pool=m27_full_fusion_pool,
            )
            retrieval_info["visual_ms"] = (time.time() - t_t0) * 1000.0
            retrieval_info["raw_count"] = len(candidates)
            retrieval_info["retrieval_trace"] = dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
            return candidates, retrieval_info

        # If document query on existing index
        if route == ProductionRoute.QWEN_TEXT:
            # Document retrieval path over certified collection
            t_t0 = time.time()
            candidates = self._retrieve_document_candidates(
                query, document_ids, filters, top_k=target_k, corpus_scope=corpus_scope,
                m27_full_fusion_pool=m27_full_fusion_pool,
            )
            retrieval_info["text_ms"] = (time.time() - t_t0) * 1000.0
            retrieval_info["raw_count"] = len(candidates)
            retrieval_info["retrieval_trace"] = dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
            return candidates, retrieval_info

        # Multimodal media retrieval path
        channel_hits: Dict[str, List[Dict[str, Any]]] = {}

        # 1. Text / Transcript Channel
        if "scoped_text" in channels:
            if corpus_scope is None:
                raise CorpusScopeError("scoped text retrieval requires an explicit text corpus scope", "CORPUS_MODALITY_MISMATCH")
            t_t = time.time()
            channel_hits["scoped_text"] = self._retrieve_scoped_text_channel(
                query,
                corpus_scope,
                filters=filters,
                top_k=target_k,
                document_ids=document_ids,
            )
            retrieval_info["text_ms"] = (time.time() - t_t) * 1000.0

        if "text_dense" in channels or "bm25" in channels:
            t_t = time.time()
            channel_hits["text"] = self._retrieve_media_text_channel(query, top_k=target_k)
            retrieval_info["text_ms"] = (time.time() - t_t) * 1000.0

        # Attached speech audio uses the existing Whisper adapter. Native
        # acoustic queries intentionally remain on the P29A CLAP path.
        if "asr" in channels and audio:
            t_asr = time.time()
            channel_hits["asr"] = self._retrieve_asr_candidates(audio, query, top_k=target_k, retrieval_info=retrieval_info)
            retrieval_info["asr_ms"] = (time.time() - t_asr) * 1000.0

        # 2. Visual Channel
        if "visual_dense" in channels:
            t_v = time.time()
            channel_hits["visual"] = self._retrieve_media_visual_channel(
                query, image=image, video=video, filters=filters, corpus_scope=corpus_scope, top_k=target_k
            )
            retrieval_info["visual_ms"] = (time.time() - t_v) * 1000.0

        # 3. Native Audio Channel
        if "audio_dense" in channels:
            t_a = time.time()
            channel_hits["audio"] = self._retrieve_media_audio_channel(
                query, audio=audio, top_k=target_k, filters=filters, corpus_scope=corpus_scope,
                retrieval_info=retrieval_info,
            )
            retrieval_info["audio_ms"] = (time.time() - t_a) * 1000.0

        # 4. Speech passages.  Last, so that sound or picture wins a tie in rank.
        if "transcript" in channels and corpus_scope is not None:
            t_s = time.time()
            channel_hits["transcript"] = self._retrieve_transcript_channel(
                query, corpus_scope, filters=filters, top_k=target_k
            )
            retrieval_info["text_ms"] = (time.time() - t_s) * 1000.0

        # 5. RRF Fusion across activated channels (k=60)
        t_f = time.time()
        fused_candidates = self._rrf_fusion(channel_hits, k=60)
        retrieval_info["fusion_ms"] = (time.time() - t_f) * 1000.0

        total_raw = sum(len(hits) for hits in channel_hits.values())
        retrieval_info["raw_count"] = total_raw

        return fused_candidates[:target_k], retrieval_info

    @staticmethod
    def _multimodal_filters(
        filters: Optional[Dict[str, Any]], plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge ordinary source filters without forwarding route hints."""
        merged = dict(filters or {})
        merged.update(plan.get("source_filters") or {})
        merged.pop("p30c_task", None)
        return merged

    @staticmethod
    def _annotate_multimodal_candidate(
        candidate: Dict[str, Any], channel: str, collection: str
    ) -> Dict[str, Any]:
        """Attach M15-B provenance and explicit evidence modality coverage."""
        item = dict(candidate)
        metadata = dict(item.get("metadata") or {})
        metadata["m15b_channel"] = channel
        metadata["m15b_collection"] = collection
        metadata.setdefault("evidence_reference", str(item.get("candidate_id") or item.get("id") or ""))
        metadata.setdefault("acl_status", metadata.get("acl_status") or "inherited_from_authorized_channel")
        metadata.setdefault("license_status", metadata.get("license_status") or "preserved_from_index_or_scope")
        metadata.setdefault(
            "content_origin",
            "model_derived" if item.get("asr_transcript") and not item.get("content") else "indexed_content_origin_unverified",
        )

        modalities = {channel}
        has_text = bool(str(item.get("content") or item.get("ocr_text") or item.get("asr_transcript") or "").strip())
        has_visual = bool(item.get("image_path") or item.get("frame_paths"))
        has_video = bool(item.get("video_path") or item.get("frame_paths"))
        if channel == "visual" and has_text and has_visual:
            modalities.update(("text", "visual"))
        elif channel == "video" and has_text and has_video:
            modalities.update(("text", "video"))
        metadata["evidence_modalities"] = sorted(modalities)
        item["metadata"] = metadata
        item["channel"] = channel
        item.setdefault("retrieval_tracks", [])
        item["retrieval_tracks"] = list(dict.fromkeys([*item["retrieval_tracks"], channel]))
        return item

    def _retrieve_multimodal_plan(
        self,
        query: str,
        plan: Dict[str, Any],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run bounded existing channels and fuse only authenticated linkage.

        This is deliberately sequential: it respects the gateway's one-request
        budget, makes the call graph auditable, and avoids introducing a new
        concurrency or score-calibration policy.
        """
        started = time.time()
        channel_hits: Dict[str, List[Dict[str, Any]]] = {}
        channel_stats: Dict[str, Any] = {}
        merged_filters = self._multimodal_filters(filters, plan)
        scopes = plan.get("scopes") or {}
        default_collections = {
            "text": "p28f_text",
            "visual": "p28f_visual_docs",
            "audio": "p29a_native_audio_v1",
            "video": "eval_p3_video_v0001",
        }

        for channel in plan.get("retrieval_channels") or []:
            elapsed = time.time() - started
            if elapsed >= max(0.0, float(deadline_sec)):
                channel_stats[channel] = {"status": "SKIPPED_DEADLINE", "count": 0}
                continue
            t_channel = time.time()
            channel_k, fusion_k, m16p_enabled = m16p_retrieval_budget(plan, channel)
            try:
                scope = scopes.get(channel)
                if channel == "text":
                    if scope:
                        hits = self._retrieve_scoped_text_channel(
                            query, scope, filters=merged_filters, top_k=channel_k,
                        )
                    else:
                        hits = self._retrieve_media_text_channel(query, filters=merged_filters, top_k=channel_k)
                elif channel == "visual":
                    hits = self._retrieve_media_visual_channel(
                        query, image=image, filters=merged_filters, corpus_scope=scope, top_k=channel_k
                    )
                elif channel == "video":
                    hits = self._retrieve_media_visual_channel(
                        query, video=video or "m15b_video_query", filters=merged_filters,
                        corpus_scope=scope, top_k=channel_k,
                    )
                elif channel == "audio":
                    hits = self._retrieve_media_audio_channel(query, audio=audio, filters=merged_filters, top_k=channel_k, corpus_scope=scope)
                else:  # guarded by _normalize_multimodal_plan
                    hits = []
                collection = default_collections[channel]
                if scope:
                    try:
                        collection = self.corpus_registry.resolve(scope).collection_name
                    except Exception:
                        collection = scope
                normalized = [self._annotate_multimodal_candidate(c, channel, collection) for c in hits]
                channel_hits[channel] = normalized
                stage_trace = (
                    dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
                    if channel == "text" and _m15f_flag(M15F_TRACE_ENV)
                    else {}
                )
                channel_stats[channel] = {
                    "status": "OK",
                    "count": len(normalized),
                    "collection": collection,
                    "requested_k": int(plan.get("per_channel_k", 5)),
                    "effective_k": channel_k,
                    "m16p_modality_aware": m16p_enabled,
                    "latency_ms": round((time.time() - t_channel) * 1000.0, 2),
                    # M16-J audit-only identity trace.  Candidate IDs and
                    # ranks distinguish channel retrieval from later RRF and
                    # evidence selection without exposing source text.
                    "candidate_ids": [canonical_candidate_id(candidate) for candidate in normalized],
                    "candidate_ranks": {
                        canonical_candidate_id(candidate): index
                        for index, candidate in enumerate(normalized, start=1)
                    },
                    "candidate_scores": {
                        canonical_candidate_id(candidate): {
                            "score": round(float(candidate.get("score", 0.0)), 8),
                            "first_stage_scores": {
                                str(track): round(float(value), 8)
                                for track, value in (candidate.get("first_stage_scores") or {}).items()
                                if isinstance(value, (int, float))
                            },
                        }
                        for candidate in normalized
                    },
                    "dense_sparse_trace": stage_trace,
                }
            except (RetrievalUnavailableError, CorpusScopeError, ExecutionStopped):
                raise
            except Exception as exc:
                logger.warning("M15-B channel %s failed closed: %s", channel, exc)
                channel_hits[channel] = []
                channel_stats[channel] = {
                    "status": "FAILED_CLOSED",
                    "count": 0,
                    "error_type": type(exc).__name__,
                    "latency_ms": round((time.time() - t_channel) * 1000.0, 2),
                }

        fusion_started = time.time()
        fused = self._rrf_fusion(channel_hits, k=60)
        # RRF is rank-only.  Tie ordering is made explicit for an auditable
        # cross-channel plan without changing the historical default path.
        fused.sort(key=lambda c: (-float(c.get("rrf_score", 0.0)), canonical_candidate_id(c)))
        _, fusion_k, m16p_enabled = m16p_retrieval_budget(plan, "visual")
        fused = fused[:fusion_k]
        channel_stats["_fusion"] = {
            "status": "OK",
            "count": len(fused),
            "requested_k": int(plan.get("max_candidates", 12)),
            "effective_k": fusion_k,
            "m16p_modality_aware": m16p_enabled,
            "candidate_ids": [canonical_candidate_id(candidate) for candidate in fused],
            "candidate_ranks": {
                canonical_candidate_id(candidate): index
                for index, candidate in enumerate(fused, start=1)
            },
            "candidate_scores": {
                canonical_candidate_id(candidate): {
                    "rrf_score": round(float(candidate.get("rrf_score", 0.0)), 8),
                    "first_stage_scores": {
                        str(track): round(float(value), 8)
                        for track, value in (candidate.get("first_stage_scores") or {}).items()
                        if isinstance(value, (int, float))
                    },
                }
                for candidate in fused
            },
        }
        required = set(plan.get("requested_modalities") or ())
        covered: set[str] = set()
        for candidate in fused:
            covered.update(candidate_modalities(candidate, candidate.get("channel")))
        linked_source = linked_source_for(fused, required)
        missing = sorted(required - covered)
        if (
            bool(plan.get("require_all_modalities", True))
            and linked_source is None
            and str(plan.get("linkage_mode", "linked_source")) != "cross_source"
        ):
            missing = missing or ["linked_source"]
        info: Dict[str, Any] = {
            "fallbacks": [f"RETRIEVAL_CHANNEL_FAILED:{name}" for name, stats in channel_stats.items()
                          if stats.get("status") in ("FAILED_CLOSED", "SKIPPED_DEADLINE")],
            "raw_count": sum(len(values) for values in channel_hits.values()),
            "fusion_ms": round((time.time() - fusion_started) * 1000.0, 2),
            "multimodal_channel_stats": channel_stats,
            "multimodal_effective_fusion_k": fusion_k,
            "multimodal_covered_modalities": sorted(covered),
            "multimodal_missing_modalities": missing,
            "multimodal_linked_source_id": linked_source,
        }
        if _m15f_flag(M15F_TRACE_ENV):
            info["retrieval_trace"] = {
                "schema": "m16p-cross-source-retrieval-v1",
                "channels": {
                    channel: _retrieval_trace_rows(values)
                    for channel, values in channel_hits.items()
                },
                "fusion": _retrieval_trace_rows(fused),
            }
        return fused, info

    @staticmethod
    def _source_context_component_summary(source_context: Dict[str, Any]) -> Dict[str, Any]:
        """Return privacy-safe identities for caller-supplied context parts.

        HotpotQA's oracle request intentionally combines two supporting
        passages into one ``source_context`` candidate.  The reader contract
        must therefore expose the component count and keyed component
        identities, without copying the passages into public telemetry.
        """
        serialized = ProductionMultimodalController._serialize_source_context(source_context)
        if not serialized:
            return {"count": 0, "components": [], "identity_status": "EMPTY"}
        parts = [part.strip() for part in re.split(r"\n\n(?=Source title:\s*)", serialized) if part.strip()]
        # ``title`` is a wrapper for the supplied context, not a supporting
        # passage. The HotpotQA oracle payload then contributes one part per
        # ``Source title:`` block.
        if len(parts) > 1 and not parts[0].startswith("Source title:"):
            parts = parts[1:]
        key = os.environ.get("MMR_READER_FINGERPRINT_KEY")
        components = []
        for index, part in enumerate(parts):
            components.append({
                "index": index,
                "chars": len(part),
                "hmac_sha256": hmac.new(key.encode(), part.encode("utf-8"), hashlib.sha256).hexdigest() if key else None,
            })
        return {
            "count": len(components),
            "components": components,
            "identity_status": "RECORDED" if key else "KEY_UNCONFIGURED",
        }

    @staticmethod
    def _serialize_source_context(source_context: Dict[str, Any]) -> str:
        """Write caller-supplied evidence as plain text; drop answer-bearing metadata.

        Text before the table, the table with one row per line, then the text
        after it: the order a person reads the document in.  (A JSON dump with
        sorted keys put the closing notes first and made rows hard to follow.)
        """

        def lines(value: Any) -> List[str]:
            if value is None:
                return []
            if isinstance(value, str):
                return [value.strip()] if value.strip() else []
            if isinstance(value, dict):
                return lines(value["text"]) if "text" in value else [json.dumps(value, ensure_ascii=False)]
            if isinstance(value, (list, tuple)):
                items = list(value)
                if items and all(isinstance(item, dict) and "order" in item for item in items):
                    items = sorted(items, key=lambda item: item.get("order") or 0)
                collected: List[str] = []
                for item in items:
                    collected.extend(lines(item))
                return collected
            return [str(value)]

        def rows(value: Any) -> List[str]:
            if isinstance(value, dict) and "table" in value:
                value = value["table"]
            if not isinstance(value, (list, tuple)):
                return lines(value)
            return [
                " | ".join(str(cell).strip() for cell in row) if isinstance(row, (list, tuple)) else str(row).strip()
                for row in value
            ]

        parts: List[str] = []
        for key in ("title", "pre_text", "text", "document_text", "source_document"):
            found = lines(source_context.get(key))
            if found:
                parts.append("\n".join(found))
        table = rows(source_context.get("table")) if source_context.get("table") else []
        if table:
            parts.append("Table (one row per line, cells separated by |):\n" + "\n".join(table))
        for key in ("paragraphs", "post_text"):
            found = lines(source_context.get(key))
            if found:
                parts.append("\n".join(found))
        return "\n\n".join(parts)[:24000]

    @staticmethod
    def _build_chartqa_structured_ocr_context(image: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Build the P30O ChartQA evidence representation inside the controller.

        This is deliberately evaluation-gated by the caller. It uses the
        repository OCR adapter and returns only OCR text; no answer, qrel, or
        target identity is introduced into the runtime request.
        """
        try:
            from PIL import Image
            from src.ocr import extract_image_text

            if image.startswith("data:"):
                _, encoded = image.split(",", 1)
                image_obj = Image.open(io.BytesIO(base64.b64decode(encoded)))
            else:
                image_obj = Image.open(image)
            with image_obj:
                text, status = extract_image_text(image_obj)
            lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
            if not lines:
                # Preserve the P30N structured-OCR source-context contract even
                # when OCR returns no text.  Returning None here would let the
                # request fall through to unrelated corpus retrieval, changing
                # the generator evidence semantics under the evaluation-only
                # ChartQA flag.
                return {"text": "CHART OCR EVIDENCE:\n"}, f"OCR_EMPTY:{status}"
            structured = "CHART OCR EVIDENCE:\n" + "\n".join(f"- {line}" for line in lines)
            return {"text": structured[:18000]}, f"ENABLED:{status}"
        except Exception as exc:
            return None, f"OCR_ERROR:{type(exc).__name__}:{exc}"

    def _retrieve_asr_candidates(
        self,
        audio_path: str,
        query: str,
        top_k: int = 20,
        retrieval_info: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Transcribe attached speech audio into stable, auditable candidates."""
        try:
            from src.audio import transcribe_audio_bytes

            chunks, status = transcribe_audio_bytes(
                Path(audio_path).read_bytes(), Path(audio_path).name
            )
            candidates: List[Dict[str, Any]] = []
            for rank, chunk in enumerate(chunks, start=1):
                metadata = dict(getattr(chunk, "metadata", {}) or {})
                if metadata.get("chunker") == "audio_status_fallback":
                    logger.warning("ASR unavailable for %s: %s", audio_path, status)
                    if retrieval_info is not None:
                        retrieval_info.setdefault("fallbacks", []).append("ASR_UNAVAILABLE")
                    return []
                cid = str(getattr(chunk, "chunk_id", "") or "").strip()
                if not cid:
                    # faster-whisper chunks created by the audio adapter do
                    # not always receive a chunk_id. Preserve the transcript
                    # instead of dropping the entire ASR result; this ID is
                    # deterministic for the request asset, segment rank, and
                    # transcript text and carries no benchmark gold.
                    digest = hashlib.sha256(
                        f"{Path(audio_path).name}|{rank}|{getattr(chunk, 'text', '')}".encode("utf-8")
                    ).hexdigest()[:16]
                    cid = f"asr_{digest}"
                score = 1.0 / rank
                candidates.append({
                    "id": cid,
                    "candidate_id": cid,
                    "source_id": Path(audio_path).name,
                    "content": getattr(chunk, "text", "") or "",
                    "modality": "AUDIO_TRANSCRIPT",
                    "score": score,
                    "first_stage_rank": rank,
                    "first_stage_ranks": {"asr": rank},
                    "first_stage_scores": {"asr": score},
                    "retrieval_tracks": ["asr"],
                    "channel": "asr",
                    "metadata": {
                        **metadata,
                        "asr_status": status,
                        "query": query,
                        "transcript_text": getattr(chunk, "text", "") or "",
                    },
                })
            return candidates[:max(1, int(top_k))]
        except Exception as exc:
            logger.warning("ASR track unavailable; preserving text fallback: %s", exc)
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("ASR_UNAVAILABLE")
            return []

    def _retrieve_document_candidates(
        self,
        query: str,
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        top_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        m27_full_fusion_pool: bool = False,
        search_images: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query the real Qwen dense + BM25 Qdrant document index.

        The Qwen embedding service is the production dense query encoder.  A
        local MiniLM search is retained only as an explicit degraded fallback
        when the external embedding service is unavailable.
        """
        # The public helper historically returns only candidates. Keep that
        # contract intact while allowing the opt-in M15-F funnel trace to be
        # transferred to the enclosing retrieval-info object.
        self._m15f_last_retrieval_trace = {}
        scope = self.corpus_registry.resolve(corpus_scope)
        self._ensure_document_search_engine(scope.collection_name)

        # Public task hints select the route but are not corpus metadata
        # filters.  Applying ``p30c_task`` to Qdrant would exclude every
        # benchmark document because authorized text/video payloads do not
        # carry evaluator routing hints.
        search_filters = {
            key: value for key, value in (filters or {}).items()
            if key != "p30c_task"
        }
        if document_ids:
            search_filters["item_id"] = document_ids

        k_limit = top_k or self.max_retrieval_candidates
        m27_full_fusion_pool = bool(
            m27_full_fusion_pool
            and text_evidence_recovery_enabled()
            and scope.modality == "text"
            and not scope.collapse_by
        )
        trace_enabled = _m15f_flag(M15F_TRACE_ENV) or _m15f_flag(M15F_DEPTH_ENV)
        depth_enabled = _m15f_flag(M15F_DEPTH_ENV) and scope.modality == "visual_document_page"
        query_limit = visual_candidate_depth(k_limit, enabled=depth_enabled)
        retrieval_info: Dict[str, Any] = {}
        trace: Dict[str, Any] = {
            "schema": "m15-f-retrieval-funnel-v1",
            "optimization": "candidate_depth_20" if depth_enabled else "baseline",
            "requested_final_k": int(k_limit),
            "channel_limits": {
                "dense": int(query_limit),
                "sparse": int(query_limit),
                "elements": int(query_limit * 3),
                "final_fusion": int(query_limit),
            },
            "scope": str(scope.scope_id),
            "collection": str(scope.collection_name),
            "dense_vector": str(scope.dense_vector_name),
            "sparse_vector": str(scope.sparse_vector_name or ""),
            "sparse_weight": float(scope.sparse_weight),
            "filtering": {
                "filter_active": bool(search_filters),
                "filter_fields": sorted(str(key) for key in search_filters),
                "authorization_mode": str(scope.authorization_mode),
                "returned_candidates_are_post_filter": True,
                "filtered_out_count": "not_observable_from_qdrant_response",
            },
        }
        stage_latency: Dict[str, float] = {}
        if scope.collapse_by and "item_id" in search_filters:
            # the items of a page-and-elements corpus are filtered by the page they belong to
            search_filters[scope.collapse_by] = search_filters.pop("item_id")
        use_sparse = bool(scope.sparse_vector_name) and scope.sparse_weight > 0
        try:
            query_vector = self._embed_query(query, instruction=scope.query_instruction)
            if scope.uses_persistent_engine:
                active = self.document_search_engine.get_active_collection()
                if active != scope.collection_name:
                    raise CorpusScopeError(
                        f"Authorized scope '{scope.scope_id}' resolved alias '{scope.collection_alias}' "
                        f"to incompatible collection '{active}' (expected '{scope.collection_name}')",
                        "CORPUS_COLLECTION_MISMATCH",
                    )
                bm25 = self.document_search_engine.get_bm25_model() if use_sparse else None
            else:
                active = scope.collection_name
                bm25 = None
                if use_sparse:
                    if scope.bm25_path is None or not scope.bm25_path.exists():
                        raise CorpusScopeError(
                            f"Corpus scope '{scope.scope_id}' has no usable BM25 artifact",
                            "CORPUS_INDEX_UNAVAILABLE",
                        )
                    bm25 = self._load_bm25(scope.bm25_path)

            # A corpus of pages and their elements (tables, figures, passages) is
            # searched as two rankings, the pages and the elements, because a
            # short fragment matches a question better than a whole page does
            # and would fill the pool.  An element brings its page forward.
            kind = "page" if scope.collapse_by else None
            query_started = time.time()
            dense = self._query_qdrant(
                active, query_vector, scope.dense_vector_name, query_limit, search_filters, "dense", element_type=kind
            )
            stage_latency["dense_ms"] = round((time.time() - query_started) * 1000.0, 2)
            sparse = []
            if use_sparse:
                sparse_vec = bm25.transform_query(query)
                if sparse_vec.indices:
                    query_started = time.time()
                    sparse = self._query_qdrant(
                        active,
                        {"indices": sparse_vec.indices, "values": sparse_vec.values},
                        scope.sparse_vector_name,
                        query_limit,
                        search_filters,
                        "sparse",
                        element_type=kind,
                    )
                    stage_latency["sparse_ms"] = round((time.time() - query_started) * 1000.0, 2)
            channels: Dict[str, List[Dict[str, Any]]] = {"dense": dense, "sparse": sparse}
            weights = {"sparse": scope.sparse_weight}
            if scope.collapse_by:
                query_started = time.time()
                parts = self._query_qdrant(
                    active, query_vector, scope.dense_vector_name, query_limit * 3, search_filters, "elements", element_type="element"
                )
                channels["elements"] = _pages_of_elements(parts, scope.collapse_by)
                weights["elements"] = scope.element_weight
                stage_latency["elements_ms"] = round((time.time() - query_started) * 1000.0, 2)
            if trace_enabled:
                trace["dense"] = {
                    "enabled": True,
                    "limit": int(query_limit),
                    "candidates": _retrieval_trace_rows(dense),
                }
                trace["sparse"] = {
                    "enabled": bool(use_sparse),
                    "limit": int(query_limit),
                    "candidates": _retrieval_trace_rows(sparse),
                    "disabled_reason": None if use_sparse else "scope_sparse_weight_zero",
                }
                if scope.collapse_by:
                    trace["elements"] = {
                        "enabled": True,
                        "limit": int(query_limit * 3),
                        "candidates": _retrieval_trace_rows(parts),
                    }
            fusion_started = time.time()
            fused = self._rrf_fusion(channels, k=60, weights=weights)
            stage_latency["fusion_ms"] = round((time.time() - fusion_started) * 1000.0, 2)
            if trace_enabled:
                trace["fusion"] = {
                    "candidate_count_before_final_cutoff": len(fused),
                    "candidates": _retrieval_trace_rows(fused),
                    "truncated_candidate_ids": [
                        str(row.get("candidate_id") or row.get("id") or "") for row in fused[k_limit:]
                    ],
                }
                if m27_full_fusion_pool:
                    trace["m27_selection_pool"] = {
                        "policy": "full_existing_fusion_pool_v1",
                        "candidate_count": min(20, len(fused)),
                        "candidate_ids": [
                            str(row.get("candidate_id") or row.get("id") or "")
                            for row in fused[:20]
                        ],
                    }
            if scope.collapse_by:
                resolve_started = time.time()
                fused = self._resolve_to_parents(fused[:query_limit], active, search_filters)
                stage_latency["parent_resolution_ms"] = round((time.time() - resolve_started) * 1000.0, 2)
            # M27 retains only the candidates already present in the existing
            # top-10 dense/sparse channel union. It adds no search channel or
            # query and leaves the default final-K cut unchanged.
            final = fused[:20] if m27_full_fusion_pool else fused[:query_limit]
            if search_images and not scope.collapse_by and scope.modality in _PICTURE_AND_TEXT_CORPORA:
                final = self._add_image_candidates(final, active, query_vector, scope, search_filters)
            if trace_enabled:
                trace["stage_latency_ms"] = stage_latency
                trace["final_retrieval"] = {
                    "candidate_count": len(final),
                    "candidates": _retrieval_trace_rows(final),
                }
                self._m15f_last_retrieval_trace = trace
                retrieval_info["retrieval_trace"] = trace
            return final
        except ExecutionStopped:
            raise
        except Exception as exc:
            # A contract/authorization/index mismatch is never allowed to
            # silently fall back to another corpus, even for the historical
            # default path.  Only transport/model failures may use the legacy
            # degraded MiniLM fallback where the scope explicitly permits it.
            if isinstance(exc, CorpusScopeError) or not scope.allow_degraded_fallback:
                logger.error("Scoped corpus retrieval failed without fallback: %s", exc)
                raise
            logger.warning("Qwen document retrieval unavailable; using explicit degraded local fallback: %s", exc)
            try:
                hits = self.document_search_engine.search_hybrid(
                    query=query, top_k=k_limit, filters=search_filters if search_filters else None
                )
                return [self._chunk_to_candidate(h.chunk, float(h.score), "local_degraded") for h in hits]
            except Exception as fallback_exc:
                logger.error("Document retrieval fallback failed: %s", fallback_exc)
                raise RetrievalUnavailableError.from_exception(fallback_exc, "document_fallback", scope.collection_name) from fallback_exc

    def _retrieve_media_text_channel(
        self, query: str, top_k: int = 20, filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        index_filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        return self._retrieve_qdrant_media(query, "p28f_text", "text_dense", top_k=top_k, filters=index_filters)

    def _retrieve_scoped_text_channel(
        self,
        query: str,
        corpus_scope: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve a text/table channel from an explicitly authorized scope.

        This is used only by an opt-in M16-J evaluation plan. It reuses the
        production document dense+sparse retrieval implementation and keeps
        the scope's Qdrant collection and payload authorization contract; the
        historical default text channel remains ``p28f_text``.
        """
        scope = self.corpus_registry.resolve(corpus_scope)
        if scope.modality not in {"text", "text_and_visual_documents"}:
            raise CorpusScopeError(
                f"scope '{corpus_scope}' is not a text/table retrieval scope",
                "CORPUS_MODALITY_MISMATCH",
            )
        index_filters = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
        candidates = self._retrieve_document_candidates(
            query,
            document_ids,
            index_filters,
            top_k=top_k,
            corpus_scope=corpus_scope,
            search_images=False,  # this is a plan's text channel; pictures have a channel of their own
        )
        normalized: List[Dict[str, Any]] = []
        for candidate in candidates:
            item = dict(candidate)
            metadata = dict(item.get("metadata") or {})
            metadata["m15b_channel"] = "text"
            metadata["m15b_collection"] = scope.collection_name
            metadata["evidence_modalities"] = ["text"]
            metadata.setdefault("evidence_reference", str(item.get("candidate_id") or item.get("id") or ""))
            metadata.setdefault("acl_status", "inherited_from_authorized_channel")
            metadata.setdefault("license_status", "preserved_from_index_or_scope")
            item["metadata"] = metadata
            item["channel"] = "text"
            item["retrieval_tracks"] = list(dict.fromkeys([*(item.get("retrieval_tracks") or []), "text"]))
            normalized.append(item)
        return normalized

    def _retrieve_transcript_channel(
        self,
        query: str,
        corpus_scope: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """The recognised speech of one audio or video corpus, searched as text."""
        scope = self.corpus_registry.resolve(corpus_scope)
        if not scope.transcript_vector_name:
            return []
        index_filters = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
        return self._retrieve_qdrant_media(
            query, scope.collection_name, "transcript", top_k=top_k,
            vector_name=scope.transcript_vector_name, filters=index_filters,
        )

    def _retrieve_media_visual_channel(
        self,
        query: str,
        image: Optional[str] = None,
        video: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        corpus_scope: Optional[str] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        task_hint = self._task_hint(filters)
        index_filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        if corpus_scope:
            scoped = self.corpus_registry.resolve(corpus_scope)
            if scoped.modality in {"image", "video"}:
                return self._retrieve_qdrant_media(
                    query, scoped.collection_name, "scoped_visual", image=image,
                    top_k=top_k, vector_name=scoped.dense_vector_name, filters=index_filters,
                    instruction=scoped.query_instruction,
                )
        if video or task_hint in {"video_retrieval", "temporal_localization"}:
            collection = "eval_p3_video_v0001"
            return self._retrieve_qdrant_media(query, collection, "video_dense", top_k=top_k, filters=index_filters)
        if task_hint == "image_retrieval":
            collection = "eval_p3_images_v0001"
        else:
            collection = "p28f_general_multimodal" if image else "p28f_visual_docs"
        return self._retrieve_qdrant_media(query, collection, "visual_dense", image=image, top_k=top_k, filters=index_filters)

    def _retrieve_media_audio_channel(
        self,
        query: str,
        audio: Optional[str] = None,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        corpus_scope: Optional[str] = None,
        retrieval_info: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        selected_collection = self.native_audio.collection
        # Validate the selected scope outside the availability fallback.  A
        # mismatched isolated scope must never silently query p28f_audio (a
        # different vector contract and authorization surface).
        if corpus_scope is not None:
            scoped = self.corpus_registry.resolve(corpus_scope)
            if scoped.modality != "audio":
                raise CorpusScopeError(f"corpus scope '{corpus_scope}' is not an audio scope", "CORPUS_MODALITY_MISMATCH")
            prototype_audio_scope = scoped.serving_role == "prototype_ingested_corpus"
            if scoped.collection_name != self.native_audio.collection and not prototype_audio_scope:
                raise CorpusScopeError(
                    "selected audio scope does not match the configured native audio collection", "CORPUS_COLLECTION_MISMATCH"
                )
            if getattr(scoped, "dense_vector_name", None) != "audio_native" or getattr(scoped, "dense_dim", None) != 512:
                raise CorpusScopeError(
                    "selected audio scope does not match the native audio vector contract", "CORPUS_COLLECTION_MISMATCH"
                )
            # Equal dimensions do not make vectors comparable: the scope must
            # declare the encoder and revision that serve the query.
            if (
                getattr(scoped, "dense_model", None) != NativeAudioRetriever.MODEL_ID
                or getattr(scoped, "dense_revision", None) != NativeAudioRetriever.MODEL_REVISION
            ):
                raise CorpusScopeError(
                    f"audio scope '{corpus_scope}' does not match the configured native audio encoder",
                    "CORPUS_AUDIO_CONTRACT_UNSUPPORTED",
                )
            selected_collection = scoped.collection_name
            if filters:
                raise CorpusScopeError("Native audio cannot enforce the requested source filters", "CORPUS_FILTER_UNSUPPORTED")
        # Only the historical unscoped path permits the indexed fallback.
        # Keep it outside the native try: failure here must not dispatch twice.
        if filters:
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("LEGACY_AUDIO_FILTERED_SCOPE:p28f_audio")
            return self._retrieve_qdrant_media(query, "p28f_audio", "audio_dense", top_k=top_k, filters=filters)
        try:
            collection = selected_collection
            if audio and not audio.startswith("data:") and Path(audio).exists():
                if collection == self.native_audio.collection:
                    return self.native_audio.search_audio(audio, top_k=top_k)
                return self.native_audio.search_audio(audio, top_k=top_k, collection_name=collection)
            if collection == self.native_audio.collection:
                return self.native_audio.search_text(query, top_k=top_k)
            return self.native_audio.search_text(query, top_k=top_k, collection_name=collection)
        except ExecutionStopped:
            raise
        except Exception as exc:
            if corpus_scope is not None:
                raise RetrievalUnavailableError.from_exception(exc, "NativeAudio", selected_collection) from exc
            logger.warning("Native audio retrieval unavailable; using indexed multimodal audio fallback: %s", exc)
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("LEGACY_AUDIO_SCOPE_FALLBACK:p28f_audio")
            return self._retrieve_qdrant_media(query, "p28f_audio", "audio_dense", top_k=top_k, filters=filters)

    def _retrieve_qdrant_media(
        self,
        query: str,
        collection: str,
        channel: str,
        image: Optional[str] = None,
        top_k: int = 20,
        vector_name: str = "dense_multimodal",
        instruction: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        try:
            if image:
                vector = self._embed_multimodal_query(query, image)
            else:
                vector = self._embed_query(query, instruction=instruction)
            return self._query_qdrant(collection, vector, vector_name, top_k, filters, channel)
        except ExecutionStopped:
            raise
        except Exception as exc:
            logger.warning("Qdrant media retrieval failed for %s: %s", collection, exc)
            raise RetrievalUnavailableError.from_exception(exc, "media_retrieval", collection) from exc

    def _query_qdrant(
        self,
        collection: str,
        vector: Any,
        vector_name: str,
        top_k: int,
        filters: Optional[Dict[str, Any]],
        channel: str,
        element_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search one vector of ``collection``; ``element_type`` "page" or "element" restricts a corpus of pages and their elements."""
        engine = self._ensure_document_search_engine(collection)
        if isinstance(vector, dict) and "indices" in vector and "values" in vector:
            from qdrant_client import models

            vector = models.SparseVector(
                indices=list(vector["indices"]),
                values=list(vector["values"]),
            )
        q_filter = self._with_element_type(engine._build_filter(filters), element_type)
        try:
            response = engine.client.query_points(
                collection_name=collection, query=vector, using=vector_name,
                query_filter=q_filter, limit=max(1, int(top_k)),
                with_payload=True, with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalUnavailableError.from_exception(exc, "Qdrant", collection) from exc
        rows = []
        for rank, point in enumerate(getattr(response, "points", response), start=1):
            row = self._payload_to_candidate(
                dict(point.payload or {}), float(point.score), channel, rank,
                point_id=point.id, collection=collection,
            )
            rows.append(row)
        return rows

    def _add_image_candidates(
        self, candidates: List[Dict[str, Any]], collection: str, query_vector: Any, scope: Any,
        filters: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Give the images of a corpus that mixes them with text a bounded place in the candidate pool.

        One vector for a short passage matches a written question better than one for an image does, so passages
        and tables can fill the whole pool.  The best few images are searched on their own and put before the
        reranker, which judges them; ``arrange_pictured`` then decides whether one of them is evidence.
        """
        written = [c for c in candidates if str(c.get("modality") or "").upper() in ("TEXT", "TABLE")]
        pictured = sum(str(c.get("modality") or "").upper() == "IMAGE" for c in candidates)
        if not written or "modality" in filters:
            return candidates
        if pictured < _IMAGE_POOL:
            found = self._query_qdrant(
                collection, query_vector, scope.dense_vector_name, _IMAGE_POOL, {**filters, "modality": "IMAGE"}, "dense"
            )
            known = {canonical_candidate_id(c) for c in candidates}
            new = [c for c in found if canonical_candidate_id(c) not in known]
            if new:  # the pool stays within what the reranker reads; the lowest ranked passages make room
                candidates = candidates[: max(0, self.max_reranked_candidates - len(new))] + new
        for candidate in candidates:
            candidate["mixed_corpus"] = True
        return candidates

    def _add_spoken_window(self, candidates: List[Dict[str, Any]], scope: Any) -> List[Dict[str, Any]]:
        """Fetch the sound segment that holds most of the most relevant speech passage, when the search did not.

        One filtered read by file and time: no vector search and no model call.  If it fails the candidates are
        returned as they were.
        """
        passage = passage_without_its_sound(candidates)
        if passage is None:
            return candidates
        start, end = (value / 1000.0 for value in candidate_milliseconds(passage))
        collection = scope.collection_name
        try:
            from qdrant_client import models

            def equals(key: str, value: Any) -> Any:
                return models.FieldCondition(key=key, match=models.MatchValue(value=value))

            wanted = models.Filter(
                must=[
                    *(equals(key, value) for key, value in (getattr(scope, "required_payload", None) or {}).items()),
                    equals("source_id", passage.get("source_id")),
                    models.FieldCondition(key="start_timestamp", range=models.Range(lt=end)),
                    models.FieldCondition(key="end_timestamp", range=models.Range(gt=start)),
                ],
                must_not=[equals("evidence_kind", TRANSCRIPT_KIND)],
            )
            points, _ = self._ensure_document_search_engine(collection).client.scroll(
                collection_name=collection, scroll_filter=wanted, limit=8, with_payload=True, with_vectors=False,
            )
            windows = [
                self._payload_to_candidate(
                    dict(point.payload or {}), 0.0, "spoken_window", len(candidates) + 1,
                    point_id=point.id, collection=collection,
                )
                for point in points
            ]
        except ExecutionStopped:
            raise
        except Exception as exc:
            logger.warning("The recording segment of a speech passage could not be read: %s", exc)
            return candidates
        known = {canonical_candidate_id(c) for c in candidates}
        fuller = [w for w in windows if canonical_candidate_id(w) not in known
                  and overlap_ms(w, passage) > held_ms(candidates, passage)]
        return [*candidates, max(fuller, key=lambda w: overlap_ms(w, passage))] if fuller else candidates

    def _ensure_document_search_engine(self, collection: Optional[str] = None) -> Any:
        """Create the Qdrant-backed engine only when a retrieval path needs it."""
        engine = getattr(self, "document_search_engine", None)
        if engine is not None:
            return engine
        try:
            engine = PersistentSearchEngine(
                alias_name="p11_vidore_v3_current",
                indices_dir=runtime_indices_dir(INDICES_DIR),
            )
        except Exception as exc:
            logger.error("PersistentSearchEngine initialization failed: %s", exc)
            raise RetrievalUnavailableError.from_exception(
                exc, "Qdrant", collection or "document_search_engine"
            ) from exc
        self.document_search_engine = engine
        return engine

    @staticmethod
    def _with_element_type(q_filter: Any, element_type: Optional[str]) -> Any:
        """``q_filter`` narrowed to pages ("page") or to what is not a page ("element")."""
        if element_type is None:
            return q_filter
        from qdrant_client import models

        condition = models.FieldCondition(key="element_type", match=models.MatchValue(value="page"))
        must = list(getattr(q_filter, "must", None) or [])
        must_not = list(getattr(q_filter, "must_not", None) or [])
        if element_type == "page":
            must.append(condition)
        else:
            must_not.append(condition)
        return models.Filter(must=must or None, must_not=must_not or None)

    _blocked_media: set = set()

    def _media_in_roots(self, value: Optional[str]) -> Optional[str]:
        """A media file named in a corpus item, only when it lies inside MMR_MEDIA_ROOTS.

        The path is resolved first (``..`` and symlinks), so a stored path cannot
        reach outside the media folders.  A corpus's items are written by its
        builder, but what the gateway reads and hands to a model should not
        depend on that.  The files attached to the current request are allowed
        too: they were checked when they were loaded.  MMR_CORPUS_MEDIA_CHECK=0
        turns the check off for in-process harnesses; a served gateway refuses
        to start with it.
        """
        if not value:
            return value
        if os.environ.get("MMR_CORPUS_MEDIA_CHECK", "1").strip().lower() in ("0", "false", "no"):
            return value
        settings = getattr(self, "media_settings", None) or MediaSettings.from_env()
        try:
            real = Path(str(value)).resolve()
        except (OSError, RuntimeError):
            return None
        if settings.allows(real) or _is_request_attachment(real):
            return value
        # Do not retain or log private filesystem paths. A stable digest is
        # sufficient to suppress repeated warnings within this process.
        blocked_key = hashlib.sha256(str(value).encode("utf-8", errors="replace")).hexdigest()
        if blocked_key not in ProductionMultimodalController._blocked_media:
            ProductionMultimodalController._blocked_media.add(blocked_key)
            logger.warning("A corpus media file is outside MMR_MEDIA_ROOTS; it is not served")
        return None

    def _checked_media_reference(self, value: Optional[str]) -> Tuple[Optional[str], str]:
        """Resolve one stored media reference without retaining rejected paths."""
        if not value:
            return None, "NOT_DECLARED"
        resolved = self._resolve_media_path(value)
        approved = self._media_in_roots(resolved)
        if approved is None:
            return None, "UNAUTHORIZED"
        try:
            real = Path(approved).resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "MISSING"
        if not real.is_file():
            return None, "MISSING"
        check_disabled = os.environ.get("MMR_CORPUS_MEDIA_CHECK", "1").strip().lower() in ("0", "false", "no")
        return str(real), "AUTHORIZATION_DISABLED" if check_disabled else "AUTHORIZED"

    def _choose_checked_media_reference(
        self, references: Sequence[Tuple[str, Optional[str]]]
    ) -> Tuple[Optional[str], Dict[str, str]]:
        """Choose the first existing authorized alias and return a path-free status."""
        observations: List[Tuple[Optional[str], str, str]] = []
        for field_name, value in references:
            path, status = self._checked_media_reference(value)
            observations.append((path, status, field_name))
            if path:
                return path, {
                    "authorization": "UNVERIFIED" if status == "AUTHORIZATION_DISABLED" else "ALLOWED",
                    "availability": "PRESENT",
                    "source_field": field_name,
                }
        if any(status == "UNAUTHORIZED" for _, status, _ in observations):
            authorization, availability, reason = "DENIED", "NOT_READ", "MEDIA_OUTSIDE_ALLOWED_ROOTS"
        elif any(status == "MISSING" for _, status, _ in observations):
            authorization, availability, reason = "ALLOWED", "MISSING", "MEDIA_FILE_MISSING"
        else:
            authorization, availability, reason = "NOT_DECLARED", "NOT_PRESENT", "NO_MEDIA_REFERENCE"
        return None, {"authorization": authorization, "availability": availability, "reason_code": reason}

    def _authorize_candidate_media(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """``candidate`` with every media reference passed through the folder policy.

        Applied wherever candidates are about to be ranked or read, so that the
        policy does not depend on how a candidate was obtained (index, page
        expansion, audio search, local fallback, cache, replay).  Path aliases
        in metadata are removed; what remains is a checked, resolved path in the
        candidate itself.  A candidate that needs no change is returned as is.
        """
        metadata = dict(candidate.get("metadata") or {})
        aliases = {key: metadata.pop(key) for key in _MEDIA_PATH_METADATA_KEYS if key in metadata}
        sealed = dict(candidate)
        problems: Dict[str, Dict[str, str]] = {}
        modality = str(candidate.get("modality") or metadata.get("modality") or "").upper()

        for key in _SINGLE_MEDIA_KEYS:
            references = [(key, candidate.get(key)), (key, aliases.get(key))]
            if not any(value for _, value in references):
                continue
            path, state = self._choose_checked_media_reference(references)
            sealed[key] = path
            if path is None:
                value = str(candidate.get(key) or aliases.get(key))
                if key in ("image_path", "audio_path", "video_path"):
                    kind = key[: -len("_path")]
                elif Path(value).suffix.lower() in _IMAGE_SUFFIXES:
                    kind = "image"
                else:
                    kind = "audio" if modality == "AUDIO" else "video"
                problems[kind] = state

        for key in _FRAME_KEYS:
            frames = candidate.get(key) or aliases.get(key)
            if not frames:
                continue
            kept: List[str] = []
            refused: List[Dict[str, str]] = []
            for frame in frames:
                path, state = self._choose_checked_media_reference([("frame_path", str(frame))])
                if path:
                    kept.append(path)
                else:
                    refused.append(state)
            sealed[key] = kept
            if refused:
                denied = sum(state.get("authorization") == "DENIED" for state in refused)
                problems["frames"] = {
                    "authorization": "DENIED" if denied else "ALLOWED",
                    "availability": "PRESENT" if kept else ("NOT_READ" if denied else "MISSING"),
                    "available_count": str(len(kept)),
                    "rejected_count": str(denied),
                }

        if not aliases and not problems and all(sealed.get(key) == candidate.get(key) for key in sealed):
            return candidate
        if problems:
            integrity = dict(metadata.get("media_integrity") or {})
            integrity.update(problems)
            integrity.setdefault("provider_consumption", "UNOBSERVABLE")
            metadata["media_integrity"] = integrity
        sealed["metadata"] = metadata
        return sealed

    @staticmethod
    def _has_no_evidence_left(candidate: Dict[str, Any]) -> bool:
        """True when a candidate's media was refused or lost and it has no text to stand on."""
        integrity = (candidate.get("metadata") or {}).get("media_integrity") or {}
        if not any(_media_problem(state) for state in integrity.values()):
            return False
        if any(candidate.get(key) for key in _SINGLE_MEDIA_KEYS + _FRAME_KEYS):
            return False
        return not any(str(candidate.get(key) or "").strip() for key in _TEXT_KEYS)

    def _authorize_evidence_media(self, evidence: Sequence[SearchEvidence]) -> List[Dict[str, str]]:
        """Last check before the reader: drop any evidence path the policy refuses.

        Returns what was dropped (candidate, kind, reason) so that the request
        records it; a path that was there a moment ago is not lost in silence.
        """
        removed: List[Dict[str, str]] = []

        def approved(item: SearchEvidence, kind: str, value: Any) -> bool:
            path, status = self._checked_media_reference(str(value))
            if path is None:
                entry = {
                    "candidate_id": str(item.candidate_id), "kind": kind,
                    "reason": "MEDIA_FILE_MISSING" if status == "MISSING" else "MEDIA_OUTSIDE_ALLOWED_ROOTS",
                }
                if entry not in removed:
                    removed.append(entry)
                return False
            return True

        for item in evidence:
            if item.image_path and not approved(item, "image", item.image_path):
                item.image_path = None
                integrity = dict((item.metadata or {}).get("media_integrity") or {})
                integrity["image"] = {"authorization": "DENIED", "availability": "NOT_READ",
                                      "reason_code": removed[-1]["reason"]}
                item.metadata["media_integrity"] = integrity
            if item.frame_references:
                item.frame_references = [f for f in item.frame_references if approved(item, "frame", f)]
            metadata = item.metadata or {}
            for key in _SINGLE_MEDIA_KEYS:
                if metadata.get(key) and not approved(item, key.replace("_path", ""), metadata[key]):
                    metadata[key] = None
            for key in _FRAME_KEYS:
                if metadata.get(key):
                    metadata[key] = [f for f in metadata[key] if approved(item, "frame", f)]
        return removed

    def _resolve_to_parents(self, candidates: List[Dict[str, Any]], collection: str,
                            filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Fill in the page of each candidate that stands for one (an element that matched).

        Elements are searched so that a figure, a table or a sentence in a long
        page can bring its page forward; what is reranked, shown to the
        reasoner and cited is the whole page.  The page is read with the same
        filters as the search (document, access scope), and a candidate whose
        page those filters exclude is dropped: expanding from an element never
        reaches what the request may not see.
        """
        missing = {str(c.get("metadata", {}).get("parent_id")): c for c in candidates
                   if not c.get("content") and c.get("metadata", {}).get("parent_id")}
        if not missing:
            return candidates
        from qdrant_client import models

        engine = self.document_search_engine
        base = engine._build_filter({k: v for k, v in (filters or {}).items() if k != "parent_id"})
        must = list(getattr(base, "must", None) or []) + [
            models.FieldCondition(key="item_id", match=models.MatchAny(any=list(missing)))
        ]
        if filters and "parent_id" in filters:  # the restriction by document, applied to the page itself
            allowed = filters["parent_id"] if isinstance(filters["parent_id"], list) else [filters["parent_id"]]
            must.append(models.FieldCondition(key="item_id", match=models.MatchAny(any=allowed)))
        try:
            points, _ = engine.client.scroll(
                collection_name=collection, scroll_filter=models.Filter(must=must, must_not=getattr(base, "must_not", None)),
                limit=len(missing), with_payload=True, with_vectors=False,
            )
        except Exception as exc:  # without the pages, only what already has content is used
            logger.warning("Could not load the pages of matched elements (%s)", exc)
            return [c for c in candidates if c.get("content")]
        pages = {str((point.payload or {}).get("item_id")): point for point in points}
        resolved = []
        for candidate in candidates:
            parent = str(candidate.get("metadata", {}).get("parent_id") or "")
            if candidate.get("content") or parent not in missing:
                resolved.append(candidate)
                continue
            point = pages.get(parent)
            if point is None:
                continue  # not readable under the request's filters
            page = self._payload_to_candidate(
                dict(point.payload or {}), float(candidate.get("score", 0.0)), str(candidate.get("channel", "dense")),
                int(candidate.get("first_stage_rank") or 1), point_id=point.id, collection=collection,
            )
            for key in ("score", "first_stage_rank", "first_stage_scores", "first_stage_ranks", "retrieval_tracks", "channel",
                        "rrf_score", "rrf_rank", "dense_score", "sparse_score"):
                if key in candidate:
                    page[key] = candidate[key]
            page["metadata"] = {**page.get("metadata", {}), **{k: v for k, v in candidate["metadata"].items() if k.startswith("matched_")}}
            resolved.append(page)
        return resolved

    def _payload_to_candidate(
        self,
        payload: Dict[str, Any],
        score: float,
        channel: str,
        rank: int,
        point_id: Any = None,
        collection: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload_id = str(payload.get("item_id") or payload.get("candidate_id") or "").strip()
        # p28f_text contains repeated MED-* payload IDs for distinct text
        # points. Use the persistent Qdrant point identity for that collection
        # so RRF cannot collapse unrelated text candidates.
        if collection == "p28f_text" and point_id is not None:
            cid = f"p28f_text_point_{point_id}"
        else:
            cid = payload_id or str(point_id or "").strip()
        if not cid:
            raise ValueError("Qdrant payload has no persistent item_id/candidate_id")
        modality = str(payload.get("modality") or "TEXT").upper()
        source = payload.get("source_id") or payload.get("source_name") or payload.get("dataset") or cid
        metadata = dict(payload.get("metadata") or {})
        # Payload-level and nested metadata path strings are untrusted aliases.
        # Resolve them once under the configured media roots, then retain only
        # the checked top-level candidate paths below.
        nested_path_values = {key: metadata.pop(key, None) for key in _MEDIA_PATH_METADATA_KEYS}
        if payload_id and payload_id != cid:
            metadata["payload_item_id"] = payload_id
        metadata.update({
            k: v for k, v in payload.items()
            if k not in {"text", "content_text", "ocr_text", "asr_transcript", "metadata"}
            and k not in _MEDIA_PATH_METADATA_KEYS
        })
        image_refs = [("image_path", payload.get("image_path") or nested_path_values.get("image_path"))]
        for field_name, value in (("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
                                  ("media_path", payload.get("media_path") or nested_path_values.get("media_path"))):
            if value and Path(str(value)).suffix.lower() in _IMAGE_SUFFIXES:
                image_refs.append((field_name, value))
        image_path, image_state = self._choose_checked_media_reference(image_refs)
        if not image_path and cid.startswith("vidore_"):
            fallback_image, fallback_state = self._choose_checked_media_reference([
                ("internal_cache", str(ROOT / "data" / "vidore_cache" / "images" / f"{cid}.jpg"))
            ])
            if fallback_image:
                image_path, image_state = fallback_image, fallback_state
            elif image_state.get("authorization") == "NOT_DECLARED":
                image_state = fallback_state
        audio_path = None
        audio_state = {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"}
        if modality == "AUDIO":
            audio_path, audio_state = self._choose_checked_media_reference([
                ("audio_path", payload.get("audio_path") or nested_path_values.get("audio_path")),
                ("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
            ])
        video_path = None
        video_state = {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"}
        if modality in {"VIDEO", "VIDEO_SEGMENT"}:
            video_path, video_state = self._choose_checked_media_reference([
                ("video_path", payload.get("video_path") or nested_path_values.get("video_path")),
                ("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
            ])
        raw_frames = payload.get("frame_paths") or nested_path_values.get("frame_paths") or nested_path_values.get("frame_references") or []
        frame_paths: List[str] = []
        frame_states: List[Dict[str, str]] = []
        for frame in raw_frames:
            approved_frame, frame_state = self._choose_checked_media_reference([("frame_path", str(frame))])
            if approved_frame:
                frame_paths.append(approved_frame)
            frame_states.append(frame_state)
        frames_state = {
            "authorization": "ALLOWED" if frame_paths else (
                "DENIED" if any(item.get("authorization") == "DENIED" for item in frame_states) else "NOT_DECLARED"
            ),
            "availability": "PRESENT" if frame_paths else (
                "MISSING" if any(item.get("availability") == "MISSING" for item in frame_states) else "NOT_PRESENT"
            ),
            "available_count": str(len(frame_paths)),
            "rejected_count": str(sum(item.get("authorization") == "DENIED" for item in frame_states)),
        }
        media_integrity = {
            "image": image_state,
            "audio": audio_state,
            "video": video_state,
            "frames": frames_state,
            "provider_consumption": "UNOBSERVABLE",
        }
        metadata["media_integrity"] = media_integrity
        # Segment indexes persist frames and timestamps, while the temporal
        # reasoner needs the source video. Recover it from the stable video ID
        # only; evaluation annotations are never consulted at serving time.
        if modality == "VIDEO_SEGMENT" and (not video_path or not Path(video_path).exists()):
            video_id = str(payload.get("video_id") or cid.split("_seg_", 1)[0])
            source_video = ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos" / f"{video_id}.mp4"
            authorized_video, fallback_state = self._choose_checked_media_reference([("internal_video_cache", str(source_video))])
            if authorized_video:
                video_path = authorized_video
                video_state = fallback_state
            elif video_state.get("authorization") == "NOT_DECLARED":
                video_state = fallback_state
            metadata["media_integrity"]["video"] = video_state
        row = {
            "id": cid,
            "candidate_id": cid,
            "source_id": source,
            "content": payload.get("text") or payload.get("content_text") or payload.get("ocr_text") or payload.get("asr_transcript") or "",
            "page": payload.get("page_number"),
            "start_ms": _to_ms(payload.get("start_timestamp")),
            "end_ms": _to_ms(payload.get("end_timestamp")),
            "modality": modality,
            "image_path": image_path,
            "audio_path": audio_path,
            "video_path": video_path,
            "frame_paths": frame_paths,
            "ocr_text": payload.get("ocr_text") or "",
            "asr_transcript": payload.get("asr_transcript") or "",
            "score": score,
            "first_stage_rank": rank,
            "first_stage_scores": {channel: score},
            "first_stage_ranks": {channel: rank},
            "retrieval_tracks": [channel],
            "channel": channel,
            "metadata": metadata,
        }
        return row

    def _chunk_to_candidate(self, chunk: Any, score: float, channel: str) -> Dict[str, Any]:
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        cid = str(getattr(chunk, "id", "") or metadata.get("item_id") or "").strip()
        if not cid:
            raise ValueError("degraded local retrieval candidate has no stable ID")
        raw_paths = {key: metadata.pop(key, None) for key in _MEDIA_PATH_METADATA_KEYS}
        modality = str(getattr(chunk, "modality", "TEXT")).upper()
        image_path, image_state = self._choose_checked_media_reference([
            ("image_path", raw_paths.get("image_path")),
            ("asset_path", raw_paths.get("asset_path"))
            if raw_paths.get("asset_path") and Path(str(raw_paths["asset_path"])).suffix.lower() in _IMAGE_SUFFIXES
            else ("asset_path", None),
        ])
        audio_path, audio_state = (None, {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"})
        if modality == "AUDIO":
            audio_path, audio_state = self._choose_checked_media_reference([
                ("audio_path", raw_paths.get("audio_path")), ("asset_path", raw_paths.get("asset_path"))
            ])
        video_path, video_state = (None, {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"})
        if modality in {"VIDEO", "VIDEO_SEGMENT"}:
            video_path, video_state = self._choose_checked_media_reference([
                ("video_path", raw_paths.get("video_path")), ("asset_path", raw_paths.get("asset_path"))
            ])
        frame_paths = []
        frame_states = []
        for frame in raw_paths.get("frame_paths") or raw_paths.get("frame_references") or []:
            approved_frame, frame_state = self._choose_checked_media_reference([("frame_path", str(frame))])
            if approved_frame:
                frame_paths.append(approved_frame)
            frame_states.append(frame_state)
        metadata["media_integrity"] = {
            "image": image_state,
            "audio": audio_state,
            "video": video_state,
            "frames": {
                "authorization": "ALLOWED" if frame_paths else (
                    "DENIED" if any(item.get("authorization") == "DENIED" for item in frame_states) else "NOT_DECLARED"
                ),
                "availability": "PRESENT" if frame_paths else (
                    "MISSING" if any(item.get("availability") == "MISSING" for item in frame_states) else "NOT_PRESENT"
                ),
                "available_count": str(len(frame_paths)),
                "rejected_count": str(sum(item.get("authorization") == "DENIED" for item in frame_states)),
            },
            "provider_consumption": "UNOBSERVABLE",
        }
        return {
            "id": cid,
            "candidate_id": cid,
            "source_id": metadata.get("source_id") or getattr(chunk, "source_name", cid),
            "content": getattr(chunk, "text", "") or "",
            "page": metadata.get("page_number"),
            "modality": modality,
            "image_path": image_path,
            "audio_path": audio_path,
            "video_path": video_path,
            "frame_paths": frame_paths,
            "score": score,
            "first_stage_rank": 1,
            "first_stage_scores": {channel: score},
            "first_stage_ranks": {channel: 1},
            "retrieval_tracks": [channel],
            "channel": channel,
            "metadata": metadata,
        }

    def _embed_multimodal_query(self, query: str, image: str) -> List[float]:
        if image.startswith("data:"):
            _, encoded = image.split(",", 1)
            item = MultimodalInputItem(text=query, image_base64=encoded, mime_type=image.split(";", 1)[0][5:] or "image/png")
        else:
            item = MultimodalInputItem(text=query, image_path=image)
        return self.gateway.embed_multimodal([item]).vectors[0]

    @staticmethod
    def _resolve_media_path(value: Any) -> Optional[str]:
        if not value:
            return None
        path = Path(str(value))
        if path.exists():
            return str(path)
        if not path.is_absolute():
            candidate = ROOT / path
            if candidate.exists():
                return str(candidate)
        return str(value)

    def _rrf_fusion(
        self,
        channel_hits: Dict[str, List[Dict[str, Any]]],
        k: int = 60,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Combines channel hit rankings via Reciprocal Rank Fusion (RRF).

        ``weights`` scales a channel's contribution (default 1.0 each); a
        channel with weight 0 is left out.
        """
        rrf_scores: Dict[str, float] = {}
        candidate_map: Dict[str, Dict[str, Any]] = {}

        for ch_name, hits in channel_hits.items():
            weight = float((weights or {}).get(ch_name, 1.0))
            if weight <= 0:
                continue
            for rank_0, hit in enumerate(hits):
                cid = canonical_candidate_id(hit)
                if cid not in candidate_map:
                    candidate_map[cid] = dict(hit)
                    candidate_map[cid]["id"] = cid
                    candidate_map[cid]["candidate_id"] = cid
                else:
                    # Merge provenance and retain the richest media/text
                    # representation when multiple tracks return one asset.
                    current = candidate_map[cid]
                    for key in ("content", "image_path", "audio_path", "video_path", "frame_paths", "ocr_text", "asr_transcript"):
                        if not current.get(key) and hit.get(key):
                            current[key] = hit[key]
                    current.setdefault("metadata", {}).update(hit.get("metadata") or {})
                current = candidate_map[cid]
                current.setdefault("retrieval_tracks", [])
                current["retrieval_tracks"] = list(dict.fromkeys(current["retrieval_tracks"] + [ch_name]))
                current.setdefault("first_stage_ranks", {})[ch_name] = rank_0 + 1
                current.setdefault("first_stage_scores", {})[ch_name] = float(hit.get("score", 0.0))
                rank = rank_0 + 1
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (weight / (k + rank))

        # Sort descending
        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        results = []
        for rank_0, cid in enumerate(sorted_cids):
            item = dict(candidate_map[cid])
            item["rrf_score"] = round(rrf_scores[cid], 6)
            item["rrf_rank"] = rank_0 + 1
            item["first_stage_rank"] = rank_0 + 1
            item["dense_score"] = item.get("first_stage_scores", {}).get("dense")
            item["sparse_score"] = item.get("first_stage_scores", {}).get("sparse")
            results.append(item)
        return results

    @staticmethod
    def _first_stage_score_summary(
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """Summarize raw first-stage scores by retrieval track for telemetry."""
        scores_by_track: Dict[str, List[float]] = {}
        for candidate in candidates:
            for track, raw_score in (candidate.get("first_stage_scores") or {}).items():
                try:
                    scores_by_track.setdefault(str(track), []).append(float(raw_score))
                except (TypeError, ValueError):
                    continue
        summary: Dict[str, Dict[str, Optional[float]]] = {}
        for track, values in scores_by_track.items():
            ordered = sorted(values, reverse=True)
            top1 = ordered[0] if ordered else None
            top2 = ordered[1] if len(ordered) > 1 else None
            summary[track] = {
                "top1": round(top1, 8) if top1 is not None else None,
                "top2": round(top2, 8) if top2 is not None else None,
                "margin": round(top1 - top2, 8) if top1 is not None and top2 is not None else None,
                "candidate_count": float(len(values)),
            }
        return summary

    # =========================================================================
    # Cross-Encoder Reranking (:8002) (Section 10 & 13)
    # =========================================================================

    # Text shorter than this does not stand in for a page image when reranking.
    _RERANK_MIN_TEXT_CHARS = 200

    def _rerank_cache_enabled(self, image_mode: str, reranker_bypass_mode: str) -> bool:
        """Return whether the isolated M15-G6 cache may serve this request.

        The first G6 candidate is intentionally narrow: it applies only to
        text-only reranker payloads.  This keeps media bytes out of the cache
        and makes the cache key a complete representation of the model input.
        The historical path remains unchanged unless the explicit G6 flag is
        enabled.
        """
        return bool(
            getattr(self, "_m15g6_optimization", "off") == "rerank_cache"
            and getattr(self, "_rerank_result_cache_size", 0) > 0
            and image_mode == "none"
            and reranker_bypass_mode == "off"
        )

    @staticmethod
    def _rerank_cache_key(
        query: str,
        payload: Sequence[Mapping[str, Any]],
        image_mode: str,
        limit: int,
        cache_context: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Hash the complete text reranker input and serving identity.

        Candidate text/metadata and the authorized candidate IDs are included;
        a changed source revision or ACL-filtered candidate set therefore does
        not reuse an old score.  Model identity/revision are included when the
        deployment exposes them.  The digest is telemetry only.
        """
        model_identity = {
            "model": os.environ.get("RERANKER_MODEL_ID", "Qwen/Qwen3-VL-Reranker-2B"),
            "revision": os.environ.get("RERANKER_MODEL_REVISION", ""),
        }
        body = {
            "schema": "omni-rag-m15-g7-rerank-cache-key-v2",
            "query": query,
            "payload": list(payload),
            "image_mode": image_mode,
            "limit": int(limit),
            "model": model_identity,
            # A corpus revision or request ACL can change while candidate IDs
            # happen to remain equal, so bind those values explicitly.
            "context": dict(cache_context or {}),
        }
        return hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _rerank_cache_lookup(
        self,
        key: str,
        target_candidates: Sequence[Mapping[str, Any]],
    ) -> Optional[Tuple[List[Dict[str, Any]], str]]:
        with self._cache_lock:
            entry = self._rerank_result_cache.get(key)
            if entry is None:
                return None
            self._rerank_result_cache.move_to_end(key)
        current_ids = {canonical_candidate_id(candidate) for candidate in target_candidates}
        ordered_ids = [str(value) for value in entry.get("ordered_ids") or []]
        if set(ordered_ids) != current_ids:
            # Defensive collision/invalidation guard.  The full payload is in
            # the key, but a mismatched entry must never alter ranking.
            with self._cache_lock:
                self._rerank_result_cache.pop(key, None)
            return None
        by_id = {canonical_candidate_id(candidate): dict(candidate) for candidate in target_candidates}
        for candidate_id, fields in (entry.get("fields") or {}).items():
            if candidate_id in by_id:
                by_id[candidate_id].update(dict(fields))
        return [by_id[candidate_id] for candidate_id in ordered_ids], str(entry.get("status") or "APPLIED")

    def _rerank_cache_store(
        self,
        key: str,
        ranked: Sequence[Mapping[str, Any]],
        status: str,
    ) -> None:
        fields = {}
        for candidate in ranked:
            candidate_id = canonical_candidate_id(candidate)
            fields[candidate_id] = {
                name: candidate[name]
                for name in ("rerank_score", "rerank_text_score", "rerank_image_pass", "rerank_status", "rerank_rank")
                if name in candidate
            }
        entry = {
            "ordered_ids": [canonical_candidate_id(candidate) for candidate in ranked],
            "fields": fields,
            "status": status,
        }
        with self._cache_lock:
            self._rerank_result_cache[key] = entry
            self._rerank_result_cache.move_to_end(key)
            while len(self._rerank_result_cache) > self._rerank_result_cache_size:
                self._rerank_result_cache.popitem(last=False)

    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        reranker_bypass_mode: str,
        deadline_sec: float,
        max_candidates: Optional[int] = None,
        image_mode: Optional[str] = None,
        cache_observation: Optional[Dict[str, Any]] = None,
        cache_context: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, str]:
        """
        Calls Qwen3-VL-Reranker-2B on :8002.
        If service unavailable or fails, gracefully falls back to RRF ranking.

        The reranker judges text and images.  A candidate it cannot judge (an
        audio clip with no text, a video segment with no frames and no text)
        keeps its first-stage position while the others are reordered around
        it, instead of disabling reranking for the whole pool.

        Page images are costly to judge (about 0.14 s each against 0.025 s for
        a page's text).  A page that comes with its text is therefore judged
        on the text first, and only the leaders are judged again with their
        images.  On the DEV document pages this ranks as well as judging every
        image (hit@1 0.52, hit@5 0.75 against 0.52, 0.74) in 1.2 s instead of
        2.8 s.  MMR_RERANK_IMAGES: ``leaders`` (default), ``all`` or ``none``.
        """
        limit = max_candidates or self.max_reranked_candidates
        candidates = [self._authorize_candidate_media(c) for c in candidates]
        if reranker_bypass_mode == "active" or not candidates:
            return candidates[:limit], False, "BYPASS_ACTIVE"

        image_mode = image_mode or getattr(self, "rerank_images", "leaders")
        leader_count = max(1, int(getattr(self, "rerank_image_leaders", 5)))
        target_candidates = [dict(c) for c in candidates[:limit]]
        unsupported: set = set()
        image_withheld: set = set()
        full_payload: Dict[str, Dict[str, Any]] = {}
        rerank_payload = []
        for candidate in target_candidates:
            cid = canonical_candidate_id(candidate)
            modality = str(candidate.get("modality") or "TEXT").upper()
            has_visual = bool(candidate.get("image_path") and Path(str(candidate["image_path"])).exists())
            has_video = bool(candidate.get("frame_paths"))
            if modality == "AUDIO" and not candidate.get("content"):
                unsupported.add(cid)
                continue
            if modality in {"VIDEO", "VIDEO_SEGMENT"} and not has_video and not candidate.get("content"):
                unsupported.add(cid)
                continue
            payload = dict(candidate)
            payload["id"] = cid
            payload["candidate_id"] = cid
            if has_visual:
                payload["modality"] = "PDF_PAGE" if modality in {"PDF_PAGE", "DOCUMENT_PAGE", "DOCUMENT_TEXT"} else "IMAGE"
            full_payload[cid] = payload
            text = str(candidate.get("ocr_text") or candidate.get("content") or candidate.get("text") or "")
            if (
                image_mode != "all" and has_visual and not has_video
                and len(text.strip()) >= self._RERANK_MIN_TEXT_CHARS
                and (image_mode == "none" or len(target_candidates) > leader_count)
            ):
                # Judged on its text first; the image is looked at only if it leads.
                payload = {k: v for k, v in payload.items() if k not in ("image_path", "media_path")}
                payload["modality"] = "TEXT"
                image_withheld.add(cid)
            rerank_payload.append(payload)

        if not rerank_payload:
            logger.info("Reranker input unsupported for all %d candidates; preserving RRF order", len(unsupported))
            for candidate in target_candidates:
                candidate["rerank_status"] = "NOT_RERANKABLE"
            # No candidate has text or a picture the reranker can judge, so none is asked and nothing failed.
            return target_candidates, False, "NOT_RERANKABLE"

        cache_key = None
        if self._rerank_cache_enabled(image_mode, reranker_bypass_mode):
            # Hash the complete authorized candidate set, not only the subset
            # accepted by the reranker. An unsupported candidate can still
            # carry ACL/source metadata whose change must invalidate reuse.
            cache_key = self._rerank_cache_key(query, target_candidates, image_mode, limit, cache_context)
            if cache_observation is not None:
                cache_observation.update({"status": "MISS", "key_sha256": cache_key})
            cached = self._rerank_cache_lookup(cache_key, target_candidates)
            if cached is not None:
                cached_ranked, cached_status = cached
                if cache_observation is not None:
                    cache_observation["status"] = "HIT"
                return cached_ranked[:limit], False, cached_status
        elif cache_observation is not None:
            cache_observation["status"] = "DISABLED"

        started = time.time()
        try:
            result = self.gateway.rerank(
                query=query,
                candidates=rerank_payload,
                top_k=len(rerank_payload),
                allow_fallback=True,
                timeout_sec=min(deadline_sec, 10.0),
            )
        except Exception as exc:
            logger.warning("Reranker :8002 call failed (%s); falling back gracefully to RRF order", exc)
            from src.gateway.native_media_integrity import runtime_gate
            gate = runtime_gate()
            if gate and gate['modes']['native_reranker']:
                raise
            for candidate in target_candidates:
                candidate["rerank_score"] = candidate.get("rrf_score", candidate.get("score", 0.0))
                candidate["rerank_status"] = "FALLBACK_SERVICE_ERROR"
                if str(candidate.get("modality") or "").upper() in {"IMAGE", "PDF_PAGE", "DOCUMENT_PAGE", "VIDEO", "VIDEO_SEGMENT"}:
                    candidate.setdefault("metadata", {}).setdefault("media_integrity", {})["reranker"] = {
                        "status": "PROVIDER_ERROR",
                        "reason_code": "RERANKER_UNAVAILABLE",
                        "provider_consumption": "UNOBSERVABLE",
                    }
            return target_candidates, True, "FALLBACK_SERVICE_ERROR"

        service_status = "FALLBACK_SERVICE_ERROR" if result.degraded else "APPLIED"
        from src.gateway.native_media_integrity import runtime_gate, require
        gate = runtime_gate()
        if gate and gate['modes']['native_reranker']:
            require(not result.degraded, 'required_native_reranker_fallback')
        original_by_id = {canonical_candidate_id(c): c for c in target_candidates}
        ordered_supported: List[Dict[str, Any]] = []
        returned_ids: set = set()
        for scored in result.candidates:
            cid = str(scored.id)
            original = original_by_id.get(cid)
            if original is None or cid in unsupported or cid in returned_ids:
                logger.warning("Reranker returned unexpected candidate ID %s; ignoring it", cid)
                continue
            original["rerank_score"] = float(scored.score)
            original["rerank_status"] = service_status
            provider_media = (getattr(scored, "metadata", None) or {}).get("provider_native_media_serialization")
            integrity = original.setdefault("metadata", {}).setdefault("media_integrity", {})
            if provider_media is not None:
                observed = dict(provider_media)
                if cid in image_withheld and int(observed.get("count", 0) or 0) == 0:
                    observed["status"] = "TEXT_ONLY_BY_POLICY"
                integrity["reranker"] = observed
            elif str(original.get("modality") or "").upper() in {"IMAGE", "PDF_PAGE", "DOCUMENT_PAGE"}:
                integrity["reranker"] = {
                    "status": "PROVIDER_OBSERVATION_UNAVAILABLE",
                    "provider_consumption": "UNOBSERVABLE",
                }
            ordered_supported.append(original)
            returned_ids.add(cid)
        # Anything the service did not score keeps its first-stage order, after the scored ones.
        for candidate in target_candidates:
            cid = canonical_candidate_id(candidate)
            if cid not in returned_ids and cid not in unsupported:
                candidate["rerank_score"] = candidate.get("rrf_score", candidate.get("score", 0.0))
                candidate["rerank_status"] = "FALLBACK_SERVICE_ERROR"
                ordered_supported.append(candidate)

        # Second look at the leaders, this time with their page images.
        leaders = ordered_supported[:leader_count]
        if (
            image_mode == "leaders" and not result.degraded
            and any(canonical_candidate_id(c) in image_withheld for c in leaders)
        ):
            remaining = deadline_sec - (time.time() - started)
            try:
                if remaining <= 0.5:
                    raise TimeoutError("no time left for the image pass")
                second = self.gateway.rerank(
                    query=query,
                    candidates=[full_payload[canonical_candidate_id(c)] for c in leaders],
                    top_k=len(leaders),
                    allow_fallback=True,
                    timeout_sec=min(remaining, 10.0),
                )
                if second.degraded:
                    raise RuntimeError("degraded reranker response")
                by_id = {canonical_candidate_id(c): c for c in leaders}
                rescored: List[Dict[str, Any]] = []
                for scored in second.candidates:
                    leader = by_id.pop(str(scored.id), None)
                    if leader is not None:
                        leader["rerank_text_score"] = leader.get("rerank_score")
                        leader["rerank_score"] = float(scored.score)
                        leader["rerank_image_pass"] = True
                        provider_media = (getattr(scored, "metadata", None) or {}).get("provider_native_media_serialization")
                        if provider_media is not None:
                            leader.setdefault("metadata", {}).setdefault("media_integrity", {})["reranker"] = dict(provider_media)
                        rescored.append(leader)
                rescored.extend(by_id.values())
                ordered_supported = rescored + ordered_supported[len(leaders):]
            except Exception as exc:
                # The text ranking stands; it is nearly as good.
                logger.warning("Image pass of the reranker skipped (%s); keeping the text ranking", exc)

        # Unjudged candidates stay in their slots; reranked ones fill the rest in order.
        supported_iter = iter(ordered_supported)
        merged: List[Dict[str, Any]] = []
        for candidate in target_candidates:
            if canonical_candidate_id(candidate) in unsupported:
                candidate["rerank_status"] = "NOT_RERANKABLE"
                merged.append(candidate)
            else:
                merged.append(next(supported_iter))
        for rank, candidate in enumerate(merged, start=1):
            candidate["rerank_rank"] = rank

        if result.degraded:
            return merged[:limit], True, "FALLBACK_SERVICE_ERROR"
        status = "APPLIED_PARTIAL" if unsupported else "APPLIED"
        if cache_key is not None:
            self._rerank_cache_store(cache_key, merged[:limit], status)
        return merged[:limit], False, status

    # =========================================================================
    # Evidence Assembly & Bounding (Section 12)
    # =========================================================================

    def _assemble_evidence(
        self,
        candidates: List[Dict[str, Any]],
        route: ProductionRoute,
        max_segments: Optional[int] = None,
        query: str = "",
        evidence_selector: str = "vanilla",
        mmr_lambda: float = 0.7,
        redundancy_threshold: float = 0.45,
        max_siblings_per_doc: int = 2,
        fixed_candidate_ids: Optional[Sequence[str]] = None,
        required_modalities: Optional[Sequence[str]] = None,
        native_image_limit: int = 1,
        selection_diagnostics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[SearchEvidence], List[EvidenceCitation]]:
        """Builds structured SearchEvidence and EvidenceCitation items bounded by max_evidence_segments."""
        evidence_items: List[SearchEvidence] = []
        citations: List[EvidenceCitation] = []
        limit = max_segments or self.max_evidence_segments
        candidates = [self._authorize_candidate_media(c) for c in candidates]

        # Apply diversity selector if configured for document route
        if fixed_candidate_ids:
            by_id = {canonical_candidate_id(candidate): candidate for candidate in candidates}
            top_candidates = [by_id[str(candidate_id)] for candidate_id in fixed_candidate_ids]
            if selection_diagnostics is not None:
                selection_diagnostics.update({
                    "policy": "fixed_replay_ids",
                    "budget": min(int(limit), 5),
                    "selected": [
                        {"candidate_id": str(candidate_id), "reason": "fixed_replay_id"}
                        for candidate_id in fixed_candidate_ids
                    ],
                    "excluded": [],
                    "capacity_refusals": [],
                })
        elif evidence_selector == "source_aware":
            top_candidates, diagnostics = select_source_aware(
                candidates=candidates,
                query=query,
                limit=limit,
                required_modalities={str(value).lower() for value in (required_modalities or [])},
                native_image_limit=native_image_limit,
            )
            if selection_diagnostics is not None:
                selection_diagnostics.update(diagnostics)
        elif evidence_selector in {"cross_source", "m27_cross_source_text"}:
            top_candidates, diagnostics = select_cross_source(
                candidates=candidates,
                query=query,
                limit=limit,
                required_modalities={str(value).lower() for value in (required_modalities or [])},
                native_image_limit=native_image_limit,
            )
            if selection_diagnostics is not None:
                selection_diagnostics.update(diagnostics)
        elif route == ProductionRoute.QWEN_TEXT and evidence_selector != "vanilla":
            top_candidates = select_evidence(
                candidates=candidates,
                query=query,
                selector_type=evidence_selector,
                limit=limit,
                mmr_lambda=mmr_lambda,
                redundancy_threshold=redundancy_threshold,
                max_siblings_per_doc=max_siblings_per_doc,
            )
        else:
            top_candidates = candidates[:limit]

        for idx, c in enumerate(top_candidates):
            canonical = CanonicalEvidence.from_candidate(c, fallback_rank=idx + 1)
            ev_id = canonical.candidate_id
            source = canonical.source_document_id or canonical.candidate_id
            page = canonical.page_number
            file_name = None
            if canonical.modality in _NAMED_BY_FILE:
                # A recording or video is named by its file; its ID says nothing to a reader of the citation.
                named = (c.get("source_name") or canonical.metadata.get("source_name")
                         or canonical.metadata.get("asset_filename"))
                file_name = Path(str(named)).name if named else None
            start_ts = canonical.start_ms / 1000.0 if canonical.start_ms is not None else None
            end_ts = canonical.end_ms / 1000.0 if canonical.end_ms is not None else None

            meta_dict = dict(canonical.metadata)
            meta_dict.update({
                "source_id": source,
                "page": page,
                "start_timestamp": start_ts,
                "end_timestamp": end_ts,
                "modality": canonical.modality,
                "route": route.value,
                "anchor_page": c.get("anchor_page", page),
                "expansion_relation": c.get("expansion_relation", "SELF"),
                "expanded": bool(c.get("expanded", False)),
                "original_rank": c.get("original_rank"),
                "citation_token": canonical.citation_token,
                "image_path": canonical.image_path,
                "audio_path": canonical.audio_path,
                "video_path": canonical.video_path,
                "frame_paths": canonical.frame_references,
                "dense_score": canonical.dense_score,
                "sparse_score": canonical.sparse_score,
                "rrf_score": canonical.rrf_score,
                "first_stage_ranks": canonical.first_stage_ranks,
                "first_stage_scores": canonical.first_stage_scores,
                "retrieval_tracks": canonical.retrieval_tracks,
                "rerank_rank": c.get("rerank_rank"),
                "rerank_status": c.get("rerank_status", "UNKNOWN"),
            })

            if os.environ.get('MMR_M16W_SOURCE_BINDING', '0').lower() in {'1', 'true', 'yes', 'on'}:
                # Preserve the retrieval-provided title separately from the
                # stable source identity used by citation authorization.
                meta_dict['reader_source_title'] = str(c.get('source_name') or c.get('title') or '')
            ev = SearchEvidence(
                evidence_id=ev_id,
                candidate_id=canonical.candidate_id,
                source_id=source,
                source_name=file_name or source,
                modality=canonical.modality,
                text=canonical.text or "",
                page_number=page,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                image_path=canonical.image_path,
                frame_references=canonical.frame_references,
                first_stage_rank=canonical.first_stage_rank or idx + 1,
                reranker_score=float(canonical.reranker_score if canonical.reranker_score is not None else canonical.rrf_score or c.get("score", 0.0)),
                citation_token=canonical.citation_token,
                dense_score=canonical.dense_score,
                sparse_score=canonical.sparse_score,
                rrf_score=canonical.rrf_score,
                retrieval_tracks=canonical.retrieval_tracks,
                metadata=meta_dict,
            )
            evidence_items.append(ev)

            cit = EvidenceCitation(
                citation_id=canonical.candidate_id,
                evidence_id=ev_id,
                source_name=file_name or source,
                stable_source_id=source if file_name else None,
                page=page,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                modality=canonical.modality,
                candidate_id=canonical.candidate_id,
                citation_token=canonical.citation_token,
                citation_valid=None,
            )
            citations.append(cit)

        return evidence_items, citations

    # =========================================================================
    # Grounded Generation: Qwen (:8003) vs MiniCPM (:8004) (Section 6 & 13)
    # =========================================================================

    def _choose_answer_prompt(
        self, query: str, route: ProductionRoute, evidence: List[SearchEvidence], evidence_text: str
    ) -> str:
        """Which prompt answers this request: ``attachment``, ``table`` or ``grounded``.

        See :mod:`src.gateway.answer_prompts` for what each one asks.
        """
        if getattr(self, "attachment_prompt_enabled", True) and len(evidence) == 1:
            meta = evidence[0].metadata or {}
            kind = meta.get("attachment_kind") if meta.get("attachment") else None
            # Only when the reasoner on this route is actually shown the attachment.
            shown = {
                "image": route == ProductionRoute.QWEN_IMAGE,
                "audio": route == ProductionRoute.MINICPM_AUDIO,
                "video": route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL),
            }
            if kind and shown.get(kind):
                return answer_prompts.ATTACHMENT
            if route == ProductionRoute.QWEN_IMAGE and evidence[0].image_path:
                # One retrieved native image/page gets a concise visual
                # instruction and its exact citation token. The normal
                # citation verifier still fails closed if the model omits it.
                return answer_prompts.VISUAL
        mode = getattr(self, "calculation_prompt", "auto")
        if mode != "never" and route in (ProductionRoute.QWEN_TEXT, ProductionRoute.ASR_QWEN) and evidence:
            if mode == "always":
                return answer_prompts.TABLE
            if any((ev.metadata or {}).get("source_context") for ev in evidence):
                return answer_prompts.TABLE
            if answer_prompts.asks_for_a_figure(query) and answer_prompts.has_figures(evidence_text):
                return answer_prompts.TABLE
        return answer_prompts.GROUNDED

    def _image_handoff_blocked(self) -> Optional[str]:
        """Why image-only evidence cannot go to the vision reader, or None if it can.

        Off unless MMR_TEXT_ROUTE_IMAGE_HANDOFF is set: in the live comparison the
        page reached the vision reader and the reader did not use it.  Asked only
        when such evidence is waiting.  The health check is not a model call; it
        lets a text question keep its text reader, with the omission recorded,
        while the vision reader is down.
        """
        if os.environ.get("MMR_TEXT_ROUTE_IMAGE_HANDOFF", "0").strip().lower() not in ("1", "true", "yes", "on"):
            return "HANDOFF_DISABLED"
        provider = getattr(self.gateway, "provider", None)
        if not getattr(provider, "vision_url", ""):
            return "VISION_READER_NOT_CONFIGURED"
        ready = getattr(provider, "vision_ready", None)
        if ready is None or not ready():
            return "VISION_READER_UNAVAILABLE"
        return None

    def _generate_answer(
        self,
        query: str,
        route: ProductionRoute,
        evidence: List[SearchEvidence],
        deadline_sec: float,
        input_image: Optional[str] = None,
        input_audio: Optional[str] = None,
        input_video: Optional[str] = None,
        prefer_retrieved_audio_for_reader: bool = False,
        context_budget_mode: str = "E0_CURRENT",
        dispatch_ledger: Optional[DispatchLedger] = None,
        execution_observation: Optional[Dict[str, Any]] = None,
        temporary_files: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Dispatches generation to the designated model:
        - QWEN_TEXT, ASR_QWEN -> the Qwen3.8 reader; QWEN_IMAGE -> the vision reader, if one is set
        - MINICPM_AUDIO, MINICPM_AV, MULTIMODAL_TEMPORAL -> MiniCPM-o 4.5 on :8004
        """
        t0 = time.time()
        media_removed = self._authorize_evidence_media(evidence)
        evidence = for_prompt(evidence)  # after the media check, which edits the items themselves
        try:
            provider_receipt_hook = ProviderAttemptReceiptHook.from_environment()
        except ReceiptError as exc:
            # An explicitly enabled audit hook must fail before provider
            # dispatch if its private receipt store is not usable.
            raise ModelUnavailableError("provider-attempt receipt hook is not safely configured") from exc
        provider_attempt_handles = []
        reader_fingerprint: Optional[str] = None
        reader_fingerprint_key = os.environ.get("MMR_READER_FINGERPRINT_KEY")
        reader_fingerprint_status = "KEY_UNCONFIGURED" if not reader_fingerprint_key else "RECORDED"
        reader_observability_enabled = bool(reader_fingerprint_key) or os.environ.get("MMR_READER_OBSERVABILITY", "0").strip().lower() in {"1", "true", "yes"}
        reader_fingerprint_dispatch_count = 0
        reader_dispatches: List[Dict[str, Any]] = []
        private_reader_payloads: Dict[str, Dict[str, Any]] = {}
        private_reader_record_dir = os.environ.get("MMR_READER_PRIVATE_RECORD_DIR", "").strip()
        answer_canonicalization_enabled = (
            os.environ.get("MMR_M15L_CANONICALIZE", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        last_evidence_pack_observation: Dict[str, Any] = {}
        evidence_text_packaging_elapsed_ms = 0.0
        native_image_packaging_elapsed_ms = 0.0
        native_evidence_packaging_enabled = (
            os.environ.get("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        # Some deterministic non-Qwen route fixtures construct the controller
        # without the image-page setting; keep the M16-O opt-in bookkeeping
        # inert for those routes while preserving the deployed limit.
        native_image_cap = _m16o_native_image_cap(getattr(self, "max_image_pages", 5))
        # M15-I-E keeps the historical evidence text byte-for-byte equivalent
        # by default.  The opt-in representation adds only source/component
        # boundaries around the same selected, authorized content.
        evidence_format = (
            "source_structured_v1"
            if os.environ.get("MMR_READER_EVIDENCE_FORMAT", "").strip().lower() == "source_structured_v1"
            else "legacy"
        )
        m18b_handle_requested = os.environ.get("MMR_M18B_EVIDENCE_HANDLES", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        m18b_handle_registry = None

        def evidence_contract_observation() -> Dict[str, Any]:
            """Describe the reader evidence without copying source text."""
            blocks = []
            for item in evidence:
                metadata = item.metadata or {}
                block = {
                    "candidate_id": str(item.candidate_id),
                    "citation_id": str(item.citation_token or item.candidate_id),
                    "authorized_source_id": str(item.source_id or item.source_name or ""),
                    "representation": evidence_format,
                    "selected": True,
                    "delivered": True,
                }
                component_summary = metadata.get("source_context_component_summary")
                if isinstance(component_summary, dict):
                    block["source_context_components"] = component_summary
                blocks.append(block)
            return {
                "authorized_source_ids": [str(item.source_id or item.source_name or "") for item in evidence],
                "selected_evidence_ids": [str(item.candidate_id) for item in evidence],
                "delivered_canonical_evidence_ids": [str(item.candidate_id) for item in evidence],
                "evidence_order": [str(item.citation_token or item.candidate_id) for item in evidence],
                "evidence_blocks": blocks,
                "evidence_format": evidence_format,
                "pack_observation": dict(last_evidence_pack_observation),
            }

        def _dispatch_record_for(logical_step_id: str) -> Optional[Dict[str, Any]]:
            for item in reversed(reader_dispatches):
                if item.get("authorized_step_id") == logical_step_id and item.get("terminal_state") is None:
                    return item
            return None

        def _finish_reader_dispatch(
            item: Optional[Dict[str, Any]],
            dispatch_record: Optional[Any],
            result: Optional[Any] = None,
            error: Optional[BaseException] = None,
        ) -> None:
            if item is None:
                return
            if dispatch_record is not None:
                read = dispatch_record.get if isinstance(dispatch_record, dict) else lambda key, default=None: getattr(dispatch_record, key, default)
                item["dispatch_id"] = str(read("dispatch_id", "")) or None
                state = read("state")
                item["terminal_state"] = getattr(state, "value", str(state)) if state is not None else None
                item["transport_status"] = read("transport_status")
                item["completion_status"] = read("completion_status")
            if result is not None:
                item["provider_request_id"] = getattr(result, "request_id", None)
                item["provider_model"] = getattr(result, "model", None)
                has_adapter_count = hasattr(result, "provider_call_count")
                item["provider_call_count"] = getattr(result, "provider_call_count", 1)
                item["provider_call_count_exact"] = (
                    getattr(result, "provider_call_count_exact", False)
                    if has_adapter_count else False
                )
                item["provider_call_count_source"] = (
                    "provider_adapter_counter" if has_adapter_count else "controller_default"
                )
                item['provider_status'] = getattr(result,'provider_status',None)
                item['finish_reason'] = getattr(result,'finish_reason',None)
                supplied = getattr(result,'usage_available',None)
                item['usage_available'] = supplied if supplied is not None else all(
                    isinstance(getattr(result,k,None),int) for k in ['prompt_tokens','completion_tokens'])
                item['input_tokens'] = getattr(result,'prompt_tokens',None) if item['usage_available'] else None
                item['output_tokens'] = getattr(result,'completion_tokens',None) if item['usage_available'] else None
                private_item = private_reader_payloads.get(str(item.get("authorized_step_id")))
                if private_item is not None:
                    private_item["raw_response"] = getattr(result, "text", None)
            elif error is not None:
                has_adapter_count = hasattr(error, "provider_call_count")
                item["provider_call_count"] = (
                    getattr(error, "provider_call_count", 1)
                    if item.get("dispatch_started") else 0
                )
                item["provider_call_count_exact"] = (
                    getattr(error, "provider_call_count_exact", False)
                    if item.get("dispatch_started") and has_adapter_count else True
                )
                item["provider_call_count_source"] = (
                    "provider_adapter_counter" if item.get("dispatch_started") and has_adapter_count
                    else "controller_default" if item.get("dispatch_started")
                    else "pre_dispatch"
                )
                if isinstance(error,(FileNotFoundError,SecurityValidationError)):
                    item['provider_call_count']=0
                    item['provider_call_count_exact']=True
                    item["provider_call_count_source"] = "pre_transport_validation"
                item["error_type"] = type(error).__name__
                item['provider_status'] = getattr(error,'provider_status',None)
                item['usage_available'] = False
                if isinstance(error,DispatchFenceError):
                    item['fence_reason'] = error.code
                private_item = private_reader_payloads.get(str(item.get("authorized_step_id")))
                if private_item is not None:
                    private_item["error_type"] = type(error).__name__
            item["finished"] = True

        def _write_private_reader_record(raw_answer: str, prompt_kind: str) -> None:
            """Persist raw reader material only when an evaluator opts in."""
            if not private_reader_record_dir:
                return
            try:
                directory = Path(private_reader_record_dir)
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    directory.chmod(0o700)
                except OSError:
                    pass
                record = {
                    "schema": "omni-rag-m15-i-c-private-reader-record-v1",
                    "request_id": str(ledger.request_id),
                    "record_instance_id": uuid.uuid4().hex,
                    "prompt_kind": prompt_kind,
                    "model_answer_before_release_validation": raw_answer,
                    "dispatches": list(private_reader_payloads.values()),
                    "raw_material_scope": "restricted_evaluator_only",
                }
                # Request IDs are caller-provided and can repeat across
                # benchmark arms or concurrent retries.  Never replace a
                # prior restricted record: preserve the canonical name for
                # the first record and use an explicit collision suffix for
                # later records with the same request ID.
                target = _private_reader_record_target(
                    directory, str(ledger.request_id), record["record_instance_id"]
                )
                record["record_filename"] = target.name
                temporary = directory / ("." + target.name + "." + uuid.uuid4().hex + ".tmp")
                temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                try:
                    temporary.chmod(0o600)
                except OSError:
                    pass
                temporary.replace(target)
            except Exception as exc:  # pragma: no cover - evaluator filesystem failure is non-fatal to serving
                logger.warning("Could not persist restricted reader record for %s: %s", ledger.request_id, exc)

        def record_reader_fingerprint(
            prompt: str,
            media_items: Sequence[Any],
            tokens: int,
            *,
            authorized_step_id: str,
            reason: str,
        ) -> Optional[Dict[str, Any]]:
            """Record only a keyed identity of the exact reader dispatch input."""
            nonlocal reader_fingerprint, reader_fingerprint_dispatch_count
            if not reader_observability_enabled:
                item = {'authorized_step_id':authorized_step_id,'reason':reason,
                        'dispatch_started':False,'provider_call_count':0}
                reader_dispatches.append(item)
                return item
            key = reader_fingerprint_key

            def media_identity(item: Any) -> Dict[str, Any]:
                if isinstance(item, (bytes, bytearray, memoryview)):
                    raw = bytes(item)
                    return {"kind": "bytes", "length": len(raw), "hmac_sha256": hmac.new(key.encode(), raw, hashlib.sha256).hexdigest() if key else None}
                value = str(item)
                path = Path(value)
                if path.is_file():
                    try:
                        raw = path.read_bytes()
                        return {"kind": "file", "length": len(raw), "hmac_sha256": hmac.new(key.encode(), raw, hashlib.sha256).hexdigest() if key else None}
                    except OSError:
                        pass
                return {"kind": type(item).__name__, "length": len(value), "hmac_sha256": hmac.new(key.encode(), value.encode(), hashlib.sha256).hexdigest() if key else None}

            evidence_contract = evidence_contract_observation()
            # Timing is useful in request telemetry but is not part of the
            # model-facing input.  Exclude it from the HMAC identity so two
            # identical reader payloads have the same fingerprint.
            pack_observation = evidence_contract.get("pack_observation")
            if isinstance(pack_observation, dict):
                pack_observation.pop("text_packaging_elapsed_ms", None)
            body = {
                "schema": "omni-rag-m15-g7-reader-input-fingerprint-v1",
                "prompt": prompt,
                "media": [media_identity(item) for item in media_items],
                "evidence_contract": evidence_contract,
                "route": route.value,
                "model": (os.environ.get("GENERATION_VISION_MODEL_ID") if media_items and os.environ.get("GENERATION_VISION_URL") else None)
                         or os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B"),
                "generation": {"max_tokens": int(tokens), "temperature": 0.0},
                "context_budget_mode": context_budget_mode,
                "answer_contract": answer_contract,
                "evidence_format": evidence_format,
                "structured_output": {
                    "enabled": typed_contract_enabled,
                    "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None,
                    "citation_id_count": len(typed_allowed_ids) if typed_contract_enabled else 0,
                },
                "reader_intervention": {
                    "name": "M15_I_K_MULTI_HOP_REASONING_HINT",
                    "enabled": multi_hop_hint_enabled,
                },
            }
            canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if key:
                reader_fingerprint = hmac.new(key.encode(), canonical, hashlib.sha256).hexdigest()
                reader_fingerprint_dispatch_count += 1
            item = {
                "request_id": str(ledger.request_id),
                "authorized_step_id": str(authorized_step_id),
                "reason": str(reason),
                "route": route.value,
                "model": body["model"],
                "generation": dict(body["generation"]),
                "answer_contract": answer_contract,
                "evidence_format": evidence_format,
                "structured_output": dict(body["structured_output"]),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt_chars": len(prompt),
                "media": body["media"],
                "evidence_contract": evidence_contract,
                "reader_intervention": dict(body["reader_intervention"]),
                "reader_input_fingerprint": reader_fingerprint,
                "reader_input_fingerprint_status": reader_fingerprint_status,
                "dispatch_started": False,
                "provider_call_count": 0,
                "finished": False,
            }
            reader_dispatches.append(item)
            if private_reader_record_dir:
                private_reader_payloads[str(authorized_step_id)] = {
                    "authorized_step_id": str(authorized_step_id),
                    "prompt": prompt,
                    "media_items": [str(value) for value in media_items],
                    "raw_response": None,
                }
            return item

        def reader_fingerprint_meta(meta: Dict[str, Any]) -> None:
            meta["reader_input_fingerprint"] = reader_fingerprint
            meta["reader_input_fingerprint_status"] = reader_fingerprint_status
            meta["reader_input_fingerprint_dispatch_count"] = reader_fingerprint_dispatch_count
            meta["reader_dispatches"] = reader_dispatches
            meta["reader_intervention"] = {
                "name": "M15_I_K_MULTI_HOP_REASONING_HINT",
                "enabled": multi_hop_hint_enabled,
            }
        # The deployed Qwen endpoint has a 16384-token context limit. Keep
        # evidence packaging bounded at generation time as well as at item
        # count: visual assets remain attached separately, while OCR/text is
        # clipped per block so a five-item context cannot become a 25k-token
        # request. The canonical ID and media metadata are always retained.
        def pack_evidence(max_evidence_chars: int, floor_per_evidence: int = 1200) -> str:
            nonlocal last_evidence_pack_observation, evidence_text_packaging_elapsed_ms
            packaging_started = time.perf_counter()
            max_chars_per_evidence = max(floor_per_evidence, max_evidence_chars // max(1, len(evidence)))
            ev_blocks = []
            observed_blocks = []
            source_document_count = 0
            source_component_count = 0
            for source_index, ev in enumerate(evidence):
                original_text = (ev.text or "").strip()
                if original_text and is_transcript(ev):
                    original_text = (f"Speech recognised in {ev.source_name}, {ev.start_timestamp:.1f}–"
                                     f"{ev.end_timestamp:.1f} s: \"{original_text}\"")
                evidence_text = original_text
                if not evidence_text and (ev.metadata or {}).get("attachment_placeholder"):
                    evidence_text = str(ev.metadata["attachment_placeholder"])
                elif not evidence_text and delivery is not None and str(ev.candidate_id) in delivery.handed_over:
                    evidence_text = ATTACHED_IMAGE_NOTE  # ties this citation to the image
                original_chars = len(evidence_text)
                original_text_or_note = evidence_text
                truncated = False
                if len(evidence_text) > max_chars_per_evidence:
                    evidence_text = evidence_text[:max_chars_per_evidence].rstrip() + " …[evidence_text_truncated]"
                    truncated = True
                candidate_id = str(ev.candidate_id)
                document = ev.source_id or ev.source_name
                if handles is not None and str(document) == candidate_id:  # no document of its own
                    document = (ev.source_name if str(ev.source_name) != candidate_id
                                else handles.label(candidate_id))
                source_context = bool((ev.metadata or {}).get("source_context"))
                component_summary = (ev.metadata or {}).get("source_context_component_summary")
                if isinstance(component_summary, dict):
                    source_context = True
                if evidence_format == "source_structured_v1":
                    components = [
                        part.strip()
                        for part in re.split(r"\n\n(?=Source title:\s*)", evidence_text)
                        if part.strip()
                    ] if source_context else [evidence_text]
                    # The serializer can prepend a request-context title;
                    # it is a wrapper, not an independent supporting source.
                    if source_context and len(components) > 1 and not components[0].startswith("Source title:"):
                        components = components[1:]
                    if not components:
                        components = [evidence_text]
                    source_document_count += 1
                    source_component_count += len(components)
                    structured_lines = [
                        "<SOURCE_DOCUMENT>",
                        f"source_index: {source_index}",
                        f"authorized_source_id: {document}",
                        f"component_count: {len(components)}",
                    ]
                    for component_index, component in enumerate(components):
                        structured_lines.extend([
                            f"<SOURCE_COMPONENT index={component_index}>",
                            component,
                            "</SOURCE_COMPONENT>",
                        ])
                    structured_lines.append("</SOURCE_DOCUMENT>")
                    delivered_content = "\n".join(structured_lines)
                else:
                    delivered_content = evidence_text
                    source_document_count += 1
                    source_component_count += 1
                table_structure_available = (
                    str(ev.modality or "").upper() == "TABLE"
                    or len([line for line in original_text.splitlines() if "|" in line]) >= 2
                )
                table_structure_delivered = bool(
                    table_structure_available
                    and len([line for line in delivered_content.splitlines() if "|" in line]) >= 2
                )
                observed_blocks.append({
                    "candidate_id": str(ev.candidate_id),
                    "source_text_chars": original_chars,
                    "delivered_text_chars": len(evidence_text),
                    "delivered_source_chars": (len(original_text_or_note[:max_chars_per_evidence].rstrip())
                                               if truncated else original_chars),
                    "truncated": truncated,
                    "truncation_reason": "E0_PER_BLOCK_LIMIT" if truncated else None,
                    "source_component_count": len(components) if evidence_format == "source_structured_v1" else 1,
                    "table_structure_available": table_structure_available,
                    "table_structure_delivered": table_structure_delivered,
                })
                ev_blocks.append(
                    "\n".join([
                        "<EVIDENCE>",
                        f"citation_id: {handles.token(candidate_id) if handles else ev.citation_token or f'[{ev.candidate_id}]'}",
                        f"candidate_id: {handles.label(candidate_id) if handles else ev.candidate_id}",
                        f"document: {document}",
                        f"page: {ev.page_number if ev.page_number is not None else 'n/a'}",
                        f"modality: {ev.modality}",
                        *([f"time: {ev.start_timestamp:.3f}s–{ev.end_timestamp:.3f}s"] if ev.start_timestamp is not None or ev.end_timestamp is not None else []),
                        "",
                        "content:",
                        delivered_content,
                        "</EVIDENCE>",
                    ])
                )
            last_evidence_pack_observation = {
                "format": evidence_format,
                "max_evidence_chars": int(max_evidence_chars),
                "max_chars_per_evidence": int(max_chars_per_evidence),
                "blocks": observed_blocks,
                "source_document_count": source_document_count,
                "source_component_count": source_component_count,
                "table_blocks_available": sum(bool(block["table_structure_available"]) for block in observed_blocks),
                "table_blocks_serialized": sum(bool(block["table_structure_delivered"]) for block in observed_blocks),
                "table_blocks_truncated": sum(
                    bool(block["table_structure_available"] and block["truncated"]) for block in observed_blocks
                ),
            }
            elapsed_ms = (time.perf_counter() - packaging_started) * 1000.0
            evidence_text_packaging_elapsed_ms += elapsed_ms
            last_evidence_pack_observation["text_packaging_elapsed_ms"] = round(elapsed_ms, 3)
            return "\n\n".join(ev_blocks)

        # What the reader can be given, decided before anything is worded or
        # offered for citation.  The opt-in context packager chooses its own
        # representation.
        delivery: Optional[ReaderDelivery] = None
        handles: Optional[CitationHandles] = None  # short prompt labels for the delivered IDs
        selected_evidence = evidence
        if context_budget_mode == "E0_CURRENT" and route in (
            ProductionRoute.QWEN_TEXT, ProductionRoute.QWEN_IMAGE, ProductionRoute.ASR_QWEN
        ):
            sends_images = route == ProductionRoute.QWEN_IMAGE
            handoff_blocked = None
            if not sends_images and needs_handoff(evidence):
                if os.environ.get("MMR_READER_TYPED_CONTRACT", "").strip().lower() == CONTRACT_ANSWER_CITATIONS:
                    handoff_blocked = "READER_CONTRACT_UNSUPPORTED"  # not offered by the vision reader
                else:
                    handoff_blocked = self._image_handoff_blocked()
            image_cap = native_image_cap if sends_images and native_evidence_packaging_enabled else 1
            delivery = plan_reader_delivery(
                evidence, sends_images=sends_images, input_image=input_image, handoff_blocked=handoff_blocked,
                image_cap=min(image_cap, getattr(self, "max_image_pages", 5)),
            )
            evidence = delivery.evidence

        minicpm_route = route in (
            ProductionRoute.MINICPM_AUDIO, ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL
        )
        native: Optional[NativeDelivery] = None
        temporal_handoff_meta: Dict[str, Any] = {}
        joint_av_meta: Dict[str, Any] = {}
        excerpt_clip: Optional[TemporalVideoHandoff] = None
        delivered_video: Dict[str, Any] = {}
        joint_av_enabled = False
        if minicpm_route:
            # One recording or video per call: only what is in it can be cited.
            temporal_handoff_enabled = os.environ.get("MMR_TEMPORAL_VIDEO_HANDOFF", "1").strip().lower() in {"1", "true", "yes", "on"}
            joint_av_enabled = os.environ.get("MMR_NATIVE_JOINT_AV", "0").strip().lower() in {"1", "true", "yes", "on"}
            max_intervals = max(1, int(os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_INTERVALS", "4")))
            max_total_s = float(os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_SECONDS", "60"))
            native = plan_native_delivery(
                evidence,
                takes_video=route != ProductionRoute.MINICPM_AUDIO,
                input_audio=input_audio,
                input_video=input_video,
                attachments_are_evidence=getattr(self, "attachment_evidence_enabled", True),
                retrieved_audio_only=prefer_retrieved_audio_for_reader,
                # The excerpt writer keeps no sound, so the joint path gets the source.
                excerpt_video=temporal_handoff_enabled and not joint_av_enabled,
                max_intervals=max_intervals,
                max_total_s=max_total_s,
            )
            temporal_handoff_meta = {
                "enabled": temporal_handoff_enabled,
                "status": "DISABLED" if not temporal_handoff_enabled else "NOT_APPLIED",
                "reason": "DISABLED_BY_SETTING" if not temporal_handoff_enabled else (
                    "ATTACHED_VIDEO_SENT_WHOLE" if native.kind == "video" and input_video else "NO_VIDEO_INTERVAL"
                ),
            }
            joint_av_meta = {
                "enabled": joint_av_enabled,
                "status": "DISABLED" if not joint_av_enabled else "NOT_APPLIED",
                "reason": "OPT_IN_DISABLED" if not joint_av_enabled else "NO_VIDEO_SOURCE",
            }
            if temporal_handoff_enabled and joint_av_enabled:
                # The current temporal handoff writer is visual-only.  Do not
                # feed its silent clip to the explicit joint path; preserve
                # the source audio and record the incompatibility instead.
                temporal_handoff_meta = {
                    "enabled": True,
                    "status": "REFUSED",
                    "reason": "JOINT_AV_REQUIRES_SOURCE_AUDIO",
                }
            if native.excerpt:
                kept = os.environ.get("MMR_TEMPORAL_HANDOFF_DIR")
                try:
                    excerpt_clip = prepare_temporal_handoff_from_evidence(
                        native.excerpt,
                        input_video=None,
                        workdir=Path(kept or str(ROOT / "data" / "temporal_handoff")),
                        allowed_roots=list(getattr(getattr(self, "media_settings", None), "roots", []) or []),
                        # No more than the video model reads, or it would skip some of them.
                        max_frames=max(1, min(self.max_sampled_video_frames, int(
                            os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_FRAMES", str(self.max_sampled_video_frames))))),
                        max_intervals=max_intervals,
                        max_total_s=max_total_s,
                    )
                    temporal_handoff_meta = excerpt_clip.to_dict()
                    temporal_handoff_meta["enabled"] = True
                    if not kept and temporary_files is not None:
                        temporary_files.append(excerpt_clip.clip_path)
                    native = without_unseen(native, excerpt_clip.frame_times_s)
                except (TemporalHandoffError, OSError, ValueError) as exc:
                    # Never fall back to handing the reader the whole source.
                    native = without_excerpt(native, "VIDEO_EXCERPT_FAILED")
                    temporal_handoff_meta = {
                        "enabled": True,
                        "status": "REFUSED",
                        "reason": type(exc).__name__,
                        "detail": str(exc),
                    }
            if native.kind == "video" and not (input_video and str(native.path) == str(input_video)):
                # A video is cited by the time the reader is shown, not by a retrieved segment inside it.
                if excerpt_clip is not None:
                    native, replaced, delivered = as_delivered(
                        native, excerpt_clip.intervals, excerpt_clip.source_duration_s,
                        excerpt_clip.interval_frame_counts)
                elif native.path:
                    try:
                        length = video_duration(Path(native.path))
                    except (TemporalHandoffError, OSError, ValueError):
                        length = 0.0
                    native, replaced, delivered = as_delivered(native, [(0.0, length)] if length > 0 else [], length)
                else:
                    replaced, delivered = [], []
                if delivered:
                    delivered_video = {"replaced": replaced, "items": delivered}
            sent_ids = set(native.media_ids)
            for item in native.evidence:
                form = (f"NATIVE_{native.kind.upper()}" if str(item.candidate_id) in sent_ids and not is_transcript(item)
                        else "SPEECH_TEXT" if is_transcript(item) else "TEXT")
                item.metadata["delivered_as"] = form
            delivery = native
            evidence = native.evidence
        delivery_record: Dict[str, Any] = {}

        def note_delivery(prompt: Optional[str] = None, media_ids: Sequence[str] = ()) -> None:
            """Record what the reader gets.  ``prompt`` is the one about to be sent."""
            shortened: List[Dict[str, Any]] = []
            omitted: List[Dict[str, Any]] = []
            # A prompt about an attachment carries no packed evidence, so nothing is said about its length.
            if prompt is not None and ev_text and (m18b_handles_enabled or ev_text in prompt):
                shortened, omitted = shortened_rows(evidence, last_evidence_pack_observation.get("blocks", []), media_ids)
                omitted += [{"candidate_id": str(i), "reason": "CONTEXT_BUDGET_OMITTED"}
                            for i in last_evidence_pack_observation.get("omitted_candidate_ids", [])]
            gone = {row["candidate_id"] for row in omitted}
            record: Dict[str, Any] = {
                "media_removed": media_removed,
                "withheld": (delivery.withheld if delivery is not None else []) + omitted,
                "handed_to_vision_reader": delivery.handed_over if delivery is not None else [],
                "partial": [row for row in (delivery.partial if delivery is not None else [])
                            if row["candidate_id"] not in gone],
                "truncated": shortened,
            }
            delivery_record.clear()
            delivery_record.update({key: value for key, value in record.items() if value})
            if delivery_record and execution_observation is not None:
                execution_observation["reader_delivery"] = delivery_record  # kept if the call fails

        note_delivery()
        if selected_evidence and not evidence:
            return "INSUFFICIENT_EVIDENCE", {
                "reader_delivery": delivery_record,
                "temporal_video_handoff": temporal_handoff_meta,
                "no_readable_evidence": True,
                "reader_physical_dispatch_count": 0,
                "dispatch_count": 0,
            }

        ev_text = pack_evidence(12000)
        allowed_tokens = [ev.citation_token or f"[{ev.candidate_id}]" for ev in evidence]
        allowed_token_text = ", ".join(allowed_tokens)
        typed_contract_enabled = (
            os.environ.get("MMR_READER_TYPED_CONTRACT", "").strip().lower()
            == CONTRACT_ANSWER_CITATIONS
            and not minicpm_route
            and route in (ProductionRoute.QWEN_TEXT, ProductionRoute.QWEN_IMAGE, ProductionRoute.ASR_QWEN)
        )
        m18b_handles_enabled = False
        if m18b_handle_requested:
            if (
                route != ProductionRoute.QWEN_IMAGE
                or not typed_contract_enabled
                or not native_evidence_packaging_enabled
                or context_budget_mode != "E0_CURRENT"
            ):
                raise ModelUnavailableError(
                    "M18-B evidence handles require QWEN_IMAGE, typed citations, M16-O native packaging, and E0_CURRENT"
                )
            if os.environ.get("MMR_M16W_SOURCE_BINDING", "0").strip().lower() in {"1", "true", "yes", "on"}:
                raise ModelUnavailableError("M18-B evidence handles require M16-W source binding to be disabled")
            m18b_handles_enabled = True
        # M15-I-K diagnostic intervention. It is disabled by default and is
        # scoped to the existing typed Qwen-reader call: it cannot alter
        # retrieval, evidence selection, citation authorization, or dispatch
        # count.
        multi_hop_hint_enabled = (
            typed_contract_enabled
            and os.environ.get("MMR_M15K_MULTI_HOP_HINT", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        typed_allowed_ids = [str(item.candidate_id) for item in evidence]
        typed_format = typed_response_format(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None
        answer_contract = (
            CONTRACT_ANSWER_CITATIONS
            if typed_contract_enabled
            else (
                "concise_v1"
                if os.environ.get("MMR_READER_ANSWER_CONTRACT", "").strip().lower() == "concise_v1"
                else "default"
            )
        )
        concise_answer_contract = answer_contract == "concise_v1"
        # The prompt family follows what was selected, so withholding a page does
        # not change the wording asked of the reader.
        prompt_kind = self._choose_answer_prompt(query, route, selected_evidence, ev_text)
        if typed_contract_enabled:
            prompt_kind = answer_prompts.GROUNDED
        elif (prefer_retrieved_audio_for_reader and minicpm_route and evidence
              and not any(is_transcript(item) for item in evidence)):
            # The selected corpus recording is the MiniCPM answer input in
            # this explicit opt-in mode. Keep the audio question in the
            # attachment prompt family instead of wrapping it in the generic
            # evidence-sufficiency/abstention contract.
            prompt_kind = answer_prompts.ATTACHMENT
        if context_budget_mode != "E0_CURRENT" and not minicpm_route:
            prompt_kind = answer_prompts.GROUNDED  # the opt-in context packager keeps its own wording
        if delivery is not None and delivery.handed_over and prompt_kind == answer_prompts.TABLE:
            prompt_kind = answer_prompts.GROUNDED  # the vision reader is not asked for working lines
        # The prompt family and the reply budget are decided from the canonical
        # IDs, so that labelling changes the names in the prompt and nothing else.
        canonical_tokens = allowed_tokens
        answer_tokens = self._answer_tokens(prompt_kind, canonical_tokens)
        # The opt-in typed contract, evidence handles and context packager name
        # evidence their own way and keep it.
        if (getattr(self, "citation_labels", True) and not typed_contract_enabled and not m18b_handle_requested
                and (minicpm_route or context_budget_mode == "E0_CURRENT")):
            handles = CitationHandles.for_evidence(
                [str(item.candidate_id) for item in evidence],
                [query, *(part for item in evidence for part in (
                    item.text, item.source_name, (item.metadata or {}).get("attachment_placeholder")))],
            )
            if handles is not None:
                ev_text = pack_evidence(12000)
                allowed_tokens = [handles.token(str(item.candidate_id)) for item in evidence]
                allowed_token_text = ", ".join(allowed_tokens)
        if typed_contract_enabled:
            prompt_content = answer_prompts.typed_answer_citation_prompt(
                query,
                ev_text,
                typed_allowed_ids,
                multi_hop_hint=multi_hop_hint_enabled,
            )
        elif prompt_kind == answer_prompts.VISUAL:
            prompt_content = answer_prompts.visual_evidence_prompt(
                query, ev_text, allowed_tokens[0]
            )
        elif prompt_kind == answer_prompts.ATTACHMENT:
            attachment_kind = (evidence[0].metadata or {}).get("attachment_kind")
            if prefer_retrieved_audio_for_reader and minicpm_route:
                attachment_kind = "audio"
            prompt_content = answer_prompts.attachment_prompt(
                query, str(attachment_kind), allowed_tokens[0]
            )
        elif prompt_kind == answer_prompts.TABLE:
            prompt_content = answer_prompts.table_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
        else:
            prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)

        ledger = dispatch_ledger or DispatchLedger(
            f"standalone_{uuid.uuid4().hex[:12]}", total_budget=self.max_model_calls
        )

        def run_with_provider_receipt(
            *,
            call: Any,
            prompt: str,
            media_items: Sequence[Any],
            tokens: int,
            step_id: str,
            reason: str,
        ) -> Any:
            if provider_receipt_hook is None:
                return call()
            provider = getattr(self.gateway, "provider", None)
            if minicpm_route:
                profile = "minicpm_o"
                model_id = os.environ.get("MINICPMO_MODEL_ID", "openbmb/MiniCPM-o-4_5")
            else:
                profile = "qwen_generation"
                reader_for = getattr(provider, "reader_for", None)
                model_id = reader_for(media_items)[1] if reader_for else os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B")
            sources = []
            for item in evidence:
                metadata = item.metadata or {}
                sources.append({
                    "source_id": str(item.source_id or item.source_name or item.candidate_id),
                    "candidate_id": str(item.candidate_id),
                    "source_sha256": metadata.get("source_sha256") or metadata.get("video_sha256"),
                })
            context = {
                "request_id": str(ledger.request_id),
                "route": route.value,
                "stage_id": f"{route.value}:{step_id}",
                "step_id": step_id,
                "reason": reason,
                "provider_profile": profile,
                "model_id": str(model_id),
                "prompt": prompt,
                "media": list(media_items),
                "sources": sources,
                "generation": {"max_tokens": int(tokens), "temperature": 0.0},
            }
            result, handle = provider_receipt_hook.dispatch_once(context, call)
            provider_attempt_handles.append(handle)
            return result

        def invoke_reader(prompt: str, media_items: List[Any], tokens: int, *, step_id: str, reason: str, parent_dispatch_id: Optional[str] = None):
            from src.gateway.native_media_integrity import guard_reader_media
            guard_reader_media(evidence,media_items)
            # The vision reader is told again to label what it answered from.  The
            # rule follows the route, not the files attached to one dispatch.
            to_vision = route == ProductionRoute.QWEN_IMAGE or bool(delivery is not None and delivery.handed_over)
            if handles is not None and to_vision and prompt_kind == answer_prompts.GROUNDED:
                prompt = f"{prompt}\n\n{answer_prompts.IMAGE_LABEL_REMINDER}"
            note_delivery(prompt, list(delivery.media_ids) if delivery is not None else [])
            if route == ProductionRoute.QWEN_IMAGE:
                from src.gateway.source_binding import bind_native_sources
                prompt = bind_native_sources(prompt, media_items, evidence,
                                             label=handles.label if handles else str)
            # The primary answer and an explicitly authorized repair are
            # distinct logical stages.  This preserves the existing bounded
            # repair behavior while preventing an accidental second dispatch
            # under the primary step's at-most-once key.
            stage_id = "final_reader" if step_id == "primary_answer" else f"final_reader_{step_id}"
            ledger.authorize(
                stage_id,
                route.value,
                step_id,
                reason=reason,
                max_dispatches=1,
                deadline_seconds=deadline_sec,
                parent_dispatch_id=parent_dispatch_id,
            )
            reader_record = record_reader_fingerprint(
                prompt,
                media_items,
                tokens,
                authorized_step_id=step_id,
                reason=reason,
            )
            def outbound():
                reader_record['dispatch_started'] = True
                with dispatching(handles):
                    return run_with_provider_receipt(
                        call=lambda: self.gateway.generate(**{
                            'prompt':prompt,'media':media_items,'max_tokens':tokens,'temperature':0.0,
                            **({'response_format':typed_format} if typed_format is not None else {}),
                        }),
                        prompt=prompt,
                        media_items=media_items,
                        tokens=tokens,
                        step_id=f"{stage_id}:{step_id}",
                        reason=reason,
                    )

            def preserve_execution():
                if execution_observation is None:
                    return
                native_ids=[str(ev.candidate_id) for path in media_items for ev in evidence
                            if ev.image_path and str(ev.image_path)==str(path)]
                execution_observation.update(
                    dispatches=reader_dispatches,
                    selected_evidence_ids=[str(ev.candidate_id) for ev in evidence],
                    native_evidence_packaging={'candidate_ids':native_ids,'payload_count':len(media_items),
                                              'provider_consumption':'UNOBSERVABLE'},
                    evidence_pack_observation=dict(last_evidence_pack_observation),
                    completion_length_exhausted=any(r.get('finish_reason')=='length' for r in reader_dispatches),
                    repair_requested=any(r.get('authorized_step_id')!='primary_answer' for r in reader_dispatches),
                    repair_denied=any(r.get('authorized_step_id')!='primary_answer' and r.get('fence_reason') for r in reader_dispatches),
                )
            try:
                result, record = ledger.invoke(
                    stage_id,
                    route.value,
                    step_id,
                    outbound,
                    reason=reason,
                    deadline_seconds=deadline_sec,
                    parent_dispatch_id=parent_dispatch_id,
                )
            except BaseException as exc:
                snapshot = ledger.snapshot()
                dispatch_record = next(
                    (row for row in reversed(snapshot.get("physical_dispatches", [])) if row.get("authorized_step_id") == step_id),
                    None,
                )
                _finish_reader_dispatch(reader_record, dispatch_record, error=exc)
                preserve_execution()
                raise
            _finish_reader_dispatch(reader_record, record, result=result)
            preserve_execution()
            return result, record

        def invoke_minicpm(
            fn: Any,
            *,
            step_id: str,
            reason: str,
            parent_dispatch_id: Optional[str] = None,
            fingerprint_prompt: Optional[str] = None,
            fingerprint_media: Sequence[Any] = (),
        ):
            ledger.authorize(
                "perception_or_reader",
                route.value,
                step_id,
                reason=reason,
                max_dispatches=1,
                deadline_seconds=deadline_sec,
                parent_dispatch_id=parent_dispatch_id,
            )
            reader_record = None
            if fingerprint_prompt is not None:
                note_delivery(fingerprint_prompt, list(delivery.media_ids) if delivery is not None else [])
                reader_record = record_reader_fingerprint(
                    fingerprint_prompt,
                    fingerprint_media,
                    answer_tokens,
                    authorized_step_id=step_id,
                    reason=reason,
                )
                if reader_record is not None:
                    reader_record["dispatch_started"] = True
            def outbound_minicpm():
                with dispatching(handles):
                    return run_with_provider_receipt(
                        call=fn,
                        prompt=fingerprint_prompt or "",
                        media_items=fingerprint_media,
                        tokens=answer_tokens,
                        step_id=step_id,
                        reason=reason,
                    )
            try:
                result, record = ledger.invoke(
                    "perception_or_reader",
                    route.value,
                    step_id,
                    outbound_minicpm,
                    reason=reason,
                    deadline_seconds=deadline_sec,
                    parent_dispatch_id=parent_dispatch_id,
                )
            except BaseException as exc:
                snapshot = ledger.snapshot()
                dispatch_record = next(
                    (row for row in reversed(snapshot.get("physical_dispatches", [])) if row.get("authorized_step_id") == step_id),
                    None,
                )
                _finish_reader_dispatch(reader_record, dispatch_record, error=exc)
                raise
            _finish_reader_dispatch(reader_record, record, result=result)
            return result, record

        def finish_inner(raw_answer: str, meta: Dict[str, Any], complete: bool = True) -> Tuple[str, Dict[str, Any]]:
            """Turn the reasoner's reply into the answer text and record how it was made."""
            answer = raw_answer.strip()
            meta["reader_reply_empty"] = not answer
            if handles is not None:
                answer = handles.restore(answer)  # canonical IDs from here on
            meta["answer_prompt"] = prompt_kind
            meta["typed_contract"] = {
                "enabled": typed_contract_enabled,
                "status": "NOT_APPLICABLE",
                "citations": [],
                "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None,
            }
            reader_fingerprint_meta(meta)
            if delivery_record:
                meta["reader_delivery"] = delivery_record
            meta["calculations"] = []
            meta["calculation_failures"] = []
            if m18b_handle_requested:
                meta["evidence_handle_resolution"] = {
                    "enabled": m18b_handles_enabled,
                    "status": "NOT_APPLICABLE",
                    "emitted_handles": [],
                    "resolved_candidate_ids": [],
                    "resolved_source_ids": [],
                    "registry": [dict(row) for row in m18b_handle_registry.entries]
                    if m18b_handle_registry is not None else [],
                }
            if typed_contract_enabled:
                try:
                    typed = parse_typed_answer(answer, CONTRACT_ANSWER_CITATIONS, typed_allowed_ids)
                    if m18b_handles_enabled:
                        emitted_handles = list(typed.citations)
                        if typed.status == TYPED_ANSWERED:
                            resolved = resolve_evidence_handles(
                                emitted_handles,
                                typed.answer,
                                m18b_handle_registry,
                            )
                            candidate_ids = [str(row["candidate_id"]) for row in resolved]
                            source_ids = [str(row["canonical_source_id"]) for row in resolved]
                            typed = type(typed)(
                                answer=typed.answer,
                                status=typed.status,
                                citations=tuple(candidate_ids),
                                contract=typed.contract,
                            )
                            meta["evidence_handle_resolution"].update(
                                status="RESOLVED",
                                emitted_handles=emitted_handles,
                                resolved_candidate_ids=candidate_ids,
                                resolved_source_ids=source_ids,
                            )
                        else:
                            meta["evidence_handle_resolution"].update(
                                status="ABSTAINED",
                                emitted_handles=emitted_handles,
                            )
                    meta["typed_contract"] = {
                        "enabled": True,
                        "status": typed.status,
                        "citations": list(typed.citations),
                        "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids),
                    }
                    if typed.status == TYPED_ANSWERED:
                        canonicalization = {
                            "name": "M15_I_L_GOLD_BLIND_EVIDENCE_CANONICALIZER",
                            "enabled": answer_canonicalization_enabled,
                            "changed": False,
                            "reason": "DISABLED",
                        }
                        if answer_canonicalization_enabled:
                            evidence_by_id = {str(item.candidate_id): item.text or "" for item in evidence}
                            cited_evidence = [
                                evidence_by_id[citation_id]
                                for citation_id in typed.citations
                                if citation_id in evidence_by_id
                            ]
                            normalized = canonicalize_answer(
                                typed.answer,
                                query,
                                cited_evidence,
                            )
                            canonicalization.update(
                                {
                                    "changed": normalized.changed,
                                    "reason": normalized.reason,
                                }
                            )
                            typed = type(typed)(
                                answer=normalized.answer,
                                status=typed.status,
                                citations=typed.citations,
                                contract=typed.contract,
                            )
                        if answer_canonicalization_enabled:
                            meta["answer_canonicalization"] = canonicalization
                        # Keep the value approved by the typed parser for the
                        # public answer field. Citation tokens remain on the
                        # internal verifier string until authorization passes.
                        meta["_canonical_answer_for_release"] = canonical_answer_for_release(typed)
                        token_by_id = {
                            str(item.candidate_id): str(item.citation_token or f"[{item.candidate_id}]")
                            for item in evidence
                        }
                        answer = attach_authorized_citations(typed, token_by_id)
                    else:
                        answer = ""
                except (TypedContractError, ValueError) as exc:
                    if m18b_handle_requested:
                        meta["evidence_handle_resolution"].update(
                            status="REJECTED",
                            error_code=getattr(exc, "code", None),
                            error_type=type(exc).__name__,
                        )
                    meta["typed_contract"] = {
                        "enabled": True,
                        "status": "INVALID",
                        "citations": [],
                        "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids),
                        "error_type": type(exc).__name__,
                    }
                    answer = ""
            elif prompt_kind == answer_prompts.TABLE:
                # The working line is scratch work; only the answer line is kept.
                table_answer = answer_prompts.final_answer(answer, complete=complete)
                outcome = apply_calculations(table_answer)
                answer = answer_prompts.tidy_answer(outcome.answer)
                meta["calculations"] = outcome.calculations
                meta["calculation_failures"] = outcome.failures
                source_context_table = prompt_kind == answer_prompts.TABLE and any(
                    bool((item.metadata or {}).get("source_context"))
                    and "Table (one row per line, cells separated by |):" in str(item.text or "")
                    for item in evidence
                )
                if (
                    source_context_table
                    and re.search(r"\bby\s+how\s+many\b", query or "", re.IGNORECASE)
                    and not declines_to_answer(answer)
                ):
                    source_text = "\n".join(
                        str(item.text or "")
                        for item in evidence
                        if bool((item.metadata or {}).get("source_context"))
                    )
                    valid_difference, difference_reason, computed_difference = validate_grounded_difference(
                        table_answer,
                        strip_citations(answer),
                        source_text,
                        outcome,
                        question=query,
                        allow_named_rows=os.environ.get(
                            "MMR_TABLE_NAMED_ROW_COMPARISONS", "0"
                        ).strip().lower() in {"1", "true", "yes", "on"},
                    )
                    meta["source_context_difference_validation"] = {
                        "status": "ACCEPTED" if valid_difference else "REJECTED",
                        "reason": difference_reason,
                        "computed_difference": computed_difference,
                    }
                    if not valid_difference:
                        # Preserve the existing citation verifier and abstention
                        # path; an unsupported numeric conclusion is never
                        # released merely because it names an authorized source.
                        answer = ""
                if source_context_table and answer:
                    if handles is not None:  # a bare label at the end, as for a bare ID
                        answer = handles.restore(bracket_terminal_known_citation(answer, handles.labels))
                    answer = bracket_terminal_known_citation(
                        answer,
                        [str(item.candidate_id) for item in evidence if item.candidate_id],
                    )
            _write_private_reader_record(answer, prompt_kind)
            return answer, meta

        def finish(raw_answer: str, meta: Dict[str, Any], complete: bool = True) -> Tuple[str, Dict[str, Any]]:
            handle = provider_attempt_handles[-1] if provider_attempt_handles else None
            try:
                released = finish_inner(raw_answer, meta, complete=complete)
            except BaseException as exc:
                if provider_receipt_hook is not None and handle is not None:
                    provider_receipt_hook.application_outcome(
                        handle,
                        status="APPLICATION_RELEASE_FAILED",
                        raw_answer=raw_answer,
                        error=exc,
                    )
                raise
            if provider_receipt_hook is not None and handle is not None:
                public_answer, public_meta = released
                contract = public_meta.get("typed_contract") or {}
                answer_status = contract.get("status") or (
                    "ABSTAINED" if declines_to_answer(public_answer) else "ANSWERED"
                )
                provider_receipt_hook.application_outcome(
                    handle,
                    status="RELEASED" if public_answer else "WITHHELD",
                    raw_answer=raw_answer,
                    public_answer=public_answer,
                    answer_status=str(answer_status),
                )
            return released

        # 1. MiniCPM Route (:8004)
        if minicpm_route:
            native_route_text_only = False
            if prompt_kind == answer_prompts.ATTACHMENT:
                minicpm_prompt = prompt_content
            else:
                minicpm_prompt = (
                    f"You are a multimodal search reasoner. Answer factually based on the evidence.\n\n"
                    f"{prompt_content}\n\n"
                    f"Allowed citation tokens: {allowed_token_text}. Output one short answer sentence. "
                    "The final characters of your answer must be one or more allowed citation tokens. "
                    "If uncertain, say insufficient evidence and still cite the audio or video evidence used. "
                    "Do not invent citation IDs."
                )
            audio_path = native.path if native.kind == "audio" else None
            if prefer_retrieved_audio_for_reader:
                # An audio attachment can be a CLAP search cue rather than
                # reader evidence.  In this explicitly opted-in mode, dispatch
                # only a selected corpus asset that passed the media-root gate.
                if not audio_path:
                    return "INSUFFICIENT_EVIDENCE", {
                        "audio_evidence_delivery": {
                            "status": "REFUSED",
                            "reason": "NO_SELECTED_AUTHORIZED_AUDIO_ASSET",
                        },
                        "reader_physical_dispatch_count": 0,
                        "dispatch_count": 0,
                    }
                if any(is_transcript(item) for item in evidence):
                    attached = next(item for item in evidence if str(item.candidate_id) in set(native.media_ids))
                    span = (f", {attached.start_timestamp:.1f}–{attached.end_timestamp:.1f} s"
                            if attached.start_timestamp is not None and attached.end_timestamp is not None else "")
                    minicpm_prompt += (
                        f"\n\nThe attached recording is {attached.source_name}{span}, "
                        f"cited as {handles.token(str(attached.candidate_id)) if handles else attached.citation_token}: "
                        "use it for how it sounds. "
                        "Speech passages in the evidence are recognised speech: use them for what was said. "
                        "Each names its own recording and time, which may not be the attached one."
                    )
                else:
                    minicpm_prompt += (
                        "\n\nThe attached recording is the selected, authorized corpus audio and is the answer evidence. "
                        "Do not use the separate audio search cue as answer evidence."
                    )
            speech = speech_evidence(query, audio_path, evidence) if audio_path else {}
            if speech.get("status") == NO_SPEECH:
                return "INSUFFICIENT_EVIDENCE", {
                    "speech_evidence": speech,
                    "reader_physical_dispatch_count": 0,
                    "dispatch_count": 0,
                }
            reader_video_path = native.path if native.kind == "video" else None
            if excerpt_clip is not None:
                reader_video_path = excerpt_clip.clip_path
                minicpm_prompt = (
                    f"{minicpm_prompt}\n\n"
                    "The attached video is a bounded temporal excerpt selected from the authorized evidence. "
                    "Use only this excerpt; do not infer unseen source content. "
                    + excerpt_note(Path(excerpt_clip.source_path).name, excerpt_clip.intervals,
                                   excerpt_clip.interval_frame_counts)
                )
            if reader_video_path and not joint_av_enabled:
                minicpm_prompt += (
                    "\n\nYou are shown frames only and hear no sound. What was said is known only from speech "
                    "passages in the evidence, if there are any."
                )
            if route == ProductionRoute.MINICPM_AUDIO and audio_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_audio(minicpm_prompt, audio_path=audio_path, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_audio", reason="authorized_audio_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(audio_path,))
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and joint_av_enabled and reader_video_path:
                generate_joint = getattr(self.minicpm, "generate_joint_video", None)
                if not callable(generate_joint):
                    raise ModelUnavailableError("native joint audio-visual client path is not available")
                intervals = []
                for item in evidence:
                    if str(item.modality).upper() not in {"VIDEO", "VIDEO_SEGMENT"}:
                        continue
                    if item.start_timestamp is not None and item.end_timestamp is not None:
                        intervals.append([float(item.start_timestamp), float(item.end_timestamp)])
                try:
                    res, _ = invoke_minicpm(
                        lambda: generate_joint(
                            minicpm_prompt,
                            video_path=reader_video_path,
                            max_frames=self.max_sampled_video_frames,
                            max_new_tokens=answer_tokens,
                            temperature=0.0,
                            intervals=intervals or None,
                            workdir=os.environ.get("MMR_NATIVE_JOINT_AV_WORKDIR") or None,
                        ),
                        step_id="minicpm_joint_av",
                        reason="authorized_native_joint_audio_visual_answer",
                        fingerprint_prompt=minicpm_prompt,
                        fingerprint_media=(reader_video_path,),
                    )
                    joint_av_meta = dict(res.get("joint_av_delivery") or {})
                    joint_av_meta["enabled"] = True
                except Exception:
                    # An explicit joint request must never silently degrade to
                    # video-only or text.  The outer controller converts this
                    # to a normal model-error abstention.
                    joint_av_meta = {
                        "enabled": True,
                        "status": "REFUSED",
                        "reason": "JOINT_AV_PREPARATION_OR_PROVIDER_ERROR",
                    }
                    raise
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and reader_video_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_video(minicpm_prompt, video_path=reader_video_path, max_frames=self.max_sampled_video_frames, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_video", reason="authorized_audio_visual_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(reader_video_path,))
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and audio_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_audio(minicpm_prompt, audio_path=audio_path, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_audio", reason="authorized_audio_visual_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(audio_path,))
            elif not any(str(item.text or "").strip() for item in evidence):
                # A native route with no approved recording and no text has
                # nothing to answer from.
                return "INSUFFICIENT_EVIDENCE", {
                    "native_evidence_delivery": {"status": "REFUSED", "reason": "NO_AUTHORIZED_NATIVE_MEDIA"},
                    "reader_physical_dispatch_count": 0,
                    "dispatch_count": 0,
                }
            else:
                native_route_text_only = True
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_text(minicpm_prompt, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_text", reason="authorized_multimodal_text_fallback", fingerprint_prompt=minicpm_prompt)
            ans = res.get("text", "").strip()
            dur = time.time() - t0
            # Only measured values are reported.  The service does not return
            # token counts, so these are estimates and flagged as such; memory
            # use is not known here and is left at zero.
            meta = {
                "model": "openbmb/MiniCPM-o-4_5",
                "gpu": getattr(self.minicpm, "base_url", "minicpm-o service"),
                "input_tokens": len(minicpm_prompt) // 4,
                "output_tokens": len(ans) // 4,
                "evidence_tokens": len(ev_text) // 4,
                "tokens_estimated": True,
                "gpu_seconds": round(dur, 3),
                "vram_mb": 0,
                "audio_seconds": float(res.get("audio_seconds") or 0.0),
                "video_seconds": float(res.get("video_seconds") or 0.0),
                "video_frames": int(res.get("frames_sampled") or 0),
                "temporal_video_handoff": temporal_handoff_meta,
                "joint_av_delivery": joint_av_meta,
                "native_route_text_only": native_route_text_only,
                "speech_evidence": speech,
                "delivered_video": delivered_video,
                "media_delivery": self._media_delivery_record(
                    native, evidence, excerpt_clip,
                    attached=(input_audio, input_video), sound=joint_av_enabled and bool(reader_video_path),
                ),
            }
            return finish(ans, meta)

        # 2. Qwen Route (:8003)
        else:
            native_packaging_started = time.perf_counter()
            media = []
            image_candidate_ids: List[str] = []
            context_package = None
            if context_budget_mode != "E0_CURRENT":
                context_package = self.context_packager.pack(
                    [asdict(item) for item in evidence],
                    mode=context_budget_mode,
                    query=query,
                    include_images=context_budget_mode in {"bounded_visual", "text_plus_visual"},
                    image_only=context_budget_mode == "bounded_visual",
                )
                ev_text = context_package.serialized_text
                allowed_tokens = [item.citation_token for item in context_package.blocks]
                last_evidence_pack_observation = {
                    "mode": context_budget_mode,
                    "status": context_package.status,
                    "blocks": [
                        {
                            "candidate_id": item.candidate_id,
                            "source_text_chars": item.source_text_length,
                            "delivered_text_chars": item.serialized_text_length,
                            "truncated": bool(item.truncated),
                            "truncation_reason": item.truncation_reason,
                        }
                        for item in context_package.blocks
                    ],
                    "omitted_candidate_ids": list(context_package.omitted_candidate_ids),
                }
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                media = list(context_package.media_payloads)
                image_candidate_ids = [item.candidate_id for item in context_package.images]
                if context_package.status == "INSUFFICIENT_BUDGET":
                    raise ModelUnavailableError("P30G context packager rejected an oversized request before model delivery")
            # The deployed Qwen service has a finite multimodal context. Keep
            # all selected page references in CanonicalEvidence, but send at
            # most one visual asset to generation by default, preferring the
            # user image. M16-O's explicit opt-in packaging intervention sends
            # a bounded set of selected native images so a relevant image is
            # not replaced by the first visual distractor.
            if context_package is None:
                media = list(delivery.media) if delivery else []
                image_candidate_ids = list(delivery.media_ids) if delivery else []
            native_image_packaging_elapsed_ms = (time.perf_counter() - native_packaging_started) * 1000.0
            if m18b_handles_enabled:
                m18b_handle_registry = build_evidence_handle_registry(evidence, ev_text, media)
                handle_evidence_text = render_evidence_with_handles(ev_text, m18b_handle_registry)
                typed_allowed_ids = m18b_handle_registry.allowed_handles
                if not typed_allowed_ids:
                    raise ModelUnavailableError("M18-B produced no authorized, physically delivered evidence handles")
                typed_format = typed_response_format(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids)
                prompt_content = answer_prompts.typed_answer_handle_prompt(
                    query,
                    handle_evidence_text,
                    typed_allowed_ids,
                )
            if prompt_kind == answer_prompts.ATTACHMENT and not media:
                # The image could not be handed over; fall back to the evidence wording.
                prompt_kind = answer_prompts.GROUNDED
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
            # Characters are not tokens: a page of figures with its image can
            # pass the reasoner's context limit at 12,000 characters.  The
            # service then names the input length, so shorten the evidence
            # text to fit and ask again (at most three times; a refused
            # request costs no model time).
            overflow_retries = 0
            lengthened = False
            attempts: List[Tuple[int, int]] = []  # (evidence chars, input tokens)
            while True:
                try:
                    if overflow_retries:
                        reader_step_id = f"context_retry_{overflow_retries}"
                        reader_step_reason = "explicit_context_overflow_repair"
                    elif lengthened:
                        reader_step_id = "completion_length_repair"
                        reader_step_reason = "explicit_completion_length_repair"
                    else:
                        reader_step_id = "primary_answer"
                        reader_step_reason = "authorized_final_reader_answer"
                    result, primary_record = invoke_reader(
                        prompt_content,
                        media[: self.max_image_pages],
                        answer_tokens,
                        step_id=reader_step_id,
                        reason=reader_step_reason,
                    )
                    clipped_at = _clipped_by_context(result, answer_tokens)
                    if (clipped_at is None or context_package is not None or overflow_retries >= 3
                            or prompt_kind == answer_prompts.ATTACHMENT):
                        if (
                            not m18b_handles_enabled
                            and
                            not lengthened and prompt_kind == answer_prompts.GROUNDED and context_package is None
                            and getattr(result, "finish_reason", "stop") == "length"
                            and (result.completion_tokens or 0) >= answer_tokens
                            and deadline_sec - (time.time() - t0) > 8.0
                        ):
                            # The reply ran out of tokens before its closing citation,
                            # which would withhold it: ask once more with room to finish.
                            lengthened = True
                            answer_tokens = LONG_REPLY_TOKENS
                            continue
                        break
                    raise _ReplyClipped(f"Input length ({clipped_at}) exceeds model's maximum context length")
                except ModelUnavailableError as exc:
                    if m18b_handles_enabled:
                        raise
                    input_tokens = _context_overflow_tokens(exc)
                    if (input_tokens is None or context_package is not None or overflow_retries >= 3
                            or prompt_kind == answer_prompts.ATTACHMENT):
                        raise
                    attempts.append((len(ev_text), input_tokens))
                    excess = input_tokens - (REASONER_CONTEXT_TOKENS - answer_tokens) + 64
                    if len(attempts) >= 2 and attempts[-2][0] > attempts[-1][0] and attempts[-2][1] > attempts[-1][1]:
                        tokens_per_char = (attempts[-2][1] - attempts[-1][1]) / (attempts[-2][0] - attempts[-1][0])
                    else:
                        tokens_per_char = 0.5  # dense figures; corrected on a second overflow
                    wanted = max(1000, int(len(ev_text) - max(excess, 1) / tokens_per_char))
                    if wanted >= len(ev_text):
                        if isinstance(exc, _ReplyClipped):
                            break  # nothing left to cut; the reply stands as it came
                        raise
                    low, high = 0, len(ev_text)  # largest budget whose packed text fits
                    while low < high:
                        mid = (low + high + 1) // 2
                        if len(pack_evidence(mid, floor_per_evidence=0)) <= wanted:
                            low = mid
                        else:
                            high = mid - 1
                    ev_text = pack_evidence(low, floor_per_evidence=0)
                    if prompt_kind == answer_prompts.TABLE:
                        prompt_content = answer_prompts.table_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                    else:
                        prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                    overflow_retries += 1
            ans = result.text.strip()
            reasked = False
            if (
                not m18b_handles_enabled
                and
                prompt_kind == answer_prompts.TABLE
                and not answer_prompts.final_answer(ans, complete=getattr(result, "finish_reason", "stop") != "length")
                and deadline_sec - (time.time() - t0) > 3.0
            ):
                # The reply had a working line and no answer.  Ask once more in
                # the plain form instead of withholding an answerable question.
                prompt_kind = answer_prompts.GROUNDED
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                answer_tokens = self._answer_tokens(prompt_kind, canonical_tokens)
                result, repair_record = invoke_reader(
                    prompt_content,
                    media[: self.max_image_pages],
                    answer_tokens,
                    step_id="table_answer_repair",
                    reason="explicit_table_answer_repair",
                    parent_dispatch_id=primary_record.dispatch_id,
                )
                ans = result.text.strip()
                reasked = True

            dur = time.time() - t0
            provider = getattr(self.gateway, "provider", None)
            meta = {
                "model": getattr(result, "model", None) or os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B"),
                "gpu": (provider.vision_url if delivery is not None and delivery.handed_over
                        else getattr(provider, "generation_url", "generation service")),
                "input_tokens": result.prompt_tokens or len(prompt_content) // 4,
                "output_tokens": result.completion_tokens or len(ans) // 4,
                "evidence_tokens": len(ev_text) // 4,
                "tokens_estimated": not (result.prompt_tokens and result.completion_tokens),
                "gpu_seconds": round(dur, 3),
                "vram_mb": 0,
                "audio_seconds": 0.0,
                "video_seconds": 0.0,
                "video_frames": 0,
                "images_count": len(media),
                "context_overflow_retries": overflow_retries,
                "context_budget_status":context_package.status if context_package else "E0_CURRENT_DELIVERED",
                "context_model_limit": context_package.model_context_limit if context_package else 16384,
                "context_generation_reservation": context_package.generation_token_reservation if context_package else answer_tokens,
                "context_estimated_input_tokens": context_package.estimated_input_tokens if context_package else 0,
                "context_estimated_total_tokens": context_package.estimated_total_tokens if context_package else 0,
                "context_images_constructed": len(context_package.images) if context_package else len(media),
                "context_images_delivered": len(media),
                "context_images_rejected": 0,
                "evidence_text_packaging_elapsed_ms": round(evidence_text_packaging_elapsed_ms, 3),
                "native_image_packaging_elapsed_ms": round(native_image_packaging_elapsed_ms, 3),
                "context_image_candidate_ids": image_candidate_ids[: len(media)],
                "reader_native_image_parts_serialized": getattr(result, "native_image_parts_serialized", None),
                "context_truncated_candidate_ids": [item.candidate_id for item in context_package.blocks if item.truncated] if context_package else [],
                "context_omitted_candidate_ids": context_package.omitted_candidate_ids if context_package else [],
                "answer_reasked": reasked,
                "reply_incomplete": getattr(result, "finish_reason", "stop") == "length",
                "evidence_format": evidence_format,
                "native_evidence_packaging": {
                    "enabled": bool(native_evidence_packaging_enabled and context_package is None and route == ProductionRoute.QWEN_IMAGE),
                    "image_cap": native_image_cap if native_evidence_packaging_enabled and context_package is None and route == ProductionRoute.QWEN_IMAGE else 1,
                    "candidate_ids": list(image_candidate_ids),
                    "payload_count": len(media),
                    "provider_consumption": "UNOBSERVABLE",
                },
                "evidence_pack_observation": dict(last_evidence_pack_observation),
            }
            if m18b_handle_requested:
                meta["evidence_handle_resolution"] = {
                    "enabled": m18b_handles_enabled,
                    "status": "NOT_PARSED",
                    "registry": [dict(row) for row in m18b_handle_registry.entries]
                    if m18b_handle_registry is not None else [],
                }
            return finish(ans, meta, complete=getattr(result, "finish_reason", "stop") != "length")

    @staticmethod
    def _media_delivery_record(
        native: Optional["NativeDelivery"], evidence: Sequence[Any], clip: Optional["TemporalVideoHandoff"],
        attached: Tuple[Optional[str], Optional[str]], sound: bool,
    ) -> Dict[str, Any]:
        """Which recording or video went to the reader, in what form, and which speech went as text."""
        if native is None:
            return {}
        record: Dict[str, Any] = {}
        passages = [str(item.candidate_id) for item in evidence if is_transcript(item)]
        forms = [{"candidate_id": str(item.candidate_id), "form": item.metadata["delivered_as"]}
                 for item in evidence if (item.metadata or {}).get("delivered_as")]
        if forms:
            record["reader_inputs"] = forms
        if passages:
            record["speech_passages_as_text"] = passages
        if not native.path:
            return record
        sent = [item for item in evidence if str(item.candidate_id) in set(native.media_ids)]
        mine = str(native.path) in {str(path) for path in attached if path}
        files = sorted({str(item.source_name) for item in sent if not (item.metadata or {}).get("attachment")})
        spans = [[item.start_timestamp, item.end_timestamp] for item in sent
                 if item.start_timestamp is not None and item.end_timestamp is not None]
        if clip is not None:
            record.update(representation="VIDEO_EXCERPT", files=files, frames=len(clip.frame_times_s),
                          intervals_s=[list(interval) for interval in clip.intervals], sound=False)
        elif native.kind == "video":
            record.update(representation="ATTACHED_VIDEO" if mine else "WHOLE_VIDEO", files=files,
                          frames="CHOSEN_BY_THE_VIDEO_MODEL", sound=sound)
        else:
            record.update(representation="ATTACHED_AUDIO" if mine else "AUDIO_SEGMENT", files=files, sound=True)
            if not mine:
                record["intervals_s"] = spans
        return record

    @staticmethod
    def _remove_excerpts(clip_paths: Sequence[str]) -> None:
        """Delete video excerpts made for one request, and the folder each was written into."""
        for clip in clip_paths:
            try:
                Path(clip).unlink(missing_ok=True)
                Path(clip).parent.rmdir()
            except OSError as exc:
                logger.warning("Could not remove a temporary video excerpt: %s", exc)

    # =========================================================================
    # Grounding & Verification (Section 19)
    # =========================================================================

    def _verify_answer(
        self, answer: str, citations: List[EvidenceCitation], evidence: List[SearchEvidence]
    ) -> Tuple[bool, List[EvidenceCitation], str, str]:
        """Verify citation validity against delivered canonical candidate IDs.

        This is a runtime validity check only.  It does not consult benchmark
        gold and it never imputes a citation when the generator omitted one.
        """
        if not answer.strip():
            return False, [], "EMPTY_ANSWER", answer

        if not evidence:
            return False, [], "NO_EVIDENCE", answer

        by_id = {str(c.candidate_id or c.evidence_id): c for c in citations}
        parsed = parse_citations(answer, by_id.keys())
        if not parsed.attempted:
            return False, [], "NO_CITATIONS", answer

        valid: List[EvidenceCitation] = []
        seen = set()
        for cid in parsed.valid_ids:
            citation = by_id[cid]
            citation.citation_valid = True
            if citation.citation_id not in seen:
                seen.add(citation.citation_id)
                valid.append(citation)

        if not valid:
            return False, [], "INVALID_CITATIONS", parsed.cleaned_answer
        if parsed.invalid_tokens:
            # Keeping one authorized ID while dropping another unknown ID
            # would release the entire answer under a weaker citation set.
            # Citation cleanup is useful for display, but mixed valid/invalid
            # identifiers do not establish a safe response contract.
            return False, [], "INVALID_CITATIONS", parsed.cleaned_answer
        return True, valid, "VERIFIED", parsed.cleaned_answer

    def _build_stage_ledger(
        self,
        evidence: List[SearchEvidence],
        reranked_candidates: List[Dict[str, Any]],
        cited_candidate_ids: set[str],
        citation_valid: bool,
    ) -> List[Dict[str, Any]]:
        selected_ids = {e.candidate_id for e in evidence}
        ledger = []
        for candidate in reranked_candidates:
            try:
                cid = canonical_candidate_id(candidate)
            except ValueError:
                continue
            ranks = dict(candidate.get("first_stage_ranks") or {})
            ledger.append({
                "candidate_id": cid,
                "retrieval_tracks": list(candidate.get("retrieval_tracks") or candidate.get("metadata", {}).get("retrieval_tracks", [])),
                "first_stage_rank": candidate.get("first_stage_rank"),
                "first_stage_ranks": ranks,
                "first_stage_scores": dict(candidate.get("first_stage_scores") or {}),
                "rrf_rank": candidate.get("rrf_rank"),
                "reranker_rank": candidate.get("rerank_rank"),
                "reranker_score": candidate.get("rerank_score"),
                "selected_for_context": cid in selected_ids,
                "citation_token": f"[{cid}]",
                "cited": cid in cited_candidate_ids,
                "citation_valid": bool(citation_valid and cid in cited_candidate_ids),
            })
        return ledger

    # =========================================================================
    # Helpers for Typed Responses
    # =========================================================================

    def _build_transcript_response(
        self,
        req_id: str,
        query: str,
        route: ProductionRoute,
        route_reason: str,
        media: RequestMedia,
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
        record_state: Any,
    ) -> AgentResponse:
        """Answer a transcription request with the recognised words themselves."""
        transcript = media.cache.get("transcript") or {}
        chunks = list(transcript.get("chunks") or [])
        kind = str(transcript.get("kind") or "audio")
        if not chunks:
            telemetry.primary_failure_reason = PrimaryFailureReason.ASR_FAILED.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "No speech recognised", "asr_status": transcript.get("status")})
            return self._build_abstention_response(
                req_id, query, f"No speech could be transcribed from the supplied {kind}.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.ASR_FAILED, telemetry, timings, t0_total,
            )

        passages = transcript_candidates(chunks, kind, media.get(kind).name)
        for position, passage in enumerate(passages, start=1):
            passage["rerank_rank"] = position
            passage["rerank_status"] = "NOT_NEEDED"
        evidence_items, citations = self._assemble_evidence(passages, route, max_segments=len(passages))
        for citation in citations:
            citation.citation_valid = True
        answer_text = " ".join(str(getattr(chunk, "text", "") or "").strip() for chunk in chunks).strip()

        try:
            from src.audio import asr_runtime_info

            asr_info = asr_runtime_info()
        except Exception:
            asr_info = {}
        telemetry.reasoner_model = f"faster-whisper {asr_info.get('model') or asr_info.get('configured_model') or ''}".strip()
        telemetry.reasoner_gpu = (
            f"cuda:{asr_info.get('device_index')}" if asr_info.get("device") == "cuda" else str(asr_info.get("device") or "unknown")
        )
        telemetry.media.audio_seconds = float(transcript.get("duration") or 0.0)
        telemetry.candidate_count_after_reranking = len(passages)
        telemetry.evidence_budget_used = len(evidence_items)
        telemetry.rerank_status = "NOT_NEEDED"
        telemetry.citation_verifier_status = "VERBATIM_TRANSCRIPT"
        telemetry.stage_ledger = self._build_stage_ledger(
            evidence_items, passages, {c.candidate_id or c.evidence_id for c in citations}, citation_valid=True,
        )
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings
        telemetry.final_status = "ok"
        record_state(RequestLifecycleState.COMPLETED, {"mode": "verbatim_transcript"})

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action=f"ROUTE_{route.value}",
                    reason_code=route_reason,
                    latency_ms=timings.request_total_ms,
                    candidates_returned=len(passages),
                    new_evidence_count=len(evidence_items),
                    degraded=False,
                )
            ],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )
        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=answer_text,
            citations=citations,
            evidence=evidence_items,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )

    def _build_abstention_response(
        self,
        req_id: str,
        query: str,
        reason: str,
        stop_reason: StopReason,
        outcome: AgentOutcome,
        primary_failure: PrimaryFailureReason,
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
        failure_type: FailureType = FailureType.NO_RETRIEVAL_EVIDENCE,
    ) -> AgentResponse:
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings
        telemetry.primary_failure_reason = primary_failure.value
        telemetry.final_status = "abstained"

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action="ABSTAIN",
                    reason_code=primary_failure.value,
                    latency_ms=timings.request_total_ms,
                    candidates_returned=0,
                    new_evidence_count=0,
                    degraded=False,
                )
            ],
            stop_reason=stop_reason.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE if outcome != AgentOutcome.FAILED else AnswerStatus.TOOL_FAILURE,
            answer=f"Unable to answer request: {reason}",
            citations=[],
            evidence=[],
            stop_reason=stop_reason,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=outcome,
            controller_sufficient=False,
            failure_type=failure_type,
            signals=telemetry.to_dict(),
        )

    def _build_retrieval_only_response(
        self,
        req_id: str,
        query: str,
        evidence: List[SearchEvidence],
        citations: List[EvidenceCitation],
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
    ) -> AgentResponse:
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings  # stage times were measured but never attached here
        telemetry.final_status = "ok"

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action="RETRIEVAL_ONLY",
                    reason_code="RETRIEVAL_ONLY_REQUESTED",
                    latency_ms=timings.request_total_ms,
                    candidates_returned=len(evidence),
                    new_evidence_count=len(evidence),
                    degraded=False,
                )
            ],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=f"Retrieved {len(evidence)} evidence candidates (retrieval_only mode).",
            citations=citations,
            evidence=evidence,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )


# Global singleton instance
_controller_instance: Optional[ProductionMultimodalController] = None

def get_production_controller() -> ProductionMultimodalController:
    global _controller_instance
    if _controller_instance is None:
        _controller_instance = ProductionMultimodalController()
    return _controller_instance

def set_production_controller(controller: ProductionMultimodalController):
    global _controller_instance
    _controller_instance = controller
