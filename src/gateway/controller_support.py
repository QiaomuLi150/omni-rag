"""Module-level imports, settings and helpers shared by the production controller and its stage mixins.

Kept in one place so each stage module imports the same objects; src/gateway/production_controller.py
re-exports every name, so ``production_controller.X`` keeps working."""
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


from src.gateway.request_telemetry import (  # noqa: F401  (re-exported for existing callers)
    MediaComputeTelemetry,
    PrimaryFailureReason,
    ProductionRoute,
    RequestLifecycleState,
    RequestTelemetry,
    StageTimings,
    TokenUsageTelemetry,
)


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
