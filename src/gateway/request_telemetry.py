"""Routes, request lifecycle, failure taxonomy and the per-request telemetry record of the production controller.

These are plain data types with no dependency on the controller; they live apart from
``src/gateway/production_controller.py`` so that the controller module holds behaviour only.
``production_controller`` re-exports every name, so existing imports keep working.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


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
