"""
Pydantic API Request/Response Schemas for Search Agent Service.
Enforces production contracts, sanitizes paths, and prevents hidden reasoning leakage.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from src.gateway.request_limits import (
    ContextBudgetMode, DocumentIds, EvidenceSegments, Identifier, RerankerBypassMode, RetrievalK, bounded_mapping,
)


class MultiModalPlan(BaseModel):
    """Explicit, opt-in cross-modal retrieval contract.

    The controller validates channel-to-scope authorization and source
    linkage.  This schema only bounds the request and prevents accidental
    activation of the path for ordinary traffic.
    """

    enabled: bool = Field(default=True, description="Must be true to activate the opt-in mixed retrieval path")
    requested_modalities: List[Literal["text", "visual", "audio", "video"]] = Field(
        ..., min_length=2, max_length=4, description="Evidence modalities that must be covered"
    )
    retrieval_channels: List[Literal["text", "visual", "audio", "video"]] = Field(
        ..., min_length=1, max_length=4, description="Existing retrieval channels to dispatch"
    )
    scopes: Dict[str, Identifier] = Field(default_factory=dict, description="Existing authorized corpus scopes by channel")
    source_filters: Dict[str, Any] = Field(default_factory=dict, description="Normal source/ACL filters; never evaluator labels")
    per_channel_k: int = Field(default=5, ge=1, le=20)
    max_candidates: int = Field(default=12, ge=2, le=40)
    reader_evidence_budget: int = Field(default=5, ge=2, le=10)
    require_all_modalities: bool = Field(default=True)
    linkage_mode: Literal["linked_source", "cross_source"] = Field(
        default="linked_source",
        description="Whether required modalities must share one source or may be supported by authorized distinct sources",
    )
    rerank: bool = Field(default=True, description="Use the existing compatible reranker over the fused pool")

    @field_validator("requested_modalities", "retrieval_channels")
    @classmethod
    def _unique_values(cls, values: List[str]) -> List[str]:
        if len(set(values)) != len(values):
            raise ValueError("multi_modal_plan lists must not contain duplicates")
        return values

    @field_validator("source_filters")
    @classmethod
    def _bounded_filters(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        return bounded_mapping(values)

    @field_validator("scopes")
    @classmethod
    def _scope_keys_are_channels(cls, values: Dict[str, str]) -> Dict[str, str]:
        invalid = set(values) - {"text", "visual", "audio", "video"}
        if invalid:
            raise ValueError(f"scopes contains unknown channel(s): {sorted(invalid)}")
        return values


class RequestOptions(BaseModel):
    include_evidence: bool = Field(default=True, description="Whether to include retrieved evidence in response")
    include_trace: bool = Field(default=True, description="Whether to include public action trace")
    reranker_bypass_mode: RerankerBypassMode = Field(default="off", description="Mode for reranker bypass: off, shadow, or active")
    enable_adaptive_k: bool = Field(default=False, description="Enable adaptive retrieval depth K=20 -> K=50")
    enable_page_expansion: bool = Field(default=False, description="Enable document-local adjacent page expansion p +/- 1")
    retrieval_k: RetrievalK = Field(default=None, description="First-stage retrieval depth")
    max_evidence_segments: EvidenceSegments = Field(default=None, description="Maximum evidence segments in final context")
    enable_audio_adaptive_budget: bool = Field(
        default=False,
        description="Opt-in native-audio evidence expansion from 5 to at most 10 on a low top-score margin",
    )
    prefer_retrieved_audio_for_reader: bool = Field(
        default=False,
        description="Evaluation-only audio RAG mode: use the selected authorized corpus recording as MiniCPM input, not the attached audio search query",
    )
    enable_context_budget: Optional[bool] = Field(default=None, description="Opt in to the P30G token-aware evidence packager; omitted preserves E0")
    context_budget_mode: ContextBudgetMode = Field(default=None, description="P30G mode: text_only, structured, bounded_visual, or text_plus_visual")
    chartqa_structured_ocr_enabled: bool = Field(
        default=False,
        description="Evaluation-only ChartQA structured-OCR flag; requires benchmark_dataset=ChartQA and is off by default",
    )
    multi_modal_plan: Optional[MultiModalPlan] = Field(
        default=None, description="M15-B opt-in linked cross-modal retrieval plan; omitted preserves the existing route"
    )
    evidence_replay_ids: Optional[List[Identifier]] = Field(
        default=None,
        min_length=1,
        max_length=10,
        description="Isolated evaluation-only replay of an already selected evidence ID order; rejected by production gateways",
    )


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language search query")
    corpus_scope: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Explicit authorized corpus scope; omitted selects the production default",
    )
    document_ids: DocumentIds = Field(default=None, description="Optional document IDs to filter or restrict search")
    image: Optional[str] = Field(default=None, description="Optional base64-encoded image or image file path/URI")
    audio: Optional[str] = Field(default=None, description="Optional base64-encoded audio or audio file path/URI")
    video: Optional[str] = Field(default=None, description="Optional video file path/URI or asset ID")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Metadata filters (e.g. source, modality)")
    source_context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Explicit source evidence for authorized structured/table QA; never contains evaluator answers or qrels",
    )
    retrieval_only: bool = Field(default=False, description="Whether to return only retrieved candidates without reasoner generation")
    request_options: RequestOptions = Field(default_factory=RequestOptions, description="Search request flags")

    @field_validator("filters", "source_context")
    @classmethod
    def _bounded_objects(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return bounded_mapping(v)

    @field_validator("query")
    @classmethod
    def validate_query_not_empty_whitespace(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Query must contain at least one non-whitespace character")
        return s

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "According to the IAEA consultation on diagnostic medical exposures, what are the 3 As that facilitate justification?",
                "filters": {"source_dataset": "beir_nfcorpus"},
                "request_options": {
                    "include_evidence": True,
                    "include_trace": True,
                },
            }
        }
    }


class PublicTraceStep(BaseModel):
    step: int = Field(..., description="1-indexed step number")
    action: str = Field(..., description="Action taken (e.g. SEARCH_TEXT, INSPECT_PAGE, ANSWER)")
    reason_code: Optional[str] = Field(default=None, description="Sanitized reason code")
    latency_ms: float = Field(..., description="Step execution time in milliseconds")
    candidates_returned: int = Field(default=0, description="Number of candidates retrieved")
    new_evidence_count: int = Field(default=0, description="Number of novel evidence items added")
    degraded: bool = Field(default=False, description="Whether the step experienced degraded execution")


class SearchResponse(BaseModel):
    request_id: str = Field(..., description="Unique request identifier")
    status: str = Field(..., description="Answer status (e.g. ok, ANSWERED, INSUFFICIENT_EVIDENCE)")
    outcome: str = Field(..., description="Typed outcome: ANSWERED_SUPPORTED, ABSTAINED_NO_EVIDENCE, ABSTAINED_PARTIAL_EVIDENCE, FAILED")
    answer: str = Field(..., description="Generated answer or safe abstention refusal")
    abstained: bool = Field(default=False, description="Whether the system safely abstained from answering")
    outcome_class: str = Field(default="ANSWERED", description="ANSWERED, INSUFFICIENT_EVIDENCE, MODEL_ABSTAINED, ANSWER_WITHHELD, DEPENDENCY_FAILURE or REQUEST_FAILED")
    degraded: bool = Field(default=False, description="Whether a retrieval or model step ran in a lesser way")
    degradations: List[str] = Field(default_factory=list, description="Which steps did, as fixed codes")
    controller_sufficient: bool = Field(..., description="Whether evidence met deterministic sufficiency prerequisites")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="Structured verified citations")
    evidence: List[Dict[str, Any]] = Field(default_factory=list, description="Retrieved candidate evidence (sanitized)")
    route: Optional[str] = Field(default=None, description="Execution route selected by Production Controller")
    public_action_trace: List[PublicTraceStep] = Field(default_factory=list, description="Public step trace without CoT")
    stop_reason: str = Field(..., description="Reason execution halted (e.g. EVIDENCE_SUFFICIENT, ABSTENTION_REQUESTED)")
    primary_failure_reason: Optional[str] = Field(default=None, description="Standardized failure taxonomy reason if unsuccessful")
    warnings: List[str] = Field(default_factory=list, description="Non-fatal operational warnings")
    timings_ms: Dict[str, float] = Field(
        default_factory=dict,
        description="Latency breakdown: queue_wait_ms, agent_execution_ms, total_server_ms",
    )
    usage: Dict[str, Any] = Field(
        default_factory=dict,
        description="Resource usage: steps, tool_calls, model_calls, tokens, gpu_seconds",
    )
    telemetry: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Allowlisted operational summary; detailed candidate traces require the separately keyed operator endpoint",
    )
    index_version: Optional[str] = Field(default="qdrant-production-v1", description="Collection / index identifier")

    model_config = {
        "json_schema_extra": {
            "example": {
                "request_id": "req_a1b2c3d4e5",
                "status": "ANSWERED",
                "outcome": "ANSWERED_SUPPORTED",
                "answer": "The 3 As that facilitate justification are awareness, appropriateness, and audit.",
                "controller_sufficient": True,
                "citations": [
                    {
                        "evidence_id": "doc_med_3626",
                        "source_name": "MED-3626",
                        "snippet": "the 3 As (awareness, appropriateness and audit)",
                    }
                ],
                "evidence": [],
                "public_action_trace": [
                    {
                        "step": 1,
                        "action": "SEARCH_TEXT",
                        "latency_ms": 312.4,
                        "candidates_returned": 20,
                        "new_evidence_count": 20,
                        "degraded": False,
                    }
                ],
                "stop_reason": "EVIDENCE_SUFFICIENT",
                "warnings": [],
                "timings_ms": {
                    "queue_wait_ms": 0.5,
                    "agent_execution_ms": 4521.2,
                    "total_server_ms": 4522.1,
                },
                "usage": {
                    "steps": 1,
                    "tool_calls": 1,
                    "model_calls": 2,
                    "inspection_calls": 0,
                },
                "index_version": "qdrant-production-v1",
            }
        }
    }


class DependencyStatus(BaseModel):
    ready: bool
    endpoint: str
    model_id: Optional[str] = None
    latency_ms: Optional[float] = None
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class HealthLiveResponse(BaseModel):
    status: str = "ok"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class HealthReadyResponse(BaseModel):
    ready: bool
    status: str = "FULL"  # "FULL", "DEGRADED", or "NOT_READY"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    dependencies: Dict[str, DependencyStatus]
    capabilities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional in-process capabilities, e.g. whether an OCR engine is installed",
    )


class ErrorResponse(BaseModel):
    error_code: str = Field(..., description="Application error code (e.g. ADMISSION_REJECTED, DEPENDENCY_UNAVAILABLE)")
    message: str = Field(..., description="Human-readable error description")
    request_id: Optional[str] = Field(default=None, description="Request ID if available")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    details: Optional[Any] = None
