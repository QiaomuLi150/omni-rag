from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class IntentType(str, Enum):
    FACTUAL = "FACTUAL"
    EXACT_LOOKUP = "EXACT_LOOKUP"
    COMPARISON = "COMPARISON"
    CONSTRAINT = "CONSTRAINT"
    MULTI_HOP = "MULTI_HOP"
    VISUAL = "VISUAL"
    DOCUMENT_VISUAL = "DOCUMENT_VISUAL"
    VIDEO_TEMPORAL = "VIDEO_TEMPORAL"
    MIXED_MULTIMODAL = "MIXED_MULTIMODAL"


class RequirementStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    DERIVABLE = "DERIVABLE"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"
    MISSING = "MISSING"  # backward compatibility alias for UNSUPPORTED
    CONTRADICTED = "CONTRADICTED"


class AgentOutcome(str, Enum):
    ANSWERED_SUPPORTED = "ANSWERED_SUPPORTED"
    ABSTAINED_NO_EVIDENCE = "ABSTAINED_NO_EVIDENCE"
    ABSTAINED_PARTIAL_EVIDENCE = "ABSTAINED_PARTIAL_EVIDENCE"
    FAILED = "FAILED"


class FailureType(str, Enum):
    NONE = "NONE"
    NO_RETRIEVAL_EVIDENCE = "NO_RETRIEVAL_EVIDENCE"
    PARTIAL_RETRIEVAL_EVIDENCE = "PARTIAL_RETRIEVAL_EVIDENCE"
    EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT = "EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT"


class InspectionStatus(str, Enum):
    NOT_REQUIRED = "NOT_REQUIRED"
    REQUIRED = "REQUIRED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class GapCategory(str, Enum):
    NO_RELEVANT_EVIDENCE = "NO_RELEVANT_EVIDENCE"
    MISSING_ENTITY = "MISSING_ENTITY"
    MISSING_COMPARISON_SIDE = "MISSING_COMPARISON_SIDE"
    MISSING_RELATION = "MISSING_RELATION"
    MISSING_EXACT_IDENTIFIER = "MISSING_EXACT_IDENTIFIER"
    MISSING_VISUAL_EVIDENCE = "MISSING_VISUAL_EVIDENCE"
    MISSING_VIDEO_TEMPORAL_EVIDENCE = "MISSING_VIDEO_TEMPORAL_EVIDENCE"
    LOW_SUPPORT = "LOW_SUPPORT"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    FUTILE_OUT_OF_CORPUS = "FUTILE_OUT_OF_CORPUS"


class RecoveryReasonCode(str, Enum):
    RECOVER_MISSING_ENTITY = "RECOVER_MISSING_ENTITY"
    RECOVER_MISSING_COMPARISON_SIDE = "RECOVER_MISSING_COMPARISON_SIDE"
    RECOVER_EXACT_IDENTIFIER = "RECOVER_EXACT_IDENTIFIER"
    RECOVER_RELATION = "RECOVER_RELATION"
    RECOVER_VISUAL = "RECOVER_VISUAL"
    RECOVER_VIDEO = "RECOVER_VIDEO"
    RECOVER_LOW_SUPPORT = "RECOVER_LOW_SUPPORT"
    RECOVER_GENERIC = "RECOVER_GENERIC"
    ABSTAIN_RECOVERY_FUTILE = "ABSTAIN_RECOVERY_FUTILE"
    NO_RECOVERY_NEEDED = "NO_RECOVERY_NEEDED"


@dataclass
class GapDiagnosis:
    category: GapCategory
    is_recoverable: bool
    reason: str
    target_requirement_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value if isinstance(self.category, GapCategory) else self.category,
            "is_recoverable": self.is_recoverable,
            "reason": self.reason,
            "target_requirement_ids": self.target_requirement_ids,
        }


@dataclass
class CorpusCapabilities:
    """
    Environment-level capability manifest provided by ToolRegistry.
    Completely decoupled from benchmark labels and gold targets.
    """
    available_modalities: List[str] = field(default_factory=lambda: ["TEXT"])
    available_search_tools: List[str] = field(default_factory=lambda: ["search_text"])
    has_visual_pages: bool = False
    has_images: bool = False
    has_video: bool = False
    corpus_description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available_modalities": list(self.available_modalities),
            "available_search_tools": list(self.available_search_tools),
            "has_visual_pages": self.has_visual_pages,
            "has_images": self.has_images,
            "has_video": self.has_video,
            "corpus_description": self.corpus_description,
        }


class AgentActionType(str, Enum):
    SEARCH_TEXT = "SEARCH_TEXT"
    SEARCH_LEXICAL = "SEARCH_LEXICAL"
    SEARCH_MULTIMODAL = "SEARCH_MULTIMODAL"
    SEARCH_VIDEO = "SEARCH_VIDEO"
    INSPECT_IMAGE = "INSPECT_IMAGE"
    INSPECT_PAGE = "INSPECT_PAGE"
    INSPECT_VIDEO_SEGMENT = "INSPECT_VIDEO_SEGMENT"
    ANSWER = "ANSWER"
    ABSTAIN = "ABSTAIN"


class StopReason(str, Enum):
    EVIDENCE_SUFFICIENT = "EVIDENCE_SUFFICIENT"
    MAX_STEPS_REACHED = "MAX_STEPS_REACHED"
    MAX_TOOL_CALLS_REACHED = "MAX_TOOL_CALLS_REACHED"
    MAX_INSPECTIONS_REACHED = "MAX_INSPECTIONS_REACHED"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    LOOP_DETECTED = "LOOP_DETECTED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TOOL_FAILURE = "TOOL_FAILURE"
    ABSTENTION_REQUESTED = "ABSTENTION_REQUESTED"
    STRUCTURED_OUTPUT_ERROR = "STRUCTURED_OUTPUT_ERROR"


class AnswerStatus(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIAL = "PARTIAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    DEGRADED = "DEGRADED"
    TIMEOUT = "TIMEOUT"
    LOOP_DETECTED = "LOOP_DETECTED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TOOL_FAILURE = "TOOL_FAILURE"
    STRUCTURED_OUTPUT_ERROR = "STRUCTURED_OUTPUT_ERROR"


@dataclass
class RequirementItem:
    id: str
    description: str
    status: RequirementStatus = RequirementStatus.MISSING
    supporting_evidence_ids: List[str] = field(default_factory=list)
    inspection_status: InspectionStatus = InspectionStatus.NOT_REQUIRED
    inspection_required: bool = False
    inspection_completed: bool = False
    contradiction_status: str = "NONE"
    support_reason_summary: str = ""

    @property
    def support_status(self) -> str:
        if self.status == RequirementStatus.SUPPORTED:
            return "SUPPORTED"
        elif self.status == RequirementStatus.PARTIAL:
            return "PARTIAL"
        return "UNSUPPORTED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status.value if isinstance(self.status, RequirementStatus) else self.status,
            "support_status": self.support_status,
            "supporting_evidence_ids": list(self.supporting_evidence_ids),
            "inspection_status": self.inspection_status.value if isinstance(self.inspection_status, InspectionStatus) else self.inspection_status,
            "inspection_required": self.inspection_required,
            "inspection_completed": self.inspection_completed,
            "contradiction_status": self.contradiction_status,
            "support_reason_summary": self.support_reason_summary,
        }


@dataclass
class QueryAnalysis:
    intent_type: IntentType
    requirements: List[RequirementItem]
    constraints: List[str] = field(default_factory=list)
    requested_modalities: List[str] = field(default_factory=lambda: ["TEXT"])
    exact_terms: List[str] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    temporal_requirement: Optional[str] = None
    needs_exact_text: bool = False
    needs_semantic_text: bool = True
    needs_document_content: bool = False
    needs_visual_detail: bool = False
    needs_temporal_evidence: bool = False
    needs_multiple_sources: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent_type": self.intent_type.value if isinstance(self.intent_type, IntentType) else self.intent_type,
            "requirements": [r.to_dict() for r in self.requirements],
            "constraints": self.constraints,
            "requested_modalities": self.requested_modalities,
            "exact_terms": self.exact_terms,
            "filters": self.filters,
            "temporal_requirement": self.temporal_requirement,
            "needs_exact_text": self.needs_exact_text,
            "needs_semantic_text": self.needs_semantic_text,
            "needs_document_content": self.needs_document_content,
            "needs_visual_detail": self.needs_visual_detail,
            "needs_temporal_evidence": self.needs_temporal_evidence,
            "needs_multiple_sources": self.needs_multiple_sources,
        }


@dataclass
class SearchEvidence:
    evidence_id: str
    candidate_id: str
    source_id: str
    source_name: str
    modality: str
    text: str = ""
    page_number: Optional[int] = None
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    image_path: Optional[str] = None
    frame_references: List[str] = field(default_factory=list)
    retrieval_method: str = "direct"
    first_stage_rank: int = 1
    reranker_score: float = 0.0
    citation_token: Optional[str] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    retrieval_tracks: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_ids: List[str] = field(default_factory=list)
    degraded: bool = False
    inspection_status: InspectionStatus = InspectionStatus.NOT_REQUIRED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "candidate_id": self.candidate_id,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "modality": self.modality,
            "text": self.text,
            "page_number": self.page_number,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "image_path": self.image_path,
            "frame_references": self.frame_references,
            "retrieval_method": self.retrieval_method,
            "first_stage_rank": self.first_stage_rank,
            "reranker_score": self.reranker_score,
            "citation_token": self.citation_token or f"[{self.candidate_id}]",
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
            "retrieval_tracks": list(self.retrieval_tracks),
            "metadata": self.metadata,
            "request_ids": self.request_ids,
            "degraded": self.degraded,
            "inspection_status": self.inspection_status.value if isinstance(self.inspection_status, InspectionStatus) else self.inspection_status,
        }


@dataclass
class SubqueryBranch:
    """Immutable representation of an independent subquery branch."""
    branch_id: str
    action: AgentActionType
    query: str
    target_requirement_ids: List[str] = field(default_factory=list)
    filters: Optional[Dict[str, Any]] = None
    top_k: int = 20
    reason_code: str = "SUBQUERY_BRANCH"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "action": self.action.value if isinstance(self.action, AgentActionType) else str(self.action),
            "query": self.query,
            "target_requirement_ids": list(self.target_requirement_ids),
            "filters": self.filters or {},
            "top_k": self.top_k,
            "reason_code": self.reason_code,
        }


@dataclass
class BranchExecutionResult:
    """Isolated, branch-local result produced without mutating shared state."""
    branch_id: str
    action: AgentActionType
    query: str
    target_requirement_ids: List[str]
    candidates: List[SearchEvidence] = field(default_factory=list)
    duration_ms: float = 0.0
    status: str = "SUCCESS"  # SUCCESS | FAILED | TIMEOUT
    error: Optional[str] = None
    degraded: bool = False
    signals: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "action": self.action.value if isinstance(self.action, AgentActionType) else str(self.action),
            "query": self.query,
            "target_requirement_ids": list(self.target_requirement_ids),
            "candidates_count": len(self.candidates),
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "error": self.error,
            "degraded": self.degraded,
        }


@dataclass
class ParallelGroupTrace:
    """Safe public operational trace for parallel branch execution (no CoT)."""
    group_id: str
    branch_count: int
    duration_ms: float
    branches: List[Dict[str, Any]] = field(default_factory=list)
    sequential_equivalent_work_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "branch_count": self.branch_count,
            "duration_ms": round(self.duration_ms, 2),
            "branches": self.branches,
            "sequential_equivalent_work_count": self.sequential_equivalent_work_count,
        }


@dataclass
class PlannerDecision:
    action: AgentActionType
    query: str = ""
    filters: Dict[str, Any] = field(default_factory=dict)
    candidate_ids: List[str] = field(default_factory=list)
    target_requirement_ids: List[str] = field(default_factory=list)
    reason_code: str = "DEFAULT"
    subqueries: List[SubqueryBranch] = field(default_factory=list)
    is_parallel: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.value if isinstance(self.action, AgentActionType) else self.action,
            "query": self.query,
            "filters": self.filters,
            "candidate_ids": self.candidate_ids,
            "target_requirement_ids": self.target_requirement_ids,
            "reason_code": self.reason_code,
            "subqueries": [sq.to_dict() for sq in self.subqueries],
            "is_parallel": self.is_parallel,
        }


@dataclass
class EvidenceCitation:
    citation_id: str
    evidence_id: str
    source_name: str
    page: Optional[int] = None
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    modality: str = "TEXT"
    candidate_id: Optional[str] = None
    citation_token: Optional[str] = None
    citation_valid: Optional[bool] = None
    stable_source_id: Optional[str] = None  # set when ``source_name`` is a file name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "evidence_id": self.evidence_id,
            "source_name": self.source_name,
            "source_id": self.source_id,
            "page": self.page,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "modality": self.modality,
            "candidate_id": self.candidate_id or self.evidence_id,
            "citation_token": self.citation_token or f"[{self.candidate_id or self.evidence_id}]",
            "citation_valid": self.citation_valid,
        }

    @property
    def source_id(self) -> str:
        """The source's stable ID; the same as ``source_name`` unless that is a file name."""
        return self.stable_source_id or self.source_name


@dataclass
class ToolCallRecord:
    step: int
    tool_name: str
    arguments: Dict[str, Any]
    latency_ms: float
    candidates_returned: int
    new_evidence_count: int
    success: bool
    degraded: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "latency_ms": round(self.latency_ms, 2),
            "candidates_returned": self.candidates_returned,
            "new_evidence_count": self.new_evidence_count,
            "success": self.success,
            "degraded": self.degraded,
            "error": self.error,
        }


@dataclass
class InspectionObservation:
    candidate_id: str
    observation: str
    media_type: str
    request_id: str = ""
    latency_ms: float = 0.0
    page_number: Optional[int] = None
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    supported_claims: List[str] = field(default_factory=list)
    source_file: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "observation": self.observation,
            "media_type": self.media_type,
            "request_id": self.request_id,
            "latency_ms": round(self.latency_ms, 2),
            "page_number": self.page_number,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "supported_claims": self.supported_claims,
            "source_file": self.source_file,
        }


@dataclass
class SufficiencyAssessment:
    sufficient: bool
    requirement_status: Dict[str, RequirementStatus]
    missing_requirement_ids: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    recommended_next_action_type: Optional[str] = None
    controller_sufficient: bool = False
    failure_type: FailureType = FailureType.NONE
    support_details: Dict[str, Any] = field(default_factory=dict)
    gap_diagnosis: Optional[GapDiagnosis] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sufficient": self.sufficient,
            "controller_sufficient": self.controller_sufficient,
            "failure_type": self.failure_type.value if isinstance(self.failure_type, FailureType) else self.failure_type,
            "requirement_status": {
                k: (v.value if isinstance(v, RequirementStatus) else v)
                for k, v in self.requirement_status.items()
            },
            "missing_requirement_ids": self.missing_requirement_ids,
            "contradictions": self.contradictions,
            "recommended_next_action_type": self.recommended_next_action_type,
            "support_details": self.support_details,
            "gap_diagnosis": self.gap_diagnosis.to_dict() if self.gap_diagnosis else None,
        }


@dataclass
class AgentTraceStep:
    step: int
    action: str
    reason_code: str
    latency_ms: float
    candidates_returned: int
    new_evidence_count: int
    target_requirement_ids: List[str] = field(default_factory=list)
    degraded: bool = False
    parallel_group: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "reason_code": self.reason_code,
            "latency_ms": round(self.latency_ms, 2),
            "candidates_returned": self.candidates_returned,
            "new_evidence_count": self.new_evidence_count,
            "target_requirement_ids": self.target_requirement_ids,
            "degraded": self.degraded,
            "parallel_group": self.parallel_group,
        }


@dataclass
class AgentTrace:
    agent_run_id: str
    original_query: str
    steps: List[AgentTraceStep] = field(default_factory=list)
    stop_reason: str = "UNKNOWN"
    total_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_run_id": self.agent_run_id,
            "original_query": self.original_query,
            "steps": [s.to_dict() for s in self.steps],
            "stop_reason": self.stop_reason,
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


@dataclass
class AgentResponse:
    agent_run_id: str
    query: str
    status: AnswerStatus
    answer: str
    citations: List[EvidenceCitation] = field(default_factory=list)
    evidence: List[SearchEvidence] = field(default_factory=list)
    stop_reason: StopReason = StopReason.EVIDENCE_SUFFICIENT
    trace: Optional[AgentTrace] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    outcome: AgentOutcome = AgentOutcome.ANSWERED_SUPPORTED
    controller_sufficient: bool = False
    failure_type: FailureType = FailureType.NONE
    signals: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_run_id": self.agent_run_id,
            "query": self.query,
            "status": self.status.value if isinstance(self.status, AnswerStatus) else self.status,
            "outcome": self.outcome.value if isinstance(self.outcome, AgentOutcome) else self.outcome,
            "controller_sufficient": self.controller_sufficient,
            "failure_type": self.failure_type.value if isinstance(self.failure_type, FailureType) else self.failure_type,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "evidence": [e.to_dict() for e in self.evidence],
            "stop_reason": self.stop_reason.value if isinstance(self.stop_reason, StopReason) else self.stop_reason,
            "trace": self.trace.to_dict() if self.trace else None,
            "metrics": self.metrics,
            "signals": self.signals.to_dict() if hasattr(self.signals, "to_dict") else self.signals,
        }
