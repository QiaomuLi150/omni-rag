from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# =============================================================================
# Mathematical & Telemetry Utilities (Deterministic, NaN/Inf safe)
# =============================================================================

def safe_mean(values: List[float]) -> Optional[float]:
    """Calculate mean of a list of floats, returning None if empty or invalid."""
    if not values:
        return None
    valid = [float(v) for v in values if not math.isnan(v) and not math.isinf(v)]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def safe_std(values: List[float]) -> Optional[float]:
    """Calculate sample standard deviation, returning None if count < 2."""
    if not values or len(values) < 2:
        return None
    valid = [float(v) for v in values if not math.isnan(v) and not math.isinf(v)]
    if len(valid) < 2:
        return None
    m = sum(valid) / len(valid)
    variance = sum((x - m) ** 2 for x in valid) / (len(valid) - 1)
    if variance < 0.0:
        return 0.0
    return float(math.sqrt(variance))


def safe_margin(top1: Optional[float], top2: Optional[float]) -> Optional[float]:
    """Calculate top1 - top2 margin safely."""
    if top1 is None or top2 is None:
        return None
    if math.isnan(top1) or math.isinf(top1) or math.isnan(top2) or math.isinf(top2):
        return None
    return float(top1 - top2)


def safe_spread(top1: Optional[float], top_n: Optional[float]) -> Optional[float]:
    """Calculate top1 - top_n spread safely."""
    if top1 is None or top_n is None:
        return None
    if math.isnan(top1) or math.isinf(top1) or math.isnan(top_n) or math.isinf(top_n):
        return None
    return float(top1 - top_n)


def safe_coefficient_of_variation(mean_val: Optional[float], std_val: Optional[float]) -> Optional[float]:
    """Calculate std / mean safely."""
    if mean_val is None or std_val is None:
        return None
    if mean_val <= 1e-9:
        return 0.0
    cv = std_val / mean_val
    if math.isnan(cv) or math.isinf(cv):
        return 0.0
    return float(cv)


def compute_normalized_entropy(scores: List[float], temperature: float = 1.0) -> float:
    """
    Calculate normalized Shannon entropy over softmax-normalized scores.
    H_norm = - sum(p_i * ln(p_i)) / ln(K)
    Strictly bounded in [0.0, 1.0]. Returns 0.0 if K <= 1.
    """
    if not scores or len(scores) <= 1:
        return 0.0
    valid = [float(s) for s in scores if not math.isnan(s) and not math.isinf(s)]
    k = len(valid)
    if k <= 1:
        return 0.0

    tau = max(1e-4, float(temperature))
    max_s = max(valid)
    # Numerically stable softmax
    exp_scores = [math.exp((s - max_s) / tau) for s in valid]
    sum_exp = sum(exp_scores)
    if sum_exp <= 1e-12:
        return 1.0  # degenerate uniform case

    probs = [e / sum_exp for e in exp_scores]
    entropy = -sum(p * math.log(max(1e-12, p)) for p in probs)
    max_entropy = math.log(k)
    if max_entropy <= 1e-12:
        return 0.0
    norm_h = entropy / max_entropy
    return float(max(0.0, min(1.0, norm_h)))


def compute_overlap_at_k(list_a: List[str], list_b: List[str], k: int) -> int:
    """Count intersection between top-k elements of two candidate ID lists."""
    if k <= 0:
        return 0
    set_a = set(list_a[:k])
    set_b = set(list_b[:k])
    return len(set_a & set_b)


def compute_jaccard_at_k(list_a: List[str], list_b: List[str], k: int) -> float:
    """Calculate Jaccard similarity (|A & B| / |A | B|) between top-k candidate IDs."""
    if k <= 0:
        return 0.0
    set_a = set(list_a[:k])
    set_b = set(list_b[:k])
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def compute_rbo(list_a: List[str], list_b: List[str], p: float = 0.8, k: Optional[int] = None) -> float:
    """
    Calculate Rank-Biased Overlap (RBO) between two ranked lists.
    RBO is a rank-weighted similarity metric where top ranks contribute more weight.
    Formula: (1 - p) * sum_{d=1}^k p^{d-1} * (|A_{1:d} & B_{1:d}| / d)
    Bounded in [0.0, 1.0].
    """
    if not list_a or not list_b:
        return 0.0
    depth = min(len(list_a), len(list_b)) if k is None else min(k, len(list_a), len(list_b))
    if depth <= 0:
        return 0.0

    p = max(0.01, min(0.99, float(p)))
    seen_a: Set[str] = set()
    seen_b: Set[str] = set()
    rbo_accum = 0.0
    weight = 1.0 - p

    final_agreement = 0.0
    for d in range(1, depth + 1):
        seen_a.add(list_a[d - 1])
        seen_b.add(list_b[d - 1])
        overlap_d = len(seen_a & seen_b)
        agreement_d = overlap_d / d
        term = weight * (p ** (d - 1)) * agreement_d
        rbo_accum += term
        final_agreement = agreement_d

    # Add Webber et al. (2010) finite prefix residual term: agreement_k * p^k
    rbo_accum += final_agreement * (p ** depth)
    return float(max(0.0, min(1.0, rbo_accum)))


def compute_rank_movements(
    first_stage_ids: List[str],
    reranked_ids: List[str],
) -> Tuple[bool, int, float, int]:
    """
    Calculate rank movement metrics between first-stage fused order and reranked order.
    Returns:
      (top1_changed, top3_set_change, mean_movement, max_movement)
    """
    if not first_stage_ids or not reranked_ids:
        return False, 0, 0.0, 0

    top1_changed = bool(first_stage_ids[0] != reranked_ids[0])
    top3_fs = set(first_stage_ids[:3])
    top3_rrk = set(reranked_ids[:3])
    top3_set_change = len(top3_rrk - top3_fs)

    # Position map for first stage
    fs_positions = {cid: idx for idx, cid in enumerate(first_stage_ids)}
    movements: List[int] = []
    for rrk_idx, cid in enumerate(reranked_ids):
        if cid in fs_positions:
            shift = abs(rrk_idx - fs_positions[cid])
            movements.append(shift)

    mean_shift = float(sum(movements) / len(movements)) if movements else 0.0
    max_shift = int(max(movements)) if movements else 0
    return top1_changed, top3_set_change, round(mean_shift, 2), max_shift


# =============================================================================
# Typed Signal Schemas (Features strictly segregated from Outcomes)
# =============================================================================

@dataclass
class QueryFeatures:
    """Inexpensive observable query characteristics captured BEFORE retrieval."""
    query_character_count: int = 0
    query_token_count: int = 0
    intent_type: str = "FACTUAL"
    requirement_count: int = 0
    exact_term_count: int = 0
    has_exact_identifier: bool = False
    requires_visual_evidence: bool = False
    requires_video_evidence: bool = False
    is_comparative: bool = False
    is_multi_hop: bool = False
    planned_branch_count: int = 1
    requested_modality_count: int = 1
    filter_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalFeatures:
    """Uncertainty and agreement statistics between dense and sparse retrieval."""
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    dense_top1_score: Optional[float] = None
    dense_top2_score: Optional[float] = None
    dense_top1_top2_margin: Optional[float] = None
    dense_score_mean: Optional[float] = None
    dense_score_std: Optional[float] = None
    sparse_top1_score: Optional[float] = None
    sparse_top2_score: Optional[float] = None
    sparse_top1_top2_margin: Optional[float] = None
    sparse_score_mean: Optional[float] = None
    sparse_score_std: Optional[float] = None
    overlap_at_5: int = 0
    overlap_at_10: int = 0
    jaccard_at_5: float = 0.0
    jaccard_at_10: float = 0.0
    top1_agreement: bool = False
    top3_overlap: int = 0
    rank_biased_overlap_p08: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusionFeatures:
    """Consensus and ambiguity statistics for RRF / fused retrieval."""
    fused_candidate_count: int = 0
    fused_top1_score: Optional[float] = None
    fused_top2_score: Optional[float] = None
    fused_margin: Optional[float] = None
    fused_score_mean: Optional[float] = None
    fused_score_std: Optional[float] = None
    top_candidate_supported_by_dense: bool = False
    top_candidate_supported_by_sparse: bool = False
    top_candidate_supported_by_both: bool = False
    dual_retriever_support_fraction: float = 0.0
    source_diversity: int = 0
    modality_diversity: int = 0
    normalized_score_entropy: float = 0.0
    top1_top5_spread: Optional[float] = None
    coefficient_of_variation: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RerankFeatures:
    """Uncertainty and rank-disruption statistics from Qwen3-VL cross-encoder."""
    reranked_candidate_count: int = 0
    rerank_top1_score: Optional[float] = None
    rerank_top2_score: Optional[float] = None
    rerank_margin: Optional[float] = None
    rerank_score_mean: Optional[float] = None
    rerank_score_std: Optional[float] = None
    rerank_top5_spread: Optional[float] = None
    top1_changed_after_rerank: bool = False
    top3_set_change: int = 0
    rank_movement_mean: float = 0.0
    rank_movement_max: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceFeatures:
    """Structured evidence-state statistics before final answer synthesis."""
    evidence_count: int = 0
    unique_source_count: int = 0
    unique_document_count: int = 0
    evidence_modality_count: int = 0
    requirements_total: int = 0
    requirements_satisfied: int = 0
    requirements_missing: int = 0
    requirement_coverage_fraction: float = 0.0
    visual_inspection_required: bool = False
    visual_inspection_count: int = 0
    evidence_duplicate_rate: float = 0.0
    structured_missing_evidence_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentFeatures:
    """Safe structural execution and trajectory information (NO CoT or raw prompts)."""
    step_count: int = 0
    planner_call_count: int = 0
    tool_call_count: int = 0
    search_call_count: int = 0
    inspection_call_count: int = 0
    parallel_group_count: int = 0
    parallel_branch_count: int = 0
    replan_count: int = 0
    abstention_triggered: bool = False
    loop_prevention_triggered: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ServingFeatures:
    """Cheap serving-state timing and capacity observations."""
    active_requests_at_start: int = 0
    queued_requests_at_start: int = 0
    queue_wait_ms: float = 0.0
    remaining_deadline_ms: float = 0.0
    embedding_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    planner_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    end_to_end_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComputeFeatures:
    """Compute budget decisions used during execution."""
    retrieved_candidate_count: int = 0
    reranked_candidate_count: int = 0
    generated_token_count: Optional[int] = None
    embedding_calls: int = 0
    reranker_calls: int = 0
    generation_calls: int = 0
    inspection_calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchFeatures:
    """Consolidated observable input features for future policy design."""
    query: QueryFeatures = field(default_factory=QueryFeatures)
    retrieval: RetrievalFeatures = field(default_factory=RetrievalFeatures)
    fusion: FusionFeatures = field(default_factory=FusionFeatures)
    rerank: RerankFeatures = field(default_factory=RerankFeatures)
    evidence: EvidenceFeatures = field(default_factory=EvidenceFeatures)
    agent: AgentFeatures = field(default_factory=AgentFeatures)
    serving: ServingFeatures = field(default_factory=ServingFeatures)
    compute: ComputeFeatures = field(default_factory=ComputeFeatures)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query.to_dict(),
            "retrieval": self.retrieval.to_dict(),
            "fusion": self.fusion.to_dict(),
            "rerank": self.rerank.to_dict(),
            "evidence": self.evidence.to_dict(),
            "agent": self.agent.to_dict(),
            "serving": self.serving.to_dict(),
            "compute": self.compute.to_dict(),
        }


@dataclass
class OutcomeLabels:
    """Post-execution ground truth and evaluation outcomes (STRICTLY SEGREGATED FROM FEATURES)."""
    final_status: str = "UNKNOWN"
    task_success: Optional[bool] = None
    evidence_completeness: float = 0.0
    citation_validity: float = 0.0
    unsupported_answer: bool = False
    false_abstention: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchExecutionSignals:
    """
    Root typed record representing observable execution signals and outcomes for one query.
    Enforces schema versioning and strict separation of features from outcomes.
    """
    query_id: str
    schema_version: str = "p10b.v1"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    dataset_split: str = "UNSPECIFIED"  # "DEVELOPMENT" | "DIAGNOSTIC" | "EVALUATION"
    task_class: str = "UNSPECIFIED"
    is_synthetic_diagnostic: bool = False
    compute_profile_name: str = "E3_BASELINE"
    features: SearchFeatures = field(default_factory=SearchFeatures)
    outcomes: OutcomeLabels = field(default_factory=OutcomeLabels)
    
    # P10C Bypass Policy Telemetry
    policy_decision: Optional[str] = None
    policy_reason_code: Optional[str] = None
    would_bypass: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "dataset_split": self.dataset_split,
            "task_class": self.task_class,
            "is_synthetic_diagnostic": self.is_synthetic_diagnostic,
            "compute_profile_name": self.compute_profile_name,
            "features": self.features.to_dict(),
            "outcomes": self.outcomes.to_dict(),
            "policy_decision": self.policy_decision,
            "policy_reason_code": self.policy_reason_code,
            "would_bypass": self.would_bypass,
        }


# =============================================================================
# Decision-Point Stage Model & Leakage Guardrails (Milestone P10B-R1)
# =============================================================================

from enum import Enum


class DecisionStage(str, Enum):
    """
    Earliest stage at which an execution signal is legally observable.
    D0 — PRE_RETRIEVAL: Query received, query analysis/planning available, no retrieval has run.
    D1 — POST_FIRST_STAGE: Dense/sparse/RRF retrieval completed, cross-encoder reranking has NOT run.
    D2 — POST_RERANK: Reranking completed, post-rerank decisions remain.
    D3 — POST_EVIDENCE: Evidence assembled/coverage assessed, before final answer/abstention.
    D4 — POST_EXECUTION: Final outcome labels. Never valid runtime policy inputs.
    """
    D0_PRE_RETRIEVAL = "D0_PRE_RETRIEVAL"
    D1_POST_FIRST_STAGE = "D1_POST_FIRST_STAGE"
    D2_POST_RERANK = "D2_POST_RERANK"
    D3_POST_EVIDENCE = "D3_POST_EVIDENCE"
    D4_POST_EXECUTION = "D4_POST_EXECUTION"


class DecisionType(str, Enum):
    """Types of adaptive compute decisions in the search pipeline."""
    RETRIEVAL_BYPASS = "RETRIEVAL_BYPASS"            # Legal stages: D0 only
    RERANKER_BYPASS = "RERANKER_BYPASS"              # Legal stages: D0, D1
    POST_RERANK_ESCALATION = "POST_RERANK_ESCALATION"# Legal stages: D0, D1, D2
    EVIDENCE_GAP_RECOVERY = "EVIDENCE_GAP_RECOVERY"  # Legal stages: D0, D1, D2, D3


LEGAL_STAGES_FOR_DECISION: Dict[DecisionType, Set[DecisionStage]] = {
    DecisionType.RETRIEVAL_BYPASS: {
        DecisionStage.D0_PRE_RETRIEVAL,
    },
    DecisionType.RERANKER_BYPASS: {
        DecisionStage.D0_PRE_RETRIEVAL,
        DecisionStage.D1_POST_FIRST_STAGE,
    },
    DecisionType.POST_RERANK_ESCALATION: {
        DecisionStage.D0_PRE_RETRIEVAL,
        DecisionStage.D1_POST_FIRST_STAGE,
        DecisionStage.D2_POST_RERANK,
    },
    DecisionType.EVIDENCE_GAP_RECOVERY: {
        DecisionStage.D0_PRE_RETRIEVAL,
        DecisionStage.D1_POST_FIRST_STAGE,
        DecisionStage.D2_POST_RERANK,
        DecisionStage.D3_POST_EVIDENCE,
    },
}


class FeatureStageLeakageError(ValueError):
    """Raised when a policy or decision point attempts to access a feature not yet available at its stage."""
    pass


@dataclass(frozen=True)
class FeatureStageMetadata:
    """Metadata describing observation timing and decision legality for one feature."""
    feature_name: str
    earliest_available_stage: DecisionStage
    computation_cost: str
    requires_expensive_action: bool
    valid_for_decisions: List[str]
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "earliest_available_stage": self.earliest_available_stage.value,
            "computation_cost": self.computation_cost,
            "requires_expensive_action": self.requires_expensive_action,
            "valid_for_decisions": self.valid_for_decisions,
            "rationale": self.rationale,
        }


# Comprehensive feature stage metadata mapping
FEATURE_STAGE_REGISTRY: Dict[str, FeatureStageMetadata] = {
    # D0: Query features
    "query.query_character_count": FeatureStageMetadata("query.query_character_count", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Calculated directly from query text before search."),
    "query.query_token_count": FeatureStageMetadata("query.query_token_count", DecisionStage.D0_PRE_RETRIEVAL, "O(len(Q))", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Calculated via whitespace/regex tokenization before search."),
    "query.intent_type": FeatureStageMetadata("query.intent_type", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query intent analysis before retrieval."),
    "query.requirement_count": FeatureStageMetadata("query.requirement_count", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query analysis phase."),
    "query.exact_term_count": FeatureStageMetadata("query.exact_term_count", DecisionStage.D0_PRE_RETRIEVAL, "O(len(Q))", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Identified during query token analysis."),
    "query.has_exact_identifier": FeatureStageMetadata("query.has_exact_identifier", DecisionStage.D0_PRE_RETRIEVAL, "O(len(Q))", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Regex match for exact identifiers (MED-xxxx) before retrieval."),
    "query.requires_visual_evidence": FeatureStageMetadata("query.requires_visual_evidence", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query analysis requested modalities."),
    "query.requires_video_evidence": FeatureStageMetadata("query.requires_video_evidence", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query analysis requested modalities."),
    "query.is_comparative": FeatureStageMetadata("query.is_comparative", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query intent analysis before retrieval."),
    "query.is_multi_hop": FeatureStageMetadata("query.is_multi_hop", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query dependency analysis before retrieval."),
    "query.planned_branch_count": FeatureStageMetadata("query.planned_branch_count", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Number of subqueries planned before execution."),
    "query.requested_modality_count": FeatureStageMetadata("query.requested_modality_count", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "From query analysis."),
    "query.filter_count": FeatureStageMetadata("query.filter_count", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Count of pre-retrieval metadata filters."),

    # D1: Retrieval features
    "retrieval.dense_candidate_count": FeatureStageMetadata("retrieval.dense_candidate_count", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "First-stage dense candidates retrieved."),
    "retrieval.dense_top1_score": FeatureStageMetadata("retrieval.dense_top1_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top score from dense vector search."),
    "retrieval.dense_top2_score": FeatureStageMetadata("retrieval.dense_top2_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Runner-up score from dense vector search."),
    "retrieval.dense_top1_top2_margin": FeatureStageMetadata("retrieval.dense_top1_top2_margin", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Difference between top 2 dense scores."),
    "retrieval.dense_score_mean": FeatureStageMetadata("retrieval.dense_score_mean", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Mean dense score over K candidates."),
    "retrieval.dense_score_std": FeatureStageMetadata("retrieval.dense_score_std", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Score standard deviation over K candidates."),
    "retrieval.sparse_candidate_count": FeatureStageMetadata("retrieval.sparse_candidate_count", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "BM25 hits count."),
    "retrieval.sparse_top1_score": FeatureStageMetadata("retrieval.sparse_top1_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top BM25 score."),
    "retrieval.sparse_top2_score": FeatureStageMetadata("retrieval.sparse_top2_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Runner-up BM25 score."),
    "retrieval.sparse_top1_top2_margin": FeatureStageMetadata("retrieval.sparse_top1_top2_margin", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Difference between top 2 BM25 scores."),
    "retrieval.sparse_score_mean": FeatureStageMetadata("retrieval.sparse_score_mean", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Mean BM25 score."),
    "retrieval.sparse_score_std": FeatureStageMetadata("retrieval.sparse_score_std", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "BM25 score standard deviation."),
    "retrieval.overlap_at_5": FeatureStageMetadata("retrieval.overlap_at_5", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Intersection count of top 5 dense and sparse hits."),
    "retrieval.overlap_at_10": FeatureStageMetadata("retrieval.overlap_at_10", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Intersection count of top 10 dense and sparse hits."),
    "retrieval.jaccard_at_5": FeatureStageMetadata("retrieval.jaccard_at_5", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Jaccard similarity at depth 5."),
    "retrieval.jaccard_at_10": FeatureStageMetadata("retrieval.jaccard_at_10", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Jaccard similarity at depth 10."),
    "retrieval.top1_agreement": FeatureStageMetadata("retrieval.top1_agreement", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Boolean whether dense top-1 equals sparse top-1."),
    "retrieval.top3_overlap": FeatureStageMetadata("retrieval.top3_overlap", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Intersection count at depth 3."),
    "retrieval.rank_biased_overlap_p08": FeatureStageMetadata("retrieval.rank_biased_overlap_p08", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "RBO agreement between dense and sparse lists."),

    # D1: Fusion features
    "fusion.fused_candidate_count": FeatureStageMetadata("fusion.fused_candidate_count", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Total candidates fused via RRF."),
    "fusion.fused_top1_score": FeatureStageMetadata("fusion.fused_top1_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top RRF fused score."),
    "fusion.fused_top2_score": FeatureStageMetadata("fusion.fused_top2_score", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Runner-up RRF fused score."),
    "fusion.fused_margin": FeatureStageMetadata("fusion.fused_margin", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 margin in fused scores."),
    "fusion.fused_score_mean": FeatureStageMetadata("fusion.fused_score_mean", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Mean fused candidate score."),
    "fusion.fused_score_std": FeatureStageMetadata("fusion.fused_score_std", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Standard deviation of fused scores."),
    "fusion.top_candidate_supported_by_dense": FeatureStageMetadata("fusion.top_candidate_supported_by_dense", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top fused candidate present in dense hits."),
    "fusion.top_candidate_supported_by_sparse": FeatureStageMetadata("fusion.top_candidate_supported_by_sparse", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top fused candidate present in BM25 hits."),
    "fusion.top_candidate_supported_by_both": FeatureStageMetadata("fusion.top_candidate_supported_by_both", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top fused candidate corroborated by both retrievers."),
    "fusion.dual_retriever_support_fraction": FeatureStageMetadata("fusion.dual_retriever_support_fraction", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Fraction of fused hits found in both retrievers."),
    "fusion.source_diversity": FeatureStageMetadata("fusion.source_diversity", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Number of unique datasets represented."),
    "fusion.modality_diversity": FeatureStageMetadata("fusion.modality_diversity", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Number of unique modalities represented."),
    "fusion.normalized_score_entropy": FeatureStageMetadata("fusion.normalized_score_entropy", DecisionStage.D1_POST_FIRST_STAGE, "O(K)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Shannon entropy of first-stage RRF scores."),
    "fusion.top1_top5_spread": FeatureStageMetadata("fusion.top1_top5_spread", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 to Top-5 score spread in fused hits."),
    "fusion.coefficient_of_variation": FeatureStageMetadata("fusion.coefficient_of_variation", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Score CV in fused hits."),

    # D2: Rerank features (REQUIRES CROSS-ENCODER EXECUTION)
    "rerank.reranked_candidate_count": FeatureStageMetadata("rerank.reranked_candidate_count", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Available only after cross-encoder has scored candidates."),
    "rerank.rerank_top1_score": FeatureStageMetadata("rerank.rerank_top1_score", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Score of top cross-encoder candidate."),
    "rerank.rerank_top2_score": FeatureStageMetadata("rerank.rerank_top2_score", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Score of second cross-encoder candidate."),
    "rerank.rerank_margin": FeatureStageMetadata("rerank.rerank_margin", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 margin after reranking."),
    "rerank.rerank_top1_top2_margin": FeatureStageMetadata("rerank.rerank_top1_top2_margin", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 margin after reranking."),
    "rerank.rerank_top1_top5_spread": FeatureStageMetadata("rerank.rerank_top1_top5_spread", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 to Top-5 score spread."),
    "rerank.rerank_top5_spread": FeatureStageMetadata("rerank.rerank_top5_spread", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Top-1 to Top-5 score spread."),
    "rerank.rerank_score_mean": FeatureStageMetadata("rerank.rerank_score_mean", DecisionStage.D2_POST_RERANK, "O(K)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Mean reranker score."),
    "rerank.rerank_score_std": FeatureStageMetadata("rerank.rerank_score_std", DecisionStage.D2_POST_RERANK, "O(K)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Reranker score standard deviation."),
    "rerank.top1_changed_after_rerank": FeatureStageMetadata("rerank.top1_changed_after_rerank", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Whether reranker swapped rank 1."),
    "rerank.top3_set_change": FeatureStageMetadata("rerank.top3_set_change", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Whether top 3 set changed after reranking."),
    "rerank.rank_movement_mean": FeatureStageMetadata("rerank.rank_movement_mean", DecisionStage.D2_POST_RERANK, "O(K)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Mean rank shift between first-stage and reranking. ILLEGAL FOR RERANKER BYPASS."),
    "rerank.rank_movement_max": FeatureStageMetadata("rerank.rank_movement_max", DecisionStage.D2_POST_RERANK, "O(K)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Max rank shift after reranking. ILLEGAL FOR RERANKER BYPASS."),

    # D3: Evidence features (REQUIRES EVIDENCE ASSESSMENT)
    "evidence.evidence_count": FeatureStageMetadata("evidence.evidence_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Evidence items collected in agent state."),
    "evidence.unique_source_count": FeatureStageMetadata("evidence.unique_source_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Unique sources represented in evidence."),
    "evidence.unique_document_count": FeatureStageMetadata("evidence.unique_document_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Unique documents represented in evidence."),
    "evidence.evidence_modality_count": FeatureStageMetadata("evidence.evidence_modality_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Unique modalities in evidence."),
    "evidence.requirements_total": FeatureStageMetadata("evidence.requirements_total", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Total requirements tracked."),
    "evidence.requirements_satisfied": FeatureStageMetadata("evidence.requirements_satisfied", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Requirements verified satisfied."),
    "evidence.requirements_missing": FeatureStageMetadata("evidence.requirements_missing", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Requirements remaining unsatisfied."),
    "evidence.requirement_coverage_fraction": FeatureStageMetadata("evidence.requirement_coverage_fraction", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Fraction of satisfied requirements."),
    "evidence.visual_inspection_required": FeatureStageMetadata("evidence.visual_inspection_required", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Whether visual inspection remains pending."),
    "evidence.visual_inspection_count": FeatureStageMetadata("evidence.visual_inspection_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "VLM inspection turns performed."),
    "evidence.evidence_duplicate_rate": FeatureStageMetadata("evidence.evidence_duplicate_rate", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Fraction of redundant evidence chunks."),
    "evidence.structured_missing_evidence_reasons": FeatureStageMetadata("evidence.structured_missing_evidence_reasons", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "Categorical gap diagnosis."),

    # D3: Agent features (TRAJECTORY DYNAMICS)
    "agent.step_count": FeatureStageMetadata("agent.step_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Total execution steps executed."),
    "agent.planner_call_count": FeatureStageMetadata("agent.planner_call_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "LLM planner invocations."),
    "agent.tool_call_count": FeatureStageMetadata("agent.tool_call_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Total tool invocations."),
    "agent.search_call_count": FeatureStageMetadata("agent.search_call_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Search calls executed."),
    "agent.inspection_call_count": FeatureStageMetadata("agent.inspection_call_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Visual inspections executed."),
    "agent.parallel_group_count": FeatureStageMetadata("agent.parallel_group_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Parallel dispatch groups."),
    "agent.parallel_branch_count": FeatureStageMetadata("agent.parallel_branch_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Parallel branches executed."),
    "agent.replan_count": FeatureStageMetadata("agent.replan_count", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Replanning turns triggered."),
    "agent.abstention_triggered": FeatureStageMetadata("agent.abstention_triggered", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Whether safe abstention was triggered."),
    "agent.loop_prevention_triggered": FeatureStageMetadata("agent.loop_prevention_triggered", DecisionStage.D3_POST_EVIDENCE, "O(1)", False, ["EVIDENCE_GAP_RECOVERY"], "Whether loop prevention halted repeat search."),

    # Serving features
    "serving.active_requests_at_start": FeatureStageMetadata("serving.active_requests_at_start", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Serving active requests before query execution."),
    "serving.queued_requests_at_start": FeatureStageMetadata("serving.queued_requests_at_start", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Queued requests before query execution."),
    "serving.queue_wait_ms": FeatureStageMetadata("serving.queue_wait_ms", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Queue wait time before admission."),
    "serving.remaining_deadline_ms": FeatureStageMetadata("serving.remaining_deadline_ms", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Time budget remaining before request timeout."),
    "serving.embedding_latency_ms": FeatureStageMetadata("serving.embedding_latency_ms", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Dense embedding inference latency."),
    "serving.retrieval_latency_ms": FeatureStageMetadata("serving.retrieval_latency_ms", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Qdrant first-stage retrieval latency."),
    "serving.rerank_latency_ms": FeatureStageMetadata("serving.rerank_latency_ms", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Cross-encoder rerank latency."),
    "serving.planner_latency_ms": FeatureStageMetadata("serving.planner_latency_ms", DecisionStage.D0_PRE_RETRIEVAL, "O(1)", False, ["RETRIEVAL_BYPASS", "RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Query analysis / planner latency."),
    "serving.generation_latency_ms": FeatureStageMetadata("serving.generation_latency_ms", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "LLM answer generation latency."),
    "serving.end_to_end_latency_ms": FeatureStageMetadata("serving.end_to_end_latency_ms", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Total request latency."),

    # Compute features
    "compute.retrieved_candidate_count": FeatureStageMetadata("compute.retrieved_candidate_count", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Candidates retrieved in first stage."),
    "compute.reranked_candidate_count": FeatureStageMetadata("compute.reranked_candidate_count", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Candidates passed to reranker."),
    "compute.generated_token_count": FeatureStageMetadata("compute.generated_token_count", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Tokens generated in final answer."),
    "compute.embedding_calls": FeatureStageMetadata("compute.embedding_calls", DecisionStage.D1_POST_FIRST_STAGE, "O(1)", False, ["RERANKER_BYPASS", "POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Embedding service calls."),
    "compute.reranker_calls": FeatureStageMetadata("compute.reranker_calls", DecisionStage.D2_POST_RERANK, "O(1)", True, ["POST_RERANK_ESCALATION", "EVIDENCE_GAP_RECOVERY"], "Reranker service calls."),
    "compute.generation_calls": FeatureStageMetadata("compute.generation_calls", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "LLM generation calls."),
    "compute.inspection_calls": FeatureStageMetadata("compute.inspection_calls", DecisionStage.D3_POST_EVIDENCE, "O(1)", True, ["EVIDENCE_GAP_RECOVERY"], "VLM inspection calls."),

    # D4: Outcome labels (POST-EXECUTION GROUND TRUTH ONLY)
    "outcomes.final_status": FeatureStageMetadata("outcomes.final_status", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Final answer status. NEVER legal as policy input."),
    "outcomes.task_success": FeatureStageMetadata("outcomes.task_success", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Deterministic task success label. NEVER legal as policy input."),
    "outcomes.evidence_completeness": FeatureStageMetadata("outcomes.evidence_completeness", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Final evidence completeness score. NEVER legal as policy input."),
    "outcomes.citation_validity": FeatureStageMetadata("outcomes.citation_validity", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Final citation precision. NEVER legal as policy input."),
    "outcomes.unsupported_answer": FeatureStageMetadata("outcomes.unsupported_answer", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Safety violation flag. NEVER legal as policy input."),
    "outcomes.false_abstention": FeatureStageMetadata("outcomes.false_abstention", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Abstention on solvable task flag. NEVER legal as policy input."),
    "outcomes.latency_ms": FeatureStageMetadata("outcomes.latency_ms", DecisionStage.D4_POST_EXECUTION, "POST_HOC", True, [], "Total request latency. NEVER legal as policy input."),
}


class DecisionStageGuard:
    """Automated guardrail preventing policies from requesting features not yet observable at their stage."""

    @staticmethod
    def validate_feature_legality(decision: DecisionType, requested_features: List[str]) -> None:
        """
        Validate that all requested features are legally available at the decision point.
        Raises FeatureStageLeakageError if any feature belongs to a later stage.
        """
        legal_stages = LEGAL_STAGES_FOR_DECISION[decision]
        illegal = []

        for feat in requested_features:
            meta = FEATURE_STAGE_REGISTRY.get(feat)
            if meta is None:
                # Check prefix match for feature group e.g. "rerank"
                matching_metas = [m for k, m in FEATURE_STAGE_REGISTRY.items() if k.startswith(feat + ".")]
                if matching_metas:
                    for m in matching_metas:
                        if m.earliest_available_stage not in legal_stages:
                            illegal.append((m.feature_name, m.earliest_available_stage.value))
                else:
                    # Unknown feature name
                    continue
            elif meta.earliest_available_stage not in legal_stages:
                illegal.append((feat, meta.earliest_available_stage.value))

        if illegal:
            permitted = sorted([s.value for s in legal_stages])
            raise FeatureStageLeakageError(
                f"Decision '{decision.value}' permitted observation stages are {permitted}, "
                f"but requested {len(illegal)} illegal future feature(s): {illegal}"
            )


def export_feature_stage_registry(output_path: Path) -> Dict[str, Any]:
    """Export the machine-readable stage registry JSON."""
    data = {
        "milestone": "P10B-R1",
        "total_features_registered": len(FEATURE_STAGE_REGISTRY),
        "stages": [s.value for s in DecisionStage],
        "decisions": [d.value for d in DecisionType],
        "legal_stages_by_decision": {
            d.value: sorted([s.value for s in stages])
            for d, stages in LEGAL_STAGES_FOR_DECISION.items()
        },
        "features": {k: v.to_dict() for k, v in FEATURE_STAGE_REGISTRY.items()},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(output_path, "w") as fp:
        json.dump(data, fp, indent=2)
    return data

def evaluate_reranker_bypass_policy(features: QueryFeatures) -> Tuple[str, str, bool]:
    """
    Deterministic policy for safe cross-encoder reranker bypass (P10C).
    Returns (decision, reason_code, would_bypass).
    """
    if features.requirement_count > 1 or features.planned_branch_count > 1:
        return "RUN_RERANKER", "RUN_MULTI_REQUIREMENT", False
        
    if features.has_exact_identifier:
        return "RUN_RERANKER", "RUN_EXACT_IDENTIFIER", False
        
    intent_val = features.intent_type.value if hasattr(features.intent_type, 'value') else features.intent_type
    if features.is_comparative or str(intent_val) == 'COMPARISON':
        return "RUN_RERANKER", "RUN_COMPARATIVE", False
        
    if features.is_multi_hop:
        return "RUN_RERANKER", "RUN_MULTI_HOP", False
        
    if features.requires_visual_evidence and not features.requires_video_evidence:
        return "BYPASS_RERANKER", "BYPASS_VISUAL_NATIVE", True
        
    if features.query_token_count >= 10:
        return "RUN_RERANKER", "RUN_LONG_QUERY", False
        
    return "BYPASS_RERANKER", "BYPASS_SIMPLE_FACT", True

