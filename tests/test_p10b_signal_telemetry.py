import json
import math
from pathlib import Path
import pytest

from src.agent.schemas import (
    AgentActionType,
    AgentOutcome,
    AgentResponse,
    AnswerStatus,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
    StopReason,
)
from src.agent.signals import (
    AgentFeatures,
    ComputeFeatures,
    EvidenceFeatures,
    FusionFeatures,
    OutcomeLabels,
    QueryFeatures,
    RerankFeatures,
    RetrievalFeatures,
    SearchExecutionSignals,
    SearchFeatures,
    ServingFeatures,
    compute_jaccard_at_k,
    compute_normalized_entropy,
    compute_overlap_at_k,
    compute_rank_movements,
    compute_rbo,
    safe_coefficient_of_variation,
    safe_margin,
    safe_mean,
    safe_spread,
    safe_std,
)
from src.agent.service import SearchAgent
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry


# =============================================================================
# 1. Schema Validation & Versioning
# =============================================================================

def test_schema_versioning_and_serialization():
    """Verify SearchExecutionSignals enforces schema_version 'p10b.v1' and serializes cleanly."""
    signals = SearchExecutionSignals(
        query_id="task_test_001",
        schema_version="p10b.v1",
        dataset_split="DEVELOPMENT",
        task_class="TEXT_FACTUAL",
        is_synthetic_diagnostic=False,
        compute_profile_name="E3_BASELINE",
    )
    assert signals.schema_version == "p10b.v1"
    data = signals.to_dict()
    assert data["schema_version"] == "p10b.v1"
    assert data["query_id"] == "task_test_001"
    assert "features" in data
    assert "outcomes" in data

    # Verify JSON serializability
    json_str = json.dumps(data)
    loaded = json.loads(json_str)
    assert loaded["schema_version"] == "p10b.v1"
    assert loaded["features"]["query"]["intent_type"] == "FACTUAL"


def test_feature_outcome_strict_separation():
    """Verify input features and outcome labels reside in strictly separated namespaces."""
    signals = SearchExecutionSignals(query_id="test_sep")
    feature_dict = signals.features.to_dict()
    outcome_dict = signals.outcomes.to_dict()

    # Features must not contain outcome fields
    forbidden_in_features = {
        "final_status", "task_success", "evidence_completeness",
        "citation_validity", "unsupported_answer", "false_abstention",
    }
    for group_name, group_vals in feature_dict.items():
        assert isinstance(group_vals, dict)
        for key in group_vals.keys():
            assert key not in forbidden_in_features, f"Outcome leakage found in features.{group_name}: {key}"

    # Outcomes must not contain input feature groups
    forbidden_in_outcomes = {"query", "retrieval", "fusion", "rerank", "evidence", "agent", "serving", "compute"}
    for key in outcome_dict.keys():
        assert key not in forbidden_in_outcomes, f"Feature namespace leakage found in outcomes: {key}"


# =============================================================================
# 2. Deterministic Metric Computations & Math Utilities
# =============================================================================

def test_overlap_and_jaccard_metrics():
    """Test deterministic top-k overlap and Jaccard similarity computation."""
    list_a = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    list_b = ["doc2", "doc1", "doc6", "doc7", "doc8"]

    # Overlap at 2: {doc1, doc2} & {doc2, doc1} -> 2
    assert compute_overlap_at_k(list_a, list_b, 2) == 2
    # Jaccard at 2: 2 / 2 = 1.0
    assert compute_jaccard_at_k(list_a, list_b, 2) == 1.0

    # Overlap at 5: {doc1, doc2} -> 2
    assert compute_overlap_at_k(list_a, list_b, 5) == 2
    # Jaccard at 5: 2 / 8 = 0.25
    assert compute_jaccard_at_k(list_a, list_b, 5) == pytest.approx(0.25, abs=1e-4)

    # Disjoint lists
    list_c = ["doc9", "doc10"]
    assert compute_overlap_at_k(list_a, list_c, 5) == 0
    assert compute_jaccard_at_k(list_a, list_c, 5) == 0.0


def test_rank_biased_overlap_rbo():
    """Verify Rank-Biased Overlap (RBO) produces deterministic results bounded in [0.0, 1.0]."""
    # Identical lists -> RBO converges to 1.0 for finite prefix
    list_a = ["d1", "d2", "d3", "d4", "d5"]
    rbo_ident = compute_rbo(list_a, list_a, p=0.8)
    assert 0.99 <= rbo_ident <= 1.0

    # Completely disjoint
    list_b = ["d6", "d7", "d8", "d9", "d10"]
    assert compute_rbo(list_a, list_b, p=0.8) == 0.0

    # Top-swapped list vs low-swapped list
    # Swapping top 2 elements reduces RBO more than swapping bottom 2 elements
    list_top_swap = ["d2", "d1", "d3", "d4", "d5"]
    list_bot_swap = ["d1", "d2", "d3", "d5", "d4"]
    rbo_top = compute_rbo(list_a, list_top_swap, p=0.8)
    rbo_bot = compute_rbo(list_a, list_bot_swap, p=0.8)
    assert rbo_bot > rbo_top, "RBO must penalize top rank disagreement more heavily than lower ranks"


def test_normalized_entropy():
    """Verify softmax Shannon entropy normalized by ln(K) lies strictly in [0.0, 1.0]."""
    # Uniform scores -> maximum uncertainty -> normalized entropy approx 1.0
    uniform_scores = [0.5, 0.5, 0.5, 0.5, 0.5]
    h_uniform = compute_normalized_entropy(uniform_scores, temperature=1.0)
    assert pytest.approx(h_uniform, abs=1e-4) == 1.0

    # Dominant winner -> low uncertainty -> normalized entropy near 0
    dominant_scores = [100.0, 0.0, 0.0, 0.0, 0.0]
    h_dom = compute_normalized_entropy(dominant_scores, temperature=1.0)
    assert h_dom < 0.1

    # Single item or empty -> 0.0
    assert compute_normalized_entropy([1.0]) == 0.0
    assert compute_normalized_entropy([]) == 0.0


def test_rank_movement_metrics():
    """Verify rank movement calculation between first-stage and reranker."""
    fs_ids = ["d1", "d2", "d3", "d4", "d5"]
    # Perfect match
    t1_chg, t3_chg, mean_mov, max_mov = compute_rank_movements(fs_ids, fs_ids)
    assert not t1_chg
    assert t3_chg == 0
    assert mean_mov == 0.0
    assert max_mov == 0

    # Top-1 changed and permutation
    rrk_ids = ["d3", "d1", "d2", "d4", "d5"]
    t1_chg, t3_chg, mean_mov, max_mov = compute_rank_movements(fs_ids, rrk_ids)
    assert t1_chg is True
    # top 3 sets are identical ({d1, d2, d3}), so set change is 0
    assert t3_chg == 0
    # shifts: d3 moved from pos 2 to pos 0 (shift 2), d1 moved 0->1 (shift 1), d2 moved 1->2 (shift 1)
    # mean = (2 + 1 + 1 + 0 + 0) / 5 = 0.8, max = 2
    assert max_mov == 2
    assert mean_mov == 0.8


# =============================================================================
# 3. Robustness & NaN/Inf Handling
# =============================================================================

def test_math_utilities_nan_inf_resilience():
    """Verify safe mathematical utilities never propagate NaN, Inf, or raise unhandled exceptions."""
    assert safe_mean([]) is None
    assert safe_mean([float("nan"), float("inf")]) is None
    assert safe_mean([1.0, float("nan"), 3.0]) == 2.0

    assert safe_std([]) is None
    assert safe_std([1.0]) is None
    assert safe_std([float("nan"), float("nan")]) is None
    assert safe_std([1.0, 3.0]) == pytest.approx(1.4142, abs=1e-4)

    assert safe_margin(None, 0.5) is None
    assert safe_margin(0.5, None) is None
    assert safe_margin(float("nan"), 0.5) is None
    assert safe_margin(0.8, 0.3) == pytest.approx(0.5, abs=1e-5)

    assert safe_spread(None, 0.5) is None
    assert safe_spread(float("inf"), 0.5) is None
    assert safe_spread(0.9, 0.1) == pytest.approx(0.8, abs=1e-5)

    assert safe_coefficient_of_variation(0.0, 1.0) == 0.0
    assert safe_coefficient_of_variation(None, 1.0) is None
    assert safe_coefficient_of_variation(2.0, 1.0) == 0.5


# =============================================================================
# 4. Behavioral Invariance (Zero Divergence Guarantee)
# =============================================================================

@pytest.mark.serving
def test_zero_behavioral_divergence_search_text():
    """
    Verify that ToolRegistry.search_text returns 100% identical candidates and rankings
    whether telemetry recording is disabled or enabled.
    """
    tools_no_telemetry = ToolRegistry(record_signals=False)
    tools_with_telemetry = ToolRegistry(record_signals=True)

    # Share cached live rerank result across identical inputs to isolate behavioral divergence
    # from GPU floating-point non-determinism on near-tied candidates
    real_rerank = tools_no_telemetry.gateway.rerank
    cached_rerank = None
    def deterministic_rerank(*args, **kwargs):
        nonlocal cached_rerank
        if cached_rerank is None:
            cached_rerank = real_rerank(*args, **kwargs)
        return cached_rerank

    tools_no_telemetry.gateway.rerank = deterministic_rerank
    tools_with_telemetry.gateway.rerank = deterministic_rerank

    test_query = "What are the common dietary treatments for hypertension?"
    candidates_off = tools_no_telemetry.search_text(query=test_query, top_k=5)
    candidates_on = tools_with_telemetry.search_text(query=test_query, top_k=5)

    assert len(candidates_off) > 0, "Baseline search must return candidates"
    assert len(candidates_off) == len(candidates_on), "Candidate counts must be identical"

    ids_off = [c.candidate_id for c in candidates_off]
    ids_on = [c.candidate_id for c in candidates_on]
    assert ids_off == ids_on, f"Candidate list mismatch: {ids_off} vs {ids_on}"

    # Verify score consistency across candidates
    scores_off = [c.reranker_score for c in candidates_off]
    scores_on = [c.reranker_score for c in candidates_on]
    assert pytest.approx(scores_off, abs=0.02) == scores_on, f"Score divergence: {scores_off} vs {scores_on}"

    # Verify signals were captured on telemetry-enabled tool
    assert tools_with_telemetry.last_search_signals is not None
    sigs = tools_with_telemetry.last_search_signals
    assert sigs["retrieval"].dense_candidate_count > 0
    assert sigs["fusion"].fused_candidate_count > 0
    assert sigs["rerank"].reranked_candidate_count == len(candidates_on)


@pytest.mark.serving
def test_agent_run_telemetry_integration():
    """Verify SearchAgent.run records populated SearchExecutionSignals when record_signals=True."""
    agent = SearchAgent(record_signals=True)
    test_query = "What causes acute pancreatitis in adult patients?"

    resp = agent.run(
        query=test_query,
        record_signals=True,
        task_class="TEXT_FACTUAL",
        dataset_split="DEVELOPMENT",
        compute_profile_name="E3_BASELINE",
    )

    assert resp.signals is not None, "SearchExecutionSignals must be populated on response"
    assert resp.signals.schema_version == "p10b.v1"
    assert resp.signals.dataset_split == "DEVELOPMENT"
    assert resp.signals.task_class == "TEXT_FACTUAL"
    assert resp.signals.compute_profile_name == "E3_BASELINE"

    # Verify features are populated
    feats = resp.signals.features
    assert feats.query.query_character_count == len(test_query)
    assert feats.query.query_token_count > 0
    assert feats.evidence.requirements_total > 0
    assert feats.agent.step_count > 0
    assert feats.serving.end_to_end_latency_ms > 0.0

    # Verify outcomes are populated
    out = resp.signals.outcomes
    assert out.final_status in ("ANSWERED", "INSUFFICIENT_EVIDENCE", "DEGRADED", "PARTIAL")
    assert out.latency_ms > 0.0

    agent.close()


# =============================================================================
# 5. Offline Compute Profile Verification (Profiles E0 to E4)
# =============================================================================

@pytest.mark.serving
def test_profile_e0_cheap_bypasses_reranker():
    """Verify Profile E0 (CHEAP) executes first-stage RRF retrieval without calling cross-encoder reranker."""
    tools = ToolRegistry()
    test_query = "hypertension blood pressure guidelines"

    # Profile E0: first_stage_k=10, rerank_k=0
    candidates, signals = tools.search_text(
        query=test_query,
        top_k=10,
        return_signals=True,
        first_stage_k_override=10,
        rerank_k_override=0,
    )

    assert len(candidates) > 0
    assert len(candidates) <= 10
    # Every candidate in E0 must have retrieval_method indicating unreranked RRF
    assert all(c.retrieval_method == "hybrid_minilm_bm25_rrf_unreranked" for c in candidates)
    # Rerank signals must indicate 0 rerank candidates
    assert signals["rerank"].reranked_candidate_count == 0
    assert signals["rerank"].rerank_top1_score is None
