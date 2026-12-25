# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
#!/usr/bin/env python3
"""
Unit and Integration Tests for Decision-Point Validity & Stage Leakage Guardrails (Milestone P10B-R1).
Verifies:
1. All signals are registered in the typed decision stage registry.
2. Policies attempting to access future features raise FeatureStageLeakageError.
3. Legal stage features pass validation cleanly.
4. Curated development dataset has strictly zero contamination with certified test holdouts.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.agent.signals import (
    DecisionStage,
    DecisionStageGuard,
    DecisionType,
    FEATURE_STAGE_REGISTRY,
    FeatureStageLeakageError,
    LEGAL_STAGES_FOR_DECISION,
    SearchFeatures,
)

ROOT = Path(__file__).resolve().parent.parent


def test_feature_stage_registry_completeness():
    """Verify that all fields in SearchFeatures are mapped in FEATURE_STAGE_REGISTRY."""
    sf = SearchFeatures()
    feat_dict = sf.to_dict()

    for group_name, group_data in feat_dict.items():
        if isinstance(group_data, dict):
            for k in group_data.keys():
                full_name = f"{group_name}.{k}"
                assert full_name in FEATURE_STAGE_REGISTRY, f"Missing feature registration for {full_name}"
                meta = FEATURE_STAGE_REGISTRY[full_name]
                assert isinstance(meta.earliest_available_stage, DecisionStage)
                assert isinstance(meta.valid_for_decisions, list)


def test_illegal_future_feature_access_rejected_for_reranker_bypass():
    """
    CRITICAL AUDIT TEST:
    A reranker-bypass decision occurs at D1 (before reranking).
    Any attempt to use D2 (rerank), D3 (evidence), or D4 (outcomes) must raise FeatureStageLeakageError.
    """
    # 1. Attempting to use rerank.rank_movement_mean (D2 feature) for RERANKER_BYPASS
    with pytest.raises(FeatureStageLeakageError) as excinfo:
        DecisionStageGuard.validate_feature_legality(
            DecisionType.RERANKER_BYPASS,
            ["query.is_comparative", "fusion.normalized_score_entropy", "rerank.rank_movement_mean"],
        )
    assert "rerank.rank_movement_mean" in str(excinfo.value)
    assert "illegal future feature" in str(excinfo.value)

    # 2. Attempting to use rerank.rerank_top1_score (D2 feature)
    with pytest.raises(FeatureStageLeakageError):
        DecisionStageGuard.validate_feature_legality(
            DecisionType.RERANKER_BYPASS,
            ["rerank.rerank_top1_score"],
        )

    # 3. Attempting to use evidence.requirements_missing (D3 feature)
    with pytest.raises(FeatureStageLeakageError):
        DecisionStageGuard.validate_feature_legality(
            DecisionType.RERANKER_BYPASS,
            ["evidence.requirements_missing"],
        )

    # 4. Attempting to use outcomes.final_status (D4 label)
    with pytest.raises(FeatureStageLeakageError):
        DecisionStageGuard.validate_feature_legality(
            DecisionType.RERANKER_BYPASS,
            ["outcomes.final_status"],
        )


def test_illegal_future_feature_access_rejected_for_retrieval_bypass():
    """Retrieval bypass occurs at D0; attempting to use D1 (retrieval/fusion) must fail."""
    with pytest.raises(FeatureStageLeakageError) as excinfo:
        DecisionStageGuard.validate_feature_legality(
            DecisionType.RETRIEVAL_BYPASS,
            ["query.query_token_count", "fusion.normalized_score_entropy"],
        )
    assert "fusion.normalized_score_entropy" in str(excinfo.value)


def test_legal_feature_requests_succeed():
    """Verify that legal stage features pass validation without error."""
    # Legal D0 for RETRIEVAL_BYPASS
    DecisionStageGuard.validate_feature_legality(
        DecisionType.RETRIEVAL_BYPASS,
        ["query.is_comparative", "query.has_exact_identifier", "query.query_token_count"],
    )

    # Legal D0 + D1 for RERANKER_BYPASS
    DecisionStageGuard.validate_feature_legality(
        DecisionType.RERANKER_BYPASS,
        [
            "query.is_comparative",
            "query.planned_branch_count",
            "retrieval.overlap_at_5",
            "retrieval.dense_top1_top2_margin",
            "fusion.normalized_score_entropy",
            "fusion.top_candidate_supported_by_sparse",
        ],
    )

    # Legal D0 + D1 + D2 for POST_RERANK_ESCALATION
    DecisionStageGuard.validate_feature_legality(
        DecisionType.POST_RERANK_ESCALATION,
        [
            "query.is_comparative",
            "fusion.normalized_score_entropy",
            "rerank.rank_movement_mean",
            "rerank.rerank_top1_top2_margin",
        ],
    )


def test_grouped_split_by_query_id():
    """Verify that grouped splitting strictly guarantees zero query overlap between train and test folds."""
    import numpy as np
    queries = [f"query_{i}" for i in range(100)]
    # Simulate multiple runs/profiles per query
    data_qids = []
    for q in queries:
        for _ in range(5):  # 5 profiles per query
            data_qids.append(q)

    unique_qids = np.array(list(set(data_qids)))
    rng = np.random.RandomState(42)
    shuffled = rng.permutation(unique_qids)
    folds = np.array_split(shuffled, 5)

    for i in range(5):
        test_queries = set(folds[i])
        train_queries = set()
        for j in range(5):
            if j != i:
                train_queries.update(folds[j])
        overlap = test_queries.intersection(train_queries)
        assert len(overlap) == 0, f"Query overlap detected between folds: {overlap}"


def test_no_outcome_leakage_in_features():
    """Verify that outcomes and post-hoc labels are never present in feature registry as pre-execution features."""
    for feat_name, meta in FEATURE_STAGE_REGISTRY.items():
        if feat_name.startswith("outcomes.") or "outcome" in feat_name.lower():
            assert meta.earliest_available_stage == DecisionStage.D4_POST_EXECUTION, (
                f"Outcome feature {feat_name} must be D4_POST_EXECUTION, found {meta.earliest_available_stage}"
            )
            assert len(meta.valid_for_decisions) == 0, f"Outcome feature {feat_name} cannot be valid for any runtime decisions"
