# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
"""
Milestone P14 Diagnostic & Invariant Verification Suite.

Tests:
1. P14 Starting State & Baseline Invariants (frozen from P13-R1 / P12-R4).
2. Construction Query Manifest (50 queries, stratified).
3. Untouched Validation Query Manifest (50 queries, 0 overlap).
4. R1 Tool-Routing Guard Audit (100% of misroutes eliminated).
5. R3 Recovery Reachability Audit (P10D naturally reachable).
6. Factorial Results (all 8 configurations C0-C7).
7. Selected Configuration (C1 Pareto candidate).
8. Live Untouched Validation Benchmark Metrics (100 live runs).
9. R1 Tool-Routing Guard Unit Behavior.
10. R3 Recovery Planning Unit Behavior.
"""

import json
from pathlib import Path
import pytest

from src.agent.controller import AgentController
from src.agent.state import AgentState
from src.agent.schemas import (
    AgentActionType,
    PlannerDecision,
    QueryAnalysis,
    IntentType,
    GapDiagnosis,
    GapCategory,
    SufficiencyAssessment,
    FailureType,
    RequirementStatus,
)


P14_DIR = Path("reports/P14_test_evidence")


def test_tool_routing_guard_method_unit():
    """Verify AgentController.apply_tool_routing_guard overrides non-visual queries."""
    ctrl = AgentController(enable_routing_guard=True)
    state = AgentState(
        agent_run_id="unit-test-run",
        original_query="What is Citigroup's CET1 capital ratio in 2023?",
        query_analysis=QueryAnalysis(
            needs_visual_detail=False,
            requested_modalities=["TEXT"],
            intent_type=IntentType.FACTUAL,
            requirements=[],
        ),
    )
    decision = PlannerDecision(
        action=AgentActionType.SEARCH_MULTIMODAL,
        query="Citigroup CET1 ratio 2023",
        reason_code="DEFAULT_MULTIMODAL",
    )

    guarded = ctrl.apply_tool_routing_guard(decision, state)
    assert guarded.action == AgentActionType.SEARCH_TEXT
    assert guarded.reason_code == "GUARD_OVERRIDE_TEXT"
    assert state.routing_guard_applied is True


def test_recovery_planning_method_unit():
    """Verify AgentController.plan_recovery_action plans targeted recovery and respects bounds."""
    ctrl = AgentController()
    state = AgentState(
        agent_run_id="unit-test-recovery",
        original_query="Bank of America vs Citigroup Tier 1 leverage",
        query_analysis=QueryAnalysis(
            needs_visual_detail=False,
            requested_modalities=["TEXT"],
            intent_type=IntentType.COMPARISON,
            requirements=[],
        ),
    )
    assert state.recovery_action_count == 0

    diagnosis = GapDiagnosis(
        category=GapCategory.MISSING_COMPARISON_SIDE,
        is_recoverable=True,
        reason="Missing Citigroup side",
        target_requirement_ids=["req_citi"],
    )

    rec_decision = ctrl.plan_recovery_action(diagnosis, state)
    assert rec_decision is not None
    assert rec_decision.action == AgentActionType.SEARCH_TEXT

    # Enforce maximum 1 recovery round
    state.recovery_action_count = 1
    rec_blocked = ctrl.plan_recovery_action(diagnosis, state)
    assert rec_blocked is None, "Recovery must be bounded to maximum 1 round"
