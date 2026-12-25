from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.agent.branch_executor import ParallelBranchExecutor
from src.agent.controller import AgentController
from src.agent.schemas import (
    AgentActionType,
    AgentOutcome,
    AnswerStatus,
    BranchExecutionResult,
    CorpusCapabilities,
    IntentType,
    InspectionStatus,
    PlannerDecision,
    QueryAnalysis,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
    StopReason,
    SubqueryBranch,
)
from src.agent.service import SearchAgent
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry


def _create_mock_evidence(candidate_id: str, text: str, score: float = 0.9) -> SearchEvidence:
    return SearchEvidence(
        evidence_id=f"ev_{candidate_id}",
        candidate_id=candidate_id,
        source_id=f"src_{candidate_id}",
        source_name=f"Document_{candidate_id}.pdf",
        modality="TEXT",
        text=text,
        first_stage_rank=1,
        reranker_score=score,
        request_ids=["req_test"],
        degraded=False,
    )


# =========================================================================
# 1. INDEPENDENT BRANCHES ACTUALLY OVERLAP CONCURRENTLY
# =========================================================================
def test_independent_branches_overlap_concurrency():
    """
    Verify that 2 independent search branches execute concurrently.
    Two synthetic 200 ms branches should take substantially closer to ~200 ms than ~400 ms.
    """
    executor = ParallelBranchExecutor(max_parallel_branches=2)

    mock_tools = MagicMock(spec=ToolRegistry)
    def slow_search(query: str, top_k: int = 20, filters: Optional[Dict[str, Any]] = None):
        time.sleep(0.20)
        return [_create_mock_evidence(f"doc_{query}", f"Content for {query}")]

    mock_tools.search_text.side_effect = slow_search

    branches = [
        SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="model_a_memory", target_requirement_ids=["r1"]),
        SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="model_b_memory", target_requirement_ids=["r2"]),
    ]

    t0 = time.time()
    results, trace = executor.execute_parallel_group(branches=branches, tools=mock_tools, deadline_timeout_sec=5.0)
    elapsed = time.time() - t0

    assert len(results) == 2
    assert all(r.status == "SUCCESS" for r in results)
    assert trace.branch_count == 2

    # If sequential, elapsed would be >= 0.40s. With concurrency, it must finish well under 0.35s.
    assert elapsed < 0.35, f"Parallel execution took {elapsed:.3f}s; expected < 0.35s for overlapping 200ms branches"
    assert elapsed >= 0.18, f"Parallel execution took {elapsed:.3f}s; expected >= 0.18s"

    executor.close()


# =========================================================================
# 2. DEPENDENT BRANCHES REMAIN SEQUENTIAL (MULTI-HOP SAFETY)
# =========================================================================
def test_dependent_multihop_remains_sequential():
    """
    Verify that multi-hop queries (where Hop 2 depends on Hop 1 findings)
    are strictly prohibited from being parallelized.
    """
    controller = AgentController(gateway=MagicMock())

    # Multi-hop query state
    state = AgentState(
        original_query="Who is the advisor of the author of Paper X?",
        query_analysis=QueryAnalysis(
            intent_type=IntentType.MULTI_HOP,
            requirements=[
                RequirementItem(id="r1", description="Find the author of Paper X"),
                RequirementItem(id="r2", description="Find the advisor of the discovered author"),
            ],
            needs_multiple_sources=True,
        ),
    )
    for r in state.query_analysis.requirements:
        state.requirements[r.id] = r

    # Mock gateway returning planner decision
    mock_resp = MagicMock()
    mock_resp.text = '{"action": "SEARCH_TEXT", "query": "author of Paper X", "target_requirement_ids": ["r1"], "reason_code": "HOP_1"}'
    controller.gateway.generate = MagicMock(return_value=mock_resp)

    decision = controller.plan_next_action(state)

    assert decision.is_parallel is False, "Multi-hop query must NEVER be marked is_parallel=True"
    assert len(decision.subqueries) == 0, "Multi-hop query must NEVER produce parallel subqueries"
    assert decision.action == AgentActionType.SEARCH_TEXT
    assert decision.target_requirement_ids == ["r1"]


# =========================================================================
# 3. MAX_PARALLEL_BRANCHES BOUND IS RESPECTED
# =========================================================================
def test_max_parallel_branches_bound_respected():
    """
    Verify that if 3 independent branches exist and max_parallel_branches=2,
    no more than 2 execute concurrently.
    """
    executor = ParallelBranchExecutor(max_parallel_branches=2)

    active_count = 0
    max_active_seen = 0
    lock = threading.Lock()

    def monitored_search(query: str, top_k: int = 20, filters: Optional[Dict[str, Any]] = None):
        nonlocal active_count, max_active_seen
        with lock:
            active_count += 1
            if active_count > max_active_seen:
                max_active_seen = active_count
        time.sleep(0.10)
        with lock:
            active_count -= 1
        return [_create_mock_evidence(f"doc_{query}", f"Content for {query}")]

    mock_tools = MagicMock(spec=ToolRegistry)
    mock_tools.search_text.side_effect = monitored_search

    branches = [
        SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="q0", target_requirement_ids=["r1"]),
        SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="q1", target_requirement_ids=["r2"]),
        SubqueryBranch(branch_id="b2", action=AgentActionType.SEARCH_TEXT, query="q2", target_requirement_ids=["r3"]),
    ]

    results, trace = executor.execute_parallel_group(branches=branches, tools=mock_tools, deadline_timeout_sec=5.0)

    assert len(results) == 3
    assert all(r.status == "SUCCESS" for r in results)
    assert max_active_seen <= 2, f"Active concurrency exceeded limit! Observed: {max_active_seen}, limit: 2"

    executor.close()


# =========================================================================
# 4. DETERMINISTIC MERGING ACROSS PERMUTED COMPLETION ORDERS
# =========================================================================
def test_deterministic_merging_invariance():
    """
    Verify that different completion timings produce identical merged evidence ordering.
    Branch order in planner must strictly dictate state insertion order, NOT completion time.
    """
    executor = ParallelBranchExecutor(max_parallel_branches=2)

    ev_a = _create_mock_evidence("doc_A", "Model A memory: 16 GB", score=0.95)
    ev_b = _create_mock_evidence("doc_B", "Model B memory: 24 GB", score=0.92)
    ev_shared = _create_mock_evidence("doc_SHARED", "Comparative benchmark overview", score=0.85)

    # Permutation 1: Branch 1 (b1) finishes before Branch 0 (b0)
    mock_tools_1 = MagicMock(spec=ToolRegistry)
    def search_perm_1(query: str, **kwargs):
        if "model_a" in query:
            time.sleep(0.12)  # finishes second
            return [ev_a, ev_shared]
        else:
            time.sleep(0.02)  # finishes first
            return [ev_b, ev_shared]

    mock_tools_1.search_text.side_effect = search_perm_1

    branches = [
        SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="model_a", target_requirement_ids=["r1"]),
        SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="model_b", target_requirement_ids=["r2"]),
    ]

    results_1, _ = executor.execute_parallel_group(branches=branches, tools=mock_tools_1, deadline_timeout_sec=5.0)

    state_1 = AgentState()
    for res in results_1:
        for ev in res.candidates:
            state_1.add_evidence(ev)

    # Permutation 2: Branch 0 (b0) finishes before Branch 1 (b1)
    mock_tools_2 = MagicMock(spec=ToolRegistry)
    def search_perm_2(query: str, **kwargs):
        if "model_a" in query:
            time.sleep(0.02)  # finishes first
            return [ev_a, ev_shared]
        else:
            time.sleep(0.12)  # finishes second
            return [ev_b, ev_shared]

    mock_tools_2.search_text.side_effect = search_perm_2

    results_2, _ = executor.execute_parallel_group(branches=branches, tools=mock_tools_2, deadline_timeout_sec=5.0)

    state_2 = AgentState()
    for res in results_2:
        for ev in res.candidates:
            state_2.add_evidence(ev)

    # Invariant: The candidate order and keys in both states must be identical
    keys_1 = list(state_1.candidate_evidence.keys())
    keys_2 = list(state_2.candidate_evidence.keys())

    assert keys_1 == ["doc_A", "doc_SHARED", "doc_B"]
    assert keys_1 == keys_2, f"State ordering diverged under timing permutation: {keys_1} vs {keys_2}"

    executor.close()


# =========================================================================
# 5. BRANCH FAILURE ISOLATION
# =========================================================================
def test_branch_failure_isolation():
    """
    Verify that if Branch B fails with an unhandled exception,
    Branch A's results are cleanly preserved and merged without corruption.
    """
    executor = ParallelBranchExecutor(max_parallel_branches=2)

    ev_a = _create_mock_evidence("doc_A", "Evidence for A")

    mock_tools = MagicMock(spec=ToolRegistry)
    def search_with_failure(query: str, **kwargs):
        if "branch_a" in query:
            return [ev_a]
        else:
            raise RuntimeError("Downstream search engine connection reset")

    mock_tools.search_text.side_effect = search_with_failure

    branches = [
        SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="branch_a", target_requirement_ids=["r1"]),
        SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="branch_b", target_requirement_ids=["r2"]),
    ]

    results, trace = executor.execute_parallel_group(branches=branches, tools=mock_tools, deadline_timeout_sec=5.0)

    assert len(results) == 2
    assert results[0].status == "SUCCESS"
    assert len(results[0].candidates) == 1
    assert results[0].candidates[0].candidate_id == "doc_A"

    assert results[1].status == "FAILED"
    assert "connection reset" in results[1].error
    assert len(results[1].candidates) == 0

    executor.close()


# =========================================================================
# 6. DEADLINE AND TIMEOUT PROPAGATION
# =========================================================================
def test_deadline_timeout_propagation():
    """
    Verify that branches respect the remaining budget and do not hang
    past the parent deadline.
    """
    executor = ParallelBranchExecutor(max_parallel_branches=2)

    mock_tools = MagicMock(spec=ToolRegistry)
    def very_slow_search(query: str, **kwargs):
        time.sleep(1.0)
        return [_create_mock_evidence("doc_timeout", "text")]

    mock_tools.search_text.side_effect = very_slow_search

    branches = [
        SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="q0", target_requirement_ids=["r1"]),
        SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="q1", target_requirement_ids=["r2"]),
    ]

    t0 = time.time()
    # Provide a strict 0.15s deadline budget
    results, trace = executor.execute_parallel_group(branches=branches, tools=mock_tools, deadline_timeout_sec=0.15)
    elapsed = time.time() - t0

    assert elapsed < 0.35, f"Executor failed to enforce deadline; elapsed: {elapsed:.3f}s"
    assert len(results) == 2
    assert any(r.status == "TIMEOUT" for r in results)

    executor.close()


# =========================================================================
# 7. STATE INTEGRITY AND NO DUPLICATE CITATIONS
# =========================================================================
def test_state_integrity_and_deduplication():
    """
    Verify that merging parallel branches preserves citation integrity,
    merges provenance correctly, and never produces duplicate candidate IDs.
    """
    state = AgentState()
    ev1 = _create_mock_evidence("doc_100", "Text 100", score=0.88)
    ev2 = _create_mock_evidence("doc_100", "Text 100 duplicate hit", score=0.91)
    ev3 = _create_mock_evidence("doc_200", "Text 200", score=0.75)

    assert state.add_evidence(ev1) is True
    assert len(state.candidate_evidence) == 1

    # Adding duplicate candidate ID returns False and merges provenance
    assert state.add_evidence(ev2) is False
    assert len(state.candidate_evidence) == 1
    # Candidate should retain highest reranker score
    assert state.candidate_evidence["doc_100"].reranker_score == 0.91

    assert state.add_evidence(ev3) is True
    assert len(state.candidate_evidence) == 2


# =========================================================================
# 8. FEATURE FLAG PRESERVES SEQUENTIAL PATH
# =========================================================================
def test_feature_flag_preserves_sequential_behavior():
    """
    Verify that when parallel_subqueries_enabled=False:
    The agent executes solely through the sequential path, ignoring is_parallel.
    """
    agent = SearchAgent()
    agent.parallel_subqueries_enabled = False

    # Mock controller to emit a parallel decision
    mock_decision = PlannerDecision(
        action=AgentActionType.SEARCH_TEXT,
        query="sequential fallback query",
        subqueries=[
            SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="branch 0"),
            SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="branch 1"),
        ],
        is_parallel=True,
    )
    agent.controller.plan_next_action = MagicMock(return_value=mock_decision)
    agent.controller.analyze_query = MagicMock(
        return_value=QueryAnalysis(
            intent_type=IntentType.COMPARISON,
            requirements=[RequirementItem(id="r1", description="r1"), RequirementItem(id="r2", description="r2")],
        )
    )
    agent.controller.check_evidence_sufficiency = MagicMock(
        return_value=MagicMock(sufficient=True, requirement_status={"r1": RequirementStatus.SUPPORTED})
    )
    agent.tools.search_text = MagicMock(return_value=[_create_mock_evidence("doc_seq", "Sequential evidence")])
    agent.gateway.generate = MagicMock(
        return_value=MagicMock(text='{"answer": "Sequential answer [c1].", "used_evidence_ids": ["ev_doc_seq"]}')
    )

    # Branch executor execute_parallel_group must NOT be called
    agent.branch_executor.execute_parallel_group = MagicMock()

    resp = agent.run("Compare A and B", custom_deadline_seconds=5.0, max_steps_override=1)

    agent.branch_executor.execute_parallel_group.assert_not_called()
    assert agent.tools.search_text.call_count == 1
    assert resp.metrics.get("parallel_execution_enabled") is False
    assert resp.metrics.get("parallel_group_count") == 0


# =========================================================================
# 9. END-TO-END SEARCH AGENT PARALLEL EXECUTION
# =========================================================================
def test_search_agent_parallel_execution_success():
    """
    Verify that when parallel_subqueries_enabled=True:
    A comparative query dispatches parallel subqueries and successfully answers.
    """
    agent = SearchAgent()
    agent.parallel_subqueries_enabled = True

    ev_a = _create_mock_evidence("doc_A", "Model A uses 16 GB memory.")
    ev_b = _create_mock_evidence("doc_B", "Model B uses 24 GB memory.")

    def mock_search(query: str, **kwargs):
        if "model a" in query.lower():
            return [ev_a]
        elif "model b" in query.lower():
            return [ev_b]
        return [ev_a, ev_b]

    agent.tools.search_text = MagicMock(side_effect=mock_search)
    agent.controller.analyze_query = MagicMock(
        return_value=QueryAnalysis(
            intent_type=IntentType.COMPARISON,
            requirements=[
                RequirementItem(id="r1", description="Find Model A memory"),
                RequirementItem(id="r2", description="Find Model B memory"),
            ],
            needs_multiple_sources=True,
        )
    )
    # This orchestration test is deterministic: keep all model-dependent
    # controller decisions local so the test cannot accidentally call Qwen.
    agent.controller.plan_next_action = MagicMock(
        return_value=PlannerDecision(
            action=AgentActionType.SEARCH_TEXT,
            query="compare model memory",
            subqueries=[
                SubqueryBranch(branch_id="b0", action=AgentActionType.SEARCH_TEXT, query="Model A memory"),
                SubqueryBranch(branch_id="b1", action=AgentActionType.SEARCH_TEXT, query="Model B memory"),
            ],
            is_parallel=True,
        )
    )
    sufficiency_calls = 0

    def local_sufficiency(_state):
        nonlocal sufficiency_calls
        sufficiency_calls += 1
        if sufficiency_calls == 1:
            return MagicMock(sufficient=False, controller_sufficient=False)
        return MagicMock(sufficient=True, controller_sufficient=True)

    agent.controller.check_evidence_sufficiency = MagicMock(side_effect=local_sufficiency)
    agent.gateway.generate = MagicMock(
        return_value=MagicMock(text="The models use 16 GB and 24 GB respectively [c1].")
    )

    resp = agent.run("Compare memory use of Model A and Model B", custom_deadline_seconds=10.0, max_steps_override=2)

    assert resp.status in (AnswerStatus.ANSWERED, AnswerStatus.DEGRADED)
    assert resp.metrics.get("parallel_execution_enabled") is True
    assert resp.metrics.get("parallel_group_count") >= 1
    assert resp.metrics.get("parallel_branch_count") >= 2

    # Verify public trace contains PARALLEL_SEARCH step
    actions = [s.action for s in resp.trace.steps] if resp.trace else []
    assert any("PARALLEL_SEARCH" in a for a in actions), f"Trace did not record parallel search: {actions}"

    agent.close()
