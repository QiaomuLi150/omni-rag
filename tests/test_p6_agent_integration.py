"""
Integration tests for Milestone P6 Bounded Multimodal Search Agent.
Tests live integration of ModelGateway, ToolRegistry, SearchAgent, and frozen retrieval/reranking layers.
Requires live services: Qdrant (6333), Embedding (8001), Reranker (8002), Generation (8003).
"""

import pytest
import time
from src.gateway import ModelGateway
from src.agent.tools import ToolRegistry, ToolExecutionError
from src.agent.service import SearchAgent
from src.agent.schemas import (
    AgentActionType,
    AnswerStatus,
    PlannerDecision,
    StopReason,
)
from src.agent.state import AgentState


# Every test in this module constructs a real ModelGateway and contacts the
# shared Qdrant/model-service stack.  Keep it out of the default CPU suite.
pytestmark = pytest.mark.serving


@pytest.fixture(scope="module")
def gateway():
    return ModelGateway(
        embedding_url="http://127.0.0.1:8001",
        reranker_url="http://127.0.0.1:8002",
        generation_url="http://127.0.0.1:8003",
        timeout_sec=25.0,
    )


@pytest.fixture(scope="module")
def tools(gateway):
    return ToolRegistry(gateway=gateway)


@pytest.fixture(scope="module")
def agent(gateway, tools):
    return SearchAgent(gateway=gateway, tool_registry=tools)


# =============================================================================
# 1. LIVE RETRIEVAL TOOLS INTEGRATION
# =============================================================================

def test_tool_search_text_live(tools):
    results = tools.search_text(query="Foods for Glaucoma", top_k=5)
    assert len(results) > 0
    top = results[0]
    assert top.text is not None and len(top.text) > 20
    assert top.reranker_score is not None
    assert top.modality == "TEXT"
    assert top.source_name is not None


def test_tool_search_lexical_live(tools):
    # Search for an exact NFCorpus document ID
    results = tools.search_lexical(query="MED-3380", top_k=5)
    assert len(results) > 0
    # Top result should match the exact ID or contain it
    found_ids = [r.candidate_id for r in results]
    assert "MED-3380" in found_ids


def test_tool_search_multimodal_live(tools):
    results = tools.search_multimodal(query="architecture report system overview", top_k=5)
    assert len(results) > 0
    top = results[0]
    assert top.modality in ["PDF_PAGE", "IMAGE", "TEXT_CHUNK", "VIDEO_SEGMENT"]
    if top.modality == "PDF_PAGE":
        assert top.page_number is not None


def test_tool_search_video_live(tools):
    results = tools.search_video(query="screen recording", top_k=5)
    assert len(results) > 0
    top = results[0]
    assert top.modality == "VIDEO_SEGMENT"
    assert top.start_timestamp is not None
    assert top.end_timestamp is not None
    assert top.end_timestamp >= top.start_timestamp


# =============================================================================
# 2. LIVE INSPECTION TOOLS INTEGRATION
# =============================================================================

def test_tool_inspect_page_live(tools):
    state = AgentState(original_query="inspect page test")
    # First retrieve candidates
    cands = tools.search_multimodal(query="Evaluation and Quality Benchmarks", top_k=5)
    page_cands = [c for c in cands if c.modality == "PDF_PAGE" and c.image_path]
    if not page_cands:
        pytest.skip("No PDF_PAGE with rendered image available in collection")

    target = page_cands[0]
    state.add_evidence(target)
    
    # Inspect candidate
    obs = tools.inspect_page(
        state=state,
        candidate_id=target.candidate_id,
        question="What benchmark or topic is discussed on this page?",
    )
    assert obs.candidate_id == target.candidate_id
    assert obs.observation is not None and len(obs.observation) > 10


# =============================================================================
# 3. LIVE END-TO-END SEARCH AGENT EXECUTION
# =============================================================================

def test_agent_run_text_factual(agent):
    response = agent.run(query="Food Dyes and ADHD", max_steps_override=4)
    assert response.status in [AnswerStatus.ANSWERED, AnswerStatus.PARTIAL]
    assert response.stop_reason in [StopReason.EVIDENCE_SUFFICIENT, StopReason.MAX_STEPS_REACHED]
    assert response.answer is not None and len(response.answer) > 50
    # Must contain citations
    assert len(response.citations) > 0
    # Must have public trace
    assert len(response.trace.steps) >= 1
    # Verify no ungrounded citations escaped
    cited_ids = {c.citation_id for c in response.citations}
    for cid in cited_ids:
        assert f"[{cid}]" in response.answer or cid in response.answer


def test_agent_run_abstention_on_unsupported_query(agent):
    # Deliberately unsupported query with non-existent knowledge
    unsupported_query = "What is the secret recipe for Xylophonic Antimatter Cookies invented in 2099?"
    response = agent.run(query=unsupported_query, max_steps_override=2)
    # The agent must NOT hallucinate an answer; it must indicate insufficient evidence or abstain
    assert response.status in [AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.PARTIAL, AnswerStatus.LOOP_DETECTED]
    assert response.stop_reason in [StopReason.MAX_STEPS_REACHED, StopReason.LOOP_DETECTED, StopReason.ABSTENTION_REQUESTED]


# =============================================================================
# 4. DETERMINISTIC LOOP DETECTION IN CONTROLLER
# =============================================================================

def test_agent_loop_detection_behavior(gateway, tools):
    """
    Test controller loop detection safety by forcing a mock planner that repeats actions.
    """
    class MockLoopPlanner:
        def analyze_query(self, query, filters=None):
            from src.agent.schemas import QueryAnalysis, IntentType, RequirementItem
            return QueryAnalysis(
                intent_type=IntentType.FACTUAL,
                requirements=[RequirementItem(id="r1", description="repeated requirement")],
            )

        def check_evidence_sufficiency(self, state):
            from src.agent.schemas import SufficiencyAssessment, RequirementStatus
            return SufficiencyAssessment(sufficient=False, requirement_status={"r1": RequirementStatus.MISSING})

        def plan_next_action(self, state):
            # Intentionally return identical action every time
            return PlannerDecision(
                action=AgentActionType.SEARCH_TEXT,
                query="identical loop query",
                reason_code="STUCK_IN_LOOP",
            )

        def generate_grounded_answer(self, state, max_tokens=512):
            return "Loop answer", []

    loop_agent = SearchAgent(gateway=gateway, tool_registry=tools, controller=MockLoopPlanner())
    res = loop_agent.run(query="Trigger loop detection test", max_steps_override=5)
    
    assert res.status == AnswerStatus.LOOP_DETECTED
    assert res.stop_reason == StopReason.LOOP_DETECTED
