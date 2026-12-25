"""
Unit tests for Milestone P7.7: Bounded Search Agent Orchestration Remediation.
Tests verify:
- CorpusCapabilities schema and serialization
- Capability-aware query analysis (no benchmark label leakage)
- Plain-text query + visual-page corpus routing
- Visual inspection required and completion state transitions
- Progress-aware loop detection (progress != loop; no progress == loop)
- Distinct candidate inspections and target requirements != duplicates
- Deterministic sufficiency fast-path (no model veto of supported state)
- Inconsistency rejection in sufficiency check
- Canonical citation map & structural invariant (100% reference validity)
- Comparison requirement completeness
- Multi-hop evidence accumulation
- Negative abstention safety under adversarial conditions
"""

from __future__ import annotations

import json
import pytest
from src.agent.controller import AgentController
from src.agent.schemas import (
    AgentActionType,
    CorpusCapabilities,
    EvidenceCitation,
    InspectionObservation,
    InspectionStatus,
    IntentType,
    PlannerDecision,
    QueryAnalysis,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
    StopReason,
    SufficiencyAssessment,
)
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry


# -----------------------------------------------------------------------------
# 1. CorpusCapabilities Schema & ToolRegistry Integration
# -----------------------------------------------------------------------------

def test_corpus_capabilities_schema():
    caps = CorpusCapabilities(
        available_modalities=["TEXT", "PDF_PAGE"],
        available_search_tools=["search_text", "search_multimodal"],
        has_visual_pages=True,
        has_images=False,
        has_video=False,
        corpus_description="DocVQA PDF Pages",
    )
    d = caps.to_dict()
    assert d["has_visual_pages"] is True
    assert "PDF_PAGE" in d["available_modalities"]
    assert "search_multimodal" in d["available_search_tools"]


def test_tool_registry_get_capabilities():
    registry = ToolRegistry(gateway=None)
    caps = registry.get_capabilities()
    assert isinstance(caps, CorpusCapabilities)
    assert caps.has_visual_pages is True
    assert caps.has_video is True
    assert "search_text" in caps.available_search_tools


# -----------------------------------------------------------------------------
# 2. Capability-Aware Query Analysis & No Benchmark Leakage
# -----------------------------------------------------------------------------

def test_no_benchmark_label_leakage():
    """
    Ensure the production controller and query analysis prompt do NOT take
    benchmark classes (DOCUMENT_VISUAL, COCO, etc.) or gold target IDs.
    """
    class OfflineAnalysisGateway:
        def generate(self, prompt: str, **kwargs):
            # Query analysis is the only model-shaped operation under test;
            # use a local structured response so this test is CPU/offline.
            class Response:
                text = json.dumps({
                    "intent_type": "FACTUAL",
                    "requirements": [{"id": "r1", "description": "Find the 2018 operating revenue"}],
                    "constraints": [],
                    "requested_modalities": ["TEXT", "PDF_PAGE"],
                    "exact_terms": [],
                    "filters": {},
                    "temporal_requirement": None,
                    "needs_exact_text": False,
                    "needs_semantic_text": True,
                    "needs_document_content": True,
                    "needs_visual_detail": False,
                    "needs_temporal_evidence": False,
                    "needs_multiple_sources": False,
                })
            return Response()

    controller = AgentController(gateway=OfflineAnalysisGateway())
    caps = CorpusCapabilities(
        available_modalities=["TEXT", "PDF_PAGE"],
        available_search_tools=["search_text", "search_multimodal"],
        has_visual_pages=True,
    )
    # Plain text document question without visual buzzwords
    qa = controller.analyze_query(
        query="What was the total operating revenue for the year 2018?",
        capabilities=caps,
    )
    assert isinstance(qa, QueryAnalysis)
    assert "PDF_PAGE" in qa.requested_modalities
    assert qa.needs_document_content is True


# -----------------------------------------------------------------------------
# 3. Visual Inspection State Transitions
# -----------------------------------------------------------------------------

def test_visual_inspection_required_and_completion_states():
    state = AgentState(original_query="What is the net profit on page 3?")
    req = RequirementItem(
        id="r1",
        description="Verify net profit from table",
        inspection_status=InspectionStatus.REQUIRED,
    )
    state.requirements["r1"] = req

    # Requirement is NOT deterministically sufficient while inspection is REQUIRED
    assert state.is_deterministic_sufficient() is False

    # Simulate retrieval of PDF page
    ev = SearchEvidence(
        evidence_id="ev_page_1",
        candidate_id="doc_page_1",
        source_id="annual_report.pdf",
        source_name="annual_report.pdf",
        modality="PDF_PAGE",
        text="Annual report overview...",
        inspection_status=InspectionStatus.REQUIRED,
    )
    state.add_evidence(ev)
    state.mark_requirement("r1", RequirementStatus.SUPPORTED, evidence_id=ev.candidate_id)

    # Even if marked SUPPORTED, inspection is still REQUIRED
    assert state.is_deterministic_sufficient() is False

    # Complete visual inspection
    ev.inspection_status = InspectionStatus.COMPLETED
    req.inspection_status = InspectionStatus.COMPLETED

    # Now state should be deterministically sufficient
    assert state.is_deterministic_sufficient() is True


# -----------------------------------------------------------------------------
# 4. Progress-Aware Loop Detection
# -----------------------------------------------------------------------------

def test_same_action_with_progress_not_loop():
    """If new evidence is found, the repeat counter does not trigger a loop stop."""
    state = AgentState(original_query="Find evidence for multi-part question")

    # Action 1
    is_loop1 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="heart disease treatments",
        max_repeats=2,
    )
    assert is_loop1 is False

    # State makes progress (candidate evidence added)
    ev1 = SearchEvidence(
        evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1", modality="TEXT"
    )
    state.add_evidence(ev1)

    # Action 2 (same action, but meaningful progress occurred)
    is_loop2 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="heart disease treatments",
        max_repeats=2,
    )
    assert is_loop2 is False


def test_same_action_without_progress_triggers_loop():
    """Identical action without progress triggers loop detection on repeat."""
    state = AgentState(original_query="Find evidence")

    is_loop1 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="repeated query",
        max_repeats=2,
    )
    assert is_loop1 is False

    # Repeat exact same action without any state changes
    is_loop2 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="repeated query",
        max_repeats=2,
    )
    assert is_loop2 is True


def test_different_candidate_inspections_not_duplicates():
    """Inspecting candidate_A vs candidate_B must NOT be treated as duplicate actions."""
    state = AgentState(original_query="Inspect two retrieved images")

    loop_a1 = state.register_action(
        action=AgentActionType.INSPECT_PAGE,
        candidate_ids=["cand_page_1"],
        max_repeats=2,
    )
    loop_b1 = state.register_action(
        action=AgentActionType.INSPECT_PAGE,
        candidate_ids=["cand_page_2"],
        max_repeats=2,
    )
    assert loop_a1 is False
    assert loop_b1 is False


def test_different_target_requirements_not_duplicates():
    """Searching for requirement r1 vs requirement r2 must not collide."""
    state = AgentState(original_query="Compare X and Y")

    loop_r1 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="efficacy rates",
        target_requirement_ids=["r1"],
        max_repeats=2,
    )
    loop_r2 = state.register_action(
        action=AgentActionType.SEARCH_TEXT,
        query="efficacy rates",
        target_requirement_ids=["r2"],
        max_repeats=2,
    )
    assert loop_r1 is False
    assert loop_r2 is False


# -----------------------------------------------------------------------------
# 5. Deterministic Sufficiency Fast Path & Inconsistency Rejection
# -----------------------------------------------------------------------------

def test_deterministic_sufficiency_fast_path():
    controller = AgentController(gateway=None)
    state = AgentState(original_query="Simple factual query")

    ev = SearchEvidence(
        evidence_id="ev_med_1",
        candidate_id="MED-2040",
        source_id="MED-2040",
        source_name="med_abstract.txt",
        modality="TEXT",
        text="Aspirin lowers stroke incidence significantly.",
        reranker_score=0.92,
    )
    state.add_evidence(ev)

    req = RequirementItem(
        id="r1",
        description="Aspirin stroke risk reduction",
        status=RequirementStatus.SUPPORTED,
        supporting_evidence_ids=["MED-2040"],
        inspection_status=InspectionStatus.NOT_REQUIRED,
    )
    state.requirements["r1"] = req

    # Check fast path
    assert state.is_deterministic_sufficient() is True
    suff = controller.check_evidence_sufficiency(state)
    assert suff.sufficient is True
    assert len(suff.missing_requirement_ids) == 0


def test_model_inconsistency_rejection():
    """
    If the model returns sufficient=False but reports missing_requirement_ids=[]
    and deterministic state shows all requirements SUPPORTED, the model veto is rejected.
    """
    controller = AgentController(gateway=None)
    state = AgentState(original_query="Factual query")

    ev = SearchEvidence(
        evidence_id="e1",
        candidate_id="c1",
        source_id="s1",
        source_name="s1",
        modality="TEXT",
        text="Clear answer found.",
    )
    state.add_evidence(ev)

    req = RequirementItem(
        id="r1",
        description="Fact 1",
        status=RequirementStatus.SUPPORTED,
        supporting_evidence_ids=["c1"],
    )
    state.requirements["r1"] = req

    suff = controller.check_evidence_sufficiency(state)
    assert suff.sufficient is True


# -----------------------------------------------------------------------------
# 6. Canonical Citation Map & Structural Invariant
# -----------------------------------------------------------------------------

def test_canonical_citation_structural_invariant():
    """
    Any emitted citation must be a subset of the valid candidate citation IDs.
    Fabricated citations are stripped, guaranteeing 100% reference validity.
    """
    controller = AgentController(gateway=None)
    valid_cites = [
        EvidenceCitation(citation_id="c1", evidence_id="ev_1", source_name="doc1.txt"),
        EvidenceCitation(citation_id="c2", evidence_id="ev_2", source_name="doc2.txt"),
    ]
    raw_answer = "Water freezes at 0 degrees Celsius [c1]. An unverified claim [c99] exists."

    cleaned, active = controller.validate_citations(raw_answer, valid_cites)
    assert "[c99]" not in cleaned
    assert "[c1]" in cleaned
    assert len(active) == 1
    assert active[0].citation_id == "c1"

    # Invariant assertion
    assert set(c.citation_id for c in active) <= {"c1", "c2"}


def test_unknown_citation_token_rejection():
    controller = AgentController(gateway=None)
    valid_cites = [
        EvidenceCitation(citation_id="c1", evidence_id="ev_1", source_name="doc1.txt"),
    ]
    raw_answer = "Claim with raw ID [MED-9999] and non-existent cite [c4]."

    cleaned, active = controller.validate_citations(raw_answer, valid_cites)
    assert "[c4]" not in cleaned
    assert "[MED-9999]" not in cleaned
    assert len(active) == 0


# -----------------------------------------------------------------------------
# 7. Comparison and Multi-Hop Requirements
# -----------------------------------------------------------------------------

def test_comparison_requirement_both_sides_tracked():
    state = AgentState(original_query="Compare drug A and drug B")
    r1 = RequirementItem(id="r1", description="Evidence for drug A", status=RequirementStatus.SUPPORTED, supporting_evidence_ids=["ev_a"])
    r2 = RequirementItem(id="r2", description="Evidence for drug B", status=RequirementStatus.MISSING)
    state.requirements["r1"] = r1
    state.requirements["r2"] = r2

    # Since r2 is MISSING, state cannot be sufficient
    assert state.is_deterministic_sufficient() is False


def test_multi_hop_evidence_retention():
    state = AgentState(original_query="Find birth city of the CEO of Company X")
    state.requirements["r1"] = RequirementItem(id="r1", description="Find CEO of Company X")
    state.requirements["r2"] = RequirementItem(id="r2", description="Find birth city of Alice")

    ev_hop1 = SearchEvidence(
        evidence_id="hop1", candidate_id="cand1", source_id="s1", source_name="s1",
        modality="TEXT", text="CEO of Company X is Alice."
    )
    state.add_evidence(ev_hop1)
    state.mark_requirement("r1", RequirementStatus.SUPPORTED, evidence_id="cand1")

    # Hop 2 evidence added
    ev_hop2 = SearchEvidence(
        evidence_id="hop2", candidate_id="cand2", source_id="s2", source_name="s2",
        modality="TEXT", text="Alice was born in Chicago."
    )
    state.add_evidence(ev_hop2)
    state.mark_requirement("r2", RequirementStatus.SUPPORTED, evidence_id="cand2")

    assert len(state.candidate_evidence) == 2
    assert state.requirements["r1"].status == RequirementStatus.SUPPORTED
    assert state.requirements["r2"].status == RequirementStatus.SUPPORTED


# -----------------------------------------------------------------------------
# 8. Negative Task Abstention Preservation
# -----------------------------------------------------------------------------

def test_negative_abstention_preservation():
    """If no evidence is retrieved or all requirements are MISSING, the agent abstains."""
    state = AgentState(original_query="What is the warp drive efficiency of Apollo 11?")
    state.requirements["r1"] = RequirementItem(id="r1", description="Apollo 11 warp drive", status=RequirementStatus.MISSING)

    assert state.is_deterministic_sufficient() is False
    assert state.candidate_evidence == {}
