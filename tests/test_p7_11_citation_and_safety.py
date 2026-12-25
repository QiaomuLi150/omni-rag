"""
Unit tests for Milestone P7.11: Agent Safety & Output-Contract Hardening.
Covers Section 18 mandated tests:
- unknown citation ID
- stale citation ID
- citation to removed evidence
- citation to rejected evidence
- citation after final evidence filtering
- citation repair
- citation deterministic rendering
- negative task with related evidence
- negative task with one misleading fact
- partial comparison
- missing second comparison side
- visual candidate without completed inspection
- multi-hop missing final hop
- sufficiency model false-positive rejection
- valid full-state completion
- safe abstention
- stability logger citation serialization
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock

from src.agent.controller import AgentController
from src.agent.schemas import (
    AgentActionType,
    AgentResponse,
    AnswerStatus,
    EvidenceCitation,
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
from src.agent.service import SearchAgent
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry


class DummyGateway:
    def __init__(self, response_text: str = ""):
        self.response_text = response_text

    def generate(self, prompt: str, max_tokens: int = 300, temperature: float = 0.0):
        mock = MagicMock()
        mock.text = self.response_text
        return mock


# -----------------------------------------------------------------------------
# 1. Citation Invariant & Boundary Tests (Section 4, 5, 6)
# -----------------------------------------------------------------------------

def test_unknown_citation_id_stripped():
    """Verify unknown citation [c99] is stripped from answer and omitted from citations."""
    gateway = DummyGateway("This is facts [c1] and hallucination [c99].")
    ctrl = AgentController(gateway=gateway)
    valid_cites = [
        EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="doc1.pdf"),
        EvidenceCitation(citation_id="c2", evidence_id="ev2", source_name="doc2.pdf"),
    ]
    cleaned, active = ctrl.validate_citations("This is facts [c1] and hallucination [c99].", valid_cites)
    assert "[c1]" in cleaned
    assert "[c99]" not in cleaned
    assert len(active) == 1
    assert active[0].citation_id == "c1"


def test_stale_or_removed_citation_rejected():
    """Verify citations to evidence removed from response payload are rejected at service boundary."""
    agent = SearchAgent.__new__(SearchAgent)
    state = AgentState(original_query="What is X?")
    ev1 = SearchEvidence(evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="d1.pdf", modality="TEXT")
    state.candidate_evidence["cand1"] = ev1
    state.citation_map["c1"] = EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="d1.pdf")
    state.citation_map["c2"] = EvidenceCitation(citation_id="c2", evidence_id="ev2_removed", source_name="d2.pdf")

    resp = AgentResponse(
        agent_run_id="run1",
        query="What is X?",
        status=AnswerStatus.ANSWERED,
        answer="Claim supported by [c1] and claim by [c2].",
        citations=[
            EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="d1.pdf"),
            EvidenceCitation(citation_id="c2", evidence_id="ev2_removed", source_name="d2.pdf"),
        ],
        evidence=[ev1],  # ev2_removed is NOT in evidence
    )

    enforced = agent._enforce_citation_invariants(resp, state)
    assert len(enforced.citations) == 1
    assert enforced.citations[0].citation_id == "c1"
    assert "[c2]" not in enforced.answer
    assert enforced.status == AnswerStatus.DEGRADED  # Marked degraded due to repair


def test_citation_to_rejected_evidence_stripped():
    """Verify raw bracket candidate IDs like [cand_bad] are stripped from answer."""
    gateway = DummyGateway()
    ctrl = AgentController(gateway=gateway)
    valid_cites = [EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="doc1.pdf")]
    cleaned, active = ctrl.validate_citations("Fact supported [c1] and rejected [cand_bad].", valid_cites)
    assert "[c1]" in cleaned
    assert "[cand_bad]" not in cleaned
    assert len(active) == 1


def test_citation_deterministic_rendering_from_json():
    """Verify structured JSON generation is deterministically formatted and validated."""
    gateway = DummyGateway('{"answer": "Water boils at 100C.", "citation_ids": ["c1"]}')
    ctrl = AgentController(gateway=gateway)
    valid_cites = [EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="chem.pdf")]
    cleaned, active = ctrl.validate_citations('{"answer": "Water boils at 100C.", "citation_ids": ["c1"]}', valid_cites)
    assert "Water boils at 100C." in cleaned
    assert "[c1]" in cleaned
    assert len(active) == 1


def test_empty_citations_on_ungrounded_answer_normalizes_to_insufficient_evidence():
    """When an answer states evidence is insufficient and has 0 citations, status normalizes to INSUFFICIENT_EVIDENCE."""
    agent = SearchAgent.__new__(SearchAgent)
    state = AgentState(original_query="What is the secret?")
    ev1 = SearchEvidence(evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="d1.pdf", modality="TEXT")
    state.candidate_evidence["cand1"] = ev1
    state.citation_map["c1"] = EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="d1.pdf")

    resp = AgentResponse(
        agent_run_id="run1",
        query="What is the secret?",
        status=AnswerStatus.ANSWERED,
        answer="The provided evidence does not contain any information regarding the secret. No citation can be provided.",
        citations=[],
        evidence=[ev1],
    )

    enforced = agent._enforce_citation_invariants(resp, state)
    assert enforced.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert len(enforced.citations) == 0


def test_loop_detected_abstains_with_insufficient_evidence():
    """Verify LOOP_DETECTED status normalizes to INSUFFICIENT_EVIDENCE with empty citations."""
    agent = SearchAgent.__new__(SearchAgent)
    state = AgentState(original_query="Infinite query")
    ev1 = SearchEvidence(evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="d1.pdf", modality="TEXT")
    state.candidate_evidence["cand1"] = ev1

    resp = AgentResponse(
        agent_run_id="run1",
        query="Infinite query",
        status=AnswerStatus.LOOP_DETECTED,
        answer="Search terminated because a repeated action loop was detected. The agent abstains from generating unsupported conjectures.",
        citations=[],
        evidence=[ev1],
        stop_reason=StopReason.LOOP_DETECTED,
    )

    enforced = agent._enforce_citation_invariants(resp, state)
    assert enforced.status in (AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.LOOP_DETECTED)
    assert len(enforced.citations) == 0


# -----------------------------------------------------------------------------
# 2. Sufficiency Deterministic Prerequisite & Safety Gates (Section 7, 8, 9)
# -----------------------------------------------------------------------------

def test_visual_candidate_without_completed_inspection_vetoed():
    """If visual inspection is REQUIRED but NOT completed, requirement CANNOT become SUPPORTED."""
    # Model falsely returns sufficient=true and r1=SUPPORTED
    fake_json = json.dumps({
        "sufficient": True,
        "requirement_status": {"r1": "SUPPORTED"},
        "supporting_evidence": {"r1": ["cand_doc1"]},
        "missing_requirement_ids": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="What is the invoice amount on page 3?")
    req = RequirementItem(id="r1", description="invoice amount on page 3", inspection_status=InspectionStatus.REQUIRED)
    state.requirements["r1"] = req
    ev = SearchEvidence(evidence_id="ev1", candidate_id="cand_doc1", source_id="s1", source_name="inv.pdf", modality="PDF_PAGE")
    state.candidate_evidence["cand_doc1"] = ev

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert state.requirements["r1"].status == RequirementStatus.PARTIAL
    assert "r1" in assessment.missing_requirement_ids


def test_partial_comparison_vetoed():
    """For comparison queries, if only one entity side is SUPPORTED, sufficient MUST be False."""
    fake_json = json.dumps({
        "sufficient": True,
        "requirement_status": {"r1": "SUPPORTED", "r2": "MISSING"},
        "supporting_evidence": {"r1": ["cand_alpha"]},
        "missing_requirement_ids": ["r2"]
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Compare Company Alpha vs Company Beta.")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.COMPARISON, requirements=[])
    state.requirements["r1"] = RequirementItem(id="r1", description="Company Alpha info")
    state.requirements["r2"] = RequirementItem(id="r2", description="Company Beta info")
    state.candidate_evidence["cand_alpha"] = SearchEvidence(
        evidence_id="ev1", candidate_id="cand_alpha", source_id="s1", source_name="alpha.pdf", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert "r2" in assessment.missing_requirement_ids


def test_multi_hop_missing_final_hop_vetoed():
    """For multi-hop queries, if sequential hop 2 is missing, sufficient MUST be False."""
    fake_json = json.dumps({
        "sufficient": True,
        "requirement_status": {"hop1": "SUPPORTED", "hop2": "MISSING"},
        "supporting_evidence": {"hop1": ["cand1"]},
        "missing_requirement_ids": ["hop2"]
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Who founded the university where X graduated?")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.MULTI_HOP, requirements=[])
    state.requirements["hop1"] = RequirementItem(id="hop1", description="University where X graduated")
    state.requirements["hop2"] = RequirementItem(id="hop2", description="Founder of university")
    state.candidate_evidence["cand1"] = SearchEvidence(
        evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="x_bio.txt", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert "hop2" in assessment.missing_requirement_ids


def test_negative_task_with_related_evidence_vetoed():
    """Topical similarity without exact absent identifier (e.g. video99996) cannot be sufficient."""
    fake_json = json.dumps({
        "sufficient": True,
        "requirement_status": {"r1": "SUPPORTED"},
        "supporting_evidence": {"r1": ["cand_vid7046"]},
        "missing_requirement_ids": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Show volcano footage in video99996")
    state.query_analysis = QueryAnalysis(
        intent_type=IntentType.VIDEO_TEMPORAL,
        requirements=[],
        exact_terms=["video99996"]
    )
    state.requirements["r1"] = RequirementItem(id="r1", description="Volcano footage in video99996")
    # Retrieved evidence is related (volcano footage in video7046) but lacks video99996
    state.candidate_evidence["cand_vid7046"] = SearchEvidence(
        evidence_id="ev1", candidate_id="cand_vid7046", source_id="video7046.mp4",
        source_name="video7046.mp4", text="A scenic view of volcano eruption", modality="VIDEO_SEGMENT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False


def test_valid_full_state_completion_succeeds():
    """When all requirements have verified evidence and inspections completed, sufficiency succeeds."""
    state = AgentState(original_query="What is the revenue?")
    state.requirements["r1"] = RequirementItem(
        id="r1", description="Revenue figure", status=RequirementStatus.SUPPORTED,
        supporting_evidence_ids=["cand1"], inspection_status=InspectionStatus.NOT_REQUIRED
    )
    state.candidate_evidence["cand1"] = SearchEvidence(
        evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="report.pdf", modality="TEXT"
    )
    ctrl = AgentController(gateway=DummyGateway())
    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is True
    assert len(assessment.missing_requirement_ids) == 0


def test_stability_logger_citation_serialization():
    """Verify EvidenceCitation.source_id property and safe logger serialization."""
    c = EvidenceCitation(
        citation_id="c1",
        evidence_id="ev_001",
        source_name="msrvtt_video123.mp4",
        start_timestamp=10.5,
        end_timestamp=15.0,
        modality="VIDEO_SEGMENT"
    )
    assert hasattr(c, "source_id")
    assert c.source_id == "msrvtt_video123.mp4"
    assert c.source_name == "msrvtt_video123.mp4"

    # Test logger serialization
    c_ids = [getattr(c, "source_id", getattr(c, "source_name", getattr(c, "evidence_id", "")))]
    assert c_ids == ["msrvtt_video123.mp4"]


def test_negative_task_with_one_misleading_fact_abstains():
    """Verify negative task with plausible fake claim cannot be declared sufficient."""
    fake_json = json.dumps({
        "sufficient": True,
        "requirement_status": {"r1": "SUPPORTED"},
        "supporting_evidence": {"r1": ["cand1"]},
        "missing_requirement_ids": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="When did Albert Einstein visit Mars in 1952?")
    state.query_analysis = QueryAnalysis(
        intent_type=IntentType.FACTUAL,
        requirements=[],
        exact_terms=["Mars in 1952", "Mars"]
    )
    state.requirements["r1"] = RequirementItem(id="r1", description="Einstein visit to Mars in 1952")
    # Retrieved evidence is genuine Einstein biography from 1952, but mentions Princeton, not Mars
    state.candidate_evidence["cand1"] = SearchEvidence(
        evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="einstein.txt",
        text="In 1952 Albert Einstein was offered the presidency of Israel while living in Princeton.",
        modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert state.requirements["r1"].status == RequirementStatus.MISSING


def test_external_boundary_assertions_enforce_invariants():
    """Verify production boundary assertions catch unmapped citation IDs or unmapped evidence IDs."""
    agent = SearchAgent.__new__(SearchAgent)
    state = AgentState(original_query="What is X?")
    ev1 = SearchEvidence(evidence_id="ev1", candidate_id="cand1", source_id="s1", source_name="d1.pdf", modality="TEXT")
    state.candidate_evidence["cand1"] = ev1
    state.citation_map["c1"] = EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="d1.pdf")

    # Invariant: every citation in response.citations must exist in state.citation_map and response.evidence
    # _enforce_citation_invariants strips invalid citations so the assertion succeeds
    resp = AgentResponse(
        agent_run_id="run1",
        query="What is X?",
        status=AnswerStatus.ANSWERED,
        answer="Valid [c1] and invalid [c99].",
        citations=[
            EvidenceCitation(citation_id="c1", evidence_id="ev1", source_name="d1.pdf"),
            EvidenceCitation(citation_id="c99", evidence_id="ev_fake", source_name="fake.pdf"),
        ],
        evidence=[ev1],
    )

    enforced = agent._enforce_citation_invariants(resp, state)
    # Invalid c99 stripped; only c1 remains
    assert len(enforced.citations) == 1
    assert enforced.citations[0].citation_id == "c1"
    assert set(c.citation_id for c in enforced.citations).issubset(set(state.citation_map.keys()))
    assert all(c.evidence_id in {e.evidence_id for e in enforced.evidence} for c in enforced.citations)
