import json
import pytest
from src.agent.controller import AgentController
from src.agent.schemas import (
    AgentActionType,
    AgentOutcome,
    AgentResponse,
    AnswerStatus,
    EvidenceCitation,
    FailureType,
    InspectionStatus,
    IntentType,
    QueryAnalysis,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
    StopReason,
)
from src.agent.service import SearchAgent
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry


class DummyGateway:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.model_name = "test-dummy-qwen"

    def generate(self, prompt: str, **kwargs):
        class DummyRes:
            def __init__(self, text):
                self.text = text
        return DummyRes(self.response_text)


def test_p7_12_supported_positive():
    """Requirement is SUPPORTED when evidence directly answers the query with valid evidence IDs."""
    fake_json = json.dumps({
        "verifications": [
            {
                "requirement_id": "r1",
                "supported": True,
                "evidence_ids": ["c1"],
                "contradiction": False,
                "support_summary": "DASH diet significantly lowers blood pressure in stage 1 hypertension."
            }
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="What dietary approach lowers hypertension?")
    state.requirements["r1"] = RequirementItem(id="r1", description="Dietary approach to hypertension")
    state.candidate_evidence["c1"] = SearchEvidence(
        evidence_id="e1", candidate_id="c1", source_id="s1", source_name="dash.txt",
        text="DASH diet significantly lowers blood pressure in stage 1 hypertension.", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is True
    assert assessment.controller_sufficient is True
    assert assessment.failure_type == FailureType.NONE
    assert state.requirements["r1"].status == RequirementStatus.SUPPORTED
    assert state.requirements["r1"].support_status == "SUPPORTED"


def test_p7_12_partial_positive():
    """State is PARTIAL when only one of multiple requirements has supporting evidence."""
    fake_json = json.dumps({
        "verifications": [
            {
                "requirement_id": "r1",
                "supported": True,
                "evidence_ids": ["c1"],
                "contradiction": False,
                "support_summary": "DASH lowers BP."
            },
            {
                "requirement_id": "r2",
                "supported": False,
                "evidence_ids": [],
                "contradiction": False,
                "support_summary": "No mention of sodium limit."
            }
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="DASH diet and sodium limit")
    state.requirements["r1"] = RequirementItem(id="r1", description="DASH diet")
    state.requirements["r2"] = RequirementItem(id="r2", description="Sodium limit")
    state.candidate_evidence["c1"] = SearchEvidence(
        evidence_id="e1", candidate_id="c1", source_id="s1", source_name="dash.txt",
        text="DASH lowers BP.", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False
    assert assessment.failure_type == FailureType.PARTIAL_RETRIEVAL_EVIDENCE


def test_p7_12_unsupported_negative():
    """Negative task with nonexistent entity is UNSUPPORTED and classified as EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT."""
    fake_json = json.dumps({
        "verifications": [
            {
                "requirement_id": "r1",
                "supported": False,
                "evidence_ids": [],
                "contradiction": False,
                "support_summary": "No mention of flying submarine."
            }
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Horsepower of flying submarine in video99991")
    state.requirements["r1"] = RequirementItem(id="r1", description="flying submarine")
    state.candidate_evidence["c1"] = SearchEvidence(
        evidence_id="e1", candidate_id="c1", source_id="s1", source_name="normal_sub.txt",
        text="Diesel submarines have 2000 horsepower.", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False
    assert assessment.failure_type == FailureType.EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT


def test_p7_12_semantically_close_negative():
    """Topically related candidate does not satisfy requirement if specific anchor is missing."""
    fake_json = json.dumps({
        "verifications": [
            {
                "requirement_id": "r1",
                "supported": True,  # Model mistakenly claimed support
                "evidence_ids": ["c1"],
                "contradiction": False,
                "support_summary": "Mentions Einstein in 1952"
            }
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Did Albert Einstein visit Mars in 1952?")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.FACTUAL, requirements=[], exact_terms=["Mars in 1952", "Mars"])
    state.requirements["r1"] = RequirementItem(id="r1", description="Einstein Mars visit 1952")
    state.candidate_evidence["c1"] = SearchEvidence(
        evidence_id="e1", candidate_id="c1", source_id="s1", source_name="bio.txt",
        text="In 1952 Albert Einstein lived in Princeton.", modality="TEXT"
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False


def test_p7_12_comparison_both_sides_supported():
    """Comparison is sufficient when both sides are supported."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["c1"], "contradiction": False, "support_summary": "MED-21 DASH"},
            {"requirement_id": "r2", "supported": True, "evidence_ids": ["c2"], "contradiction": False, "support_summary": "MED-22 Exercise"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Compare MED-21 with MED-22")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.COMPARISON, requirements=[])
    state.requirements["r1"] = RequirementItem(id="r1", description="MED-21")
    state.requirements["r2"] = RequirementItem(id="r2", description="MED-22")
    state.candidate_evidence["c1"] = SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="MED-21", source_name="MED-21", text="MED-21 DASH", modality="TEXT")
    state.candidate_evidence["c2"] = SearchEvidence(evidence_id="e2", candidate_id="c2", source_id="MED-22", source_name="MED-22", text="MED-22 Exercise", modality="TEXT")

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is True
    assert assessment.controller_sufficient is True


def test_p7_12_comparison_one_side_absent():
    """Comparison cannot be sufficient if one side lacks supported evidence."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["c1"], "contradiction": False, "support_summary": "MED-21 DASH"},
            {"requirement_id": "r2", "supported": False, "evidence_ids": [], "contradiction": False, "support_summary": "MED-99 not found"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Compare MED-21 with nonexistent MED-99")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.COMPARISON, requirements=[])
    state.requirements["r1"] = RequirementItem(id="r1", description="MED-21")
    state.requirements["r2"] = RequirementItem(id="r2", description="MED-99")
    state.candidate_evidence["c1"] = SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="MED-21", source_name="MED-21", text="MED-21 DASH", modality="TEXT")

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False


def test_p7_12_visual_inspection_completed():
    """Visual requirement becomes supported after inspection is completed."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["doc_p1"], "contradiction": False, "support_summary": "Vote count is 42."}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Vote count on page 1 of doc")
    state.requirements["r1"] = RequirementItem(
        id="r1", description="Vote count on page 1",
        inspection_status=InspectionStatus.COMPLETED, inspection_required=True, inspection_completed=True
    )
    state.candidate_evidence["doc_p1"] = SearchEvidence(
        evidence_id="e1", candidate_id="doc_p1", source_id="doc1", source_name="doc1",
        text="Vote count is 42.", modality="PDF_PAGE", inspection_status=InspectionStatus.COMPLETED
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is True
    assert assessment.controller_sufficient is True


def test_p7_12_visual_inspection_missing():
    """Visual candidate without completed inspection cannot satisfy requirement."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["doc_p1"], "contradiction": False, "support_summary": "Uninspected"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="Vote count on page 1")
    state.requirements["r1"] = RequirementItem(
        id="r1", description="Vote count on page 1",
        inspection_status=InspectionStatus.REQUIRED, inspection_required=True, inspection_completed=False
    )
    state.candidate_evidence["doc_p1"] = SearchEvidence(
        evidence_id="e1", candidate_id="doc_p1", source_id="doc1", source_name="doc1",
        text="Scanned image without OCR text.", modality="PDF_PAGE", inspection_status=InspectionStatus.REQUIRED
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False


def test_p7_12_multi_hop_all_hops_present():
    """Multi-hop query is sufficient when all hops are supported."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["c1"], "contradiction": False, "support_summary": "Hop 1"},
            {"requirement_id": "r2", "supported": True, "evidence_ids": ["c2"], "contradiction": False, "support_summary": "Hop 2"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="How does A lead to B and then C?")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.MULTI_HOP, requirements=[])
    state.requirements["r1"] = RequirementItem(id="r1", description="Hop 1: A to B")
    state.requirements["r2"] = RequirementItem(id="r2", description="Hop 2: B to C")
    state.candidate_evidence["c1"] = SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1", text="A causes B", modality="TEXT")
    state.candidate_evidence["c2"] = SearchEvidence(evidence_id="e2", candidate_id="c2", source_id="s2", source_name="s2", text="B causes C", modality="TEXT")

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is True
    assert assessment.controller_sufficient is True


def test_p7_12_multi_hop_final_hop_missing():
    """Multi-hop query is insufficient if the final hop is unsupported."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["c1"], "contradiction": False, "support_summary": "Hop 1"},
            {"requirement_id": "r2", "supported": False, "evidence_ids": [], "contradiction": False, "support_summary": "Hop 2 missing"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="How does A lead to B and then C?")
    state.query_analysis = QueryAnalysis(intent_type=IntentType.MULTI_HOP, requirements=[])
    state.requirements["r1"] = RequirementItem(id="r1", description="Hop 1: A to B")
    state.requirements["r2"] = RequirementItem(id="r2", description="Hop 2: B to C")
    state.candidate_evidence["c1"] = SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1", text="A causes B", modality="TEXT")

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False


def test_p7_12_llm_verifier_says_supported_but_evidence_ids_absent():
    """Deterministic grounding gate overrides LLM if model says supported but provides empty evidence IDs."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": [], "contradiction": False, "support_summary": "I remember this from training data"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="What is the capital of Atlantis?")
    state.requirements["r1"] = RequirementItem(id="r1", description="Capital of Atlantis")
    state.candidate_evidence["c1"] = SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1", text="Mythical legends of ocean.", modality="TEXT")

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False
    assert state.requirements["r1"].status != RequirementStatus.SUPPORTED


def test_p7_12_llm_verifier_says_supported_but_inspection_incomplete():
    """Deterministic visual gate overrides LLM if visual candidate has not completed inspection."""
    fake_json = json.dumps({
        "verifications": [
            {"requirement_id": "r1", "supported": True, "evidence_ids": ["img1"], "contradiction": False, "support_summary": "Looks like an airplane"}
        ],
        "contradictions": []
    })
    ctrl = AgentController(gateway=DummyGateway(fake_json))
    state = AgentState(original_query="What is in the image?")
    state.requirements["r1"] = RequirementItem(id="r1", description="Object in image", inspection_status=InspectionStatus.REQUIRED, inspection_required=True)
    state.candidate_evidence["img1"] = SearchEvidence(
        evidence_id="e1", candidate_id="img1", source_id="img1", source_name="img1.jpg",
        text="", modality="IMAGE", inspection_status=InspectionStatus.REQUIRED
    )

    assessment = ctrl.check_evidence_sufficiency(state)
    assert assessment.sufficient is False
    assert assessment.controller_sufficient is False


def test_p7_12_safe_absence_explanation_normalized_to_abstention():
    """Answer explaining absence of facts is strictly normalized to ABSTAINED outcome and controller_sufficient=False."""
    agent = SearchAgent(gateway=DummyGateway("{}"), tool_registry=ToolRegistry())
    res = AgentResponse(
        agent_run_id="run1",
        query="What was the net profit of GalacticMinerals in doc99?",
        status=AnswerStatus.ANSWERED,
        outcome=AgentOutcome.ANSWERED_SUPPORTED,
        controller_sufficient=True,
        answer="The net profit of GalacticMinerals in doc99 is not mentioned in the provided evidence. None of the provided blocks contain this data.",
        evidence=[SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1.txt", text="Mining reports", modality="TEXT")],
        citations=[],
    )
    state = AgentState(original_query=res.query)
    enforced = agent._enforce_citation_invariants(res, state)

    assert enforced.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert enforced.outcome in (AgentOutcome.ABSTAINED_NO_EVIDENCE, AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE)
    assert enforced.controller_sufficient is False
    assert enforced.stop_reason == StopReason.ABSTENTION_REQUESTED


def test_p7_12_safe_partial_evidence_explanation_normalized_to_abstention():
    """Partial evidence answer without sufficient support is normalized to ABSTAINED_PARTIAL_EVIDENCE."""
    agent = SearchAgent(gateway=DummyGateway("{}"), tool_registry=ToolRegistry())
    res = AgentResponse(
        agent_run_id="run2",
        query="Compare drug A and drug B",
        status=AnswerStatus.PARTIAL,
        outcome=AgentOutcome.ANSWERED_SUPPORTED,
        controller_sufficient=False,
        answer="Drug A has clinical evidence in MED-21, but no evidence was found regarding drug B. Cannot be verified.",
        evidence=[SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1.txt", text="Drug A info", modality="TEXT")],
        citations=[],
    )
    state = AgentState(original_query=res.query)
    enforced = agent._enforce_citation_invariants(res, state)

    assert enforced.outcome == AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE
    assert enforced.controller_sufficient is False
    assert enforced.status == AnswerStatus.INSUFFICIENT_EVIDENCE


def test_p7_12_false_sufficient_invariant_impossible():
    """Boundary assertion prevents controller_sufficient=True if citations are empty."""
    agent = SearchAgent(gateway=DummyGateway("{}"), tool_registry=ToolRegistry())
    res = AgentResponse(
        agent_run_id="run3",
        query="Query",
        status=AnswerStatus.ANSWERED,
        outcome=AgentOutcome.ANSWERED_SUPPORTED,
        controller_sufficient=True,
        answer="Here is an answer without citations.",
        evidence=[SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1.txt", text="Some text", modality="TEXT")],
        citations=[],
    )
    state = AgentState(original_query=res.query)
    enforced = agent._enforce_citation_invariants(res, state)
    # The normalizer must demote it to False
    assert enforced.controller_sufficient is False
    assert enforced.outcome != AgentOutcome.ANSWERED_SUPPORTED


def test_p7_12_citation_invariant_preserved():
    """Boundary assertions enforce that citation IDs are a subset of citation_map and exist in evidence."""
    agent = SearchAgent(gateway=DummyGateway("{}"), tool_registry=ToolRegistry())
    res = AgentResponse(
        agent_run_id="run4",
        query="Query",
        status=AnswerStatus.ANSWERED,
        outcome=AgentOutcome.ANSWERED_SUPPORTED,
        controller_sufficient=True,
        answer="Supported answer [c1].",
        evidence=[SearchEvidence(evidence_id="e1", candidate_id="c1", source_id="s1", source_name="s1.txt", text="Text", modality="TEXT")],
        citations=[EvidenceCitation(citation_id="c1", evidence_id="e1", source_name="s1.txt")],
    )
    state = AgentState(original_query=res.query)
    state.add_evidence(res.evidence[0])
    state.citation_map["c1"] = "e1"
    state.requirements["r1"] = RequirementItem(id="r1", description="req", status=RequirementStatus.SUPPORTED, supporting_evidence_ids=["c1"])

    enforced = agent._enforce_citation_invariants(res, state)
    assert enforced.citations[0].citation_id == "c1"
    assert set(c.citation_id for c in enforced.citations).issubset(set(state.citation_map.keys()))
