# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
import json
from pathlib import Path
import pytest

from src.agent.controller import AgentController
from src.agent.state import AgentState
from src.agent.schemas import (
    CorpusCapabilities,
    FailureType,
    QueryAnalysis,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
)

EVIDENCE_DIR = Path("reports/P15_test_evidence")


def test_calibrated_sufficiency_controller_unit():
    ctrl = AgentController(enable_calibrated_sufficiency=True)
    state = AgentState(original_query="What was Citigroup net income in 2024?")
    state.requirements = {
        "r1": RequirementItem(id="r1", description="Citigroup net income in 2024")
    }
    state.candidate_evidence = {
        "cand_1": SearchEvidence(
            evidence_id="ev1",
            candidate_id="cand_1",
            source_id="doc1",
            source_name="doc1",
            modality="TEXT",
            text="In 2021, Citigroup reported net income of $22 billion.",
            retrieval_method="hybrid",
            first_stage_rank=1,
            reranker_score=0.9,
            metadata={},
        )
    }

    # Deterministic safety gate should veto 2024 since only 2021 is present
    suff = ctrl.check_calibrated_evidence_sufficiency(state)
    assert suff.sufficient is False
    assert suff.failure_type == FailureType.EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT
