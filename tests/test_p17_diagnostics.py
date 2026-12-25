# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from src.agent.tools import ToolRegistry
from src.agent.controller import AgentController
from src.agent.schemas import SearchEvidence

P17_EVIDENCE_DIR = Path("reports/P17_test_evidence")
P17_R1_EVIDENCE_DIR = Path("reports/P17_R1_test_evidence")


def test_page_expansion_implementation(monkeypatch):
    registry = ToolRegistry()
    evidence = [
        SearchEvidence(
            evidence_id="ev_1",
            candidate_id="vidore_2937",
            source_id="financial_filing.pdf",
            source_name="doc_10k",
            modality="text",
            text="Consolidated Balance Sheet continued from previous page...",
            reranker_score=0.95,
            metadata={
                "source_id": "financial_filing.pdf",
                "page_number": 42,
            },
        )
    ]

    mock_point = MagicMock()
    mock_point.id = "vidore_2938"
    mock_point.payload = {
        "item_id": "vidore_2938",
        "text": "Balance Sheet liabilities detail and commitments",
        "source_id": "financial_filing.pdf",
        "page_number": 43,
    }

    monkeypatch.setattr(registry.search_engine, "get_active_collection", lambda: "test_col")
    monkeypatch.setattr(registry.qdrant_client, "scroll", lambda **kwargs: ([mock_point], None))

    expanded = registry._expand_page_neighborhoods(
        evidence_list=evidence,
        query="Compare equity and balance sheet liabilities",
        max_additional_pages=2,
    )
    assert len(expanded) > len(evidence), "Should expand candidate neighborhood"
    expanded_items = [e for e in expanded if e.metadata.get("retrieval_origin") == "ADJACENT_PAGE_EXPANSION"]
    assert len(expanded_items) >= 1
    exp = expanded_items[0]
    assert exp.candidate_id == "vidore_2938"
    assert exp.metadata.get("anchor_candidate_id") == "vidore_2937"
    assert exp.metadata.get("page_offset") in (-1, 1)


def test_structure_preserving_serialization():
    ctrl = AgentController()
    raw_table = (
        "Consolidated Balance Sheet\n"
        "| Metric | 2024 | 2023 |\n"
        "| --- | --- | --- |\n"
        "| Total Assets | $1,000 | $900 |\n"
        "| Total Liabilities | $600 | $550 |"
    )
    cand = SearchEvidence(
        evidence_id="ev_c1",
        candidate_id="c1",
        source_id="s1",
        source_name="s1",
        modality="text",
        text=raw_table,
        reranker_score=0.9,
        metadata={"page_number": 42},
    )
    formatted = ctrl._format_structure_preserving_snippet(cand)
    assert "\n| Metric | 2024 | 2023 |" in formatted
    assert "\n| Total Assets | $1,000 | $900 |" in formatted


def test_footnote_preservation():
    ctrl = AgentController()
    header = ["| Metric | Value |", "| --- | --- |"]
    padding = [f"| Row {i:03d} | Long descriptive content value {i} |" for i in range(70)]
    footnote = "(1) Includes one-time gain on divestiture of $50M."
    raw_text = "\n".join(header + padding + [footnote])
    assert len(raw_text) > 2500, "Text must exceed budget to trigger footnote preservation"

    cand = SearchEvidence(
        evidence_id="ev_fn",
        candidate_id="c_fn",
        source_id="s_fn",
        source_name="s_fn",
        modality="text",
        text=raw_text,
        reranker_score=0.9,
        metadata={"page_number": 15},
    )
    formatted = ctrl._format_structure_preserving_snippet(cand)
    assert "[Preserved Footnotes]:" in formatted
    assert "(1) Includes one-time gain" in formatted
