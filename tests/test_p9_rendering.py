"""
Unit Tests for UI Rendering and Session Helpers (Milestone P9).

Verifies:
1. Citation invariant verification (detecting valid and invalid citations).
2. Defense-in-depth path scrubbing (/mnt/..., /home/..., file://...).
3. Latency and score formatting.
4. Evidence grouping by modality.
5. Outcome presentation metadata.
6. Bounded session history and reopening.
"""

from __future__ import annotations

import pytest
import streamlit as st

from ui.models import CitationItem, EvidenceItem, SearchResponseData
from ui.rendering import (
    format_latency,
    format_score,
    get_outcome_presentation,
    group_evidence_by_modality,
    sanitize_display_text,
    verify_citation_invariants,
)
from ui.session import (
    add_to_history,
    clear_history,
    get_active_response,
    get_history,
    init_session_state,
    set_active_response,
)


def test_sanitize_display_text():
    # Test path scrubbing
    raw_1 = "Found in /mnt/example/user/My___Proj/data/doc.pdf"
    clean_1 = sanitize_display_text(raw_1)
    assert "/mnt/" not in clean_1
    assert "[server_path]" in clean_1

    raw_2 = "User file: file:///home/user/secret/query.json"
    clean_2 = sanitize_display_text(raw_2)
    assert "/home/" not in clean_2
    assert "file://" not in clean_2

    raw_3 = "Normal factual answer without any paths."
    assert sanitize_display_text(raw_3) == raw_3

    assert sanitize_display_text(None) == ""


def test_format_latency():
    assert format_latency(None) == "0.0s"
    assert format_latency(-5.0) == "0.0s"
    assert format_latency(450.0) == "450ms"
    assert format_latency(1250.0) == "1.25s"
    assert format_latency(6420.5) == "6.42s"


def test_format_score():
    assert format_score(None) == "N/A"
    assert format_score(0.9542) == "0.95"
    assert format_score(0.8) == "0.80"


def test_verify_citation_invariants_valid():
    citations = [
        CitationItem(citation_id=1, evidence_id="ev_1", source_name="doc_a"),
        CitationItem(citation_id=2, evidence_id="ev_2", source_name="doc_b"),
    ]
    evidence = [
        EvidenceItem(evidence_id="ev_1", modality="TEXT", text="Sample 1"),
        EvidenceItem(evidence_id="ev_2", modality="DOCUMENT", text="Sample 2"),
        EvidenceItem(evidence_id="ev_3", modality="IMAGE", text="Sample 3"),
    ]

    is_valid, warnings = verify_citation_invariants(citations, evidence)
    assert is_valid is True
    assert len(warnings) == 0


def test_verify_citation_invariants_violation():
    citations = [
        CitationItem(citation_id=1, evidence_id="ev_1", source_name="doc_a"),
        CitationItem(citation_id=2, evidence_id="ev_phantom_99", source_name="missing_doc"),
    ]
    evidence = [
        EvidenceItem(evidence_id="ev_1", modality="TEXT", text="Sample 1"),
    ]

    is_valid, warnings = verify_citation_invariants(citations, evidence)
    assert is_valid is False
    assert len(warnings) == 1
    assert "ev_phantom_99" in warnings[0]


def test_group_evidence_by_modality():
    evidence = [
        EvidenceItem(evidence_id="1", modality="TEXT", text="Text doc"),
        EvidenceItem(evidence_id="2", modality="DOCUMENT", text="PDF doc"),
        EvidenceItem(evidence_id="3", modality="IMAGE", text="Image doc"),
        EvidenceItem(evidence_id="4", modality="VIDEO", text="Video segment"),
    ]

    grouped = group_evidence_by_modality(evidence)
    assert "TEXT" in grouped
    assert "DOCUMENT" in grouped
    assert "IMAGE" in grouped
    assert "VIDEO" in grouped
    assert len(grouped["TEXT"]) == 1
    assert len(grouped["DOCUMENT"]) == 1
    assert len(grouped["IMAGE"]) == 1
    assert len(grouped["VIDEO"]) == 1


def test_get_outcome_presentation():
    for outcome in [
        "ANSWERED_SUPPORTED",
        "ABSTAINED_NO_EVIDENCE",
        "ABSTAINED_PARTIAL_EVIDENCE",
        "FAILED",
    ]:
        pres = get_outcome_presentation(outcome)
        assert "badge" in pres
        assert "color" in pres
        assert "icon" in pres


def test_bounded_session_history():
    init_session_state()
    clear_history()

    # Add 25 items to verify bound at max 20
    for i in range(25):
        resp = SearchResponseData(
            request_id=f"req-{i}",
            status="ANSWERED",
            outcome="ANSWERED_SUPPORTED",
            answer=f"Answer {i}",
            controller_sufficient=True,
            client_roundtrip_ms=100.0 + i,
        )
        add_to_history(f"Query {i}", resp, client_roundtrip_ms=100.0 + i)

    history = get_history()
    assert len(history) == 20
    # Most recent should be query 24 (FIFO eviction of items 0..4)
    assert history[0].query == "Query 24"
    assert history[0].request_id == "req-24"
    assert history[-1].query == "Query 5"

    # Verify reopening a prior result without backend rerun
    selected = history[5]
    set_active_response(selected.response_data, client_roundtrip_ms=selected.client_roundtrip_ms)
    active = get_active_response()
    assert active is not None
    assert active["response"].request_id == selected.request_id
    assert active["client_roundtrip_ms"] == selected.client_roundtrip_ms
