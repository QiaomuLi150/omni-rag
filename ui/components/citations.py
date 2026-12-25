"""
Citations component.
Renders verified evidence citations and asserts citation invariant integrity.
"""

from typing import List, Optional, Union
import streamlit as st

from ui.models import CitationItem, EvidenceItem, SearchResponseData
from ui.rendering import sanitize_display_text, verify_citation_invariants


def render_citations(
    citations_or_response: Union[SearchResponseData, List[CitationItem]],
    evidence: Optional[List[EvidenceItem]] = None,
) -> None:
    """Renders citation cards and verifies 100% containment in evidence."""
    if isinstance(citations_or_response, SearchResponseData):
        citations = citations_or_response.citations
        evidence = citations_or_response.evidence
    else:
        citations = citations_or_response
        evidence = evidence or []

    if not citations:
        return

    # Check citation invariant
    is_valid, warnings = verify_citation_invariants(citations, evidence)
    if not is_valid:
        with st.container():
            st.error("⚠️ **Citation Invariant Warning:** One or more citations reference missing evidence IDs:")
            for w in warnings:
                st.caption(f"- {w}")

    st.markdown("#### 📚 Verified Citations")

    for idx, c in enumerate(citations):
        cid = c.citation_id or f"c{idx + 1}"
        source = c.source_name or "Corpus Document"
        snippet = sanitize_display_text(c.snippet or c.text or "")

        with st.container():
            col_id, col_content = st.columns([1, 8])
            with col_id:
                st.markdown(
                    f"<div style='background: #e0f2fe; color: #0369a1; border-radius: 4px; "
                    f"padding: 2px 6px; font-weight: 700; font-size: 12px; text-align: center;'>"
                    f"[{cid}]</div>",
                    unsafe_allow_html=True,
                )
                if c.confidence:
                    st.caption(f"{c.confidence * 100:.0f}% conf")
            with col_content:
                st.markdown(f"**Source:** `{source}`")
                if snippet:
                    st.markdown(f"> *\"{snippet}\"*")
                if c.evidence_id and c.evidence_id != cid:
                    st.caption(f"Evidence Ref: `{c.evidence_id}`")
            st.divider()
