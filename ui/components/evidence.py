"""
Retrieved Evidence component.
Provides modality-aware rendering for Text, Documents, Images, and Video segments.
Adheres strictly to the Media Security Contract: never directly reads host server filesystem paths.
"""

from typing import List, Union
import streamlit as st

from ui.components.delivery_note import delivery_note
from ui.models import EvidenceItem, SearchResponseData
from ui.rendering import group_evidence_by_modality, sanitize_display_text


def render_evidence_panel(evidence_or_response: Union[SearchResponseData, List[EvidenceItem]]) -> None:
    """Renders the expandable evidence panel categorized by modality."""
    if isinstance(evidence_or_response, SearchResponseData):
        evidence = evidence_or_response.evidence
    else:
        evidence = evidence_or_response

    if not evidence:
        return

    with st.expander(f"🔍 Retrieved Evidence ({len(evidence)} items)", expanded=False):
        grouped = group_evidence_by_modality(evidence)

        # Tabs for modalities if multiple exist
        modality_keys = list(grouped.keys())
        if len(modality_keys) > 1:
            tabs = st.tabs([f"{k} ({len(grouped[k])})" for k in modality_keys])
            for tab, mod_key in zip(tabs, modality_keys):
                with tab:
                    _render_evidence_list(grouped[mod_key])
        else:
            _render_evidence_list(evidence)


def _render_evidence_list(items: List[EvidenceItem]) -> None:
    for idx, item in enumerate(items):
        cid = item.candidate_id or item.evidence_id or f"ev_{idx + 1}"
        source = item.source_name or item.source_id or "Unknown Source"
        modality = item.modality or "TEXT"
        snippet = sanitize_display_text(item.snippet or item.text or "")
        score = item.reranker_score if item.reranker_score is not None else item.score

        # Badge colors by modality
        mod_colors = {
            "TEXT": "#0284c7",
            "DOCUMENT": "#7c3aed",
            "IMAGE": "#059669",
            "VIDEO": "#d97706",
        }
        badge_color = mod_colors.get(modality, "#4b5563")

        with st.container():
            col_header, col_score = st.columns([4, 1])
            with col_header:
                st.markdown(
                    f"<span style='background: {badge_color}; color: white; border-radius: 3px; "
                    f"padding: 1px 6px; font-size: 11px; font-weight: 600;'>{modality}</span> "
                    f"**{source}** (`{cid}`)",
                    unsafe_allow_html=True,
                )
            with col_score:
                if score is not None:
                    st.caption(f"Score: `{score:.3f}`")

            note = delivery_note(item.metadata)
            if note:
                st.caption(f"Partly delivered, {note}.")

            # Content preview
            if snippet:
                st.markdown(f"```text\n{snippet[:400] + ('...' if len(snippet) > 400 else '')}\n```")

            # Modality-specific metadata (Media Security Contract compliant: metadata only)
            if item.metadata:
                safe_meta = {
                    k: sanitize_display_text(str(v))
                    for k, v in item.metadata.items()
                    if not k.startswith("_") and "path" not in k.lower()
                }
                if safe_meta:
                    st.caption(f"Metadata: {safe_meta}")

            st.write("")
