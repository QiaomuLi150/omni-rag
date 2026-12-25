"""
Answer and Outcome rendering component.
Handles ANSWERED_SUPPORTED, ABSTAINED_NO_EVIDENCE, ABSTAINED_PARTIAL_EVIDENCE, and FAILED.
"""

import streamlit as st
from ui.models import SearchResponseData
from ui.rendering import get_outcome_presentation, sanitize_display_text


def render_answer_card(response: SearchResponseData) -> None:
    """Renders the top-level answer container with outcome-specific styling."""
    pres = get_outcome_presentation(response.outcome)

    # Header with outcome badge and latency
    col_badge, col_meta = st.columns([3, 1])
    with col_badge:
        st.markdown(
            f"<div style='display: inline-flex; align-items: center; gap: 8px; "
            f"background-color: {pres['bg_color']}; border: 1px solid {pres['border_color']}; "
            f"color: {pres['color']}; padding: 4px 12px; border-radius: 6px; font-weight: 600; font-size: 13px;'>"
            f"{pres['icon']} {pres['badge']}</div>",
            unsafe_allow_html=True,
        )
    with col_meta:
        if response.client_roundtrip_ms:
            st.caption(f"⏱️ {response.client_roundtrip_ms / 1000.0:.2f}s round-trip")

    st.write("")  # Spacing

    sanitized_answer = sanitize_display_text(response.answer)

    if response.outcome == "ANSWERED_SUPPORTED":
        st.markdown(f"### Answer")
        st.markdown(sanitized_answer)

    elif response.outcome == "ABSTAINED_NO_EVIDENCE":
        st.info(
            "ℹ️ **No grounded evidence found.**\n\n"
            "The search agent investigated the corpus across text, document, and visual modalities, "
            "but could not locate verifiable evidence to answer this question without fabricating facts."
        )
        if sanitized_answer and "no evidence" not in sanitized_answer.lower():
            st.markdown(f"> *Agent Note:* {sanitized_answer}")

    elif response.outcome == "ABSTAINED_PARTIAL_EVIDENCE":
        st.warning(
            "⚠️ **Insufficient evidence for a complete answer.**\n\n"
            "The search agent found partial or related evidence in the corpus, but it did not satisfy "
            "deterministic sufficiency requirements (e.g. required cross-document comparison or visual inspection was incomplete). "
            "The agent safely abstained rather than making unsupported claims."
        )
        if sanitized_answer:
            st.markdown(f"> *Agent Summary of Available Findings:* {sanitized_answer}")

    else:
        st.error(
            "❌ **Search execution could not be completed.**\n\n"
            f"Reason: {response.stop_reason or 'Unexpected gateway error'}\n\n"
            f"Request ID: `{response.request_id}`"
        )
        if sanitized_answer:
            st.code(sanitized_answer)
