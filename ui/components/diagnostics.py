"""
Diagnostics and Production Telemetry component.
Presents request IDs, latency decomposition, and agent resource usage for technical demonstration.
"""

from typing import Optional
import streamlit as st
from ui.models import SearchResponseData
from ui.rendering import format_latency


def render_diagnostics_panel(
    response: SearchResponseData,
    client_roundtrip_ms: Optional[float] = None,
) -> None:
    """Renders technical telemetry expander."""
    effective_rt = client_roundtrip_ms or response.client_roundtrip_ms
    with st.expander("🛠️ System Diagnostics & Telemetry", expanded=False):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Request ID:** `{response.request_id}`")
            st.markdown(f"**Index Version:** `{response.index_version or 'N/A'}`")
            st.markdown(f"**Stop Reason:** `{response.stop_reason}`")
            st.markdown(f"**Controller Sufficient:** `{response.controller_sufficient}`")

        with col2:
            st.markdown(f"**Total Server:** `{format_latency(response.timings_ms.get('total_server_ms'))}`")
            st.markdown(f"**Queue Wait:** `{format_latency(response.timings_ms.get('queue_wait_ms'))}`")
            st.markdown(f"**Agent Execution:** `{format_latency(response.timings_ms.get('agent_execution_ms'))}`")
            if effective_rt:
                st.markdown(f"**Client Round-Trip:** `{format_latency(effective_rt)}`")

        st.divider()

        # Resource Usage Counts
        st.markdown("**Agent Operations:**")
        u = response.usage or {}
        col_s, col_t, col_m, col_i = st.columns(4)
        with col_s:
            st.metric("Steps", u.get("steps", 0))
        with col_t:
            st.metric("Tool Calls", u.get("tool_calls", 0))
        with col_m:
            st.metric("Model Calls", u.get("model_calls", 0))
        with col_i:
            st.metric("Inspections", u.get("inspection_calls", 0))

        if response.warnings:
            st.warning("⚠️ **Operational Warnings:**")
            for w in response.warnings:
                st.caption(f"- {w}")
