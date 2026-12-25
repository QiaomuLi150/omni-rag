"""
Public Action Trace component.
Visualizes the agent's step-by-step decision sequence without leaking internal chain-of-thought.
"""

from typing import List, Union
import streamlit as st

from ui.models import PublicTraceStep, SearchResponseData
from ui.rendering import format_latency


def render_action_trace(
    trace_or_response: Union[SearchResponseData, List[PublicTraceStep]],
    stop_reason: str = "",
) -> None:
    """Renders the safe public action trace table and timeline."""
    if isinstance(trace_or_response, SearchResponseData):
        trace_steps = trace_or_response.public_action_trace
        stop_reason = trace_or_response.stop_reason or stop_reason
    else:
        trace_steps = trace_or_response

    if not trace_steps:
        return

    with st.expander(f"⚙️ Agent Action Trace ({len(trace_steps)} steps)", expanded=False):
        st.caption("Public step telemetry exported by the bounded controller. Raw chain-of-thought is strictly omitted.")

        for step in trace_steps:
            col_step, col_action, col_metrics = st.columns([1, 4, 3])

            with col_step:
                st.markdown(f"**Step {step.step}**")

            with col_action:
                action_badge = f"`{step.action}`"
                if step.degraded:
                    action_badge += " *(Degraded)*"
                st.markdown(action_badge)
                if step.reason_code:
                    st.caption(f"Reason: `{step.reason_code}`")

            with col_metrics:
                st.caption(
                    f"⏱️ {format_latency(step.latency_ms)} | "
                    f"📥 {step.candidates_returned} cands | "
                    f"✨ +{step.new_evidence_count} ev"
                )

            st.write("")

        if stop_reason:
            st.markdown(f"**Halt Condition:** `{stop_reason}`")
