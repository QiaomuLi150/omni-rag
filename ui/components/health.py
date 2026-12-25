"""
Health and Dependency Status component.
Monitors backend readiness via GET /health/ready with cached polling to protect sockets.
"""

import time
import streamlit as st

from ui.api_client import SearchAPIClient
from ui.config import CONFIG
from ui.models import HealthStatus


@st.cache_data(ttl=CONFIG.health_check_cache_ttl_seconds, show_spinner=False)
def _fetch_cached_health(base_url: str) -> HealthStatus:
    client = SearchAPIClient(base_url=base_url)
    return client.check_ready()


def render_health_indicator(api_client: SearchAPIClient) -> HealthStatus:
    """Renders backend readiness badge and expandable dependency view in sidebar."""
    # Fetch cached health
    health = _fetch_cached_health(api_client.base_url)

    if not health.live:
        st.sidebar.error("🔴 **Backend Offline**")
        st.sidebar.caption(f"Cannot reach Gateway at `{api_client.base_url}`")
        if st.sidebar.button("🔄 Retry Connection", key="btn_retry_health"):
            st.cache_data.clear()
            st.rerun()
        return health

    if health.ready:
        st.sidebar.success("🟢 **Backend Ready**")
    else:
        st.sidebar.warning("🟡 **Backend Degraded**")

    with st.sidebar.expander("Microservice Topology", expanded=False):
        st.caption(f"Gateway: `{api_client.base_url}`")
        for dep_name, dep in health.dependencies.items():
            status_icon = "✅" if dep.ready else "❌"
            st.markdown(f"**{dep_name.capitalize()}**: {status_icon}")
            if dep.model_id:
                st.caption(f"Model: `{dep.model_id}`")
            if dep.latency_ms is not None:
                st.caption(f"Ping: `{dep.latency_ms:.1f}ms`")
            if dep.error:
                st.caption(f"Error: `{dep.error}`")
            st.write("")

    return health


render_health_status = render_health_indicator
