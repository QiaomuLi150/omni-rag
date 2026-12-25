"""
Production Streamlit Search UI - Thin HTTP Client
Locally Served Multimodal AI Search Agent (Milestone P9)

This module is the main entry point for the Streamlit web interface.
It adheres strictly to the Thin Client architectural pattern:
- It interacts EXCLUSIVELY with the FastAPI gateway via HTTP.
- It contains NO direct imports of SearchAgent, Qdrant, ModelGateway, torch, transformers, or vllm.
- It contains NO direct calls to Qdrant or individual model services.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import time
from typing import Optional

# Ensure repository root is in sys.path when invoked directly via `streamlit run ui/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from ui.api_client import (
    AdmissionRejectedError,
    BackendUnavailableError,
    DeadlineExceededError,
    DependencyUnavailableError,
    SearchAPIClient,
    ValidationError,
)
from ui.config import get_ui_config
from ui.models import RequestOptions, SearchRequestPayload, SearchResponseData
from ui.rendering import sanitize_display_text
from ui.session import (
    add_to_history,
    clear_history,
    get_active_response,
    get_history,
    init_session_state,
    set_active_response,
)
from ui.components.answer import render_answer_card
from ui.components.citations import render_citations
from ui.components.diagnostics import render_diagnostics_panel
from ui.components.evidence import render_evidence_panel
from ui.components.health import render_health_status
from ui.components.trace import render_action_trace

logger = logging.getLogger(__name__)


def setup_page():
    """Configure Streamlit page layout and title."""
    st.set_page_config(
        page_title="Multimodal AI Search Agent",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    # Minimal custom CSS for polished typography and readability
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 3rem; }
        .stButton>button { width: 100%; border-radius: 6px; }
        .query-example-btn { font-size: 0.85rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def execute_search(
    client: SearchAPIClient,
    query: str,
    filters: Optional[dict] = None,
    options: Optional[RequestOptions] = None,
) -> None:
    """Execute search via FastAPI client and update session state."""
    query = query.strip()
    if not query:
        st.warning("Please enter a non-empty search query.")
        return

    payload = SearchRequestPayload(
        query=query,
        filters=filters or {},
        request_options=options or RequestOptions(),
    )

    t0 = time.perf_counter()
    with st.spinner("Searching and verifying evidence…"):
        try:
            response = client.search(payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Store active response and add to history
            set_active_response(response, client_roundtrip_ms=elapsed_ms)
            add_to_history(query, response, client_roundtrip_ms=elapsed_ms)

        except AdmissionRejectedError as exc:
            st.error(
                f"⚠️ **Search Service Busy (429)**: {exc.message}\n\n"
                f"**Reason**: {exc.reason} | "
                f"**Retry After**: {exc.retry_after or 'a few'} seconds.\n\n"
                "The service admission controller rejected the request due to concurrent capacity limits."
            )
        except DeadlineExceededError as exc:
            st.error(
                f"⏱️ **Search Timed Out (504)**: {exc.message}\n\n"
                f"**Request ID**: `{exc.request_id or 'N/A'}`\n\n"
                "The search exceeded its deadline budget. You may retry with a more specific query."
            )
        except ValidationError as exc:
            st.warning(
                f"🚫 **Invalid Request (422)**: {exc.message}\n\n"
                "Please verify your query syntax and filter parameters."
            )
        except DependencyUnavailableError as exc:
            st.error(
                f"🛑 **Backend Dependency Unavailable (503)**: {exc.message}\n\n"
                f"**Request ID**: `{exc.request_id or 'N/A'}`\n\n"
                "One or more required retrieval/model backends are offline."
            )
        except BackendUnavailableError as exc:
            st.error(
                f"🔌 **Search Backend Unavailable**: {exc.message}\n\n"
                f"Target URL: `{client.base_url}`\n\n"
                "Please verify that the FastAPI gateway is running."
            )
        except Exception as exc:
            sanitized_msg = sanitize_display_text(str(exc))
            st.error(
                f"❌ **Unexpected Error**: {sanitized_msg}\n\n"
                "An internal error occurred while communicating with the gateway."
            )


def render_sidebar(client: SearchAPIClient, config) -> tuple[dict, RequestOptions]:
    """Render sidebar with health status, query history, and search options."""
    with st.sidebar:
        st.title("Search System")
        st.caption(f"Gateway: `{config.api_base_url}`")

        # 1. System Health & Readiness
        render_health_status(client)

        st.markdown("---")

        # 2. Advanced Search Options
        st.subheader("Search Options")
        include_evidence = st.checkbox("Include Evidence", value=True)
        include_trace = st.checkbox("Include Public Trace", value=config.show_trace)
        timeout_sec = st.slider(
            "Timeout (seconds)",
            min_value=5.0,
            max_value=60.0,
            value=float(config.request_timeout_seconds),
            step=5.0,
        )

        options = RequestOptions(
            include_evidence=include_evidence,
            include_trace=include_trace,
            timeout_seconds=timeout_sec,
        )

        # Filters (Backend supported fields)
        filters = {}
        with st.expander("Filter by Modality", expanded=False):
            modality_opts = ["text", "document", "image", "video"]
            selected_mods = []
            for mod in modality_opts:
                if st.checkbox(mod.capitalize(), value=True, key=f"filter_mod_{mod}"):
                    selected_mods.append(mod)
            if len(selected_mods) < len(modality_opts):
                filters["modalities"] = selected_mods

        st.markdown("---")

        # 3. Session History
        st.subheader("Session History")
        history = get_history()
        if not history:
            st.caption("No searches in this session yet.")
        else:
            for item in history:
                col1, col2 = st.columns([4, 1])
                badge = "✅" if item.outcome == "ANSWERED_SUPPORTED" else "⚠️"
                label = f"{badge} {item.query[:25]}..." if len(item.query) > 25 else f"{badge} {item.query}"
                if col1.button(label, key=f"hist_btn_{item.request_id}"):
                    set_active_response(item.response_data, client_roundtrip_ms=item.client_roundtrip_ms)
                    st.rerun()
                col2.caption(f"{item.client_roundtrip_ms:.0f}ms")

            if st.button("Clear History", key="clear_hist_btn"):
                clear_history()
                st.rerun()

        st.markdown("---")
        st.caption(
            "**Architecture**: Pure HTTP Thin Client\n\n"
            "Backend: FastAPI 0.115+ (P8.5 Hardened)"
        )

    return filters, options


def main():
    """Main application loop."""
    config = get_ui_config()
    setup_page()
    init_session_state()

    client = SearchAPIClient(
        base_url=config.api_base_url,
        timeout_seconds=config.request_timeout_seconds,
    )

    # Render Sidebar
    filters, options = render_sidebar(client, config)

    # Main Area: Header
    st.markdown(
        """
        ## 🔍 Locally Served Multimodal AI Search Agent
        *Self-contained, bounded multimodal search engine with verifiable citations and production admission control.*
        """
    )

    # Example Query Chips
    st.markdown("##### Example Queries:")
    example_cols = st.columns(len(config.example_queries))
    selected_example: Optional[str] = None
    for idx, (label, query_text) in enumerate(config.example_queries):
        if example_cols[idx].button(f"📌 {label}", key=f"ex_btn_{idx}"):
            selected_example = query_text

    # Search Form
    with st.form("search_form", clear_on_submit=False):
        default_query = selected_example or st.session_state.get("current_query_input", "")
        query_input = st.text_input(
            "Enter your search query:",
            value=default_query,
            placeholder="e.g. Compare memory architectures of GPU clusters or analyze video segment...",
            key="query_input_field",
        )
        submit_btn = st.form_submit_button("🔍 Search", use_container_width=True)

    if submit_btn and query_input:
        st.session_state["current_query_input"] = query_input
        execute_search(client, query_input, filters=filters, options=options)

    # Active Response Rendering
    active_data = get_active_response()
    if active_data:
        response: SearchResponseData = active_data["response"]
        client_ms: float = active_data.get("client_roundtrip_ms", 0.0)

        # 1. Answer Card
        render_answer_card(response)

        # 2. Citations Section
        render_citations(response)

        # 3. Retrieved Evidence Panel
        render_evidence_panel(response)

        # 4. Public Action Trace (Safe)
        render_action_trace(response)

        # 5. Production Diagnostics & Telemetry
        render_diagnostics_panel(response, client_roundtrip_ms=client_ms)


if __name__ == "__main__":
    main()
