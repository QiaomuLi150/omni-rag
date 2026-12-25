"""
Session state manager for Streamlit.
Maintains bounded search history, active query, and current response display state.
Never persists hidden reasoning or full internal model prompts.
"""

from datetime import datetime, timezone
from typing import List, Optional
import streamlit as st

from ui.config import CONFIG
from ui.models import SearchHistoryItem, SearchResponseData


def init_session_state() -> None:
    """Initializes default keys in st.session_state."""
    if "search_history" not in st.session_state:
        st.session_state["search_history"] = []

    if "current_response" not in st.session_state:
        st.session_state["current_response"] = None

    if "current_query" not in st.session_state:
        st.session_state["current_query"] = ""

    if "query_input_val" not in st.session_state:
        st.session_state["query_input_val"] = ""

    if "error_message" not in st.session_state:
        st.session_state["error_message"] = None


def add_to_history(
    query_or_response: any,
    response_or_query: any = None,
    client_roundtrip_ms: float = 0.0,
) -> None:
    """Adds a completed search to session history, bounded to max_session_history."""
    if isinstance(query_or_response, SearchResponseData):
        response_data = query_or_response
        query = str(response_or_query or "")
    else:
        query = str(query_or_response)
        response_data = response_or_query

    if not isinstance(response_data, SearchResponseData):
        return

    history: List[SearchHistoryItem] = st.session_state.get("search_history", [])

    # Prepare concise preview
    preview = response_data.answer[:120] + "..." if len(response_data.answer) > 120 else response_data.answer
    effective_roundtrip = client_roundtrip_ms or response_data.client_roundtrip_ms or 0.0

    item = SearchHistoryItem(
        request_id=response_data.request_id,
        query=query,
        outcome=response_data.outcome,
        answer_preview=preview,
        timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        client_roundtrip_ms=effective_roundtrip,
        response_data=response_data,
    )

    # Insert at beginning
    history.insert(0, item)

    # Enforce bound
    max_history = getattr(CONFIG, "max_session_history", 20)
    if len(history) > max_history:
        history = history[:max_history]

    st.session_state["search_history"] = history
    st.session_state["current_response"] = {
        "response": response_data,
        "client_roundtrip_ms": effective_roundtrip,
    }
    st.session_state["current_query"] = query
    st.session_state["error_message"] = None


def get_history() -> List[SearchHistoryItem]:
    """Returns the bounded session search history."""
    return st.session_state.get("search_history", [])


def clear_history() -> None:
    """Clears all session history."""
    st.session_state["search_history"] = []
    st.session_state["current_response"] = None
    st.session_state["error_message"] = None


def set_active_response(response_data: Optional[SearchResponseData], client_roundtrip_ms: float = 0.0) -> None:
    """Sets active response dict."""
    if response_data is None:
        st.session_state["current_response"] = None
    else:
        st.session_state["current_response"] = {
            "response": response_data,
            "client_roundtrip_ms": client_roundtrip_ms or response_data.client_roundtrip_ms or 0.0,
        }
    st.session_state["error_message"] = None


def get_active_response() -> Optional[dict]:
    """Gets active response dict."""
    return st.session_state.get("current_response")


def set_current_response(response_data: Optional[SearchResponseData]) -> None:
    set_active_response(response_data)


def get_current_response() -> Optional[SearchResponseData]:
    active = get_active_response()
    return active["response"] if active else None


def set_error(message: Optional[str]) -> None:
    """Sets an error message for user display."""
    st.session_state["error_message"] = message
    st.session_state["current_response"] = None


def get_error() -> Optional[str]:
    """Gets the active error message, if any."""
    return st.session_state.get("error_message")
