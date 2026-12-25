"""
Configuration module for the Streamlit UI Thin Client.
Reads settings strictly from environment variables with sensible defaults.
Contains ZERO internal filesystem paths or direct model service URLs.
"""

import os
from dataclasses import dataclass
from typing import List, Dict


@dataclass(frozen=True)
class UIConfig:
    # Backend Gateway Base URL
    api_base_url: str = os.getenv("SEARCH_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    # Sent as X-API-Key when the gateway requires a key (MMR_API_KEYS on its side).
    api_key: str = os.getenv("SEARCH_API_KEY", "").strip()

    # Request limits and timeouts
    request_timeout_seconds: float = float(os.getenv("UI_REQUEST_TIMEOUT_SECONDS", "60.0"))
    max_session_history: int = int(os.getenv("UI_MAX_SESSION_HISTORY", "20"))

    # UI display toggles
    show_diagnostics: bool = os.getenv("UI_SHOW_DIAGNOSTICS", "true").lower() in ("true", "1", "yes")
    show_trace: bool = os.getenv("UI_SHOW_TRACE", "true").lower() in ("true", "1", "yes")
    health_check_cache_ttl_seconds: float = float(os.getenv("UI_HEALTH_CACHE_TTL_SECONDS", "3.0"))

    @property
    def show_trace_default(self) -> bool:
        return self.show_trace

    @property
    def show_diagnostics_default(self) -> bool:
        return self.show_diagnostics

    @property
    def example_queries(self) -> List[tuple[str, str]]:
        return [(item["label"], item["query"]) for item in EXAMPLE_QUERIES]


# Global singleton configuration
CONFIG = UIConfig()


def get_ui_config() -> UIConfig:
    """Return UI configuration instance."""
    return UIConfig()

# Representative example queries covering diverse agent capabilities
EXAMPLE_QUERIES: List[Dict[str, str]] = [
    {
        "category": "Factual Text",
        "label": "IAEA Justification 3 As",
        "query": "According to the IAEA consultation on diagnostic medical exposures, what are the 3 As that facilitate justification?",
    },
    {
        "category": "Document Page",
        "label": "TGase Document Page",
        "query": "What is the full form of TGase in the document record doc_7896_p93.png?",
    },
    {
        "category": "Visual Image",
        "label": "Track Vehicle Identification",
        "query": "What type of vehicle is on the tracks in COCO_val2014_000000115266.jpg?",
    },
    {
        "category": "Video Segment",
        "label": "Japanese Pagoda Video",
        "query": "What garden features including Japanese pagodas and lake are shown in video7036?",
    },
    {
        "category": "Comparison",
        "label": "Cinnamon vs Turmeric",
        "query": "Compare cinnamon versus turmeric regarding their effect on urinary oxalate excretion as reported in MED-5000.",
    },
    {
        "category": "Multi-Hop",
        "label": "Key Tool & 3 As",
        "query": "From the IAEA consultation in MED-3626, name the key tool for ensuring justification becomes normal practice, and list the 3 As that facilitate justification.",
    },
    {
        "category": "Safe Negative",
        "label": "Unsupported Robotic Surgery",
        "query": "What robotic surgical procedure was recommended by the IAEA 2008 consultation in MED-3626?",
    },
]
