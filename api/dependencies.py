"""
Application Dependencies, Singleton Providers, and Dependency Readiness Checker.
FastAPI MUST NOT load model weights or initialize CUDA models.
Connects strictly via HTTP/gRPC to external microservices.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Dict, Optional
import httpx
from qdrant_client import QdrantClient

from api.schemas import DependencyStatus
from api.sanitize import sanitize_data_structure, sanitize_paths

if TYPE_CHECKING:
    from src.agent.service import SearchAgent

_agent_instance: Optional[SearchAgent] = None
_dependency_cache: Optional[Dict[str, DependencyStatus]] = None
_dependency_cache_time: float = 0.0
_CACHE_TTL_SECONDS: float = 3.0

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://localhost:8001")
RERANKER_URL = os.getenv("RERANKER_SERVICE_URL", "http://localhost:8002")
GENERATION_URL = os.getenv("GENERATION_SERVICE_URL", "http://localhost:8003")

def get_search_agent() -> SearchAgent:
    """Returns singleton SearchAgent instance without loading CUDA weights."""
    global _agent_instance
    if _agent_instance is None:
        # Keep the optional search-agent stack off the ASGI import/startup
        # critical path.  It imports sentence-transformers/transformers and
        # is only needed when a live search dependency is actually requested.
        from src.agent.service import SearchAgent as _SearchAgent

        # Initializing SearchAgent creates lightweight HTTP/Qdrant clients only
        _agent_instance = _SearchAgent()
    return _agent_instance


def set_search_agent(agent: SearchAgent) -> None:
    """Allows test suites to inject mock or configured search agents."""
    global _agent_instance
    _agent_instance = agent


async def check_dependencies(force_refresh: bool = False) -> Dict[str, DependencyStatus]:
    """
    Verifies critical dependencies (Qdrant, Embedding, Reranker, Generation).
    Caches result for 3 seconds to prevent health check stampedes.
    """
    global _dependency_cache, _dependency_cache_time
    now = time.time()
    if not force_refresh and _dependency_cache is not None and (now - _dependency_cache_time) < _CACHE_TTL_SECONDS:
        return _dependency_cache

    statuses: Dict[str, DependencyStatus] = {}

    # 1. Qdrant
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{QDRANT_URL}/healthz")
            lat = (time.time() - t0) * 1000.0
            if resp.status_code == 200:
                statuses["qdrant"] = DependencyStatus(
                    ready=True,
                    endpoint=QDRANT_URL,
                    latency_ms=round(lat, 2),
                    details={"service": "qdrant_vector_store", "status": "ok"},
                )
            else:
                statuses["qdrant"] = DependencyStatus(
                    ready=False,
                    endpoint=QDRANT_URL,
                    latency_ms=round(lat, 2),
                    error=f"HTTP {resp.status_code}",
                )
    except Exception as exc:
        statuses["qdrant"] = DependencyStatus(
            ready=False,
            endpoint=QDRANT_URL,
            error=str(exc),
        )

    # 2. Embedding Service (:8001)
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{EMBEDDING_URL}/health")
            lat = (time.time() - t0) * 1000.0
            if resp.status_code == 200:
                statuses["embedding"] = DependencyStatus(
                    ready=True,
                    endpoint=EMBEDDING_URL,
                    model_id="Qwen/Qwen3-VL-Embedding-2B",
                    latency_ms=round(lat, 2),
                    details={"service": "embedding"},
                )
            else:
                statuses["embedding"] = DependencyStatus(
                    ready=False,
                    endpoint=EMBEDDING_URL,
                    latency_ms=round(lat, 2),
                    error=f"HTTP {resp.status_code}",
                )
    except Exception as exc:
        statuses["embedding"] = DependencyStatus(
            ready=False,
            endpoint=EMBEDDING_URL,
            error=str(exc),
        )

    # 3. Reranker Service (:8002)
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{RERANKER_URL}/health")
            lat = (time.time() - t0) * 1000.0
            if resp.status_code == 200:
                statuses["reranker"] = DependencyStatus(
                    ready=True,
                    endpoint=RERANKER_URL,
                    model_id="Qwen/Qwen3-VL-Reranker-2B",
                    latency_ms=round(lat, 2),
                    details={"service": "reranker"},
                )
            else:
                statuses["reranker"] = DependencyStatus(
                    ready=False,
                    endpoint=RERANKER_URL,
                    latency_ms=round(lat, 2),
                    error=f"HTTP {resp.status_code}",
                )
    except Exception as exc:
        statuses["reranker"] = DependencyStatus(
            ready=False,
            endpoint=RERANKER_URL,
            error=str(exc),
        )

    # 4. Generation Service (:8003)
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{GENERATION_URL}/health")
            lat = (time.time() - t0) * 1000.0
            if resp.status_code == 200:
                statuses["generation"] = DependencyStatus(
                    ready=True,
                    endpoint=GENERATION_URL,
                    model_id=os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B"),
                    latency_ms=round(lat, 2),
                    details={"service": "generation"},
                )
            else:
                statuses["generation"] = DependencyStatus(
                    ready=False,
                    endpoint=GENERATION_URL,
                    latency_ms=round(lat, 2),
                    error=f"HTTP {resp.status_code}",
                )
    except Exception as exc:
        statuses["generation"] = DependencyStatus(
            ready=False,
            endpoint=GENERATION_URL,
            error=str(exc),
        )

    # 5. MiniCPM-o Service (:8004); one or more instances, ready if any answers
    from src.minicpmo_client import parse_endpoints

    minicpm_urls = parse_endpoints(os.getenv("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004"))
    t0 = time.time()
    ready_urls, errors = [], []
    async with httpx.AsyncClient(timeout=2.0) as client:
        for url in minicpm_urls:
            try:
                resp = await client.get(f"{url}/health")
                if resp.status_code == 200:
                    ready_urls.append(url)
                else:
                    errors.append(f"{url}: HTTP {resp.status_code}")
            except Exception as exc:
                errors.append(f"{url}: {exc}")
    lat = (time.time() - t0) * 1000.0
    statuses["minicpm"] = DependencyStatus(
        ready=bool(ready_urls),
        endpoint=",".join(minicpm_urls),
        model_id="openbmb/MiniCPM-o-4_5",
        latency_ms=round(lat, 2),
        details={"service": "minicpm_o_reasoner", "instances_ready": f"{len(ready_urls)}/{len(minicpm_urls)}"},
        error="; ".join(errors) or None,
    )

    # 6. Speech recognition
    statuses["asr"] = _asr_status(statuses.get("minicpm"))

    _dependency_cache = statuses
    _dependency_cache_time = now
    return statuses


def _asr_status(minicpm: Optional[DependencyStatus]) -> DependencyStatus:
    """What speech recognition will actually run on, from its own settings."""
    try:
        from src.audio import AsrSettings, asr_runtime_info

        settings = AsrSettings.from_env()
        info = asr_runtime_info()
    except Exception as exc:
        return DependencyStatus(ready=False, endpoint="in-process", error=f"speech recognition unavailable: {exc}")

    whisper_model = info.get("model") or ("base" if settings.model == "auto" else settings.model)
    whisper_label = f"faster-whisper {whisper_model}"
    whisper_failed = info.get("loaded") is False and bool(info.get("load_errors"))
    details: Dict[str, Any] = {"service": "asr", "configured_backend": settings.backend}
    if info.get("last_backend"):
        details["last_backend"] = info["last_backend"]

    if settings.backend in ("auto", "minicpm") and minicpm is not None and minicpm.ready:
        details["fallback"] = whisper_label
        return DependencyStatus(ready=True, endpoint=minicpm.endpoint, model_id="openbmb/MiniCPM-o-4_5", details=details)

    if settings.backend in ("auto", "minicpm"):
        details["degraded"] = "MiniCPM-o is unavailable; using the in-process fallback"
    if info.get("device"):
        details["device"] = f"{info['device']}:{info.get('device_index', 0)}"
    return DependencyStatus(
        ready=not whisper_failed,
        endpoint="in-process",
        model_id=whisper_label,
        details=details,
        error="; ".join(info.get("load_errors") or []) if whisper_failed else None,
    )


def capability_report() -> Dict[str, Any]:
    """Optional capabilities that are not separate services."""
    try:
        from src.ocr import ocr_status

        serving = dict(ocr_status())
    except Exception as exc:
        serving = {"available": False, "engine": None, "reason": str(exc)}
    try:
        from src.documents.external import capabilities as docparse_capabilities

        ingestion = dict(docparse_capabilities())
    except Exception as exc:
        ingestion = {"worker_available": False, "ocr_available": False, "reason": type(exc).__name__}

    # The public flag means at least one OCR path can run. Keep the serving
    # image-OCR path separate from PDF-ingestion OCR so callers can tell which
    # operation is supported by which environment.
    ingestion_available = bool(ingestion.get("worker_available") and ingestion.get("ocr_available"))
    serving_available = bool(serving.get("available"))
    engines = []
    if serving_available:
        engines.append(f"serving:{serving.get('engine') or 'available'}")
    if ingestion_available:
        engines.append(f"document_ingestion:{ingestion.get('ocr_engine') or 'available'}")
    ocr = {
        "available": serving_available or ingestion_available,
        "engine": ", ".join(engines) if engines else None,
        "serving_available": serving_available,
        "serving": serving,
        "document_ingestion_available": ingestion_available,
        "document_ingestion": ingestion,
    }
    if not ocr["available"]:
        ocr["reason"] = "; ".join(
            str(value.get("reason") or "unavailable")
            for value in (serving, ingestion)
        )
    return {"ocr": ocr}


def get_production_controller():
    """Returns singleton ProductionMultimodalController instance."""
    from src.gateway.production_controller import get_production_controller as _get_pc
    return _get_pc()

