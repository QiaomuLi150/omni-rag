"""
FastAPI Application Entrypoint for Production Search Agent Gateway.
Features:
- Lifespan initialization and graceful shutdown (without terminating external model services).
- Explicit bounded admission control and backpressure.
- Structured logging, request tracking, and Prometheus metrics.
- OpenAPI specification with examples.
"""

import logging
import os
from contextlib import asynccontextmanager

# Apply config/runtime.env before any module reads its settings.
from src.runtime_config import load_runtime_env

load_runtime_env()

# An isolated test gateway (MMR_OUTBOUND_ALLOW_PORTS set) may connect only to the loopback ports it was budgeted for; unset (live) = nothing is patched.
from api.outbound_guard import install_from_env as _install_outbound_guard

_install_outbound_guard()

from fastapi import Depends, FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from api.admission import global_admission_controller
from api.errors import register_exception_handlers
from api.middleware import RequestContextMiddleware
from api.observability import metrics_registry
from api.routes.health import router as health_router
from api.routes.operator_trace import router as operator_trace_router
from api.routes.search import router as search_router
from api.security import (
    BodySizeLimitMiddleware, LocalOnlyWithoutKeysMiddleware, auth_configured, auth_enabled, cors_settings,
    max_request_bytes, require_api_key,
)
from src.gateway.request_media import check_media_policy
from src.security import corpus_access

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup validation and graceful shutdown."""
    logger.info("Initializing Multimodal AI Search Agent API Gateway...")
    max_active = int(os.getenv("MAX_ACTIVE_REQUESTS", "8"))
    max_queued = int(os.getenv("MAX_QUEUED_REQUESTS", "16"))
    deadline = float(os.getenv("REQUEST_DEADLINE_SECONDS", "60.0"))

    logger.info(
        "Serving Config: MAX_ACTIVE_REQUESTS=%d, MAX_QUEUED_REQUESTS=%d, REQUEST_DEADLINE_SECONDS=%.1f",
        max_active,
        max_queued,
        deadline,
    )
    logger.info("FastAPI model loading: NONE (Models served externally; addresses are in config/runtime.env)")
    if corpus_access.enabled():
        corpus_access.registry()  # raises, so that an unusable principals file stops the start-up
        if os.environ.get("MMR_LECTURE_ENABLED", "0") == "1":
            raise RuntimeError("MMR_LECTURE_ENABLED=1 cannot be combined with MMR_PRINCIPALS_FILE: "
                               "the lecture route does not apply corpus permissions")
        logger.info("Corpus permissions are ON: /v1/* and /metrics accept only the keys of the principals file")
    elif auth_enabled():
        logger.info("API key authentication is ON for /v1/* and /metrics")
    elif auth_configured():
        raise RuntimeError("MMR_API_KEYS / MMR_API_KEYS_FILE is set but no key could be loaded")
    elif os.environ.get("MMR_ALLOW_UNAUTHENTICATED_NETWORK", "0").strip() == "1":
        logger.warning(
            "API key authentication is OFF and network access is allowed: anyone who can reach this port "
            "can use the API unless something in front of it controls access."
        )
    else:
        logger.warning(
            "API key authentication is OFF: only requests from this machine are answered. "
            "Set MMR_API_KEYS or MMR_API_KEYS_FILE to serve other callers."
        )
    logger.info("Request body limit: %d MB", max_request_bytes() // (1024 * 1024))
    media_roots = check_media_policy()  # raises, so that a bad setting stops the start-up
    if media_roots:
        logger.info("Approved media folders: %d", len(media_roots))
    else:
        logger.warning(
            "MMR_MEDIA_ROOTS is unset or empty: server-side media paths and corpus page images are not read; "
            "uploads still work."
        )

    lecture_service = None
    if os.getenv("MMR_LECTURE_ENABLED", "0") == "1":
        import asyncio

        from api.routes.lecture import set_lecture_service
        from src.lectures.http_service import LectureService, LectureSettings

        try:
            lecture_service = await asyncio.to_thread(lambda: LectureService(LectureSettings.from_env()))
            set_lecture_service(lecture_service)
            logger.info("Lecture service ready: lectures %s", lecture_service.lecture_ids)
        except Exception as exc:                          # the gateway still starts; /v1/lecture/ask answers 503 LECTURE_UNAVAILABLE
            logger.error("Lecture service NOT available: %s", exc)

    yield

    if lecture_service is not None:
        lecture_service.close()
    logger.info("Shutting down API Gateway. Preserving external model services.")
    global_admission_controller.shutdown()


app = FastAPI(
    title="Multimodal AI Search Agent Production API",
    description=(
        "Industrial-grade HTTP Serving Gateway for Bounded Multimodal Search Agent.\n"
        "Features bounded concurrency, admission backpressure, request-level deadlines, "
        "verified citation invariants, typed safe abstentions, and Prometheus observability."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS Configuration (MMR_CORS_ORIGINS; a wildcard origin never carries credentials)
app.add_middleware(CORSMiddleware, **cors_settings())

# Refuse oversized bodies before they are read (MMR_MAX_REQUEST_MB)
app.add_middleware(BodySizeLimitMiddleware)

# Request ID & Observability Middleware
app.add_middleware(RequestContextMiddleware)

# With no API key, serve this machine only (outermost, so it runs first)
app.add_middleware(LocalOnlyWithoutKeysMiddleware)

# Exception Handlers
register_exception_handlers(app)

# Mount Routes
app.include_router(health_router)
app.include_router(search_router, dependencies=[Depends(require_api_key)])
app.include_router(operator_trace_router)
if os.getenv("MMR_LECTURE_ENABLED", "0") == "1":          # off by default: a gateway started without it has no lecture route
    from api.routes.lecture import router as lecture_router

    app.include_router(lecture_router, dependencies=[Depends(require_api_key)])


@app.get(
    "/metrics",
    summary="Prometheus Metrics Endpoint",
    description="Exposes Prometheus-formatted operational metrics (request counts, outcomes, latency histograms, agent usage).",
    tags=["Observability"],
    dependencies=[Depends(require_api_key)],
)
async def metrics_endpoint() -> Response:
    content = metrics_registry.to_prometheus_text(
        active_requests=global_admission_controller.requests_active,
        backend_executions_active=global_admission_controller.backend_executions_active,
        timed_out_backend_executions_active=global_admission_controller.timed_out_backend_executions_active,
        queued_requests=global_admission_controller.queued_requests,
    )
    return Response(content=content, media_type="text/plain; version=0.0.4")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, log_level="info")
