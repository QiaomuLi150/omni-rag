"""The Federated MVP v0 app: its own FastAPI application, never the :8000 gateway.

``create_app()`` is a factory so that importing this module reads no settings and opens no connection.  It wires the gateway's existing protections around ``/v1/omni/*``: the request-id and deadline
middleware, the body-size limit, CORS, the typed error handlers, the bounded admission controller and the API-key dependency.  Start it on a free port of its own::

    python -m api.omni_app --port 8010          # a port is required; 8000-8004 and the Qdrant ports are refused
    uvicorn api.omni_app:create_app --factory --port 8010

Authentication is the gateway's: with no ``MMR_API_KEYS`` / ``MMR_API_KEYS_FILE`` the app is OPEN (``GET /v1/omni/capabilities`` reports which).  ``MMR_OMNI_REQUIRE_AUTH=1`` (or
``create_app(require_auth=True)``) refuses to build the app without a key.  The lecture backend is configured only when ``MMR_LECTURE_ENABLED=1``, as on the gateway.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from api.admission import global_admission_controller
from api.errors import register_exception_handlers
from api.middleware import RequestContextMiddleware
from api.observability import metrics_registry
from api.routes.omni import LectureExecutor, LiveExecutor, MultiExecutor, OmniRuntime, build_multi_runner, router as omni_router
from src.omni.recorder import RecorderHub
from api.security import (
    BodySizeLimitMiddleware, LocalOnlyWithoutKeysMiddleware, auth_configured, auth_enabled, cors_settings, require_api_key,
)

logger = logging.getLogger("api.omni_app")
REFUSED_PORTS = {8000, 8001, 8002, 8003, 8004, 8011, 6333, 6334}          # the live gateway, the shared model services and Qdrant


def create_app(*, executors: Optional[Dict[str, Any]] = None, load_env: bool = True, require_auth: Optional[bool] = None) -> FastAPI:
    """``executors`` (tests) replaces the production backends; ``load_env=False`` leaves ``os.environ`` alone."""
    if load_env:
        from api.outbound_guard import install_from_env
        from src.runtime_config import load_runtime_env

        load_runtime_env()
        install_from_env()                                              # an isolated test app may reach only the loopback ports it was budgeted for
        from src.omni.asr_guard import install_from_env as install_asr_guard
        from src.omni.media import require_roots_from_env

        require_roots_from_env()                                        # MMR_OMNI_REQUIRE_MEDIA_ROOTS=1: no explicit media root, no start
        install_asr_guard()                                             # MMR_OMNI_ASR_FAIL_CLOSED=1: the Whisper fallback raises instead of loading a model
    if require_auth is None:
        require_auth = os.getenv("MMR_OMNI_REQUIRE_AUTH", "0") == "1"
    if auth_configured() and not auth_enabled():
        raise RuntimeError("MMR_API_KEYS / MMR_API_KEYS_FILE is set but no key could be loaded")
    if require_auth and not auth_enabled():
        raise RuntimeError("authentication is required (MMR_OMNI_REQUIRE_AUTH / require_auth) but no API key is configured (MMR_API_KEYS or MMR_API_KEYS_FILE)")

    if executors is None:
        runtime = OmniRuntime({})
        runtime.executors["live"] = LiveExecutor(recorder=RecorderHub.from_env() if os.getenv("MMR_OMNI_RECORD_DIR") else None)
        if os.getenv("MMR_LECTURE_ENABLED", "0") == "1":
            runtime.executors["lecture"] = LectureExecutor(lambda: runtime.lecture_service)
        if os.getenv("MMR_OMNI_MULTI_ENABLED", "0") == "1":
            runtime.executors["multi"] = MultiExecutor(lambda: runtime.multi_runner)
    else:
        runtime = OmniRuntime(executors)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Federated Omni MVP v0 starting; backends configured: %s; API key required: %s", list(runtime.available()), auth_enabled())
        from src.omni import parity

        cfg = parity.describe()
        logger.info("omni configuration %s: %s; applied=%s explicit_overrides=%s effective=%s", cfg["config_id"], cfg["note"], cfg["applied"], cfg["explicit_overrides"], cfg["effective"])
        if cfg["drift_from_record"]:
            logger.warning("omni configuration differs from its launch record: %s", cfg["drift_from_record"])
        if not auth_enabled():
            logger.warning("API key authentication is OFF on the omni app: only requests from this machine are answered, unless MMR_ALLOW_UNAUTHENTICATED_NETWORK=1")
        from api.routes.omni import scrub

        # Keep the required path-scrub readiness hook, but do not run it
        # through the event-loop default executor.  ``scrub`` is deliberately
        # lightweight; the optional SearchAgent/transformers stack is lazy and
        # must not be imported as an ASGI startup side effect.
        scrub({})
        if executors is None and "lecture" in runtime.executors:
            from src.lectures.http_service import LectureService, LectureSettings

            try:
                runtime.lecture_service = await asyncio.to_thread(lambda: LectureService(LectureSettings.from_env()))
            except Exception as exc:                                    # the app still starts; lecture requests answer 503 LECTURE_UNAVAILABLE
                logger.error("Lecture service NOT available: %s", exc)
        if executors is None and "multi" in runtime.executors and runtime.lecture_service is None and os.getenv("MMR_OMNI_MULTI_FIXTURE_LECTURE_ROOT"):
            from src.omni.fixture_lecture import FixtureLectureService

            try:                                                        # a verified local fixture course stands in for the lecture backend (never for the MIT lectures)
                runtime.lecture_service = await asyncio.to_thread(FixtureLectureService.from_env)
                logger.info("fixture lecture backend: %s", runtime.lecture_service.lecture_ids)
            except Exception as exc:
                logger.error("Fixture lecture backend NOT available: %s", exc)
        if executors is None and "multi" in runtime.executors:
            runtime.multi_runner = await asyncio.to_thread(build_multi_runner, runtime)
            logger.info("multi-channel workflow: channels %s", sorted(getattr(runtime.multi_runner, "channels", {}) or []))
        yield
        if runtime.lecture_service is not None:
            runtime.lecture_service.close()
        global_admission_controller.shutdown()

    app = FastAPI(title="Omni-RAG Federated MVP v0", version="0.0.1", lifespan=lifespan, docs_url="/docs", redoc_url=None, openapi_url="/openapi.json",
                  description="One backend per request (live gateway controller or lecture pipeline), one response envelope. Cross-backend retrieval and evidence fusion are NOT implemented.")
    app.state.omni = runtime
    app.add_middleware(CORSMiddleware, **cors_settings())
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(LocalOnlyWithoutKeysMiddleware)
    register_exception_handlers(app)
    app.include_router(omni_router, dependencies=[Depends(require_api_key)])

    @app.get("/metrics", tags=["Observability"], dependencies=[Depends(require_api_key)])
    async def metrics_endpoint() -> Response:
        content = metrics_registry.to_prometheus_text(
            active_requests=global_admission_controller.requests_active, backend_executions_active=global_admission_controller.backend_executions_active,
            timed_out_backend_executions_active=global_admission_controller.timed_out_backend_executions_active, queued_requests=global_admission_controller.queued_requests)
        return Response(content=content, media_type="text/plain; version=0.0.4")

    return app


def main(argv: Optional[list] = None) -> int:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    if a.port in REFUSED_PORTS:
        ap.error(f"port {a.port} belongs to the live gateway, a shared model service or Qdrant; choose another")
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
