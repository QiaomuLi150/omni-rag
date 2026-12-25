"""
FastAPI Middlewares:
- Request ID extraction and header injection.
- Request-level deadline propagation.
- Observability and Prometheus metrics recording.
"""

import math
import logging
import os
import re
import time
import uuid
import anyio
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from api.admission import global_admission_controller
from api.observability import log_structured_request, metrics_registry
from src.omni.execution import ExecutionContext

logger = logging.getLogger(__name__)


MAX_CLIENT_DEADLINE_SECONDS = 120.0
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def resolve_deadline(requested: Optional[str], default_seconds: float) -> float:
    """Deadline for a request: the client's wish if it is a sane number, else the default.

    A client may ask for at most MAX_CLIENT_DEADLINE_SECONDS.  Zero, negative,
    infinite or non-numeric values are ignored rather than obeyed.
    """
    if requested is None or not str(requested).strip():
        return default_seconds
    try:
        value = float(requested)
    except ValueError:
        return default_seconds
    if not math.isfinite(value) or value <= 0:
        return default_seconds
    return min(value, MAX_CLIENT_DEADLINE_SECONDS)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns unique request ID, resolves deadlines, and tracks timing."""

    async def dispatch(self, request: Request, call_next) -> Response:
        t_start = time.monotonic()
        global_admission_controller.record_http_request_start()

        # 1. Request ID Resolution
        req_id = request.headers.get("X-Request-ID")
        if not req_id or not _SAFE_REQUEST_ID.fullmatch(req_id):
            req_id = f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id

        # 2. Deadline Resolution
        # Read server default (default 60.0s), allow client override capped at 120.0s
        default_deadline = float(os.getenv("REQUEST_DEADLINE_SECONDS", "60.0"))
        client_deadline = request.headers.get("X-Request-Timeout") or request.headers.get("X-Request-Deadline")
        request.state.deadline_seconds = resolve_deadline(client_deadline, default_deadline)
        request.state.execution = ExecutionContext(req_id, request.state.deadline_seconds)

        # Placeholders for search execution metadata
        request.state.queue_wait_ms = 0.0
        request.state.outcome = None
        request.state.stop_reason = None
        request.state.controller_sufficient = None
        request.state.citation_count = 0
        request.state.evidence_count = 0
        request.state.usage = {}
        request.state.operator_trace_attempted = False
        request.state.operator_trace_profile = {}
        response_status = 500

        try:
            try:
                response = await call_next(request)
                response_status = response.status_code
            except Exception as exc:
                total_sec = time.monotonic() - t_start
                metrics_registry.record_request(
                    method=request.method,
                    path=request.url.path,
                    status_code=500,
                    duration_sec=total_sec,
                    queue_wait_sec=request.state.queue_wait_ms / 1000.0,
                )
                log_structured_request(
                    request_id=req_id,
                    method=request.method,
                    path=request.url.path,
                    status_code=500,
                    total_latency_ms=total_sec * 1000.0,
                    queue_wait_ms=request.state.queue_wait_ms,
                    # Keep request logs useful without serializing provider,
                    # query, source, or filesystem details from exceptions.
                    error=type(exc).__name__,
                )
                raise

            total_sec = time.monotonic() - t_start
            total_ms = total_sec * 1000.0

            # Inject X-Request-ID on outgoing response
            response.headers["X-Request-ID"] = req_id

            # Record metrics and structured log
            metrics_registry.record_request(
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_sec=total_sec,
                queue_wait_sec=request.state.queue_wait_ms / 1000.0,
                outcome=getattr(request.state, "outcome", None),
                stop_reason=getattr(request.state, "stop_reason", None),
                usage=getattr(request.state, "usage", None),
            )

            log_structured_request(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                total_latency_ms=total_ms,
                queue_wait_ms=request.state.queue_wait_ms,
                outcome=getattr(request.state, "outcome", None),
                stop_reason=getattr(request.state, "stop_reason", None),
                controller_sufficient=getattr(request.state, "controller_sufficient", None),
                citation_count=getattr(request.state, "citation_count", 0),
                evidence_count=getattr(request.state, "evidence_count", 0),
                usage=getattr(request.state, "usage", None),
            )

            return response
        finally:
            if request.method == "POST" and request.url.path == "/v1/search" and not getattr(request.state, "operator_trace_attempted", False):
                request.state.operator_trace_attempted = True
                try:
                    from api.operator_trace import (
                        OperatorTraceStore,
                        build_incomplete_operator_trace,
                    )

                    store = OperatorTraceStore.from_env()
                    if store is not None:
                        record = build_incomplete_operator_trace(
                            request_id=req_id,
                            request_profile=getattr(request.state, "operator_trace_profile", {}),
                            http_status=response_status,
                            execution_snapshot=(
                                request.state.execution.snapshot()
                                if getattr(request.state, "execution", None) is not None
                                else None
                            ),
                        )
                        await anyio.to_thread.run_sync(store.append, record)
                except Exception as exc:
                    logger.error("Incomplete operator trace persistence failed for request %s (%s)", req_id, type(exc).__name__)
            global_admission_controller.record_http_request_end()
