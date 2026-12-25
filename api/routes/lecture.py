"""POST /v1/lecture/ask: the lecture pipeline (retrieval over the isolated lecture index, evidence packing, Qwen, optional native MiniCPM-o audio-video) behind the gateway's own mechanisms.

Mounted only when ``MMR_LECTURE_ENABLED=1`` (api/main.py), so a gateway started without it behaves exactly as before.  Admission (bounded active + queued, HTTP 429), the request deadline (HTTP 504),
the request-id middleware, the API-key dependency, media validation (``request_media``) and the typed error handlers are the existing ones; this module only wires them.

Typed errors: 400 INVALID_REQUEST, 422 UNSUPPORTED_MEDIA (with the media error code), 429 ADMISSION_REJECTED, 503 DEPENDENCY_UNAVAILABLE (a model service that is needed and cannot answer: embedding, frame
verification, or the reader when no fallback recovered it, with the failures and call counts in ``details``), 503 LECTURE_UNAVAILABLE (service not configured), 504 DEPENDENCY_TIMEOUT (the reader timed out) or
REQUEST_DEADLINE_EXCEEDED, 500 EXCLUDED_INTERVAL_VIOLATION (prohibited material was about to be delivered: nothing was sent to any model and nothing is returned).  A permitted fallback (native audio-video
unavailable or too short, answered from text + frames) is a normal 200 with the fallback and the modalities actually delivered named in ``fallbacks`` and ``modalities``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, field_validator

from api.admission import global_admission_controller
from api.errors import AppError, DeadlineExceededError, DependencyTimeoutError, DependencyUnavailableError, InvalidRequestError
from src.gateway.base import ModelUnavailableError
from src.gateway.request_media import AttachmentError, MediaSettings, RequestMedia
from src.lectures.http_service import BadUserImage, ExclusionViolation, LectureService, LectureUnavailable, ReaderFailed

router = APIRouter(prefix="/v1", tags=["Lecture"])

_service: Optional[LectureService] = None


def set_lecture_service(service: Optional[LectureService]) -> None:
    global _service
    _service = service


def get_lecture_service() -> Optional[LectureService]:
    return _service


class UnsupportedMediaError(AppError):
    def __init__(self, code: str, message: str):
        super().__init__(message=message, error_code="UNSUPPORTED_MEDIA", status_code=422, details={"media_error": code})


class LectureAskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The question")
    image: Optional[str] = Field(default=None, description="Optional user image: base64, a data URI, or a server file under MMR_MEDIA_ROOTS. It takes part in retrieval and goes to the reader.")
    lectures: Optional[List[str]] = Field(default=None, description="Restrict to these served lectures (default: all served)")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Query must contain at least one non-whitespace character")
        return s


def _work(service: LectureService, body: LectureAskRequest, request_id: str) -> Dict[str, Any]:
    """The synchronous worker (runs on the admission executor)."""
    data = None
    if body.image is not None and body.image.strip():
        try:
            with RequestMedia(MediaSettings.from_env()) as media:
                item = media.add("image", body.image)
                data = item.read_bytes() if item else None
        except AttachmentError as exc:
            raise UnsupportedMediaError(exc.code, exc.message) from exc
    try:
        return service.ask(body.query, data, request_id=request_id, lectures=body.lectures)
    except BadUserImage as exc:
        if exc.code == "LECTURE_NOT_SERVED":
            raise InvalidRequestError(exc.message, details={"code": exc.code}) from exc
        raise UnsupportedMediaError(exc.code, exc.message) from exc


@router.post("/lecture/ask", summary="Ask a question about the lecture corpus (text, or text + your own image)")
async def lecture_ask(body: LectureAskRequest, request: Request) -> Dict[str, Any]:
    service = get_lecture_service()
    if service is None:
        raise AppError("The lecture service is not enabled on this gateway", error_code="LECTURE_UNAVAILABLE", status_code=503)
    req_id: str = getattr(request.state, "request_id", "req_default")
    deadline_sec: float = getattr(request.state, "deadline_seconds", 60.0)
    t_enter = time.time()

    permit = await global_admission_controller.acquire(timeout_seconds=min(deadline_sec, 30.0))
    request.state.queue_wait_ms = permit.queue_wait_ms
    remaining = max(0.01, deadline_sec - (time.time() - t_enter))

    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    box: Dict[str, Any] = {}

    def _sync() -> None:
        try:
            box["result"] = _work(service, body, req_id)
        except BaseException as exc:                      # carried to the request task
            box["exc"] = exc

    async def _run() -> None:
        try:
            await loop.run_in_executor(global_admission_controller.executor, _sync)
        finally:
            permit.release()                              # the slot stays charged until the worker really finished, even after a client timeout
            done.set()

    asyncio.create_task(_run())
    t_exec = time.time()
    try:
        await asyncio.wait_for(done.wait(), timeout=remaining)
    except (asyncio.TimeoutError, TimeoutError):
        permit.mark_timed_out()
        raise DeadlineExceededError(f"Lecture request exceeded the deadline of {deadline_sec:.1f}s")
    except asyncio.CancelledError:
        permit.mark_timed_out()
        raise

    exc = box.get("exc")
    if exc is not None:
        if isinstance(exc, AppError):
            raise exc
        if isinstance(exc, ReaderFailed):
            from api.dependencies import sanitize_data_structure as _scrub

            details = _scrub({"dependency": "reasoner", "failures": exc.failures[:3], "calls_by_service": exc.calls_by_service, "fallbacks": exc.fallbacks})
            err = DependencyTimeoutError if exc.timed_out else DependencyUnavailableError
            raise err("reasoner", message="The reader could not produce an answer", details=details)
        if isinstance(exc, ModelUnavailableError):
            raise DependencyUnavailableError(dependency="ModelGateway", message=str(exc)[:300])
        if isinstance(exc, LectureUnavailable):
            raise AppError(str(exc), error_code="LECTURE_UNAVAILABLE", status_code=503)
        if isinstance(exc, ExclusionViolation):
            raise AppError("Delivered material overlapped a reviewed excluded interval; nothing is returned", error_code="EXCLUDED_INTERVAL_VIOLATION", status_code=500, details=str(exc)[:300])
        if isinstance(exc, TimeoutError):
            raise DeadlineExceededError(str(exc))
        raise exc

    result: Dict[str, Any] = box["result"]
    result["timings_ms"]["queue_wait"] = round(permit.queue_wait_ms, 2)
    result["timings_ms"]["agent_execution"] = round((time.time() - t_exec) * 1000.0, 2)
    result["timings_ms"]["total_server"] = round((time.time() - t_enter) * 1000.0, 2)
    request.state.outcome = result["outcome"]
    request.state.citation_count = len(result["citations"])
    request.state.evidence_count = len(result["evidence"]["moments"])
    request.state.usage = {"model_calls": sum(s["calls"] for s in result["calls_by_service"].values())}
    from api.dependencies import sanitize_data_structure

    return sanitize_data_structure(result)
