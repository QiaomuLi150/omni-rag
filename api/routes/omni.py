"""POST /v1/omni/ask: the Federated MVP v0 front door.

One request goes to ONE existing backend (the live gateway controller behind ``/v1/search``, or the lecture pipeline behind ``/v1/lecture/ask``) chosen by ``src.omni.dispatch.decide``; the answer
comes back in the unified envelope of ``src.omni.evidence`` with the backend's own output kept in ``native``.  Admission control (bounded active + queued, 429), the request deadline (504), the
request-id middleware, the API-key dependency, media validation and the typed error handlers are the existing ones (``api.omni_app`` mounts them).

Typed errors: 422 from the planner or the dispatch table (UNSUPPORTED_INPUT_COMBINATION, INPUT_NOT_USABLE, UNSUPPORTED_OPTION, CONFLICTING_TARGETS, INVALID_REQUEST), 503 AV_JOINT_UNAVAILABLE or
BACKEND_UNAVAILABLE (the chosen backend is not configured on this app), the backend's own mapped errors (429/503/504/422/500) with ``details.backend`` and ``details.dispatch``, and
BACKEND_REPORTED_FAILURE (422 when the backend blames the request, 502 otherwise) when a backend finishes with outcome FAILED: a failed request is never returned as a 200.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.admission import global_admission_controller
from api.errors import AppError, DeadlineExceededError, DependencyTimeoutError, DependencyUnavailableError, InvalidRequestError
from api.security import auth_enabled, max_request_bytes
from src.gateway.omni_inputs import InputRejected
from src.omni import SYSTEM_LABEL
from src.omni.dispatch import ALL_BACKENDS, BACKEND_UNAVAILABLE, MULTI, V0_ACCEPTS, OmniQuery, decide
from src.omni.evidence import UnifiedResponse, normalise_lecture_response, normalise_live_response
from src.gateway.request_limits import ContextBudgetMode, DocumentIds, EvidenceSegments, RerankerBypassMode, RetrievalK, bounded_mapping
from src.omni.media import KINDS as MEDIA_KINDS, MediaCoverageError, approved_roots, check_request_media
from src.omni.recorder import RecorderHub
from src.omni.execution import ExecutionContext, ExecutionStopped
from api.sanitize import sanitize_data_structure

router = APIRouter(prefix="/v1/omni", tags=["Omni (Federated MVP v0)"])


def scrub(data: Any) -> Any:
    """Server-path scrubbing without importing the optional search stack."""
    return sanitize_data_structure(data)

NOT_SUPPORTED = ["cross-backend retrieval beyond the named channels (document, lecture, av); channels requests take text plus one image or video and/or one audio (audio_role sound|speech), see src.omni.query_plan",
                 "several attachments of the same kind, or a video with a separate audio (except the experimental_mixed probe on the live backend)",
                 "a joint audio-video answer (AV_JOINT is not validated; the live MINICPM_AV route sends frames only)", "audio_offset_ms, answer_mode other than auto, allow_fallback",
                 "routing a request to a backend from its query text"]


def media_gate(q: OmniQuery) -> List[Dict[str, Any]]:
    """Fail-closed media-root coverage, before a backend slot is taken or a model is called: every server-path attachment must exist, be readable and lie inside the APPROVED roots (``MMR_MEDIA_ROOTS``).
    With ``MMR_MEDIA_ROOTS`` unset this gate is skipped: no folder is approved, so the backend itself refuses every server path.  ``MMR_OMNI_REQUIRE_MEDIA_ROOTS=1`` refuses to start without the setting."""
    if os.environ.get("MMR_MEDIA_ROOTS") is None:
        return []
    try:
        return check_request_media({k: getattr(q, k) for k in MEDIA_KINDS}, approved_roots())
    except MediaCoverageError as exc:
        raise AppError(exc.message, error_code=exc.code, status_code=exc.status, details=exc.details) from exc


def floor_inputs(q: OmniQuery) -> Optional[Dict[str, Any]]:
    """The relevance floor that applies to this request's corpus scope (registry ``min_relevance``, or the ``MMR_RELEVANCE_FLOOR`` override) for the record only; the controller applies its own policy."""
    override = os.environ.get("MMR_RELEVANCE_FLOOR", "").strip()
    try:
        if override:
            v = float(override)
            return {"value": v if v > 0 else None, "source": "env MMR_RELEVANCE_FLOOR"}
        if q.corpus_scope:
            from src.search.corpus_registry import CorpusRegistry

            return {"value": CorpusRegistry.from_default().get_registered(q.corpus_scope).min_relevance, "source": f"registry scope {q.corpus_scope}"}
    except Exception:                                            # a record-only lookup must never fail a request
        return None
    return None


class OmniRequestOptions(BaseModel):
    """The live controller's per-request options; an unknown option is an error, never ignored."""

    model_config = ConfigDict(extra="forbid")
    reranker_bypass_mode: RerankerBypassMode = "off"
    enable_adaptive_k: bool = False
    enable_page_expansion: bool = False
    retrieval_k: RetrievalK = None
    max_evidence_segments: EvidenceSegments = None
    enable_context_budget: Optional[bool] = None
    context_budget_mode: ContextBudgetMode = None
    chartqa_structured_ocr_enabled: bool = False


class ChannelSpec(BaseModel):
    """One authorised retrieval channel of a multi-channel request.  The list of these IS the authorisation: a channel that is not listed is not searched."""

    model_config = ConfigDict(extra="forbid")
    channel: Literal["document", "lecture", "av"]
    corpus_scope: Optional[str] = Field(default=None, min_length=1, max_length=128, description="document channel: the corpus scope to search (must be authorised on this app)")
    lectures: Optional[List[str]] = Field(default=None, description="lecture channel: the lectures to search (omitted = all served)")
    corpus: Optional[str] = Field(default=None, min_length=1, max_length=128, description="av channel (M5-A): the ingested audio/video corpus to search (must be configured on this app and its scopes held by the app's principal)")
    quota: Optional[int] = Field(default=None, ge=1, le=12, description="most candidates this channel contributes to fusion")

    @model_validator(mode="after")
    def _own_fields_only(self) -> "ChannelSpec":
        if self.channel == "document" and (self.lectures is not None or self.corpus is not None):
            raise ValueError("the document channel takes corpus_scope, not lectures or corpus")
        if self.channel == "lecture" and (self.corpus_scope is not None or self.corpus is not None):
            raise ValueError("the lecture channel takes lectures, not corpus_scope or corpus")
        if self.channel == "av" and (self.corpus_scope is not None or self.lectures is not None):
            raise ValueError("the av channel takes corpus, not corpus_scope or lectures")
        return self


class OmniAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", max_length=2000, description="the question; may be empty ONLY when an image, audio or video is attached (then the attachment is the query)")
    image: Optional[str] = Field(default=None, description="base64, data URI, or a server file under MMR_MEDIA_ROOTS")
    audio: Optional[str] = None
    video: Optional[str] = None
    corpus_scope: Optional[str] = Field(default=None, min_length=1, max_length=128, description="live backend only")
    document_ids: DocumentIds = Field(default=None, description="live backend only")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="live backend only")
    source_context: Optional[Dict[str, Any]] = Field(default=None, description="live backend only; evidence supplied with the request, never answers or qrels")
    retrieval_only: bool = Field(default=False, description="live backend only")
    request_options: Optional[OmniRequestOptions] = Field(default=None, description="live backend only")
    lectures: Optional[List[str]] = Field(default=None, description="selects the lecture backend; the lectures to search (empty list = all served)")
    channels: Optional[List[ChannelSpec]] = Field(default=None, max_length=3, description="M4: the retrieval channels this ONE request is authorised to use; selects the multi-channel workflow (text question only)")
    backend: Literal["auto", "live", "lecture", "multi"] = "auto"
    answer_mode: str = "auto"
    allow_fallback: bool = False
    audio_offset_ms: Optional[int] = None
    audio_role: Optional[Literal["sound", "speech"]] = Field(default=None, description="M5-B, channels requests: how an attached audio is used as a query: sound = similarity in the audio space (default), speech = a spoken question, transcribed (bounded, typed errors)")
    read_attachments: Optional[bool] = Field(default=None, description="M5-D, channels requests: also READ an attached video / sound natively (one bounded MiniCPM-o request) as content of the question, not only use it as a retrieval query. Default (null): automatic - a video or sound that comes with a text question is read; true / false force it. An image is always shown to the final reader")
    source_id: Optional[str] = Field(default=None, min_length=1, max_length=256, description="M14-E: exact catalogue asset id for source-bound av QA; not a filesystem path")
    segment_id: Optional[str] = Field(default=None, min_length=1, max_length=320, description="M14-E: exact catalogue segment id for source-bound av QA")
    experimental_mixed: bool = Field(default=False, description="PROBE: pass several attachments to the live backend; delivery is not verified")
    answer_task: Optional[Literal["document_qa", "chart_qa"]] = Field(default=None, description="optional: report a gold-blind extracted answer (answer_normalized) for this task; the returned answer is unchanged")

    @field_validator("filters", "source_context")
    @classmethod
    def _bounded_objects(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return bounded_mapping(v)

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def _query_or_attachment(self) -> "OmniAskRequest":
        if not self.query and not any((getattr(self, k) or "").strip() for k in ("image", "audio", "video")):
            raise ValueError("Query must contain at least one non-whitespace character (or attach an image, audio or video)")
        return self

    @field_validator("channels")
    @classmethod
    def _distinct_channels(cls, v):
        names = [c.channel for c in v or []]
        if len(set(names)) != len(names):
            raise ValueError("each channel may be listed once")
        return v

    def to_query(self) -> OmniQuery:
        opts = self.request_options.model_dump(exclude_unset=True) if self.request_options is not None else {}
        chans = [c.model_dump(exclude_none=True) for c in self.channels] if self.channels is not None else None
        return OmniQuery(query=self.query, image=self.image, audio=self.audio, video=self.video, corpus_scope=self.corpus_scope, document_ids=self.document_ids, filters=self.filters,
                         source_context=self.source_context, retrieval_only=self.retrieval_only, request_options=opts, lectures=self.lectures, channels=chans, backend=self.backend, answer_mode=self.answer_mode,
                         allow_fallback=self.allow_fallback, audio_offset_ms=self.audio_offset_ms, experimental_mixed=self.experimental_mixed, audio_role=self.audio_role, read_attachments=self.read_attachments,
                         source_id=self.source_id, segment_id=self.segment_id)


# ------------------------------------------------------------------------------------------------- executors
@dataclass
class Executed:
    """What an executor returns when it has more than the native backend output: ``recorder`` is the request recorder's summary (None = recorder off)."""

    native: Dict[str, Any]
    recorder: Optional[Dict[str, Any]] = None
    delivered_text: Optional[Dict[str, str]] = None          # what the reader received per evidence id; NOT serialised (used for the lexical citation check)
    reader_raw: Optional[str] = None                         # the reader's raw output


class LiveExecutor:
    """Runs the production controller exactly as ``api/routes/search.py::_execute_agent_sync`` does and returns ``AgentResponse.to_dict()`` (with the recorder summary when a ``RecorderHub`` is given)."""

    name = "live"

    def __init__(self, controller_provider: Optional[Callable[[], Any]] = None, recorder: Optional[RecorderHub] = None):
        self._provider = controller_provider or self._production_controller
        self.recorder = recorder
        self._installed: set = set()
        self._install_lock = __import__("threading").Lock()

    def _controller(self) -> Any:
        c = self._provider()
        if self.recorder is not None and id(c) not in self._installed:
            with self._install_lock:
                if id(c) not in self._installed:
                    self.recorder.install(c)               # wraps this controller's own client objects once; behaviour is unchanged
                    from src.omni import evidence_adapter

                    evidence_adapter.install(c, self.recorder)        # opt-in (MMR_OMNI_EVIDENCE_ADAPTER); off by default
                    self._installed.add(id(c))
        return c

    @staticmethod
    def _production_controller() -> Any:
        from src.gateway.production_controller import get_production_controller       # imported at first use: building it opens the service clients

        return get_production_controller()

    def run(self, q: OmniQuery, request_id: str, deadline_s: float, execution: Optional[ExecutionContext] = None) -> Any:
        if execution is not None:
            execution.stop("live_backend")
        rec = self.recorder.begin(request_id) if self.recorder is not None else None
        try:
            native = self._run(q, request_id, deadline_s, execution=execution)
        except BaseException as exc:
            if rec is not None:
                exc.omni_recorder = self.recorder.end(rec)                   # type: ignore[attr-defined]
            raise
        if rec is None:
            return native
        delivered, raw = rec.delivered_text(), rec.reader_raw()
        return Executed(native, self.recorder.end(rec), delivered, raw)

    def _run(self, q: OmniQuery, request_id: str, deadline_s: float, execution=None) -> Dict[str, Any]:
        from src.search.corpus_registry import CorpusScopeError

        o = OmniRequestOptions(**q.request_options)
        try:
            resp = self._controller().execute(
                query=q.query, corpus_scope=q.corpus_scope, document_ids=q.document_ids, image=q.image or None, audio=q.audio or None, video=q.video or None, filters=q.filters,
                source_context=q.source_context, retrieval_only=q.retrieval_only, custom_deadline_seconds=deadline_s, request_id=request_id, execution=execution, reranker_bypass_mode=o.reranker_bypass_mode,
                enable_adaptive_k=o.enable_adaptive_k, enable_page_expansion=o.enable_page_expansion, retrieval_k=o.retrieval_k, max_evidence_segments=o.max_evidence_segments,
                enable_context_budget=o.enable_context_budget, context_budget_mode=o.context_budget_mode, chartqa_structured_ocr_enabled=o.chartqa_structured_ocr_enabled)
        except CorpusScopeError as exc:
            raise InvalidRequestError(exc.message, details={"error_code": exc.code, "corpus_scope": q.corpus_scope}) from exc
        return resp.to_dict()


class LectureExecutor:
    """Runs ``LectureService.ask`` through the lecture route's own ``_work`` (user-image validation and typed media errors) and returns the dict it serves."""

    name = "lecture"

    def __init__(self, service_provider: Callable[[], Any]):
        self._provider = service_provider

    def run(self, q: OmniQuery, request_id: str, deadline_s: float, execution: Optional[ExecutionContext] = None) -> Dict[str, Any]:         # the lecture pipeline takes no deadline: its own provider timeouts (60 s, AV 55 s) apply
        if execution is not None:
            execution.stop("lecture_backend")
        from api.routes.lecture import LectureAskRequest, _work

        service = self._provider()
        if service is None:
            raise AppError("The lecture service is not enabled on this app", error_code="LECTURE_UNAVAILABLE", status_code=503)
        return _work(service, LectureAskRequest(query=q.query, image=q.image or None, lectures=q.lectures), request_id)


class MultiExecutor:
    """Runs the multi-channel workflow (``src.omni.multichannel``) for a request that names its channels.  The runner is built when the app starts (it needs the live executor and, if enabled, the lecture service)."""

    name = "multi"

    def __init__(self, runner_provider: Callable[[], Any]):
        self._provider = runner_provider

    def run(self, q: OmniQuery, request_id: str, deadline_s: float, execution: Optional[ExecutionContext] = None) -> Dict[str, Any]:
        if execution is not None:
            execution.stop("multi_backend")
        runner = self._provider()
        if runner is None:
            raise AppError("The multi-channel workflow is not available on this app (no channel is configured)", error_code="BACKEND_UNAVAILABLE", status_code=503)
        attached = q.attached()
        if not attached:
            return runner.run(q.query, list(q.channels or []), request_id, deadline_s, execution=execution, source_binding=q.source_binding())
        from src.gateway.request_media import MediaSettings, RequestMedia
        from src.omni.query_plan import QueryInputs

        with RequestMedia(MediaSettings.from_env()) as media:                  # the existing validation (limits, kind sniffing, approved folders, no remote URLs); temp files are removed on exit
            inputs = QueryInputs.from_request(q.query, q.image, q.audio, q.video, q.audio_role, media, q.read_attachments)
            return runner.run(q.query, list(q.channels or []), request_id, deadline_s, inputs=inputs, execution=execution, source_binding=q.source_binding())


def build_multi_runner(runtime: "OmniRuntime") -> Optional[Any]:
    """The production wiring: the document channel runs the app's own live executor in ``retrieval_only`` mode over the scopes in ``MMR_OMNI_MULTI_DOC_SCOPES`` (comma list; empty = every document scope is
    refused), the lecture channel searches the lecture service's retriever, the observer is the isolated MiniCPM-o stage over the lecture service's AV endpoint (absent = transcript fallback), the final reader is
    Qwen through the gateway's ``VLLMProvider`` at ``GENERATION_SERVICE_URL``.  A channel whose backend is not configured is simply absent: the plan then reports it as not configured."""
    from src.omni import multichannel as mc
    from src.omni.channels import DocumentChannel, LectureChannel

    channels: Dict[str, Any] = {}
    live = runtime.executors.get("live")
    scopes = [x.strip() for x in os.environ.get("MMR_OMNI_MULTI_DOC_SCOPES", "").split(",") if x.strip()]
    if live is not None:
        def run_retrieval(query: str, scope: str, deadline_s: float, request_id: str, opts: Dict[str, Any], attachments: Optional[Dict[str, Any]] = None) -> Any:
            return live.run(OmniQuery(query=query, corpus_scope=scope, retrieval_only=True, request_options=opts, image=(attachments or {}).get("image")), request_id, deadline_s)

        channels["document"] = DocumentChannel(run_retrieval, scopes)
    svc = runtime.lecture_service
    observer = None
    if svc is not None:
        channels["lecture"] = LectureChannel(lambda: runtime.lecture_service)
        observer = (mc.LectureObserver(lambda: runtime.lecture_service, clip_mode=os.environ.get("MMR_OMNI_OBSERVER_CLIP", "transcript_aware"), prompt_mode=os.environ.get("MMR_OMNI_OBSERVER_PROMPT", "describe"),
                                       ablate=os.environ.get("MMR_OMNI_OBSERVER_ABLATE") or None) if getattr(svc, "av_transport", None) is not None else None)
    provider = getattr(svc, "provider", None)
    if provider is None and (channels or os.environ.get("MMR_OMNI_AV_CORPORA")):
        from src.gateway.vllm_provider import VLLMProvider

        provider = VLLMProvider(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), max_retries=0, resend_on_500=False)
    av_observer = None
    from src.omni.av_wiring import build_av_stack

    av = build_av_stack(provider)                           # M5-A: the generic audio/video channel; None when no corpus is configured (MMR_OMNI_AV_CORPORA)
    if av is not None:
        channels["av"], av_observer = av
    if not channels:
        return None
    from src.omni.query_plan import QueryEncoder

    transcriber = None
    if os.environ.get("MMR_OMNI_QUERY_ASR", "0") == "1":                      # spoken questions: the project's own ASR path, only when the operator turns it on
        from src.omni.av_wiring import SrcAudioTranscriber

        transcriber = SrcAudioTranscriber()
    embedders = getattr(channels.get("av"), "emb", None)
    encoder = QueryEncoder(embedders, transcriber, trace_dir=(os.environ.get("MMR_OMNI_QUERY_TRACE_DIR") or None))
    # M12 current production path: enable the already-implemented deterministic
    # arithmetic and typed-attribution checks.  The bare MultiConfig defaults
    # remain legacy-selectable for historical replays and offline A/B tests.
    config = production_multi_config()
    return mc.MultiChannelRunner(channels, observer, _audited_reader(provider), config, av_observer=av_observer, query_encoder=encoder)


def production_multi_config() -> Any:
    """The policy activation point for normal Omni multi-channel serving.

    Keeping this small factory explicit lets offline tests verify the serving
    profile without constructing providers or touching a shared service.
    """
    from src.omni import multichannel as mc

    return mc.MultiConfig(guard_derived_figures=True, guard_typed_attribution=True,
                          native_inference_mode=os.environ.get("MMR_OMNI_NATIVE_INFERENCE_MODE", "legacy"),
                          native_direct_enabled=os.environ.get("MMR_OMNI_NATIVE_DIRECT", "0") == "1",
                          require_native_observer=os.environ.get("MMR_OMNI_AV_REQUIRE_NATIVE", "0") == "1")


def _audited_reader(provider):
    from src.omni.qwen_reader import AuditedQwenReader, deployment_from_config

    try:
        dep = deployment_from_config()
    except Exception:                                 # a missing config only costs the deployment record, never the answer
        dep = {}
    return AuditedQwenReader(provider, 420, dep)


def map_backend_exception(exc: BaseException) -> BaseException:
    """The HTTP errors the existing routes give these failures (search.py and lecture.py), so the omni route answers the same way."""
    from src.gateway.base import ModelUnavailableError
    from src.lectures.http_service import ExclusionViolation, LectureUnavailable, ReaderFailed
    from src.search.retrieval_errors import RetrievalUnavailableError

    if isinstance(exc, RetrievalUnavailableError):
        return (DependencyTimeoutError if exc.timed_out else DependencyUnavailableError)(exc.dependency, details=exc.public_details())

    if isinstance(exc, AppError):
        return exc
    from src.gateway.omni_inputs import InputRejected

    if isinstance(exc, InputRejected):                                      # a typed query-input refusal (M5-B): nothing was retrieved
        return AppError(str(exc), error_code=exc.error_code, status_code=exc.status, details=scrub(exc.to_dict()))
    if isinstance(exc, ReaderFailed):
        details = scrub({"dependency": "reasoner", "failures": exc.failures[:3], "calls_by_service": exc.calls_by_service, "fallbacks": exc.fallbacks})
        return (DependencyTimeoutError if exc.timed_out else DependencyUnavailableError)("reasoner", message="The reader could not produce an answer", details=details)
    if isinstance(exc, ModelUnavailableError):
        return DependencyUnavailableError(dependency="ModelGateway", message=str(exc)[:300])
    if isinstance(exc, LectureUnavailable):
        return AppError(str(exc), error_code="LECTURE_UNAVAILABLE", status_code=503)
    if isinstance(exc, ExclusionViolation):
        return AppError("Delivered material overlapped a reviewed excluded interval; nothing is returned", error_code="EXCLUDED_INTERVAL_VIOLATION", status_code=500, details=str(exc)[:300])
    if isinstance(exc, TimeoutError) or "Deadline" in str(exc):
        return DeadlineExceededError(str(exc))
    return exc


class OmniRuntime:
    """The executors one app serves (a backend that is absent answers 503 BACKEND_UNAVAILABLE)."""

    def __init__(self, executors: Dict[str, Any]):
        self.executors = {k: v for k, v in executors.items() if v is not None}
        self.lecture_service: Any = None
        self.multi_runner: Any = None

    def available(self) -> tuple:
        return tuple(b for b in ALL_BACKENDS if b in self.executors)


def _with_provenance(exc: AppError, decision: Dict[str, Any], recorder: Optional[Dict[str, Any]] = None) -> AppError:
    exc.details = {"backend": decision["backend"], "dispatch": decision, "backend_details": exc.details}
    if recorder is not None:
        exc.details["recorder"] = recorder
    return exc


def _recorder_on(runtime: "OmniRuntime") -> bool:
    ex = runtime.executors.get("live")
    return getattr(ex, "recorder", None) is not None


# ------------------------------------------------------------------------------------------------- routes
@router.get("/capabilities", summary="What this app serves and what it does not (no backend call)")
async def capabilities(request: Request) -> Dict[str, Any]:
    runtime: OmniRuntime = request.app.state.omni
    runner = runtime.multi_runner
    av_observer = getattr(runner, "av_observer", None) if runner is not None else None
    if av_observer is not None and hasattr(av_observer, "readiness"):
        av_readiness = av_observer.readiness()
    elif os.environ.get("MMR_OMNI_AV_CORPORA"):
        av_readiness = {"ready": False, "required_modes": [], "configured": {}, "missing": [{"mode": "unknown", "code": "AV_RUNNER_NOT_INITIALIZED", "reason": "the configured AV runner has not initialized"}], "real_endpoint": False}
    else:
        av_readiness = {"ready": True, "required_modes": [], "configured": {}, "missing": [], "real_endpoint": False}
    return {"system": SYSTEM_LABEL, "backends_configured": list(runtime.available()), "v0_backend_accepts": {b: [list(t) for t in V0_ACCEPTS[b]] for b in ALL_BACKENDS}, "not_supported": NOT_SUPPORTED,
            "media_roots": {"approved": len(approved_roots()), "explicit": os.environ.get("MMR_MEDIA_ROOTS") is not None, "gate": "server-path attachments are checked against MMR_MEDIA_ROOTS before dispatch"},
            "asr_fallback": __import__("src.omni.asr_guard", fromlist=["GUARD"]).GUARD.status(),
            "config": __import__("src.omni.parity", fromlist=["describe"]).describe(),
            "av_observer": {"readiness": av_readiness, "native_required_profile": os.environ.get("MMR_OMNI_AV_REQUIRE_NATIVE", "0") == "1"},
            "auth": {"api_key_required": auth_enabled(), "note": "an app started with no MMR_API_KEYS / MMR_API_KEYS_FILE answers only its own machine, unless MMR_ALLOW_UNAUTHENTICATED_NETWORK=1"},
            "admission": {"active": global_admission_controller.requests_active, "queued": global_admission_controller.queued_requests}, "max_request_bytes": max_request_bytes()}


@router.post("/ask", summary="Ask one backend (live gateway or lecture pipeline); Federated MVP v0")
async def omni_ask(body: OmniAskRequest, request: Request) -> Dict[str, Any]:
    runtime: OmniRuntime = request.app.state.omni
    req_id: str = getattr(request.state, "request_id", "req_default")
    deadline_sec: float = getattr(request.state, "deadline_seconds", 60.0)
    execution: Optional[ExecutionContext] = getattr(request.state, "execution", None)
    t_enter = time.monotonic()

    q = body.to_query()
    try:
        decision = decide(q)
    except InputRejected as exc:                                 # the planner's or the table's typed rejection (OmniRejected is a subclass): nothing ran and no slot was taken
        raise AppError(str(exc), error_code=exc.error_code, status_code=exc.status, details=exc.to_dict())
    d = decision.to_dict()
    executor = runtime.executors.get(decision.backend)
    if executor is None:
        raise AppError(f"The {decision.backend} backend is not configured on this app", error_code=BACKEND_UNAVAILABLE, status_code=503,
                       details={"backend": decision.backend, "dispatch": d, "configured": list(runtime.available())})
    media_report = media_gate(q)                                 # typed 422, nothing dispatched, no slot taken
    t_dispatch = time.monotonic()

    try:
        if execution is not None:
            execution.stop("admission")
            queue_timeout = min(execution.remaining, 30.0)
        else:
            queue_timeout = min(deadline_sec, 30.0)
        permit = await global_admission_controller.acquire(timeout_seconds=queue_timeout)
    except ExecutionStopped as exc:
        if execution is not None:
            execution.terminal(exc.code)
        if exc.code == "deadline_exceeded":
            raise _with_provenance(DeadlineExceededError(str(exc)), d)
        raise _with_provenance(AppError(str(exc), error_code="CANCELLED_LOCALLY", status_code=499), d)
    except asyncio.CancelledError:
        if execution is not None:
            execution.cancel("client_cancelled")
            execution.terminal("cancelled_locally")
        raise
    request.state.queue_wait_ms = permit.queue_wait_ms
    remaining = max(0.01, deadline_sec - (time.monotonic() - t_enter))

    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    box: Dict[str, Any] = {}

    def _sync() -> None:
        budget = None
        try:
            if execution is not None:
                execution.stop("backend_dispatch")
            from src.gateway.minicpm_budget import budget_scope
            with budget_scope(req_id, execution=execution, deadline_seconds=remaining) as budget:
                box["result"] = executor.run(q, req_id, remaining, execution=execution)
            box['minicpm_budget'] = budget.snapshot()
            result = box['result'].native if isinstance(box['result'], Executed) else box['result']
            if isinstance(result, dict) and isinstance(result.get('metrics'), dict):
                result['metrics']['minicpm_request_budget'] = box['minicpm_budget']
                if isinstance(result.get('signals'), dict):
                    result['signals']['minicpm_request_budget'] = box['minicpm_budget']
        except BaseException as exc:                              # carried to the request task
            from src.gateway.dispatch_fence import DispatchFenceError
            if budget is not None:
                box['minicpm_budget'] = budget.snapshot()
            if isinstance(exc, DispatchFenceError):
                exc = AppError(str(exc), error_code=exc.code, status_code=503,
                               details={'minicpm_request_budget':box.get('minicpm_budget')})
            box["exc"] = exc

    async def _run() -> None:
        try:
            await loop.run_in_executor(global_admission_controller.executor, _sync)
        finally:
            permit.release()                                      # the slot stays charged until the worker really finished, even after a client timeout
            done.set()

    asyncio.create_task(_run())
    t_exec = time.monotonic()
    try:
        await asyncio.wait_for(done.wait(), timeout=remaining)
    except (asyncio.TimeoutError, TimeoutError):
        if execution is not None:
            execution.cancel("deadline")
            execution.terminal("deadline_exceeded")
        permit.mark_timed_out()
        raise _with_provenance(DeadlineExceededError(f"Omni request exceeded the deadline of {deadline_sec:.1f}s"), d)
    except asyncio.CancelledError:
        if execution is not None:
            execution.cancel("client_cancelled")
            execution.terminal("cancelled_locally")
        permit.mark_timed_out()
        raise

    exc = box.get("exc")
    if exc is not None:
        if isinstance(exc, ExecutionStopped):
            if execution is not None:
                execution.terminal(exc.code)
            if exc.code == "deadline_exceeded":
                raise _with_provenance(DeadlineExceededError(str(exc)), d)
            raise _with_provenance(AppError(str(exc), error_code="CANCELLED_LOCALLY", status_code=499), d)
        mapped = map_backend_exception(exc)
        if execution is not None:
            execution.terminal("downstream_failure")
        if isinstance(mapped, AppError):
            raise _with_provenance(mapped, d, getattr(exc, "omni_recorder", None))
        raise mapped

    t_done = time.monotonic()
    omni_timings = {"dispatch_ms": round((t_dispatch - t_enter) * 1000.0, 2), "queue_wait_ms": round(permit.queue_wait_ms, 2), "backend_wall_ms": round((t_done - t_exec) * 1000.0, 2)}
    result = box["result"]
    native, recorder = (result.native, result.recorder) if isinstance(result, Executed) else (result, None)
    delivered_text, reader_raw = (result.delivered_text, result.reader_raw) if isinstance(result, Executed) else (None, None)
    if decision.backend == MULTI:
        from src.omni.multichannel import to_unified

        unified: UnifiedResponse = to_unified(native, d, omni_timings, req_id)
    elif decision.backend == "live":
        unified = normalise_live_response(native, dispatch=d, omni_timings=omni_timings, retrieval_only=q.retrieval_only, recorder=recorder, recorder_enabled=_recorder_on(runtime),
                                           floor=floor_inputs(q), delivered_text=delivered_text, reader_raw=reader_raw, query=q.query, answer_task=body.answer_task)
    else:
        unified = normalise_lecture_response(native, dispatch=d, omni_timings=omni_timings)
    mini_budget = box.get('minicpm_budget')
    if mini_budget and (mini_budget['planned'] or mini_budget.get('model_posts')):
        from src.gateway.minicpm_budget import model_post_summary
        unified.model_calls = dict(unified.model_calls or {})
        unified.model_calls.update(minicpm_provider_calls=mini_budget['attempted'],
                                   minicpm_calls_scope='budgeted_minicpm_client_attempts',
                                   minicpm_stage_budget=mini_budget,
                                   generation_model_posts=model_post_summary(mini_budget))
    unified.media_coverage = media_report if os.environ.get("MMR_MEDIA_ROOTS") is not None else None
    omni_timings["total_ms"] = round((time.monotonic() - t_enter) * 1000.0, 2)

    request.state.outcome = unified.outcome
    request.state.citation_count = len(unified.citations)
    request.state.evidence_count = len(unified.evidence["selected_ids"])
    if execution is not None:
        execution.terminal("answered" if unified.ok else "backend_failure")
    out = scrub(jsonable_encoder(unified.to_dict()))                     # server paths are scrubbed as in the existing routes
    if not unified.ok:
        client_fault = any(e.get("client_fault") for e in unified.errors)
        raise AppError(f"The {decision.backend} backend finished with outcome {unified.outcome}", error_code="BACKEND_REPORTED_FAILURE", status_code=422 if client_fault else 502, details=out)
    return out
