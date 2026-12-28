"""
Main Search Route: POST /v1/search
Integrates Bounded Admission Control, Thread Offloading, Global Deadlines,
Sanitized Public Traces, Citation Preservation, and Typed Outcomes.
"""

import asyncio
import contextlib
import inspect
import logging
import time
from typing import Any, Dict, List, Optional
import anyio
from fastapi import APIRouter, Depends, Request, status

from api.admission import AdmissionController, global_admission_controller
from api.dependencies import get_search_agent, sanitize_data_structure
from api.errors import DeadlineExceededError, DependencyUnavailableError, ForbiddenError, InvalidRequestError
from api.operator_trace import public_telemetry_projection, safe_public_code
from api.schemas import PublicTraceStep, SearchRequest, SearchResponse
from src.agent.schemas import AgentOutcome, AgentResponse
from src.agent.service import SearchAgent
from src.gateway.model_gateway import ModelUnavailableError
from src.gateway.outcomes import DEPENDENCY_FAILURE, classify
from src.search.corpus_registry import CorpusScopeError
from src.security import corpus_access
from src.security.principals import AuthError
from src.search.retrieval_errors import RetrievalUnavailableError
from src.omni.execution import ExecutionContext, ExecutionStopped

router = APIRouter(prefix="/v1", tags=["Search"])
logger = logging.getLogger(__name__)


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Execute Agent Search",
    description="Primary multimodal search agent endpoint with bounded admission control, verified citations, and typed abstentions.",
    responses={
        200: {"description": "Successful search execution (either supported answer or calibrated safe abstention)."},
        429: {"description": "Admission queue capacity or active concurrency limit exceeded."},
        503: {"description": "A critical downstream dependency (Qdrant or ModelGateway) is unavailable."},
        504: {"description": "Request processing exceeded the global deadline."},
    },
)
async def search_endpoint(
    search_req: SearchRequest,
    request: Request,
    agent: SearchAgent = Depends(get_search_agent),
) -> SearchResponse:
    req_id: str = getattr(request.state, "request_id", "req_default")
    deadline_sec: float = getattr(request.state, "deadline_seconds", 60.0)
    execution: Optional[ExecutionContext] = getattr(request.state, "execution", None)
    t_enter = time.monotonic()
    request.state.operator_trace_attempted = False
    options = search_req.request_options
    multimodal_plan = options.multi_modal_plan
    request.state.operator_trace_profile = {
        "corpus_scope": search_req.corpus_scope or "default",
        "query_length": len(search_req.query),
        "input_modalities": [
            modality for modality, present in (
                ("image", bool(search_req.image)), ("audio", bool(search_req.audio)), ("video", bool(search_req.video)),
            ) if present
        ] or ["text"],
        "retrieval_only": bool(search_req.retrieval_only),
        "document_id_count": len(search_req.document_ids or []),
        "retrieval_k": options.retrieval_k,
        "max_evidence_segments": options.max_evidence_segments,
        "requested_modalities": list(multimodal_plan.requested_modalities) if multimodal_plan else [],
        "retrieval_channels": list(multimodal_plan.retrieval_channels) if multimodal_plan else [],
    }

    # Corpus permissions, before the request takes a place in the queue or calls a model.
    allowed_collections: Optional[List[str]] = None
    if corpus_access.enabled():
        allowed_collections = _authorize_corpora(agent, search_req, request)

    # 1. Acquire Admission Permit (Bounded queue + backpressure)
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
            raise DeadlineExceededError(str(exc))
        raise InvalidRequestError(str(exc), details={"error_code": exc.code, "stage": exc.stage})
    except asyncio.CancelledError:
        if execution is not None:
            execution.cancel("client_cancelled")
            execution.terminal("cancelled_locally")
        raise

    queue_wait_ms = permit.queue_wait_ms
    request.state.queue_wait_ms = queue_wait_ms

    # Compute remaining execution deadline
    elapsed_in_queue = (time.monotonic() - t_enter)
    remaining_deadline = max(0.01, deadline_sec - elapsed_in_queue)

    # 2. Decoupled Backend Worker Execution
    # Execution permit remains charged until the synchronous worker thread actually exits
    loop = asyncio.get_running_loop()
    worker_done = asyncio.Event()
    worker_result: Optional[AgentResponse] = None
    worker_exc: Optional[BaseException] = None

    def _sync_worker():
        nonlocal worker_result, worker_exc
        try:
            with (corpus_access.reading(allowed_collections) if allowed_collections is not None
                  else contextlib.nullcontext()):
                worker_result = _execute_agent_sync(
                    agent, search_req, req_id, remaining_deadline, execution
                )
        except BaseException as e:
            worker_exc = e

    async def _run_backend_task():
        try:
            await loop.run_in_executor(global_admission_controller.executor, _sync_worker)
        finally:
            permit.release()
            worker_done.set()

    # Launch backend worker task in background
    asyncio.create_task(_run_backend_task())

    # 3. Client awaits worker task with request-level deadline
    t_agent_start = time.monotonic()
    try:
        await asyncio.wait_for(worker_done.wait(), timeout=remaining_deadline)
    except (asyncio.TimeoutError, TimeoutError):
        if execution is not None:
            execution.cancel("deadline")
            execution.terminal("deadline_exceeded")
        permit.mark_timed_out()
        raise DeadlineExceededError(f"Search execution exceeded deadline of {deadline_sec:.1f}s")
    except asyncio.CancelledError:
        if execution is not None:
            execution.cancel("client_cancelled")
            execution.terminal("cancelled_locally")
        permit.mark_timed_out()
        raise

    if worker_exc is not None:
        if isinstance(worker_exc, RetrievalUnavailableError):
            from api.errors import DependencyTimeoutError
            if execution is not None:
                execution.terminal("retrieval_failed")
            error = DependencyTimeoutError if worker_exc.timed_out else DependencyUnavailableError
            raise error(worker_exc.dependency, details=worker_exc.public_details()) from worker_exc
        if isinstance(worker_exc, ExecutionStopped):
            if execution is not None:
                execution.terminal(worker_exc.code)
            if worker_exc.code == "deadline_exceeded":
                raise DeadlineExceededError(str(worker_exc))
            raise InvalidRequestError(str(worker_exc), details={"error_code": worker_exc.code, "stage": worker_exc.stage})
        if isinstance(worker_exc, ModelUnavailableError):
            if execution is not None:
                execution.terminal("downstream_failure")
            raise DependencyUnavailableError(dependency="ModelGateway", message=str(worker_exc))
        # The controller signals an exhausted request budget with TimeoutError;
        # match on the type so the wording of its message cannot turn a 504 into a 500.
        if isinstance(worker_exc, TimeoutError) or "Deadline" in str(worker_exc) or "timeout" in str(worker_exc).lower():
            if execution is not None:
                execution.terminal("downstream_timeout")
            raise DeadlineExceededError(str(worker_exc))
        if execution is not None:
            execution.terminal("downstream_failure")
        raise worker_exc

    agent_resp = worker_result
    agent_execution_ms = (time.monotonic() - t_agent_start) * 1000.0
    total_server_ms = (time.monotonic() - t_enter) * 1000.0

    # 4. Format Public Trace (Strictly strip CoT and hidden prompts)
    public_trace: List[PublicTraceStep] = []
    if search_req.request_options.include_trace and agent_resp.trace and agent_resp.trace.steps:
        for step in agent_resp.trace.steps:
            public_trace.append(
                PublicTraceStep(
                    step=step.step,
                    action=safe_public_code(getattr(step.action, "value", step.action)) or "UNKNOWN_ACTION",
                    reason_code=safe_public_code(step.reason_code),
                    latency_ms=round(step.latency_ms, 2),
                    candidates_returned=step.candidates_returned,
                    new_evidence_count=step.new_evidence_count,
                    degraded=step.degraded,
                )
            )

    # 5. Format Evidence & Citations
    citations_data = [c.model_dump() if hasattr(c, "model_dump") else (c if isinstance(c, dict) else c.__dict__) for c in agent_resp.citations]
    evidence_data = []
    if search_req.request_options.include_evidence:
        evidence_data = [e.model_dump() if hasattr(e, "model_dump") else (e if isinstance(e, dict) else e.__dict__) for e in agent_resp.evidence]

    outcome_val = agent_resp.outcome.value if hasattr(agent_resp.outcome, "value") else str(agent_resp.outcome)
    status_val = agent_resp.status.value if hasattr(agent_resp.status, "value") else str(agent_resp.status)
    stop_val = agent_resp.stop_reason.value if hasattr(agent_resp.stop_reason, "value") else str(agent_resp.stop_reason)

    telemetry_data = agent_resp.metrics if isinstance(agent_resp.metrics, dict) else (
        agent_resp.signals if isinstance(agent_resp.signals, dict) else {}
    )
    route_val = safe_public_code(telemetry_data.get("route_selected"))
    primary_failure = safe_public_code(telemetry_data.get("primary_failure_reason"))
    outcome_class, degradations = classify(outcome_val, telemetry_data)
    # A failed dependency is not an abstention; every other result keeps the earlier meaning of the flag.
    abstained_val = outcome_class != DEPENDENCY_FAILURE and (
        outcome_val != "ANSWERED_SUPPORTED" or "abstain" in status_val.lower() or "insufficient" in status_val.lower())

    from src.gateway.reader_accounting import public_usage
    usage_dict = {
        "steps": len(agent_resp.trace.steps) if agent_resp.trace else 0,
        "tool_calls": getattr(agent_resp.metrics, "tool_calls_count", 0),
        "inspection_calls": getattr(agent_resp.metrics, "inspection_calls_count", 0),
        **public_usage(telemetry_data, agent_resp.metrics),
        "gpu_seconds": telemetry_data.get("gpu_seconds", 0.0),
    }

    # Update request state for observability logging
    request.state.outcome = outcome_val
    request.state.stop_reason = stop_val
    request.state.controller_sufficient = agent_resp.controller_sufficient
    request.state.citation_count = len(citations_data)
    request.state.evidence_count = len(evidence_data)
    request.state.usage = usage_dict
    if execution is not None:
        execution.terminal("answered" if outcome_val == "ANSWERED_SUPPORTED" else "completed_degraded")

    # Build response
    response = SearchResponse(
        request_id=req_id,
        status=status_val,
        outcome=outcome_val,
        answer=agent_resp.answer,
        abstained=abstained_val,
        outcome_class=outcome_class,
        degraded=bool(degradations),
        degradations=degradations,
        controller_sufficient=agent_resp.controller_sufficient,
        citations=citations_data,
        evidence=evidence_data,
        route=route_val,
        public_action_trace=public_trace,
        stop_reason=stop_val,
        primary_failure_reason=primary_failure,
        warnings=[str(warning) for warning in telemetry_data.get("warnings") or []],
        timings_ms={
            # Stage times first: the controller's own queue_wait_ms is always 0
            # and used to overwrite the admission wait measured here.
            **(telemetry_data.get("timings", {}) if isinstance(telemetry_data.get("timings"), dict) else {}),
            "queue_wait_ms": round(queue_wait_ms, 2),
            "agent_execution_ms": round(agent_execution_ms, 2),
            "total_server_ms": round(total_server_ms, 2),
        },
        usage=usage_dict,
        telemetry=public_telemetry_projection(telemetry_data) if telemetry_data else None,
        index_version="qdrant-production-v1",
    )

    # Scrub server filesystem paths
    sanitized_dict = sanitize_data_structure(response.model_dump())
    # The detailed record is persisted only when an operator trace path is
    # configured. The public response above receives a separate allowlist.
    request.state.operator_trace_attempted = True
    try:
        from api.operator_trace import OperatorTraceStore, build_operator_trace

        store = OperatorTraceStore.from_env()
        if store is not None:
            record = build_operator_trace(
                request_id=req_id,
                request_profile=request.state.operator_trace_profile,
                telemetry=telemetry_data,
                result={
                    "route": route_val,
                    "outcome": outcome_val,
                    "status": status_val,
                    "abstained": abstained_val,
                    "stop_reason": stop_val,
                    "primary_failure_reason": primary_failure,
                    "citation_count": len(citations_data),
                    "evidence_count": len(evidence_data),
                },
                execution_snapshot=execution.snapshot() if execution is not None else None,
                evidence_items=agent_resp.evidence,
            )
            await anyio.to_thread.run_sync(store.append, record)
    except Exception as exc:
        # Observability must not change the user's inference result. The
        # failure is visible to operators without logging request contents.
        logger.error("Operator trace persistence failed for request %s (%s)", req_id, type(exc).__name__)
    return SearchResponse(**sanitized_dict)


def _execute_agent_sync(
    agent: Any,
    search_req: SearchRequest,
    request_id: str,
    deadline_sec: float,
    execution: Optional[ExecutionContext] = None,
) -> AgentResponse:
    """Synchronous execution wrapper executed on the worker thread."""
    # Any agent that is not the real SearchAgent was injected through
    # set_search_agent() (test doubles); run it directly instead of the controller.
    if not isinstance(agent, SearchAgent):
        if execution is not None:
            execution.stop("agent_dispatch")
        return _run_injected_agent(agent, search_req, request_id, deadline_sec)

    # In production, route all requests through the unified ProductionMultimodalController
    if execution is not None:
        execution.stop("agent_dispatch")
    from src.gateway.production_controller import get_production_controller
    controller = get_production_controller()
    try:
        return controller.execute(
            query=search_req.query,
            corpus_scope=search_req.corpus_scope,
            document_ids=search_req.document_ids,
            image=search_req.image,
            audio=search_req.audio,
            video=search_req.video,
            filters=search_req.filters,
            source_context=search_req.source_context,
            retrieval_only=search_req.retrieval_only,
            custom_deadline_seconds=deadline_sec,
            request_id=request_id,
            execution=execution,
            reranker_bypass_mode=search_req.request_options.reranker_bypass_mode,
            enable_adaptive_k=search_req.request_options.enable_adaptive_k,
            enable_page_expansion=search_req.request_options.enable_page_expansion,
            retrieval_k=search_req.request_options.retrieval_k,
            max_evidence_segments=search_req.request_options.max_evidence_segments,
            enable_audio_adaptive_budget=search_req.request_options.enable_audio_adaptive_budget,
            prefer_retrieved_audio_for_reader=search_req.request_options.prefer_retrieved_audio_for_reader,
            enable_context_budget=search_req.request_options.enable_context_budget,
            context_budget_mode=search_req.request_options.context_budget_mode,
            chartqa_structured_ocr_enabled=search_req.request_options.chartqa_structured_ocr_enabled,
            evidence_replay_ids=search_req.request_options.evidence_replay_ids,
            multi_modal_plan=(
                search_req.request_options.multi_modal_plan.model_dump(exclude_none=True)
                if search_req.request_options.multi_modal_plan is not None else None
            ),
        )
    except CorpusScopeError as exc:
        raise InvalidRequestError(
            exc.message,
            details={"error_code": exc.code, "corpus_scope": search_req.corpus_scope},
        ) from exc


def _run_injected_agent(agent: Any, search_req: SearchRequest, request_id: str, deadline_sec: float) -> AgentResponse:
    """Run an agent installed with ``set_search_agent()`` (test doubles only; production never takes this path).

    Doubles written at different stages of the project accept one of three ``run()`` signatures. The first that the
    double's signature accepts is called, once. The call form is chosen by binding the arguments to the signature,
    not by calling and catching ``TypeError``: a ``TypeError`` raised inside ``run()`` would otherwise be taken for a
    signature mismatch, and the same request run again with other arguments.
    """
    forms = (
        {
            "query": search_req.query,
            "optional_filters": search_req.filters,
            "custom_deadline_seconds": deadline_sec,
            "reranker_bypass_mode": search_req.request_options.reranker_bypass_mode,
        },
        {"query": search_req.query, "filters": search_req.filters, "agent_run_id": request_id, "deadline_sec": deadline_sec},
        {"query": search_req.query},
    )
    try:
        signature = inspect.signature(agent.run)
    except (TypeError, ValueError):  # no introspectable signature: keep the first form
        return agent.run(**forms[0])
    for kwargs in forms:
        try:
            signature.bind(**kwargs)
        except TypeError:
            continue
        return agent.run(**kwargs)
    raise TypeError(f"{type(agent).__name__}.run() accepts none of the supported call forms")


def _authorize_corpora(agent: SearchAgent, search_req: SearchRequest, request: Request) -> List[str]:
    """The collections this caller's request may read; 403 when it asks for anything else."""
    from src.gateway.production_controller import get_production_controller

    principal = getattr(request.state, "principal", None)
    if principal is None:  # a route mounted without authentication must not search
        raise ForbiddenError("This request has no authenticated caller")
    try:
        named = corpus_access.check_request(principal, search_req)
    except AuthError as exc:
        raise ForbiddenError(str(exc)) from exc
    registry = get_production_controller().corpus_registry
    collections: List[str] = []
    for scope_id in named:
        try:
            spec = registry.resolve(scope_id)
        except CorpusScopeError as exc:
            raise ForbiddenError("No access to the requested corpus") from exc
        collections += [name for name in (spec.collection_name, spec.collection_alias) if name]
    return collections
