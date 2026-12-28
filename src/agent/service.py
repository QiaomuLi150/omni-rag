from __future__ import annotations

import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.gateway.base import GatewayError, ModelUnavailableError
from src.gateway.model_gateway import ModelGateway

from .branch_executor import ParallelBranchExecutor
from .controller import AgentController
from .schemas import (
    AgentActionType,
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    CorpusCapabilities,
    EvidenceCitation,
    FailureType,
    GapCategory,
    InspectionStatus,
    IntentType,
    PlannerDecision,
    RequirementStatus,
    SearchEvidence,
    StopReason,
    SubqueryBranch,
    SufficiencyAssessment,
    ToolCallRecord,
)
from .signals import (
    AgentFeatures,
    ComputeFeatures,
    EvidenceFeatures,
    FusionFeatures,
    OutcomeLabels,
    QueryFeatures,
    RerankFeatures,
    RetrievalFeatures,
    SearchExecutionSignals,
    SearchFeatures,
    ServingFeatures,
    evaluate_reranker_bypass_policy,
)
from .state import AgentState
from .tools import ToolExecutionError, ToolRegistry

logger = logging.getLogger("search_agent")

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "search_agent.yaml"


class SearchAgent:
    """
    Production-grade Bounded Multimodal Search Agent.
    Orchestrates query analysis, deterministic bounds, structured planning,
    evidence accumulation, sufficiency evaluation, grounded generation, and citation validation.
    """

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        gateway: Optional[ModelGateway] = None,
        controller: Optional[AgentController] = None,
        tool_registry: Optional[ToolRegistry] = None,
        parallel_subqueries_enabled: Optional[bool] = None,
        max_parallel_branches: Optional[int] = None,
        record_signals: Optional[bool] = None,
        enable_routing_guard: Optional[bool] = None,
        enable_requirement_coverage: Optional[bool] = None,
        enable_recovery_reachability: Optional[bool] = None,
        enable_calibrated_sufficiency: Optional[bool] = None,
        enable_derivability_awareness: Optional[bool] = None,
        enable_grounded_calculator: Optional[bool] = None,
    ):
        self.config = self._load_config(config_path or DEFAULT_CONFIG_PATH)
        self.gateway = gateway or ModelGateway(
            generation_url=os.environ.get("GENERATION_SERVICE_URL") or self.config.get("generation", {}).get("service_url", "http://127.0.0.1:8003"),
            generation_model=os.environ.get("GENERATION_MODEL_ID") or self.config.get("generation", {}).get("model"),
            timeout_sec=float(self.config.get("limits", {}).get("deadline_seconds", 20.0)),
        )
        self.controller = controller or AgentController(gateway=self.gateway)
        self.tools = tool_registry or ToolRegistry(gateway=self.gateway)

        # Limits
        limits = self.config.get("limits", {})
        hard_caps = self.config.get("hard_caps", {})
        self.max_steps = min(int(limits.get("max_steps", 5)), int(hard_caps.get("max_steps_limit", 15)))
        self.max_tool_calls = min(int(limits.get("max_tool_calls", 8)), int(hard_caps.get("max_tool_calls_limit", 25)))
        self.max_inspection_calls = int(limits.get("max_inspection_calls", 3))
        self.max_model_calls = int(limits.get("max_model_calls", 8))
        self.deadline_seconds = min(float(limits.get("deadline_seconds", 20.0)), float(hard_caps.get("deadline_seconds_limit", 60.0)))
        self.max_candidates = int(limits.get("max_candidates_in_state", 100))
        self.max_loop_count = int(limits.get("max_loop_count", 2))

        # Parallel Subquery Execution (P10A)
        par_cfg = self.config.get("parallel_execution", {})
        if parallel_subqueries_enabled is not None:
            self.parallel_subqueries_enabled = bool(parallel_subqueries_enabled)
        else:
            env_enabled = os.environ.get("PARALLEL_SUBQUERIES_ENABLED")
            if env_enabled is not None:
                self.parallel_subqueries_enabled = env_enabled.strip().lower() in ("1", "true", "yes")
            else:
                self.parallel_subqueries_enabled = bool(par_cfg.get("enabled", True))

        if max_parallel_branches is not None:
            self.max_parallel_branches = max(1, int(max_parallel_branches))
        else:
            env_max_branches = os.environ.get("MAX_PARALLEL_BRANCHES")
            if env_max_branches is not None:
                self.max_parallel_branches = max(1, int(env_max_branches))
            else:
                self.max_parallel_branches = max(1, int(par_cfg.get("max_parallel_branches", 2)))

        self.branch_executor = ParallelBranchExecutor(max_parallel_branches=self.max_parallel_branches)

        # Instrumentation Telemetry (Milestone P10B)
        env_record = os.environ.get("RECORD_SIGNALS")
        if env_record is not None:
            self.record_signals = env_record.strip().lower() in ("1", "true", "yes")
        else:
            self.record_signals = bool(self.config.get("telemetry", {}).get("record_signals", False))
        if hasattr(self.tools, "record_signals"):
            self.tools.record_signals = self.record_signals

        # P14 Orchestration & Reachability Flags
        if enable_routing_guard is not None:
            self.enable_routing_guard = bool(enable_routing_guard)
        else:
            env_g = os.environ.get("ENABLE_ROUTING_GUARD")
            self.enable_routing_guard = env_g.strip().lower() in ("1", "true", "yes") if env_g is not None else True

        if enable_requirement_coverage is not None:
            self.enable_requirement_coverage = bool(enable_requirement_coverage)
        else:
            env_c = os.environ.get("ENABLE_REQUIREMENT_COVERAGE")
            self.enable_requirement_coverage = env_c.strip().lower() in ("1", "true", "yes") if env_c is not None else True

        if enable_recovery_reachability is not None:
            self.enable_recovery_reachability = bool(enable_recovery_reachability)
        else:
            env_r = os.environ.get("ENABLE_RECOVERY_REACHABILITY")
            self.enable_recovery_reachability = env_r.strip().lower() in ("1", "true", "yes") if env_r is not None else True

        if enable_calibrated_sufficiency is not None:
            self.enable_calibrated_sufficiency = bool(enable_calibrated_sufficiency)
        else:
            env_cs = os.environ.get("ENABLE_CALIBRATED_SUFFICIENCY")
            self.enable_calibrated_sufficiency = env_cs.strip().lower() in ("1", "true", "yes") if env_cs is not None else False

        # Milestone P19: Derivability Awareness & Grounded Calculator
        if enable_derivability_awareness is not None:
            self.enable_derivability_awareness = bool(enable_derivability_awareness)
        else:
            env_da = os.environ.get("ENABLE_DERIVABILITY_AWARENESS")
            self.enable_derivability_awareness = env_da.strip().lower() in ("1", "true", "yes") if env_da is not None else False

        if enable_grounded_calculator is not None:
            self.enable_grounded_calculator = bool(enable_grounded_calculator)
        else:
            env_gc = os.environ.get("ENABLE_GROUNDED_CALCULATOR")
            self.enable_grounded_calculator = env_gc.strip().lower() in ("1", "true", "yes") if env_gc is not None else False

        if hasattr(self.controller, "enable_routing_guard"):
            self.controller.enable_routing_guard = self.enable_routing_guard
        if hasattr(self.controller, "enable_calibrated_sufficiency"):
            self.controller.enable_calibrated_sufficiency = self.enable_calibrated_sufficiency
        if hasattr(self.controller, "enable_derivability_awareness"):
            self.controller.enable_derivability_awareness = self.enable_derivability_awareness
        if hasattr(self.controller, "enable_grounded_calculator"):
            self.controller.enable_grounded_calculator = self.enable_grounded_calculator


    def close(self):
        """Clean up background executors."""
        if hasattr(self, "branch_executor") and self.branch_executor is not None:
            self.branch_executor.close()

    def _load_config(self, path: Path | str) -> Dict[str, Any]:
        p = Path(path)
        if p.exists():
            with open(p, "r") as fp:
                return yaml.safe_load(fp) or {}
        return {}

    def _execute_action_decision(
        self,
        decision: PlannerDecision,
        state: AgentState,
        step_idx: int,
    ) -> Tuple[int, int, bool, bool, Optional[str], Optional[Dict[str, Any]], str, float]:
        """
        Executes a planned action (parallel or sequential tool dispatch), updating state evidence,
        tool call counts, attempted searches, and tool history.
        Returns: (candidates_ret, new_ev_count, tool_success, tool_degraded, tool_error, parallel_trace_step, tool_action_label, lat_tool)
        """
        t_tool_start = time.time()
        candidates_ret = 0
        new_ev_count = 0
        tool_success = True
        tool_degraded = False
        tool_error = None
        parallel_trace_step: Optional[Dict[str, Any]] = None

        if decision.is_parallel and self.parallel_subqueries_enabled and len(decision.subqueries) > 1:
            rem_budget = state.time_remaining()
            if rem_budget <= 0.0:
                logger.warning("[Run %s] Deadline exceeded before launching parallel branches", state.agent_run_id)
                return 0, 0, False, False, "DEADLINE_EXCEEDED", None, "PARALLEL_SEARCH", 0.0

            branch_results, pgroup_trace = self.branch_executor.execute_parallel_group(
                branches=decision.subqueries,
                tools=self.tools,
                deadline_timeout_sec=rem_budget,
            )

            total_new_candidates = 0
            total_candidates_ret = 0
            has_degraded = False

            for res in branch_results:
                state.tool_call_count += 1
                total_candidates_ret += len(res.candidates)
                branch_new_ev = 0

                if res.degraded:
                    has_degraded = True

                if res.status == "SUCCESS":
                    for ev in res.candidates:
                        if state.add_evidence(ev, self.max_candidates):
                            branch_new_ev += 1
                            total_new_candidates += 1

                state.attempted_searches.append({
                    "step": step_idx,
                    "action": res.action.value,
                    "query": res.query,
                    "candidates_returned": len(res.candidates),
                    "new_evidence_count": branch_new_ev,
                    "branch_id": res.branch_id,
                })

                rec = ToolCallRecord(
                    step=step_idx,
                    tool_name=res.action.value,
                    arguments={"query": res.query, "branch_id": res.branch_id},
                    latency_ms=res.duration_ms,
                    candidates_returned=len(res.candidates),
                    new_evidence_count=branch_new_ev,
                    success=(res.status == "SUCCESS"),
                    degraded=res.degraded,
                    error=res.error,
                )
                state.tool_history.append(rec)

            parallel_trace_step = pgroup_trace.to_dict()
            candidates_ret = total_candidates_ret
            new_ev_count = total_new_candidates
            tool_degraded = has_degraded
            tool_success = any(r.status == "SUCCESS" for r in branch_results)
            tool_action_label = f"PARALLEL_SEARCH[{len(decision.subqueries)}]"

            state.parallel_group_count = getattr(state, "parallel_group_count", 0) + 1
            state.parallel_branch_count = getattr(state, "parallel_branch_count", 0) + len(decision.subqueries)

        else:
            tool_action_label = decision.action.value
            try:
                state.tool_call_count += 1
                if decision.action == AgentActionType.SEARCH_TEXT:
                    ev_items = self.tools.search_text(query=decision.query, top_k=20, filters=decision.filters)
                    candidates_ret = len(ev_items)
                    for ev in ev_items:
                        if state.add_evidence(ev, self.max_candidates):
                            new_ev_count += 1
                        if ev.degraded:
                            tool_degraded = True

                elif decision.action == AgentActionType.SEARCH_LEXICAL:
                    ev_items = self.tools.search_lexical(query=decision.query, top_k=10, filters=decision.filters)
                    candidates_ret = len(ev_items)
                    for ev in ev_items:
                        if state.add_evidence(ev, self.max_candidates):
                            new_ev_count += 1

                elif decision.action == AgentActionType.SEARCH_MULTIMODAL:
                    ev_items = self.tools.search_multimodal(query=decision.query, top_k=10, filters=decision.filters)
                    candidates_ret = len(ev_items)
                    for ev in ev_items:
                        if state.add_evidence(ev, self.max_candidates):
                            new_ev_count += 1
                        if ev.degraded:
                            tool_degraded = True

                elif decision.action == AgentActionType.SEARCH_VIDEO:
                    ev_items = self.tools.search_video(query=decision.query, top_k=20, filters=decision.filters)
                    candidates_ret = len(ev_items)
                    for ev in ev_items:
                        if state.add_evidence(ev, self.max_candidates):
                            new_ev_count += 1
                        if ev.degraded:
                            tool_degraded = True

                elif decision.action in (AgentActionType.INSPECT_IMAGE, AgentActionType.INSPECT_PAGE, AgentActionType.INSPECT_VIDEO_SEGMENT):
                    state.inspection_call_count += 1
                    target_cid = decision.candidate_ids[0] if decision.candidate_ids else ""
                    if not target_cid and state.candidate_evidence:
                        target_cid = next(iter(state.candidate_evidence.keys()))

                    cand_ev = state.candidate_evidence.get(target_cid)
                    if cand_ev and cand_ev.modality == "TEXT":
                        cand_ev.inspection_status = InspectionStatus.NOT_REQUIRED
                    else:
                        q_inspect = decision.query or state.original_query
                        if decision.action == AgentActionType.INSPECT_IMAGE:
                            insp_res = self.tools.inspect_image(candidate_id=target_cid, question=q_inspect, state=state)
                        elif decision.action == AgentActionType.INSPECT_PAGE:
                            insp_res = self.tools.inspect_page(candidate_id=target_cid, question=q_inspect, state=state)
                        else:
                            insp_res = self.tools.inspect_video_segment(candidate_id=target_cid, question=q_inspect, state=state)

                        candidates_ret = 1
                        if cand_ev:
                            obs_text = insp_res.observation if hasattr(insp_res, "observation") else str(insp_res.get("observation", ""))
                            cand_ev.text = f"{cand_ev.text}\n[Visual Inspection]: {obs_text}"
                            cand_ev.inspection_status = InspectionStatus.COMPLETED

                        for req in state.requirements.values():
                            if req.inspection_status == InspectionStatus.REQUIRED or req.id in decision.target_requirement_ids:
                                req.inspection_status = InspectionStatus.COMPLETED
                                if target_cid not in req.supporting_evidence_ids:
                                    req.supporting_evidence_ids.append(target_cid)
                                req.status = RequirementStatus.SUPPORTED

            except Exception as exc:
                tool_success = False
                tool_error = str(exc)
                logger.error("[Run %s] Tool execution failed (%s): %s", state.agent_run_id, decision.action, exc)

            lat_tool = (time.time() - t_tool_start) * 1000.0
            state.attempted_searches.append({
                "step": step_idx,
                "action": decision.action.value,
                "query": decision.query,
                "candidates_returned": candidates_ret,
                "new_evidence_count": new_ev_count,
            })

            rec = ToolCallRecord(
                step=step_idx,
                tool_name=decision.action.value,
                arguments={"query": decision.query, "candidate_ids": decision.candidate_ids},
                latency_ms=lat_tool,
                candidates_returned=candidates_ret,
                new_evidence_count=new_ev_count,
                success=tool_success,
                degraded=tool_degraded,
                error=tool_error,
            )
            state.tool_history.append(rec)

        lat_tool = (time.time() - t_tool_start) * 1000.0
        return candidates_ret, new_ev_count, tool_success, tool_degraded, tool_error, parallel_trace_step, tool_action_label, lat_tool

    def _perform_requirement_coverage_search(
        self,
        state: AgentState,
        step_idx: int,
        trace_steps: Optional[List[AgentTraceStep]] = None,
    ) -> bool:
        """
        P14-R2: Requirement-Coverage Search
        For queries with multiple independent requirements/entities:
        Before generation, verify that each required entity/side has evidence coverage.
        If one side is missing, issue one bounded targeted search.
        Respect existing P10A bounded parallelism where requirements are independent.
        """
        if state.coverage_search_count > 0:
            return False
        if len(state.requirements) < 2:
            return False
        if state.time_remaining() <= 3.0:
            return False
        if not state.candidate_evidence:
            return False

        req_items = list(state.requirements.values())
        covered = [r for r in req_items if len(r.supporting_evidence_ids) > 0 or r.status in (RequirementStatus.SUPPORTED, RequirementStatus.PARTIAL)]
        uncovered = [r for r in req_items if r not in covered]

        if not covered or not uncovered:
            return False

        logger.info("[Coverage Search] Detected missing requirement coverage: %d covered, %d uncovered (%s)",
                    len(covered), len(uncovered), [r.id for r in uncovered])

        state.coverage_search_count += 1
        qa = state.query_analysis
        is_multihop = qa is not None and qa.intent_type == IntentType.MULTI_HOP

        if len(uncovered) >= 2 and not is_multihop and self.parallel_subqueries_enabled:
            branches = []
            for i, r in enumerate(uncovered[:2]):
                q_text = r.description
                if qa and qa.exact_terms and len(qa.exact_terms) > i:
                    q_text = qa.exact_terms[i]
                branches.append(
                    SubqueryBranch(
                        branch_id=f"cov_branch_{i}",
                        action=AgentActionType.SEARCH_TEXT,
                        query=q_text,
                        target_requirement_ids=[r.id],
                        reason_code=f"COVERAGE_SEARCH_{r.id}",
                    )
                )
            decision = PlannerDecision(
                action=AgentActionType.SEARCH_TEXT,
                query=uncovered[0].description,
                reason_code="REQUIREMENT_COVERAGE_PARALLEL",
                subqueries=branches,
                is_parallel=True,
            )
        else:
            r = uncovered[0]
            action = AgentActionType.SEARCH_TEXT
            q_text = r.description
            if qa and (qa.needs_exact_text or qa.intent_type == IntentType.EXACT_LOOKUP) and qa.exact_terms:
                action = AgentActionType.SEARCH_LEXICAL
                q_text = qa.exact_terms[0]
            decision = PlannerDecision(
                action=action,
                query=q_text,
                target_requirement_ids=[r.id],
                reason_code=f"COVERAGE_SEARCH_{r.id}",
            )

        ret, new_ev, succ, deg, err, par_trace, label, lat = self._execute_action_decision(decision, state, step_idx)
        if trace_steps is not None:
            trace_steps.append(
                AgentTraceStep(
                    step=step_idx,
                    action=f"COVERAGE_{label}",
                    reason_code=decision.reason_code,
                    latency_ms=lat,
                    candidates_returned=ret,
                    new_evidence_count=new_ev,
                    target_requirement_ids=decision.target_requirement_ids,
                    degraded=deg,
                    parallel_group=par_trace,
                )
            )
        return True

    def _perform_recovery_reachability(
        self,
        state: AgentState,
        suff_assessment: SufficiencyAssessment,
        step_idx: int,
        trace_steps: Optional[List[AgentTraceStep]] = None,
    ) -> bool:
        """
        P14-R3: Recovery Reachability Repair
        Allows recovery to execute from genuine insufficiency states (post-loop, missing comparison side,
        missing exact identifier, missing required evidence).
        Bounded to exactly one recovery round, respecting deadlines, loop prevention, and P10D gap taxonomy.
        """
        if state.recovery_action_count > 0:
            return False
        if state.time_remaining() <= 3.0:
            return False
        if state.duplicate_action_count > 1 or state.has_recovered_from_duplicate:
            return False

        diagnosis = self.controller.diagnose_evidence_gap(state, suff_assessment)
        state.recovery_diagnosis = diagnosis
        if not diagnosis.is_recoverable or diagnosis.category == GapCategory.FUTILE_OUT_OF_CORPUS:
            logger.info("[Recovery] Gap %s diagnosed as unrecoverable / futile.", diagnosis.category)
            return False

        recovery_decision = self.controller.plan_recovery_action(diagnosis, state)
        if recovery_decision.action == AgentActionType.ABSTAIN:
            logger.info("[Recovery] Recovery planner selected ABSTAIN.")
            return False

        norm_q = (recovery_decision.query or "").strip().lower()
        is_repeat = any(
            h.tool_name == recovery_decision.action.value and h.arguments.get("query", "").strip().lower() == norm_q
            for h in state.tool_history
        )
        if is_repeat:
            logger.info("[Recovery] Recovery action %s '%s' would repeat identical prior action. Skipping.",
                        recovery_decision.action.value, norm_q)
            return False

        logger.info("[Recovery] Executing bounded recovery action: %s '%s' (gap: %s, reason: %s)",
                    recovery_decision.action.value, recovery_decision.query, diagnosis.category, diagnosis.reason)
        state.recovery_action_count += 1
        state.recovery_round += 1

        ret, new_ev, succ, deg, err, par_trace, label, lat = self._execute_action_decision(recovery_decision, state, step_idx)
        if trace_steps is not None:
            trace_steps.append(
                AgentTraceStep(
                    step=step_idx,
                    action=f"RECOVERY_{label}",
                    reason_code=recovery_decision.reason_code,
                    latency_ms=lat,
                    candidates_returned=ret,
                    new_evidence_count=new_ev,
                    target_requirement_ids=recovery_decision.target_requirement_ids,
                    degraded=deg,
                    parallel_group=par_trace,
                )
            )
        return True

    def run(
        self,
        query: str,
        optional_filters: Optional[Dict[str, Any]] = None,
        custom_deadline_seconds: Optional[float] = None,
        max_steps_override: Optional[int] = None,
        record_signals: Optional[bool] = None,
        task_class: str = "UNSPECIFIED",
        dataset_split: str = "UNSPECIFIED",
        is_synthetic_diagnostic: bool = False,
        compute_profile_name: str = "E3_BASELINE",
        precomputed_query_analysis: Optional[Any] = None,
        reranker_bypass_mode: str = "shadow",
        evidence_recovery_mode: str = "shadow",
        enable_routing_guard: Optional[bool] = None,
        enable_requirement_coverage: Optional[bool] = None,
        enable_recovery_reachability: Optional[bool] = None,
        enable_calibrated_sufficiency: Optional[bool] = None,
        enable_derivability_awareness: Optional[bool] = None,
        enable_grounded_calculator: Optional[bool] = None,
    ) -> AgentResponse:
        """
        Execute bounded search agent run for the given query.
        Returns complete typed AgentResponse with status, answer, citations, evidence, and public trace.
        When record_signals=True or self.record_signals=True, attaches SearchExecutionSignals to response.
        """
        t_start = time.time()
        deadline_sec = custom_deadline_seconds or self.deadline_seconds
        max_steps = max_steps_override or self.max_steps
        should_record = self.record_signals if record_signals is None else bool(record_signals)
        orig_tool_record = getattr(self.tools, "record_signals", False)
        if should_record:
            self.tools.record_signals = True
        last_search_signals: Optional[Dict[str, Any]] = None

        active_routing_guard = self.enable_routing_guard if enable_routing_guard is None else bool(enable_routing_guard)
        active_requirement_coverage = self.enable_requirement_coverage if enable_requirement_coverage is None else bool(enable_requirement_coverage)
        active_recovery_reachability = self.enable_recovery_reachability if enable_recovery_reachability is None else bool(enable_recovery_reachability)
        active_calibrated_sufficiency = self.enable_calibrated_sufficiency if enable_calibrated_sufficiency is None else bool(enable_calibrated_sufficiency)
        active_derivability_awareness = self.enable_derivability_awareness if enable_derivability_awareness is None else bool(enable_derivability_awareness)
        active_grounded_calculator = self.enable_grounded_calculator if enable_grounded_calculator is None else bool(enable_grounded_calculator)

        orig_ctrl_guard = getattr(self.controller, "enable_routing_guard", True)
        self.controller.enable_routing_guard = active_routing_guard
        self.controller.enable_calibrated_sufficiency = active_calibrated_sufficiency
        self.controller.enable_derivability_awareness = active_derivability_awareness
        self.controller.enable_grounded_calculator = active_grounded_calculator

        # 0. Load Environment Capabilities
        capabilities = self.tools.get_capabilities()

        # 1. Initialize State
        state = AgentState(
            original_query=query,
            corpus_capabilities=capabilities,
            start_time=t_start,
            deadline=t_start + deadline_sec,
            evidence_recovery_mode=evidence_recovery_mode,
        )
        state.enable_calibrated_sufficiency = active_calibrated_sufficiency
        state.enable_derivability_awareness = active_derivability_awareness
        state.enable_grounded_calculator = active_grounded_calculator
        trace_steps: List[AgentTraceStep] = []

        logger.info("[Run %s] Starting search agent for query: '%s' (deadline=%.1fs, max_steps=%d, record_signals=%s)",
                    state.agent_run_id, query[:60], deadline_sec, max_steps, should_record)

        # 2. Query Analysis
        if precomputed_query_analysis is not None:
            state.query_analysis = precomputed_query_analysis
            for r in state.query_analysis.requirements:
                state.requirements[r.id] = r
            logger.info("[Run %s] Reusing precomputed query analysis: intent=%s, requirements=%d, modalities=%s",
                        state.agent_run_id, state.query_analysis.intent_type.value,
                        len(state.requirements), state.query_analysis.requested_modalities)
        else:
            try:
                try:
                    state.query_analysis = self.controller.analyze_query(
                        query,
                        capabilities=capabilities,
                        optional_filters=optional_filters,
                    )
                except TypeError:
                    try:
                        state.query_analysis = self.controller.analyze_query(query, optional_filters=optional_filters)
                    except TypeError:
                        state.query_analysis = self.controller.analyze_query(query)
                state.model_call_count += 1
                for r in state.query_analysis.requirements:
                    state.requirements[r.id] = r
                logger.info("[Run %s] Query analysis: intent=%s, requirements=%d, modalities=%s",
                            state.agent_run_id, state.query_analysis.intent_type.value,
                            len(state.requirements), state.query_analysis.requested_modalities)
            except ModelUnavailableError as exc:
                if hasattr(self.tools, "record_signals"):
                    self.tools.record_signals = orig_tool_record
                return self._build_failure_response(
                    state, AnswerStatus.MODEL_UNAVAILABLE, StopReason.MODEL_UNAVAILABLE,
                    f"Generation service unavailable during query analysis: {exc}", trace_steps, time.time() - t_start,
                    should_record=should_record, task_class=task_class, dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic, compute_profile_name=compute_profile_name,
                    last_search_signals=last_search_signals,
                )
            except Exception as exc:
                logger.error("[Run %s] Query analysis error: %s", state.agent_run_id, exc)
                if hasattr(self.tools, "record_signals"):
                    self.tools.record_signals = orig_tool_record
                return self._build_failure_response(
                    state, AnswerStatus.STRUCTURED_OUTPUT_ERROR, StopReason.STRUCTURED_OUTPUT_ERROR,
                    f"Structured query analysis failure: {exc}", trace_steps, time.time() - t_start,
                    should_record=should_record, task_class=task_class, dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic, compute_profile_name=compute_profile_name,
                    last_search_signals=last_search_signals,
                )

        # 2b. Evaluate Reranker Bypass Policy (P10C)
        if state.query_analysis is not None:
            qa = state.query_analysis
            has_exact = bool(qa.exact_terms or ("-" in query and any(c.isdigit() for c in query)))
            q_feats = QueryFeatures(
                query_character_count=len(query),
                query_token_count=len(query.split()),
                intent_type=qa.intent_type.value if hasattr(qa.intent_type, "value") else str(qa.intent_type),
                requirement_count=len(qa.requirements),
                exact_term_count=len(qa.exact_terms),
                has_exact_identifier=has_exact,
                requires_visual_evidence=bool(qa.needs_visual_detail or qa.needs_document_content),
                requires_video_evidence=bool(qa.needs_temporal_evidence),
                is_comparative=bool(getattr(qa.intent_type, "value", str(qa.intent_type)) == "COMPARISON" or qa.needs_multiple_sources),
                is_multi_hop=bool(getattr(qa.intent_type, "value", str(qa.intent_type)) == "MULTI_HOP"),
                planned_branch_count=getattr(state, "parallel_branch_count", 1) or 1,
                requested_modality_count=len(qa.requested_modalities),
                filter_count=len(qa.filters) if qa.filters else 0,
            )
            decision, reason_code, would_bypass = evaluate_reranker_bypass_policy(q_feats)
            state.policy_decision = decision
            state.policy_reason_code = reason_code
            state.would_bypass = would_bypass
            logger.info("[Run %s] Bypass Policy evaluated: mode=%s, decision=%s, reason=%s",
                        state.agent_run_id, reranker_bypass_mode, decision, reason_code)
            
            if reranker_bypass_mode == "active" and would_bypass:
                logger.info("[Run %s] ACTIVE BYPASS: Disabling cross-encoder reranking.", state.agent_run_id)
                self.tools.rerank_k_override = 0
            elif reranker_bypass_mode == "shadow" and would_bypass:
                logger.info("[Run %s] SHADOW BYPASS: Would bypass, but running cross-encoder anyway.", state.agent_run_id)
        else:
            q_feats = QueryFeatures(
                query_character_count=len(query),
                query_token_count=len(query.split()),
            )

        stop_reason = StopReason.EVIDENCE_SUFFICIENT

        # 3. Bounded Execution Loop
        while True:
            # Check step limit
            if state.step_count >= max_steps:
                logger.info("[Run %s] Max step limit (%d) reached", state.agent_run_id, max_steps)
                stop_reason = StopReason.MAX_STEPS_REACHED
                break

            # Check deadline
            if state.is_deadline_exceeded():
                logger.warning("[Run %s] Execution deadline exceeded (%.1fs elapsed)", state.agent_run_id, time.time() - t_start)
                stop_reason = StopReason.DEADLINE_EXCEEDED
                break

            # Check tool call limit
            if state.tool_call_count >= self.max_tool_calls:
                logger.info("[Run %s] Max tool call limit (%d) reached", state.agent_run_id, self.max_tool_calls)
                stop_reason = StopReason.MAX_TOOL_CALLS_REACHED
                break

            state.step_count += 1
            step_idx = state.step_count

            # 3a. Check Evidence Sufficiency (with Fast-Path)
            try:
                suff = self.controller.check_evidence_sufficiency(state)
                # Count model call only if model-based assessment was invoked
                if not state.is_deterministic_sufficient():
                    state.model_call_count += 1
                if suff.sufficient and len(state.candidate_evidence) > 0:
                    logger.info("[Run %s] Evidence evaluated as SUFFICIENT at step %d", state.agent_run_id, step_idx)
                    stop_reason = StopReason.EVIDENCE_SUFFICIENT
                    break
            except ModelUnavailableError:
                pass  # Continue to plan or answer with available evidence
            except Exception as exc:
                logger.warning("[Run %s] Sufficiency check exception: %s", state.agent_run_id, exc)

            # 3b. Plan Next Action
            try:
                try:
                    decision = self.controller.plan_next_action(state, capabilities=capabilities)
                except TypeError:
                    decision = self.controller.plan_next_action(state)
                state.model_call_count += 1
            except ModelUnavailableError as exc:
                stop_reason = StopReason.MODEL_UNAVAILABLE
                if hasattr(self.tools, "record_signals"):
                    self.tools.record_signals = orig_tool_record
                return self._build_failure_response(
                    state, AnswerStatus.MODEL_UNAVAILABLE, stop_reason,
                    f"Model service unavailable during planning: {exc}", trace_steps, time.time() - t_start,
                    should_record=should_record, task_class=task_class, dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic, compute_profile_name=compute_profile_name,
                    last_search_signals=last_search_signals,
                )
            except Exception as exc:
                logger.error("[Run %s] Planner exception: %s", state.agent_run_id, exc)
                decision = PlannerDecision(action=AgentActionType.ANSWER, reason_code="ERROR_FALLBACK")

            logger.info("[Run %s] Step %d planned action: %s (reason: %s)",
                        state.agent_run_id, step_idx, decision.action.value, decision.reason_code)

            if decision.action == AgentActionType.ANSWER:
                missing_reqs = [r.id for r in state.requirements.values() if r.status != RequirementStatus.SUPPORTED]
                if missing_reqs and state.step_count < self.max_steps and state.tool_call_count < self.max_tool_calls:
                    # P14-R2: Requirement-Coverage check if planner attempts premature answer with multi-requirements
                    if active_requirement_coverage and state.coverage_search_count == 0 and len(state.candidate_evidence) > 0 and len(state.requirements) >= 2 and state.time_remaining() > 3.0:
                        logger.info("[Coverage Search] Planner requested premature ANSWER with missing requirements %s. Intercepting with requirement coverage search.", missing_reqs)
                        ran_cov = self._perform_requirement_coverage_search(state, step_idx=step_idx, trace_steps=trace_steps)
                        if ran_cov:
                            suff = self.controller.check_evidence_sufficiency(state)
                            if suff.controller_sufficient:
                                stop_reason = StopReason.EVIDENCE_SUFFICIENT
                                break
                            continue
                    logger.info("[Safety Gate] Planner requested ANSWER, but requirements %s are not yet SUPPORTED. Forcing continued search.", missing_reqs)
                    state.last_planner_feedback = (
                        f"REQUIREMENTS_NOT_SUPPORTED: You cannot ANSWER yet because requirements {missing_reqs} lack supported evidence. "
                        "Continue searching or choose ABSTAIN if no evidence exists in corpus."
                    )
                    continue
                else:
                    stop_reason = StopReason.EVIDENCE_SUFFICIENT if not missing_reqs else StopReason.ABSTENTION_REQUESTED
                    break
            elif decision.action == AgentActionType.ABSTAIN:
                if state.evidence_recovery_mode in ("shadow", "active", "generic") and state.recovery_action_count == 0:
                    try:
                        suff = self.controller.check_evidence_sufficiency(state)
                    except Exception:
                        suff = None
                    if suff:
                        diagnosis = self.controller.diagnose_evidence_gap(state, suff)
                        state.recovery_diagnosis = diagnosis
                        
                        if state.evidence_recovery_mode == "shadow":
                            logger.info("[Run %s] SHADOW RECOVERY: Diagnosed gap %s (%s). Would plan recovery.", state.agent_run_id, diagnosis.category, diagnosis.reason)
                            stop_reason = StopReason.ABSTENTION_REQUESTED
                            break
                        elif state.evidence_recovery_mode == "generic":
                            logger.info("[Run %s] GENERIC RECOVERY: Executing un-targeted generic search expansion.", state.agent_run_id)
                            decision = PlannerDecision(action=AgentActionType.SEARCH_TEXT, query=state.original_query, reason_code="RECOVER_GENERIC")
                            state.recovery_action_count += 1
                        else:
                            logger.info("[Run %s] ACTIVE RECOVERY: Diagnosed gap %s (%s). Planning recovery action.", state.agent_run_id, diagnosis.category, diagnosis.reason)
                            recovery_decision = self.controller.plan_recovery_action(diagnosis, state)
                            if recovery_decision.action == AgentActionType.ABSTAIN:
                                logger.info("[Run %s] Recovery planner also chose to ABSTAIN (futile).", state.agent_run_id)
                                stop_reason = StopReason.ABSTENTION_REQUESTED
                                break
                            else:
                                decision = recovery_decision
                                state.recovery_action_count += 1
                                logger.info("[Run %s] ACTIVE RECOVERY OVERRIDE: Executing action %s", state.agent_run_id, decision.action.value)
                                # Allow the loop to continue with the new decision
                    else:
                        stop_reason = StopReason.ABSTENTION_REQUESTED
                        break
                else:
                    stop_reason = StopReason.ABSTENTION_REQUESTED
                    break

            # 3c. Loop Detection & Duplicate Recovery
            if decision.is_parallel and self.parallel_subqueries_enabled and len(decision.subqueries) > 1:
                combined_q = " || ".join(f"[{b.branch_id}]:{b.query}" for b in decision.subqueries)
                is_loop = state.register_action(
                    action=decision.action,
                    query=combined_q,
                    filters=decision.filters,
                    candidate_ids=decision.candidate_ids,
                    target_requirement_ids=decision.target_requirement_ids,
                    max_repeats=self.max_loop_count,
                )
            else:
                is_loop = state.register_action(
                    action=decision.action,
                    query=decision.query,
                    filters=decision.filters,
                    candidate_ids=decision.candidate_ids,
                    target_requirement_ids=decision.target_requirement_ids,
                    max_repeats=self.max_loop_count,
                )
            if is_loop:
                if not state.has_recovered_from_duplicate:
                    state.has_recovered_from_duplicate = True
                    state.last_planner_feedback = (
                        f"DUPLICATE_NO_PROGRESS_ACTION: Action {decision.action.value} with query '{decision.query}' "
                        "yielded no new state progress. You MUST choose a different search action, "
                        "inspect a candidate, or produce an answer/abstention."
                    )
                    logger.info("[Run %s] Duplicate action detected. Providing feedback and allowing 1 replanning retry.", state.agent_run_id)
                    try:
                        try:
                            decision = self.controller.plan_next_action(state, capabilities=capabilities)
                        except TypeError:
                            decision = self.controller.plan_next_action(state)
                        state.model_call_count += 1
                        state.last_planner_feedback = None
                        is_still_loop = state.register_action(
                            action=decision.action,
                            query=decision.query,
                            filters=decision.filters,
                            candidate_ids=decision.candidate_ids,
                            target_requirement_ids=decision.target_requirement_ids,
                            max_repeats=self.max_loop_count,
                        )
                        if is_still_loop:
                            logger.warning("[Run %s] Persistent loop after replan on action %s! Breaking execution.", state.agent_run_id, decision.action)
                            stop_reason = StopReason.LOOP_DETECTED
                            break
                    except Exception as exc:
                        logger.error("[Run %s] Replanning error: %s", state.agent_run_id, exc)
                        stop_reason = StopReason.LOOP_DETECTED
                        break
                else:
                    logger.warning("[Run %s] Loop detected on action %s! Breaking execution.", state.agent_run_id, decision.action)
                    stop_reason = StopReason.LOOP_DETECTED
                    break

            # 3d. Execute Action / Tool
            t_tool_start = time.time()
            candidates_ret = 0
            new_ev_count = 0
            tool_success = True
            tool_degraded = False
            tool_error = None
            parallel_trace_step: Optional[Dict[str, Any]] = None

            if decision.is_parallel and self.parallel_subqueries_enabled and len(decision.subqueries) > 1:
                # 3d-PARALLEL: Bounded Parallel Subquery Execution (Milestone P10A)
                rem_budget = state.time_remaining()
                if rem_budget <= 0.0:
                    logger.warning("[Run %s] Deadline exceeded before launching parallel branches", state.agent_run_id)
                    stop_reason = StopReason.DEADLINE_EXCEEDED
                    break

                branch_results, pgroup_trace = self.branch_executor.execute_parallel_group(
                    branches=decision.subqueries,
                    tools=self.tools,
                    deadline_timeout_sec=rem_budget,
                )

                if state.is_deadline_exceeded():
                    logger.warning("[Run %s] Execution deadline exceeded during parallel branch execution", state.agent_run_id)
                    stop_reason = StopReason.DEADLINE_EXCEEDED
                    break

                # Deterministic Merge strictly in planner order
                total_new_candidates = 0
                total_candidates_ret = 0
                has_degraded = False

                for res in branch_results:
                    state.tool_call_count += 1
                    total_candidates_ret += len(res.candidates)
                    branch_new_ev = 0

                    if getattr(res, "signals", None):
                        last_search_signals = res.signals

                    if res.degraded:
                        has_degraded = True

                    if res.status == "SUCCESS":
                        for ev in res.candidates:
                            if state.add_evidence(ev, self.max_candidates):
                                branch_new_ev += 1
                                total_new_candidates += 1

                        if res.action == AgentActionType.SEARCH_VIDEO and res.candidates:
                            top_vid = res.candidates[0]
                            for req in state.requirements.values():
                                if req.status != RequirementStatus.SUPPORTED:
                                    req.status = RequirementStatus.SUPPORTED
                                    if top_vid.candidate_id not in req.supporting_evidence_ids:
                                        req.supporting_evidence_ids.append(top_vid.candidate_id)

                    state.attempted_searches.append({
                        "step": step_idx,
                        "action": res.action.value,
                        "query": res.query,
                        "candidates_returned": len(res.candidates),
                        "new_evidence_count": branch_new_ev,
                        "branch_id": res.branch_id,
                    })

                    rec = ToolCallRecord(
                        step=step_idx,
                        tool_name=res.action.value,
                        arguments={"query": res.query, "branch_id": res.branch_id},
                        latency_ms=res.duration_ms,
                        candidates_returned=len(res.candidates),
                        new_evidence_count=branch_new_ev,
                        success=(res.status == "SUCCESS"),
                        degraded=res.degraded,
                        error=res.error,
                    )
                    state.tool_history.append(rec)

                parallel_trace_step = pgroup_trace.to_dict()
                candidates_ret = total_candidates_ret
                new_ev_count = total_new_candidates
                tool_degraded = has_degraded
                tool_success = any(r.status == "SUCCESS" for r in branch_results)
                tool_action_label = f"PARALLEL_SEARCH[{len(decision.subqueries)}]"

                state.parallel_group_count = getattr(state, "parallel_group_count", 0) + 1
                state.parallel_branch_count = getattr(state, "parallel_branch_count", 0) + len(decision.subqueries)

            else:
                # 3d-SEQUENTIAL: Reference single-action execution
                tool_action_label = decision.action.value
                try:
                    state.tool_call_count += 1
                    if decision.action == AgentActionType.SEARCH_TEXT:
                        ev_items = self.tools.search_text(query=decision.query, top_k=20, filters=decision.filters)
                        if getattr(self.tools, "last_search_signals", None):
                            last_search_signals = self.tools.last_search_signals
                        candidates_ret = len(ev_items)
                        for ev in ev_items:
                            if state.add_evidence(ev, self.max_candidates):
                                new_ev_count += 1
                            if ev.degraded:
                                tool_degraded = True

                    elif decision.action == AgentActionType.SEARCH_LEXICAL:
                        ev_items = self.tools.search_lexical(query=decision.query, top_k=10, filters=decision.filters)
                        candidates_ret = len(ev_items)
                        for ev in ev_items:
                            if state.add_evidence(ev, self.max_candidates):
                                new_ev_count += 1

                    elif decision.action == AgentActionType.SEARCH_MULTIMODAL:
                        ev_items = self.tools.search_multimodal(query=decision.query, top_k=10, filters=decision.filters)
                        candidates_ret = len(ev_items)
                        for ev in ev_items:
                            if state.add_evidence(ev, self.max_candidates):
                                new_ev_count += 1
                            if ev.degraded:
                                tool_degraded = True

                    elif decision.action == AgentActionType.SEARCH_VIDEO:
                        ev_items = self.tools.search_video(query=decision.query, top_k=20, filters=decision.filters)
                        candidates_ret = len(ev_items)
                        for ev in ev_items:
                            if state.add_evidence(ev, self.max_candidates):
                                new_ev_count += 1
                            if ev.degraded:
                                tool_degraded = True
                        # If video evidence retrieved, update temporal requirements
                        if ev_items:
                            top_vid = ev_items[0]
                            for req in state.requirements.values():
                                if req.status != RequirementStatus.SUPPORTED:
                                    req.status = RequirementStatus.SUPPORTED
                                    if top_vid.candidate_id not in req.supporting_evidence_ids:
                                        req.supporting_evidence_ids.append(top_vid.candidate_id)

                    elif decision.action in (AgentActionType.INSPECT_IMAGE, AgentActionType.INSPECT_PAGE, AgentActionType.INSPECT_VIDEO_SEGMENT):
                        state.inspection_call_count += 1
                        target_cid = decision.candidate_ids[0] if decision.candidate_ids else ""
                        if not target_cid and state.candidate_evidence:
                            target_cid = next(iter(state.candidate_evidence.keys()))

                        cand_ev = state.candidate_evidence.get(target_cid)
                        if cand_ev and cand_ev.modality == "TEXT":
                            cand_ev.inspection_status = InspectionStatus.NOT_REQUIRED
                            state.last_planner_feedback = (
                                f"INSPECTION_NOT_APPLICABLE: Candidate '{target_cid}' has modality 'TEXT' and has no visual pages. "
                                "Do NOT inspect text candidates; formulate answer from retrieved text or search other sources."
                            )
                        else:
                            q_inspect = decision.query or state.original_query
                            if decision.action == AgentActionType.INSPECT_IMAGE:
                                insp_res = self.tools.inspect_image(candidate_id=target_cid, question=q_inspect, state=state)
                            elif decision.action == AgentActionType.INSPECT_PAGE:
                                insp_res = self.tools.inspect_page(candidate_id=target_cid, question=q_inspect, state=state)
                            else:
                                insp_res = self.tools.inspect_video_segment(candidate_id=target_cid, question=q_inspect, state=state)

                            candidates_ret = 1
                            # Attach inspection observation to candidate text in state
                            if cand_ev:
                                obs_text = insp_res.observation if hasattr(insp_res, "observation") else str(insp_res.get("observation", ""))
                                cand_ev.text = f"{cand_ev.text}\n[Visual Inspection]: {obs_text}"
                                cand_ev.inspection_status = InspectionStatus.COMPLETED

                            # Mark targeted / visual requirements as inspected and supported
                            for req in state.requirements.values():
                                if req.inspection_status == InspectionStatus.REQUIRED or req.id in decision.target_requirement_ids:
                                    req.inspection_status = InspectionStatus.COMPLETED
                                    if target_cid not in req.supporting_evidence_ids:
                                        req.supporting_evidence_ids.append(target_cid)
                                    req.status = RequirementStatus.SUPPORTED

                    else:
                        logger.warning("[Run %s] Unrecognized action %s", state.agent_run_id, decision.action)

                except Exception as exc:
                    tool_success = False
                    tool_error = str(exc)
                    logger.error("[Run %s] Tool execution failed (%s): %s", state.agent_run_id, decision.action, exc)
                    if decision.action in (AgentActionType.INSPECT_IMAGE, AgentActionType.INSPECT_PAGE, AgentActionType.INSPECT_VIDEO_SEGMENT):
                        if target_cid and target_cid in state.candidate_evidence:
                            state.candidate_evidence[target_cid].inspection_status = InspectionStatus.FAILED
                        state.last_planner_feedback = (
                            f"INSPECTION_FAILED: Candidate '{target_cid}' inspection failed: {exc}. "
                            "Do NOT repeat inspection on this candidate; synthesize from available evidence or search."
                        )

                state.attempted_searches.append({
                    "step": step_idx,
                    "action": decision.action.value,
                    "query": decision.query,
                    "candidates_returned": candidates_ret,
                    "new_evidence_count": new_ev_count,
                })

                rec = ToolCallRecord(
                    step=step_idx,
                    tool_name=decision.action.value,
                    arguments={"query": decision.query, "candidate_ids": decision.candidate_ids},
                    latency_ms=(time.time() - t_tool_start) * 1000.0,
                    candidates_returned=candidates_ret,
                    new_evidence_count=new_ev_count,
                    success=tool_success,
                    degraded=tool_degraded,
                    error=tool_error,
                )
                state.tool_history.append(rec)

            lat_tool = (time.time() - t_tool_start) * 1000.0

            # Record trace step
            trace_steps.append(
                AgentTraceStep(
                    step=step_idx,
                    action=tool_action_label,
                    reason_code=decision.reason_code,
                    latency_ms=lat_tool,
                    candidates_returned=candidates_ret,
                    new_evidence_count=new_ev_count,
                    target_requirement_ids=decision.target_requirement_ids,
                    degraded=tool_degraded,
                    parallel_group=parallel_trace_step,
                )
            )

            # Check if state reached deterministic sufficiency fast-path right after tool execution
            if state.is_deterministic_sufficient():
                logger.info("[Run %s] Fast-path: evidence became deterministically sufficient immediately after step %d (%s).",
                            state.agent_run_id, step_idx, decision.action.value)
                stop_reason = StopReason.EVIDENCE_SUFFICIENT
                break

        # P14 Orchestration: Post-Loop Insufficiency Recovery (R3) & Requirement Coverage (R2)
        if state.candidate_evidence and state.time_remaining() > 3.0:
            is_deterministic_suff = state.is_deterministic_sufficient()
            if not is_deterministic_suff:
                suff_assessment = self.controller.check_evidence_sufficiency(state)
                is_sufficient = suff_assessment.controller_sufficient
            else:
                is_sufficient = True
                suff_assessment = None

            # R2: Requirement-Coverage Search if some requirements are covered and others missing
            if not is_sufficient and active_requirement_coverage and state.coverage_search_count == 0 and len(state.requirements) >= 2:
                ran_cov = self._perform_requirement_coverage_search(state, step_idx=state.step_count + 1, trace_steps=trace_steps)
                if ran_cov:
                    suff_assessment = self.controller.check_evidence_sufficiency(state)
                    is_sufficient = suff_assessment.controller_sufficient
                    if is_sufficient:
                        stop_reason = StopReason.EVIDENCE_SUFFICIENT

            # R3: Recovery Reachability Repair from genuine insufficiency states
            if not is_sufficient and active_recovery_reachability and state.recovery_action_count == 0:
                if suff_assessment is None:
                    suff_assessment = self.controller.check_evidence_sufficiency(state)
                ran_rec = self._perform_recovery_reachability(state, suff_assessment, step_idx=state.step_count + 1, trace_steps=trace_steps)
                if ran_rec:
                    suff_assessment = self.controller.check_evidence_sufficiency(state)
                    is_sufficient = suff_assessment.controller_sufficient
                    if is_sufficient:
                        stop_reason = StopReason.EVIDENCE_SUFFICIENT

        # 4. Final Answer Formulation
        total_time_ms = (time.time() - t_start) * 1000.0
        trace = AgentTrace(
            agent_run_id=state.agent_run_id,
            original_query=query,
            steps=trace_steps,
            stop_reason=stop_reason.value,
            total_latency_ms=total_time_ms,
        )

        # Determine AnswerStatus and Typed Outcome
        if not state.candidate_evidence or stop_reason == StopReason.ABSTENTION_REQUESTED:
            status = AnswerStatus.INSUFFICIENT_EVIDENCE
            supported_list = [f"[{r.id}] {r.description}" for r in state.requirements.values() if r.status == RequirementStatus.SUPPORTED]
            missing_list = [f"[{r.id}] {r.description}" for r in state.requirements.values() if r.status != RequirementStatus.SUPPORTED]
            has_partial = bool(supported_list) and bool(state.candidate_evidence)
            outcome = AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE if has_partial else AgentOutcome.ABSTAINED_NO_EVIDENCE
            failure_type = FailureType.NO_RETRIEVAL_EVIDENCE if not state.candidate_evidence else (
                FailureType.PARTIAL_RETRIEVAL_EVIDENCE if has_partial else FailureType.EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT
            )
            answer = (
                "Insufficient evidence was found in the indexed corpus to verify the requested query.\n"
                f"Supported aspects: {', '.join(supported_list) if supported_list else 'None'}.\n"
                f"Missing/unsupported requirements: {', '.join(missing_list) if missing_list else 'All'}.\n"
                "The agent abstains from generating unsupported conjectures."
            )
            response = AgentResponse(
                agent_run_id=state.agent_run_id,
                query=query,
                status=status,
                outcome=outcome,
                controller_sufficient=False,
                failure_type=failure_type,
                answer=answer,
                citations=[],
                evidence=list(state.candidate_evidence.values()),
                stop_reason=stop_reason,
                trace=trace,
                metrics=self._gather_metrics(state, total_time_ms),
            )
            final_resp = self._enforce_citation_invariants(response, state)
            if hasattr(self.tools, "record_signals"):
                self.tools.record_signals = orig_tool_record
            if should_record:
                final_resp.signals = self._assemble_signals(
                    state=state,
                    response=final_resp,
                    t_start=t_start,
                    task_class=task_class,
                    dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic,
                    compute_profile_name=compute_profile_name,
                    search_signals=last_search_signals,
                )
            return final_resp

        if stop_reason == StopReason.LOOP_DETECTED:
            status = AnswerStatus.LOOP_DETECTED
            answer = (
                f"Search terminated because a repeated action loop was detected ({state.duplicate_action_count} duplicates). "
                "Insufficient evidence was found in the indexed corpus to satisfy all requirements without infinite looping. "
                "The agent abstains from generating unsupported conjectures."
            )
            has_partial = any(r.status == RequirementStatus.SUPPORTED for r in state.requirements.values())
            outcome = AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE if (has_partial and state.candidate_evidence) else AgentOutcome.ABSTAINED_NO_EVIDENCE
            response = AgentResponse(
                agent_run_id=state.agent_run_id,
                query=query,
                status=status,
                outcome=outcome,
                controller_sufficient=False,
                failure_type=FailureType.PARTIAL_RETRIEVAL_EVIDENCE if state.candidate_evidence else FailureType.NO_RETRIEVAL_EVIDENCE,
                answer=answer,
                citations=[],
                evidence=list(state.candidate_evidence.values()),
                stop_reason=stop_reason,
                trace=trace,
                metrics=self._gather_metrics(state, total_time_ms),
            )
            final_resp = self._enforce_citation_invariants(response, state)
            if hasattr(self.tools, "record_signals"):
                self.tools.record_signals = orig_tool_record
            if should_record:
                final_resp.signals = self._assemble_signals(
                    state=state,
                    response=final_resp,
                    t_start=t_start,
                    task_class=task_class,
                    dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic,
                    compute_profile_name=compute_profile_name,
                    search_signals=last_search_signals,
                )
            return final_resp

        if stop_reason == StopReason.DEADLINE_EXCEEDED and not state.candidate_evidence:
            return self._build_failure_response(
                state, AnswerStatus.TIMEOUT, stop_reason,
                f"Execution deadline ({deadline_sec:.1f}s) expired before any evidence could be retrieved.",
                trace_steps, total_time_ms
            )

        # Grounded Answer Generation
        try:
            state.model_call_count += 1
            # Check sufficiency state
            is_deterministic_suff = state.is_deterministic_sufficient()
            if not is_deterministic_suff:
                suff_assessment = self.controller.check_evidence_sufficiency(state)
                is_sufficient = suff_assessment.controller_sufficient
                f_type = suff_assessment.failure_type
            else:
                is_sufficient = True
                f_type = FailureType.NONE

            final_text, citations = self.controller.generate_grounded_answer(state)
            
            if is_sufficient:
                outcome = AgentOutcome.ANSWERED_SUPPORTED
                controller_suff = True
                failure_type = FailureType.NONE
                stop_reason = StopReason.EVIDENCE_SUFFICIENT
                status = AnswerStatus.DEGRADED if any(rec.degraded for rec in state.tool_history) else AnswerStatus.ANSWERED
            else:
                # Controller determined evidence is insufficient
                has_partial = any(r.status == RequirementStatus.SUPPORTED for r in state.requirements.values())
                outcome = AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE if (has_partial and state.candidate_evidence) else AgentOutcome.ABSTAINED_NO_EVIDENCE
                controller_suff = False
                failure_type = f_type
                stop_reason = StopReason.ABSTENTION_REQUESTED
                status = AnswerStatus.INSUFFICIENT_EVIDENCE

            response = AgentResponse(
                agent_run_id=state.agent_run_id,
                query=query,
                status=status,
                outcome=outcome,
                controller_sufficient=controller_suff,
                failure_type=failure_type,
                answer=final_text,
                citations=citations,
                evidence=list(state.candidate_evidence.values()),
                stop_reason=stop_reason,
                trace=trace,
                metrics=self._gather_metrics(state, total_time_ms),
            )
            final_resp = self._enforce_citation_invariants(response, state)
            if hasattr(self.tools, "record_signals"):
                self.tools.record_signals = orig_tool_record
            if should_record:
                final_resp.signals = self._assemble_signals(
                    state=state,
                    response=final_resp,
                    t_start=t_start,
                    task_class=task_class,
                    dataset_split=dataset_split,
                    is_synthetic_diagnostic=is_synthetic_diagnostic,
                    compute_profile_name=compute_profile_name,
                    search_signals=last_search_signals,
                )
            return final_resp
        except Exception as exc:
            logger.error("[Run %s] Answer generation failure: %s", state.agent_run_id, exc)
            if hasattr(self.tools, "record_signals"):
                self.tools.record_signals = orig_tool_record
            return self._build_failure_response(
                state, AnswerStatus.TOOL_FAILURE, StopReason.TOOL_FAILURE,
                f"Grounded answer generation error: {exc}", trace_steps, total_time_ms,
                should_record=should_record, task_class=task_class, dataset_split=dataset_split,
                is_synthetic_diagnostic=is_synthetic_diagnostic, compute_profile_name=compute_profile_name,
                last_search_signals=last_search_signals,
            )

    def _enforce_citation_invariants(
        self,
        response: AgentResponse,
        state: AgentState,
    ) -> AgentResponse:
        """
        Hard external response boundary invariant enforcement (Section 4 & Section 6):
        1. Construct canonical citation map from verified evidence.
        2. Parse every emitted citation identifier.
        3. Validate each identifier exists in canonical map.
        4. Validate mapped evidence remains in final evidence payload.
        5. Reject/strip unresolvable references from answer text.
        6. Mark response degraded if repair was necessary.
        7. Normalize status to INSUFFICIENT_EVIDENCE if no citations could be supported.
        8. Enforce assertions at production exit boundary:
           set(response.citation_ids) <= set(response.citation_map.keys())
           all(c.evidence_id in response.evidence)
        """
        canonical_map = state.citation_map
        valid_citation_ids = set(canonical_map.keys())
        valid_evidence_ids = {e.evidence_id for e in response.evidence}

        repair_applied = False
        clean_citations: List[EvidenceCitation] = []
        for c in response.citations:
            if c.citation_id in valid_citation_ids and c.evidence_id in valid_evidence_ids:
                clean_citations.append(c)
            else:
                repair_applied = True
                logger.warning("[Citation Boundary] Stripping invalid citation object %s (evidence_id=%s)", c.citation_id, c.evidence_id)

        clean_ids = {c.citation_id for c in clean_citations}

        # Parse emitted citation tokens from answer text
        emitted_nums = set(re.findall(r"\[c(\d+)\]", response.answer))
        emitted_cids = {f"c{num}" for num in emitted_nums}
        unresolvable = emitted_cids - clean_ids
        if unresolvable:
            repair_applied = True
            logger.warning("[Citation Boundary] Stripping unresolvable citation tokens from answer text: %s", unresolvable)
            for bad_cid in unresolvable:
                response.answer = re.sub(rf"\[{re.escape(bad_cid)}\]", "", response.answer)

        # Strip accidental raw ID brackets e.g. [MED-xxx] or [doc_001]
        raw_brackets = set(re.findall(r"\[([a-zA-Z0-9_\-\.]+)\]", response.answer))
        for rb in raw_brackets:
            if rb not in clean_ids and not rb.isdigit():
                repair_applied = True
                response.answer = re.sub(rf"\[{re.escape(rb)}\]", "", response.answer)

        response.citations = clean_citations

        # If repair was applied to an ANSWERED response, mark DEGRADED
        if repair_applied and response.status == AnswerStatus.ANSWERED:
            response.status = AnswerStatus.DEGRADED

        # Status and outcome normalization for empty citations or absence cues
        ans_lower = response.answer.lower()
        insufficient_cues = [
            "insufficient evidence",
            "does not contain",
            "none of the provided",
            "no citation can be provided",
            "no evidence found",
            "cannot be verified",
            "abstains from generating",
            "no such footage",
            "no video footage",
            "not possible to answer",
            "no information regarding"
        ]
        has_absence_cue = any(cue in ans_lower for cue in insufficient_cues)

        if len(response.citations) == 0:
            if response.status in (AnswerStatus.ANSWERED, AnswerStatus.PARTIAL) or response.controller_sufficient:
                logger.info("[Citation Boundary] Normalizing status to INSUFFICIENT_EVIDENCE due to empty citations on response.")
                response.status = AnswerStatus.INSUFFICIENT_EVIDENCE
                response.outcome = AgentOutcome.ABSTAINED_NO_EVIDENCE if not response.evidence else AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE
                response.controller_sufficient = False
                response.stop_reason = StopReason.ABSTENTION_REQUESTED

        if has_absence_cue and response.outcome == AgentOutcome.ANSWERED_SUPPORTED:
            logger.info("[Citation Boundary] Normalizing ANSWERED_SUPPORTED to ABSTAINED due to textual absence cues.")
            response.status = AnswerStatus.INSUFFICIENT_EVIDENCE
            response.outcome = AgentOutcome.ABSTAINED_NO_EVIDENCE if not response.evidence else AgentOutcome.ABSTAINED_PARTIAL_EVIDENCE
            response.controller_sufficient = False
            response.stop_reason = StopReason.ABSTENTION_REQUESTED

        # Production boundary assertions (Section 2, 6, 9)
        assert set(c.citation_id for c in response.citations).issubset(valid_citation_ids), \
            f"Production invariant failed: citation_ids not in canonical map: {[c.citation_id for c in response.citations]} vs {list(valid_citation_ids)}"

        assert all(c.evidence_id in valid_evidence_ids for c in response.citations), \
            f"Production invariant failed: cited evidence_id not in response.evidence"

        if response.controller_sufficient:
            assert response.outcome == AgentOutcome.ANSWERED_SUPPORTED, "Invariant failed: controller_sufficient=True must be ANSWERED_SUPPORTED"
            assert len(response.citations) > 0, "Invariant failed: controller_sufficient=True must have >= 1 verified citation"

        return response

    def _gather_metrics(self, state: AgentState, total_time_ms: float) -> Dict[str, Any]:
        return {
            "total_latency_ms": round(total_time_ms, 2),
            "step_count": state.step_count,
            "tool_call_count": state.tool_call_count,
            "inspection_call_count": state.inspection_call_count,
            "model_call_count": state.model_call_count,
            "candidates_accumulated": len(state.candidate_evidence),
            "duplicate_actions_prevented": state.duplicate_action_count,
            "coverage_ratio": round(state.get_coverage_ratio(), 2),
            "degraded": any(r.degraded for r in state.tool_history),
            "parallel_execution_enabled": self.parallel_subqueries_enabled,
            "max_parallel_branches": self.max_parallel_branches,
            "parallel_group_count": getattr(state, "parallel_group_count", 0),
            "parallel_branch_count": getattr(state, "parallel_branch_count", 0),
        }

    def _assemble_signals(
        self,
        state: AgentState,
        response: AgentResponse,
        t_start: float,
        task_class: str,
        dataset_split: str,
        is_synthetic_diagnostic: bool,
        compute_profile_name: str,
        search_signals: Optional[Dict[str, Any]] = None,
    ) -> SearchExecutionSignals:
        """
        Assemble comprehensive SearchExecutionSignals record strictly separating
        observable input features from post-execution outcome labels.
        """
        # 1. Query Features
        qa = state.query_analysis
        q_raw = state.original_query
        if qa is not None:
            has_exact = bool(qa.exact_terms or ("-" in q_raw and any(c.isdigit() for c in q_raw)))
            q_feats = QueryFeatures(
                query_character_count=len(q_raw),
                query_token_count=len(q_raw.split()),
                intent_type=qa.intent_type.value if hasattr(qa.intent_type, "value") else str(qa.intent_type),
                requirement_count=len(qa.requirements),
                exact_term_count=len(qa.exact_terms),
                has_exact_identifier=has_exact,
                requires_visual_evidence=bool(qa.needs_visual_detail or qa.needs_document_content),
                requires_video_evidence=bool(qa.needs_temporal_evidence),
                is_comparative=bool(getattr(qa.intent_type, "value", str(qa.intent_type)) == "COMPARISON" or qa.needs_multiple_sources),
                is_multi_hop=bool(getattr(qa.intent_type, "value", str(qa.intent_type)) == "MULTI_HOP"),
                planned_branch_count=getattr(state, "parallel_branch_count", 1) or 1,
                requested_modality_count=len(qa.requested_modalities),
                filter_count=len(qa.filters) if qa.filters else 0,
            )
        else:
            q_feats = QueryFeatures(
                query_character_count=len(q_raw),
                query_token_count=len(q_raw.split()),
            )

        # 2. Retrieval, Fusion, Rerank Features
        sig_map = search_signals or {}
        ret_feats = sig_map.get("retrieval") or RetrievalFeatures()
        fus_feats = sig_map.get("fusion") or FusionFeatures()
        rrk_feats = sig_map.get("rerank") or RerankFeatures()

        # 3. Evidence State Features
        reqs = list(state.requirements.values())
        sat_count = sum(1 for r in reqs if r.status == RequirementStatus.SUPPORTED)
        mis_count = sum(1 for r in reqs if r.status != RequirementStatus.SUPPORTED)
        cov_frac = float(sat_count / len(reqs)) if reqs else 0.0

        missing_reasons = []
        if len(state.candidate_evidence) == 0:
            missing_reasons.append("NO_EVIDENCE")
        if mis_count > 0:
            missing_reasons.append("PARTIAL_REQUIREMENT_COVERAGE")
        if any(r.inspection_required and not r.inspection_completed for r in reqs):
            missing_reasons.append("MISSING_VISUAL_CONFIRMATION")
        if hasattr(state, "last_sufficiency_assessment") and state.last_sufficiency_assessment:
            f_type = getattr(state.last_sufficiency_assessment, "failure_type", None)
            if f_type and f_type != FailureType.NONE:
                missing_reasons.append(f_type.value if hasattr(f_type, "value") else str(f_type))

        ev_feats = EvidenceFeatures(
            evidence_count=len(state.candidate_evidence),
            unique_source_count=len({e.source_id for e in state.candidate_evidence.values()}),
            unique_document_count=len({e.source_name for e in state.candidate_evidence.values()}),
            evidence_modality_count=len({e.modality for e in state.candidate_evidence.values()}),
            requirements_total=len(reqs),
            requirements_satisfied=sat_count,
            requirements_missing=mis_count,
            requirement_coverage_fraction=round(cov_frac, 4),
            visual_inspection_required=any(r.inspection_required for r in reqs),
            visual_inspection_count=state.inspection_call_count,
            evidence_duplicate_rate=round(float(state.duplicate_action_count / max(1, state.tool_call_count)), 4),
            structured_missing_evidence_reasons=sorted(list(set(missing_reasons))),
        )

        # 4. Agent Trajectory Features
        ag_feats = AgentFeatures(
            step_count=state.step_count,
            planner_call_count=state.model_call_count,
            tool_call_count=state.tool_call_count,
            search_call_count=sum(1 for r in state.tool_history if "search" in r.tool_name),
            inspection_call_count=state.inspection_call_count,
            parallel_group_count=getattr(state, "parallel_group_count", 0),
            parallel_branch_count=getattr(state, "parallel_branch_count", 0),
            replan_count=1 if state.has_recovered_from_duplicate else 0,
            abstention_triggered=bool(
                response.stop_reason == StopReason.ABSTENTION_REQUESTED
                or response.status == AnswerStatus.INSUFFICIENT_EVIDENCE
            ),
            loop_prevention_triggered=bool(state.duplicate_action_count > 0),
        )

        # 5. Serving Features
        total_time_ms = round((time.time() - t_start) * 1000.0, 2)
        srv_feats = ServingFeatures(
            active_requests_at_start=1,
            queued_requests_at_start=0,
            queue_wait_ms=0.0,
            remaining_deadline_ms=round(max(0.0, state.time_remaining() * 1000.0), 2),
            embedding_latency_ms=0.0,
            retrieval_latency_ms=round(sum(r.latency_ms for r in state.tool_history if "search" in r.tool_name), 2),
            rerank_latency_ms=0.0,
            planner_latency_ms=0.0,
            generation_latency_ms=0.0,
            end_to_end_latency_ms=total_time_ms,
        )

        # 6. Compute Features
        cmp_feats = ComputeFeatures(
            retrieved_candidate_count=sum(r.candidates_returned for r in state.tool_history),
            reranked_candidate_count=len(state.candidate_evidence),
            generated_token_count=None,
            embedding_calls=state.tool_call_count,
            reranker_calls=sum(1 for r in state.tool_history if "search" in r.tool_name),
            generation_calls=state.model_call_count,
            inspection_calls=state.inspection_call_count,
        )

        # 7. Post-execution Outcomes
        valid_citations = bool(
            response.citations
            and set(c.evidence_id for c in response.citations).issubset(set(state.candidate_evidence.keys()))
        )
        task_succ = None
        if not is_synthetic_diagnostic:
            task_succ = bool(response.status == AnswerStatus.ANSWERED and response.controller_sufficient)

        outcomes = OutcomeLabels(
            final_status=response.status.value if hasattr(response.status, "value") else str(response.status),
            task_success=task_succ,
            evidence_completeness=round(cov_frac, 4),
            citation_validity=1.0 if valid_citations else (0.0 if response.status == AnswerStatus.ANSWERED else 1.0),
            unsupported_answer=bool(response.status == AnswerStatus.ANSWERED and not response.citations),
            false_abstention=bool(response.status == AnswerStatus.INSUFFICIENT_EVIDENCE and cov_frac >= 1.0),
            latency_ms=total_time_ms,
        )

        return SearchExecutionSignals(
            query_id=state.agent_run_id,
            schema_version="p10b.v1",
            timestamp=datetime.now(timezone.utc).isoformat(),
            dataset_split=dataset_split,
            task_class=task_class,
            is_synthetic_diagnostic=is_synthetic_diagnostic,
            compute_profile_name=compute_profile_name,
            features=SearchFeatures(
                query=q_feats,
                retrieval=ret_feats,
                fusion=fus_feats,
                rerank=rrk_feats,
                evidence=ev_feats,
                agent=ag_feats,
                serving=srv_feats,
                compute=cmp_feats,
            ),
            outcomes=outcomes,
            policy_decision=state.policy_decision,
            policy_reason_code=state.policy_reason_code,
            would_bypass=state.would_bypass,
        )

    def _build_failure_response(
        self,
        state: AgentState,
        status: AnswerStatus,
        stop_reason: StopReason,
        message: str,
        trace_steps: List[AgentTraceStep],
        total_time_ms: float,
        should_record: bool = False,
        task_class: str = "UNSPECIFIED",
        dataset_split: str = "UNSPECIFIED",
        is_synthetic_diagnostic: bool = False,
        compute_profile_name: str = "E3_BASELINE",
        last_search_signals: Optional[Dict[str, Any]] = None,
    ) -> AgentResponse:
        trace = AgentTrace(
            agent_run_id=state.agent_run_id,
            original_query=state.original_query,
            steps=trace_steps,
            stop_reason=stop_reason.value,
            total_latency_ms=total_time_ms,
        )
        f_type = FailureType.NO_RETRIEVAL_EVIDENCE if not state.candidate_evidence else FailureType.PARTIAL_RETRIEVAL_EVIDENCE
        resp = AgentResponse(
            agent_run_id=state.agent_run_id,
            query=state.original_query,
            status=status,
            outcome=AgentOutcome.FAILED,
            controller_sufficient=False,
            failure_type=f_type,
            answer=message,
            citations=[],
            evidence=list(state.candidate_evidence.values()),
            stop_reason=stop_reason,
            trace=trace,
            metrics=self._gather_metrics(state, total_time_ms),
        )
        if should_record:
            resp.signals = self._assemble_signals(
                state=state,
                response=resp,
                t_start=state.start_time if hasattr(state, "start_time") else (time.time() - total_time_ms / 1000.0),
                task_class=task_class,
                dataset_split=dataset_split,
                is_synthetic_diagnostic=is_synthetic_diagnostic,
                compute_profile_name=compute_profile_name,
                search_signals=last_search_signals,
            )
        return resp


# Backward and forward compatibility alias
SearchAgentService = SearchAgent
