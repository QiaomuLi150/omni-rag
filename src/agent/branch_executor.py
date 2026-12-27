from __future__ import annotations

import concurrent.futures
import contextvars
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .schemas import (
    AgentActionType,
    BranchExecutionResult,
    ParallelGroupTrace,
    SearchEvidence,
    SubqueryBranch,
)
from .tools import ToolRegistry

logger = logging.getLogger("branch_executor")


class ParallelBranchExecutor:
    """
    Bounded parallel branch executor for independent subqueries (Milestone P10A).

    Critical Invariant:
    Parallel branches MUST NOT directly mutate shared AgentState concurrently.
    Each branch executes against immutable copy-safe inputs and returns a typed
    BranchExecutionResult. Shared state updates occur strictly after branches
    complete and are deterministically merged by the parent controller.
    """

    def __init__(self, max_parallel_branches: int = 2):
        self.max_parallel_branches = max(1, int(max_parallel_branches))
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_parallel_branches,
                thread_name_prefix="agy_p10a_branch",
            )
        return self._executor

    def close(self):
        """Cleanly shutdown executor threads."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def execute_single_branch(
        self,
        branch: SubqueryBranch,
        tools: ToolRegistry,
        remaining_timeout_sec: float,
    ) -> BranchExecutionResult:
        """
        Execute a single search branch in complete isolation.
        Receives only copy-safe immutable arguments and returns BranchExecutionResult.
        Does NOT touch or mutate shared AgentState.
        """
        t0 = time.time()
        if remaining_timeout_sec <= 0.0:
            return BranchExecutionResult(
                branch_id=branch.branch_id,
                action=branch.action,
                query=branch.query,
                target_requirement_ids=list(branch.target_requirement_ids),
                candidates=[],
                duration_ms=0.0,
                status="TIMEOUT",
                error="Deadline exceeded before branch start",
                degraded=False,
            )

        try:
            candidates: List[SearchEvidence] = []
            branch_signals: Optional[Dict[str, Any]] = None
            is_degraded = False

            if branch.action == AgentActionType.SEARCH_TEXT:
                try:
                    res = tools.search_text(
                        query=branch.query,
                        top_k=branch.top_k,
                        filters=branch.filters,
                        timeout_sec=remaining_timeout_sec,
                        return_signals=getattr(tools, "record_signals", False),
                    )
                except TypeError:
                    res = tools.search_text(
                        query=branch.query,
                        top_k=branch.top_k,
                        filters=branch.filters,
                    )
                if isinstance(res, tuple):
                    candidates, branch_signals = res
                else:
                    candidates = res
                is_degraded = any(c.degraded for c in candidates)

            elif branch.action == AgentActionType.SEARCH_LEXICAL:
                ev_items = tools.search_lexical(
                    query=branch.query,
                    top_k=branch.top_k,
                    filters=branch.filters,
                )
                candidates = ev_items

            elif branch.action == AgentActionType.SEARCH_MULTIMODAL:
                ev_items = tools.search_multimodal(
                    query=branch.query,
                    top_k=branch.top_k,
                    filters=branch.filters,
                )
                candidates = ev_items
                is_degraded = any(c.degraded for c in ev_items)

            elif branch.action == AgentActionType.SEARCH_VIDEO:
                ev_items = tools.search_video(
                    query=branch.query,
                    top_k=branch.top_k,
                    filters=branch.filters,
                )
                candidates = ev_items
                is_degraded = any(c.degraded for c in ev_items)

            else:
                raise ValueError(f"Action '{branch.action}' is not supported for parallel execution")

            duration_ms = (time.time() - t0) * 1000.0
            return BranchExecutionResult(
                branch_id=branch.branch_id,
                action=branch.action,
                query=branch.query,
                target_requirement_ids=list(branch.target_requirement_ids),
                candidates=candidates,
                duration_ms=duration_ms,
                status="SUCCESS",
                error=None,
                degraded=is_degraded,
                signals=branch_signals,
            )

        except Exception as exc:
            duration_ms = (time.time() - t0) * 1000.0
            logger.warning("[Branch %s] Execution failed: %s", branch.branch_id, exc)
            return BranchExecutionResult(
                branch_id=branch.branch_id,
                action=branch.action,
                query=branch.query,
                target_requirement_ids=list(branch.target_requirement_ids),
                candidates=[],
                duration_ms=duration_ms,
                status="FAILED",
                error=str(exc),
                degraded=False,
            )

    def execute_parallel_group(
        self,
        branches: List[SubqueryBranch],
        tools: ToolRegistry,
        deadline_timeout_sec: float,
    ) -> Tuple[List[BranchExecutionResult], ParallelGroupTrace]:
        """
        Execute an execution group of independent subqueries concurrently.
        Enforces:
        1. Bounded concurrency (up to max_parallel_branches).
        2. Strict deadline propagation.
        3. Deterministic collation in planner order.
        4. Safe public trace generation.
        """
        group_id = f"pg-{uuid.uuid4().hex[:8]}"
        t_group_start = time.time()

        if not branches:
            trace = ParallelGroupTrace(
                group_id=group_id,
                branch_count=0,
                duration_ms=0.0,
                branches=[],
                sequential_equivalent_work_count=0,
            )
            return [], trace

        executor = self._get_executor()
        future_to_branch: Dict[concurrent.futures.Future, SubqueryBranch] = {}
        branch_results: Dict[str, BranchExecutionResult] = {}

        # Submit tasks in planner order
        for branch in branches:
            rem_timeout = max(0.01, deadline_timeout_sec - (time.time() - t_group_start))
            fut = executor.submit(
                contextvars.copy_context().run,  # the caller's read permissions go with the work
                self.execute_single_branch,
                branch=branch,
                tools=tools,
                remaining_timeout_sec=rem_timeout,
            )
            future_to_branch[fut] = branch

        # Wait for all futures with the deadline
        rem_total = max(0.01, deadline_timeout_sec)
        done, not_done = concurrent.futures.wait(
            future_to_branch.keys(),
            timeout=rem_total,
            return_when=concurrent.futures.ALL_COMPLETED,
        )

        # Collect finished results
        for fut in done:
            branch = future_to_branch[fut]
            try:
                res = fut.result()
                branch_results[branch.branch_id] = res
            except Exception as exc:
                branch_results[branch.branch_id] = BranchExecutionResult(
                    branch_id=branch.branch_id,
                    action=branch.action,
                    query=branch.query,
                    target_requirement_ids=list(branch.target_requirement_ids),
                    candidates=[],
                    duration_ms=(time.time() - t_group_start) * 1000.0,
                    status="FAILED",
                    error=str(exc),
                    degraded=False,
                )

        # Collect timed-out futures
        for fut in not_done:
            branch = future_to_branch[fut]
            branch_results[branch.branch_id] = BranchExecutionResult(
                branch_id=branch.branch_id,
                action=branch.action,
                query=branch.query,
                target_requirement_ids=list(branch.target_requirement_ids),
                candidates=[],
                duration_ms=rem_total * 1000.0,
                status="TIMEOUT",
                error=f"Branch exceeded parent deadline ({deadline_timeout_sec:.2f}s)",
                degraded=False,
            )

        # Deterministic Collation: order results strictly by the input planner order
        ordered_results: List[BranchExecutionResult] = []
        for branch in branches:
            res = branch_results.get(
                branch.branch_id,
                BranchExecutionResult(
                    branch_id=branch.branch_id,
                    action=branch.action,
                    query=branch.query,
                    target_requirement_ids=list(branch.target_requirement_ids),
                    candidates=[],
                    status="FAILED",
                    error="Result missing from collation map",
                ),
            )
            ordered_results.append(res)

        total_duration_ms = (time.time() - t_group_start) * 1000.0
        trace = ParallelGroupTrace(
            group_id=group_id,
            branch_count=len(ordered_results),
            duration_ms=total_duration_ms,
            branches=[r.to_dict() for r in ordered_results],
            sequential_equivalent_work_count=len(ordered_results),
        )

        logger.info(
            "[ParallelExecutor] Group %s executed %d branches in %.1fms (status: %s)",
            group_id,
            len(ordered_results),
            total_duration_ms,
            {r.branch_id: r.status for r in ordered_results},
        )

        return ordered_results, trace
