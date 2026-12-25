from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .schemas import (
    AgentActionType,
    AnswerStatus,
    CorpusCapabilities,
    EvidenceCitation,
    InspectionStatus,
    IntentType,
    QueryAnalysis,
    RequirementItem,
    RequirementStatus,
    SearchEvidence,
    StopReason,
    ToolCallRecord,
)


@dataclass
class AgentState:
    agent_run_id: str = field(default_factory=lambda: f"run-{uuid.uuid4().hex[:12]}")
    original_query: str = ""
    query_analysis: Optional[QueryAnalysis] = None
    corpus_capabilities: Optional[CorpusCapabilities] = None
    requirements: Dict[str, RequirementItem] = field(default_factory=dict)
    candidate_evidence: Dict[str, SearchEvidence] = field(default_factory=dict)
    verified_evidence: List[SearchEvidence] = field(default_factory=list)
    rejected_evidence: List[Dict[str, Any]] = field(default_factory=list)
    tool_history: List[ToolCallRecord] = field(default_factory=list)
    model_call_history: List[Dict[str, Any]] = field(default_factory=list)
    citation_map: Dict[str, EvidenceCitation] = field(default_factory=dict)

    # Milestone P19 Derivability & Calculation Ledger
    derivation_trace: Optional[Any] = None
    evidence_ledger: List[Dict[str, Any]] = field(default_factory=list)

    # Remediation: explicit attempted search tracking
    attempted_searches: List[Dict[str, Any]] = field(default_factory=list)
    last_planner_feedback: Optional[str] = None

    step_count: int = 0
    tool_call_count: int = 0
    inspection_call_count: int = 0
    model_call_count: int = 0
    parallel_branch_count: int = 0
    parallel_group_count: int = 0

    start_time: float = field(default_factory=time.time)
    deadline: float = field(default_factory=lambda: time.time() + 20.0)

    degradation_flags: Dict[str, bool] = field(default_factory=dict)
    stop_reason: Optional[StopReason] = None
    final_answer_status: Optional[AnswerStatus] = None

    # Loop detection tracking with state progress signatures
    action_fingerprints: Dict[str, int] = field(default_factory=dict)
    last_progress_signatures: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    duplicate_action_count: int = 0
    has_recovered_from_duplicate: bool = False
    
    # P10C Reranker Bypass Policy
    policy_decision: Optional[str] = None
    policy_reason_code: Optional[str] = None
    would_bypass: Optional[bool] = None

    # P10D Recovery Policy
    evidence_recovery_mode: str = "shadow"
    recovery_diagnosis: Optional[Any] = None
    recovery_round: int = 0
    recovery_action_count: int = 0

    # P14 Orchestration & Reachability
    coverage_search_count: int = 0
    routing_guard_applied: bool = False
    routing_guard_reason: Optional[str] = None

    def time_remaining(self) -> float:
        return max(0.0, self.deadline - time.time())

    def is_deadline_exceeded(self) -> bool:
        return time.time() >= self.deadline

    def is_step_limit_reached(self, max_steps: int) -> bool:
        return self.step_count >= max_steps

    def is_tool_limit_reached(self, max_tool_calls: int) -> bool:
        return self.tool_call_count >= max_tool_calls

    def is_inspection_limit_reached(self, max_inspection_calls: int) -> bool:
        return self.inspection_call_count >= max_inspection_calls

    def is_model_limit_reached(self, max_model_calls: int) -> bool:
        return self.model_call_count >= max_model_calls

    def get_progress_signature(self) -> Tuple[int, int, int]:
        """
        Deterministic state progress vector:
        (num_candidates, num_supported_requirements, num_completed_inspections)
        """
        cand_count = len(self.candidate_evidence)
        sup_count = sum(1 for r in self.requirements.values() if r.status == RequirementStatus.SUPPORTED)
        insp_count = sum(1 for r in self.requirements.values() if r.inspection_status == InspectionStatus.COMPLETED)
        return (cand_count, sup_count, insp_count)

    def register_action(
        self,
        action: AgentActionType,
        query: str = "",
        filters: Optional[Dict[str, Any]] = None,
        candidate_ids: Optional[List[str]] = None,
        target_requirement_ids: Optional[List[str]] = None,
        max_repeats: int = 2,
    ) -> bool:
        """
        Record canonicalized action fingerprint to detect no-progress loops.
        Meaningful state progress (new evidence, requirement transition, completed inspection)
        prevents flagging as a loop.
        Returns True if a repeated no-progress loop is detected.
        """
        norm_q = (query or "").strip().lower()
        filter_str = str(sorted((filters or {}).items()))
        cand_str = ",".join(sorted(candidate_ids or []))
        req_str = ",".join(sorted(target_requirement_ids or []))
        act_name = action.value if isinstance(action, AgentActionType) else str(action)
        fp = f"{act_name}::{norm_q}::{filter_str}::{cand_str}::{req_str}"

        current_progress = self.get_progress_signature()
        last_progress = self.last_progress_signatures.get(fp)

        # If meaningful state progress occurred since this action was last run, reset repeat count
        if last_progress is not None and current_progress > last_progress:
            self.action_fingerprints[fp] = 0

        self.last_progress_signatures[fp] = current_progress
        count = self.action_fingerprints.get(fp, 0) + 1
        self.action_fingerprints[fp] = count

        if count >= max_repeats:
            self.duplicate_action_count += 1
            return True
        return False

    def is_deterministic_sufficient(self) -> bool:
        """
        Hard Deterministic Completion Gate (P7.12):
        Returns True iff:
        1. Requirements exist and ALL required requirements are SUPPORTED.
        2. Every requirement points to at least one valid candidate in candidate_evidence.
        3. All required visual inspections are COMPLETED.
        4. For COMPARISON queries, all comparison sides are SUPPORTED.
        5. For MULTI_HOP queries, all hops are SUPPORTED.
        6. No requirement is CONTRADICTED.
        """
        if not self.requirements:
            return False

        for req in self.requirements.values():
            if req.status not in (RequirementStatus.SUPPORTED, RequirementStatus.DERIVABLE):
                return False
            if not req.supporting_evidence_ids:
                return False
            # Check supporting evidence exists in state
            has_valid_ev = any(eid in self.candidate_evidence for eid in req.supporting_evidence_ids)
            if not has_valid_ev:
                return False
            # Check inspection requirement
            if req.inspection_status == InspectionStatus.REQUIRED or (req.inspection_required and not req.inspection_completed):
                return False

        # Bilateral comparison gate
        if self.query_analysis and self.query_analysis.intent_type == IntentType.COMPARISON:
            if len(self.requirements) >= 2 and any(r.status not in (RequirementStatus.SUPPORTED, RequirementStatus.DERIVABLE) for r in self.requirements.values()):
                return False

        # Multi-hop sequential gate
        if self.query_analysis and self.query_analysis.intent_type == IntentType.MULTI_HOP:
            if any(r.status not in (RequirementStatus.SUPPORTED, RequirementStatus.DERIVABLE) for r in self.requirements.values()):
                return False

        # Verify no contradictions
        if any(r.status == RequirementStatus.CONTRADICTED or r.contradiction_status == "CONTRADICTED" for r in self.requirements.values()):
            return False

        return True

    def add_evidence(self, ev: SearchEvidence, max_candidates: int = 100) -> bool:
        """
        Merge candidate evidence into state using stable key.
        Deduplicates identical candidate IDs and merges retrieval provenance.
        """
        if len(self.candidate_evidence) >= max_candidates and ev.candidate_id not in self.candidate_evidence:
            return False

        key = ev.candidate_id
        if key in self.candidate_evidence:
            existing = self.candidate_evidence[key]
            # Merge provenance and request IDs
            if ev.retrieval_method not in existing.retrieval_method:
                existing.retrieval_method += f"+{ev.retrieval_method}"
            for rid in ev.request_ids:
                if rid not in existing.request_ids:
                    existing.request_ids.append(rid)
            # Update score if new score is higher
            if ev.reranker_score > existing.reranker_score:
                existing.reranker_score = ev.reranker_score
                existing.first_stage_rank = ev.first_stage_rank
            return False
        else:
            self.candidate_evidence[key] = ev
            return True

    def mark_requirement(
        self,
        req_id: str,
        status: RequirementStatus,
        evidence_id: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
        summary: str = "",
        contradiction: str = "NONE",
    ) -> None:
        """Update coverage status for a specific requirement."""
        if req_id in self.requirements:
            req = self.requirements[req_id]
            req.status = status
            if evidence_id and evidence_id not in req.supporting_evidence_ids:
                req.supporting_evidence_ids.append(evidence_id)
            if evidence_ids:
                for eid in evidence_ids:
                    if eid not in req.supporting_evidence_ids:
                        req.supporting_evidence_ids.append(eid)
            if summary:
                req.support_reason_summary = summary
            if contradiction:
                req.contradiction_status = contradiction

    def get_coverage_ratio(self) -> float:
        """Return fraction of requirements that are SUPPORTED."""
        if not self.requirements:
            return 1.0
        supported = sum(1 for r in self.requirements.values() if r.status == RequirementStatus.SUPPORTED)
        return supported / float(len(self.requirements))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_run_id": self.agent_run_id,
            "original_query": self.original_query,
            "query_analysis": self.query_analysis.to_dict() if self.query_analysis else None,
            "requirements": {k: v.to_dict() for k, v in self.requirements.items()},
            "candidate_count": len(self.candidate_evidence),
            "verified_count": len(self.verified_evidence),
            "step_count": self.step_count,
            "tool_call_count": self.tool_call_count,
            "inspection_call_count": self.inspection_call_count,
            "model_call_count": self.model_call_count,
            "duplicate_action_count": self.duplicate_action_count,
            "time_remaining_sec": round(self.time_remaining(), 2),
            "degradation_flags": self.degradation_flags,
            "stop_reason": self.stop_reason.value if self.stop_reason else None,
            "final_answer_status": self.final_answer_status.value if self.final_answer_status else None,
        }
