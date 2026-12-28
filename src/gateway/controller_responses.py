"""Responses built without a reader answer: transcripts, abstentions and retrieval-only replies.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    Any,
    Dict,
    EvidenceCitation,
    FailureType,
    List,
    PrimaryFailureReason,
    ProductionRoute,
    RequestLifecycleState,
    RequestMedia,
    RequestTelemetry,
    SearchEvidence,
    StageTimings,
    StopReason,
    canonical_candidate_id,
    time,
    transcript_candidates,
)


class ResponsesMixin:
    """Responses built without a reader answer: transcripts, abstentions and retrieval-only replies."""

    def _build_stage_ledger(
        self,
        evidence: List[SearchEvidence],
        reranked_candidates: List[Dict[str, Any]],
        cited_candidate_ids: set[str],
        citation_valid: bool,
    ) -> List[Dict[str, Any]]:
        selected_ids = {e.candidate_id for e in evidence}
        ledger = []
        for candidate in reranked_candidates:
            try:
                cid = canonical_candidate_id(candidate)
            except ValueError:
                continue
            ranks = dict(candidate.get("first_stage_ranks") or {})
            ledger.append({
                "candidate_id": cid,
                "retrieval_tracks": list(candidate.get("retrieval_tracks") or candidate.get("metadata", {}).get("retrieval_tracks", [])),
                "first_stage_rank": candidate.get("first_stage_rank"),
                "first_stage_ranks": ranks,
                "first_stage_scores": dict(candidate.get("first_stage_scores") or {}),
                "rrf_rank": candidate.get("rrf_rank"),
                "reranker_rank": candidate.get("rerank_rank"),
                "reranker_score": candidate.get("rerank_score"),
                "selected_for_context": cid in selected_ids,
                "citation_token": f"[{cid}]",
                "cited": cid in cited_candidate_ids,
                "citation_valid": bool(citation_valid and cid in cited_candidate_ids),
            })
        return ledger

    # =========================================================================
    # Helpers for Typed Responses
    # =========================================================================

    def _build_transcript_response(
        self,
        req_id: str,
        query: str,
        route: ProductionRoute,
        route_reason: str,
        media: RequestMedia,
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
        record_state: Any,
    ) -> AgentResponse:
        """Answer a transcription request with the recognised words themselves."""
        transcript = media.cache.get("transcript") or {}
        chunks = list(transcript.get("chunks") or [])
        kind = str(transcript.get("kind") or "audio")
        if not chunks:
            telemetry.primary_failure_reason = PrimaryFailureReason.ASR_FAILED.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "No speech recognised", "asr_status": transcript.get("status")})
            return self._build_abstention_response(
                req_id, query, f"No speech could be transcribed from the supplied {kind}.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.ASR_FAILED, telemetry, timings, t0_total,
            )

        passages = transcript_candidates(chunks, kind, media.get(kind).name)
        for position, passage in enumerate(passages, start=1):
            passage["rerank_rank"] = position
            passage["rerank_status"] = "NOT_NEEDED"
        evidence_items, citations = self._assemble_evidence(passages, route, max_segments=len(passages))
        for citation in citations:
            citation.citation_valid = True
        answer_text = " ".join(str(getattr(chunk, "text", "") or "").strip() for chunk in chunks).strip()

        try:
            from src.audio import asr_runtime_info

            asr_info = asr_runtime_info()
        except Exception:
            asr_info = {}
        telemetry.reasoner_model = f"faster-whisper {asr_info.get('model') or asr_info.get('configured_model') or ''}".strip()
        telemetry.reasoner_gpu = (
            f"cuda:{asr_info.get('device_index')}" if asr_info.get("device") == "cuda" else str(asr_info.get("device") or "unknown")
        )
        telemetry.media.audio_seconds = float(transcript.get("duration") or 0.0)
        telemetry.candidate_count_after_reranking = len(passages)
        telemetry.evidence_budget_used = len(evidence_items)
        telemetry.rerank_status = "NOT_NEEDED"
        telemetry.citation_verifier_status = "VERBATIM_TRANSCRIPT"
        telemetry.stage_ledger = self._build_stage_ledger(
            evidence_items, passages, {c.candidate_id or c.evidence_id for c in citations}, citation_valid=True,
        )
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings
        telemetry.final_status = "ok"
        record_state(RequestLifecycleState.COMPLETED, {"mode": "verbatim_transcript"})

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action=f"ROUTE_{route.value}",
                    reason_code=route_reason,
                    latency_ms=timings.request_total_ms,
                    candidates_returned=len(passages),
                    new_evidence_count=len(evidence_items),
                    degraded=False,
                )
            ],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )
        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=answer_text,
            citations=citations,
            evidence=evidence_items,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )

    def _build_abstention_response(
        self,
        req_id: str,
        query: str,
        reason: str,
        stop_reason: StopReason,
        outcome: AgentOutcome,
        primary_failure: PrimaryFailureReason,
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
        failure_type: FailureType = FailureType.NO_RETRIEVAL_EVIDENCE,
    ) -> AgentResponse:
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings
        telemetry.primary_failure_reason = primary_failure.value
        telemetry.final_status = "abstained"

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action="ABSTAIN",
                    reason_code=primary_failure.value,
                    latency_ms=timings.request_total_ms,
                    candidates_returned=0,
                    new_evidence_count=0,
                    degraded=False,
                )
            ],
            stop_reason=stop_reason.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE if outcome != AgentOutcome.FAILED else AnswerStatus.TOOL_FAILURE,
            answer=f"Unable to answer request: {reason}",
            citations=[],
            evidence=[],
            stop_reason=stop_reason,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=outcome,
            controller_sufficient=False,
            failure_type=failure_type,
            signals=telemetry.to_dict(),
        )

    def _build_retrieval_only_response(
        self,
        req_id: str,
        query: str,
        evidence: List[SearchEvidence],
        citations: List[EvidenceCitation],
        telemetry: RequestTelemetry,
        timings: StageTimings,
        t0_total: float,
    ) -> AgentResponse:
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings  # stage times were measured but never attached here
        telemetry.final_status = "ok"

        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[
                AgentTraceStep(
                    step=1,
                    action="RETRIEVAL_ONLY",
                    reason_code="RETRIEVAL_ONLY_REQUESTED",
                    latency_ms=timings.request_total_ms,
                    candidates_returned=len(evidence),
                    new_evidence_count=len(evidence),
                    degraded=False,
                )
            ],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=f"Retrieved {len(evidence)} evidence candidates (retrieval_only mode).",
            citations=citations,
            evidence=evidence,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )
