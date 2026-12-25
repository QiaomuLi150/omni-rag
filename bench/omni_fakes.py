"""CPU-only stand-ins for the two backends of the Federated MVP v0, for offline wiring tests and ``bench.omni_smoke dryrun``.

They return output in the real backends' shapes (built from the real ``AgentResponse`` / ``SearchEvidence`` dataclasses for the live one; the key set of ``LectureService._response`` for the lecture one), so the
dispatcher, the route and the normalisers run on realistic structures.  Every answer is marked ``FAKE`` and every id is ``fake:...``: nothing here says anything about retrieval or answer quality, and no gold
label is ever consulted.  They record the arguments they receive so a test can prove what reached the backend.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from src.agent.schemas import AgentOutcome, AgentResponse, AnswerStatus, EvidenceCitation, SearchEvidence, StopReason


def _fid(text: str, i: int) -> str:
    return f"fake:{hashlib.sha1(text.encode()).hexdigest()[:8]}:{i}"


class FakeController:
    """Stands in for ``ProductionMultimodalController``: records ``execute`` kwargs, returns a templated ``AgentResponse``."""

    def __init__(self, outcome: AgentOutcome = AgentOutcome.ANSWERED_SUPPORTED, failure_reason: str = "NONE", raises: Optional[BaseException] = None, ranked: int = 5, deliver: bool = True):
        self.calls: List[Dict[str, Any]] = []
        self.outcome, self.failure_reason, self.raises, self.ranked, self.deliver = outcome, failure_reason, raises, ranked, deliver

    def execute(self, query: str, **kw: Any) -> AgentResponse:
        self.calls.append({"query": query, **kw})
        if self.raises is not None:
            raise self.raises
        ids = [_fid(query, i) for i in range(max(self.ranked, 2))]
        selected = ids[:2] if self.outcome != AgentOutcome.FAILED else []
        evidence = [SearchEvidence(evidence_id=i, candidate_id=i, source_id=f"doc-{n}", source_name=f"doc-{n}", modality="TEXT", text=f"FAKE evidence {n}", page_number=n + 1,
                                   first_stage_rank=n + 1, reranker_score=1.0 - n / 10) for n, i in enumerate(selected)]
        cited = selected[:1] if self.outcome == AgentOutcome.ANSWERED_SUPPORTED and not kw.get("retrieval_only") else []
        citations = [EvidenceCitation(citation_id=f"c{n}", evidence_id=i, source_name="doc-0", page=1, candidate_id=i, citation_token=f"[{i}]", citation_valid=True) for n, i in enumerate(cited)]
        ledger = [{"candidate_id": i, "retrieval_tracks": ["text_dense", "bm25"], "first_stage_rank": n + 1, "reranker_rank": n + 1, "reranker_score": 1.0 - n / 10,
                   "selected_for_context": i in selected, "citation_token": f"[{i}]", "cited": i in cited, "citation_valid": i in cited} for n, i in enumerate(ids[:self.ranked])]
        media = {"images_count": int(bool(kw.get("image"))), "audio_seconds": 0.0, "video_seconds": 0.0, "video_frames": 0, "media_decoding_ms": 0.0}
        metrics = {"route_selected": "FAKE_ROUTE", "routing_reason": "FAKE", "reasoner_model": "FAKE-reader" if self.deliver and not kw.get("retrieval_only") else "", "corpus_scope": kw.get("corpus_scope") or "default",
                   "stage_ledger": ledger, "evidence_candidate_ids": selected if (self.deliver or kw.get("retrieval_only")) else [], "fallbacks": [], "primary_failure_reason": self.failure_reason,
                   "timings": {"routing_ms": 1.0, "retrieval_ms": 2.0}, "media": media, "rerank_status": "OK", "citation_verifier_status": "VERIFIED", "input_modality": "TEXT"}
        return AgentResponse(agent_run_id=kw.get("request_id") or "fake", query=query, status=AnswerStatus.ANSWERED if self.outcome == AgentOutcome.ANSWERED_SUPPORTED else AnswerStatus.INSUFFICIENT_EVIDENCE,
                             answer=(f"Retrieved {len(evidence)} evidence candidates (retrieval_only mode)." if kw.get("retrieval_only") else ("FAKE answer " + cited[0] if cited else "FAKE: no answer")), citations=citations, evidence=evidence, stop_reason=StopReason.EVIDENCE_SUFFICIENT, metrics=metrics,
                             outcome=self.outcome, controller_sufficient=bool(cited))


def fake_lecture_native(query: str, request_id: str = "fake", with_image: bool = False, abstain: bool = False, reader: str = "qwen_text_frames", failures: Optional[List[str]] = None,
                        outcome: Optional[str] = None) -> Dict[str, Any]:
    """The key set ``LectureService._response`` returns, with fake lecture ``fakelec`` ids."""
    m1, m2 = "fakelec@10-40", "fakelec@100-130"
    u1, u2, fr = "fakelec:tw:000012000", "fakelec:ns:p003s01", "fakelec:kf:000020000"
    sent = [] if abstain else [u1, u2]
    moments = [{"moment_id": m1, "t0": 10.0, "t1": 40.0, "standalone_notes": False, "score": 0.9,
                "units_sent": [{"unit_id": u1, "kind": "transcript_window", "t0": 12.0, "t1": 20.0, "section_title": None, "page": None}, {"unit_id": u2, "kind": "notes_section", "t0": None, "t1": None, "section_title": "FAKE section", "page": 3}] if not abstain else []},
               {"moment_id": m2, "t0": 100.0, "t1": 130.0, "standalone_notes": False, "score": 0.5, "units_sent": []}]
    cites = [] if abstain else [{"moment_id": m1, "lecture_id": "fakelec", "time": "0:10-0:40", "t0": 10.0, "t1": 40.0, "standalone_notes": False, "section": None, "page": None, "delivered": True,
                                  "via_time_tag": False, "av_delivered_segments": None, "sources": [{"unit_id": u1, "kind": "transcript_window"}]}]
    out = outcome or ("ABSTAINED_NO_EVIDENCE" if abstain else "ANSWERED_CITED")
    return {"request_id": request_id, "status": "ABSTAINED" if abstain else "ANSWERED", "outcome": out, "answer": "FAKE: no answer" if abstain else f"FAKE answer [{m1}]", "abstained": abstain,
            "route": {"retrieval": "route:text_first", "reader": reader, "selected_model": "FAKE-reader", "mode": "text+frames", "av_policy": "provisional (unvalidated)"},
            "citations": cites, "invalid_citations": [], "uncited_sentences": [], "repaired_citations_unverified": [], "claim_status_counts": {"supported": 1} if cites else {}, "grounded_flag_pipeline": bool(cites),
            "evidence": {"moments": moments, "frames_sent": [{"unit_id": fr, "t": 20.0, "moment": m1}] if not abstain else [], "frames_considered": [{"unit_id": fr, "t": 20.0, "moment": m1}], "user_image": {"width": 8, "height": 8, "delivered_to_reader": True, "used_in_retrieval_vector": True} if with_image else None,
                         "dropped": [], "truncated_units": [], "text_tokens": 10, "image_tokens": 5},
            "modalities": {"delivered": ["text", "frames"], "retrieved_but_not_sent": [], "missing": []}, "fallbacks": [], "failures": list(failures or []), "av": None,
            "delivered_evidence": {"reader": reader, "moments": [] if abstain else [m1], "units": sent, "frames": [] if abstain else [{"unit_id": fr, "t": 20.0, "sha256": "0" * 8}], "segments": None, "anchors": None, "consistency": None, "clip": None},
            "audit": {"stored": False, "reason": "fake"}, "timings_ms": {"validate": 1.0, "embed": 2.0, "retrieve": 3.0, "total": 9.0}, "calls": [], "calls_by_service": {}, "exclusion_check": {"checked_items": 0, "violations": []},
            "temp_files": {"created": 0, "removed": True}, "factual_correctness": "not assessed (human-only)"}


class FakeLectureService:
    """Stands in for ``LectureService``: records ``ask`` arguments."""

    lecture_ids = ["fakelec"]

    def __init__(self, **native_kw: Any):
        self.calls: List[Dict[str, Any]] = []
        self.native_kw = native_kw

    def ask(self, query: str, image: Optional[bytes] = None, request_id: str = "", lectures: Optional[List[str]] = None) -> Dict[str, Any]:
        self.calls.append({"query": query, "image_bytes": None if image is None else len(image), "request_id": request_id, "lectures": lectures})
        return fake_lecture_native(query, request_id, with_image=image is not None, **self.native_kw)

    def close(self) -> None:
        pass
