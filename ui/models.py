"""
Data models for the Streamlit UI Thin Client.
Matches the OpenAPI 3.1 contract exposed by the P8.5 FastAPI Gateway.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class OutcomeType(str, Enum):
    ANSWERED_SUPPORTED = "ANSWERED_SUPPORTED"
    ABSTAINED_NO_EVIDENCE = "ABSTAINED_NO_EVIDENCE"
    ABSTAINED_PARTIAL_EVIDENCE = "ABSTAINED_PARTIAL_EVIDENCE"
    FAILED = "FAILED"


@dataclass
class RequestOptions:
    include_evidence: bool = True
    include_trace: bool = True
    timeout_seconds: Optional[float] = None


@dataclass
class SearchRequestPayload:
    query: str
    filters: Optional[Dict[str, Any]] = None
    request_options: RequestOptions = field(default_factory=RequestOptions)

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "query": self.query,
            "request_options": {
                "include_evidence": self.request_options.include_evidence,
                "include_trace": self.request_options.include_trace,
            },
        }
        if self.filters:
            data["filters"] = self.filters
        return data


@dataclass
class PublicTraceStep:
    step: int
    action: str
    reason_code: Optional[str] = None
    latency_ms: float = 0.0
    candidates_returned: int = 0
    new_evidence_count: int = 0
    degraded: bool = False


@dataclass
class CitationItem:
    citation_id: Optional[str] = None
    evidence_id: Optional[str] = None
    source_name: Optional[str] = None
    text: Optional[str] = None
    snippet: Optional[str] = None
    confidence: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceItem:
    evidence_id: Optional[str] = None
    candidate_id: Optional[str] = None
    source_name: Optional[str] = None
    source_id: Optional[str] = None
    modality: str = "TEXT"
    text: Optional[str] = None
    snippet: Optional[str] = None
    score: Optional[float] = None
    reranker_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagnosticsSummary:
    request_id: str
    total_server_ms: float
    queue_wait_ms: float
    agent_execution_ms: float
    steps: int
    tool_calls: int
    model_calls: int
    inspection_calls: int
    stop_reason: str
    controller_sufficient: bool
    index_version: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class SearchResponseData:
    request_id: str
    status: str
    outcome: str
    answer: str
    controller_sufficient: bool
    citations: List[CitationItem] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    public_action_trace: List[PublicTraceStep] = field(default_factory=list)
    stop_reason: str = "UNKNOWN"
    warnings: List[str] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    usage: Dict[str, int] = field(default_factory=dict)
    index_version: Optional[str] = None
    client_roundtrip_ms: Optional[float] = None

    @property
    def diagnostics(self) -> DiagnosticsSummary:
        return DiagnosticsSummary(
            request_id=self.request_id,
            total_server_ms=self.timings_ms.get("total_server_ms", 0.0),
            queue_wait_ms=self.timings_ms.get("queue_wait_ms", 0.0),
            agent_execution_ms=self.timings_ms.get("agent_execution_ms", 0.0),
            steps=self.usage.get("steps", 0),
            tool_calls=self.usage.get("tool_calls", 0),
            model_calls=self.usage.get("model_calls", 0),
            inspection_calls=self.usage.get("inspection_calls", 0),
            stop_reason=self.stop_reason,
            controller_sufficient=self.controller_sufficient,
            index_version=self.index_version,
            warnings=self.warnings,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any], client_roundtrip_ms: Optional[float] = None) -> "SearchResponseData":
        diag = data.get("diagnostics", {})
        timings = dict(data.get("timings_ms") or {})
        usage = dict(data.get("usage") or {})
        if diag and isinstance(diag, dict):
            timings.setdefault("total_server_ms", float(diag.get("total_server_ms", 0.0)))
            timings.setdefault("queue_wait_ms", float(diag.get("queue_wait_ms", 0.0)))
            timings.setdefault("agent_execution_ms", float(diag.get("agent_execution_ms", 0.0)))
            usage.setdefault("steps", int(diag.get("steps", 0)))
            usage.setdefault("tool_calls", int(diag.get("tool_calls", 0)))
            usage.setdefault("model_calls", int(diag.get("model_calls", 0)))
            usage.setdefault("inspection_calls", int(diag.get("inspection_calls", 0)))

        req_id = str(data.get("request_id") or diag.get("request_id") or "")
        stop_reason = str(data.get("stop_reason") or diag.get("stop_reason") or "UNKNOWN")
        sufficient = data.get("controller_sufficient")
        if sufficient is None:
            sufficient = bool(diag.get("controller_sufficient", False))

        raw_trace = data.get("public_action_trace") or data.get("action_trace") or []
        trace_steps = [
            PublicTraceStep(
                step=s.get("step", idx + 1),
                action=s.get("action", "UNKNOWN"),
                reason_code=s.get("reason_code"),
                latency_ms=float(s.get("latency_ms", 0.0)),
                candidates_returned=int(s.get("candidates_returned", s.get("candidate_count", 0))),
                new_evidence_count=int(s.get("new_evidence_count", 0)),
                degraded=bool(s.get("degraded", False)),
            )
            for idx, s in enumerate(raw_trace)
        ]

        citations = [
            CitationItem(
                citation_id=c.get("citation_id") or c.get("id"),
                evidence_id=c.get("evidence_id") or c.get("candidate_id"),
                source_name=c.get("source_name") or c.get("source_id") or c.get("source_uri"),
                text=c.get("text") or c.get("snippet"),
                snippet=c.get("snippet") or c.get("text"),
                confidence=float(c["confidence"]) if "confidence" in c and c["confidence"] is not None else None,
                metadata=c.get("metadata", {}),
            )
            for c in data.get("citations", [])
        ]

        evidence = [
            EvidenceItem(
                evidence_id=e.get("evidence_id") or e.get("id"),
                candidate_id=e.get("candidate_id") or e.get("evidence_id"),
                source_name=e.get("source_name") or e.get("source_id") or e.get("source_uri"),
                source_id=e.get("source_id"),
                modality=str(e.get("modality", "TEXT")).upper(),
                text=e.get("text") or e.get("content") or e.get("snippet"),
                snippet=e.get("snippet") or e.get("content") or e.get("text"),
                score=float(e["score"]) if "score" in e and e["score"] is not None else None,
                reranker_score=float(e["reranker_score"]) if "reranker_score" in e and e["reranker_score"] is not None else None,
                metadata=e.get("metadata", {}),
            )
            for e in data.get("evidence", [])
        ]

        return cls(
            request_id=req_id,
            status=str(data.get("status", "UNKNOWN")),
            outcome=str(data.get("outcome", "FAILED")),
            answer=str(data.get("answer", "")),
            controller_sufficient=bool(sufficient),
            citations=citations,
            evidence=evidence,
            public_action_trace=trace_steps,
            stop_reason=stop_reason,
            warnings=list(data.get("warnings", [])),
            timings_ms=timings,
            usage=usage,
            index_version=data.get("index_version"),
            client_roundtrip_ms=client_roundtrip_ms,
        )


@dataclass
class DependencyStatus:
    name: str
    ready: bool
    endpoint: str
    model_id: Optional[str] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None

    @property
    def status(self) -> str:
        return "healthy" if self.ready else "unhealthy"


@dataclass
class HealthStatus:
    live: bool
    ready: bool
    timestamp: str
    dependencies: Dict[str, DependencyStatus] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class SearchHistoryItem:
    request_id: str
    query: str
    outcome: str
    answer_preview: str
    timestamp: str
    client_roundtrip_ms: float
    response_data: SearchResponseData
