"""
Observability, Structured Logging, and Prometheus-compatible Metrics Engine.
Tracks request latencies, admission queue times, outcome distributions, and agent resource usage.
Never logs raw prompts, hidden reasoning, or sensitive credentials.
"""

import json
import logging
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger("api.observability")


class Histogram:
    """Prometheus-compatible histogram with explicit buckets."""

    def __init__(self, name: str, description: str, buckets: List[float]):
        self.name = name
        self.description = description
        self.buckets = sorted(buckets)
        self.bucket_counts = {b: 0 for b in self.buckets}
        self.count: int = 0
        self.sum: float = 0.0
        self._samples: List[float] = []

    def observe(self, value: float) -> None:
        self.count += 1
        self.sum += value
        self._samples.append(value)
        # Keep last 5000 samples for exact quantile estimation in diagnostics
        if len(self._samples) > 5000:
            self._samples.pop(0)

        for b in self.buckets:
            if value <= b:
                self.bucket_counts[b] += 1

    def get_quantiles(self) -> Dict[str, float]:
        """Calculates p50, p95, p99 from recorded samples."""
        if not self._samples:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        s = sorted(self._samples)
        n = len(s)
        def idx(q):
            return min(n - 1, max(0, int(math.ceil(q * n)) - 1))
        return {
            "p50": round(s[idx(0.50)], 4),
            "p95": round(s[idx(0.95)], 4),
            "p99": round(s[idx(0.99)], 4),
        }


class MetricsRegistry:
    """In-memory metrics repository formatted for Prometheus exposition."""

    def __init__(self):
        self.requests_total: Dict[str, int] = defaultdict(int)
        self.requests_by_outcome: Dict[str, int] = defaultdict(int)
        self.requests_rejected_total: Dict[str, int] = defaultdict(int)
        self.dependency_error_total: Dict[str, int] = defaultdict(int)
        self.safe_abstention_total: int = 0
        self.deadline_exceeded_total: int = 0

        self.agent_steps_total: int = 0
        self.agent_tool_calls_total: int = 0
        self.agent_model_calls_total: int = 0
        self.agent_inspection_calls_total: int = 0

        self.request_latency_histogram = Histogram(
            name="request_latency_seconds",
            description="Total request server latency in seconds",
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0],
        )

        self.queue_wait_histogram = Histogram(
            name="queue_wait_seconds",
            description="Admission queue wait time in seconds",
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
        )

    def record_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_sec: float,
        queue_wait_sec: float = 0.0,
        outcome: Optional[str] = None,
        stop_reason: Optional[str] = None,
        usage: Optional[Dict[str, int]] = None,
    ) -> None:
        key = f'{method}:{path}:{status_code}'
        self.requests_total[key] += 1
        self.request_latency_histogram.observe(duration_sec)
        self.queue_wait_histogram.observe(queue_wait_sec)

        if outcome:
            self.requests_by_outcome[outcome] += 1
            if outcome in ("ABSTAINED_NO_EVIDENCE", "ABSTAINED_PARTIAL_EVIDENCE"):
                self.safe_abstention_total += 1

        if status_code == 504 or stop_reason == "DEADLINE_EXCEEDED":
            self.deadline_exceeded_total += 1

        if usage:
            self.agent_steps_total += usage.get("steps", 0)
            self.agent_tool_calls_total += usage.get("tool_calls", 0)
            self.agent_model_calls_total += usage.get("model_calls", 0)
            self.agent_inspection_calls_total += usage.get("inspection_calls", 0)

    def record_rejection(self, reason: str = "queue_full") -> None:
        self.requests_rejected_total[reason] += 1

    def record_dependency_error(self, dependency: str) -> None:
        self.dependency_error_total[dependency] += 1

    def to_prometheus_text(
        self,
        active_requests: int = 0,
        queued_requests: int = 0,
        backend_executions_active: int = 0,
        timed_out_backend_executions_active: int = 0,
    ) -> str:
        """Renders Prometheus 0.0.4 text format."""
        lines = []

        # Active & Queued Gauges
        lines.append("# HELP requests_active Current number of active in-flight HTTP requests")
        lines.append("# TYPE requests_active gauge")
        lines.append(f"requests_active {active_requests}")

        lines.append("# HELP backend_executions_active Current number of active backend SearchAgent executions")
        lines.append("# TYPE backend_executions_active gauge")
        lines.append(f"backend_executions_active {backend_executions_active}")

        lines.append("# HELP timed_out_backend_executions_active Current number of timed-out backend executions still running")
        lines.append("# TYPE timed_out_backend_executions_active gauge")
        lines.append(f"timed_out_backend_executions_active {timed_out_backend_executions_active}")

        lines.append("# HELP requests_queued Current number of requests waiting in admission queue")
        lines.append("# TYPE requests_queued gauge")
        lines.append(f"requests_queued {queued_requests}")

        # Total Requests Counter
        lines.append("# HELP requests_total Total number of HTTP requests processed")
        lines.append("# TYPE requests_total counter")
        for k, v in self.requests_total.items():
            method, path, status_code = k.split(":", 2)
            lines.append(f'requests_total{{method="{method}",path="{path}",status="{status_code}"}} {v}')

        # Outcomes Counter
        lines.append("# HELP requests_by_outcome Total requests partitioned by agent outcome")
        lines.append("# TYPE requests_by_outcome counter")
        for outcome, v in self.requests_by_outcome.items():
            lines.append(f'requests_by_outcome{{outcome="{outcome}"}} {v}')

        # Rejections
        lines.append("# HELP requests_rejected_total Total requests rejected by admission control")
        lines.append("# TYPE requests_rejected_total counter")
        for reason, v in self.requests_rejected_total.items():
            lines.append(f'requests_rejected_total{{reason="{reason}"}} {v}')

        # Abstentions & Deadlines
        lines.append(f"safe_abstention_total {self.safe_abstention_total}")
        lines.append(f"deadline_exceeded_total {self.deadline_exceeded_total}")

        # Agent Resource Usage
        lines.append(f"agent_steps_total {self.agent_steps_total}")
        lines.append(f"agent_tool_calls_total {self.agent_tool_calls_total}")
        lines.append(f"agent_model_calls_total {self.agent_model_calls_total}")
        lines.append(f"agent_inspection_calls_total {self.agent_inspection_calls_total}")

        # Dependency Errors
        for dep, count in self.dependency_error_total.items():
            lines.append(f'dependency_error_total{{dependency="{dep}"}} {count}')

        # Histograms
        for hist in [self.request_latency_histogram, self.queue_wait_histogram]:
            lines.append(f"# HELP {hist.name} {hist.description}")
            lines.append(f"# TYPE {hist.name} histogram")
            for b in hist.buckets:
                # observe() already increments every matching <= bucket.
                lines.append(f'{hist.name}_bucket{{le="{b}"}} {hist.bucket_counts[b]}')
            lines.append(f'{hist.name}_bucket{{le="+Inf"}} {hist.count}')
            lines.append(f"{hist.name}_sum {round(hist.sum, 4)}")
            lines.append(f"{hist.name}_count {hist.count}")

        return "\n".join(lines) + "\n"


# Global singleton
metrics_registry = MetricsRegistry()


def log_structured_request(
    request_id: str,
    method: str,
    path: str,
    status_code: int,
    total_latency_ms: float,
    queue_wait_ms: float,
    outcome: Optional[str] = None,
    stop_reason: Optional[str] = None,
    controller_sufficient: Optional[bool] = None,
    citation_count: int = 0,
    evidence_count: int = 0,
    usage: Optional[Dict[str, int]] = None,
    error: Optional[str] = None,
) -> None:
    """Logs sanitized, structured JSON log record."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "method": method,
        "path": path,
        "status_code": status_code,
        "total_latency_ms": round(total_latency_ms, 2),
        "queue_wait_ms": round(queue_wait_ms, 2),
        "outcome": outcome,
        "stop_reason": stop_reason,
        "controller_sufficient": controller_sufficient,
        "citation_count": citation_count,
        "evidence_count": evidence_count,
        "usage": usage or {},
        "error": error,
    }
    logger.info("HTTP_REQUEST %s", json.dumps(record))
