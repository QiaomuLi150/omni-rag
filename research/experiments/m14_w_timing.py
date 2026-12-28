"""Privacy-aware stage timing for the M14-W offline benchmark harness.

This is deliberately a benchmark/protocol utility rather than production
request instrumentation.  It records stage names, monotonic durations,
statuses, and model-call accounting only; it accepts no media, question,
source text, or model response payloads.
"""

from __future__ import annotations

import time
from typing import Any, Mapping


TIMING_SCHEMA = "omni.m14_w_stage_timing/v1"
REQUIRED_STAGES = (
    "request_accepted",
    "source_authorized",
    "audio_preparation",
    "native_dispatch",
    "native_persisted",
    "native_direct_complete",
    "guided_dispatch",
    "grounding_complete",
    "request_finalized",
)
MODEL_CALL_KEYS = ("minicpm", "guided_qwen", "direct_qwen")


class StageTimer:
    """Collect one ordered, non-sensitive trace for a single request."""

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._active: tuple[str, int, dict[str, int]] | None = None
        self._finished = False

    def start(self, stage: str, *, model_calls: Mapping[str, int] | None = None) -> None:
        if self._finished:
            raise ValueError("cannot add a stage after request_finalized")
        if stage not in REQUIRED_STAGES:
            raise ValueError(f"unknown M14-W stage: {stage}")
        if self._active is not None:
            raise ValueError("a stage is already active")
        if any(event["stage"] == stage for event in self._events):
            raise ValueError(f"stage already recorded: {stage}")
        calls = {key: int((model_calls or {}).get(key, 0)) for key in MODEL_CALL_KEYS}
        if any(value < 0 for value in calls.values()):
            raise ValueError("model-call deltas cannot be negative")
        self._active = (stage, time.perf_counter_ns(), calls)

    def stop(self, *, status: str = "ok") -> None:
        if self._active is None:
            raise ValueError("no stage is active")
        stage, started_ns, calls = self._active
        ended_ns = time.perf_counter_ns()
        self._events.append(
            {
                "stage": stage,
                "started_ns": started_ns,
                "ended_ns": ended_ns,
                "duration_ms": round((ended_ns - started_ns) / 1_000_000, 3),
                "status": str(status),
                "model_call_delta": calls,
            }
        )
        self._active = None
        if stage == "request_finalized":
            self._finished = True

    def measure(
        self,
        stage: str,
        *,
        status: str = "ok",
        model_calls: Mapping[str, int] | None = None,
    ) -> None:
        self.start(stage, model_calls=model_calls)
        self.stop(status=status)

    def finish(self, *, status: str = "ok") -> dict[str, Any]:
        if self._active is not None:
            raise ValueError("cannot finish while a stage is active")
        if not self._finished:
            self.measure("request_finalized", status=status)
        trace = {
            "schema": TIMING_SCHEMA,
            "privacy": "stage metadata only; no media, question, source text, or model response",
            "events": list(self._events),
            "model_calls": {
                key: sum(event["model_call_delta"][key] for event in self._events)
                for key in MODEL_CALL_KEYS
            },
        }
        validate_timing_trace(trace)
        return trace


def validate_timing_trace(
    trace: Mapping[str, Any],
    *,
    expected_model_calls: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate stage completeness, monotonicity, and call accounting."""
    if trace.get("schema") != TIMING_SCHEMA:
        raise ValueError("unexpected M14-W timing schema")
    events = trace.get("events")
    if not isinstance(events, list):
        raise ValueError("timing events must be a list")
    names = [event.get("stage") for event in events if isinstance(event, Mapping)]
    if names != list(REQUIRED_STAGES):
        raise ValueError("timing stages are incomplete, reordered, or duplicated")
    previous_start = -1
    previous_end = -1
    totals = {key: 0 for key in MODEL_CALL_KEYS}
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("timing event must be an object")
        started = event.get("started_ns")
        ended = event.get("ended_ns")
        duration = event.get("duration_ms")
        if not isinstance(started, int) or not isinstance(ended, int) or ended < started:
            raise ValueError("timing timestamps are not monotonic")
        if started < previous_start or ended < previous_end:
            raise ValueError("timing timestamps move backwards")
        if not isinstance(duration, (int, float)) or duration < 0:
            raise ValueError("timing duration is negative or missing")
        calls = event.get("model_call_delta")
        if not isinstance(calls, Mapping):
            raise ValueError("model-call accounting is missing")
        for key in MODEL_CALL_KEYS:
            value = calls.get(key)
            if not isinstance(value, int) or value < 0:
                raise ValueError("model-call delta is invalid")
            totals[key] += value
        previous_start, previous_end = started, ended
    recorded_totals = trace.get("model_calls")
    if recorded_totals != totals:
        raise ValueError("aggregate model-call accounting does not match stage deltas")
    if totals["direct_qwen"]:
        raise ValueError("native-direct timing cannot hide a direct Qwen call")
    if expected_model_calls is not None:
        expected = {key: int(expected_model_calls.get(key, 0)) for key in MODEL_CALL_KEYS}
        if totals != expected:
            raise ValueError(f"unexpected model-call totals: {totals} != {expected}")
    return {
        "valid": True,
        "schema": TIMING_SCHEMA,
        "stages": len(events),
        "model_calls": dict(totals),
        "duration_ms": round(sum(float(event["duration_ms"]) for event in events), 3),
    }


def run_fake_timing(delays_s: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Exercise the full stage order with local fake-provider accounting."""
    delays = delays_s or {}
    timer = StageTimer()
    for stage in REQUIRED_STAGES:
        if stage == "native_dispatch":
            calls = {"minicpm": 1}
        elif stage == "guided_dispatch":
            calls = {"guided_qwen": 1}
        else:
            calls = None
        timer.start(stage, model_calls=calls)
        delay = float(delays.get(stage, 0.0))
        if delay < 0:
            raise ValueError("fake delay cannot be negative")
        if delay:
            time.sleep(delay)
        timer.stop()
    return timer.finish()
