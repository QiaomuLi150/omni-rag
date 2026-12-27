"""Privacy-aware operator trace storage for completed search requests.

The public API gets a small allowlisted telemetry summary.  Detailed stage
identities are available only through a separately keyed operator endpoint and
are stored without query, evidence, prompt, answer, or media contents.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import stat
import time
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from fastapi import HTTPException, Request


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,256}$")
_IDENTITY_FIELDS = {
    "candidate_id", "source_id", "evidence_id", "authorized_source_ids", "selected_evidence_ids",
    "delivered_canonical_evidence_ids", "evidence_order", "candidate_ids", "truncated_candidate_ids",
    "input_candidate_ids", "truncated_before_reranker_ids", "output_candidate_ids", "selected_ids",
    "delivered_ids", "evidence_candidate_ids", "context_image_candidate_ids",
    "context_truncated_candidate_ids", "context_omitted_candidate_ids", "omitted_candidate_ids",
}
_PUBLIC_FIELDS = {
    "route_selected", "primary_failure_reason", "final_status", "input_modality",
    "query_length", "retrieval_channels", "candidate_count_before_fusion",
    "candidate_count_after_fusion", "candidate_count_after_reranking",
    "reranker_candidate_count", "rerank_status", "evidence_budget_requested",
    "evidence_budget_used", "citation_verifier_status", "reader_physical_dispatch_count",
    "reader_provider_call_count", "context_budget_mode", "context_budget_status",
    "context_model_limit", "context_estimated_input_tokens", "context_estimated_total_tokens",
    "context_images_constructed", "context_images_delivered", "context_images_rejected",
    "chartqa_structured_ocr_status", "typed_contract_status", "calculations_count",
}
_PUBLIC_TIMING_FIELDS = {
    "request_total_ms", "queue_wait_ms", "preprocess_ms", "ocr_ms", "routing_ms", "asr_ms",
    "retrieval_text_ms", "retrieval_visual_ms", "retrieval_audio_ms", "retrieval_video_ms",
    "retrieval_total_ms", "fusion_ms", "second_stage_retrieval_ms", "expansion_ms",
    "reranking_ms", "evidence_assembly_ms", "selection_latency_ms", "evidence_text_packaging_ms",
    "native_image_packaging_ms", "generation_ms", "verification_ms", "query_translation_ms", "total_ms",
}
_PUBLIC_TOKEN_FIELDS = {
    "input_tokens", "output_tokens", "total_tokens", "evidence_tokens", "estimated", "usage_status",
}
_PUBLIC_MEDIA_FIELDS = {"audio_seconds", "video_seconds", "video_frames", "images_count", "media_decoding_ms"}

_TRACE_KEYS = {
    "schema", "channels", "fusion", "dense", "sparse", "elements", "candidates",
    "candidate_id", "source_id", "page", "rank", "score", "rrf_score", "dense_score",
    "sparse_score", "first_stage_ranks", "first_stage_scores", "retrieval_tracks",
    "enabled", "limit", "disabled_reason", "candidate_count", "candidate_count_before_final_cutoff",
    "truncated_candidate_ids", "candidate_ids", "policy", "stage_latency_ms", "fusion_ms",
    "parent_resolution_ms", "reranker", "status", "input_candidate_ids", "input_count",
    "truncated_before_reranker_ids", "output_candidate_ids", "output_ranks", "output_scores",
    "rerank_score", "rerank_text_score", "evidence_selection", "selector", "budget",
    "selected_ids", "delivered_ids", "selected_reasons", "removed", "capacity_refusals",
    "reason", "kind", "selected_for_context", "cited", "citation_valid", "citation_token",
    "first_stage_rank", "reranker_rank", "selected", "limit", "channels",
    "query_length", "input_modalities", "retrieval_only", "retrieval_channels",
    "document_id_count", "retrieval_k", "max_evidence_segments", "requested_modalities",
    "outcome", "abstained", "stop_reason", "primary_failure_reason", "citation_count",
    "evidence_count", "http_status", "trace_completeness", "state", "timestamp", "elapsed_ms",
    "preprocess_ms", "ocr_ms", "routing_ms", "asr_ms", "retrieval_text_ms", "retrieval_visual_ms",
    "retrieval_audio_ms", "retrieval_total_ms", "second_stage_retrieval_ms", "expansion_ms",
    "evidence_assembly_ms", "selection_latency_ms", "generation_ms", "verification_ms",
    "query_translation_ms", "request_total_ms", "queue_wait_ms", "deadline_seconds",
    "remaining_seconds", "cancelled", "cancellation_source", "terminal_status",
    "logical_dispatch_count", "physical_dispatch_count", "blocked_count", "outstanding_local_calls",
    "remote_cancellation", "downstream_dispatches", "blocked_stages", "provider_attempt_count",
    "provider_attempt_count_exact", "usage_status", "estimated", "audio_seconds", "video_seconds",
    "video_frames", "images_count", "media_decoding_ms", "context_model_limit",
    "context_estimated_input_tokens", "context_estimated_total_tokens", "context_images_constructed",
    "context_images_delivered", "context_images_rejected", "calculations_count", "fence_reason",
    "physical_dispatches", "authorized_logical_steps", "stage_id", "model_route", "attempt_number",
    "parent_dispatch_id", "logical_key", "started_at", "finished_at", "total_budget",
    "authorized_step_count", "completed_generation_count", "unresolved_generation_count",
    "provider_consumption", "image_cap", "payload_count", "source_duration_s", "source_fps",
    "selected_intervals_s", "selected_duration_s", "frame_times_s", "interval_frame_counts",
    "delivered_frame_count", "output_fps", "timestamp_mapping", "clip_frame_index",
    "source_timestamp_s", "step_index", "source_frame_timestamp_s", "audio_start_s", "audio_end_s",
    "steps", "frames", "audio_parts", "source_intervals_s", "multimodal_channel_stats",
    "multimodal_required_modalities", "multimodal_delivered_modalities", "multimodal_linked_source_id",
    "temporal_video_handoff", "joint_av_delivery", "reader_execution", "reader_physical_dispatch_count",
    "reader_provider_call_count", "first_stage_top1_score", "first_stage_top2_score",
    "first_stage_top1_top2_margin", "best_relevance", "rerank_cache_status", "route_probe",
    "context_budget_mode", "context_budget_status", "context_image_candidate_ids", "routing_reason",
    "query_translation", "fallbacks",
    "corpus_scope", "corpus_collection", "corpus_selection", "corpus_dense_vector",
    "corpus_bm25_enabled", "initial_K", "final_K", "rerank_status", "evidence_candidate_ids",
    "evidence_id", "modality", "page_number", "start_timestamp", "end_timestamp",
}
def _finite_number(value: Any) -> Optional[float | int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return round(value, 6)
    return None


def _safe_code(value: Any) -> Optional[str]:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value):
        return value
    return None


def _safe_identity(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        return None
    if value.startswith("/") or "\\" in value or any(part == ".." for part in value.split("/")):
        return None
    return value


def _trace_request_id(value: Any) -> str:
    text = str(value or "")
    if _REQUEST_ID_RE.fullmatch(text):
        return text
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:32]
    return f"req_{digest}"


def safe_public_code(value: Any) -> Optional[str]:
    """Expose only bounded machine-readable codes in public API fields."""
    return _safe_code(value)


def public_telemetry_projection(telemetry: Mapping[str, Any]) -> Dict[str, Any]:
    """Return low-cardinality operational fields safe for ordinary API clients."""
    result: Dict[str, Any] = {}
    for key in _PUBLIC_FIELDS:
        if key not in telemetry:
            continue
        value = telemetry[key]
        if key in {"route_selected", "primary_failure_reason", "final_status", "input_modality", "rerank_status", "citation_verifier_status", "context_budget_mode", "context_budget_status", "chartqa_structured_ocr_status", "typed_contract_status"}:
            safe = _safe_code(value)
            if safe is not None:
                result[key] = safe
        elif key == "retrieval_channels":
            if isinstance(value, list):
                result[key] = [code for item in value[:8] if (code := _safe_code(item)) is not None]
        elif (number := _finite_number(value)) is not None:
            result[key] = number
    calculations = telemetry.get("calculations")
    if isinstance(calculations, list):
        result["calculations_count"] = min(len(calculations), 1000)
    delivery = telemetry.get("reader_delivery")
    if isinstance(delivery, Mapping):
        # Counts only: an abstention returns no evidence, so this is where a
        # caller learns that selected evidence could not be given to the reader.
        for source, key in (("withheld", "reader_withheld_count"), ("handed_to_vision_reader", "reader_image_handoff_count"),
                            ("truncated", "reader_truncated_count")):
            if isinstance(delivery.get(source), list):
                result[key] = min(len(delivery[source]), 1000)
        if isinstance(delivery.get("partial"), list):
            # Items, not rows: one item can lack both its image and its recording.
            result["reader_partial_count"] = min(
                len({str(row.get("candidate_id")) for row in delivery["partial"] if isinstance(row, Mapping)}), 1000)

    sent = telemetry.get("media_delivery")
    if isinstance(sent, Mapping):
        # What form the recording or video took, without naming it.
        if (form := _safe_code(sent.get("representation"))) is not None:
            result["media_representation"] = form
        inputs = sent.get("reader_inputs")
        if isinstance(inputs, list):
            result["reader_inputs"] = [
                {"candidate_id": str(row.get("candidate_id"))[:200], "form": str(row.get("form"))}
                for row in inputs[:64]
                if isinstance(row, dict) and row.get("form") in {"NATIVE_AUDIO", "NATIVE_VIDEO", "SPEECH_TEXT", "TEXT"}
            ]
        if isinstance(sent.get("speech_passages_as_text"), list):
            result["reader_speech_passage_count"] = min(len(sent["speech_passages_as_text"]), 1000)

    timings = telemetry.get("timings")
    if isinstance(timings, Mapping):
        result["timings"] = {
            key: number for key, value in timings.items()
            if key in _PUBLIC_TIMING_FIELDS and (number := _finite_number(value)) is not None
        }
    tokens = telemetry.get("tokens")
    if isinstance(tokens, Mapping):
        token_summary = {}
        for key, value in tokens.items():
            if key not in _PUBLIC_TOKEN_FIELDS:
                continue
            if key == "estimated" and isinstance(value, bool):
                token_summary[key] = value
            elif key == "usage_status" and (safe := _safe_code(value)) is not None:
                token_summary[key] = safe
            elif (number := _finite_number(value)) is not None:
                token_summary[key] = number
        result["tokens"] = token_summary
    media = telemetry.get("media")
    if isinstance(media, Mapping):
        result["media"] = {
            key: number for key, value in media.items()
            if key in _PUBLIC_MEDIA_FIELDS and (number := _finite_number(value)) is not None
        }
    # Never forward unknown keys. In particular, this excludes prompts,
    # calculation operands, source/candidate identities, raw traces, and hashes.
    return result


def _project_tree(value: Any, *, depth: int = 0) -> Any:
    """Project trace structures using a closed key set and strict size bounds."""
    if depth > 8:
        return None
    if isinstance(value, Mapping):
        projected: Dict[str, Any] = {}
        for raw_key, child in islice(value.items(), 1000):
            key = str(raw_key)
            if key in {"channels", "multimodal_channel_stats"} and isinstance(child, Mapping):
                channel_names = {"dense", "sparse", "elements", "text", "visual", "audio", "video", "image", "table"}
                channel_values = {}
                for channel, channel_value in islice(child.items(), 16):
                    if str(channel) not in channel_names:
                        continue
                    clean_value = _project_tree(channel_value, depth=depth + 1)
                    if clean_value is not None:
                        channel_values[str(channel)] = clean_value
                if channel_values:
                    projected[key] = channel_values
                continue
            extra_keys = {
                "text_chars", "source_text_chars", "delivered_text_chars", "truncated", "truncation_reason",
                "table_structure_available", "table_structure_delivered", "source_component_count",
                "provider_call_count", "provider_call_count_exact", "dispatch_started", "terminal_state",
                "transport_status", "completion_status", "provider_status", "finish_reason", "usage_available",
                "input_tokens", "output_tokens", "total_tokens", "error_type", "authorized_step_id",
                "dispatch_id", "route", "model", "generation", "max_tokens", "temperature",
                "answer_contract", "evidence_format", "structured_output", "schema_sha256", "citation_id_count",
                "prompt_chars", "media", "kind", "length", "hmac_sha256", "evidence_contract",
                "authorized_source_ids", "selected_evidence_ids", "delivered_canonical_evidence_ids",
                "evidence_order", "evidence_blocks", "representation", "delivered", "source_context_components",
                "count", "identity_status", "reader_input_fingerprint", "reader_input_fingerprint_status",
                "reader_input_fingerprint_dispatch_count", "reader_intervention", "name", "dispatches",
                "format", "mode", "text_packaging_elapsed_ms", "max_evidence_chars", "max_chars_per_evidence",
                "blocks", "source_document_count", "source_component_count", "table_blocks_available",
                "table_blocks_serialized", "table_blocks_truncated", "event", "omitted_candidate_ids",
                "context_image_candidate_ids", "context_truncated_candidate_ids", "context_omitted_candidate_ids",
                "provider_model",
            }
            numeric_metric = key.endswith(("_ms", "_count", "_tokens", "_seconds", "_score", "_rank"))
            if key not in _TRACE_KEYS and key not in extra_keys and not numeric_metric:
                continue
            if key == "timestamp" and isinstance(child, str):
                try:
                    datetime.fromisoformat(child.replace("Z", "+00:00"))
                except ValueError:
                    continue
                projected[key] = child[:40]
                continue
            if key == "model" and isinstance(child, str) and len(child) <= 160 and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", child):
                projected[key] = child
                continue
            if key in {"downstream_dispatches", "blocked_stages", "output_ranks", "output_scores", "first_stage_ranks", "first_stage_scores", "selected_reasons"} and isinstance(child, Mapping):
                keyed = {}
                for map_key, map_value in islice(child.items(), 500):
                    safe_key = _safe_identity(str(map_key)) if key in {"output_ranks", "output_scores", "selected_reasons"} else _safe_code(str(map_key))
                    clean_value = _project_tree(map_value, depth=depth + 1)
                    if safe_key and clean_value is not None:
                        keyed[safe_key] = clean_value
                if keyed:
                    projected[key] = keyed
                continue
            if key in _IDENTITY_FIELDS and isinstance(child, (list, tuple)):
                identities = [identity for item in child[:1000] if (identity := _safe_identity(item)) is not None]
                if identities:
                    projected[key] = identities
                continue
            if key in _IDENTITY_FIELDS and isinstance(child, str):
                identity = _safe_identity(child)
                if identity:
                    projected[key] = identity
                continue
            clean = _project_tree(child, depth=depth + 1)
            if clean is not None:
                projected[key] = clean
        return projected
    if isinstance(value, (list, tuple)):
        return [item for child in value[:1000] if (item := _project_tree(child, depth=depth + 1)) is not None]
    if isinstance(value, bool) or value is None:
        return value
    if (number := _finite_number(value)) is not None:
        return number
    if isinstance(value, str):
        # Free-form error messages and prose are intentionally excluded.
        code = _safe_code(value)
        return code
    return None


def _project_lifecycle(rows: Any) -> list[Dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows[:200]:
        if not isinstance(row, Mapping):
            continue
        item: Dict[str, Any] = {}
        state = _safe_code(row.get("state"))
        if state:
            item["state"] = state
        timestamp = row.get("timestamp")
        if isinstance(timestamp, str) and len(timestamp) <= 40 and _SAFE_CODE_RE.fullmatch(timestamp.replace("+", ":")):
            item["timestamp"] = timestamp
        elapsed = _finite_number(row.get("elapsed_ms"))
        if elapsed is not None:
            item["elapsed_ms"] = elapsed
        if item:
            result.append(item)
    return result


def _project_reader_dispatches(rows: Any) -> list[Dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    result = []
    keys = {
        "authorized_step_id", "reason", "route", "model", "generation", "answer_contract",
        "evidence_format", "structured_output", "prompt_chars", "media", "evidence_contract",
        "reader_input_fingerprint", "reader_input_fingerprint_status", "dispatch_started",
        "provider_call_count", "provider_call_count_exact", "provider_status", "finish_reason",
        "usage_available", "input_tokens", "output_tokens", "finished", "terminal_state",
        "transport_status", "completion_status", "error_type", "fence_reason",
    }
    for row in rows[:32]:
        if not isinstance(row, Mapping):
            continue
        limited = {key: value for key, value in row.items() if key in keys}
        projected = _project_tree(limited)
        if projected:
            result.append(projected)
    return result


def _project_evidence_pack(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    allowed = {
        "format", "mode", "status", "max_evidence_chars", "max_chars_per_evidence",
        "source_document_count", "source_component_count", "table_blocks_available",
        "table_blocks_serialized", "table_blocks_truncated", "text_packaging_elapsed_ms",
        "blocks", "omitted_candidate_ids", "context_image_candidate_ids",
        "context_truncated_candidate_ids", "context_omitted_candidate_ids",
        "context_images_constructed", "context_images_delivered", "context_images_rejected",
        "native_image_packaging_ms", "evidence_text_packaging_elapsed_ms",
    }
    return _project_tree({key: item for key, item in value.items() if key in allowed}) or {}


def _project_evidence_identities(items: Any) -> list[Dict[str, Any]]:
    if not isinstance(items, (list, tuple)):
        return []
    rows = []
    fields = ("candidate_id", "evidence_id", "source_id", "page_number", "modality", "start_timestamp", "end_timestamp")
    for item in items[:100]:
        if isinstance(item, Mapping):
            row = {field: item.get(field) for field in fields if item.get(field) is not None}
        else:
            row = {field: getattr(item, field, None) for field in fields if getattr(item, field, None) is not None}
        projected = _project_tree(row)
        if projected:
            rows.append(projected)
    return rows


def build_operator_trace(
    *,
    request_id: str,
    request_profile: Mapping[str, Any],
    telemetry: Mapping[str, Any],
    result: Mapping[str, Any],
    execution_snapshot: Optional[Mapping[str, Any]] = None,
    evidence_items: Any = (),
) -> Dict[str, Any]:
    """Build the durable, operator-only request record from safe projections."""
    request_safe = {
        key: value for key, value in request_profile.items()
        if key in {
            "corpus_scope", "query_length", "input_modalities", "retrieval_only", "document_id_count",
            "retrieval_k", "max_evidence_segments", "requested_modalities", "retrieval_channels",
        }
    }
    trace = {
        "schema": "omni-operator-trace-v1",
        "request_id": _trace_request_id(request_id),
        "recorded_at_unix_ms": int(time.time() * 1000),
        "trace_completeness": "CONTROLLER_RESULT",
        "request_profile": _project_tree(request_safe),
        "corpus": _project_tree({
            key: telemetry.get(key) for key in (
                "corpus_scope", "corpus_collection", "corpus_selection", "corpus_dense_vector", "corpus_bm25_enabled",
            ) if telemetry.get(key) is not None
        }),
        "result": _project_tree({key: result.get(key) for key in ("route", "outcome", "status", "abstained", "stop_reason", "primary_failure_reason", "citation_count", "evidence_count", "http_status") if key in result}),
        "lifecycle": _project_lifecycle(telemetry.get("lifecycle_states")),
        "timings": _project_tree(telemetry.get("timings") or {}),
        "retrieval_trace": _project_tree(telemetry.get("retrieval_trace") or {}),
        "retrieval_depth": _project_tree({
            key: telemetry.get(key) for key in ("initial_K", "final_K", "candidate_count_before_fusion", "candidate_count_after_fusion", "candidate_count_after_reranking", "reranker_candidate_count", "rerank_status") if telemetry.get(key) is not None
        }),
        "routing": _project_tree({
            key: telemetry.get(key) for key in ("routing_reason", "query_translation", "route_probe", "fallbacks") if telemetry.get(key) is not None
        }),
        "stage_ledger": _project_tree(telemetry.get("stage_ledger") or []),
        "selected_evidence": _project_evidence_identities(evidence_items),
        "physical_delivery": _project_tree({
            key: telemetry.get(key) for key in (
                "evidence_candidate_ids", "context_image_candidate_ids",
                "context_truncated_candidate_ids", "context_omitted_candidate_ids",
                "context_images_constructed", "context_images_delivered", "context_images_rejected",
                "multimodal_delivered_modalities", "native_evidence_packaging",
            ) if telemetry.get(key) not in (None, {}, [])
        }),
        "selection": _project_tree(telemetry.get("evidence_selection_diagnostics") or {}),
        "evidence_packaging": _project_evidence_pack(telemetry.get("evidence_pack_observation") or {}),
        "native_evidence_packaging": _project_tree(telemetry.get("native_evidence_packaging") or {}),
        "reader_dispatches": _project_reader_dispatches(telemetry.get("reader_dispatches") or []),
        "dispatch_accounting": _project_tree(telemetry.get("inference_dispatches") or {}),
        "multimodal": _project_tree({
            key: telemetry.get(key) for key in (
                "multimodal_channel_stats", "multimodal_required_modalities",
                "multimodal_delivered_modalities", "multimodal_linked_source_id",
                "temporal_video_handoff", "joint_av_delivery", "reader_execution",
            ) if telemetry.get(key) not in (None, {}, [])
        }),
        "trace_coverage": {
            "retrieval_funnel": "AVAILABLE" if telemetry.get("retrieval_trace") else "NOT_CAPTURED_OR_EMPTY",
            "candidate_ledger": "AVAILABLE" if telemetry.get("stage_ledger") else "NOT_CAPTURED_OR_EMPTY",
            "reader_dispatch": "AVAILABLE" if telemetry.get("reader_dispatches") else "NOT_CAPTURED_OR_EMPTY",
        },
        "usage": public_telemetry_projection(telemetry).get("tokens", {}),
        "summary": public_telemetry_projection(telemetry),
    }
    if execution_snapshot:
        trace["execution"] = _project_tree(execution_snapshot)
    # Clamp serialized records. A malformed or unexpectedly large internal
    # trace cannot turn observability into unbounded disk consumption.
    encoded = json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > 256 * 1024:
        trace["retrieval_trace"] = {"status": "OMITTED_SIZE_LIMIT"}
        trace["stage_ledger"] = []
        trace["selection"] = {"status": "OMITTED_SIZE_LIMIT"}
        trace["reader_dispatches"] = []
        trace["evidence_packaging"] = {"status": "OMITTED_SIZE_LIMIT"}
        trace["trace_truncated"] = True
    if len(json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 256 * 1024:
        trace = {
            "schema": "omni-operator-trace-v1",
            "request_id": _trace_request_id(request_id),
            "recorded_at_unix_ms": int(time.time() * 1000),
            "trace_completeness": "STRUCTURAL_TRACE_OMITTED_SIZE_LIMIT",
            "request_profile": _project_tree(request_safe),
            "result": _project_tree({key: result.get(key) for key in ("route", "outcome", "status", "abstained", "stop_reason", "primary_failure_reason", "citation_count", "evidence_count", "http_status") if key in result}),
            "trace_coverage": {"retrieval_funnel": "OMITTED_SIZE_LIMIT", "candidate_ledger": "OMITTED_SIZE_LIMIT", "reader_dispatch": "OMITTED_SIZE_LIMIT"},
            "trace_truncated": True,
        }
    return trace


def build_incomplete_operator_trace(
    *, request_id: str, request_profile: Mapping[str, Any], http_status: int,
    execution_snapshot: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Record a summary-only lifecycle when request execution did not return a trace."""
    record: Dict[str, Any] = {
        "schema": "omni-operator-trace-v1",
        "request_id": _trace_request_id(request_id),
        "recorded_at_unix_ms": int(time.time() * 1000),
        "trace_completeness": "REQUEST_SUMMARY_ONLY",
        "request_profile": _project_tree({
            key: value for key, value in request_profile.items()
            if key in {"corpus_scope", "query_length", "input_modalities", "retrieval_only", "document_id_count", "retrieval_k", "max_evidence_segments", "requested_modalities", "retrieval_channels"}
        }),
        "result": {"http_status": int(http_status)},
    }
    if execution_snapshot:
        record["execution"] = _project_tree(execution_snapshot)
    return record


_INGESTION_STAGES = {
    "request_validation", "source_staging", "pdf_page_validation", "parse_chunk",
    "vector_reuse_lookup", "dense_embedding", "index_payload_prepare", "qdrant_upsert",
    "sparse_index_fit", "collection_create", "index_validation", "manifest_write",
    "registry_activation", "av_media_probe", "av_segment_embed_upsert", "av_index_validation",
    "av_manifest_registry_activation", "ingestion_complete",
}
_INGESTION_METRICS = {
    "elapsed_ms", "files", "upload_bytes", "elements", "kind", "pages", "source_documents", "items",
    "item_kinds", "ocr_pages", "vectors_reused", "batch_items", "vectors_requested", "vectors_returned",
    "provider_attempts", "points_prepared", "sparse_enabled", "points", "points_upserted", "documents",
    "active", "estimated_windows", "total_duration_seconds", "expected_items", "validated_items",
    "embedding_calls", "payload_indexes", "batches", "repetitions",
}


def _project_count_map(value: Any, *, limit: int = 16) -> Dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, int] = {}
    for key, count in islice(value.items(), limit):
        name = _safe_code(str(key))
        if name and isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 10_000_000:
            result[name] = count
    return result


def build_ingestion_operator_trace(
    *,
    request_id: str,
    stages: Any,
    http_status: int,
    outcome: str,
    result: Optional[Mapping[str, Any]] = None,
    failure_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a content-free ingestion trace from fixed, structured stage events."""
    projected_stages: list[Dict[str, Any]] = []
    if isinstance(stages, list):
        for row in stages[:200]:
            if not isinstance(row, Mapping):
                continue
            stage = row.get("stage")
            status = row.get("status")
            if not isinstance(stage, str) or stage not in _INGESTION_STAGES:
                continue
            if not isinstance(status, str) or status not in {"STARTED", "COMPLETED", "FAILED"}:
                continue
            item: Dict[str, Any] = {"stage": stage, "status": status}
            for key, value in row.items():
                if key not in _INGESTION_METRICS:
                    continue
                if key in {"item_kinds", "embedding_calls"}:
                    counts = _project_count_map(value)
                    if counts:
                        item[key] = counts
                elif key == "provider_attempts":
                    if value == "NOT_CAPTURED":
                        item[key] = value
                elif key == "kind":
                    if isinstance(value, str) and value in {"text", "pages", "images", "audio", "video"}:
                        item[key] = value
                elif isinstance(value, bool):
                    item[key] = value
                elif (number := _finite_number(value)) is not None and number >= 0:
                    item[key] = number
            projected_stages.append(item)

    safe_result: Dict[str, Any] = {}
    if isinstance(result, Mapping):
        for key in ("kind", "scope", "collection", "version"):
            value = result.get(key)
            if key == "kind" and isinstance(value, str) and value in {"text", "pages", "images", "audio", "video"}:
                safe_result[key] = value
            elif key in {"scope", "collection", "version"} and (safe := _safe_identity(value)) is not None:
                safe_result[key] = safe
        for key in ("documents", "items", "elapsed_seconds"):
            value = result.get(key)
            if (number := _finite_number(value)) is not None and number >= 0:
                safe_result[key] = number
        digest = result.get("manifest_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            safe_result["manifest_sha256"] = digest
        calls = _project_count_map(result.get("embedding_calls"), limit=8)
        if calls:
            safe_result["embedding_calls"] = calls

    outcome_code = _safe_code(outcome) or "UNKNOWN"
    failure = _safe_code(failure_code) if failure_code else None
    record: Dict[str, Any] = {
        "schema": "omni-ingestion-trace-v1",
        "request_id": _trace_request_id(request_id),
        "recorded_at_unix_ms": int(time.time() * 1000),
        "trace_completeness": "STAGE_EVENTS" if projected_stages else "REQUEST_SUMMARY_ONLY",
        "operation": "CORPUS_INGESTION",
        "result": {"http_status": max(100, min(int(http_status), 599)), "outcome": outcome_code},
        "stages": projected_stages,
    }
    if failure:
        record["result"]["failure_code"] = failure
    if safe_result:
        record["corpus"] = safe_result
    encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > 256 * 1024:
        record["stages"] = projected_stages[:32]
        record["trace_truncated"] = True
    return record


class OperatorTraceStore:
    """Bounded, append-only JSONL store protected by restrictive file modes."""

    def __init__(self, path: Path, *, max_bytes: int = 20 * 1024 * 1024):
        if not path.is_absolute():
            raise ValueError("operator trace path must be absolute")
        self.path = path
        self.max_bytes = max(1024 * 1024, min(int(max_bytes), 100 * 1024 * 1024))

    @classmethod
    def from_env(cls) -> Optional["OperatorTraceStore"]:
        raw = os.environ.get("MMR_OPERATOR_TRACE_PATH", "").strip()
        if not raw:
            return None
        try:
            max_bytes = int(os.environ.get("MMR_OPERATOR_TRACE_MAX_BYTES", str(20 * 1024 * 1024)))
        except ValueError:
            max_bytes = 20 * 1024 * 1024
        return cls(Path(raw).expanduser(), max_bytes=max_bytes)

    def _secure_open(self, path: Path, flags: int) -> int:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent_info = path.parent.stat()
        if not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.geteuid() or stat.S_IMODE(parent_info.st_mode) & 0o077:
            raise PermissionError("operator trace directory must be owned by the service user and mode 0700 or stricter")
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(path), flags | nofollow, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            os.close(fd)
            raise PermissionError("operator trace file must be a regular file owned by this service user")
        os.fchmod(fd, 0o600)
        return fd

    def _lock_fd(self) -> int:
        return self._secure_open(self.path.with_name(self.path.name + ".lock"), os.O_CREAT | os.O_RDWR)

    def _rotate_locked(self) -> None:
        if not self.path.exists() or self.path.stat().st_size < self.max_bytes:
            return
        oldest = self.path.with_name(self.path.name + ".2")
        if oldest.exists():
            oldest.unlink()
        previous = self.path.with_name(self.path.name + ".1")
        if previous.exists():
            os.replace(previous, oldest)
        os.replace(self.path, self.path.with_name(self.path.name + ".1"))

    def append(self, record: Mapping[str, Any]) -> None:
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(payload) > 256 * 1024:
            raise ValueError("operator trace record exceeds 256 KiB")
        lock_fd = self._lock_fd()
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            self._rotate_locked()
            fd = self._secure_open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY)
            try:
                if os.fstat(fd).st_size + len(payload) > self.max_bytes:
                    # Rotate once before writing a single bounded record.
                    self._rotate_locked()
                    os.close(fd)
                    fd = self._secure_open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY)
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    view = view[written:]
                os.fsync(fd)
                directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                directory_fd = os.open(str(self.path.parent), directory_flags)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def find(self, request_id: str) -> Optional[Dict[str, Any]]:
        if not _REQUEST_ID_RE.fullmatch(request_id):
            raise ValueError("invalid request ID")
        lock_fd = self._lock_fd()
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_SH)
            for path in (self.path, self.path.with_name(self.path.name + ".1"), self.path.with_name(self.path.name + ".2")):
                try:
                    fd = self._secure_open(path, os.O_RDONLY)
                except FileNotFoundError:
                    continue
                try:
                    found = None
                    with os.fdopen(fd, "rb", closefd=False) as stream:
                        for raw in stream:
                            if len(raw) > 256 * 1024:
                                continue
                            try:
                                record = json.loads(raw)
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                continue
                            if isinstance(record, dict) and record.get("request_id") == request_id:
                                found = record
                    if found is not None:
                        return found
                finally:
                    os.close(fd)
            return None
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)


def operator_keys_from_env() -> tuple[bool, set[str]]:
    """Return whether key configuration exists and the keys that loaded safely."""
    raw = os.environ.get("MMR_OPERATOR_API_KEYS", "")
    file_path = os.environ.get("MMR_OPERATOR_API_KEYS_FILE", "").strip()
    configured = bool(raw.strip() or file_path)
    keys = {part.strip() for part in raw.split(",") if part.strip()}
    if file_path:
        try:
            keys.update(
                line.strip() for line in Path(file_path).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        except OSError:
            # A configured but unreadable key file remains configured with no
            # valid keys, so an unreadable file can never disable protection.
            return True, set()
    return configured, keys


async def require_operator_key(request: Request) -> None:
    configured, keys = operator_keys_from_env()
    if not configured or not keys:
        raise HTTPException(status_code=503, detail="Operator trace access is not configured")
    authorization = request.headers.get("Authorization", "")
    presented = authorization[7:].strip() if authorization[:7].lower() == "bearer " else request.headers.get("X-API-Key", "").strip()
    if not presented:
        raise HTTPException(status_code=401, detail="Operator API key required", headers={"WWW-Authenticate": "Bearer"})
    candidate = presented.encode("utf-8")
    matched = False
    for key in keys:
        matched = hmac.compare_digest(candidate, key.encode("utf-8")) or matched
    if not matched:
        raise HTTPException(status_code=403, detail="Operator API key invalid")


def record_from_env(record: Mapping[str, Any]) -> bool:
    """Persist one trace when enabled; return False when disabled or unavailable."""
    store = OperatorTraceStore.from_env()
    if store is None:
        return False
    store.append(record)
    return True


def find_from_env(request_id: str) -> Optional[Dict[str, Any]]:
    try:
        store = OperatorTraceStore.from_env()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Operator trace storage configuration is invalid") from exc
    if store is None:
        raise HTTPException(status_code=503, detail="Operator trace storage is not configured")
    try:
        return store.find(request_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid request ID") from exc
