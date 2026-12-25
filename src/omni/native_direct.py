"""Fail-closed validation for the opt-in native-direct audio answer path.

The native observer remains the only model call.  This module converts its
explicit, question-aware answer into the existing reader contract so the
normal evidence, provenance, grounding, and attribution layers still apply.
It never consults benchmark labels and never marks a model observation as
verified.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Optional

from src.omni.reader_contract import CONTRACT_TASKS, parse_reader_contract

SCHEMA = "omni.native_direct/v1"
# Counting remains deliberately excluded until a separate capability
# validation establishes a safe release policy for counts.
DEFAULT_TASKS = frozenset({"binary_event", "temporal", "sound_identification"})
_ANSWER_LINE = re.compile(r"\banswer\s*:\s*(?P<value>[^\n.;]+)", re.I)


def choose_guided_fallback(
    guided_contract: Optional[Mapping[str, Any]],
    native_candidate: Optional[Mapping[str, Any]],
    *,
    enabled: bool,
    task_type: str,
    native_source_binding_valid: bool,
    reader_status: Optional[str],
    finish_reason: Optional[str],
    answer_truncated: bool,
) -> dict[str, Any]:
    """Choose a prevalidated native answer only after a clean guided abstention.

    This decision is deliberately gold-blind: its inputs are the two runtime
    contracts, source-binding validation, and provider/application completion
    state. The returned route is still subject to the normal grounding and
    citation release path in ``MultiChannelRunner``.
    """
    guided = guided_contract if isinstance(guided_contract, Mapping) else None
    candidate = native_candidate if isinstance(native_candidate, Mapping) else None
    if not enabled:
        return {"selected_route": "guided_qwen", "reason_code": "fallback_disabled"}
    if reader_status != "ok" or guided is None:
        return {"selected_route": "guided_qwen", "reason_code": "guided_generation_unresolved"}
    if finish_reason == "length" or answer_truncated:
        return {"selected_route": "guided_qwen", "reason_code": "guided_generation_truncated"}
    if guided.get("valid") is not True or guided.get("parse_state") != "valid":
        return {"selected_route": "guided_qwen", "reason_code": "guided_contract_invalid"}
    if guided.get("status") == "answered":
        return {"selected_route": "guided_qwen", "reason_code": "guided_answer_preserved"}
    if guided.get("status") != "insufficient_evidence" or guided.get("answer") is not None:
        return {"selected_route": "guided_qwen", "reason_code": "guided_state_not_clean_abstention"}
    if not native_source_binding_valid:
        return {"selected_route": "guided_qwen", "reason_code": "native_source_binding_invalid"}
    if not candidate or candidate.get("valid") is not True or candidate.get("parse_state") != "valid":
        return {"selected_route": "guided_qwen", "reason_code": "native_candidate_invalid"}
    if (candidate.get("schema") != SCHEMA or candidate.get("status") != "answered"
            or candidate.get("task_type") != task_type
            or candidate.get("model_derived") is not True
            or candidate.get("native_verified") is not False
            or not candidate.get("evidence_ids")):
        return {"selected_route": "guided_qwen", "reason_code": "native_candidate_contract_invalid"}
    return {
        "selected_route": "native_direct_fallback",
        "reason_code": "guided_abstained_native_contract_and_source_binding_valid",
    }


def provenance_is_valid(answer_entry: Mapping[str, Any], parent_entry: Mapping[str, Any]) -> bool:
    """Validate the immutable source binding required by native-direct release."""
    answer_locator = answer_entry.get("locator") or {}
    parent_locator = parent_entry.get("locator") or {}
    parent_segment = parent_locator.get("segment_id") or parent_locator.get("moment_id")
    answer_segment = answer_locator.get("segment_id") or answer_locator.get("moment_id")
    return bool(
        answer_entry.get("origin") == "model_derived"
        and answer_entry.get("derived_from") == [parent_entry.get("entry_id")]
        and (answer_entry.get("notes") or {}).get("verified") is False
        and parent_entry.get("origin") == "original"
        and parent_entry.get("source_id")
        and parent_entry.get("acl_scope")
        and str(parent_entry.get("license_status") or "").casefold() not in {"blocked", "denied", "unauthorized", "not_cleared"}
        and parent_segment
        and answer_segment == parent_segment
        and parent_locator.get("asset_sha256")
        and answer_locator.get("asset_sha256") == parent_locator.get("asset_sha256")
    )


def _norm(value: Any) -> str:
    return " ".join(str(value or "").split()).strip().casefold()


def _explicit_observation_values(task_type: str, observations: Iterable[Mapping[str, Any]]) -> list[str]:
    values: list[str] = []
    for item in observations:
        match = _ANSWER_LINE.search(str(item.get("text") or ""))
        if not match:
            continue
        value = _norm(match.group("value"))
        if task_type in {"binary_event", "temporal"}:
            binary = re.findall(r"\b(yes|no)\b", value)
            if len(binary) == 1:
                values.append(binary[0])
        elif value:
            values.append(value)
    return values


def build_contract(
    task_type: str,
    question_result: Optional[Mapping[str, Any]],
    evidence_id: str,
    *,
    observations: Iterable[Mapping[str, Any]] = (),
    enabled_tasks: Iterable[str] = DEFAULT_TASKS,
) -> dict[str, Any]:
    """Validate one native answer and return an existing-contract result.

    ``valid`` is false for an unsupported, uncertain, contradictory, or
    provenance-incomplete native result.  The returned contract is suitable
    for ``reader_contract.render_for_grounding`` only when valid.
    """
    base = {
        "schema": SCHEMA,
        "valid": False,
        "reason_code": "native_direct_not_eligible",
        "task_type": task_type,
        "evidence_ids": [evidence_id] if evidence_id else [],
    }
    if task_type not in set(enabled_tasks):
        return {**base, "reason_code": "task_not_enabled"}
    if task_type not in CONTRACT_TASKS:
        return {**base, "reason_code": "unsupported_contract_task"}
    if not evidence_id:
        return {**base, "reason_code": "missing_native_answer_evidence"}
    if not isinstance(question_result, Mapping):
        return {**base, "reason_code": "missing_question_result"}
    if _norm(question_result.get("request_type")) != task_type:
        return {**base, "reason_code": "question_result_task_mismatch"}
    if _norm(question_result.get("status")) != "reported":
        return {**base, "reason_code": "native_answer_not_explicit"}
    if not question_result.get("model_reported", True):
        return {**base, "reason_code": "native_answer_not_model_reported"}
    if bool(question_result.get("verified")):
        return {**base, "reason_code": "native_answer_claimed_verified"}

    answer = question_result.get("count") if task_type == "count" else question_result.get("answer")
    if answer is None or not str(answer).strip():
        return {**base, "reason_code": "native_answer_missing"}
    values = _explicit_observation_values(task_type, observations)
    if values:
        normalized = _norm(answer)
        if task_type in {"binary_event", "temporal"} and any(v != normalized for v in values):
            return {**base, "reason_code": "native_answer_contradicts_observation", "observation_values": values}
        if task_type == "sound_identification" and any(v != normalized for v in values):
            return {**base, "reason_code": "native_answer_contradicts_observation", "observation_values": values}

    raw = json.dumps({"status": "answered", "answer": str(answer), "evidence_ids": [evidence_id]}, separators=(",", ":"))
    parsed = parse_reader_contract(raw, task_type, {evidence_id})
    if not parsed.get("valid"):
        return {**base, "reason_code": "native_answer_contract_invalid", "contract": parsed}
    return {
        **parsed,
        "schema": SCHEMA,
        "valid": True,
        "reason_code": "native_answer_contract_valid",
        "task_type": task_type,
        "native_verified": False,
        "model_derived": True,
    }


def validate_reader_consistency(
    task_type: str,
    question_result: Optional[Mapping[str, Any]],
    reader_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Require a definite Qwen answer to agree with the explicit native answer.

    An insufficient-evidence reader result is already a safe abstention and
    does not assert a conflicting answer. Definite answers must match the
    native answer exactly; benchmark labels are never consulted.
    """
    if reader_contract.get("status") == "insufficient_evidence":
        return {"consistent": True, "reason_code": "reader_abstention"}
    if not reader_contract.get("valid"):
        return {"consistent": False, "reason_code": "reader_contract_invalid"}
    if not isinstance(question_result, Mapping) or _norm(question_result.get("status")) != "reported":
        return {"consistent": False, "reason_code": "native_answer_not_explicit"}
    if bool(question_result.get("verified")):
        return {"consistent": False, "reason_code": "native_answer_claimed_verified"}
    native = question_result.get("count") if task_type == "count" else question_result.get("answer")
    reader = reader_contract.get("answer")
    if native is None or reader is None or not _norm(native) or not _norm(reader):
        return {"consistent": False, "reason_code": "native_answer_missing"}
    if _norm(native) != _norm(reader):
        return {"consistent": False, "reason_code": "reader_answer_contradicts_native", "native_answer": str(native), "reader_answer": str(reader)}
    return {"consistent": True, "reason_code": "native_answer_consistent"}
