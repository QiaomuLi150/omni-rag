"""Strict, model-free contract for task-aware audio final-reader answers.

The contract is intentionally separate from grounding and grading.  It makes
the answer field deterministic without treating a valid JSON object as proof
that a model-derived audio observation is true.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Iterable, Mapping, Optional

SCHEMA = "omni.audio_reader_contract/v1"
STATUSES = ("answered", "insufficient_evidence")
CONTRACT_TASKS = {"count", "action", "binary_event", "temporal", "sound_identification"}
_RELATIONS = re.compile(r"\b(?:before|after|then|first|last|earlier|later|eventually)\b", re.I)
_UNCERTAINTY = re.compile(
    r"\b(?:uncertain|unknown|cannot|can't|unable|insufficient|undetermined|not\s+(?:established|supported|audible|heard)|no\s+(?:answer|evidence|support))\b",
    re.I,
)
_CITATION = re.compile(r"[\[\]]")

SAFE_ABSTENTION_TEXT = "The available evidence does not support a safe answer to this question."

# vLLM's OpenAI-compatible endpoint accepts this request-level shape. Keep it
# beside the application contract so guided decoding and prompt-only parsing
# cannot silently drift apart. The parser remains authoritative even when a
# provider accepts this schema.
_JSON_SCHEMA_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "omni_audio_reader_contract",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": list(STATUSES)},
                "answer": {"type": ["string", "null"]},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "explanation": {"type": ["string", "null"]},
            },
            "required": ["status", "answer", "evidence_ids"],
        },
    },
}


def json_schema_response_format() -> dict[str, Any]:
    """Return a fresh request-level guided-decoding schema for this contract."""
    return copy.deepcopy(_JSON_SCHEMA_RESPONSE_FORMAT)


def _invalid(code: str, message: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "valid": False,
        "parse_state": "invalid",
        "status": "invalid",
        "answer": None,
        "evidence_ids": [],
        "explanation": None,
        "reason_code": code,
        "reason": message,
    }


def _json_text(raw: str) -> tuple[Optional[Any], Optional[str]]:
    text = (raw or "").strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in {"```", "```json"}:
            return None, "fenced output must contain one JSON object"
        text = "\n".join(lines[1:-1]).strip()
    if not text:
        return None, "empty reader output"
    try:
        return json.loads(text), None
    except (TypeError, json.JSONDecodeError) as exc:
        return None, f"malformed JSON: {type(exc).__name__}"


def _answer_for_task(task_type: str, answer: str) -> tuple[bool, str, str]:
    value = " ".join(answer.split()).strip()
    if not value or len(value) > 160:
        return False, "invalid_answer_shape", "answered output must contain one compact answer"
    if "\n" in answer or _CITATION.search(value):
        return False, "answer_contains_formatting", "answer must not contain citations or multiline prose"
    if task_type == "count":
        if not re.fullmatch(r"\d+", value):
            return False, "count_not_integer", "count answers must be a non-negative integer"
    elif task_type == "binary_event":
        if value.casefold() not in {"yes", "no"}:
            return False, "binary_answer_invalid", "binary answers must be exactly yes or no"
    elif task_type == "temporal":
        if value.casefold() not in {"yes", "no"} and not _RELATIONS.search(value):
            return False, "temporal_answer_invalid", "temporal answers must preserve yes/no polarity or an explicit order relation"
    elif task_type == "sound_identification":
        if _UNCERTAINTY.search(value) or re.search(r"\b(?:not|without)\b", value, re.I):
            return False, "sound_answer_uncertain", "uncertain or negated sound labels must use insufficient_evidence"
    elif task_type == "action":
        if _UNCERTAINTY.search(value):
            return False, "action_answer_uncertain", "uncertain actions must use insufficient_evidence"
    else:
        return False, "unsupported_task_type", f"structured audio contract does not support task type {task_type!r}"
    return True, "", value


def parse_reader_contract(raw: str, task_type: str, valid_evidence_ids: Iterable[str]) -> dict[str, Any]:
    """Parse and validate one structured reader response; never infer from prose."""
    if task_type not in CONTRACT_TASKS:
        return _invalid("unsupported_task_type", f"structured audio contract does not support task type {task_type!r}")
    obj, error = _json_text(raw)
    if error:
        return _invalid("malformed_json", error)
    if not isinstance(obj, dict):
        return _invalid("root_not_object", "structured reader output must be a JSON object")
    allowed = {"status", "answer", "evidence_ids", "explanation"}
    unknown = sorted(set(obj) - allowed)
    if unknown:
        return _invalid("unknown_fields", f"unsupported fields: {unknown}")
    required = {"status", "answer", "evidence_ids"}
    missing = sorted(required - set(obj))
    if missing:
        return _invalid("missing_required_field", f"missing required fields: {missing}")
    status = obj.get("status")
    if status not in STATUSES:
        return _invalid("invalid_status", "status must be answered or insufficient_evidence")
    evidence_ids = obj.get("evidence_ids")
    if not isinstance(evidence_ids, list) or any(not isinstance(x, str) or not x.strip() for x in evidence_ids):
        return _invalid("invalid_evidence_ids", "evidence_ids must be a list of non-empty strings")
    if len(set(evidence_ids)) != len(evidence_ids):
        return _invalid("duplicate_evidence_ids", "evidence_ids must be unique")
    valid = set(valid_evidence_ids)
    unknown_ids = sorted(set(evidence_ids) - valid)
    if unknown_ids:
        return _invalid("unknown_evidence_id", f"evidence_ids were not delivered to the reader: {unknown_ids}")
    explanation = obj.get("explanation")
    if explanation is not None and (not isinstance(explanation, str) or len(explanation) > 600):
        return _invalid("invalid_explanation", "explanation must be a short string when present")
    answer = obj.get("answer")
    if status == "answered":
        if not isinstance(answer, str):
            return _invalid("answered_without_answer", "answered status requires a string answer")
        if _UNCERTAINTY.search(answer) and task_type not in {"binary_event", "temporal"}:
            return _invalid("answered_with_uncertainty", "explicit uncertainty must use insufficient_evidence")
        ok, code, normalized = _answer_for_task(task_type, answer)
        if not ok:
            return _invalid(code, normalized)
        if explanation and task_type in {"binary_event", "temporal"}:
            polarities = set(re.findall(r"\b(yes|no)\b", explanation.casefold()))
            opposite = "no" if normalized.casefold() == "yes" else "yes" if normalized.casefold() == "no" else None
            if opposite and opposite in polarities:
                return _invalid("contradictory_explanation", "the explanation contains the opposite binary answer")
        if not evidence_ids:
            return _invalid("answered_without_evidence", "answered output must cite at least one delivered evidence id")
        return {"schema": SCHEMA, "valid": True, "parse_state": "valid", "status": status, "answer": normalized,
                "evidence_ids": list(evidence_ids), "explanation": explanation, "reason_code": "valid"}
    if answer is not None:
        return _invalid("contradictory_status_answer", "insufficient_evidence requires answer=null")
    return {"schema": SCHEMA, "valid": True, "parse_state": "valid", "status": status, "answer": None,
            "evidence_ids": list(evidence_ids), "explanation": explanation, "reason_code": "valid"}


def instruction(task_type: str, native_answer_evidence_id: str) -> str:
    """Return the compact task-aware reader instruction added only to AV QA prompts."""
    return (
        "\nTASK-AWARE FINAL-READER CONTRACT (omni.audio_reader_contract/v1):\n"
        f"The complete question above has task type {task_type!r}. A compact, model-derived native answer field is supplied as [{native_answer_evidence_id}]. It is unverified and may be wrong.\n"
        "Return exactly one JSON object and no surrounding prose or markdown. Required fields: "
        "status (exactly 'answered' or 'insufficient_evidence'), answer, evidence_ids (a list of IDs present in the evidence), and optional short explanation.\n"
        "For answered, use one compact task-specific answer: binary yes/no; temporal yes/no or an explicit before/after/then relation; sound identification a short label; action a short action; count a non-negative integer. "
        "For insufficient_evidence, use answer null. Do not put citations in answer. Never invent evidence IDs. The answer field is authoritative for parsing; explanation cannot change it. "
        "Use insufficient_evidence instead of guessing or writing a negated answer.\n"
    )


def render_for_grounding(contract: Mapping[str, Any], delivered: Mapping[str, Mapping[str, Any]]) -> str:
    """Render a valid contract into the existing citation/grounding pipeline."""
    if contract.get("status") != "answered":
        return SAFE_ABSTENTION_TEXT
    answer = str(contract["answer"])
    ids = list(contract.get("evidence_ids") or [])
    model_ids = [i for i in ids if (delivered.get(i) or {}).get("origin") != "original"]
    if model_ids:
        prefix = "The model-derived native observation reports the task answer"
    else:
        prefix = "The supplied source evidence states the task answer"
    return f"{prefix}: {answer} " + " ".join(f"[{i}]" for i in ids) + "."
