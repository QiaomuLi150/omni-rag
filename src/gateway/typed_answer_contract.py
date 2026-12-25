"""Strict, opt-in typed answer/citation contract helpers.

The contract separates answer text, status, and canonical evidence IDs.  This
module performs syntax and request-scoped authorization only; it deliberately
does not claim that an authorized citation factually supports an answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


ANSWERED = "answered"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
STATUSES = (ANSWERED, INSUFFICIENT_EVIDENCE)
CONTRACT_ANSWER_ONLY = "typed_answer_v1"
CONTRACT_ANSWER_CITATIONS = "typed_answer_citations_v1"


class TypedContractError(ValueError):
    """The model output violates the selected typed contract."""


@dataclass(frozen=True)
class TypedAnswer:
    answer: str
    status: str
    citations: tuple[str, ...]
    contract: str


def _citation_schema(allowed_citation_ids: Sequence[str]) -> Dict[str, Any]:
    allowed = [str(value) for value in allowed_citation_ids if str(value).strip()]
    schema: Dict[str, Any] = {"type": "string"}
    if allowed:
        schema["enum"] = allowed
    return schema


def json_schema(contract: str, allowed_citation_ids: Sequence[str] = ()) -> Dict[str, Any]:
    """Return the small strict JSON schema sent to a compatible provider."""
    if contract == CONTRACT_ANSWER_ONLY:
        properties = {
            "answer": {"type": "string"},
            "status": {"type": "string", "enum": list(STATUSES)},
        }
        required = ["answer", "status"]
    elif contract == CONTRACT_ANSWER_CITATIONS:
        properties = {
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": _citation_schema(allowed_citation_ids)},
            "status": {"type": "string", "enum": list(STATUSES)},
        }
        required = ["answer", "citations", "status"]
    else:
        raise TypedContractError(f"unknown typed contract: {contract}")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def response_format(contract: str, allowed_citation_ids: Sequence[str] = ()) -> Dict[str, Any]:
    """Return the OpenAI/vLLM request-scoped JSON-schema response format."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"omni_rag_{contract}",
            "strict": True,
            "schema": json_schema(contract, allowed_citation_ids),
        },
    }


def schema_digest(contract: str, allowed_citation_ids: Sequence[str] = ()) -> str:
    import hashlib

    body = json.dumps(json_schema(contract, allowed_citation_ids), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _as_object(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise TypedContractError("typed reader output is not valid JSON") from exc
    if not isinstance(parsed, Mapping):
        raise TypedContractError("typed reader output must be a JSON object")
    return parsed


def parse(raw: Any, contract: str, allowed_citation_ids: Sequence[str] = ()) -> TypedAnswer:
    """Parse and authorize a typed output without performing grounding."""
    obj = _as_object(raw)
    required = {"answer", "status"} if contract == CONTRACT_ANSWER_ONLY else {"answer", "citations", "status"}
    if contract not in {CONTRACT_ANSWER_ONLY, CONTRACT_ANSWER_CITATIONS}:
        raise TypedContractError(f"unknown typed contract: {contract}")
    if set(obj) != required:
        raise TypedContractError(f"typed output keys must be exactly {sorted(required)}")
    answer = obj.get("answer")
    status = obj.get("status")
    if not isinstance(answer, str):
        raise TypedContractError("answer must be a string")
    if status not in STATUSES:
        raise TypedContractError("status is not an allowed value")
    citations: List[str] = []
    if contract == CONTRACT_ANSWER_CITATIONS:
        value = obj.get("citations")
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            raise TypedContractError("citations must be a list of non-empty strings")
        citations = [str(item) for item in value]
        if len(set(citations)) != len(citations):
            raise TypedContractError("duplicate citations are not allowed")
        allowed = {str(item) for item in allowed_citation_ids}
        unknown = [item for item in citations if item not in allowed]
        if unknown:
            raise TypedContractError("typed output contains unauthorized citations")
    if status == ANSWERED:
        if not answer.strip():
            raise TypedContractError("answered status requires a non-empty answer")
        if contract == CONTRACT_ANSWER_CITATIONS and not citations:
            raise TypedContractError("answered citation contract requires at least one citation")
    else:
        if answer.strip() and answer.strip().casefold() != "insufficient_evidence":
            raise TypedContractError("insufficient_evidence status requires an empty answer or INSUFFICIENT_EVIDENCE")
        if citations:
            raise TypedContractError("insufficient_evidence status cannot carry citations")
    return TypedAnswer(answer=answer.strip(), status=str(status), citations=tuple(citations), contract=contract)


def attach_authorized_citations(answer: TypedAnswer, citation_tokens: Mapping[str, str]) -> str:
    """Convert model-selected canonical IDs to the existing citation syntax.

    This is not a support or correctness check.  It only serializes citations
    that were already accepted by :func:`parse`; the normal gateway verifier
    must still authorize and release the resulting answer.
    """
    if answer.status != ANSWERED:
        return ""
    tokens: List[str] = []
    for citation_id in answer.citations:
        token = citation_tokens.get(str(citation_id))
        if not token:
            raise TypedContractError(f"missing canonical token for authorized citation: {citation_id}")
        tokens.append(str(token))
    return answer.answer + (" " + " ".join(tokens) if tokens else "")


def canonical_answer_for_release(answer: TypedAnswer) -> str:
    """Return only the typed answer value for the public answer field.

    Citation IDs are authorized and released through the separate structured
    citation field.  This helper deliberately performs no gold lookup,
    semantic correction, or evidence-based rewriting.
    """
    if answer.status != ANSWERED:
        return ""
    return answer.answer
