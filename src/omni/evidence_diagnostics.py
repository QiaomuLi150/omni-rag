"""Conservative relevance/sufficiency diagnostics for the existing evidence funnel.

This module adds no answering policy and never removes evidence.  It records
two independent dimensions that the older funnel did not expose:

* relevance: whether an item pertains to the information need;
* sufficiency: whether the available evidence establishes the requested facts.

Serving requests normally have no objective relevance or semantic-completeness
label, so the result is ``UNKNOWN`` or ``NOT_EVALUATED`` rather than a lexical
guess.  Offline diagnostic tools may provide explicit benchmark labels.  The
function accepts manifest-shaped dictionaries and emits only opaque IDs and
metadata; source text and raw answers are not copied.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

SCHEMA = "omni.evidence_diagnostic/v1"

RELEVANT = "RELEVANT"
IRRELEVANT = "IRRELEVANT"
UNKNOWN = "UNKNOWN"
NOT_EVALUATED = "NOT_EVALUATED"
RELEVANCE_STATUSES = (RELEVANT, IRRELEVANT, UNKNOWN, NOT_EVALUATED)

SUFFICIENT = "SUFFICIENT"
PARTIAL = "PARTIAL"
INSUFFICIENT = "INSUFFICIENT"
SUFFICIENCY_STATUSES = (SUFFICIENT, PARTIAL, INSUFFICIENT, UNKNOWN, NOT_EVALUATED)


def _unique(values: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value is not None and str(value) not in out:
            out.append(str(value))
    return out


def _label(value: Any, allowed: Sequence[str], field: str) -> Optional[str]:
    if value is None:
        return None
    value = str(value).upper()
    if value not in allowed:
        raise ValueError(f"{field} must be one of {tuple(allowed)}, got {value!r}")
    return value


def _entry_authority(entry: Mapping[str, Any]) -> str:
    if entry.get("channel") == "query":
        return "requester_supplied"
    if entry.get("origin") == "model_derived":
        return "model_derived"
    if entry.get("origin") == "original":
        return "original_source"
    return "unknown_provenance"


def diagnose(
    *,
    entries: Sequence[Mapping[str, Any]],
    selected_ids: Sequence[Any] = (),
    delivered_ids: Sequence[Any] = (),
    required_modality_coverage: Optional[Mapping[str, Any]] = None,
    covered_modalities: Sequence[str] = (),
    channel_coverage: Optional[Mapping[str, str]] = None,
    missing_channels: Optional[Mapping[str, str]] = None,
    outcome_code: Optional[str] = None,
    native_policy_sufficiency: Optional[str] = None,
    authorized_acl_scopes: Optional[Sequence[str]] = None,
    request_tenant: Optional[str] = None,
    objective: Optional[Mapping[str, Any]] = None,
    question_available: bool = True,
) -> dict[str, Any]:
    """Return a privacy-aware, shadow-only evidence diagnostic.

    ``objective`` is reserved for explicit offline labels.  It may contain
    ``relevance``, ``sufficiency``, ``basis`` and ``source``.  Without those
    labels this function deliberately does not infer semantic relevance from a
    score, keyword, citation or answer string.
    """
    selected = _unique(selected_ids)
    delivered = _unique(delivered_ids)
    by_id = {str(e.get("entry_id")): e for e in entries if e.get("entry_id") is not None}
    selected_source = [i for i in selected if by_id.get(i, {}).get("origin") == "original" and by_id.get(i, {}).get("channel") != "query"]
    delivered_source = [i for i in delivered if by_id.get(i, {}).get("origin") == "original" and by_id.get(i, {}).get("channel") != "query"]
    source_ids = _unique(selected_source + delivered_source)

    labels = dict(objective or {})
    relevance_label = _label(labels.get("relevance"), RELEVANCE_STATUSES, "objective.relevance")
    sufficiency_label = _label(labels.get("sufficiency"), SUFFICIENCY_STATUSES, "objective.sufficiency")
    objective_basis = str(labels.get("basis") or "benchmark_grounded")
    objective_source = labels.get("source")
    if relevance_label is not None and not objective:
        raise ValueError("objective relevance labels require an objective mapping")
    if sufficiency_label is not None and not objective:
        raise ValueError("objective sufficiency labels require an objective mapping")

    required = {str(k): v for k, v in dict(required_modality_coverage or {}).items()}
    covered = {str(x) for x in covered_modalities}
    missing_required = [k for k, state in required.items() if state in ("required", "unknown") and k not in covered]
    allowed_scopes = set(authorized_acl_scopes or ())
    unauthorized_ids = []
    for entry_id in source_ids:
        entry = by_id[entry_id]
        notes = entry.get("notes") or {}
        scope = entry.get("acl_scope")
        blocked = entry.get("authorized") is False or notes.get("authorized") is False or str(entry.get("license_status") or "").lower() in {"blocked", "denied", "unauthorized"}
        blocked = blocked or (allowed_scopes and scope not in allowed_scopes)
        blocked = blocked or (request_tenant is not None and entry.get("tenant") not in (None, request_tenant))
        if blocked:
            unauthorized_ids.append(entry_id)

    if relevance_label is not None:
        relevance_status, relevance_basis = relevance_label, objective_basis
    elif source_ids:
        relevance_status, relevance_basis = UNKNOWN, "semantic_relevance_not_objectively_evaluated"
    else:
        relevance_status, relevance_basis = NOT_EVALUATED, "no_authorized_source_evidence_available_to_judge"

    if unauthorized_ids:
        sufficiency_status, sufficiency_basis = INSUFFICIENT, "deterministic_unauthorized_evidence"
    elif sufficiency_label is not None:
        sufficiency_status, sufficiency_basis = sufficiency_label, objective_basis
    elif missing_required:
        sufficiency_status = PARTIAL if covered else INSUFFICIENT
        sufficiency_basis = "deterministic_required_modality_coverage"
    elif not delivered_source:
        sufficiency_status, sufficiency_basis = INSUFFICIENT, "deterministic_no_authorized_source_evidence_delivered"
    elif outcome_code in {"ANSWERED_PARTIAL_CHANNELS", "ANSWERED_DEGRADED_MEDIA_NOT_READ", "ANSWERED_DEGRADED_ATTACHMENT_NOT_READ", "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ"}:
        sufficiency_status, sufficiency_basis = PARTIAL, "deterministic_controller_outcome_code"
    else:
        sufficiency_status, sufficiency_basis = UNKNOWN, "semantic_completeness_not_objectively_evaluated"

    if unauthorized_ids:
        missing_category = "unauthorized_evidence"
    elif missing_required:
        missing_category = "missing_required_modality"
    elif not delivered_source:
        missing_category = "no_authorized_source_evidence_delivered"
    elif sufficiency_status in (UNKNOWN, NOT_EVALUATED):
        missing_category = "semantic_support_not_evaluated"
    else:
        missing_category = None

    items = []
    for entry_id in source_ids:
        e = by_id[entry_id]
        items.append({
            "id": entry_id,
            "authority": _entry_authority(e),
            "origin": e.get("origin"),
            "channel": e.get("channel"),
            "native_modality": e.get("native_modality"),
            "selected": entry_id in selected,
            "delivered": entry_id in delivered,
            "relevance": relevance_status,
            "sufficiency": sufficiency_status,
        })

    return {
        "schema": SCHEMA,
        "relevance": {"status": relevance_status, "basis": relevance_basis, "decision_layer": "offline_label" if relevance_label else "diagnostic_trace"},
        "sufficiency": {"status": sufficiency_status, "basis": sufficiency_basis, "decision_layer": "offline_label" if sufficiency_label else "diagnostic_trace"},
        "source_evidence_ids": source_ids,
        "selected_source_evidence_ids": [i for i in selected if i in selected_source],
        "delivered_source_evidence_ids": [i for i in delivered if i in delivered_source],
        "evidence_items": items,
        "required_modality_coverage": required,
        "covered_modalities": sorted(covered),
        "missing_required_modalities": sorted(missing_required),
        "unauthorized_evidence_ids": unauthorized_ids,
        "channel_coverage": dict(channel_coverage or {}),
        "missing_channels": sorted((missing_channels or {}).keys()),
        "missing_information_category": missing_category,
        "question_available": bool(question_available),
        "objective_label_source": objective_source,
        "native_policy_sufficiency": native_policy_sufficiency,
        "outcome_code": outcome_code,
        "safety": {
            "citation_is_not_semantic_support": True,
            "model_derived_is_not_original": True,
            "score_or_keyword_is_not_sufficiency": True,
        },
        "note": "diagnostic metadata only; it never filters evidence, changes native dispatch, changes generation, or promotes a claim to semantic support",
    }
