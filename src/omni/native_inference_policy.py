"""Deterministic, conservative native-observation eligibility (M12-D).

This module deliberately does not inspect media and does not call a model.  It
answers one orchestration question: does the selected, authorised source text
cover the *whole* request well enough that the native audio/video observer may
be omitted?  Ambiguity is fail-closed.

The policy is intentionally independent of the runner so that its decisions
can be tested with small evidence fixtures and replayed in historical modes.
The runner supplies opaque manifest entry ids and only the metadata needed for
the decision; source text is never copied into the decision trace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

POLICY_VERSION = "m12-d/native-inference/v1"

LEGACY = "legacy"
SHADOW = "shadow"
ENFORCE = "enforce"
MODES = (LEGACY, SHADOW, ENFORCE)

NATIVE_REQUIRED = "NATIVE_REQUIRED"
TEXT_SUFFICIENT = "TEXT_SUFFICIENT"
UNCERTAIN_REQUIRE_NATIVE = "UNCERTAIN_REQUIRE_NATIVE"

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"(?:\d+(?:\.\d+)?|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b)", re.I)

# These are task signals, not a relevance gate.  A query containing one of
# these asks about a property of the media rather than merely its transcript.
_AUDIO_TERMS = frozenset({
    "audio", "audible", "beep", "beeps", "birdsong", "clap", "claps", "heard", "hear", "hearing",
    "noise", "noises", "sound", "sounds", "tone", "tones", "music", "whistle", "whistles", "acoustic", "non-speech",
})
_VISUAL_TERMS = frozenset({
    "appear", "appears", "arrow", "board", "color", "colour", "diagram", "frame", "gesture", "image", "look",
    "looks", "picture", "shown", "showing", "see", "seen", "shape", "visual", "video",
})
_NUMERIC_TERMS = frozenset({
    "amount", "calculate", "calculation", "number", "numbers", "percent", "percentage", "ratio", "total", "value",
})
_PROCEDURAL_TERMS = frozenset({
    "algorithm", "computed", "compute", "computed", "defined", "explain", "how", "memo", "memoization", "procedure",
    "recur", "recursive", "recursion", "reuse", "return", "stored", "store", "tweak", "lookup", "looked",
    "write", "written",
})
_PROCEDURAL_GENERIC = frozenset({
    "avoid", "cause", "function", "happen", "help", "make", "perform", "reduce", "work", "use", "used",
})
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "do", "for", "from", "in", "is", "it", "of",
    "on", "or", "the", "this", "to", "what", "which", "with", "once", "that", "their", "there", "they", "then",
    "about", "according", "lecture", "lecturer", "source", "question", "please", "can", "could", "should", "would",
    "how", "many", "much", "often", "times", "number",
})

_ORIGINAL_TEXT_KINDS = frozenset({
    "caption_track", "extracted_text", "notes", "speech_transcript", "source_text", "structured_record", "transcript",
})
_GENERATED_MARKERS = frozenset({"generated", "model_output", "model_derived", "caption_generated", "asr_generated"})


@dataclass(frozen=True)
class EvidenceView:
    """The privacy-minimal evidence facts consumed by the policy."""

    evidence_id: str
    evidence_type: str
    channel: Optional[str]
    origin: str
    text: str
    text_kind: Optional[str]
    acl_scope: Optional[str]
    license_status: Optional[str]
    authorized: bool = True
    complete: bool = True
    within_authorized_window: bool = True
    conflicting: bool = False
    text_origin: str = "original"
    source_linked: bool = True
    tenant: Optional[str] = None


def _words(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


def _important_words(query: str) -> set[str]:
    return {w for w in _words(query) if w not in _STOP and len(w) > 1}


def _as_bool(value: Any, default: bool = True) -> bool:
    return default if value is None else bool(value)


def evidence_view(item: Any, evidence_id: Optional[str] = None) -> EvidenceView:
    """Convert a ``ChannelCandidate`` or a small mapping into an EvidenceView.

    The mapping form is public on purpose: offline acceptance tests can model
    ACL, provenance and completeness boundaries without constructing backends.
    """
    if isinstance(item, EvidenceView):
        return item
    if isinstance(item, Mapping):
        get = item.get
        extra = get("extra") or get("metadata") or {}
        return EvidenceView(
            str(evidence_id or get("evidence_id") or get("entry_id") or get("candidate_id") or "evidence"),
            str(get("evidence_type") or get("native_modality") or get("type") or "unknown"),
            get("channel"), str(get("origin") or "original"), str(get("text") or get("text_shadow") or ""),
            get("text_kind") or get("text_shadow_kind"), get("acl_scope"), get("license_status"),
            _as_bool(get("authorized"), True), _as_bool(get("complete", get("text_complete")), True),
            _as_bool(get("within_authorized_window"), True), _as_bool(get("conflicting", get("text_conflict")), False),
            str(get("text_origin") or extra.get("text_origin") or "original"), _as_bool(get("source_linked"), True),
            get("tenant"),
        )
    candidate = getattr(item, "candidate", item)
    extra = dict(getattr(candidate, "extra", {}) or {})
    moment = extra.get("moment") if isinstance(extra.get("moment"), Mapping) else {}
    # The selected candidate's own text shadow is source-linked; arbitrary
    # generated shadows remain explicitly ineligible below.
    return EvidenceView(
        str(evidence_id or getattr(candidate, "candidate_id", None) or "evidence"),
        str(getattr(candidate, "native_modality", "unknown")), getattr(candidate, "channel", None),
        str(getattr(candidate, "origin", "original")), str(getattr(candidate, "text_shadow", None) or ""),
        getattr(candidate, "text_shadow_kind", None), getattr(candidate, "acl_scope", None),
        getattr(candidate, "license_status", None), _as_bool(extra.get("authorized"), True),
        _as_bool(extra.get("complete", extra.get("text_complete", moment.get("completeness"))), True),
        _as_bool(extra.get("within_authorized_window"), True),
        _as_bool(extra.get("conflicting", extra.get("text_conflict")), False),
        str(extra.get("text_origin") or "original"), _as_bool(extra.get("source_linked"), True),
        extra.get("tenant"),
    )


def classify_task(query: str, requested_modalities: Sequence[str] = ()) -> str:
    """Classify only the supported deterministic task classes.

    Native modality signals win over textual classes.  This prevents a query
    such as "count the beeps in the transcript" from being treated as text
    sufficient merely because the transcript contains the word "beeps".
    """
    q = _words(query)
    audio = bool(q & _AUDIO_TERMS) or "audio" in requested_modalities
    visual = bool(q & _VISUAL_TERMS) or "video" in requested_modalities
    # Speech content can be answered from an authorised transcript, but these
    # formulations ask for a property of the sound rather than its words.
    lower_query = (query or "").lower()
    acoustic_property = (
        bool(q & {"voice", "voices"})
        or (bool(q & {"speaker", "speakers"}) and ("how many" in lower_query or "count" in q))
        or (bool(q & {"people", "person"}) and bool(q & {"talking", "speaking"}))
    )
    audio = audio or acoustic_property
    if audio and visual:
        return "mixed_native"
    if audio:
        return "acoustic_or_native_audio"
    if visual:
        return "visual_or_native_video"
    if q & _NUMERIC_TERMS or "how many" in (query or "").lower():
        return "numeric_lookup"
    if q & _PROCEDURAL_TERMS or any(x in (query or "").lower() for x in ("how does", "what happens", "why does")):
        return "procedural_text"
    if q & {"what", "which", "who", "where", "when"}:
        return "exact_lookup"
    return "unknown"


def _native_modalities(evidence: Iterable[EvidenceView]) -> list[str]:
    mods: set[str] = set()
    for e in evidence:
        kind = e.evidence_type.lower()
        if "audio_video" in kind or ("audio" in kind and "video" in kind):
            mods.update(("audio", "video"))
        elif "audio" in kind:
            mods.add("audio")
        elif "video" in kind or "image" in kind:
            mods.add("video")
    return sorted(mods)


def _trusted_source_text(e: EvidenceView) -> tuple[bool, str]:
    if e.origin != "original" or e.text_origin in _GENERATED_MARKERS:
        return False, "evidence_is_model_derived_or_generated"
    if not e.text.strip() or e.text_kind not in _ORIGINAL_TEXT_KINDS:
        return False, "text_is_missing_or_not_an_original_source_text"
    if not e.source_linked:
        return False, "text_is_not_source_linked"
    if not e.authorized or not e.acl_scope or (e.license_status or "").lower() in {"blocked", "denied", "unauthorized"}:
        return False, "evidence_is_not_authorized"
    if not e.complete:
        return False, "source_text_is_incomplete_or_truncated"
    if not e.within_authorized_window:
        return False, "source_text_is_outside_authorized_window"
    if e.conflicting:
        return False, "source_text_is_conflicting"
    return True, ""


def _text_can_answer(query: str, task: str, texts: Sequence[str]) -> tuple[bool, str]:
    """Task-specific source-text sufficiency; never a global overlap score."""
    combined = " ".join(texts).lower()
    words = _important_words(query)
    if not combined or not words:
        return False, "question_has_no_supported_text_task"
    missing = sorted(w for w in words if w not in _words(combined))
    if task == "numeric_lookup":
        if missing:
            return False, "numeric_question_terms_not_explicit_in_source_text"
        if not _NUMBER.search(combined):
            return False, "requested_numeric_value_is_not_explicit_in_source_text"
        return True, "explicit_numeric_values_and_question_terms_in_source_text"
    if task == "procedural_text":
        mechanism = re.search(r"\b(store|stored|write|written|memo|memoization|lookup|looked up|reuse|reused|return|computed|compute|touch|takes|means|contains|consists)\b", combined)
        # Procedural explanations may paraphrase generic wording such as
        # "how does ... work", but every substantive topic term still has to
        # be present (or have the one explicit memo/memoization synonym).
        # This is not a global overlap score or a percentage threshold.
        text_words = _words(combined)
        topic_words = words - _PROCEDURAL_GENERIC
        missing_topic = [
            w for w in topic_words
            if not (
                w in text_words
                or (w == "memoization" and "memo" in text_words)
                or (w in {"computed", "compute"} and bool(text_words & {"computed", "compute", "stored"}))
            )
        ]
        if missing_topic:
            return False, "procedural_question_terms_not_explicit_in_source_text"
        topic_present = any(
            w in text_words
            or (w == "memoization" and "memo" in text_words)
            or (w in {"computed", "compute"} and bool(text_words & {"computed", "compute", "stored"}))
            for w in topic_words
        )
        if not topic_present or not mechanism:
            return False, "procedural_mechanism_is_not_explicit_in_source_text"
        return True, "explicit_procedural_mechanism_in_source_text"
    if task == "exact_lookup":
        if missing:
            return False, "lookup_terms_are_not_explicit_in_source_text"
        if not re.search(r"\b(is|are|was|were|means|called|contains|located|equals|has)\b", combined):
            return False, "lookup_answer_is_not_explicitly_stated"
        return True, "explicit_lookup_answer_in_source_text"
    return False, "task_class_is_not_supported_for_text_only_execution"


def decide(
    query: str,
    evidence: Sequence[Any],
    *,
    request_id: Optional[str] = None,
    mode: str = LEGACY,
    requested_modalities: Sequence[str] = (),
    task_category: Optional[str] = None,
    user_provided_media: bool = False,
    conflicting_evidence: bool = False,
    allowed_acl_scopes: Optional[Sequence[str]] = None,
    request_tenant: Optional[str] = None,
) -> dict[str, Any]:
    """Return one auditable native-inference decision.

    ``mode`` affects execution only.  ``legacy`` always observes, ``shadow``
    traces a possible skip, and ``enforce`` can skip only ``TEXT_SUFFICIENT``.
    """
    if mode not in MODES:
        raise ValueError(f"native inference mode must be one of {MODES}, got {mode!r}")
    views = [evidence_view(x) for x in evidence]
    ids = [e.evidence_id for e in views]
    available_native = _native_modalities(views)
    native = available_native or list(requested_modalities)
    task = task_category or classify_task(query, requested_modalities)
    base: dict[str, Any] = {
        "request_id": request_id,
        "evidence_ids": ids,
        "evidence_types": sorted({e.evidence_type for e in views}),
        "task_category": task,
        "policy_decision": UNCERTAIN_REQUIRE_NATIVE,
        "reason_code": "ambiguous_require_native",
        "required_modality_coverage": {m: "required" for m in native} or {"text": "unknown"},
        "native_modalities_skipped": [],
        "evidence_sufficiency": "unknown",
        "policy_version": POLICY_VERSION,
        "mode": mode,
        "effective_action": "observe",
    }
    if mode == LEGACY:
        base.update(reason_code="legacy_mode_preserves_existing_observer_behavior", evidence_sufficiency="not_evaluated")
        return base
    if not views:
        base.update(reason_code="no_selected_native_evidence", evidence_sufficiency="insufficient")
        return base
    if user_provided_media:
        base.update(policy_decision=NATIVE_REQUIRED, reason_code="user_provided_media_requires_direct_interpretation", evidence_sufficiency="insufficient")
    elif task in {"mixed_native", "acoustic_or_native_audio", "visual_or_native_video"}:
        base.update(policy_decision=NATIVE_REQUIRED, reason_code="question_requires_native_audio_or_visual_observation", evidence_sufficiency="insufficient")
    elif conflicting_evidence:
        base.update(reason_code="selected_evidence_conflicts", evidence_sufficiency="conflicting")
    else:
        failures: list[str] = []
        trusted: list[EvidenceView] = []
        for view in views:
            ok, reason = _trusted_source_text(view)
            if ok and allowed_acl_scopes is not None and view.acl_scope not in set(allowed_acl_scopes):
                ok, reason = False, "evidence_acl_scope_not_authorized_for_request"
            if ok and request_tenant is not None and view.tenant != request_tenant:
                ok, reason = False, "evidence_belongs_to_another_tenant"
            if ok:
                trusted.append(view)
            else:
                failures.append(reason)
        if len(trusted) != len(views):
            base.update(reason_code=failures[0] if failures else "source_text_not_sufficient", evidence_sufficiency="insufficient")
        else:
            sufficient, reason = _text_can_answer(query, task, [e.text for e in trusted])
            if sufficient:
                base.update(policy_decision=TEXT_SUFFICIENT, reason_code=reason, evidence_sufficiency="sufficient",
                            required_modality_coverage={"text": "complete", **{m: "not_required" for m in native}})
                if mode == ENFORCE:
                    base.update(native_modalities_skipped=list(native), effective_action="skip_native_observer")
                elif mode == SHADOW:
                    base.update(native_modalities_skipped=[], effective_action="observe_shadow_only")
            else:
                base.update(reason_code=reason, evidence_sufficiency="insufficient")
    if base["policy_decision"] != TEXT_SUFFICIENT:
        base["required_modality_coverage"] = {m: "required" for m in native} or {"native": "required"}
    return base


# Descriptive aliases make the policy easy to discover for offline callers.
assess_native_need = decide
decide_native_inference = decide
