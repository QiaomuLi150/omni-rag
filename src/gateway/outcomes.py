"""What kind of result a response is, decided from typed controller fields.

No answer text is inspected here.  Whether the model declined is decided once,
by the controller (``citations.declines_to_answer``), and read from its record.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Tuple

ANSWERED = "ANSWERED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"  # nothing usable was found or could be given to the reader
MODEL_ABSTAINED = "MODEL_ABSTAINED"              # the reader saw evidence and declined
ANSWER_WITHHELD = "ANSWER_WITHHELD"              # an answer without a valid citation is not released
DEPENDENCY_FAILURE = "DEPENDENCY_FAILURE"        # a model or retrieval service the request needed failed
REQUEST_FAILED = "REQUEST_FAILED"                # anything else that stopped the request

_DEPENDENCY_REASONS = {"MODEL_ERROR", "MODEL_TIMEOUT", "ASR_FAILED"}
# Controller fallback codes (before any ":detail") that mean a step ran in a lesser way.
_DEGRADATIONS = {
    "RERANKER_FALLBACK_TO_RRF": "RERANKER_UNAVAILABLE",
    "RETRIEVAL_CHANNEL_FAILED": "RETRIEVAL_CHANNEL_FAILED",
    "ASR_UNAVAILABLE": "ASR_UNAVAILABLE",
    "DOCUMENT_LOCAL_FALLBACK": "RETRIEVAL_FALLBACK",
    "LEGACY_AUDIO_SCOPE_FALLBACK": "RETRIEVAL_FALLBACK",
    "NATIVE_ROUTE_TEXT_ONLY_FALLBACK": "MEDIA_NOT_SENT",
    "REPLY_CUT_AT_OUTPUT_LIMIT": "ANSWER_INCOMPLETE",
    "MODALITY_NOT_DELIVERED": "MODALITY_NOT_DELIVERED",
    "UNSUPPORTED_MODALITY_COMBINATION": "UNSUPPORTED_MODALITY_COMBINATION",
}
# A degradation that can leave relevant evidence unfound: "nothing found" then does not mean nothing is there.
_LOSES_EVIDENCE = {"RETRIEVAL_CHANNEL_FAILED", "ASR_UNAVAILABLE"}


def classify(outcome: str, telemetry: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """``(outcome_class, degradations)`` for a controller outcome and its telemetry."""
    fallbacks = [str(item) for item in telemetry.get("fallbacks") or []]
    degradations = list(dict.fromkeys(
        _DEGRADATIONS[code] for item in fallbacks if (code := item.split(":", 1)[0]) in _DEGRADATIONS))
    reason = str(telemetry.get("primary_failure_reason") or "")
    if outcome == "ANSWERED_SUPPORTED":
        return ANSWERED, degradations
    if "UNSUPPORTED_MODALITY_COMBINATION" in degradations:
        return REQUEST_FAILED, degradations  # nothing was searched: that says nothing about the evidence
    if outcome == "FAILED":
        fenced = any(item.startswith("INFERENCE_DISPATCH_FENCED") for item in fallbacks)
        return (DEPENDENCY_FAILURE if reason in _DEPENDENCY_REASONS and not fenced else REQUEST_FAILED), degradations
    if str(telemetry.get("citation_verifier_status") or "").endswith("_MODEL_DECLINED"):
        return MODEL_ABSTAINED, degradations
    if reason == "UNSUPPORTED_ANSWER":
        return ANSWER_WITHHELD, degradations
    if _LOSES_EVIDENCE.intersection(degradations):
        return DEPENDENCY_FAILURE, degradations
    return INSUFFICIENT_EVIDENCE, degradations
