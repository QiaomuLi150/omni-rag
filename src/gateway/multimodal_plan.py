"""Small, deterministic helpers for the opt-in M15-B retrieval plan.

The production controller already knows how to query each of its media
channels.  This module only defines the evidence bookkeeping needed when a
request explicitly asks those channels to be treated as one linked evidence
set.  It deliberately does not embed queries, compare scores from different
spaces, or invent a source relationship.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set

PLAN_MODALITIES = frozenset({"text", "visual", "audio", "video"})
PLAN_CHANNELS = PLAN_MODALITIES


def candidate_modalities(candidate: Dict[str, Any], channel: Optional[str] = None) -> Set[str]:
    """Return modalities actually represented by one normalized candidate.

    ``evidence_modalities`` is authoritative when a channel adapter has set
    it.  The conservative fallbacks only use fields that are already handed
    to the reader: text content, a visual reference, or an audio/video
    reference.  No model-derived text is promoted to a verified source fact.
    """

    metadata = candidate.get("metadata") or {}
    explicit = metadata.get("evidence_modalities")
    if isinstance(explicit, (list, tuple, set)):
        return {str(value).lower() for value in explicit if str(value).lower() in PLAN_MODALITIES}

    result: Set[str] = set()
    ch = str(channel or candidate.get("channel") or "").lower()
    modality = str(candidate.get("modality") or "").upper()
    if ch == "text" or modality in {"TEXT", "DOCUMENT_TEXT"}:
        result.add("text")
    if ch == "visual" or modality in {"IMAGE", "PDF_PAGE", "DOCUMENT_PAGE", "VISUAL_DOCUMENT_PAGE"}:
        result.add("visual")
    if ch == "audio" or modality in {"AUDIO", "AUDIO_SEGMENT"}:
        result.add("audio")
    if ch == "video" or modality in {"VIDEO", "VIDEO_SEGMENT", "AUDIO_VIDEO_SEGMENT"}:
        result.add("video")
    return result


def linked_modalities(candidates: Iterable[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """Group evidence modalities by stable source identity."""

    grouped: Dict[str, Set[str]] = {}
    for candidate in candidates:
        source = str(candidate.get("source_id") or "").strip()
        if not source:
            continue
        grouped.setdefault(source, set()).update(
            candidate_modalities(candidate, candidate.get("channel"))
        )
    return grouped


def linked_source_for(candidates: Iterable[Dict[str, Any]], required: Iterable[str]) -> Optional[str]:
    """Find a source that genuinely covers every required modality."""

    needed = {str(value).lower() for value in required}
    for source, modalities in sorted(linked_modalities(candidates).items()):
        if needed <= modalities:
            return source
    return None


def prioritize_required_modalities(
    candidates: List[Dict[str, Any]], required: Iterable[str], limit: int
) -> List[Dict[str, Any]]:
    """Keep one deterministic coverage pass ahead of ordinary fused ranking."""

    if limit <= 0:
        return []
    needed = [str(value).lower() for value in required]
    selected: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for modality in needed:
        for candidate in candidates:
            cid = str(candidate.get("candidate_id") or candidate.get("id") or "")
            if cid in seen:
                continue
            if modality in candidate_modalities(candidate, candidate.get("channel")):
                selected.append(candidate)
                seen.add(cid)
                break

    for candidate in candidates:
        cid = str(candidate.get("candidate_id") or candidate.get("id") or "")
        if cid not in seen:
            selected.append(candidate)
            seen.add(cid)
    return selected[:limit]
