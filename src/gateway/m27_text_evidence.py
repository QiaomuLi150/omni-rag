"""Default-off M27 text evidence recovery controls and pool assembly."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Sequence


def text_evidence_recovery_enabled() -> bool:
    """Require both an explicit feature opt-in and the isolated M27 gate."""
    requested = os.environ.get("MMR_M27_TEXT_EVIDENCE_RECOVERY", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    isolated = os.environ.get("MMR_M27_EVAL", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    return requested and isolated


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    for key in ("candidate_id", "item_id", "id"):
        value = candidate.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def build_text_selection_pool(
    reranked_candidates: Sequence[Mapping[str, Any]],
    fusion_candidates: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Append bounded fusion overflow after the existing reranked prefix.

    The reranker output remains authoritative for candidates it scored.
    Overflow is retained in stable first-stage fusion order and is never sent
    through another reranker request. At most 20 candidates are returned.
    """
    ranked = [dict(candidate) for candidate in reranked_candidates]
    if len(ranked) >= 20:
        return ranked[:20]
    seen = {_candidate_id(candidate) for candidate in ranked}
    overflow: List[Dict[str, Any]] = []
    for candidate in fusion_candidates:
        item = dict(candidate)
        candidate_id = _candidate_id(item)
        if not candidate_id or candidate_id in seen:
            continue
        seen.add(candidate_id)
        overflow.append(item)
        if len(ranked) + len(overflow) >= 20:
            break
    overflow.sort(key=lambda item: (
        int(item.get("first_stage_rank") or item.get("rrf_rank") or 10**9),
        _candidate_id(item),
    ))
    for item in overflow:
        item["rerank_rank"] = len(ranked) + 1
        item["rerank_status"] = "NOT_RERANKED_M27_FUSION_OVERFLOW"
        ranked.append(item)
    return ranked
