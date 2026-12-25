"""
src/gateway/evidence_selectors.py

Milestone P26-R: Diversity-Aware Evidence Packaging & Adaptive Budgeting.

Provides deterministic evidence packaging policies:
- S0: Vanilla Top-N (Greedy Reranker Score)
- S1: MMR (Maximal Marginal Relevance)
- S2: Document / Page Round-Robin
- S3: Complement-Aware Hybrid Diversity Selector
- Adaptive Evidence Budgeting (Top-5, Top-7, Top-10)
"""

import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple


def _word_tokens(text: str) -> Set[str]:
    """Tokenize text into lowercase alphanumeric words."""
    if not text:
        return set()
    return set(re.findall(r"\w+", text.lower()))


def _jaccard_similarity(tokens1: Set[str], tokens2: Set[str]) -> float:
    """Computes Jaccard word similarity between two token sets."""
    if not tokens1 or not tokens2:
        return 0.0
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)
    return intersection / union if union > 0 else 0.0


def select_vanilla(candidates: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """S0: Vanilla Top-N by reranker score."""
    return candidates[:limit]


def select_mmr(
    candidates: List[Dict[str, Any]],
    limit: int,
    mmr_lambda: float = 0.7,
) -> List[Dict[str, Any]]:
    """
    S1: Maximal Marginal Relevance (MMR) Selector.
    Balances individual reranker relevance with inter-candidate diversity.
    MMR(i) = lambda * Rel(i) - (1 - lambda) * max_{j in S} Sim(i, j)
    """
    if not candidates or limit <= 0:
        return []
    if len(candidates) <= limit:
        return list(candidates)

    # Pre-extract token sets and scores
    token_cache = [_word_tokens(c.get("content", "")) for c in candidates]
    scores = [float(c.get("rerank_score", c.get("score", 0.0))) for c in candidates]
    max_s = max(scores) if scores else 1.0
    min_s = min(scores) if scores else 0.0
    denom = max(max_s - min_s, 1e-6)
    norm_scores = [(s - min_s) / denom for s in scores]

    selected_indices: List[int] = []
    # Pick first candidate with highest score
    first_idx = int(scores.index(max(scores)))
    selected_indices.append(first_idx)

    remaining_indices = [i for i in range(len(candidates)) if i != first_idx]

    while len(selected_indices) < limit and remaining_indices:
        best_idx = -1
        best_mmr_val = -1e9

        for cand_idx in remaining_indices:
            rel = norm_scores[cand_idx]
            cand_tokens = token_cache[cand_idx]
            max_sim = max(
                _jaccard_similarity(cand_tokens, token_cache[sel_idx])
                for sel_idx in selected_indices
            )
            mmr_val = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim
            if mmr_val > best_mmr_val:
                best_mmr_val = mmr_val
                best_idx = cand_idx

        if best_idx >= 0:
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        else:
            break

    return [candidates[i] for i in selected_indices]


def select_round_robin(
    candidates: List[Dict[str, Any]],
    limit: int,
    max_per_doc: int = 2,
    score_drop_tolerance: float = 0.20,
) -> List[Dict[str, Any]]:
    """
    S2: Document / Page Round-Robin Selector.
    Distributes evidence across distinct source documents to prevent
    a single filing from monopolizing the context window.
    """
    if not candidates or limit <= 0:
        return []
    if len(candidates) <= limit:
        return list(candidates)

    top_score = float(candidates[0].get("rerank_score", candidates[0].get("score", 0.0)))
    min_acceptable_score = top_score - score_drop_tolerance

    # Group by source_id preserving rank order
    doc_groups: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        src = str(c.get("source_id", "default_doc"))
        doc_groups.setdefault(src, []).append(c)

    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    doc_counts: Dict[str, int] = {}

    # Order documents by their best candidate score
    doc_order = sorted(
        doc_groups.keys(),
        key=lambda d: float(doc_groups[d][0].get("rerank_score", doc_groups[d][0].get("score", 0.0))),
        reverse=True,
    )

    round_idx = 0
    while len(selected) < limit:
        progress = False
        for doc in doc_order:
            if len(selected) >= limit:
                break
            if doc_counts.get(doc, 0) >= max_per_doc:
                continue

            available = [
                c for c in doc_groups[doc]
                if str(c.get("id")) not in selected_ids
            ]
            if not available:
                continue

            cand = available[0]
            score = float(cand.get("rerank_score", cand.get("score", 0.0)))
            # If not round 0, check score drop tolerance against top candidate
            if round_idx > 0 and score < min_acceptable_score:
                continue

            selected.append(cand)
            selected_ids.add(str(cand.get("id")))
            doc_counts[doc] = doc_counts.get(doc, 0) + 1
            progress = True

        if not progress:
            # Fall back to remaining highest scoring candidates if slots still open
            for c in candidates:
                if len(selected) >= limit:
                    break
                cid = str(c.get("id"))
                if cid not in selected_ids:
                    selected.append(c)
                    selected_ids.add(cid)
            break
        round_idx += 1

    return selected


def select_complement_aware(
    candidates: List[Dict[str, Any]],
    limit: int,
    redundancy_threshold: float = 0.45,
    max_per_doc: int = 2,
    complementary_keywords: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    S3: Complement-Aware Hybrid Diversity Selector.
    Distinguishes useful complementary adjacent pages (footnotes, continued tables)
    from redundant sibling pages with duplicate disclosures.
    """
    if not candidates or limit <= 0:
        return []
    if len(candidates) <= limit:
        return list(candidates)

    if complementary_keywords is None:
        complementary_keywords = {
            "note", "notes", "footnote", "footnotes", "continued", "table",
            "exhibit", "schedule", "reconciliation", "see", "refer", "item",
            "subsequent", "condensed", "consolidated", "statement"
        }

    token_cache = [_word_tokens(c.get("content", "")) for c in candidates]
    top_score = float(candidates[0].get("rerank_score", candidates[0].get("score", 0.0)))

    selected: List[Dict[str, Any]] = []
    selected_indices: List[int] = []
    selected_doc_counts: Dict[str, int] = {}
    selected_doc_pages: Dict[str, Set[int]] = {}

    # Always pick the top-ranked anchor candidate
    selected.append(candidates[0])
    selected_indices.append(0)
    src0 = str(candidates[0].get("source_id", "doc"))
    p0 = candidates[0].get("page")
    selected_doc_counts[src0] = 1
    if p0 is not None:
        selected_doc_pages.setdefault(src0, set()).add(int(p0))

    remaining = list(range(1, len(candidates)))

    while len(selected) < limit and remaining:
        best_idx = -1
        best_score = -1e9

        for idx in remaining:
            c = candidates[idx]
            score = float(c.get("rerank_score", c.get("score", 0.0)))
            src = str(c.get("source_id", "doc"))
            page = c.get("page")
            tokens = token_cache[idx]

            # Compute max overlap with already selected candidates
            max_sim = max(
                _jaccard_similarity(tokens, token_cache[s_idx])
                for s_idx in selected_indices
            )

            # Diversity adjustment
            adjusted_score = score
            doc_count = selected_doc_counts.get(src, 0)

            if doc_count > 0:
                # Sibling page from same document
                pages_in_doc = selected_doc_pages.get(src, set())
                is_adjacent = False
                if page is not None and pages_in_doc:
                    is_adjacent = any(abs(int(page) - sp) == 1 for sp in pages_in_doc)

                # Check complementary content
                has_comp_signal = bool(tokens & complementary_keywords)

                if is_adjacent and has_comp_signal and max_sim < redundancy_threshold:
                    # High-value complementary page (e.g. adjacent table note)
                    adjusted_score = score * 0.95
                elif max_sim >= redundancy_threshold:
                    # Redundant sibling page
                    adjusted_score = score * 0.50
                elif doc_count >= max_per_doc:
                    # Document saturation penalty
                    adjusted_score = score * 0.60
                else:
                    adjusted_score = score * 0.85
            else:
                # Novel document bonus: boosts multi-entity coverage
                adjusted_score = score * 1.05

            if adjusted_score > best_score:
                best_score = adjusted_score
                best_idx = idx

        if best_idx >= 0:
            chosen = candidates[best_idx]
            selected.append(chosen)
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

            src_chosen = str(chosen.get("source_id", "doc"))
            p_chosen = chosen.get("page")
            selected_doc_counts[src_chosen] = selected_doc_counts.get(src_chosen, 0) + 1
            if p_chosen is not None:
                selected_doc_pages.setdefault(src_chosen, set()).add(int(p_chosen))
        else:
            break

    return selected


def _stable_candidate_id(candidate: Dict[str, Any]) -> str:
    """Return the persistent candidate identity used by the gateway."""
    for key in ("candidate_id", "item_id", "id"):
        value = candidate.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _stable_source_identity(candidate: Dict[str, Any]) -> str:
    """Group candidates by source identity without inventing one from rank."""
    metadata = candidate.get("metadata") or {}
    for key in ("source_id", "source_document_id", "asset_id", "source_name"):
        value = candidate.get(key) or metadata.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return _stable_candidate_id(candidate)


def _evidence_kind(candidate: Dict[str, Any]) -> str:
    """Classify the delivered representation, conservatively and label-free."""
    metadata = candidate.get("metadata") or {}
    value = str(
        candidate.get("evidence_kind")
        or metadata.get("evidence_kind")
        or candidate.get("modality")
        or metadata.get("modality")
        or candidate.get("channel")
        or "text"
    ).lower()
    if "table" in value or str(metadata.get("element_type") or "").lower() == "table":
        return "table"
    if any(token in value for token in ("image", "visual", "page", "figure", "picture")):
        return "image"
    if any(token in value for token in ("audio", "video")):
        return "media"
    return "text"


def _native_image_feasible(candidate: Dict[str, Any]) -> bool:
    """Check the actual file handed to the native reader path."""
    metadata = candidate.get("metadata") or {}
    value = candidate.get("image_path") or candidate.get("media_path") or metadata.get("image_path")
    return bool(value and Path(str(value)).is_file())


def _required_kinds(required_modalities: Optional[Set[str]], query: str) -> Set[str]:
    """Map the authorized modality plan and query hints to delivery kinds."""
    kinds: Set[str] = set()
    for value in required_modalities or set():
        value = str(value).lower()
        if value in {"visual", "image"}:
            kinds.add("image")
        elif value in {"text", "table"}:
            kinds.add(value)
        elif value in {"audio", "video"}:
            kinds.add("media")
    q_lower = str(query or "").lower()
    if not kinds and re.search(r"\b(image|picture|photo|visual|logo|shape)\b", q_lower):
        kinds.add("image")
    if re.search(r"\b(table|row|column|rank|listed|schedule|season)\b", q_lower):
        kinds.add("table")
    return kinds


def _kind_satisfies(kind: str, required_kind: str) -> bool:
    """Tables are text-bearing evidence for a text-channel requirement."""
    return kind == required_kind or (required_kind == "text" and kind == "table")


def _candidate_score(candidate: Dict[str, Any]) -> float:
    for key in ("rerank_score", "score", "rrf_score"):
        try:
            value = candidate.get(key)
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def select_source_aware(
    candidates: List[Dict[str, Any]],
    query: str = "",
    limit: int = 5,
    required_modalities: Optional[Set[str]] = None,
    native_image_limit: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select a bounded, source-aware multimodal evidence set.

    This policy is deliberately non-semantic: it uses only the existing
    reranker order/scores, stable candidate metadata, modality declarations,
    and whether an image path is actually readable.  It never reads labels,
    answer strings, or evaluator support IDs.
    """
    hard_limit = max(0, min(int(limit), 5))
    image_limit = max(0, min(int(native_image_limit), 5))
    diagnostics: Dict[str, Any] = {
        "policy": "source_aware_v1",
        "budget": hard_limit,
        "image_payload_limit": image_limit,
        "required_kinds": sorted(_required_kinds(required_modalities, query)),
        "deduplicated_candidate_count": 0,
        "selected": [],
        "excluded": [],
        "capacity_refusals": [],
    }
    if not candidates or hard_limit <= 0:
        diagnostics["capacity_refusals"].append({"reason": "empty_pool_or_zero_budget"})
        return [], diagnostics

    # Deduplicate the same persistent identity. Prefer a feasible image or the
    # highest existing reranker position, then use the ID as a final tie-break.
    by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_ids: Set[str] = set()
    for original_position, candidate in enumerate(candidates):
        item = dict(candidate)
        cid = _stable_candidate_id(item)
        if not cid:
            diagnostics["excluded"].append({"candidate_id": "", "reason": "missing_stable_candidate_identity"})
            continue
        item["_source_aware_position"] = original_position
        item["_source_aware_kind"] = _evidence_kind(item)
        item["_source_aware_source"] = _stable_source_identity(item)
        item["_source_aware_native_image_feasible"] = _native_image_feasible(item)
        prior = by_id.get(cid)
        if prior is None:
            by_id[cid] = item
            continue
        duplicate_ids.add(cid)
        prior_key = (
            int(prior.get("_source_aware_native_image_feasible", False)),
            _candidate_score(prior),
            -int(prior.get("_source_aware_position", 0)),
            cid,
        )
        item_key = (
            int(item.get("_source_aware_native_image_feasible", False)),
            _candidate_score(item),
            -int(item.get("_source_aware_position", 0)),
            cid,
        )
        if item_key > prior_key:
            by_id[cid] = item
    ordered = sorted(
        by_id.values(),
        key=lambda item: (
            int(item.get("rerank_rank") or item.get("first_stage_rank") or item.get("_source_aware_position", 0)),
            -_candidate_score(item),
            _stable_candidate_id(item),
        ),
    )
    diagnostics["deduplicated_candidate_count"] = len(ordered)
    for cid in sorted(duplicate_ids):
        diagnostics["excluded"].append({"candidate_id": cid, "reason": "duplicate_stable_candidate_identity"})

    required = _required_kinds(required_modalities, query)
    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    selected_source_kinds: Set[Tuple[str, str]] = set()
    selected_kinds: Set[str] = set()
    images_used = 0

    def candidate_rank(item: Dict[str, Any]) -> Tuple[float, int, str]:
        return (
            -_candidate_score(item),
            int(item.get("rerank_rank") or item.get("first_stage_rank") or item.get("_source_aware_position", 0)),
            _stable_candidate_id(item),
        )

    def choose(item: Dict[str, Any], reason: str) -> bool:
        nonlocal images_used
        cid = _stable_candidate_id(item)
        kind = str(item.get("_source_aware_kind") or _evidence_kind(item))
        source = str(item.get("_source_aware_source") or _stable_source_identity(item))
        if cid in selected_ids or len(selected) >= hard_limit:
            return False
        if kind == "image":
            if not item.get("_source_aware_native_image_feasible"):
                diagnostics["excluded"].append({"candidate_id": cid, "reason": "native_image_not_feasible"})
                return False
            if images_used >= image_limit:
                diagnostics["capacity_refusals"].append({
                    "candidate_id": cid,
                    "reason": "image_payload_limit",
                    "limit": image_limit,
                })
                return False
            images_used += 1
        selected.append(item)
        selected_ids.add(cid)
        selected_source_kinds.add((source, kind))
        selected_kinds.add(kind)
        diagnostics["selected"].append({
            "candidate_id": cid,
            "source_identity": source,
            "kind": kind,
            "score": round(_candidate_score(item), 8),
            "reason": reason,
        })
        return True

    # Anchor on the strongest feasible candidate. An infeasible image is never
    # allowed to consume the only native media slot.
    for item in sorted(ordered, key=candidate_rank):
        if str(item.get("_source_aware_kind")) == "image" and not item.get("_source_aware_native_image_feasible"):
            diagnostics["excluded"].append({"candidate_id": _stable_candidate_id(item), "reason": "native_image_not_feasible"})
            continue
        if choose(item, "highest_relevance_feasible_anchor"):
            break

    # Add the best candidate for each unmet required kind. This is based only
    # on the authorized modality plan/query metadata, never on gold support.
    for kind in sorted(required):
        if any(_kind_satisfies(selected_kind, kind) for selected_kind in selected_kinds) or len(selected) >= hard_limit:
            continue
        options = [
            item for item in ordered
            if _kind_satisfies(str(item.get("_source_aware_kind")), kind)
            and _stable_candidate_id(item) not in selected_ids
        ]
        options.sort(key=candidate_rank)
        for item in options:
            if choose(item, f"required_modality_{kind}"):
                break
        else:
            diagnostics["capacity_refusals"].append({"kind": kind, "reason": "required_kind_unavailable_or_infeasible"})

    # Fill remaining slots while penalizing same-source/same-kind redundancy
    # and rewarding a complementary kind from an already represented source.
    while len(selected) < hard_limit:
        remaining = [item for item in ordered if _stable_candidate_id(item) not in selected_ids]
        if not remaining:
            break

        def utility(item: Dict[str, Any]) -> Tuple[float, int, str]:
            cid = _stable_candidate_id(item)
            kind = str(item.get("_source_aware_kind"))
            source = str(item.get("_source_aware_source"))
            if kind == "image" and not item.get("_source_aware_native_image_feasible"):
                return (-math.inf, 10**9, cid)
            if kind == "image" and images_used >= image_limit:
                return (-math.inf, 10**9, cid)
            value = _candidate_score(item)
            if any(_kind_satisfies(kind, required_kind) for required_kind in required) and not any(
                _kind_satisfies(selected_kind, kind) for selected_kind in selected_kinds
            ):
                value += abs(value or 1.0) * 0.20
            if kind not in selected_kinds:
                value += abs(value or 1.0) * 0.05
            if (source, kind) in selected_source_kinds:
                value -= abs(value or 1.0) * 0.15
            if any(source == str(chosen.get("_source_aware_source")) and kind != str(chosen.get("_source_aware_kind")) for chosen in selected):
                value += abs(value or 1.0) * 0.04
            return (
                value,
                -int(item.get("rerank_rank") or item.get("first_stage_rank") or item.get("_source_aware_position", 0)),
                cid,
            )

        best = max(remaining, key=utility)
        if utility(best)[0] == -math.inf:
            for item in remaining:
                cid = _stable_candidate_id(item)
                kind = str(item.get("_source_aware_kind"))
                reason = "native_image_not_feasible" if kind == "image" and not item.get("_source_aware_native_image_feasible") else "image_payload_limit"
                if reason == "image_payload_limit":
                    diagnostics["capacity_refusals"].append({
                        "candidate_id": cid,
                        "reason": reason,
                        "limit": image_limit,
                    })
                diagnostics["excluded"].append({"candidate_id": cid, "reason": reason})
            break
        choose(best, "relevance_with_complementarity_and_redundancy_penalty")

    selected_id_set = {_stable_candidate_id(item) for item in selected}
    for item in ordered:
        cid = _stable_candidate_id(item)
        if cid not in selected_id_set and not any(row.get("candidate_id") == cid for row in diagnostics["excluded"]):
            reason = "evidence_budget_or_source_redundancy"
            if str(item.get("_source_aware_kind")) == "image" and not item.get("_source_aware_native_image_feasible"):
                reason = "native_image_not_feasible"
            elif str(item.get("_source_aware_kind")) == "image" and images_used >= image_limit:
                reason = "image_payload_limit"
            diagnostics["excluded"].append({"candidate_id": cid, "reason": reason})

    # Internal bookkeeping never enters prompt text or response telemetry.
    for item in selected:
        for key in (
            "_source_aware_position",
            "_source_aware_kind",
            "_source_aware_source",
            "_source_aware_native_image_feasible",
        ):
            item.pop(key, None)
    return selected, diagnostics


# M16-T is intentionally separate from ``source_aware_v1``.  The earlier
# selector used modality quotas and source grouping; this policy uses only
# explicit entity/title relationships between already-ranked candidates.  It
# remains opt-in at the controller layer and is safe to exercise offline.
_CROSS_SOURCE_STOPWORDS = {
    "a", "an", "and", "are", "at", "by", "for", "from", "in", "is", "of",
    "on", "or", "the", "to", "with", "and", "city", "county", "fc", "f", "c",
    "list", "season", "table", "film", "series", "state", "team", "league",
}


def _cross_source_tokens(value: Any) -> List[str]:
    """Normalize public source/title metadata for relationship matching."""
    normalized = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    tokens = re.findall(r"[a-z0-9]+", normalized.lower())
    return [token for token in tokens if len(token) >= 3 and token not in _CROSS_SOURCE_STOPWORDS]


def _cross_source_phrase(value: Any) -> str:
    tokens = _cross_source_tokens(value)
    if len(tokens) >= 2:
        return " ".join(tokens)
    if tokens and len(tokens[0]) >= 4:
        return tokens[0]
    return ""


def _cross_source_metadata_text(candidate: Dict[str, Any]) -> str:
    metadata = candidate.get("metadata") or {}
    values = [
        candidate.get("source_name"),
        candidate.get("content"),
        candidate.get("source_url"),
        metadata.get("source_name"),
        metadata.get("title"),
        metadata.get("table_name"),
        metadata.get("table_headers"),
        metadata.get("linked_entities"),
        metadata.get("source_context"),
    ]
    return " ".join(str(value or "") for value in values)


def _cross_source_relationship(candidate: Dict[str, Any], selected: Dict[str, Any]) -> bool:
    """Return true only for an explicit normalized title/entity relationship."""
    candidate_phrase = _cross_source_phrase(
        candidate.get("source_name") or (candidate.get("metadata") or {}).get("source_name")
    )
    selected_phrase = _cross_source_phrase(
        selected.get("source_name") or (selected.get("metadata") or {}).get("source_name")
    )
    candidate_body = " ".join(_cross_source_tokens(_cross_source_metadata_text(candidate)))
    selected_body = " ".join(_cross_source_tokens(_cross_source_metadata_text(selected)))
    return bool(
        (candidate_phrase and candidate_phrase in selected_body)
        or (selected_phrase and selected_phrase in candidate_body)
    )


def select_cross_source(
    candidates: List[Dict[str, Any]],
    query: str = "",
    limit: int = 5,
    required_modalities: Optional[Set[str]] = None,
    native_image_limit: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select a deterministic cross-source evidence set from a ranked pool.

    The selector does not inspect answers, labels or evaluator support IDs. It
    deduplicates stable candidates, rewards an explicit normalized source/title
    relationship to selected evidence, preserves declared modality needs, and
    checks native image feasibility before consuming an image slot.  The
    relationship reward is deliberately bounded so unrelated high-ranked
    evidence remains competitive.  All decisions are returned as ID-only
    diagnostics for safe tracing.
    """
    hard_limit = max(0, min(int(limit), 5))
    image_limit = max(0, min(int(native_image_limit), 5))
    diagnostics: Dict[str, Any] = {
        "policy": "cross_source_v1",
        "budget": hard_limit,
        "image_payload_limit": image_limit,
        "required_kinds": sorted(_required_kinds(required_modalities, query)),
        "deduplicated_candidate_count": 0,
        "selected": [],
        "excluded": [],
        "capacity_refusals": [],
    }
    if not candidates or hard_limit <= 0:
        diagnostics["capacity_refusals"].append({"reason": "empty_pool_or_zero_budget"})
        return [], diagnostics

    by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_ids: Set[str] = set()
    for position, candidate in enumerate(candidates):
        item = dict(candidate)
        candidate_id = _stable_candidate_id(item)
        if not candidate_id:
            diagnostics["excluded"].append({"candidate_id": "", "reason": "missing_stable_candidate_identity"})
            continue
        item["_cross_source_position"] = position
        item["_cross_source_kind"] = _evidence_kind(item)
        item["_cross_source_native_image_feasible"] = _native_image_feasible(item)
        prior = by_id.get(candidate_id)
        if prior is None:
            by_id[candidate_id] = item
            continue
        duplicate_ids.add(candidate_id)
        prior_key = (
            int(prior.get("_cross_source_native_image_feasible", False)),
            -int(prior.get("rerank_rank") or prior.get("first_stage_rank") or 10**9),
            -int(prior.get("_cross_source_position", 0)),
        )
        item_key = (
            int(item.get("_cross_source_native_image_feasible", False)),
            -int(item.get("rerank_rank") or item.get("first_stage_rank") or 10**9),
            -int(item.get("_cross_source_position", 0)),
        )
        if item_key > prior_key:
            by_id[candidate_id] = item

    ordered = sorted(
        by_id.values(),
        key=lambda item: (
            int(item.get("rerank_rank") or item.get("first_stage_rank") or item.get("_cross_source_position", 0)),
            -_candidate_score(item),
            _stable_candidate_id(item),
        ),
    )
    diagnostics["deduplicated_candidate_count"] = len(ordered)
    for candidate_id in sorted(duplicate_ids):
        diagnostics["excluded"].append({"candidate_id": candidate_id, "reason": "duplicate_stable_candidate_identity"})

    required = _required_kinds(required_modalities, query)
    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    image_count = 0

    def rank(item: Dict[str, Any]) -> int:
        return int(item.get("rerank_rank") or item.get("first_stage_rank") or item.get("_cross_source_position", 0) + 1)

    def choose(item: Dict[str, Any], reason: str, related_to: Optional[List[str]] = None) -> bool:
        nonlocal image_count
        candidate_id = _stable_candidate_id(item)
        kind = str(item.get("_cross_source_kind") or _evidence_kind(item))
        if candidate_id in selected_ids or len(selected) >= hard_limit:
            return False
        if kind == "image":
            if not item.get("_cross_source_native_image_feasible"):
                diagnostics["excluded"].append({"candidate_id": candidate_id, "reason": "native_image_not_feasible"})
                return False
            if image_count >= image_limit:
                diagnostics["capacity_refusals"].append({"candidate_id": candidate_id, "reason": "image_payload_limit", "limit": image_limit})
                return False
            image_count += 1
        selected.append(item)
        selected_ids.add(candidate_id)
        row = {
            "candidate_id": candidate_id,
            "kind": kind,
            "rank": rank(item),
            "reason": reason,
        }
        if related_to:
            row["related_to"] = sorted(related_to)
        diagnostics["selected"].append(row)
        return True

    for item in ordered:
        if str(item.get("_cross_source_kind")) == "image" and not item.get("_cross_source_native_image_feasible"):
            diagnostics["excluded"].append({"candidate_id": _stable_candidate_id(item), "reason": "native_image_not_feasible"})
            continue
        if choose(item, "highest_relevance_feasible_anchor"):
            break

    # The request plan is an execution contract, not a gold label. Preserve a
    # feasible candidate for each explicitly requested modality before using
    # the relationship-aware fill policy. This avoids a selector-induced
    # modality failure while keeping the rest of the budget score-driven.
    for required_kind in sorted(required):
        represented = {str(item.get("_cross_source_kind")) for item in selected}
        if any(_kind_satisfies(kind, required_kind) for kind in represented):
            continue
        options = [
            item for item in ordered
            if _kind_satisfies(str(item.get("_cross_source_kind")), required_kind)
            and _stable_candidate_id(item) not in selected_ids
            and not (
                str(item.get("_cross_source_kind")) == "image"
                and (
                    not item.get("_cross_source_native_image_feasible")
                    or image_count >= image_limit
                )
            )
        ]
        if options and len(selected) < hard_limit:
            # A lower-ranked candidate with an explicit title/entity
            # relationship to the selected anchor is more useful than an
            # unrelated near-tie.  The relationship is still bounded by the
            # declared modality/image/budget checks above.
            options.sort(
                key=lambda item: (
                    bool(any(_cross_source_relationship(item, chosen) for chosen in selected)),
                    -rank(item),
                    _stable_candidate_id(item),
                ),
                reverse=True,
            )
            related = [
                _stable_candidate_id(chosen)
                for chosen in selected
                if _cross_source_relationship(options[0], chosen)
            ]
            choose(
                options[0],
                "explicit_source_relationship" if related else f"required_modality_{required_kind}",
                related,
            )
        else:
            diagnostics["capacity_refusals"].append({
                "kind": required_kind,
                "reason": "required_kind_unavailable_or_infeasible",
            })

    while len(selected) < hard_limit:
        remaining = [item for item in ordered if _stable_candidate_id(item) not in selected_ids]
        if not remaining:
            break
        represented = {str(item.get("_cross_source_kind")) for item in selected}
        pool_size = max(len(ordered), 1)

        def utility(item: Dict[str, Any]) -> Tuple[float, int, str]:
            kind = str(item.get("_cross_source_kind"))
            if kind == "image" and not item.get("_cross_source_native_image_feasible"):
                return (-math.inf, 10**9, _stable_candidate_id(item))
            if kind == "image" and image_count >= image_limit:
                return (-math.inf, 10**9, _stable_candidate_id(item))
            related = [
                _stable_candidate_id(chosen)
                for chosen in selected
                if _cross_source_relationship(item, chosen)
            ]
            relevance = 1.0 - (rank(item) - 1) / pool_size
            relationship_bonus = 0.60 if related else 0.0
            unmet_modality_bonus = 0.08 if kind in required and kind not in represented else 0.0
            new_kind_bonus = 0.15 if kind not in represented else 0.0
            return (
                relevance + relationship_bonus + unmet_modality_bonus + new_kind_bonus,
                -rank(item),
                _stable_candidate_id(item),
            )

        feasible = [item for item in remaining if utility(item)[0] != -math.inf]
        if not feasible:
            for item in remaining:
                kind = str(item.get("_cross_source_kind"))
                reason = "native_image_not_feasible" if kind == "image" and not item.get("_cross_source_native_image_feasible") else "image_payload_limit"
                if reason == "image_payload_limit":
                    diagnostics["capacity_refusals"].append({
                        "candidate_id": _stable_candidate_id(item),
                        "reason": reason,
                        "limit": image_limit,
                    })
                diagnostics["excluded"].append({"candidate_id": _stable_candidate_id(item), "reason": reason})
            break
        best = max(feasible, key=utility)
        related = [
            _stable_candidate_id(chosen)
            for chosen in selected
            if _cross_source_relationship(best, chosen)
        ]
        choose(best, "explicit_source_relationship" if related else "ranked_fallback", related)

    selected_id_set = {_stable_candidate_id(item) for item in selected}
    for item in ordered:
        candidate_id = _stable_candidate_id(item)
        if candidate_id in selected_id_set or any(row.get("candidate_id") == candidate_id for row in diagnostics["excluded"]):
            continue
        diagnostics["excluded"].append({"candidate_id": candidate_id, "reason": "evidence_budget_or_ranked_fallback"})

    for item in selected:
        for key in (
            "_cross_source_position",
            "_cross_source_kind",
            "_cross_source_native_image_feasible",
        ):
            item.pop(key, None)
    return selected, diagnostics


def evaluate_adaptive_evidence_budget(
    query: str,
    candidates: List[Dict[str, Any]],
    default_budget: int = 5,
) -> Tuple[int, str]:
    """
    Evaluates cheap online sufficiency signals to adaptively allocate
    evidence context budget (Top-5, Top-7, or Top-10).
    Zero benchmark or gold label access.
    """
    q_lower = query.lower()

    # 1. Comparison & Multi-entity query signals
    comp_keywords = [
        "compare", "versus", "vs", "both", "between", "differ", "difference",
        "increase", "decrease", "growth", "higher", "lower", "change from",
    ]
    is_comparison = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in comp_keywords)

    # 2. Multi-year query detection (e.g. "2023 and 2024", "2022 vs 2023")
    years = re.findall(r"\b(19\d\d|20\d\d)\b", q_lower)
    is_multi_year = len(set(years)) >= 2

    # 3. Candidate pool dispersion signals
    top10 = candidates[:10]
    distinct_sources_top10 = len(set(str(c.get("source_id", "")) for c in top10 if c.get("source_id")))

    # 4. Complementary neighbor candidate detection
    has_high_scoring_neighbor = False
    for c in top10:
        if c.get("expanded", False) and float(c.get("rerank_score", 0.0)) >= 0.70:
            has_high_scoring_neighbor = True
            break

    # Decision tree:
    if is_comparison and (is_multi_year or distinct_sources_top10 >= 3):
        return 10, "MULTI_ENTITY_COMPARISON_HIGH_COMPLEXITY"

    if is_comparison or is_multi_year:
        return 7, "COMPARISON_OR_MULTI_YEAR_QUERY"

    if has_high_scoring_neighbor and distinct_sources_top10 >= 2:
        return 7, "COMPLEMENTARY_NEIGHBOR_AND_MULTI_SOURCE"

    if distinct_sources_top10 >= 4:
        return 7, "DIFFUSE_SOURCE_DISTRIBUTION"

    # Default compact budget
    return default_budget, "COMPACT_FAST_PATH_BUDGET"


def evaluate_audio_evidence_budget(
    candidates: List[Dict[str, Any]],
    default_budget: int = 5,
    expanded_budget: int = 10,
    low_margin_threshold: float = 0.05,
) -> Tuple[int, str]:
    """Select a bounded audio evidence budget from native scores only.

    The opt-in policy is label-free and query-text-free: it expands delivery
    when the two leading native first-stage scores are close. It never changes
    the first-stage candidate ranking.
    """
    if not candidates or default_budget <= 0:
        return max(0, int(default_budget)), "AUDIO_COMPACT_EMPTY_OR_DISABLED"

    scores: List[float] = []
    for candidate in candidates[:2]:
        raw_scores = candidate.get("first_stage_scores") or {}
        if raw_scores:
            try:
                scores.append(max(float(value) for value in raw_scores.values()))
                continue
            except (TypeError, ValueError):
                pass
        try:
            scores.append(float(candidate.get("score", 0.0)))
        except (TypeError, ValueError):
            scores.append(0.0)

    if len(scores) < 2:
        return min(int(default_budget), len(candidates)), "AUDIO_COMPACT_INSUFFICIENT_MARGIN"

    margin = scores[0] - scores[1]
    if margin < float(low_margin_threshold):
        return min(max(int(default_budget), int(expanded_budget)), len(candidates)), "AUDIO_EXPANDED_LOW_TOP_MARGIN"
    return min(int(default_budget), len(candidates)), "AUDIO_COMPACT_HIGH_TOP_MARGIN"


def select_evidence(
    candidates: List[Dict[str, Any]],
    query: str = "",
    selector_type: str = "complement_aware",
    limit: int = 5,
    mmr_lambda: float = 0.7,
    redundancy_threshold: float = 0.45,
    max_siblings_per_doc: int = 2,
) -> List[Dict[str, Any]]:
    """
    Main dispatcher for evidence packaging policies.
    Supported types: 'vanilla', 'mmr', 'round_robin', 'complement_aware'
    """
    s_type = (selector_type or "vanilla").lower()
    if s_type == "vanilla":
        return select_vanilla(candidates, limit)
    elif s_type == "mmr":
        return select_mmr(candidates, limit, mmr_lambda=mmr_lambda)
    elif s_type in ("round_robin", "roundrobin"):
        return select_round_robin(candidates, limit, max_per_doc=max_siblings_per_doc)
    elif s_type in ("complement_aware", "complement", "hybrid"):
        return select_complement_aware(
            candidates,
            limit=limit,
            redundancy_threshold=redundancy_threshold,
            max_per_doc=max_siblings_per_doc,
        )
    else:
        return select_vanilla(candidates, limit)

