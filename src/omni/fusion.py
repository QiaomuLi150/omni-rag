"""Rank-only fusion, deterministic de-duplication and selection of candidates from several retrieval channels (M4).

Scores of different channels come from different models on different scales (a Qwen reranker probability, a lecture moment's normalised cosine, ...).  They are carried through unchanged and NEVER compared:
fusion looks at ranks only.  The method is plain reciprocal-rank fusion, ``sum over channels of 1 / (k + rank)`` with ``k = 60``, over the top ``quota`` candidates of each channel.  There is no learned
reranker and no tuning.  A candidate lives in one channel, so for distinct items the fused order is the rank-interleave of the channels (rank 1 of every channel first, then rank 2, ...); the sum matters only
when de-duplication merges two entries.

De-duplication is deterministic: two candidates are the same item if they have the same ``(channel, candidate_id)``, or the same non-empty normalised text shadow.  The entry kept is the better-ranked one
(lower fused position; ties by channel name, then candidate id); the other is recorded as ``merged_into`` with the reason - never silently dropped.

Selection never lets one channel crowd out another: every channel contributes up to ``per_channel_min`` of its own best first, and the rest of the budget is filled in fused order.  A channel that returned
nothing gets nothing: its share is NOT back-filled with the other channel's candidates beyond ``max_per_channel``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from src.omni.channels import ChannelCandidate, ChannelResult

RRF_K = 60
_WS = re.compile(r"\s+")


def norm_text(t: Optional[str]) -> str:
    return _WS.sub(" ", re.sub(r"[^\w\s]", " ", (t or "").lower())).strip()


@dataclass(eq=False)
class FusedItem:
    candidate: ChannelCandidate
    rrf: float
    fused_rank: int = 0
    merged: List[Dict[str, Any]] = field(default_factory=list)       # candidates folded into this one, with the reason

    @property
    def key(self) -> str:
        return f"{self.candidate.channel}:{self.candidate.candidate_id}"


@dataclass
class FusionResult:
    items: List[FusedItem]                       # fused order, after de-duplication
    selected: List[FusedItem]                    # what goes on to the readers
    omitted: List[Dict[str, Any]]                # {key, reason}: retrieved, not selected
    merged: List[Dict[str, Any]]                 # {dropped, kept, reason}
    method: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "fused_order": [{"key": i.key, "fused_rank": i.fused_rank, "rrf": round(i.rrf, 6), "channel": i.candidate.channel, "native_rank": i.candidate.native_rank} for i in self.items],
                "selected": [i.key for i in self.selected], "omitted": self.omitted, "merged": self.merged}


def fuse(results: Sequence[ChannelResult], quotas: Dict[str, int], max_selected: int = 6, per_channel_min: int = 1, max_per_channel: Optional[Dict[str, int]] = None, k: int = RRF_K,
         must_keep: Sequence[str] = ()) -> FusionResult:
    """``quotas``: the most candidates taken from each channel into fusion (the bound on per-channel candidates).  ``max_selected``: the total sent on.  ``max_per_channel``: a cap per channel in the selection.  ``must_keep`` (M5-C): keys (``channel:candidate_id``) of candidates that are the best retrieved evidence of one INPUT of a
    mixed request; they are selected right after the per-channel minimum even above the channel cap (still bounded by ``max_selected``), so the strongest input cannot push another input's evidence out."""
    pool: List[FusedItem] = []
    omitted: List[Dict[str, Any]] = []
    for r in results:
        q = quotas.get(r.channel, 0)
        for c in sorted(r.candidates, key=lambda c: c.native_rank):
            if c.native_rank <= q:
                pool.append(FusedItem(c, 1.0 / (k + c.native_rank)))
            else:
                omitted.append({"key": f"{c.channel}:{c.candidate_id}", "reason": f"beyond the per-channel candidate quota ({q})"})
    pool.sort(key=lambda i: (-i.rrf, i.candidate.channel, i.candidate.candidate_id))

    kept: List[FusedItem] = []
    merged: List[Dict[str, Any]] = []
    by_id: Dict[str, FusedItem] = {}
    by_text: Dict[str, FusedItem] = {}
    for it in pool:
        c = it.candidate
        text = norm_text(c.text_shadow)
        twin = by_id.get(it.key) or (by_text.get(text) if len(text) >= 20 else None)
        if twin is not None:
            why = "same channel and candidate id" if twin.key == it.key else "identical text shadow"
            row = {"dropped": it.key, "kept": twin.key, "reason": why}
            same_asset = bool((twin.candidate.extra or {}).get("asset_id")) and twin.candidate.channel == it.candidate.channel and (twin.candidate.extra or {}).get("asset_id") == (it.candidate.extra or {}).get("asset_id")
            if not same_asset:                                        # M5-E: two windows of ONE recording share its title; they are one finding, and adding both ranks would favour a recording merely for having several windows (distinct items with equal text still add)
                twin.rrf += it.rrf
            twin.merged.append(row)
            merged.append(row)
            continue
        by_id[it.key] = it
        if len(text) >= 20:
            by_text[text] = it
        kept.append(it)
    kept.sort(key=lambda i: (-i.rrf, i.candidate.channel, i.candidate.candidate_id))
    for pos, it in enumerate(kept, 1):
        it.fused_rank = pos

    cap = dict(max_per_channel or {})
    chosen: List[FusedItem] = []
    counts: Dict[str, int] = {}

    def take(it: FusedItem, force: bool = False) -> bool:
        ch = it.candidate.channel
        if it in chosen or len(chosen) >= max_selected or (not force and counts.get(ch, 0) >= cap.get(ch, max_selected)):
            return False
        chosen.append(it)
        counts[ch] = counts.get(ch, 0) + 1
        return True

    for r in results:                                           # each channel's own best first: no channel is crowded out
        n = 0
        for it in kept:
            if it.candidate.channel == r.channel and n < per_channel_min and take(it):
                n += 1
    keep_keys = set(must_keep)
    for it in kept:
        if it.key in keep_keys:
            take(it, force=True)
    for it in kept:
        take(it)
    chosen.sort(key=lambda i: i.fused_rank)
    for it in kept:
        if it not in chosen:
            ch = it.candidate.channel
            omitted.append({"key": it.key, "reason": f"not selected: {len(chosen)} of {max_selected} slots used" + (f"; channel cap {cap[ch]}" if ch in cap and counts.get(ch, 0) >= cap[ch] else "")})
    method = {"fusion": "reciprocal rank (ranks only)", "k": k, "scores_compared_across_channels": False, "quotas": dict(quotas), "max_selected": max_selected, "per_channel_min": per_channel_min,
              "max_per_channel": cap, "must_keep": sorted(keep_keys), "dedup": "same channel+id, or identical normalised text shadow (>= 20 chars)", "tie_break": "channel name, then candidate id", "learned_reranker": False}
    return FusionResult(kept, chosen, omitted, merged, method)
