"""Which selected recording is READ NATIVELY (M9).  The observer budget is one clip per request, so when several recordings are selected only one reaches the model as sound/pictures; the others are delivered as
text.  This module is the single, deterministic rule for that choice, shared by the runner and by offline evaluations, so a retrieval-only run can say which recording WOULD be read natively without calling a model.

Policies
  ``legacy``    the M5-E rule: the best recording of the typed/spoken question first, then the best fused rank.
  ``champion``  a recording that is the rank-1 hit of an INFORMATIVE ranked list (a list whose scores are not degenerate, see ``AVChannel``) is protected; among several candidates:
                  1. in a MIXED request (candidates that represent at least two different inputs, e.g. typed text and an attached image) the best recording of the typed/spoken question first (an attached item is the
                     subject of the question, M5-C) - unchanged; in a single-input request every fused-best recording is "the best of the typed question", so this criterion would always favour the fused rank and
                     defeat the protection: it is not applied;
                  2. champions before non-champions;
                  3. more informative lists agreeing on the same recording first (``len(champion_of)``);
                  4. better fused rank;
                  5. channel name, then candidate id (a fixed, documented tie-break; it names no corpus and no case).
                Raw scores of different spaces or channels are never compared.  When two champions of different lists/channels compete, exactly one is read; the others are delivered as text with the reason
                ``native_slot_conflict`` and the rule that decided (``slot_decision``), so the loss is visible, not silent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

POLICIES = ("legacy", "champion")


def champion_lists(item: Any) -> List[str]:
    """The informative lists in which this candidate is the rank-1 recording ('lecture' counts as one informative list: the lecture channel returns a single ranked list)."""
    ex = getattr(item.candidate, "extra", None) or {}
    got = list(ex.get("champion_of") or [])
    if not got and item.candidate.channel != "av" and item.candidate.native_rank == 1:
        got = [item.candidate.channel]
    return got


def _text_rep(item: Any) -> bool:
    return bool({"text", "speech"} & set((getattr(item.candidate, "extra", None) or {}).get("components") or []))


def _mixed(items: Sequence[Any]) -> bool:
    return len({c for it in items for c in ((getattr(it.candidate, "extra", None) or {}).get("components") or [])}) >= 2


def sort_key(item: Any, policy: str, mixed: bool = True) -> Tuple:
    if policy == "champion":
        ch = champion_lists(item)
        return ((not _text_rep(item)) if mixed else False, not ch, -len(ch), item.fused_rank, item.candidate.channel, str(item.candidate.candidate_id))
    return (not _text_rep(item), item.fused_rank)


def order(items: Sequence[Any], policy: str = "legacy") -> List[Any]:
    if policy not in POLICIES:
        raise ValueError(f"native_slot_policy must be one of {POLICIES}")
    mixed = _mixed(items)
    return sorted(items, key=lambda i: sort_key(i, policy, mixed))


def decision(items: Sequence[Any], policy: str = "legacy") -> Dict[str, Any]:
    """The record of the choice: the order, the winner, and for every loser the first criterion on which it lost to the winner."""
    ordered = order(items, policy)
    if not ordered:
        return {"policy": policy, "winner": None, "candidates": []}
    mixed = _mixed(items)
    names = ("typed_question_recording", "champion_of_an_informative_list", "agreeing_informative_lists", "fused_rank", "channel_then_id") if policy == "champion" else ("typed_question_recording", "fused_rank")
    win = sort_key(ordered[0], policy, mixed)
    rows = []
    for it in ordered:
        k = sort_key(it, policy, mixed)
        lost_on = None if it is ordered[0] else next((names[n] for n in range(len(names)) if n < len(k) and k[n] != win[n]), "tie")
        rows.append({"key": f"{it.candidate.channel}:{it.candidate.candidate_id}", "fused_rank": it.fused_rank, "champion_of": champion_lists(it), "lost_on": lost_on})
    return {"policy": policy, "mixed_request": mixed, "winner": rows[0]["key"], "candidates": rows}
