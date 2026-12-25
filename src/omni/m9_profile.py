"""The M9 profile: the exact option values the V1/V2 validation runs with, as one named record (candidate 3).  Nothing here is a tuned number: the degenerate-list range is the a-priori 0.02 of M7; every other
option is a switch.  ``legacy_profile`` is the original behaviour, selectable for the offline A/B comparison on the same candidate lists."""

from __future__ import annotations

from typing import Any, Dict

from src.omni.av_channel import PROTECTED_DEFAULT_RANGE


def profile() -> Dict[str, Any]:
    return {"name": "m9", "av_candidate_policy": "protected", "degenerate_space_range": PROTECTED_DEFAULT_RANGE, "native_slot_policy": "champion", "native_reads_per_request": 1,
            "guard_derived_figures": True, "guard_typed_attribution": True, "observer_mode": "question_aware"}


def legacy_profile() -> Dict[str, Any]:
    return {"name": "legacy (candidate 2 behaviour)", "av_candidate_policy": "legacy", "degenerate_space_range": None, "native_slot_policy": "legacy", "native_reads_per_request": 1,
            "guard_derived_figures": False, "guard_typed_attribution": False, "observer_mode": "descriptive"}
