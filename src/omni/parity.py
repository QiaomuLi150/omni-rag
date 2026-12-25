"""Which configuration an omni app is running, and why: production parity, explicit experiment overrides, and the settings that decide retrieval and reranking.

An omni test app reads an empty runtime env of its own (``bench.omni_pilot.app_env`` writes it), so by itself it would run the controller's CODE defaults, which are not what the live gateway runs (M3-C: the
two-pass image rerank).  ``app_env`` now overlays the live ``config/runtime.env`` settings by default (never endpoints, ports, keys, media roots or the outbound guard) and records what it did in
``MMR_OMNI_CONFIG_RECORD``: ``{"production_parity", "source", "applied", "blocked_keys", "explicit_overrides"}``.  This module reads that record back and joins it with the effective values the process really
has, so ``GET /v1/omni/capabilities`` and the startup log state the configuration instead of assuming it.  Pure functions of ``os.environ``; no service is contacted.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Mapping, Optional

RECORD_ENV = "MMR_OMNI_CONFIG_RECORD"
# the settings that change which evidence a request retrieves, how it is ranked and what a reader receives
WATCHED = ("MMR_RERANK_IMAGES", "MMR_ROUTE_PROBE_REUSE", "MMR_RELEVANCE_FLOOR", "MMR_OMNI_EVIDENCE_ADAPTER", "MMR_OMNI_OBSERVER_CLIP", "MMR_OMNI_OBSERVER_PROMPT", "MMR_OMNI_OBSERVER_ABLATE")


def describe(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    env = os.environ if environ is None else environ
    raw = env.get(RECORD_ENV)
    rec: Dict[str, Any] = {}
    if raw:
        try:
            rec = json.loads(raw)
        except ValueError:
            rec = {"unreadable_record": True}
    effective = {k: env.get(k) for k in WATCHED}
    declared = {**(rec.get("applied") or {}), **(rec.get("explicit_overrides") or {})}
    drift = {k: {"recorded": v, "effective": env.get(k)} for k, v in declared.items() if k in WATCHED and env.get(k) != v}
    out = {"production_parity": bool(rec.get("production_parity")), "record_present": bool(raw), "source": rec.get("source"), "applied": rec.get("applied") or {}, "blocked_keys": rec.get("blocked_keys") or [],
           "explicit_overrides": rec.get("explicit_overrides") or {}, "effective": effective, "drift_from_record": drift}
    out["config_id"] = hashlib.sha256(json.dumps({"effective": effective, "overrides": out["explicit_overrides"], "parity": out["production_parity"]}, sort_keys=True).encode()).hexdigest()[:12]
    out["note"] = ("production parity: the live runtime.env's retrieval/reranking settings are applied; endpoints, ports, keys, media roots and the outbound guard are never copied" if out["production_parity"]
                   else "NOT production parity: the controller's code defaults apply" if out["record_present"] else "no configuration record: the process environment is used as it is")
    return out
