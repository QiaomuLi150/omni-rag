"""The evidence manifest of a multi-channel request (M4): one record per piece of evidence, from retrieval to delivery.

Every entry says where it came from (backend, channel, source id, locator: page or clip id and time span), what it natively is and what text stands for it (``text_shadow``), who may see it (ACL scope,
licence keys), whether it is the source's own material (``original``) or something a model said about it (``model_derived``, with the producing model and the entries it was derived from), and how far it got.

States (an entry has a list of them, in order, each with a reason and the stage it happened at):
    retrieved    the channel returned it
    selected     fusion/selection sent it on to a reader stage
    transformed  a model turned it into another representation (an AV clip into observations); the observations are NEW entries, ``model_derived``
    omitted      retrieved or selected, but not delivered to a reader (quota, slot limit, merged duplicate, guard); the reason is recorded
    delivered    it reached a model, with the stage (``observer`` = the audio-video reader, ``final_reader``) and the FORM (native clip / text / observation text)
Nothing is inferred: a state is added by the code that did the thing.  ``delivered`` is never implied by ``selected``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.omni.channels import ChannelCandidate

ORIGINAL, MODEL_DERIVED = "original", "model_derived"
STATES = ("retrieved", "selected", "transformed", "omitted", "delivered")


@dataclass
class Entry:
    entry_id: str
    channel: Optional[str]
    backend: Optional[str]
    source_id: Optional[str]
    locator: Dict[str, Any]
    native_modality: str
    text_shadow_kind: Optional[str]
    text_shadow_chars: int
    origin: str
    acl_scope: Optional[str]
    license_keys: List[str]
    license_status: str
    native_rank: Optional[int] = None
    native_scores: Dict[str, float] = field(default_factory=dict)
    fused_rank: Optional[int] = None
    derived_from: List[str] = field(default_factory=list)
    producer: Optional[str] = None                     # the model that produced a model_derived entry
    states: List[Dict[str, Any]] = field(default_factory=list)
    notes: Dict[str, Any] = field(default_factory=dict)         # model-derived entries: kind (heard/seen), caption check, question-echo diagnostics, prompt mode, ablation

    def has(self, state: str) -> bool:
        return any(s["state"] == state for s in self.states)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["states"] = [dict(s) for s in self.states]
        d["state_set"] = [s for s in STATES if self.has(s)]
        return d


class Manifest:
    def __init__(self) -> None:
        self.entries: Dict[str, Entry] = {}
        self.order: List[str] = []
        self.channels: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ building
    def add_candidate(self, c: ChannelCandidate, fused_rank: Optional[int] = None) -> Entry:
        locator = dict(c.locator)
        if c.extra.get("asset_sha256"):
            locator.setdefault("asset_sha256", c.extra["asset_sha256"])
        e = Entry(c.candidate_id, c.channel, c.backend, c.source_id, locator, c.native_modality, c.text_shadow_kind, len(c.text_shadow or ""),
                  c.origin, c.acl_scope, list(c.license_keys), c.license_status, c.native_rank, dict(c.native_scores), fused_rank)
        self.entries[e.entry_id] = e
        self.order.append(e.entry_id)
        e.states.append({"state": "retrieved", "stage": f"{c.channel}_channel", "reason": f"rank {c.native_rank} of its channel"})
        return e

    def add_derived(self, entry_id: str, derived_from: List[str], producer: str, locator: Dict[str, Any], text_chars: int, source: Entry, reason: str, notes: Optional[Dict[str, Any]] = None) -> Entry:
        e = Entry(entry_id, source.channel, source.backend, source.source_id, dict(locator), "model_observation_text", "model_output", text_chars, MODEL_DERIVED, source.acl_scope, list(source.license_keys),
                  source.license_status, derived_from=list(derived_from), producer=producer, notes=dict(notes or {}))
        self.entries[e.entry_id] = e
        self.order.append(e.entry_id)
        e.states.append({"state": "retrieved", "stage": "observer", "reason": reason})
        return e

    def add_frame(self, entry_id: str, source: Entry, locator: Dict[str, Any], notes: Dict[str, Any], reason: str) -> Entry:
        """An ORIGINAL picture of the source video (a frame the application cut at a known second): origin ``original``, never model-derived; ``notes["parent"]`` names the moment it belongs to."""
        e = Entry(entry_id, source.channel, source.backend, source.source_id, dict(locator), "video_frame", None, 0, ORIGINAL, source.acl_scope, list(source.license_keys), source.license_status, notes=dict(notes))
        self.entries[e.entry_id] = e
        self.order.append(e.entry_id)
        e.states.append({"state": "retrieved", "stage": "observer", "reason": reason})
        return e

    def add_query_asset(self, entry_id: str, kind: str, request_id: str, locator: Dict[str, Any], notes: Dict[str, Any], reason: str) -> Entry:
        """Something the USER supplied with the request (M5-B): an attached image, audio, video, or a frame of an attached video.  Channel ``query``, origin ``original`` (it is the requester's own material, not a
        corpus item and not a model's output), scoped to the request alone, no licence of its own."""
        e = Entry(entry_id, "query", "request", entry_id, dict(locator), f"query_{kind}", None, 0, ORIGINAL, f"request:{request_id}", [], "request_supplied", notes=dict(notes))
        self.entries[e.entry_id] = e
        self.order.append(e.entry_id)
        e.states.append({"state": "retrieved", "stage": "query_input", "reason": reason})
        return e

    def mark(self, entry_id: str, state: str, stage: str, reason: str, **extra: Any) -> None:
        if state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        e = self.entries[entry_id]
        e.states.append({"state": state, "stage": stage, "reason": reason, **extra})

    # ------------------------------------------------------------------ reading
    def delivered_to(self, stage: str) -> List[str]:
        return [i for i in self.order if any(s["state"] == "delivered" and s["stage"] == stage for s in self.entries[i].states)]

    def final_reader_ids(self) -> List[str]:
        return self.delivered_to("final_reader")

    def retract_stage_deliveries(self, stage: str, reason: str) -> List[str]:
        """Convert planned deliveries that were never sent into omissions.

        Packing records a delivery before the downstream call is made so that
        the prompt and manifest can be assembled together.  If dispatch is
        subsequently refused (for example by the final context guard), those
        provisional states must not survive as evidence that reached a model.
        The original form is retained as ``planned_form`` for a privacy-safe
        diagnostic, while the externally visible state is the actual outcome.
        """
        changed: List[str] = []
        for entry_id in self.order:
            entry = self.entries[entry_id]
            for state in entry.states:
                if state.get("state") == "delivered" and state.get("stage") == stage:
                    state["planned_form"] = state.get("form")
                    state["state"] = "omitted"
                    state["reason"] = reason
                    state.pop("form", None)
                    changed.append(entry_id)
        return changed

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": "omni.evidence_manifest/v1", "entries": [self.entries[i].to_dict() for i in self.order], "channels": self.channels,
                "counts": {s: sum(1 for e in self.entries.values() if e.has(s)) for s in STATES},
                "model_derived": [i for i in self.order if self.entries[i].origin == MODEL_DERIVED],
                "note": "states are recorded by the code that performed the step; a selected entry is not assumed delivered; a model_derived entry is a model's reading of its source, never the source's own words"}
