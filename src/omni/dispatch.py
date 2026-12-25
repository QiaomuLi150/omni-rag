"""Which backend serves a request, and which of its inputs it uses (Federated MVP v0: ONE backend per request).

``decide`` is a pure function: it runs the existing ``plan_inputs`` first (typed 422/503 for an unknown answer mode, an audio file with a video and no offset, an audio-video answer that cannot be
joint), then a small explicit table.  Every field of the request is either used by the chosen backend or the request is rejected with a typed error naming it: nothing is dropped silently.

Decision table (first match wins)
    R0  ``channels`` given (M4)                                              -> multi-channel workflow (document channel of the live backend + lecture channel; src.omni.multichannel)
    R1  ``lectures`` given, or ``backend="lecture"``                         -> lecture backend (``/v1/lecture/ask`` pipeline)
    R2  ``backend="live"``, or any of corpus_scope / document_ids / filters / source_context / retrieval_only / request_options, or nothing that names a lecture -> live backend (``/v1/search`` controller)
    A request that names both a lecture target and a live-only field is rejected (CONFLICTING_TARGETS); the query text is never used to guess the backend.

Inputs a v0 backend uses (verified from source, see docs/sdd/omni/FEDERATED_MVP_V0.md)
    live     no attachment, or exactly one of image / audio / video (production_controller routes a single attachment by its kind; delivery of several to a reader is not verified)
    lecture  no attachment, or one image (``LectureService.ask`` takes text + image)
    Several attachments are rejected (UNSUPPORTED_INPUT_COMBINATION).  ``experimental_mixed=true`` forwards them to the live backend as a PROBE: the response says the delivery is unverified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.gateway.omni_inputs import KINDS, InputPlan, InputRejected, OmniCapabilities, plan_inputs

BACKENDS = ("live", "lecture")
MULTI = "multi"                                            # M4: the cross-backend workflow; it is not a backend of its own but a runner over both
ALL_BACKENDS = BACKENDS + (MULTI,)
CONFLICTING_TARGETS = "CONFLICTING_TARGETS"
UNSUPPORTED_OPTION = "UNSUPPORTED_OPTION"
BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"                 # raised by the API route when the chosen backend is not configured on the app
V0_ACCEPTS: Dict[str, Tuple[Tuple[str, ...], ...]] = {"live": ((), ("image",), ("audio",), ("video",)), "lecture": ((), ("image",)),
                                                      MULTI: ((), ("image",), ("audio",), ("video",), ("image", "audio"))}        # M5-B: text plus one visual attachment and/or one audio attachment (src.omni.query_plan)
# AV_JOINT is not validated (Gate E3) and the live MINICPM_AV route sends frames only, so v0 never plans a joint audio-video answer.
V0_CAPS = OmniCapabilities(av_joint_validated=False, minicpmo_available=False, clip_available=True)
PLANNER_NOTE = ("planned.mode comes from the lecture-corpus planner (src.gateway.omni_inputs.plan_inputs); what a backend actually did with each input is in the unified response's "
                "route and modalities, not in this field")


class OmniRejected(InputRejected):
    """A request v0 cannot serve as asked: a typed 4xx/5xx, never a silent drop.  ``extra`` is returned with the error."""

    def __init__(self, status: int, error_code: str, message: str, attached=(), unusable=(), modes_that_could=(), extra: Optional[Dict[str, Any]] = None):
        super().__init__(status, error_code, message, attached, unusable, modes_that_could)
        self.extra = dict(extra or {})

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update(self.extra)
        return d


@dataclass
class OmniQuery:
    query: str
    image: Optional[str] = None
    audio: Optional[str] = None
    video: Optional[str] = None
    corpus_scope: Optional[str] = None
    document_ids: Optional[List[str]] = None
    filters: Optional[Dict[str, Any]] = None
    source_context: Optional[Dict[str, Any]] = None
    retrieval_only: bool = False
    request_options: Dict[str, Any] = field(default_factory=dict)      # only the options the client set
    lectures: Optional[List[str]] = None
    channels: Optional[List[Dict[str, Any]]] = None        # M4: the explicitly authorised retrieval channels of one multi-channel request
    backend: str = "auto"
    answer_mode: str = "auto"
    allow_fallback: bool = False
    audio_offset_ms: Optional[int] = None
    experimental_mixed: bool = False
    read_attachments: Optional[bool] = None               # M5-D: read an attached video / sound natively as content (multi-channel requests only); None = automatic when a text question accompanies it
    audio_role: Optional[str] = None                      # M5-B: "sound" (default: similarity in the audio space) | "speech" (a spoken question, transcribed); multi-channel requests only
    source_id: Optional[str] = None                       # M14-E: catalogue-bound AV asset id; never a filesystem path
    segment_id: Optional[str] = None                     # M14-E: optional exact catalogue segment id

    def attached(self) -> List[str]:
        return [k for k in KINDS if (getattr(self, k) or "").strip()]

    def live_only_fields(self) -> List[str]:
        names = [n for n in ("corpus_scope", "document_ids", "filters", "source_context") if getattr(self, n)]
        if self.retrieval_only:
            names.append("retrieval_only")
        if self.request_options:
            names.append("request_options")
        return names

    def source_binding(self) -> Optional[Dict[str, str]]:
        if self.source_id is None and self.segment_id is None:
            return None
        return {k: v for k, v in (("source_id", self.source_id), ("segment_id", self.segment_id)) if v is not None}


@dataclass
class Decision:
    backend: str
    rule: str
    reason: str
    attached: List[str]
    input_handling: str                                    # none | single_verified | mixed_forwarded_unverified
    plan: InputPlan
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"backend": self.backend, "rule": self.rule, "reason": self.reason, "attached": self.attached, "input_handling": self.input_handling,
                "planned": self.plan.to_telemetry(), "planner": "src.gateway.omni_inputs.plan_inputs", "planner_note": PLANNER_NOTE,
                "v0_backend_accepts": [list(t) for t in V0_ACCEPTS[self.backend]], "notes": list(self.notes), "single_backend": self.backend != MULTI}


def _choose_backend(q: OmniQuery, attached: List[str]) -> Tuple[str, str, str]:
    if q.backend not in ("auto", *ALL_BACKENDS):
        raise OmniRejected(422, UNSUPPORTED_OPTION, f"backend must be one of auto, live, lecture, multi (got {q.backend!r})", attached, extra={"field": "backend"})
    bound = q.source_binding()
    if bound is not None and (q.channels is None or q.backend not in ("auto", MULTI)):
        raise OmniRejected(422, UNSUPPORTED_OPTION, "source_id/segment_id are supported only by the explicitly named multi-channel av route", attached,
                           extra={"fields": sorted(bound), "field": "channels"})
    if bound is not None and attached:
        raise OmniRejected(422, "SOURCE_BINDING_ATTACHMENT_CONFLICT", "a catalogue-bound source request cannot also attach requester media", attached, unusable=attached,
                           extra={"fields": sorted(bound)})
    if q.channels is not None or q.backend == MULTI:
        if q.channels is None or not q.channels:
            raise OmniRejected(422, UNSUPPORTED_OPTION, "the multi-channel workflow needs at least one explicitly named channel (channels=[...]); nothing is chosen from the query text", attached, extra={"field": "channels"})
        clash = q.live_only_fields() + (["lectures"] if q.lectures is not None else []) + (["backend=" + q.backend] if q.backend in BACKENDS else [])
        if clash:
            raise OmniRejected(422, CONFLICTING_TARGETS, "channels carry their own corpus scope and lectures; the request also names single-backend fields", attached, extra={"multi_target": "channels", "conflicting_fields": clash})
        if bound is not None:
            av = [c for c in q.channels if c.get("channel") == "av"]
            if len(q.channels) != 1 or len(av) != 1:
                raise OmniRejected(422, "SOURCE_BINDING_REQUIRES_ONE_AV", "a catalogue-bound source request needs exactly one explicitly named av channel and no other channel", attached,
                                   extra={"fields": sorted(bound), "av_channels": len(av), "channels": len(q.channels)})
        return MULTI, "R0", f"channels given: {', '.join(str(c.get('channel')) for c in q.channels)}"
    names_lecture = q.backend == "lecture" or (q.backend == "auto" and q.lectures is not None)
    live_fields = q.live_only_fields()
    if names_lecture:
        if live_fields:
            raise OmniRejected(422, CONFLICTING_TARGETS, "the request names the lecture backend and also fields only the live backend uses; one backend serves a request in v0", attached,
                               extra={"lecture_target": "lectures" if q.lectures is not None else "backend=lecture", "live_only_fields": live_fields})
        return "lecture", "R1", "lectures given" if q.lectures is not None else "backend=lecture"
    if q.backend == "live" and q.lectures is not None:
        raise OmniRejected(422, CONFLICTING_TARGETS, "backend=live and lectures cannot be combined", attached, extra={"live_target": "backend=live", "lecture_target": "lectures"})
    if q.backend == "live":
        return "live", "R2", "backend=live"
    return "live", "R2", ("live-only fields " + ", ".join(live_fields)) if live_fields else "default: nothing names a lecture"


def decide(q: OmniQuery, caps: OmniCapabilities = V0_CAPS) -> Decision:
    attached = q.attached()
    backend, rule, reason = _choose_backend(q, attached)
    if backend == MULTI:                                                                          # M5-B: its own query planner (typed 422 before anything runs); the legacy planner's modes do not apply
        from src.omni.query_plan import plan_query

        qp = plan_query(attached, q.audio_role)
        plan = InputPlan(attached, "MULTI_QUERY", qp.used)
    else:
        if q.audio_role is not None:
            raise OmniRejected(422, UNSUPPORTED_OPTION, "audio_role is used only by multi-channel requests (channels=[...])", attached, extra={"field": "audio_role"})
        if q.read_attachments is not None:
            raise OmniRejected(422, UNSUPPORTED_OPTION, "read_attachments is used only by multi-channel requests (channels=[...])", attached, extra={"field": "read_attachments"})
        plan = plan_inputs(attached, q.answer_mode, caps, q.allow_fallback, q.audio_offset_ms)    # typed 422/503 from the existing planner
    notes: List[str] = []

    if q.answer_mode != "auto":
        raise OmniRejected(422, UNSUPPORTED_OPTION, f"answer_mode {q.answer_mode!r} was planned (mode {plan.mode}) but no v0 backend can execute it; use auto", attached,
                           extra={"field": "answer_mode", "planned": plan.to_telemetry()})
    if q.allow_fallback:
        raise OmniRejected(422, UNSUPPORTED_OPTION, "allow_fallback only matters for answer_mode=av, which v0 cannot execute", attached, extra={"field": "allow_fallback"})
    if q.audio_offset_ms is not None:
        raise OmniRejected(422, UNSUPPORTED_OPTION, "no v0 backend aligns a separate audio file with a video, so audio_offset_ms would be ignored", attached, ["audio"] if "audio" in attached else [],
                           extra={"field": "audio_offset_ms"})

    accepted = {t for t in V0_ACCEPTS[backend]}
    handling = "none" if not attached else "single_verified"
    if tuple(attached) not in accepted:
        mixed = len(attached) > 1
        if mixed and backend == "live" and q.experimental_mixed:
            handling = "mixed_forwarded_unverified"
            notes.append("experimental_mixed: every attachment is passed to the live controller; whether each reaches a reader is NOT verified, read route/modalities in the response")
        else:
            ok_kinds = sorted({k for t in accepted for k in t})
            unusable = attached if mixed else [k for k in attached if k not in ok_kinds]
            raise OmniRejected(422, "UNSUPPORTED_INPUT_COMBINATION" if mixed else "INPUT_NOT_USABLE",
                               f"the v0 {backend} backend does not take {' + '.join(attached)}; it takes " + ("no attachment or one of " + ", ".join(ok_kinds) if ok_kinds else "no attachment") +
                               (" (send the inputs in separate requests" + ("; experimental_mixed=true probes the live backend with all of them)" if backend == "live" else ")") if mixed else ")"),
                               attached, unusable, extra={"backend": backend, "backend_accepts": [list(t) for t in V0_ACCEPTS[backend]]})
    elif q.experimental_mixed:
        notes.append("experimental_mixed had no effect: fewer than two attachments")
    return Decision(backend, rule, reason, attached, handling, plan, notes)
