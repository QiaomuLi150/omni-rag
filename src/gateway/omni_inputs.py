"""Which attached media a lecture-corpus request uses, and for which answer mode: nothing is silently dropped (SDD 6.1, 9.1).

``plan_inputs`` decides, before any retrieval or model call, how every attached kind (``image``, ``audio``, ``video``) is used and which
answer mode (T, TV, AV_JOINT, TF_FALLBACK) the request gets.  Either every attached kind appears in ``InputPlan.used`` or the request is
rejected with a typed error (422 ``UNSUPPORTED_INPUT_COMBINATION`` / ``INPUT_NOT_USABLE``, 503 ``AV_JOINT_UNAVAILABLE``) that names the
attached kinds, the one that cannot be used and the modes that could.  ``TF_FALLBACK`` (transcript + frames) is never reported as
``AV_JOINT`` (the audio and video processed together by MiniCPM-o); the plan says which one the caller got and why.

Legacy v0.4.9 routes do not call this module and keep accepting one modality; ``MMR_STRICT_MEDIA=1`` lets them opt into the same check
through :func:`check_strict_legacy`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

KINDS = ("image", "audio", "video")
MODES = ("T", "TV", "AV_JOINT", "TF_FALLBACK")
ANSWER_MODES = ("auto", "text", "visual", "av")           # the request's ``answer_mode`` (auto when absent)
MODE_FOR_ANSWER = {"text": ("T",), "visual": ("TV", "TF_FALLBACK"), "av": ("AV_JOINT", "TF_FALLBACK")}

UNSUPPORTED_INPUT_COMBINATION = "UNSUPPORTED_INPUT_COMBINATION"
INPUT_NOT_USABLE = "INPUT_NOT_USABLE"
AV_JOINT_UNAVAILABLE = "AV_JOINT_UNAVAILABLE"
AUDIO_NOT_PROCESSABLE = "AUDIO_NOT_PROCESSABLE"

# What each mode can do with each kind (the uses it records).
SUPPORT: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "T": {"audio": ("asr_text",)},
    "TV": {"image": ("image_query_vector", "visual_evidence"), "audio": ("asr_text",), "video": ("asr_text", "sampled_frames")},
    "TF_FALLBACK": {"image": ("image_query_vector", "visual_evidence"), "audio": ("asr_text",), "video": ("asr_text", "sampled_frames")},
    "AV_JOINT": {"image": ("image_query_vector", "frame_for_joint"), "audio": ("asr_text", "clip_audio"), "video": ("asr_text", "clip_audio_video")},
}


class InputRejected(ValueError):
    def __init__(self, status: int, error_code: str, message: str, attached: Sequence[str], unusable: Sequence[str] = (), modes_that_could: Sequence[str] = ()):
        super().__init__(message)
        self.status, self.error_code = status, error_code
        self.attached, self.unusable, self.modes_that_could = list(attached), list(unusable), list(modes_that_could)

    def to_dict(self) -> Dict[str, Any]:
        return {"error_code": self.error_code, "message": str(self), "attached": self.attached, "unusable": self.unusable, "modes_that_could": self.modes_that_could}


@dataclass(frozen=True)
class OmniCapabilities:
    av_joint_validated: bool = False          # Gate E3 passed
    minicpmo_available: bool = False          # the service is up and not saturated
    clip_available: bool = True               # the moment's clip can be cut


@dataclass
class InputPlan:
    attached: List[str]
    mode: str
    used: Dict[str, List[str]]
    fallback_reason: Optional[str] = None
    genuine_av: bool = False                  # True only for AV_JOINT

    def to_telemetry(self) -> Dict[str, Any]:
        return {"attached": self.attached, "used": self.used, "mode": self.mode, "fallback_reason": self.fallback_reason, "genuine_av": self.genuine_av}


def _could(kind: str) -> List[str]:
    return [m for m in MODES if kind in SUPPORT[m]]


def _modes_for_all(attached: Sequence[str]) -> List[str]:
    return [m for m in MODES if all(k in SUPPORT[m] for k in attached)]


def plan_inputs(attached: Sequence[str], answer_mode: Optional[str] = "auto", caps: OmniCapabilities = OmniCapabilities(), allow_fallback: bool = False,
                audio_offset_ms: Optional[int] = None) -> InputPlan:
    attached = [k for k in KINDS if k in set(attached)]
    answer_mode = answer_mode or "auto"
    if answer_mode not in ANSWER_MODES:
        raise InputRejected(422, INPUT_NOT_USABLE, f"unknown answer_mode {answer_mode!r}", attached)
    if "audio" in attached and "video" in attached and audio_offset_ms is None:
        raise InputRejected(422, UNSUPPORTED_INPUT_COMBINATION, "a separate audio file with a video needs audio_offset_ms (the video's own audio track is the audio otherwise)",
                            attached, unusable=["audio"], modes_that_could=_modes_for_all(["video"]))

    joint_ready = caps.av_joint_validated and caps.minicpmo_available and caps.clip_available
    fallback_reason: Optional[str] = None
    if answer_mode == "auto":
        wants_joint = any(k in attached for k in ("audio", "video"))
        if wants_joint and joint_ready:
            mode = "AV_JOINT"
        elif any(k in attached for k in ("image", "video")):
            mode = "TV"
        else:
            mode = "T"
        if wants_joint and not joint_ready and "video" in attached:
            mode, fallback_reason = "TF_FALLBACK", _why_not_joint(caps)
    elif answer_mode == "text":
        mode = "T"
    elif answer_mode == "visual":
        mode = "TV"
    else:                                         # "av"
        if joint_ready:
            mode = "AV_JOINT"
        elif allow_fallback:
            mode, fallback_reason = "TF_FALLBACK", _why_not_joint(caps)
        else:
            raise InputRejected(503, AV_JOINT_UNAVAILABLE, f"AV_JOINT is not available ({_why_not_joint(caps)}); set allow_fallback to accept a TF_FALLBACK answer",
                                attached, modes_that_could=["TF_FALLBACK"])

    unusable = [k for k in attached if k not in SUPPORT[mode]]
    if unusable:
        raise InputRejected(422, UNSUPPORTED_INPUT_COMBINATION if len(attached) > 1 else INPUT_NOT_USABLE,
                            f"answer_mode {answer_mode!r} (mode {mode}) cannot use the attached {', '.join(unusable)}", attached, unusable, _modes_for_all(attached))
    used = {k: list(SUPPORT[mode][k]) for k in attached}
    return InputPlan(attached, mode, used, fallback_reason, genuine_av=(mode == "AV_JOINT"))


def _why_not_joint(caps: OmniCapabilities) -> str:
    if not caps.av_joint_validated:
        return "AV_JOINT not validated (Gate E3)"
    if not caps.minicpmo_available:
        return "MiniCPM-o busy or offline"
    return "clip unavailable"


def check_asr(plan: InputPlan, asr_text: Optional[str], speech_expected: bool = True) -> None:
    """A speech clip whose ASR fails is a 422, not a silent text-only query."""
    if "audio" in plan.attached or "video" in plan.attached:
        if speech_expected and not (asr_text or "").strip():
            raise InputRejected(422, AUDIO_NOT_PROCESSABLE, "the attached speech could not be transcribed", plan.attached, unusable=[k for k in plan.attached if k in ("audio", "video")])


def check_strict_legacy(attached: Sequence[str], used: Sequence[str], strict: bool) -> None:
    """``MMR_STRICT_MEDIA=1`` on a v0.4.9 route: attached media the route does not use is rejected instead of ignored (off by default)."""
    if not strict:
        return
    ignored = [k for k in attached if k not in set(used)]
    if ignored:
        raise InputRejected(422, UNSUPPORTED_INPUT_COMBINATION, f"this route does not use the attached {', '.join(ignored)}", attached, ignored)


def all_combinations() -> List[Tuple[str, ...]]:
    return [c for r in range(0, 4) for c in itertools.combinations(KINDS, r)]
