"""The isolated audio/video observer stage of the multi-channel workflow (M4.1): MiniCPM-o describes ONE clip of ONE retrieved lecture moment; nothing in ``src/lectures`` is modified.

Clip choice.  ``clip_mode="transcript_aware"`` (default) uses ``src.omni.clip_select``: the clip is cut around the caption window that matches the question, inside the approved media windows and outside the
reviewed exclusions.  ``clip_mode="moment_start"`` keeps the M4 behaviour (the frozen ``Pipeline._joint`` planning) for before/after comparisons.  In both modes the clip is assembled by the frozen
``avsync.assemble_clip_segments``, every assembled second is re-checked against the reviewed exclusions, and the request goes through the same ``MiniCPMoAVAdapter`` (per-message layout) and the same citation-time
resolution.  If no authorised clip contains the required segment the stage returns ``blocked`` BEFORE anything is sent and the caller falls back to transcript text (partial coverage).

Prompt.  The M4 smoke showed the observer restating the question it was given.  The default prompt (``prompt_mode="describe"``) does not contain the question: it asks what is HEARD and what is SEEN, line by
line, with the time tag of each.  Each line is parsed into ``heard`` / ``seen``; a ``heard`` line is compared with the captions of the same seconds (a lexical overlap, reported as ``caption_check``; it is NOT a
verification of speech, still less of pictures) and every line gets an echo diagnostic (how much of it is the question's wording).  ``prompt_mode="question"`` is the M4 prompt, for comparisons.

Ablation (experiments only, ``ablate="audio"|"video"``, env ``MMR_OMNI_OBSERVER_ABLATE``): after the clip is assembled and before it is sent, every second's audio is replaced by silence (or every picture by a flat grey
frame).  It is recorded on the result and on every derived manifest entry.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from src.omni import clip_select as cs

TIME_TAG = re.compile(r"\[t=(\d+):(\d{2})(?:-(\d+):(\d{2}))?\]")
OTHER_TAG = re.compile(r"\[[^\]]*\]")
NO_OBSERVATION = ("nothing relevant", "heard: nothing", "seen: nothing", "- nothing")

PROMPT_DESCRIBE = ("Describe this excerpt for a reader who cannot watch it. Write at most {n} short lines. Start each line with \"- Heard:\" (words that are spoken: quote or closely paraphrase them) or "
                   "\"- Seen:\" (visible text, labels, shapes, colours, arrows or objects) and end it with the time tag of that second, like [t=m:ss]. Report only what you actually hear and see in this "
                   "excerpt; do not explain, guess or answer any question. If you hear no speech write \"- Heard: nothing\"; if nothing is visible write \"- Seen: nothing\".")
PROMPT_QUESTION = ("List what is SAID and what is SHOWN in this lecture excerpt that bears on the question below. Write at most {n} short lines. Each line starts with \"- \" and ends with the time tag of the "
                   "second it comes from, like [t=m:ss]. Describe only what you actually hear and see in this excerpt; do not answer from outside knowledge. If nothing in the excerpt bears on the question, "
                   "write exactly: - nothing relevant\nQuestion: {q}")


@dataclass
class ObserverResult:
    status: str                                   # ok | unavailable | failed | timeout | blocked
    observations: List[Dict[str, Any]] = field(default_factory=list)        # {"text", "kind", "t0", "t1", "link", diagnostics...}
    clip: Optional[Dict[str, Any]] = None
    raw_text: Optional[str] = None
    error: Optional[Dict[str, Any]] = None
    model: Optional[str] = None
    latency_ms: float = 0.0
    delivered: Optional[Dict[str, Any]] = None    # the clip manifest: what the model actually received
    plan: Optional[Dict[str, Any]] = None         # the clip selection record (moment, anchor, actual start/end, reason)
    prompt_mode: Optional[str] = None
    ablation: Optional[str] = None
    frames: List[Dict[str, Any]] = field(default_factory=list)     # original keyframes of the clip chosen for the final reader: {"index", "t0", "t1", "t", "jpeg", "sha256", "width", "height"}; times are the clip steps' own
    frame_selection: Optional[Dict[str, Any]] = None
    question_result: Optional[Dict[str, Any]] = None  # M9: what a question-aware observation reported about the asked count/action (model-reported, unverified); None in descriptive mode
    model_calls: Optional[int] = None             # observer model requests actually made (None = unknown: counted as one); 0 = none was needed (frames-only video)


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def parse_observations(text: str, clip_t0: Optional[float], clip_t1: Optional[float], max_lines: int = 8, raw_text: Optional[str] = None) -> List[Dict[str, Any]]:
    """Observations are the model's list lines.  A line keeps the original-lecture time of its ``[t=m:ss]`` tag when it has a valid one inside the delivered clip; otherwise it is linked to the clip as a whole.
    ``Heard:`` / ``Seen:`` prefixes become ``kind``; other bracketed tags (a copied excerpt identifier) are dropped."""
    out = _parse(text, clip_t0, clip_t1, max_lines)
    if raw_text is not None and clip_t0 is not None and clip_t0 < RELATIVE_EQUALS_ABSOLUTE_S:
        # the frozen resolver rejects a tag as ambiguous when it reads both as lecture time and as time inside the clip; for a clip that starts at (about) 0 the two readings are the same second, so the tag is
        # not ambiguous in effect: take the raw tag
        raw = _parse(raw_text, clip_t0, clip_t1, max_lines)
        if len(raw) == len(out):
            for o, r in zip(out, raw):
                if o["link"] == "clip" and r["link"] == "time_tag":
                    o["t0"], o["t1"], o["link"] = r["t0"], r["t1"], "time_tag"
    return out


RELATIVE_EQUALS_ABSOLUTE_S = 1.5


def _parse(text: str, clip_t0: Optional[float], clip_t1: Optional[float], max_lines: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("-*•0123456789.) ").strip()
        low = line.lower()
        if not line or any(n in low for n in NO_OBSERVATION) and len(line) < 40:
            continue
        kind = "heard" if low.startswith("heard") else "seen" if low.startswith("seen") else None
        if kind:
            line = line.split(":", 1)[1].strip() if ":" in line else line
        tags = list(TIME_TAG.finditer(line))
        clean = re.sub(r"\s+", " ", OTHER_TAG.sub("", line)).strip(" -;,")
        if len(clean) < 6 or clean.lower() in ("nothing", "nothing."):
            continue
        t0 = t1 = None
        if tags:
            m = tags[0]
            t0 = int(m.group(1)) * 60 + int(m.group(2))
            t1 = int(m.group(3)) * 60 + int(m.group(4)) if m.group(3) is not None else t0
            if clip_t0 is not None and clip_t1 is not None and not (clip_t0 - 1 <= t0 and t1 <= clip_t1 + 1):
                t0 = t1 = None
        out.append({"text": clean, "kind": kind, "t0": t0 if t0 is not None else clip_t0, "t1": t1 if t1 is not None else clip_t1, "link": "time_tag" if t0 is not None else "clip"})
        if len(out) >= max_lines:
            break
    return out


def diagnose_observations(obs: List[Dict[str, Any]], caption_text: str, question: str) -> List[Dict[str, Any]]:
    """Per observation: ``caption_check`` for spoken lines (share of its content words found in the captions of the clip's seconds: consistent >= 0.5, weak otherwise, ``no_captions`` / ``not_applicable``), and
    ``question_overlap`` / ``echo_suspect`` (the line is mostly the question's own words and not the captions').  Lexical only: not verification, not evidence about pictures."""
    cap = set(cs.terms_of(caption_text))
    q = set(cs.terms_of(question))
    for o in obs:
        w = cs.terms_of(o["text"])
        qshare = round(sum(t in q for t in w) / len(w), 2) if (w and q) else 0.0
        cshare = round(sum(t in cap for t in w) / len(w), 2) if (w and cap) else None
        if o["kind"] == "seen":
            check = "not_applicable"
        elif not cap:
            check = "no_captions"
        elif o["kind"] is None:
            check = "consistent" if (cshare or 0) >= 0.5 else "weak"
        else:
            check = "consistent" if (cshare or 0) >= 0.5 else "weak"
        # echo is assessable only for spoken lines (the captions are the reference); a picture line that shares the question's topic words (arrow, box) is not an echo of anything
        o.update(caption_check=check, caption_overlap=cshare, question_overlap=qshare, echo_suspect=(bool(qshare >= 0.5 and (cshare is None or cshare < 0.3)) if o["kind"] != "seen" else None))
    return obs


def _ablate_clip(clip: Any, mode: str) -> None:
    """Replace the audio of every step by silence, or every picture by a flat grey frame, in the clip's temporary files (experiments only)."""
    if mode == "audio":
        import wave

        for s in clip.steps:
            with wave.open(s.audio_path, "rb") as r:
                params, n = r.getparams(), r.getnframes()
            with wave.open(s.audio_path, "wb") as w:
                w.setparams(params)
                w.writeframes(b"\x00" * (n * params.sampwidth * params.nchannels))
    elif mode == "video":
        import cv2
        import numpy as np

        for s in clip.steps:
            img = cv2.imread(s.frame_path)
            grey = np.full_like(img, 127)
            cv2.imwrite(s.frame_path, grey)
    else:
        raise ValueError(f"unknown ablation {mode!r}")


def own_the_times(obs: List[Dict[str, Any]], cues: List[Any], clip: Any) -> List[Dict[str, Any]]:
    """The model's ``[t=]`` tags are NOT used (M4.1: wrong or merely sequential in 4 of 7 clips; kept as ``model_tag`` for debugging).  A spoken line is placed where the captions say it was said; a picture line has no
    trustworthy time and is linked to the clip as a whole (the pictures themselves are delivered with their own timestamps instead).  ``cues`` are timed text of ANY source (lecture captions, an AV corpus's caption track or
    ASR shadows); with none, every line is linked to the clip as a whole."""
    for o in obs:
        o["model_tag"] = {"t0": o["t0"], "t1": o["t1"], "link": o["link"]}
        o["t0"], o["t1"], o["link"], o["time_source"] = clip.t0, clip.t1, "clip", "clip (the model's time tag is not used)"
        if o["kind"] == "heard" and cues:
            loc = cs.locate_in_captions(o["text"], cues, clip.t0, clip.t1)
            if loc:
                o["t0"], o["t1"], o["link"], o["time_source"] = loc["t0"], loc["t1"], "captions", "captions (application-owned)"
                o["cue_share"] = loc["share"]
    return obs


def select_frames(obs: List[Dict[str, Any]], clip: Any, plan: Any, question: str, max_keyframes: int) -> tuple:
    """Original keyframes of the clip for the final reader: from the seconds the question's SPOKEN topic was said (the located heard line sharing most question words), else the matching caption window, else spread
    over the clip.  At most ``max_keyframes``, in time order, each with the time of its clip step."""
    if max_keyframes <= 0:
        return [], {"reason": "keyframe delivery is off", "windows": []}
    q = set(cs.terms_of(question))
    scored = [(len(q & set(cs.terms_of(o["text"]))), o) for o in obs if o.get("kind") == "heard" and o.get("link") == "captions"]
    best = max([s for s, _ in scored] or [0])
    windows = [(o["t0"], o["t1"]) for s, o in scored if s == best and best > 0]
    reason = "seconds in which the question's spoken topic was said (captions)"
    if not windows and plan is not None and getattr(plan, "anchor", None):
        windows, reason = [(plan.anchor["t0"], plan.anchor["t1"])], "the caption window that matches the question"
    if not windows:
        reason = "evenly spread over the clip (no caption evidence of where the topic is)"
    mids = [(st.t0 + st.t1) / 2.0 for st in clip.steps]
    if len(windows) > 1:                                      # several equally relevant spoken lines: a share of the frames for each, so none is left without its own seconds
        per = max(1, max_keyframes // len(windows))
        pick = sorted({i for w in windows for i in cs.select_frame_indices(mids, [w], per)})[:max_keyframes]
    else:
        pick = cs.select_frame_indices(mids, windows, max_keyframes)
    frames = []
    import hashlib

    for i in pick:
        st = clip.steps[i]
        data = Path(st.frame_path).read_bytes()
        frames.append({"index": i, "t0": st.t0, "t1": st.t1, "t": round(mids[i], 3), "jpeg": data, "sha256": hashlib.sha256(data).hexdigest()})
    return frames, {"reason": reason, "windows": [list(w) for w in windows], "chosen_steps": [[f["t0"], f["t1"]] for f in frames], "clip_steps": len(clip.steps), "max_keyframes": max_keyframes}


class LectureObserver:
    def __init__(self, service_provider: Callable[[], Any], max_lines: int = 12, clip_mode: str = "transcript_aware", prompt_mode: str = "describe", ablate: Optional[str] = None, clip_params: Optional[Dict[str, Any]] = None, max_keyframes: int = 6):
        if clip_mode not in ("transcript_aware", "moment_start") or prompt_mode not in ("describe", "question") or ablate not in (None, "audio", "video"):
            raise ValueError("clip_mode in (transcript_aware, moment_start), prompt_mode in (describe, question), ablate in (None, audio, video)")
        self._service, self.max_lines, self.clip_mode, self.prompt_mode, self.ablate = service_provider, max_lines, clip_mode, prompt_mode, ablate
        self.clip_params, self.max_keyframes = dict(clip_params or {}), max_keyframes
        self._cue_cache: Dict[str, Any] = {}

    # -- transcript-aware planning ----------------------------------------------------------------
    def _cues(self, service: Any, lecture: str) -> Dict[str, Any]:
        if lecture not in self._cue_cache:
            f = Path(service.settings.root) / lecture / "captions.vtt"
            cues = cs.parse_vtt(f.read_text(errors="replace")) if f.exists() else []
            self._cue_cache[lecture] = {"cues": cues, "idf": cs.idf_table(cues) if cues else {}, "end": max([c.t1 for c in cues] or [0.0])}
        return self._cue_cache[lecture]

    def plan(self, candidate: Any, question: str) -> Optional[cs.ClipPlan]:
        service = self._service()
        moment = (candidate.extra or {}).get("moment")
        if service is None or not moment:
            return None
        lecture = moment["lecture_id"]
        c = self._cues(service, lecture)
        legacy, legacy_segs = None, None
        try:
            from src.lectures import av_select, mvp

            wins = service.av_windows.get(lecture)
            segs = av_select.plan_segments(moment["t0"], moment["t1"], av_select.anchors_of(moment), wins, service.exclusions.get(lecture, []), mvp.EXCLUSION_MARGIN_S, lead_s=mvp.AV_LEAD_S,
                                           max_total_s=mvp.AV_MAX_CLIP_S, min_total_s=mvp.MIN_CLIP_S, extend_s=mvp.AV_MAX_CLIP_S if wins else 0.0)
            legacy = [segs[0][0], segs[-1][1]] if segs else None
            legacy_segs = segs
        except Exception:
            legacy = None
        plan = cs.plan_clip(question, moment, c["cues"], service.av_windows.get(lecture), service.exclusions.get(lecture, []), idf=c["idf"], lecture_end=c["end"] or None, legacy_clip=legacy, **self.clip_params)
        if plan.no_anchor and legacy_segs:                          # nothing in the captions matches (the fact may be only on the screen): the frozen planner's clip for the retrieved moment, still inside approved media
            return cs.ClipPlan(True, plan.reason + "; fell back to the moment's own clip (frozen planner)", moment=plan.moment, segments=[(float(a), float(b)) for a, b in legacy_segs], params=plan.params,
                               legacy_clip=plan.legacy_clip, kind="moment_start_fallback", clipped_by=["frozen planner (approved windows, exclusions)"])
        return plan

    def preflight(self, candidate: Any, question: Optional[str] = None) -> Dict[str, Any]:
        """Can this moment yield an authorised clip that holds the question's words?  Local and model-free."""
        service = self._service()
        moment = (candidate.extra or {}).get("moment")
        if service is None or getattr(service, "av_transport", None) is None:
            return {"ok": False, "reason": "no native audio-video endpoint is configured"}
        if not moment or moment.get("standalone"):
            return {"ok": False, "reason": "not a timed lecture moment"}
        if self.clip_mode == "moment_start":
            return self._legacy_preflight(service, moment)
        plan = self.plan(candidate, question or "")
        if plan is None:
            return {"ok": False, "reason": "no clip plan could be made"}
        return {"ok": plan.ok, "reason": None if plan.ok else plan.reason, "segments": [list(s) for s in plan.segments], "plan": plan.to_dict()}

    @staticmethod
    def _legacy_preflight(service: Any, moment: Dict[str, Any]) -> Dict[str, Any]:
        from src.lectures import av_select, mvp

        lecture = moment["lecture_id"]
        wins = service.av_windows.get(lecture)
        anchors = av_select.anchors_of(moment)
        segs = av_select.plan_segments(moment["t0"], moment["t1"], anchors, wins, service.exclusions.get(lecture, []), mvp.EXCLUSION_MARGIN_S, lead_s=mvp.AV_LEAD_S, max_total_s=mvp.AV_MAX_CLIP_S,
                                       min_total_s=mvp.MIN_CLIP_S, extend_s=mvp.AV_MAX_CLIP_S if wins else 0.0)
        if segs is None:
            return {"ok": False, "reason": f"no excerpt of at least {mvp.MIN_CLIP_S:.0f} s of {moment['t0']:.0f}-{moment['t1']:.0f} s lies inside the approved windows and outside the reviewed exclusions"}
        planned = av_select.clip_consistency(moment["t0"], moment["t1"], anchors, segs)
        return {"ok": bool(planned["ok"]), "reason": None if planned["ok"] else planned["reason"], "segments": [list(x) for x in segs]}

    # -- the request -----------------------------------------------------------------------------
    def observe(self, candidate: Any, question: str, timeout_s: float) -> ObserverResult:
        import shutil
        import tempfile

        from src.lectures import avsync, mvp
        from src.lectures.http_service import CallLog, RecordingTransport

        t0 = time.perf_counter()
        service = self._service()
        if service is None or getattr(service, "av_transport", None) is None:
            return ObserverResult("unavailable", error={"code": "AV_NOT_CONFIGURED", "message": "no native audio-video endpoint is configured on the lecture service"})
        moment = (candidate.extra or {}).get("moment")
        if not moment:
            return ObserverResult("failed", error={"code": "NO_MOMENT", "message": "the candidate carries no assembled moment"})
        work = Path(tempfile.mkdtemp(prefix="obs_", dir=str(service.workdir_base)))
        ms = lambda: (time.perf_counter() - t0) * 1000.0
        try:
            log = CallLog()
            av = avsync.MiniCPMoAVAdapter(RecordingTransport(service.av_transport, log), simulated=False, real_endpoint=True, layout="per_message")
            prompt = (PROMPT_DESCRIBE.format(n=self.max_lines) if self.prompt_mode == "describe" else PROMPT_QUESTION.format(n=self.max_lines, q=question))
            if self.clip_mode == "moment_start":
                pipe = mvp.Pipeline(service.retriever, service.settings.root, None, service.principal, "REAL-OMNI (multichannel observer)", {}, av, workdir=work, policy="provisional")
                pipe.exclusions, pipe.av_windows, pipe.lecture_ids = service.exclusions, service.av_windows, [moment["lecture_id"]]
                try:
                    joint = pipe._joint(prompt, SimpleNamespace(evidence=[moment]), work / "av")
                except (mvp.ExcludedInterval, mvp.AVEvidenceMismatch) as exc:               # refused BEFORE anything was sent to a model
                    return ObserverResult("blocked", error={"code": type(exc).__name__, "message": str(exc)[:300]}, latency_ms=ms())
                except Exception as exc:
                    return ObserverResult("failed", error={"code": type(exc).__name__, "message": str(exc)[:300]}, latency_ms=ms())
                if joint is None:
                    return ObserverResult("unavailable", error={"code": "NO_CLIP", "message": "no video file for this moment"}, latency_ms=ms())
                clip = joint["clip"]
                obs = diagnose_observations(parse_observations(joint["text"], clip["t0"], clip["t1"], self.max_lines, raw_text=joint["raw_text"]), self._caption_text(service, moment["lecture_id"], clip["t0"], clip["t1"]), question)
                return ObserverResult("ok", obs, {"moment_id": clip["moment_id"], "t0": clip["t0"], "t1": clip["t1"], "segments": clip["segments"], "duration_s": clip["duration_s"], "dropped_steps": clip["dropped"],
                                                  "truncated": joint.get("truncated"), "rejected_citations": joint.get("rejected_citations")}, joint["raw_text"], None, "MiniCPM-o", ms(), joint.get("delivered"),
                                      plan={"mode": "moment_start", "legacy_clip": [clip["t0"], clip["t1"]]}, prompt_mode=self.prompt_mode)
            plan = self.plan(candidate, question)
            if plan is None or not plan.ok:
                return ObserverResult("blocked", error={"code": "NO_AUTHORISED_CLIP", "message": (plan.reason if plan else "no clip plan")[:300]}, latency_ms=ms(), plan=plan.to_dict() if plan else None)
            lecture = moment["lecture_id"]
            video = next((Path(service.settings.root) / a["asset_id"].split(":")[0] / "lecture.mp4" for u in moment["units"] for a in u.get("assets", []) if a.get("role") == "video"), None)
            if video is None or not video.exists():
                video = next(iter((Path(service.settings.root) / lecture).glob("*.mp4")), None)
            if video is None:
                return ObserverResult("unavailable", error={"code": "NO_CLIP", "message": "no video file for this moment"}, latency_ms=ms(), plan=plan.to_dict())
            try:
                clip = avsync.assemble_clip_segments(video, plan.segments, work / "clip", lecture, question_tokens=len(prompt.split()) * 2)
            except Exception as exc:
                return ObserverResult("failed", error={"code": type(exc).__name__, "message": str(exc)[:300]}, latency_ms=ms(), plan=plan.to_dict())
            for st in clip.steps:                                           # the media as actually cut: every second against the reviewed intervals
                hit = mvp.interval_exclusion(service.exclusions, lecture, st.t0, st.t1)
                if hit:
                    return ObserverResult("blocked", error={"code": "ExcludedInterval", "message": f"the assembled step {st.t0:.2f}-{st.t1:.2f} s overlaps a reviewed excluded interval ({hit}): not sent"}, latency_ms=ms(), plan=plan.to_dict())
            a0, a1 = (plan.anchor["t0"], plan.anchor["t1"]) if plan.anchor else (clip.t0, clip.t1)
            covered = sum(max(0.0, min(a1, st.t1) - max(a0, st.t0)) for st in clip.steps) / max(1e-6, a1 - a0)
            if covered < 0.5:
                return ObserverResult("blocked", error={"code": "ANCHOR_NOT_IN_CLIP", "message": f"only {covered:.0%} of the matching transcript window is inside the clip that could be assembled"}, latency_ms=ms(), plan=plan.to_dict())
            clip.citation_id = moment["moment_id"]
            if self.ablate:
                _ablate_clip(clip, self.ablate)
            r = av.answer(clip, prompt)
            text, rlog, rejected = avsync.resolve_av_citations(r.text, clip)
            obs = parse_observations(text, clip.t0, clip.t1, self.max_lines, raw_text=r.text)
            obs = self._own_the_times(obs, service, lecture, clip)
            obs = diagnose_observations(obs, self._caption_text(service, lecture, clip.t0, clip.t1), question)
            frames, fsel = self._select_frames(obs, clip, plan, question)
            d = plan.to_dict()
            d["actual_clip"] = [clip.t0, clip.t1]
            d["actual_segments"] = [list(x) for x in clip.segments]
            return ObserverResult("ok", obs, {"moment_id": moment["moment_id"], "t0": clip.t0, "t1": clip.t1, "segments": [list(x) for x in clip.segments], "duration_s": clip.duration(), "dropped_steps": clip.dropped_steps,
                                              "truncated": bool((r.detail or {}).get("truncated")), "rejected_citations": rejected}, r.text, None, "MiniCPM-o", ms(), (r.detail or {}).get("manifest") or clip.manifest(),
                                  plan=d, prompt_mode=self.prompt_mode, ablation=self.ablate, frames=frames, frame_selection=fsel)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _own_the_times(self, obs: List[Dict[str, Any]], service: Any, lecture: str, clip: Any) -> List[Dict[str, Any]]:
        return own_the_times(obs, self._cues(service, lecture)["cues"], clip)

    def _select_frames(self, obs: List[Dict[str, Any]], clip: Any, plan: Any, question: str) -> tuple:
        return select_frames(obs, clip, plan, question, self.max_keyframes)

    def _caption_text(self, service: Any, lecture: str, t0: float, t1: float) -> str:
        c = self._cues(service, lecture)
        return " ".join(x.text for x in c["cues"] if x.t1 > t0 and x.t0 < t1)
