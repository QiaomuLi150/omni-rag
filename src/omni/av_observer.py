"""The general audio/video observer (M5-A): reads ONE retrieved segment of ANY ingested asset, with no lecture concept involved.

Input is an ``AVChannel`` candidate; everything else is looked up in the corpus catalogue (the authority) by the candidate's segment id.  Three native combinations are supported and the combination decides
the mode, never the question text:

    video + audio   ``joint_av``     a clip of the asset around the segment is cut into one-second steps (frame + audio of the same second, ``src.lectures.avsync`` primitives, original asset time on every
                                    step) and sent to MiniCPM-o in the per-message layout; the reply is parsed into Heard/Seen lines.  The instruction is neutral ("recording"), it does not say "lecture".
    audio only      ``audio_only``   the segment's audio (16 kHz mono WAV) goes to MiniCPM-o's audio route; speech or non-speech sounds are described as Heard lines; there are no frames.
    video only      ``frames_only``  there is no sound to read and nothing a model must add: the original keyframes (with their own times) go straight to the final reader; NO observer model call is made
                                    (``model_calls == 0``, so the runner does not charge the reader budget for it).

Rules carried over from the lecture observer and applied unchanged (shared functions in ``src.omni.observer``):  the model's own time tags are recorded but never used;  a heard line is placed in time only by
timed text of the asset (a caption track or an ASR shadow, application-owned) and otherwise linked to the clip as a whole;  a picture line has no trustworthy time, the original keyframes carry theirs;
lexical caption/echo diagnostics are reported as diagnostics, not verification.

Access is decided again here, at the moment of use: ``effective_access(asset, principal, "model_processing")`` and the media store's checks (file present, inside the approved roots, hash equal to the
catalogue's).  An observation, a keyframe or a clip derived from an asset is refused when the asset is refused.  A refusal happens BEFORE anything is cut or sent.
"""

from __future__ import annotations

import base64
import re
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.omni import clip_select as cs
from src.omni import question_obs as qobs
from src.omni.av_channel import AVCorpus
from src.omni.av_contract import AVAccessError, AVAsset, AVSegment, effective_access
from src.omni.observer import (ObserverResult, PROMPT_DESCRIBE, diagnose_observations, own_the_times, parse_observations, select_frames, _ablate_clip)

PROMPT_AUDIO = ("Describe this audio excerpt for a reader who cannot listen to it. Write at most {n} short lines, each starting with \"- Heard:\". If you hear speech, quote or closely paraphrase the words; if you hear "
                "other sounds (machines, water, music, animals, traffic, voices without clear words), describe what they are and what they do. Report only what you actually hear; do not explain, guess or answer any "
                "question. If you hear nothing, write \"- Heard: nothing\".")
INSTRUCTION = ("You are given an excerpt of a recording as a sequence of one-second steps. Each step starts with a time tag, then the picture shown at that time, then the sound of the same second. "
               "Use both the pictures and the sound. Report only what the excerpt contains.")


class AVJointAdapter:
    """Builds the same per-step request as ``avsync.MiniCPMoAVAdapter`` (tag, image, audio per message) with a neutral instruction, checks it with the frozen ``verify_payload`` and posts it."""

    def __init__(self, transport: Any, real_endpoint: bool = False):
        self.transport, self.real_endpoint = transport, real_endpoint

    def answer(self, clip: Any, prompt: str) -> Any:
        from src.lectures import avsync

        msgs = []
        for k, s in enumerate(clip.steps):
            content = ([{"type": "text", "text": INSTRUCTION}] if k == 0 else []) + [
                {"type": "text", "text": f"[t={avsync.clock(s.t0)}]"}, {"type": "image_url", "image_url": {"url": avsync._data_uri(s.frame_path)}}, {"type": "audio_url", "audio_url": {"url": s.audio_path}}
            ] + ([{"type": "text", "text": prompt}] if k == len(clip.steps) - 1 else [])
            msgs.append({"role": "user", "content": content})
        payload = {"messages": msgs, "max_tokens": avsync.ANSWER_TOKENS, "temperature": 0.0}
        summary = avsync.verify_payload(payload, clip)
        absent = [Path(s.audio_path).name for s in clip.steps if not Path(s.audio_path).is_file()]
        if absent:                                      # the deployed server loads an ``audio_url`` only if the path exists on ITS filesystem and silently drops the part otherwise: never send a request whose audio cannot be there
            raise avsync.AVError(f"audio file(s) {absent[:3]} are not present where the request names them: the server would drop these parts without an error and the model would see pictures only")
        energy = audio_energy(clip)                      # M5-E: what the application itself measured in the audio it is sending (recorded; a model's report of 'nothing heard' is checked against it)
        t0 = time.time()
        body = self.transport.post(payload)
        choice = body["choices"][0]
        text = choice["message"]["content"]
        return avsync.AVResult(text=text, mode=avsync.AV_JOINT_NATIVE, simulated=not self.real_endpoint, validated_on_real_endpoint=self.real_endpoint, request=summary, latency_s=round(time.time() - t0, 4),
                               cited_times=avsync.cited_times(text), detail={"manifest": clip.manifest(), "finish_reason": choice.get("finish_reason"), "truncated": choice.get("finish_reason") == "length", "audio_energy": energy})


ENERGY_REL, ENERGY_ABS = 4.0, 0.05      # a second is "energetic" if its RMS is >= 4x the clip's median second, or >= 0.05 of full scale (about -26 dBFS); application-owned measurement, not a perception verdict


def audio_energy(clip: Any) -> Dict[str, Any]:
    """Per transmitted second: the sample rate, channels, sample count, RMS and peak of the WAV the model is sent (read back from the file that is named in the request).  This is how a silent-corruption
    of the audio (wrong rate, wrong channel count, a file of zeros) shows up in the record, and it is what a model's 'Heard: nothing' is compared with."""
    import numpy as np

    rows: List[Dict[str, Any]] = []
    for s in clip.steps:
        with wave.open(str(s.audio_path), "rb") as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768.0 if sw == 2 else np.zeros(0)
        rows.append({"t0": s.t0, "t1": s.t1, "sample_rate": sr, "channels": ch, "sample_width": sw, "samples": n, "rms": round(float(np.sqrt((x ** 2).mean())) if len(x) else 0.0, 5), "peak": round(float(np.abs(x).max()) if len(x) else 0.0, 5)})
    rms = sorted(r["rms"] for r in rows)
    med = rms[len(rms) // 2] if rms else 0.0
    energetic = [r["t0"] for r in rows if r["rms"] >= max(ENERGY_ABS, ENERGY_REL * med)]
    return {"per_step": rows, "median_rms": med, "energetic_steps": energetic, "rule": f"a second is energetic if rms >= max({ENERGY_ABS}, {ENERGY_REL} x the clip's median rms); a measurement of the transmitted samples, not a judgement of what the sound is"}


def _chunk_energy(chunk: Any, t0: float, t1: float, sr: int) -> Dict[str, Any]:
    """The same measurement for an audio-only request (the whole stretch is one 'step')."""
    import numpy as np

    x = np.asarray(chunk, dtype=np.float64)
    rms = round(float(np.sqrt((x ** 2).mean())) if len(x) else 0.0, 5)
    return {"per_step": [{"t0": t0, "t1": t1, "sample_rate": sr, "channels": 1, "sample_width": 2, "samples": int(len(x)), "rms": rms, "peak": round(float(np.abs(x).max()) if len(x) else 0.0, 5)}], "median_rms": rms,
            "energetic_steps": [t0] if rms >= ENERGY_ABS else [], "rule": f"the stretch is energetic if its rms >= {ENERGY_ABS}"}


def nothing_despite_energy(raw_text: Optional[str], energy: Optional[Dict[str, Any]]) -> List[float]:
    """The seconds (clip step starts) whose transmitted audio the application measured as energetic although EVERY 'Heard:' line of the model's reply says nothing.  A model's report of nothing is not silence; when the
    application's own measurement contradicts it the reader is told so.  Empty when the model reported any heard content, reported nothing at all, or no second was energetic."""
    lines = [ln for ln in (raw_text or "").splitlines() if re.search(r"heard:", ln, re.I)]
    if not lines or any(not re.search(r"heard:\s*nothing", ln, re.I) for ln in lines):
        return []
    return list((energy or {}).get("energetic_steps") or [])


class AVObserver:
    def __init__(self, corpora: Dict[str, AVCorpus], principal_provider: Callable[[], Any], av_transport: Any = None, audio_transport: Optional[Callable[[str, str], str]] = None,
                 max_lines: int = 8, max_keyframes: int = 6, clip_params: Optional[Dict[str, Any]] = None, ablate: Optional[str] = None, workdir_base: Optional[Path] = None,
                 lead_s: float = 2.0, trail_s: float = 2.0, max_clip_s: float = 36.0, real_endpoint: bool = False, observation_mode: str = "descriptive",
                 timestamped_audio_transport: Optional[Callable[..., Dict[str, Any]]] = None, timestamped_audio_windows: bool = False):
        if observation_mode not in qobs.MODES:
            raise ValueError(f"observation_mode in {qobs.MODES}")
        self.observation_mode = observation_mode                                 # M9: 'descriptive' (the original) | 'question_aware' (count/action questions put the question in the same single call; src.omni.question_obs)
        if ablate not in (None, "audio", "video"):
            raise ValueError("ablate in (None, audio, video)")
        self.corpora, self._principal, self.av_transport, self.audio_transport = dict(corpora), principal_provider, av_transport, audio_transport
        self.max_lines, self.max_keyframes, self.ablate = max_lines, max_keyframes, ablate
        self.clip_params = {"min_anchor_s": 1.0, **(clip_params or {})}          # generic recordings have short timed cues (a 1.6 s utterance or sound event); the lecture default (3 s) would refuse them as anchors
        self.workdir_base = Path(workdir_base) if workdir_base else None
        self.lead_s, self.trail_s, self.max_clip_s, self.real_endpoint = lead_s, trail_s, max_clip_s, real_endpoint
        self.timestamped_audio_transport = timestamped_audio_transport
        self.timestamped_audio_windows = bool(timestamped_audio_windows)         # opt-in experiment only; default path remains the original one-audio request

    def readiness(self) -> Dict[str, Any]:
        """Return model-free native-observer readiness for the configured corpus.

        This is deliberately a capability check, not a health probe.  It does
        not open media, call MiniCPM-o, or touch an index.  A corpus may contain
        more than one native form, so audio-only and joint AV transports are
        reported separately instead of treating one endpoint as a proxy for
        the other.
        """
        modes = set()
        for corpus in self.corpora.values():
            for asset in corpus.catalogue.assets.values():
                if asset.has_audio and asset.has_video:
                    modes.add("joint_av")
                elif asset.has_audio:
                    modes.add("audio_only")
                elif asset.has_video:
                    modes.add("frames_only")
        configured = {
            "joint_av": self.av_transport is not None,
            "audio_only": self.audio_transport is not None and (not self.timestamped_audio_windows or self.timestamped_audio_transport is not None),
            "frames_only": True,
        }
        missing = [
            {"mode": mode, "code": "AUDIO_NOT_CONFIGURED" if mode == "audio_only" else "AV_NOT_CONFIGURED",
             "reason": "no native audio endpoint is configured" if mode == "audio_only" else "no native audio-video endpoint is configured"}
            for mode in sorted(modes)
            if not configured[mode]
        ]
        return {
            "ready": not missing,
            "required_modes": sorted(modes),
            "configured": {mode: bool(configured[mode]) for mode in ("audio_only", "joint_av", "frames_only")},
            "missing": missing,
            "real_endpoint": bool(self.real_endpoint),
        }

    # -- resolution ---------------------------------------------------------------------------------
    def _resolve(self, candidate: Any) -> Tuple[AVCorpus, AVSegment, AVAsset]:
        ex = candidate.extra or {}
        corp = self.corpora.get(ex.get("corpus"))
        if corp is None or not ex.get("segment_id"):
            raise AVAccessError("AV_SEGMENT_UNKNOWN", "the candidate does not name a configured AV corpus and segment", 404)
        seg = corp.catalogue.get_segment(ex["segment_id"])
        return corp, seg, corp.catalogue.asset_of(seg)

    @staticmethod
    def mode_of(seg: AVSegment) -> str:
        return "joint_av" if (seg.has_video and seg.has_audio) else "audio_only" if seg.has_audio else "frames_only"

    @staticmethod
    def _cues(asset: AVAsset) -> Tuple[List[cs.Cue], str]:
        timed = [s for s in asset.shadows if s.t0 is not None and s.kind in ("caption_track", "asr_transcript")]
        kinds = {s.kind for s in timed}
        label = "captions (application-owned)" if kinds == {"caption_track"} else "captions (ASR shadow, application-owned)" if kinds == {"asr_transcript"} else "captions (mixed sources, application-owned)"
        return [cs.Cue(s.t0, s.t1, s.text) for s in sorted(timed, key=lambda s: (s.t0, s.t1))], label

    ADJACENT_S = 1.0                                   # a further retrieved window of the same asset is read with the primary one only if it overlaps it or lies within this many seconds of it

    def _union(self, seg: AVSegment, asset: AVAsset, windows: Optional[List[Dict[str, Any]]]) -> Tuple[float, float, Dict[str, Any]]:
        """M5-C: the retrieved window plus, bounded, the other retrieved windows of THE SAME asset that the request's lists ranked high (``av_channel.SIBLING_RANK``) and that touch or overlap it.  Why: the
        window that holds an event can rank below a neighbour that merely overlaps it (M5-B S3), and the asset-level duplicate collapse hid it.  At most ``av_channel.MAX_WINDOWS`` windows, never beyond
        ``max_clip_s`` including the lead/trail, times from the catalogue.  Returns (t0, t1, the record of which windows were read and which were not and why)."""
        from src.omni.av_channel import MAX_WINDOWS

        lo, hi = seg.t0, seg.t1
        read = [{"segment_id": seg.segment_id, "t0": seg.t0, "t1": seg.t1, "why": "the retrieved window"}]
        pool = sorted([w for w in (windows or []) if w.get("segment_id") != seg.segment_id], key=lambda w: (w.get("best_list_rank", 99), w["t0"]))
        grew = True
        while grew and len(read) < MAX_WINDOWS:
            grew = False
            for w in list(pool):
                if len(read) >= MAX_WINDOWS:
                    break
                if w["t0"] <= hi + self.ADJACENT_S and w["t1"] >= lo - self.ADJACENT_S:
                    nlo, nhi = min(lo, w["t0"]), max(hi, w["t1"])
                    if (min(asset.duration_s, nhi + self.trail_s) - max(0.0, nlo - self.lead_s)) <= self.max_clip_s:
                        lo, hi, grew = nlo, nhi, True
                        read.append({"segment_id": w["segment_id"], "t0": w["t0"], "t1": w["t1"], "why": f"also ranked {w.get('best_list_rank')} in one of the request's lists and touches the retrieved window"})
                        pool.remove(w)
        return lo, hi, {"read": read, "not_read": [{"segment_id": w["segment_id"], "t0": w["t0"], "t1": w["t1"], "why": "ranked high in a list but not adjacent to the read span, or the clip bound (max_clip_s) or the window bound was reached"} for w in pool]}

    def plan(self, seg: AVSegment, asset: AVAsset, question: str, windows: Optional[List[Dict[str, Any]]] = None, exact_source: bool = False) -> Dict[str, Any]:
        """The clip to cut: a transcript-anchored window when timed text matches the question (``clip_select.plan_clip``, no approved-window or exclusion lists: there are none for a generic asset), else the
        segment itself with a little lead/trail.  Always inside the asset and at most ``max_clip_s``."""
        if exact_source:
            if seg.t1 - seg.t0 < 0.5:
                return {"ok": False, "reason": "the source-bound segment is shorter than half a second", "kind": "segment_window"}
            return {"ok": True, "kind": "source_bound_segment", "segments": [(round(seg.t0, 3), round(seg.t1, 3))],
                    "plan": {"kind": "source_bound_segment", "reason": "the requester bound this exact catalogue segment; no question-aware relocation, lead/trail or sibling expansion was applied",
                             "moment": {"moment_id": seg.segment_id, "lecture_id": asset.asset_id, "t0": seg.t0, "t1": seg.t1},
                             "segments": [[round(seg.t0, 3), round(seg.t1, 3)]], "windows": {"read": [{"segment_id": seg.segment_id, "t0": seg.t0, "t1": seg.t1, "why": "the exact source-bound segment"}], "not_read": []}}, "plan_obj": None}
        cues, _ = self._cues(asset)
        moment = {"moment_id": seg.segment_id, "lecture_id": asset.asset_id, "t0": seg.t0, "t1": seg.t1}
        if cues:
            plan = cs.plan_clip(question, moment, cues, None, [], idf=cs.idf_table(cues), lecture_end=asset.duration_s, legacy_clip=[seg.t0, seg.t1], **{**self.clip_params, "max_total_s": self.max_clip_s})
            if plan.ok:
                return {"ok": True, "kind": "transcript_anchor", "segments": [tuple(map(float, s)) for s in plan.segments], "plan": plan.to_dict(), "plan_obj": plan}
        ulo, uhi, wrec = self._union(seg, asset, windows)
        t0, t1 = max(0.0, ulo - self.lead_s), min(asset.duration_s, uhi + self.trail_s)
        if t1 - t0 > self.max_clip_s:
            t1 = t0 + self.max_clip_s
        if t1 - t0 < 0.5:
            return {"ok": False, "reason": "the segment is shorter than half a second", "kind": "segment_window"}
        return {"ok": True, "kind": "segment_window", "segments": [(round(t0, 3), round(t1, 3))], "plan": {"kind": "segment_window", "reason": "no timed text of the asset matches the question: the retrieved window (and, bounded, its adjacent high-ranked windows) with lead/trail",
                                                                                                       "moment": moment, "segments": [[round(t0, 3), round(t1, 3)]], "windows": wrec}, "plan_obj": None}

    # -- preflight: local and model-free ---------------------------------------------------------
    def preflight(self, candidate: Any, question: Optional[str] = None) -> Dict[str, Any]:
        try:
            corp, seg, asset = self._resolve(candidate)
            effective_access(asset, self._principal(), "model_processing")
            corp.media.verify(asset, self._principal(), "model_processing")
        except AVAccessError as exc:
            return {"ok": False, "reason": exc.message, "code": exc.code}
        mode = self.mode_of(seg)
        if mode == "joint_av" and self.av_transport is None:
            return {"ok": False, "reason": "no native audio-video endpoint is configured", "code": "AV_NOT_CONFIGURED", "mode": mode}
        if mode == "audio_only" and self.audio_transport is None:
            return {"ok": False, "reason": "no native audio endpoint is configured", "code": "AUDIO_NOT_CONFIGURED", "mode": mode}
        p = self.plan(seg, asset, question or "", (candidate.extra or {}).get("windows"), bool((candidate.extra or {}).get("source_bound")))
        if not p["ok"]:
            return {"ok": False, "reason": p["reason"], "code": "NO_CLIP", "mode": mode}
        return {"ok": True, "reason": None, "mode": mode, "segments": [list(s) for s in p["segments"]], "plan": p["plan"]}

    # -- the observation --------------------------------------------------------------------------
    def observe(self, candidate: Any, question: str, timeout_s: float) -> ObserverResult:
        from src.lectures import avsync

        t_start = time.perf_counter()
        ms = lambda: (time.perf_counter() - t_start) * 1000.0
        try:
            corp, seg, asset = self._resolve(candidate)
            path = corp.media.verify(asset, self._principal(), "model_processing")           # access, presence, roots, hash: refused before anything is cut
        except AVAccessError as exc:
            return ObserverResult("blocked", error={"code": exc.code, "message": exc.message}, latency_ms=ms())
        mode = self.mode_of(seg)
        p = self.plan(seg, asset, question, (candidate.extra or {}).get("windows"), bool((candidate.extra or {}).get("source_bound")))
        if not p["ok"]:
            return ObserverResult("blocked", error={"code": "NO_CLIP", "message": p["reason"]}, latency_ms=ms(), plan=p.get("plan"))
        if mode == "joint_av" and self.av_transport is None:
            return ObserverResult("unavailable", error={"code": "AV_NOT_CONFIGURED", "message": "no native audio-video endpoint is configured"}, latency_ms=ms(), plan=p["plan"])
        if mode == "audio_only" and self.audio_transport is None:
            return ObserverResult("unavailable", error={"code": "AUDIO_NOT_CONFIGURED", "message": "no native audio endpoint is configured"}, latency_ms=ms(), plan=p["plan"])
        cues, cue_label = self._cues(asset)
        work = Path(tempfile.mkdtemp(prefix="avobs_", dir=str(self.workdir_base) if self.workdir_base else None))
        try:
            segs = p["segments"]
            if mode == "audio_only":
                return self._audio_only(seg, asset, path, segs, question, cues, cue_label, p, work, ms)
            if mode == "frames_only":
                return self._frames_only(seg, asset, path, segs, question, p, work, ms)
            prompt = PROMPT_DESCRIBE.format(n=self.max_lines)
            clip = avsync.assemble_clip_segments(path, segs, work / "clip", asset.asset_id, question_tokens=len(prompt.split()) * 2)
            clip.citation_id = seg.segment_id
            if self.ablate:
                _ablate_clip(clip, self.ablate)
            r = AVJointAdapter(self.av_transport, self.real_endpoint).answer(clip, prompt)
            text, _rlog, rejected = avsync.resolve_av_citations(r.text, clip)
            obs = self._timed(parse_observations(text, clip.t0, clip.t1, self.max_lines, raw_text=r.text), cues, cue_label, clip, question)
            frames, fsel = select_frames(obs, clip, p["plan_obj"], question, self.max_keyframes)
            d = dict(p["plan"])
            d["actual_clip"], d["actual_segments"] = [clip.t0, clip.t1], [list(x) for x in clip.segments]
            delivered = dict((r.detail or {}).get("manifest") or clip.manifest())
            delivered["media"] = path.name
            return ObserverResult("ok", obs, {"moment_id": seg.segment_id, "asset_id": asset.asset_id, "mode": mode, "t0": clip.t0, "t1": clip.t1, "segments": [list(x) for x in clip.segments], "duration_s": clip.duration(),
                                              "dropped_steps": clip.dropped_steps, "truncated": bool((r.detail or {}).get("truncated")), "rejected_citations": rejected, "source_sha256": asset.sha256,
                                              "heard_nothing_lines": heard_nothing_lines(r.text), "audio_energy": (r.detail or {}).get("audio_energy"),
                                              "nothing_despite_measured_sound": nothing_despite_energy(r.text, (r.detail or {}).get("audio_energy"))},
                                  r.text, None, "MiniCPM-o", ms(), delivered, plan=d, prompt_mode="describe", ablation=self.ablate, frames=frames, frame_selection=fsel, model_calls=1)
        except AVAccessError as exc:
            return ObserverResult("blocked", error={"code": exc.code, "message": exc.message}, latency_ms=ms(), plan=p["plan"])
        except Exception as exc:
            return ObserverResult("failed", error={"code": type(exc).__name__, "message": str(exc)[:300]}, latency_ms=ms(), plan=p["plan"])
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # -- the user's OWN attachment (M5-D) -------------------------------------------------------------
    def query_segments(self, duration_s: float, max_total_s: float = 24.0, windows: int = 3, window_s: float = 8.0) -> List[Tuple[float, float]]:
        """The bounded part of a user-supplied recording that is read: the whole of it if it fits ``max_total_s``, else ``windows`` stretches of ``window_s`` seconds evenly spread over it (never a blind prefix
        presented as the whole).  The application's own times; recorded in the clip."""
        if duration_s <= max_total_s:
            return [(0.0, round(duration_s, 3))]
        step = (duration_s - window_s) / max(1, windows - 1)
        return [(round(i * step, 3), round(i * step + window_s, 3)) for i in range(windows)]

    def observe_file(self, path: str, kind: str, question: str, timeout_s: float, label: str, max_total_s: float = 24.0) -> ObserverResult:
        """Read a recording the REQUESTER supplied with the request (not a corpus asset): ``kind`` 'video' (joint audio+video when it has a sound track, else original keyframes only and NO model call) or 'audio'.
        Same rules as for corpus segments: the model's own time tags are recorded but never used, no timed text exists for the user's file so nothing is placed in time by captions, the clip is bounded, and the
        result says exactly which stretches were read.  ``label`` is the manifest id of the query asset (used as the citation id of the clip).  Access: the file was validated by the request-media layer."""
        from types import SimpleNamespace

        from src.lectures import avsync

        t_start = time.perf_counter()
        ms = lambda: (time.perf_counter() - t_start) * 1000.0
        p = Path(path)
        try:
            if kind == "video":
                import cv2

                cap = cv2.VideoCapture(str(p))
                n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                cap.release()
                dur = n / fps if n > 0 and fps > 0 else 0.0
                has_audio = _has_audio_stream(p)
            else:
                audio = avsync.decode_audio_cached(p)
                dur, has_audio = len(audio) / avsync.SR, True
            if dur < 0.5:
                return ObserverResult("blocked", error={"code": "NO_CLIP", "message": "the attachment is shorter than half a second"}, latency_ms=ms())
            segs = self.query_segments(dur, max_total_s)
            plan = {"kind": "query_attachment", "reason": "the user's attachment, whole if it fits the bound, else evenly spread stretches", "segments": [list(x) for x in segs], "duration_s": round(dur, 3), "bound_s": max_total_s}
            work = Path(tempfile.mkdtemp(prefix="avq_", dir=str(self.workdir_base) if self.workdir_base else None))
            try:
                if kind == "audio":
                    if self.audio_transport is None:
                        return ObserverResult("unavailable", error={"code": "AUDIO_NOT_CONFIGURED", "message": "no native audio endpoint is configured"}, latency_ms=ms(), plan=plan)
                    import numpy as np

                    chunk = np.concatenate([audio[int(a * avsync.SR):int(b * avsync.SR)] for a, b in segs])
                    wav = work / "q.wav"
                    avsync.write_wav(wav, chunk)
                    built = qobs.build_prompt(self.observation_mode, question, self.max_lines, PROMPT_AUDIO.format(n=self.max_lines))
                    raw = self.audio_transport(built["prompt"], base64.b64encode(wav.read_bytes()).decode("ascii"))
                    obs = self._timed(parse_observations(raw, segs[0][0], segs[-1][1], self.max_lines, raw_text=raw), [], "no timed text (the user's attachment has none)", _AudioClip(label, segs[0][0], segs[-1][1]), question)
                    return ObserverResult("ok", obs, {"moment_id": label, "asset_id": label, "mode": "audio_only", "t0": segs[0][0], "t1": segs[-1][1], "segments": [list(x) for x in segs], "duration_s": round(sum(b - a for a, b in segs), 3),
                                                      "dropped_steps": [], "truncated": False, "rejected_citations": [], "source_sha256": None, "heard_nothing_lines": heard_nothing_lines(raw),
                                                      "audio_energy": (en := _chunk_energy(chunk, segs[0][0], segs[-1][1], avsync.SR)), "nothing_despite_measured_sound": nothing_despite_energy(raw, en)}, raw, None, "MiniCPM-o (audio)", ms(),
                                          {"mode": "audio_only", "segments": [list(x) for x in segs], "samples": int(len(chunk))}, plan=plan, prompt_mode=built["prompt_mode"], model_calls=1,
                                          question_result=(qobs.parse_result(raw, built["request_type"]) if self.observation_mode == "question_aware" else None))
                if not has_audio:
                    pseudo = SimpleNamespace(segment_id=label)
                    r = self._frames_only(pseudo, SimpleNamespace(asset_id=label, sha256=None), p, segs, question, {"plan": plan, "plan_obj": None}, work, ms)
                    r.clip["heard_nothing_lines"] = 0
                    return r
                if self.av_transport is None:
                    return ObserverResult("unavailable", error={"code": "AV_NOT_CONFIGURED", "message": "no native audio-video endpoint is configured"}, latency_ms=ms(), plan=plan)
                prompt = PROMPT_DESCRIBE.format(n=self.max_lines)
                clip = avsync.assemble_clip_segments(p, segs, work / "clip", label, question_tokens=len(prompt.split()) * 2)
                clip.citation_id = label
                r = AVJointAdapter(self.av_transport, self.real_endpoint).answer(clip, prompt)
                text, _rlog, rejected = avsync.resolve_av_citations(r.text, clip)
                obs = self._timed(parse_observations(text, clip.t0, clip.t1, self.max_lines, raw_text=r.text), [], "no timed text (the user's attachment has none)", clip, question)
                return ObserverResult("ok", obs, {"moment_id": label, "asset_id": label, "mode": "joint_av", "t0": clip.t0, "t1": clip.t1, "segments": [list(x) for x in clip.segments], "duration_s": clip.duration(), "dropped_steps": clip.dropped_steps,
                                                  "truncated": bool((r.detail or {}).get("truncated")), "rejected_citations": rejected, "source_sha256": None, "heard_nothing_lines": heard_nothing_lines(r.text),
                                                  "audio_energy": (r.detail or {}).get("audio_energy"), "nothing_despite_measured_sound": nothing_despite_energy(r.text, (r.detail or {}).get("audio_energy"))}, r.text, None, "MiniCPM-o", ms(),
                                      dict((r.detail or {}).get("manifest") or clip.manifest()), plan=plan, prompt_mode="describe", model_calls=1)
            finally:
                shutil.rmtree(work, ignore_errors=True)
        except AVAccessError as exc:
            return ObserverResult("blocked", error={"code": exc.code, "message": exc.message}, latency_ms=ms())
        except Exception as exc:
            return ObserverResult("failed", error={"code": type(exc).__name__, "message": str(exc)[:300]}, latency_ms=ms())

    def _timed(self, obs: List[Dict[str, Any]], cues: List[cs.Cue], cue_label: str, clip: Any, question: str) -> List[Dict[str, Any]]:
        obs = own_the_times(obs, cues, clip)
        for o in obs:
            if o.get("link") == "captions":
                o["time_source"] = cue_label
        return diagnose_observations(obs, " ".join(c.text for c in cues if c.t1 > clip.t0 and c.t0 < clip.t1), question)

    def _audio_only(self, seg: AVSegment, asset: AVAsset, path: Path, segs: List[Tuple[float, float]], question: str, cues: List[cs.Cue], cue_label: str, p: Dict[str, Any], work: Path, ms: Callable[[], float]) -> ObserverResult:
        from src.lectures import avsync

        audio = avsync.decode_audio_cached(path)
        a, b = segs[0][0], segs[-1][1]
        chunk = audio[int(a * avsync.SR):int(b * avsync.SR)]
        if len(chunk) < avsync.SR * 0.2:
            return ObserverResult("blocked", error={"code": "NO_AUDIO", "message": f"no audio in {a:.2f}-{b:.2f} s"}, latency_ms=ms(), plan=p["plan"])
        wav = work / "clip.wav"
        avsync.write_wav(wav, chunk)
        if self.ablate == "audio":
            chunk = chunk * 0.0
            avsync.write_wav(wav, chunk)
        b64 = base64.b64encode(wav.read_bytes()).decode("ascii")
        built = qobs.build_prompt(self.observation_mode, question, self.max_lines, PROMPT_AUDIO.format(n=self.max_lines))
        prompt = built["prompt"]
        timestamped_result: Optional[Dict[str, Any]] = None
        window_parts: List[Dict[str, Any]] = []
        if self.timestamped_audio_windows and qobs.task_type(question) != "temporal":
            return ObserverResult("blocked", error={"code": "TIMESTAMPED_AUDIO_REQUIRES_TEMPORAL", "message": "the opt-in timestamped audio observer is limited to temporal QA"}, latency_ms=ms(), plan=p["plan"])
        if self.timestamped_audio_windows:
            if self.timestamped_audio_transport is None:
                return ObserverResult("unavailable", error={"code": "TIMESTAMPED_AUDIO_TRANSPORT_UNAVAILABLE", "message": "the opt-in timestamped audio transport is not configured"}, latency_ms=ms(), plan=p["plan"])
            from src.omni.timestamped_audio import partition_wav

            window_parts = [part.to_dict() for part in partition_wav(
                wav, work / "timestamped_windows", source_asset_id=asset.asset_id, source_sha256=asset.sha256,
                source_authorized=True, max_windows=4,
            )]
            prompt = (
                prompt
                + f"\n\nTimestamped-window observation format: write at most {self.max_lines} lines total. "
                  "For each sound description, append exactly one tag like [window=1], using the supplied window index. "
                  "The window interval itself is measured by the application; your assignment of a sound to that window "
                  "is a model perception and is not independently verified. Do not invent finer timestamps. Keep the "
                  "existing explicit temporal answer line and answer contract unchanged."
            )
            timestamped_result = self.timestamped_audio_transport(prompt, window_parts, max_new_tokens=220, temperature=0.0)
            raw = str(timestamped_result.get("text") or "")
        else:
            raw = self.audio_transport(prompt, b64)
        clip = _AudioClip(asset.asset_id, a, b)
        if window_parts:
            obs = _parse_timestamped_window_observations(raw, window_parts, a, b, self.max_lines)
            obs = diagnose_observations(obs, " ".join(c.text for c in cues if c.t1 > a and c.t0 < b), question)
        else:
            obs = self._timed(parse_observations(raw, a, b, self.max_lines, raw_text=raw), cues, cue_label, clip, question)
        import hashlib

        delivered = {"asset": Path(path).name, "mode": "audio_only", "t0": a, "t1": b, "duration_s": round(b - a, 3), "sample_rate": avsync.SR, "samples": int(len(chunk)), "sha256": hashlib.sha256(wav.read_bytes()).hexdigest()}
        if window_parts:
            delivered["timestamped_windows"] = window_parts
            delivered["audio_parts_submitted"] = len(window_parts)
        provider_metrics = ({"latency_ms": (timestamped_result.get("usage") or {}).get("latency_ms"), "model": timestamped_result.get("model"),
                             "finish_reason": timestamped_result.get("finish_reason"), "request_sha256": timestamped_result.get("request_sha256")}
                            if timestamped_result else None)
        return ObserverResult("ok", obs, {"moment_id": seg.segment_id, "asset_id": asset.asset_id, "mode": "audio_only", "t0": a, "t1": b, "segments": [[a, b]], "duration_s": round(b - a, 3), "dropped_steps": [], "truncated": False,
                                          "rejected_citations": [], "source_sha256": asset.sha256, "heard_nothing_lines": heard_nothing_lines(raw), "audio_energy": (en := _chunk_energy(chunk, a, b, avsync.SR)),
                                          "nothing_despite_measured_sound": nothing_despite_energy(raw, en),
                                          "timestamped_audio_windows": bool(window_parts),
                                          "timestamped_observation_count": sum(o.get("link") == "timestamped_input_window" for o in obs),
                                          "timestamped_provider": provider_metrics},
                              raw, None, "MiniCPM-o (audio timestamped windows)" if window_parts else "MiniCPM-o (audio)", ms(), delivered, plan=p["plan"], prompt_mode=built["prompt_mode"], ablation=self.ablate, model_calls=1,
                              question_result=(qobs.parse_result(raw, built["request_type"]) if self.observation_mode == "question_aware" else None))

    def _frames_only(self, seg: AVSegment, asset: AVAsset, path: Path, segs: List[Tuple[float, float]], question: str, p: Dict[str, Any], work: Path, ms: Callable[[], float]) -> ObserverResult:
        """No audio stream: one frame per second of the clip (original pixels, the application's own times) go to the final reader; no model reads them here."""
        import cv2

        from src.lectures.avsync import AVClip, AVStep

        cap = cv2.VideoCapture(str(path))
        steps: List[Any] = []
        try:
            for (a, b) in segs:
                t = a
                while t < b - 1e-6:
                    e = min(t + 1.0, b)
                    cap.set(cv2.CAP_PROP_POS_MSEC, (t + e) / 2 * 1000.0)
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    k = min(1.0, 448 / max(h, w))
                    if k < 1.0:
                        frame = cv2.resize(frame, (int(w * k), int(h * k)))
                    fp = work / f"f_{int(round(t * 1000)):08d}.jpg"
                    cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    steps.append(AVStep(t, e, str(fp), "", "", ""))
                    t = e
        finally:
            cap.release()
        if not steps:
            return ObserverResult("failed", error={"code": "NO_FRAMES", "message": "no frame could be read from the clip"}, latency_ms=ms(), plan=p["plan"])
        clip = AVClip(asset.asset_id, str(path), steps[0].t0, steps[-1].t1, 1.0, steps, str(work), [], [tuple(s) for s in segs])
        frames, fsel = select_frames([], clip, p["plan_obj"], question, self.max_keyframes)
        return ObserverResult("ok", [], {"moment_id": seg.segment_id, "asset_id": asset.asset_id, "mode": "frames_only", "t0": clip.t0, "t1": clip.t1, "segments": [list(x) for x in segs], "duration_s": clip.duration(), "dropped_steps": [],
                                         "truncated": False, "rejected_citations": [], "source_sha256": asset.sha256}, None, None, None, ms(),
                              {"asset": Path(path).name, "mode": "frames_only", "frames": [{"t": f["t"], "step": [f["t0"], f["t1"]], "sha256": f["sha256"]} for f in frames], "note": "the asset has no audio stream; no model call was made"},
                              plan=p["plan"], prompt_mode=None, frames=frames, frame_selection=fsel, model_calls=0)


def _has_audio_stream(path: Path) -> bool:
    try:
        import av

        with av.open(str(path)) as c:
            return any(x.type == "audio" for x in c.streams)
    except Exception:
        return False


def heard_nothing_lines(text: Optional[str]) -> int:
    """How many lines of the observer's raw reply say it heard nothing.  This is the MODEL's report of not detecting a sound, not proof that there is none; it is recorded so that no one states a sound was heard
    in a clip whose audio the model read and reported silent."""
    return sum(1 for ln in (text or "").splitlines() if re.search(r"heard:\s*nothing", ln, re.I))


class _AudioClip:
    """The two attributes ``own_the_times`` needs of a clip."""

    def __init__(self, asset_id: str, t0: float, t1: float):
        self.lecture_id, self.t0, self.t1 = asset_id, t0, t1


def _parse_timestamped_window_observations(raw: str, windows: List[Dict[str, Any]], clip_t0: float, clip_t1: float, max_lines: int) -> List[Dict[str, Any]]:
    """Retain application-supplied window times with an unverified model binding."""
    by_index = {int(window["index"]): window for window in windows}
    out: List[Dict[str, Any]] = []
    tag = re.compile(r"\[\s*window\s*=\s*(\d+)\s*\]", re.I)
    for line in (raw or "").splitlines():
        parsed = parse_observations(line, clip_t0, clip_t1, 1, raw_text=line)
        if not parsed:
            continue
        item = parsed[0]
        match = tag.search(line)
        window = by_index.get(int(match.group(1))) if match else None
        if window:
            item.update(
                t0=float(window["start_s"]), t1=float(window["end_s"]), link="timestamped_input_window",
                time_source="application-measured window boundary; MiniCPM sound-to-window association is unverified",
                window_index=int(window["index"]),
            )
        else:
            item.update(t0=clip_t0, t1=clip_t1, link="clip", time_source="no valid window association was returned")
        out.append(item)
        if len(out) >= max_lines:
            break
    return out
