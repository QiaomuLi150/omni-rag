"""Multimodal QUERY inputs for the Omni request path (M5-B): text, an image, audio, a video, or a supported mix, turned into a bounded set of query representations in the project's existing embedding spaces.

What a request may carry.  Text always; plus ONE visual attachment (an image OR a video) and/or ONE audio attachment, except a video together with a separate audio file (a video has its own audio track: the
combination is ambiguous and is refused).  Any other combination, an unknown ``audio_role``, an ``audio_role`` without audio, or an attachment that NO requested channel can use, is a typed 422: nothing is
silently dropped, and nothing is run before the refusal.

What each input becomes (``QueryBundle``; each representation is computed once, on demand, and recorded):
  text            joint space (Qwen3-VL-Embedding, QUERY form) and, for corpora with audio, the audio space through CLAP's text tower;
  image           joint space (the image itself; the same vector space the video windows and images were embedded in);
  audio, role ``sound`` (default)   audio space: CLAP over at most ``max_audio_windows`` windows of ``audio_window_s`` seconds (mean of unit vectors);
  audio, role ``speech``            the spoken question is TRANSCRIBED through the project's ASR path (explicitly required by the role; bounded: <= ``speech_max_s`` seconds, one ASR call, typed errors) and the
                                    transcript is a text part; the audio itself is not embedded;
  video           a BOUNDED set: ``max_frames`` frames evenly spaced over the video (joint space, mean of unit vectors) and, when it has audio, up to ``max_audio_windows`` windows of its sound (audio space).  No
                  full-video inference, no model description of the video.
Each representation keeps its own space and its own ranked list in a channel; lists are fused by rank only (never by comparing scores of different spaces).  The original assets (hash, size, type; the bytes
themselves when a trace folder is configured) and every derived representation (frame times and hashes, audio windows, transcript, model, dimension, calls) are recorded in the request trace.

Pure planning and encoding with injected embedders/transcriber: no network here.  Server paths are kept out of every record (names only).
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.gateway.omni_inputs import INPUT_NOT_USABLE, UNSUPPORTED_INPUT_COMBINATION, InputRejected

KINDS = ("image", "audio", "video")
AUDIO_ROLES = ("sound", "speech")
QUERY_MODALITY_NOT_USABLE = "QUERY_MODALITY_NOT_USABLE"
AUDIO_ROLE_INVALID = "AUDIO_ROLE_INVALID"
QUERY_ENCODER_UNAVAILABLE = "QUERY_ENCODER_UNAVAILABLE"
IMAGE_UNREADABLE, VIDEO_UNREADABLE, AUDIO_UNREADABLE = "IMAGE_UNREADABLE", "VIDEO_UNREADABLE", "AUDIO_UNREADABLE"
VIDEO_TOO_LONG, AUDIO_TOO_LONG, SPEECH_TOO_LONG = "VIDEO_TOO_LONG", "AUDIO_TOO_LONG", "SPEECH_TOO_LONG"
ASR_NOT_CONFIGURED, ASR_FAILED, SPEECH_NOT_DETECTED, ASR_BUDGET_EXHAUSTED = "ASR_NOT_CONFIGURED", "ASR_FAILED", "SPEECH_NOT_DETECTED", "ASR_BUDGET_EXHAUSTED"
SUPPORTED_ATTACHMENT_SETS = ((), ("image",), ("audio",), ("video",), ("audio", "image"))
SR = 16000


@dataclass
class QueryLimits:
    max_frames: int = 4                  # frames of a query video that are embedded
    max_video_s: float = 120.0           # longer videos are refused (typed), never sampled blindly
    audio_window_s: float = 10.0
    max_audio_windows: int = 2           # CLAP windows embedded per audio query / per video soundtrack
    max_audio_s: float = 300.0
    speech_max_s: float = 15.0           # a spoken question; the transcriber caps its own model requests (SrcAudioTranscriber.max_model_calls)
    max_asr_calls: int = 1
    reader_image_side: int = 448         # query images shown to the final reader are shrunk to this side
    max_reader_query_images: int = 2     # an image, or up to this many frames of a query video, are also shown to the final reader


@dataclass
class QueryAsset:
    kind: str
    name: str                            # file name only
    size: int
    sha256: str
    mime: Optional[str]
    origin: str                          # "upload" | "path"
    path: str                            # a local file the encoder may read (a request temp file or an approved server path); never put in a record

    def public(self) -> Dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "bytes": self.size, "sha256": self.sha256, "mime": self.mime, "origin": self.origin}


@dataclass
class QueryPlan:
    attached: List[str]
    audio_role: Optional[str]
    used: Dict[str, List[str]]

    def to_dict(self) -> Dict[str, Any]:
        return {"attached": self.attached, "audio_role": self.audio_role, "used": self.used, "planner": "src.omni.query_plan", "supported_attachment_sets": [list(s) for s in SUPPORTED_ATTACHMENT_SETS]}


def plan_query(attached: Sequence[str], audio_role: Optional[str] = None) -> QueryPlan:
    """Typed rejection BEFORE anything runs.  ``attached``: the attachment kinds present."""
    att = [k for k in KINDS if k in set(attached)]
    if audio_role is not None and audio_role not in AUDIO_ROLES:
        raise InputRejected(422, AUDIO_ROLE_INVALID, f"audio_role must be one of {AUDIO_ROLES} (got {audio_role!r})", att)
    if audio_role is not None and "audio" not in att:
        raise InputRejected(422, INPUT_NOT_USABLE, "audio_role was given but no audio is attached", att, unusable=["audio_role"])
    if frozenset(att) not in {frozenset(x) for x in SUPPORTED_ATTACHMENT_SETS}:
        why = ("a video carries its own audio track; send the audio and the video in separate requests" if {"audio", "video"} <= set(att) else
               "one visual attachment (an image or a video) and at most one audio attachment per request")
        raise InputRejected(422, UNSUPPORTED_INPUT_COMBINATION, f"the attachments {' + '.join(att)} cannot be used together: {why}", att, unusable=att)
    role = (audio_role or "sound") if "audio" in att else None
    used: Dict[str, List[str]] = {}
    if "image" in att:
        used["image"] = ["joint_space_query_vector", "shown_to_final_reader"]
    if "video" in att:
        used["video"] = ["bounded_frames_joint_space_query_vector"] + ["bounded_audio_windows_audio_space_query_vector"] + ["frames_shown_to_final_reader"]
    if "audio" in att:
        used["audio"] = ["audio_space_query_vector"] if role == "sound" else ["asr_transcript_as_text_query"]
    return QueryPlan(att, role, used)


@dataclass
class QueryInputs:
    text: str
    assets: Dict[str, QueryAsset] = field(default_factory=dict)
    audio_role: Optional[str] = None
    plan: Optional[QueryPlan] = None
    read_attachments: Optional[bool] = None            # M5-D: None = automatic (a video / sound attachment that comes WITH a text question is read natively); True / False = the request says so explicitly

    def native_reading(self) -> Dict[str, Dict[str, Any]]:
        """How each attachment acts as CONTENT to be understood, not only as a retrieval query.  An image is looked at by the final reader (Qwen3-VL) itself; a video or a sound attachment is read by the
        existing audio/video observer (MiniCPM-o) once, bounded.  A spoken question (role speech) is the question: its transcript is the text, nothing further is read.  The decision is made from the request's
        structure (explicit flag, presence of a text question), never from the wording of the question."""
        out: Dict[str, Dict[str, Any]] = {}
        for k in self.attached:
            if k == "image":
                out[k] = {"observer_read": False, "reader": "final reader (Qwen3-VL sees the picture)", "why": "images are read by the final reader directly"}
            elif k == "audio" and self.audio_role == "speech":
                out[k] = {"observer_read": False, "reader": None, "why": "a spoken question: its transcript is the question"}
            else:
                want = self.read_attachments if self.read_attachments is not None else bool((self.text or "").strip())
                out[k] = {"observer_read": bool(want), "reader": "audio/video observer (MiniCPM-o), bounded" if want else None,
                          "why": ("explicit request" if self.read_attachments is not None else "automatic: the attachment comes with a text question") if want else
                                 ("explicitly not requested" if self.read_attachments is False else "automatic: no text question, so the attachment is a retrieval query only")}
        return out

    @property
    def attached(self) -> List[str]:
        return [k for k in KINDS if k in self.assets]

    @classmethod
    def from_request(cls, text: str, image: Optional[str] = None, audio: Optional[str] = None, video: Optional[str] = None, audio_role: Optional[str] = None, media: Any = None,
                     read_attachments: Optional[bool] = None) -> "QueryInputs":
        """Validated through the existing request-media layer (size limits, kind sniffing, approved folders, no remote URLs).  ``media`` is a ``src.gateway.request_media.RequestMedia`` the caller closes."""
        from src.gateway.request_media import AttachmentError

        present = [k for k, v in (("image", image), ("audio", audio), ("video", video)) if v and str(v).strip()]
        plan = plan_query(present, audio_role)
        assets: Dict[str, QueryAsset] = {}
        for k, v in (("image", image), ("audio", audio), ("video", video)):
            if k not in present:
                continue
            try:
                item = media.add(k, v)
            except AttachmentError as exc:
                # Content no decoder can read keeps this layer's own code for the kind (IMAGE_UNREADABLE, ...).
                code = f"{k.upper()}_UNREADABLE" if exc.undecodable else exc.code
                raise InputRejected(422, code, exc.message, present, unusable=[k])
            assets[k] = QueryAsset(k, item.name, item.size, _content_hash(item), item.mime_type, item.origin, media.local_path(k))
        inp = cls(text or "", assets, plan.audio_role, plan, read_attachments)
        for k, v in inp.native_reading().items():                       # the plan states what each attachment will be used for
            if v["observer_read"]:
                plan.used.setdefault(k, []).append("read_natively_by_the_audio_video_observer")
        return inp


def _content_hash(item: Any) -> str:
    """The attachment's CONTENT hash (the request-media layer hashes path attachments by name/size/mtime only)."""
    h = hashlib.sha256()
    if item.data is not None:
        h.update(item.data)
    else:
        with open(item.path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()


@dataclass
class QueryRepresentation:
    label: str                           # text | speech_text | image | video_frames | video_audio | audio
    space: str                           # dense_multimodal | audio_native
    vector: Optional[np.ndarray]
    provenance: Dict[str, Any]


class QueryBundle:
    """The inputs of ONE request and their lazily computed, recorded representations."""

    def __init__(self, inputs: QueryInputs, encoder: "QueryEncoder", request_id: str, workdir: Path):
        self.inputs, self.encoder, self.request_id, self.workdir = inputs, encoder, request_id, workdir
        self.speech_text: Optional[str] = None
        self.extra_text: str = ""                    # M5-D: a short MODEL-DERIVED text of the user's own attachment (its observer reading); added to the text query of text-retrieving channels only, recorded in the trace
        self.asr: Optional[Dict[str, Any]] = None
        self._cache: Dict[Tuple[str, str], QueryRepresentation] = {}
        self.calls: Dict[str, int] = {"embedding": 0, "audio_embedding_local": 0, "asr": 0}
        self.records: Dict[str, Any] = {}
        self.reader_images: List[Dict[str, Any]] = []

    # -- what the channels see ----------------------------------------------------------------------
    @property
    def text(self) -> str:
        return (self.inputs.text or "").strip()

    @property
    def effective_text(self) -> str:
        return " ".join(x for x in (self.text, self.speech_text or "") if x).strip()

    @property
    def text_for_text_channels(self) -> str:
        return " ".join(x for x in (self.effective_text, self.extra_text) if x).strip()

    @property
    def kinds(self) -> List[str]:
        """The input kinds as channels understand them: text (typed or transcribed), image, audio (sound), video."""
        out = ["text"] if self.effective_text else []
        out += [k for k in ("image", "video") if k in self.inputs.assets]
        if "audio" in self.inputs.assets and self.inputs.audio_role == "sound":
            out.append("audio")
        return out

    def parts(self) -> List[Tuple[str, str]]:
        """(label, space) pairs a channel with BOTH spaces would search for this request."""
        out: List[Tuple[str, str]] = []
        if self.text:
            out += [("text", "dense_multimodal"), ("text", "audio_native")]
        if self.speech_text:
            out += [("speech_text", "dense_multimodal"), ("speech_text", "audio_native")]
        if "image" in self.inputs.assets:
            out.append(("image", "dense_multimodal"))
        if "video" in self.inputs.assets:
            out += [("video_frames", "dense_multimodal"), ("video_audio", "audio_native")]
        if "audio" in self.inputs.assets and self.inputs.audio_role == "sound":
            out.append(("audio", "audio_native"))
        return out

    def representation(self, label: str, space: str) -> Optional[QueryRepresentation]:
        key = (label, space)
        if key not in self._cache:
            self._cache[key] = self.encoder.encode(self, label, space)
        return self._cache[key]

    def trace(self) -> Dict[str, Any]:
        reps = [{"label": r.label, "space": r.space, "dim": None if r.vector is None else int(len(r.vector)), "available": r.vector is not None, **r.provenance} for r in self._cache.values()]
        return {"schema": "omni.query_trace/v1", "request_id": self.request_id, "text": self.text, "effective_text": self.effective_text, "audio_role": self.inputs.audio_role, "plan": self.inputs.plan.to_dict() if self.inputs.plan else None,
                "assets": [a.public() | {"stored_as": self.records.get(f"stored:{a.kind}")} for a in self.inputs.assets.values()], "asr": self.asr, "derived_retrieval_text": self.extra_text or None, "representations": reps, "calls": dict(self.calls),
                "limits": self.encoder.limits.__dict__, "derived": {k: v for k, v in self.records.items() if not k.startswith("stored:")}}


class QueryEncoder:
    """Builds the representations.  ``embedders``: ``embed_query(text)``, ``embed_image_query(path)``, ``embed_frames_query(paths)``, ``embed_audio(samples, sr)``, ``embed_audio_text(text)`` (the interface of
    ``src.omni.av_ingest.Embedders`` plus the two image/frames methods); ``transcriber``: ``transcribe(path) -> [{"start","end","text"}]`` and ``producer``.  Either may be None: what needs it then fails TYPED."""

    def __init__(self, embedders: Any = None, transcriber: Any = None, limits: Optional[QueryLimits] = None, trace_dir: Optional[Path] = None):
        self.emb, self.transcriber, self.limits = embedders, transcriber, limits or QueryLimits()
        self.trace_dir = Path(trace_dir) if trace_dir else None

    # -- preparation: validation, storage, the explicitly required ASR --------------------------------
    def prepare(self, inputs: QueryInputs, request_id: str) -> QueryBundle:
        workdir = Path(tempfile.mkdtemp(prefix="omni_query_"))
        b = QueryBundle(inputs, self, request_id, workdir)
        try:
            for k, a in inputs.assets.items():
                if self.trace_dir is not None:                                       # the ORIGINAL asset is preserved in the request trace folder
                    d = self.trace_dir / request_id
                    d.mkdir(parents=True, exist_ok=True)
                    dst = d / f"query_{k}_{a.sha256[:12]}{Path(a.name).suffix}"
                    shutil.copyfile(a.path, dst)
                    b.records[f"stored:{k}"] = str(dst.relative_to(self.trace_dir))
            if "image" in inputs.assets:
                self._prepare_image(b)
            if "video" in inputs.assets:
                self._prepare_video(b)
            if "audio" in inputs.assets:
                self._prepare_audio(b)
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
        return b

    def close(self, bundle: QueryBundle) -> None:
        shutil.rmtree(bundle.workdir, ignore_errors=True)

    def _prepare_image(self, b: QueryBundle) -> None:
        import cv2

        a = b.inputs.assets["image"]
        img = cv2.imread(a.path)
        if img is None:
            raise InputRejected(422, IMAGE_UNREADABLE, f"the attached image {a.name} cannot be decoded", ["image"], unusable=["image"])
        h, w = img.shape[:2]
        k = min(1.0, self.limits.reader_image_side / max(h, w))
        small = cv2.resize(img, (int(w * k), int(h * k))) if k < 1.0 else img
        path = b.workdir / "reader_image.jpg"
        cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b.records["image"] = {"width": w, "height": h, "reader_copy": [small.shape[1], small.shape[0]]}
        b.reader_images.append({"id": f"query:image:{a.sha256[:12]}", "path": str(path), "label": "the image attached to this request", "width": small.shape[1], "height": small.shape[0], "kind": "query_image", "t": None})

    def _prepare_video(self, b: QueryBundle) -> None:
        import cv2

        a = b.inputs.assets["video"]
        cap = cv2.VideoCapture(a.path)
        if not cap.isOpened():
            raise InputRejected(422, VIDEO_UNREADABLE, f"the attached video {a.name} cannot be opened", ["video"], unusable=["video"])
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if n <= 0 or fps <= 0:
            cap.release()
            raise InputRejected(422, VIDEO_UNREADABLE, f"the attached video {a.name} has no readable frames", ["video"], unusable=["video"])
        dur = n / fps
        if dur > self.limits.max_video_s:
            cap.release()
            raise InputRejected(422, VIDEO_TOO_LONG, f"the attached video is {dur:.0f} s; at most {self.limits.max_video_s:.0f} s are accepted as a query (a bounded set of frames is embedded, never a blind sample of a long video)",
                                ["video"], unusable=["video"])
        k = max(1, self.limits.max_frames)
        times = [round((i + 0.5) * dur / k, 3) for i in range(k)]
        frames: List[Dict[str, Any]] = []
        for i, t in enumerate(times):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok:
                continue
            h, w = fr.shape[:2]
            s = min(1.0, self.limits.reader_image_side / max(h, w))
            fr = cv2.resize(fr, (int(w * s), int(h * s))) if s < 1.0 else fr
            p = b.workdir / f"qframe_{i:02d}.jpg"
            cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append({"t": t, "path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size": [fr.shape[1], fr.shape[0]]})
        cap.release()
        if not frames:
            raise InputRejected(422, VIDEO_UNREADABLE, f"no frame of the attached video {a.name} could be read", ["video"], unusable=["video"])
        has_audio = _has_audio(a.path)
        b.records["video"] = {"duration_s": round(dur, 3), "fps": round(fps, 3), "frames": [{k2: v for k2, v in f.items() if k2 != "path"} for f in frames], "has_audio": has_audio,
                              "bound": f"{k} frames and <= {self.limits.max_audio_windows} audio windows; no model description"}
        b._video_frames = frames                                                                  # type: ignore[attr-defined]
        for f in frames[: self.limits.max_reader_query_images]:
            b.reader_images.append({"id": f"query:video_frame:{a.sha256[:12]}@{f['t']}s", "path": f["path"], "label": f"a frame of the video attached to this request at {f['t']} s", "width": f["size"][0],
                                    "height": f["size"][1], "kind": "query_video_frame", "t": f["t"]})

    def _prepare_audio(self, b: QueryBundle) -> None:
        a = b.inputs.assets["audio"]
        dur = _audio_duration(a.path)
        if dur is None:
            raise InputRejected(422, AUDIO_UNREADABLE, f"the attached audio {a.name} cannot be decoded", ["audio"], unusable=["audio"])
        b.records["audio"] = {"duration_s": round(dur, 3), "role": b.inputs.audio_role}
        if b.inputs.audio_role == "speech":
            if dur > self.limits.speech_max_s:
                raise InputRejected(422, SPEECH_TOO_LONG, f"a spoken question may last at most {self.limits.speech_max_s:.0f} s (one transcription span); this one lasts {dur:.0f} s", ["audio"], unusable=["audio"])
            if self.transcriber is None:
                raise InputRejected(503, ASR_NOT_CONFIGURED, "audio_role=speech needs a transcription path and none is configured on this app; send the question as text or use audio_role=sound", ["audio"], unusable=["audio"])
            if b.calls["asr"] >= self.limits.max_asr_calls:
                raise InputRejected(429, ASR_BUDGET_EXHAUSTED, "the per-request transcription budget is exhausted", ["audio"], unusable=["audio"])
            b.calls["asr"] += 1
            try:
                cues = self.transcriber.transcribe(a.path) or []
            except Exception as exc:
                raise InputRejected(502, ASR_FAILED, f"the transcription of the spoken question failed: {type(exc).__name__}: {str(exc)[:160]}", ["audio"], unusable=["audio"]) from exc
            text = " ".join(str(c.get("text", "")).strip() for c in cues if str(c.get("text", "")).strip()).strip()
            if not text:
                raise InputRejected(422, SPEECH_NOT_DETECTED, "no speech was detected in the attached audio; the question was not transcribed (nothing was retrieved)", ["audio"], unusable=["audio"])
            b.speech_text = text
            b.asr = {"producer": getattr(self.transcriber, "producer", None), "model_calls": getattr(self.transcriber, "last_calls", None), "cues": len(cues), "span": [round(float(cues[0].get("start", 0.0)), 2), round(float(cues[-1].get("end", dur)), 2)], "text": text, "calls": 1}
        elif dur > self.limits.max_audio_s:
            raise InputRejected(422, AUDIO_TOO_LONG, f"the attached audio lasts {dur:.0f} s; at most {self.limits.max_audio_s:.0f} s are accepted as a query", ["audio"], unusable=["audio"])

    # -- encoding -------------------------------------------------------------------------------------
    def _need(self, what: str) -> Any:
        if self.emb is None or not hasattr(self.emb, what):
            raise InputRejected(503, QUERY_ENCODER_UNAVAILABLE, f"this app has no embedder for query representation {what!r}", [])
        return self.emb

    def _windows(self, dur: float) -> List[Tuple[float, float]]:
        w, k = self.limits.audio_window_s, max(1, self.limits.max_audio_windows)
        if dur <= w:
            return [(0.0, round(dur, 3))]
        starts = [round((dur - w) * i / (k - 1), 3) for i in range(k)] if k > 1 else [0.0]
        return [(s, round(s + w, 3)) for s in starts]

    def _audio_vector(self, path: str, b: QueryBundle, what: str) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        from src.lectures.avsync import decode_audio

        emb = self._need("embed_audio")
        samples = decode_audio(Path(path))
        dur = len(samples) / SR
        vecs, spans = [], []
        for (s, e) in self._windows(dur):
            chunk = samples[int(s * SR):int(e * SR)]
            if len(chunk) < SR * 0.2:
                continue
            v = np.asarray(emb.embed_audio(chunk, SR), dtype=np.float64)
            b.calls["audio_embedding_local"] += 1
            n = np.linalg.norm(v)
            vecs.append(v / n if n > 0 else v)
            spans.append([s, e])
        if not vecs:
            return None, {"windows": [], "note": "no audio long enough to embed"}
        m = np.mean(vecs, axis=0)
        return m / max(1e-12, np.linalg.norm(m)), {"windows": spans, "model": getattr(emb, "models", {}).get("audio_native"), "what": what}

    def encode(self, b: QueryBundle, label: str, space: str) -> QueryRepresentation:
        a = b.inputs.assets
        if label in ("text", "speech_text"):
            text = b.text if label == "text" else (b.speech_text or "")
            if space == "dense_multimodal":
                v = np.asarray(self._need("embed_query").embed_query(text), dtype=np.float64)
                b.calls["embedding"] += 1
                return QueryRepresentation(label, space, v, {"from": "typed text" if label == "text" else "ASR transcript of the spoken question", "model": getattr(self.emb, "models", {}).get("dense_multimodal")})
            v = self._need("embed_audio_text").embed_audio_text(text)
            b.calls["audio_embedding_local"] += 1
            return QueryRepresentation(label, space, None if v is None else np.asarray(v, dtype=np.float64), {"from": "text through the audio space's text tower", "model": getattr(self.emb, "models", {}).get("audio_native")})
        if label == "image":
            v = np.asarray(self._need("embed_image_query").embed_image_query(a["image"].path), dtype=np.float64)
            b.calls["embedding"] += 1
            return QueryRepresentation(label, space, v, {"from": "the attached image", "sha256": a["image"].sha256, **b.records.get("image", {}), "model": getattr(self.emb, "models", {}).get("dense_multimodal")})
        if label == "video_frames":
            frames = getattr(b, "_video_frames", [])
            v = np.asarray(self._need("embed_frames_query").embed_frames_query([f["path"] for f in frames]), dtype=np.float64)
            b.calls["embedding"] += 1
            return QueryRepresentation(label, space, v, {"from": "a bounded set of frames of the attached video", "sha256": a["video"].sha256, "frame_times_s": [f["t"] for f in frames], "frame_sha256": [f["sha256"] for f in frames],
                                                         "model": getattr(self.emb, "models", {}).get("dense_multimodal")})
        if label in ("audio", "video_audio"):
            asset = a["audio" if label == "audio" else "video"]
            if label == "video_audio" and not b.records.get("video", {}).get("has_audio"):
                return QueryRepresentation(label, space, None, {"from": "the soundtrack of the attached video", "note": "the video has no audio stream; no audio representation exists (no relevance is invented)"})
            v, prov = self._audio_vector(asset.path, b, label)
            return QueryRepresentation(label, space, v, {"from": "the attached audio" if label == "audio" else "the soundtrack of the attached video", "sha256": asset.sha256, **prov})
        raise ValueError(f"unknown query representation {label!r}")


def _audio_duration(path: str) -> Optional[float]:
    import av

    try:
        with av.open(path) as c:
            s = next((x for x in c.streams if x.type == "audio"), None)
            if s is None:
                return None
            return float(c.duration / 1e6) if c.duration else None
    except Exception:
        return None


def _has_audio(path: str) -> bool:
    return _audio_duration(path) is not None


def channel_handling(kinds: Sequence[str], accepts: Sequence[str]) -> Dict[str, str]:
    """For one channel: each input kind -> ``used`` or ``not_used: <why>``.  A kind no requested channel uses is refused by the runner before anything runs."""
    return {k: ("used" if k in accepts else f"not_used: this channel retrieves with {sorted(accepts)} only") for k in kinds}
