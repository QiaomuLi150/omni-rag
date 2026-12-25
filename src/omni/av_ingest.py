"""Generic audio/video ingestion (M5-A): any supported, authorised recording becomes searchable canonical evidence.  Nothing here knows about lectures.

Reused, not rebuilt:  ``src.video_segmenter.VideoSegmenter`` cuts the video windows and writes their keyframes (the windowing the MSR-VTT segment index was built with: 5 s windows, 1 s overlap, 4 frames);
``src.lectures.avsync.decode_audio`` decodes any container to 16 kHz mono (used for audio windows and for the audio embedding); the embedders are the project's own spaces (Qwen3-VL-Embedding for the joint
text/visual space ``dense_multimodal``, CLAP for ``audio_native``) behind a small interface, so a CPU fake can stand in offline and the real ones can be attached later without changing this module.

What it does for one asset (``AVIngestor.ingest``):
  1. refuses before anything is written: unknown/unreadable/empty file, a file outside the approved roots, a record that fails the contract, a rights status that blocks use (``needs_review`` / ``not_cleared``),
     a file with neither an audio nor a video stream;
  2. computes the content hash (stable asset id), probes duration and streams (PyAV), cuts windows (video: VideoSegmenter; audio-only: fixed windows over the decoded audio);
  3. attaches text shadows by time overlap: supplied caption tracks and curator text (original), the asset's title (original), an ASR transcript from an injected transcriber when the asset has speech
     (model_derived, with its producer).  Non-speech audio needs none of these: it is searchable through its ``audio_native`` vector alone;
  4. embeds each window: ``dense_multimodal`` from the keyframes together with the window's shadows (video) or from the shadows alone (audio with text), ``audio_native`` from the window's waveform when
     the asset has audio;
  5. validates the whole corpus contract, writes the catalogue (authoritative) and then the index points.  Re-ingesting the same bytes with the same windows replaces, never duplicates.
Calls to the embedders and the transcriber are counted by purpose in the report, so a real run can be bounded by a ceiling.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from src.omni.av_contract import (AUDIO_SEGMENT, AUDIO_VIDEO_SEGMENT, VIDEO_SEGMENT, AccessRecord, AVAccessError, AVAsset, AVContractError, AVSegment, EmbeddingRef, Keyframe, TextShadow, USABLE_RIGHTS,
                                  asset_id_for, segment_id_for, sha256_file, validate_all)
from src.omni.av_store import AUDIO, DENSE, AVCatalogue, AVIndex

SR = 16000


class IngestRefusal(Exception):
    """The asset is refused before anything is written; ``code`` is stable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message}


class Embedders(Protocol):
    models: Dict[str, str]                       # vector name -> model id, recorded in every EmbeddingRef

    def embed_documents(self, texts: Sequence[str]) -> List[Sequence[float]]: ...                   # dense_multimodal, text side, DOCUMENT form (no query instruction: the corpus is indexed without one)
    def embed_query(self, text: str) -> Sequence[float]: ...                                         # dense_multimodal, text side, QUERY form (with the corpus's query instruction)
    def embed_window(self, frame_paths: Sequence[str], text: str) -> Sequence[float]: ...           # dense_multimodal, a video window (keyframes + shadows)
    def embed_audio(self, samples: np.ndarray, sample_rate: int) -> Sequence[float]: ...            # audio_native, a waveform
    def embed_audio_text(self, text: str) -> Sequence[float]: ...                                    # audio_native, text side (CLAP text tower)


class Transcriber(Protocol):
    producer: str

    def transcribe(self, path: str) -> List[Dict[str, Any]]: ...                                      # [{"start", "end", "text"}] on the asset clock


@dataclass
class AssetSpec:
    path: str
    corpus: str
    access: AccessRecord
    source: Dict[str, Any] = field(default_factory=dict)         # dataset / original name / url / how it came to be here
    title: Optional[str] = None                                  # the asset's own title (original metadata)
    description: Optional[str] = None                            # a curator's description of the whole asset (original, authored by a person)
    description_author: Optional[str] = None
    captions: List[Dict[str, Any]] = field(default_factory=list)  # supplied caption cues [{"start","end","text"}] (original)
    speech: Optional[bool] = None                                # None = unknown (run ASR when a transcriber is given); False = declared non-speech (never run ASR)


@dataclass
class IngestReport:
    asset_id: Optional[str]
    status: str                                                  # ingested | refused
    path_name: str
    segments: List[str] = field(default_factory=list)
    kind: Optional[str] = None
    calls: Dict[str, int] = field(default_factory=dict)          # embedder / transcriber calls by purpose
    warnings: List[str] = field(default_factory=list)
    error: Optional[Dict[str, Any]] = None
    shadows: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def probe(path: Path) -> Dict[str, Any]:
    """Streams and duration of any container PyAV can open.  Raises ``IngestRefusal`` for a file that cannot be read as media."""
    import av

    try:
        with av.open(str(path)) as c:
            v = next((s for s in c.streams if s.type == "video" and not (s.disposition & 4)), None)      # skip attached pictures (cover art)
            a = next((s for s in c.streams if s.type == "audio"), None)
            dur = float(c.duration / 1_000_000.0) if c.duration else 0.0
            if dur <= 0 and v is not None and v.duration and v.time_base:
                dur = float(v.duration * v.time_base)
            return {"has_video": v is not None, "has_audio": a is not None, "duration_s": dur, "fps": float(v.average_rate) if v is not None and v.average_rate else None,
                    "size": [v.codec_context.width, v.codec_context.height] if v is not None else None, "sample_rate": a.codec_context.sample_rate if a is not None else None,
                    "video_codec": v.codec_context.name if v is not None else None, "audio_codec": a.codec_context.name if a is not None else None}
    except IngestRefusal:
        raise
    except Exception as exc:
        raise IngestRefusal("AV_UNREADABLE", f"{path.name} cannot be opened as audio or video: {type(exc).__name__}: {str(exc)[:160]}") from exc


def frame_times(t0: float, t1: float, fps: float, total_frames: int, n: int) -> List[float]:
    """The seconds of the frames ``VideoSegmenter`` saves for a window (same formula: ``n`` frame positions spread from the window's first to its last frame)."""
    start = int(t0 * fps)
    end = min(total_frames - 1, int(t1 * fps))
    pos = [int(round(start + i * (end - start) / max(1, n - 1))) for i in range(n)]
    return [round(p / fps, 3) for p in pos]


class AVIngestor:
    def __init__(self, catalogue: AVCatalogue, index: AVIndex, embedders: Embedders, frames_dir: Path, transcriber: Optional[Transcriber] = None, approved_roots: Optional[Sequence[Path]] = None,
                 video_window_s: float = 5.0, video_overlap_s: float = 1.0, frames_per_window: int = 4, audio_window_s: float = 10.0, audio_overlap_s: float = 2.0, max_asset_s: float = 900.0):
        self.cat, self.index, self.emb, self.transcriber = catalogue, index, embedders, transcriber
        self.frames_dir = Path(frames_dir)
        self.roots = [Path(r).resolve() for r in approved_roots] if approved_roots is not None else None
        self.video_window_s, self.video_overlap_s, self.frames_per_window = video_window_s, video_overlap_s, frames_per_window
        self.audio_window_s, self.audio_overlap_s, self.max_asset_s = audio_window_s, audio_overlap_s, max_asset_s

    # -- public ----------------------------------------------------------------------------------
    def ingest_many(self, specs: Sequence[AssetSpec]) -> List[IngestReport]:
        return [self.ingest(s) for s in specs]

    def ingest(self, spec: AssetSpec) -> IngestReport:
        name = Path(spec.path).name
        try:
            return self._ingest(spec)
        except IngestRefusal as exc:
            return IngestReport(None, "refused", name, error=exc.to_dict())
        except AVAccessError as exc:
            return IngestReport(None, "refused", name, error=exc.to_dict())

    # -- the steps -------------------------------------------------------------------------------
    def _refuse_unusable(self, spec: AssetSpec) -> Path:
        problems = spec.access.validate()
        if problems:
            raise IngestRefusal("AV_ACCESS_RECORD_INVALID", "; ".join(problems))
        if spec.access.rights_status not in USABLE_RIGHTS:
            raise AVAccessError("AV_RIGHTS_BLOCKED", f"{Path(spec.path).name}: rights status {spec.access.rights_status!r} blocks ingestion until a person records it as cleared", 403)
        p = Path(spec.path)
        try:
            p = p.expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            raise IngestRefusal("AV_ASSET_MISSING", f"{p.name}: path cannot be resolved") from exc
        if not p.is_file():
            raise IngestRefusal("AV_ASSET_MISSING", f"{p.name}: no such file")
        if self.roots is not None and not any(p == r or r in p.parents for r in self.roots):
            raise IngestRefusal("AV_ASSET_OUTSIDE_ROOTS", f"{p.name}: outside the approved media roots")
        if p.stat().st_size == 0:
            raise IngestRefusal("AV_ASSET_EMPTY", f"{p.name}: empty file")
        return p

    def _ingest(self, spec: AssetSpec) -> IngestReport:
        path = self._refuse_unusable(spec)
        info = probe(path)
        if not (info["has_video"] or info["has_audio"]):
            raise IngestRefusal("AV_UNSUPPORTED_MEDIA", f"{path.name}: no audio or video stream")
        if info["duration_s"] <= 0:
            raise IngestRefusal("AV_UNSUPPORTED_MEDIA", f"{path.name}: unknown or zero duration")
        if info["duration_s"] > self.max_asset_s:
            raise IngestRefusal("AV_TOO_LONG", f"{path.name}: {info['duration_s']:.0f} s is longer than the {self.max_asset_s:.0f} s this ingester accepts")
        sha = sha256_file(path)
        aid = asset_id_for(sha)
        calls = {"embed_window": 0, "embed_documents": 0, "embed_audio": 0, "transcribe": 0}
        warnings: List[str] = []

        # -- asset-level and timed shadows
        asset_shadows: List[TextShadow] = []
        if spec.title:
            asset_shadows.append(TextShadow(f"{aid}#title", "asset_title", spec.title.strip(), derived_from=[aid], producer=None, params={"source": "the asset's own title"}))
        if spec.description:
            asset_shadows.append(TextShadow(f"{aid}#description", "curator_description", spec.description.strip(), derived_from=[aid], producer=spec.description_author or "operator",
                                            params={"note": "written by a person; not a model's reading"}))
        for k, c in enumerate(spec.captions):
            asset_shadows.append(TextShadow(f"{aid}#cap{k:04d}", "caption_track", str(c["text"]).strip(), float(c["start"]), float(c["end"]), derived_from=[aid], params={"source": "supplied caption cue"}))
        if self.transcriber is not None and info["has_audio"] and spec.speech is not False and not spec.captions:
            calls["transcribe"] += 1
            cues = self.transcriber.transcribe(str(path)) or []
            for k, c in enumerate(cues):
                if str(c.get("text", "")).strip():
                    asset_shadows.append(TextShadow(f"{aid}#asr{k:04d}", "asr_transcript", str(c["text"]).strip(), float(c["start"]), float(c["end"]), derived_from=[aid],
                                                    producer=self.transcriber.producer, params={"language": c.get("language"), "asr_model": c.get("asr_model")}))
            if not cues:
                warnings.append("the transcriber heard no speech; the audio stays searchable through its audio vector")

        asset = AVAsset(aid, spec.corpus, "video" if info["has_video"] else "audio", str(path), sha, path.stat().st_size, round(info["duration_s"], 3), info["has_video"], info["has_audio"],
                        dataclasses.replace(spec.access, allowed_uses=list(spec.access.allowed_uses) if spec.access.allowed_uses is not None else None),          # each asset owns its record: one spec's record shared by several assets would change them all
                        dict(spec.source), asset_shadows, {k: info[k] for k in ("fps", "size", "sample_rate", "video_codec", "audio_codec")})
        windows = self._windows(asset, path, info, aid)
        audio = None
        if info["has_audio"]:
            from src.lectures.avsync import decode_audio

            audio = decode_audio(path)

        segs: List[AVSegment] = []
        rows: List[Dict[str, Any]] = []
        for k, w in enumerate(windows):
            sid = segment_id_for(aid, w["t0"], w["t1"])
            shadows = [s for s in asset_shadows if s.t0 is None or (s.t1 >= w["t0"] and s.t0 <= w["t1"])]
            text = " ".join(s.text for s in shadows).strip()
            kind = AUDIO_VIDEO_SEGMENT if (info["has_video"] and info["has_audio"]) else VIDEO_SEGMENT if info["has_video"] else AUDIO_SEGMENT
            lineage: List[Dict[str, Any]] = [{"step": "window", "tool": w["tool"], "from": aid, "params": w["params"]}]
            vectors: Dict[str, Sequence[float]] = {}
            refs: List[EmbeddingRef] = []
            if info["has_video"]:
                lineage.append({"step": "keyframes", "tool": w["tool"], "from": aid, "params": {"n": len(w["frames"]), "times": [f.t for f in w["frames"]]}})
                vectors[DENSE] = self.emb.embed_window([f.path for f in w["frames"]], text)
                calls["embed_window"] += 1
                inp = "keyframes+text_shadows" if text else "keyframes"
            elif text:
                vectors[DENSE] = self.emb.embed_documents([text])[0]
                calls["embed_documents"] += 1
                inp = "text_shadows"
            else:
                inp = None
            if inp:
                refs.append(EmbeddingRef(DENSE, self.emb.models.get(DENSE, "unknown"), len(vectors[DENSE]), inp, self.index.collection, "")); lineage.append({"step": "embed", "space": DENSE, "from": sid, "input": inp})
            if audio is not None:
                chunk = audio[int(w["t0"] * SR):int(w["t1"] * SR)]
                if len(chunk) >= SR * 0.2:
                    vectors[AUDIO] = self.emb.embed_audio(chunk, SR)
                    calls["embed_audio"] += 1
                    refs.append(EmbeddingRef(AUDIO, self.emb.models.get(AUDIO, "unknown"), len(vectors[AUDIO]), "audio_waveform", self.index.collection, ""))
                    lineage.append({"step": "embed", "space": AUDIO, "from": sid, "input": "audio_waveform", "samples": int(len(chunk)), "rate": SR})
                else:
                    warnings.append(f"{sid}: less than 0.2 s of audio; no audio vector")
            if any(s.kind == "asr_transcript" for s in shadows):
                lineage.append({"step": "asr", "tool": self.transcriber.producer if self.transcriber else None, "from": aid})
            from src.omni.av_contract import point_uuid

            refs = [EmbeddingRef(r.space, r.model, r.dim, r.input, r.collection, point_uuid(sid)) for r in refs]
            segs.append(AVSegment(sid, aid, spec.corpus, k, kind, w["t0"], w["t1"], info["has_audio"], info["has_video"], keyframes=w["frames"], shadows=shadows, embeddings=refs, lineage=lineage))
            rows.append({"segment_id": sid, "vectors": vectors, "payload": self._payload(asset, segs[-1], vectors)})
        for a, b in zip(segs, segs[1:]):
            a.next_id, b.previous_id = b.segment_id, a.segment_id
        problems = validate_all([asset], segs)
        if problems:
            raise IngestRefusal("AV_CONTRACT_VIOLATION", "; ".join(problems[:5]))
        # -- writes happen only now, after every check: catalogue first (authoritative), then the index
        self.cat.put(asset, segs)
        self.cat.save()
        self.index.delete_asset(aid)
        self.index.upsert(rows)
        by_kind: Dict[str, int] = {}
        for s in asset_shadows:
            by_kind[s.kind] = by_kind.get(s.kind, 0) + 1
        return IngestReport(aid, "ingested", path.name, [s.segment_id for s in segs], asset.kind, calls, warnings, shadows=by_kind)

    def _windows(self, asset: AVAsset, path: Path, info: Dict[str, Any], aid: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if info["has_video"]:
            import cv2

            from src.video_segmenter import VideoSegmenter

            seg = VideoSegmenter(str(self.frames_dir), self.video_window_s, self.video_overlap_s, self.frames_per_window)
            units = seg.segment_video(path, video_id=aid.replace(":", "_"), source_name=path.name)
            cap = cv2.VideoCapture(str(path))
            total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            for u in units:
                times = frame_times(u.start_timestamp, u.end_timestamp, fps, total, self.frames_per_window)
                frames: List[Keyframe] = []
                for j, (p, t) in enumerate(zip(u.frame_paths, times)):
                    img = cv2.imread(p)
                    h, w = (img.shape[:2] if img is not None else (0, 0))
                    frames.append(Keyframe(f"{aid}#f{int(round(t * 1000)):08d}", min(max(t, u.start_timestamp), u.end_timestamp), p, sha256_file(Path(p)), w, h))
                out.append({"t0": float(u.start_timestamp), "t1": float(u.end_timestamp), "frames": frames, "tool": "src.video_segmenter.VideoSegmenter",
                            "params": {"window_s": self.video_window_s, "overlap_s": self.video_overlap_s, "frames": self.frames_per_window}})
            return out
        step = max(0.5, self.audio_window_s - self.audio_overlap_s)
        t = 0.0
        dur = asset.duration_s
        while t < dur - 1e-6:
            t1 = min(dur, t + self.audio_window_s)
            if t1 - t >= 0.5 or not out:
                out.append({"t0": round(t, 3), "t1": round(t1, 3), "frames": [], "tool": "av_ingest.audio_windows", "params": {"window_s": self.audio_window_s, "overlap_s": self.audio_overlap_s}})
            t += step
            if t1 >= dur:
                break
        return out

    @staticmethod
    def _payload(asset: AVAsset, seg: AVSegment, vectors: Dict[str, Any]) -> Dict[str, Any]:
        asr = " ".join(s.text for s in seg.shadows if s.kind == "asr_transcript")
        return {"item_id": seg.segment_id, "candidate_id": seg.segment_id, "modality": "VIDEO_SEGMENT" if seg.has_video else "AUDIO", "source_id": asset.asset_id, "source_name": Path(asset.path).name,
                "video_id": asset.asset_id, "asset_id": asset.asset_id, "corpus": seg.corpus, "start_timestamp": seg.t0, "end_timestamp": seg.t1,
                "video_path": asset.path if seg.has_video else None, "asset_path": asset.path, "frame_paths": [k.path for k in seg.keyframes], "asr_transcript": asr, "text": seg.text,
                "acl_scope": asset.access.acl_scope, "licence_key": asset.access.licence_key, "rights_status": asset.access.rights_status, "asset_sha256": asset.sha256,
                "native_kind": seg.kind, "vectors": sorted(vectors), "index_version": "av_v1", "schema": "omni.av_evidence/v1"}
