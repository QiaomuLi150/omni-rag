"""The lecture pipeline as a request-scoped service: what ``POST /v1/lecture/ask`` runs.

One shared, read-only core (the isolated local lecture index, the retriever, the reviewed exclusions and approved audio-video windows) and everything that belongs to a request created per request:
its own recording provider (every model call is logged with service, time, status and tokens), its own frame verifier, its own audio-video adapter and its own temporary directory (removed in a
``finally``).  The retrieval, packing, reader, citation and audio-video-safety policies are the pipeline's own (``mvp.Pipeline``, provisional policy); nothing here changes them.

A user image takes part in retrieval (one multimodal embedding of image + text is the query vector of the dense channels) and goes to the reader as its first image.  Typed outcomes keep a
failure apart from a permitted fallback.  Before an answer is returned every delivered timed unit, frame and clip segment is checked once more against the reviewed excluded intervals.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.lectures import avsync, mvp, retriever as rt
from src.lectures import reader as rd
from src.lectures.moments import AssembleConfig  # noqa: F401  (documented default)
from src.lectures.packer import fit_size, image_tokens
from src.lectures.provenance import CorpusManifest
from src.lectures.schema import Kind
from src.security.principals import Principal

QUERY_INSTRUCTION = "Find a lecture segment, board image or notes section that answers the given question."      # = bench.e1_embed.QUERY_INSTRUCTION (a test asserts it)
USER_IMAGE_MAX_SIDE = 768
OUTCOMES = ("ANSWERED_CITED", "ANSWERED_NO_VALID_CITATION", "ABSTAINED_NO_EVIDENCE")             # an unrecovered reader failure is NOT an outcome: it raises ReaderFailed (HTTP 503/504)


class LectureUnavailable(RuntimeError):
    """The service cannot be built or is not enabled: what is missing is in the message."""


class ExclusionViolation(RuntimeError):
    """Something about to be returned (or already sent) overlaps a reviewed excluded interval."""


class ReaderFailed(RuntimeError):
    """The reader could not produce a usable answer and no fallback recovered it: the request fails (the route answers 503, or 504 for a timeout) instead of returning an empty answer with HTTP 200."""

    def __init__(self, failures: List[str], calls_by_service: Dict[str, Any], fallbacks: List[str]):
        super().__init__("the reader could not produce an answer: " + "; ".join(failures)[:300])
        self.failures, self.calls_by_service, self.fallbacks = failures, calls_by_service, fallbacks
        self.timed_out = any("timed out" in f.lower() or "timeout" in f.lower() for f in failures)


class BadUserImage(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


# ---------------------------------------------------------------------------------------------------- call accounting
class CallLog:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, rec: Dict[str, Any]) -> None:
        with self._lock:
            self.calls.append(rec)

    def by_service(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for c in self.calls:
                s = out.setdefault(c["service"], {"calls": 0, "errors": 0, "ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
                s["calls"] += 1
                s["errors"] += int(c["status"] != "ok")
                s["ms"] = round(s["ms"] + c["ms"], 2)
                s["prompt_tokens"] += int(c.get("prompt_tokens") or 0)
                s["completion_tokens"] += int(c.get("completion_tokens") or 0)
        return out


class RecordingProvider:
    """Wraps a provider; logs every call this REQUEST makes (embedding, reasoner), then lets the result or the error through unchanged."""

    def __init__(self, inner: Any, log: CallLog, media_guard: Optional[Callable[[Sequence[Any]], None]] = None):
        self.inner, self.log, self.media_guard = inner, log, media_guard

    def _call(self, service: str, op: str, fn: Callable[[], Any]) -> Any:
        t0 = time.perf_counter()
        try:
            r = fn()
        except Exception as exc:
            self.log.add({"service": service, "op": op, "status": "error", "ms": round((time.perf_counter() - t0) * 1000, 2), "error": f"{type(exc).__name__}: {exc}"[:240]})
            raise
        self.log.add({"service": service, "op": op, "status": "ok", "ms": round((time.perf_counter() - t0) * 1000, 2), "prompt_tokens": getattr(r, "prompt_tokens", None),
                      "completion_tokens": getattr(r, "completion_tokens", None), "finish_reason": getattr(r, "finish_reason", None)})
        return r

    def embed_text(self, texts, instruction=None):
        return self._call("embedding", "embed_text", lambda: self.inner.embed_text(texts, instruction=instruction))

    def embed_multimodal(self, items, instruction=None):
        return self._call("embedding", "embed_multimodal", lambda: self.inner.embed_multimodal(items, instruction=instruction))

    def generate(self, prompt, media=None, max_tokens=512, **kw):
        if self.media_guard is not None and media:
            self.media_guard(media)                           # refuses a frame inside an excluded interval BEFORE the request is built: it never reaches :8003
        return self._call("reasoner", "generate", lambda: self.inner.generate(prompt, media=media, max_tokens=max_tokens, **kw))


class RecordingTransport:
    def __init__(self, inner: Any, log: CallLog):
        self.inner, self.log = inner, log

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            r = self.inner.post(payload)
        except Exception as exc:
            self.log.add({"service": "minicpmo", "op": "chat_completions", "status": "error", "ms": round((time.perf_counter() - t0) * 1000, 2), "error": f"{type(exc).__name__}: {exc}"[:240]})
            raise
        self.log.add({"service": "minicpmo", "op": "chat_completions", "status": "ok", "ms": round((time.perf_counter() - t0) * 1000, 2)})
        return r


# ---------------------------------------------------------------------------------------------------- settings and build
@dataclass
class LectureSettings:
    root: Path
    e1_out: Path
    lectures: Optional[List[str]] = None                     # default: every individually cleared lecture
    workdir_base: Optional[Path] = None
    av_endpoint: Optional[str] = None                        # loopback MiniCPM-o endpoint; None: native audio-video is "not configured" (recorded fallback)
    av_timeout_s: float = 55.0
    verifier: bool = True
    floor: float = 0.8
    text_only: bool = False                                  # the text-only evaluation arm: no keyframe in the index (as REAL-TEXT), no frame verifier, no native audio-video
    audit_dir: Optional[Path] = None                         # raw model outputs + the exact delivered-evidence manifest of every request (access-controlled); None: not stored
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LectureSettings":
        root = os.environ.get("MMR_LECTURE_ROOT", "")
        if not root:
            raise LectureUnavailable("MMR_LECTURE_ROOT is not set")
        root_p = Path(root)
        lectures = [x.strip() for x in os.environ.get("MMR_LECTURE_IDS", "").split(",") if x.strip()] or None
        av = os.environ.get("MMR_LECTURE_AV_ENDPOINT", "").strip() or (os.environ.get("MMR_MINICPMO_BASE_URL", "").split(",")[0].strip() if os.environ.get("MMR_LECTURE_AV", "1") == "1" else "")
        audit = os.environ.get("MMR_LECTURE_AUDIT_DIR", "").strip()
        audit_dir = None if audit.lower() in ("off", "0", "none") else (Path(audit) if audit else root_p / "_audit")
        return cls(root=root_p, audit_dir=audit_dir, text_only=os.environ.get("MMR_LECTURE_TEXT_ONLY", "0") == "1", e1_out=Path(os.environ.get("MMR_LECTURE_E1", str(root_p / "_e1"))), lectures=lectures, workdir_base=Path(os.environ["MMR_LECTURE_TMP"]) if os.environ.get("MMR_LECTURE_TMP") else None,
                   av_endpoint=av or None)


class AuditStore:
    """The raw model outputs and the exact delivered-evidence manifest of every request, kept for later review.  Access-controlled: a private directory (mode 0700) of private files (0600); the content
    (model text, the user's question, hashes of what was delivered) is never returned over HTTP and the default location is inside the git-ignored corpus folder.  A failed write never fails a request."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)

    def write(self, request_id: str, record: Dict[str, Any]) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", request_id or "req")[:64]
        name = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{safe}_{uuid.uuid4().hex[:8]}.json"
        tmp = self.dir / (name + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(record, fh, indent=1, default=str)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.dir / name)
        return name


def load_av_windows(root: Path) -> Dict[str, List[Any]]:
    """``approved_av_windows.json``: ``{lecture_id: [[start_s, end_s], ...]}``, the only intervals a native audio-video clip may come from (restated from the human-approved record by the project owner)."""
    f = Path(root) / "approved_av_windows.json"
    if not f.exists():
        return {}
    return {k: [(float(a), float(b)) for a, b in v] for k, v in json.loads(f.read_text()).items() if not k.startswith("_")}


class LectureService:
    def __init__(self, settings: LectureSettings, provider: Any = None, av_transport: Any = None):
        from bench.lecturebench.staging import StagingIndex

        self.settings = settings
        root = Path(settings.root)
        blockers = mvp.real_omni_blockers(root, settings.e1_out, settings.lectures)
        if blockers:
            raise LectureUnavailable("the lecture service is not available: " + "; ".join(blockers))
        self.exclusions = mvp.lecture_exclusions(root)
        timed = lambda u: u.start_timestamp is not None and u.end_timestamp is not None
        self._tmp_index = Path(tempfile.mkdtemp(prefix="lecture_index_"))
        self.index = StagingIndex.build(root, settings.e1_out, self._tmp_index / "i", exclude=lambda u: (settings.text_only and u.kind == Kind.KEYFRAME)
                                  or (timed(u) and bool(mvp.interval_exclusion(self.exclusions, u.lecture_id, u.start_timestamp, u.end_timestamp))))
        manifest = CorpusManifest.read(root / "manifest.json")
        self.retriever = rt.MomentRetriever(self.index, rt.REAL_OMNI, manifest, floor=settings.floor)
        self.lecture_ids = list(settings.lectures) if settings.lectures else mvp.lecture_clearance(root)[0]
        self.av_windows = load_av_windows(root)
        self.principal = Principal("lecture-service", frozenset({"course:ocw6006s20"}))
        if provider is None:
            from src.gateway.vllm_provider import VLLMProvider

            provider = VLLMProvider(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
                                    max_retries=0, resend_on_500=False)               # one HTTP request per logical call: a failed call is a recorded failure, never a hidden resend
        self.provider = provider
        self.av_transport = None if settings.text_only else av_transport if av_transport is not None else (avsync.HttpTransport(settings.av_endpoint, timeout=settings.av_timeout_s) if settings.av_endpoint else None)
        self.labels = {"retrieval": "real text and frame vectors, isolated local index, real moment assembly", "reader": os.environ.get("GENERATION_MODEL_ID", "Qwen3.8-27B") + " text + frames", "native audio-video": "MiniCPM-o 4.5 (provisional policy, UNVALIDATED)" if self.av_transport else "not configured",
                       "lectures": ", ".join(self.lecture_ids)}
        self.audit = AuditStore(settings.audit_dir) if settings.audit_dir else None
        base = settings.workdir_base or Path(tempfile.gettempdir())
        Path(base).mkdir(parents=True, exist_ok=True)
        self.workdir_base = Path(base)
        self.warm_audio_s: Optional[float] = None
        self.audio_state = "off"
        mode = os.environ.get("MMR_LECTURE_WARM_AUDIO", "background")
        if self.av_transport is not None and mode in ("1", "sync", "background"):
            if mode == "sync":
                self._warm()
            else:                                             # the gateway starts at once; the first audio-video request that arrives before this ends waits in ITS worker thread (never the event loop)
                self.audio_state = "warming"
                threading.Thread(target=self._warm, daemon=True, name="lecture-audio-warm").start()

    def _warm(self) -> None:
        """Decode each served lecture's audio once (about 30 s and 220 MB per hour of lecture); shared and read-only afterwards."""
        t0 = time.perf_counter()
        self.audio_state = "warming"
        try:
            for lec in self.lecture_ids:
                v = Path(self.settings.root) / lec / "lecture.mp4"
                if v.exists():
                    avsync.decode_audio_cached(v)
            self.warm_audio_s = round(time.perf_counter() - t0, 1)
            self.audio_state = "ready"
        except Exception:                                     # a failed warm-up is not fatal: the first audio-video request retries the decode
            self.audio_state = "failed"

    # ------------------------------------------------------------------------------------------------ exclusion guard for media paths
    _FRAME_RE = None

    def media_guard(self, paths: Sequence[Any]) -> None:
        import re

        if LectureService._FRAME_RE is None:
            LectureService._FRAME_RE = re.compile(r"_derived/([^/]+)/frames/kf_(\d{9})")
        for p in paths:
            m = LectureService._FRAME_RE.search(str(p))
            if m:
                t = int(m.group(2)) / 1000.0
                hit = mvp.interval_exclusion(self.exclusions, m.group(1), t - mvp.EXCLUSION_MARGIN_S, t + mvp.EXCLUSION_MARGIN_S)
                if hit:
                    raise ExclusionViolation(f"frame at {t:.1f} s is within the margin of a reviewed excluded interval ({hit}): no request was sent to any model")

    def close(self) -> None:
        try:
            self.index.close()
        finally:
            shutil.rmtree(self._tmp_index, ignore_errors=True)

    # ------------------------------------------------------------------------------------------------ user image
    @staticmethod
    def prepare_user_image(data: bytes, dest: Path) -> Dict[str, Any]:
        """Decode, downscale to at most 768 px on the long side, re-encode as JPEG, write to ``dest``.  What is embedded and sent is this processed image; its token cost is estimated like a frame's."""
        import cv2

        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise BadUserImage("MEDIA_UNREADABLE", "the image could not be decoded")
        h, w = img.shape[:2]
        k = min(1.0, USER_IMAGE_MAX_SIDE / float(max(h, w)))
        if k < 1.0:
            img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise BadUserImage("MEDIA_UNREADABLE", "the image could not be re-encoded")
        jpg = buf.tobytes()
        dest.write_bytes(jpg)
        ph, pw = img.shape[:2]
        fw, fh = fit_size(pw, ph, 1.0)
        return {"path": str(dest), "bytes": jpg, "width": pw, "height": ph, "tokens": int(image_tokens(fw, fh)), "sha256": hashlib.sha256(jpg).hexdigest(), "original_bytes": len(data),
                "original_sha256": hashlib.sha256(data).hexdigest()}

    # ------------------------------------------------------------------------------------------------ the request
    def ask(self, query: str, image: Optional[bytes] = None, request_id: str = "", lectures: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        t_req = time.perf_counter()
        log = CallLog()
        rec = RecordingProvider(self.provider, log, self.media_guard)
        avsync.pop_audio_wait_s()                                   # reset this thread's audio-initialization wait
        workdir = Path(tempfile.mkdtemp(prefix="lec_", dir=str(self.workdir_base)))
        stages: Dict[str, float] = {}
        try:
            user_image = None
            t0 = time.perf_counter()
            if image is not None:
                user_image = self.prepare_user_image(image, workdir / "user_image.jpg")
            use = [l for l in (lectures or self.lecture_ids) if l in self.lecture_ids]
            if not use:
                raise BadUserImage("LECTURE_NOT_SERVED", "none of the requested lectures is served")
            stages["validate"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            if user_image is not None:
                from src.gateway.base import MultimodalInputItem

                vec = rec.embed_multimodal([MultimodalInputItem(text=query, image_bytes=user_image["bytes"], mime_type="image/jpeg")], instruction=QUERY_INSTRUCTION).vectors[0]
            else:
                vec = rec.embed_text([query], instruction=QUERY_INSTRUCTION).vectors[0]
            qvec = np.asarray(vec, dtype=np.float64)
            stages["embed"] = (time.perf_counter() - t0) * 1000
            av = avsync.MiniCPMoAVAdapter(RecordingTransport(self.av_transport, log), simulated=False, real_endpoint=True, layout="per_message") if self.av_transport else None
            verifier = None
            if self.settings.verifier and not self.settings.text_only:
                from src.lectures.visual_first import QwenFrameVerifier

                verifier = QwenFrameVerifier(rec, self.settings.root)
            pipe = mvp.Pipeline(self.retriever, self.settings.root, rd.QwenFramesReader(rec, self.settings.root), self.principal, "REAL-OMNI (lecture service)", self.labels, av, workdir=workdir,
                                verifier=verifier, policy="provisional")
            pipe.exclusions, pipe.av_windows, pipe.lecture_ids = self.exclusions, self.av_windows, use
            try:
                ans = pipe.ask(query, qvec, workdir=workdir / "av", user_image={k: v for k, v in user_image.items() if k != "bytes"} if user_image else None)
            except mvp.ExcludedInterval as exc:               # the pre-inference tripwire: nothing was sent to any model
                raise ExclusionViolation(str(exc)) from exc
            created = sum(1 for p in workdir.rglob("*") if p.is_file())
            audio_wait = avsync.pop_audio_wait_s()
            delivered = self.delivered_manifest(ans)
            audit = self._store_audit(request_id, query, ans, delivered, log, user_image, verifier)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        r = self._response(ans, log, stages, user_image, request_id, t_req, created, removed=not workdir.exists(), delivered=delivered, audit=audit)
        r["audio_init"] = {"state": self.audio_state, "wait_ms": round(audio_wait * 1000, 2), "warmup_s": self.warm_audio_s}
        return r

    # ------------------------------------------------------------------------------------------------ what was actually delivered
    def _file_sha(self, path: str) -> Optional[str]:
        try:
            p = Path(path)
            return hashlib.sha256((p if p.is_absolute() else Path(self.settings.root) / p).read_bytes()).hexdigest()
        except OSError:
            return None

    def delivered_manifest(self, ans: Any) -> Dict[str, Any]:
        """Exactly what reached a model for this answer, as opposed to what was retrieved.  Native audio-video: only the clip (its segments, steps and per-step media hashes); the retrieved transcript and
        notes were not sent.  Text + frames: the units and frames that survived packing (ids, times, content hashes).  ``moments`` are the moments a citation may legitimately name."""
        if ans.av and ans.reader.get("mode") == avsync.AV_JOINT_NATIVE:
            clip = ans.av["clip"]
            segs = [(float(a), float(b)) for a, b in clip["segments"]]
            overlap = sum(max(0.0, min(b, float(clip["moment"][1])) - max(a, float(clip["moment"][0]))) for a, b in segs)
            return {"reader": "native_av", "moments": [clip["moment_id"]] if overlap > 0 else [], "units": [], "frames": [], "segments": clip["segments"], "anchors": clip.get("anchors"),
                    "consistency": clip.get("consistency"), "clip_manifest": ans.av.get("delivered")}
        sent = set(ans.packed.get("units_sent") or [])
        units, moments = [], set()
        for m in _evidence(ans):
            for u in m["units"]:
                if u["unit_id"] in sent:
                    moments.add(m["moment_id"])
                    units.append({"unit_id": u["unit_id"], "kind": u["kind"], "moment": m["moment_id"], "t0": u.get("t0"), "t1": u.get("t1"), "page": u.get("page"),
                                  "text_sha256": hashlib.sha256((u.get("text") or "").encode()).hexdigest()})
        frames = []
        for f in ans.packed.get("frames") or []:
            moments.add(f["moment"])
            frames.append({"unit_id": f["unit_id"], "moment": f["moment"], "t": f["t"], "width": f.get("width"), "height": f.get("height"), "sha256": self._file_sha(f["path"])})
        return {"reader": "qwen_text_frames", "moments": sorted(moments), "units": units, "frames": frames, "segments": None, "anchors": None, "consistency": None, "clip_manifest": None}

    @staticmethod
    def _compact(delivered: Dict[str, Any]) -> Dict[str, Any]:
        """The manifest as returned over HTTP: ids, times and hashes, never raw model text."""
        d = {k: v for k, v in delivered.items() if k != "clip_manifest"}
        cm = delivered.get("clip_manifest")
        d["clip"] = None if not cm else {"steps": len(cm.get("steps") or []), "clip_duration_s": cm.get("clip_duration_s"), "dropped_steps": cm.get("dropped_steps"),
                                         "manifest_sha256": hashlib.sha256(json.dumps(cm, sort_keys=True, default=str).encode()).hexdigest()}
        d["units"] = [u["unit_id"] for u in delivered["units"]]
        d["frames"] = [{"unit_id": f["unit_id"], "t": f["t"], "sha256": f["sha256"]} for f in delivered["frames"]]
        return d

    def _store_audit(self, request_id: str, query: str, ans: Any, delivered: Dict[str, Any], log: "CallLog", user_image: Optional[Dict[str, Any]], verifier: Any) -> Dict[str, Any]:
        if self.audit is None:
            return {"stored": False, "reason": "not configured"}
        try:
            rec = {"request_id": request_id, "query": query, "route": (ans.reader.get("policy") or {}), "answer": ans.answer.get("text"), "citations": ans.answer.get("citations"),
                   "invalid_citations": ans.answer.get("invalid_citations"),
                   "raw_outputs": {"reader": ans.reader.get("raw_output"), "native_av": (ans.av or {}).get("raw_text"), "frame_verifier": getattr(verifier, "last_reply", None)},
                   "delivered_evidence": delivered, "user_image": {k: user_image[k] for k in ("sha256", "original_sha256", "width", "height", "tokens")} if user_image else None,
                   "calls": log.calls}
            return {"stored": True, "id": self.audit.write(request_id, rec)}
        except Exception as exc:                              # never fail the request over a log
            return {"stored": False, "reason": f"{type(exc).__name__}"}

    # ------------------------------------------------------------------------------------------------ response
    def _exclusion_check(self, ans: Any) -> Dict[str, Any]:
        """Everything delivered, once more against the reviewed excluded intervals (the index already omits them: this is the belt to that braces)."""
        checked, hits = 0, []
        sent = set(ans.packed.get("units_sent") or [])
        for m in _evidence(ans):
            for u in m["units"]:
                if u["unit_id"] in sent and u.get("t0") is not None:
                    checked += 1
                    h = mvp.interval_exclusion(self.exclusions, u["lecture_id"], u["t0"], u["t1"])
                    if h:
                        hits.append({"unit": u["unit_id"], "hit": str(h)})
        for f in ans.packed.get("frames") or []:
            checked += 1
            lec = f["unit_id"].split(":")[0]
            h = mvp.interval_exclusion(self.exclusions, lec, f["t"], f["t"])
            if h:
                hits.append({"frame": f["unit_id"], "hit": str(h)})
        if ans.av:
            lec = ans.av["clip"]["moment_id"].split("@")[0]
            for a, b in ans.av["clip"]["segments"]:
                checked += 1
                h = mvp.interval_exclusion(self.exclusions, lec, a, b)
                if h:
                    hits.append({"av_segment": [a, b], "hit": str(h)})
        if hits:
            raise ExclusionViolation(f"delivered material overlaps a reviewed excluded interval: {hits}")
        return {"checked_items": checked, "violations": []}

    def _response(self, ans: Any, log: CallLog, stages: Dict[str, float], user_image: Optional[Dict[str, Any]], request_id: str, t_req: float, created: int, removed: bool,
                  delivered: Optional[Dict[str, Any]] = None, audit: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        a = ans.answer
        exclusion = self._exclusion_check(ans)
        pol = (ans.reader or {}).get("policy") or {}
        failed = ans.reader.get("mode") == "abstained-after-failure"
        if failed:                                              # unrecovered: no usable answer exists, so this is an error response, not a 200 (the route turns it into 503/504)
            raise ReaderFailed(list(pol.get("failures") or ["reader failed"]), log.by_service(), list(pol.get("degraded") or []))
        if a.get("abstained"):
            status, outcome = "ABSTAINED", "ABSTAINED_NO_EVIDENCE"
        elif a.get("citations"):
            status, outcome = "ANSWERED", "ANSWERED_CITED"
        else:
            status, outcome = "ANSWERED", "ANSWERED_NO_VALID_CITATION"
        # permitted fallbacks (the answer is still a real answer, from a named alternative) are kept apart from failures (a call that did not succeed)
        fallbacks = list(pol.get("degraded") or [])
        failures = [f for f in (pol.get("failures") or [])]
        t = ans.timings_ms
        calls = log.calls
        infer_ms = round(sum(c["ms"] for c in calls if c["service"] in ("reasoner", "minicpmo")), 2)
        stage_ms = {"validate": round(stages.get("validate", 0.0), 2), "route": round(t.get("classify", 0.0), 2), "embed": round(stages.get("embed", 0.0), 2),
                    "retrieve": round(max(0.0, t.get("retrieve", 0.0) - t.get("classify", 0.0)), 2), "assemble_pack": round(t.get("pack", 0.0), 2), "infer": round(t.get("infer", 0.0), 2),
                    "model_call": infer_ms, "postprocess": round(t.get("postprocess", 0.0), 2), "total": round((time.perf_counter() - t_req) * 1000, 2)}
        # notes: "retrieve" includes the Qwen frame verification of a visual-first question; "infer" is everything between packing and grounding (the reader or the audio-video request, and for audio-video the
        # clip cutting); "model_call" is the sum of the model-service calls made after embedding (reasoner and MiniCPM-o), whichever stage they fell in
        moments = []
        delivered = delivered if delivered is not None else self.delivered_manifest(ans)
        native = delivered["reader"] == "native_av"
        sent = set() if native else set(ans.packed.get("units_sent") or [])                  # native audio-video: the retrieved units were NOT sent, only the clip was
        for m in _evidence(ans):
            moments.append({"moment_id": m["moment_id"], "t0": m.get("t0"), "t1": m.get("t1"), "standalone_notes": bool(m.get("standalone")), "score": m.get("score"),
                            "units_sent": [{"unit_id": u["unit_id"], "kind": u["kind"], "t0": u.get("t0"), "t1": u.get("t1"), "section_title": u.get("section_title"), "page": u.get("page")} for u in m["units"] if u["unit_id"] in sent]})
        citations = [{"moment_id": c["moment_id"], "lecture_id": c["lecture_id"], "time": c.get("time"), "t0": c.get("t0"), "t1": c.get("t1"), "standalone_notes": bool(c.get("standalone_notes")), "section": c.get("section"),
                      "page": c.get("page"), "delivered": c["moment_id"] in delivered["moments"], "via_time_tag": bool(c.get("via_time_tag")), "av_delivered_segments": c.get("av_delivered_segments"),
                      "sources": [{k: s.get(k) for k in ("unit_id", "kind", "section_title", "page", "t0", "t1", "asset_ids", "source_page", "attribution")} for s in c["sources"]]} for c in a.get("citations", [])]
        repaired = [{k: r.get(k) for k in ("claim", "action", "from", "to")} for r in (a.get("repairs") or [])]
        ui = {k: v for k, v in user_image.items() if k not in ("bytes", "path")} if user_image else None
        if ui is not None:
            ui["delivered_to_reader"] = True
            ui["used_in_retrieval_vector"] = True
        return {"request_id": request_id, "status": status, "outcome": outcome, "answer": a.get("text"), "abstained": bool(a.get("abstained")),
                "route": {"retrieval": next((c for c in ans.retrieval.get("caveats", []) if str(c).startswith("route:")), None), "reader": pol.get("chosen"), "selected_model": pol.get("selected_model"),
                          "mode": ans.reader.get("mode"), "av_policy": "provisional (unvalidated)"},
                "citations": citations, "invalid_citations": a.get("invalid_citations") or [], "uncited_sentences": a.get("uncited_sentences") or [], "repaired_citations_unverified": repaired,
                "claim_status_counts": _counts([c.get("status") for c in a.get("claims", [])]), "grounded_flag_pipeline": a.get("grounded"),
                "evidence": {"moments": moments, "frames_sent": [] if native else [{"unit_id": f["unit_id"], "t": f["t"], "moment": f["moment"]} for f in ans.packed.get("frames") or []],
                             "frames_considered": [{"unit_id": f["unit_id"], "t": f["t"], "moment": f["moment"]} for f in ans.packed.get("frames") or []], "user_image": ui,
                             "dropped": ans.packed.get("dropped"), "truncated_units": ans.packed.get("truncated"), "text_tokens": ans.packed.get("text_tokens"), "image_tokens": ans.packed.get("image_tokens")},
                "modalities": {"delivered": pol.get("delivered_modalities"), "retrieved_but_not_sent": pol.get("retrieved_but_not_sent_to_the_model"), "missing": pol.get("missing_modalities")},
                "fallbacks": fallbacks, "failures": failures,
                "av": None if not ans.av else {"clip": ans.av["clip"], "request": ans.av.get("request"), "citation_resolution": ans.av.get("citation_resolution"), "rejected_citations": ans.av.get("rejected_citations")},
                "delivered_evidence": self._compact(delivered), "audit": audit or {"stored": False, "reason": "not configured"},
                "timings_ms": stage_ms, "calls": calls, "calls_by_service": log.by_service(), "exclusion_check": exclusion,
                "temp_files": {"created": created, "removed": removed}, "factual_correctness": "not assessed (human-only)"}


def _evidence(ans: Any) -> List[Dict[str, Any]]:
    """The retrieved moments of an answer (the retrieval dict names them ``moments`` or ``evidence`` depending on the writer)."""
    return ans.retrieval.get("evidence") or ans.retrieval.get("moments") or []


def _counts(xs: Sequence[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out
