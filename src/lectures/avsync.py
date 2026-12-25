"""Synchronized audio-video assembly and the native MiniCPM-o adapter (E3), plus the Qwen transcript-and-frames alternative.

**What "joint audio-video" means here.**  A clip of the lecture is cut into steps of ``step_s`` seconds; for each step the request carries the **frame at the step's middle and the
audio of the same step**, interleaved in time order and tagged with the lecture clock (``[t=0:10]``), so the model receives picture and sound of the same moment together and
the answer can cite times.  The deployed MiniCPM-o server (``deploy/minicpmo45/server.py``) accepts ``text``, ``image_url`` (data URI or a path) and ``audio_url`` (a **local file path
on the server host**) parts in one ``/v1/chat/completions`` message; this adapter builds exactly that.  What is **not** known without a live test: whether the model uses interleaved
frame/audio parts as one synchronized stream (the server does not set the model's ``omni_input`` mode), how many tokens a frame and a second of audio cost, and how it behaves
at the 8,192-token context.  ``FRAME_TOKENS`` and ``AUDIO_TOKENS_PER_S`` were measured offline with the model's own processor (``tests/test_minicpmo_processor_layout.py``); whether the model *uses* the audio is only knowable from a live run, and every result carries ``validated_on_real_endpoint``.

**Transcript plus frames with Qwen** (``build_qwen_tf_request``) is a different mode (``TF_FALLBACK``): the audio is represented by its captions or an ASR transcript, so it is *not* evidence
of native audio-video processing and results from it are labelled so.

Everything here runs offline; ``MockMiniCPMo`` stands in for the endpoint and *checks* what a real one must receive (both modalities, in order, with timestamps).
"""

from __future__ import annotations

import base64
import threading
import io
import json
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONTEXT = 8192
FRAME_TOKENS = 64                  # measured offline with the model's own tokenizer and processor (448 x 252 frame: image_bound spans 64 tokens)
AUDIO_TOKENS_PER_S = 10            # measured the same way (a 1 s segment: audio_bounds spans 10 tokens)
STEP_TOKEN_OVERHEAD = 40           # tag, placeholders and separators: measured about 25 per step, kept conservative
SCAFFOLD_TOKENS = 700
ANSWER_TOKENS = 320
SR = 16000
FRAME_MAX_SIDE = 448

AV_JOINT_NATIVE = "AV_JOINT_NATIVE"
TF_FALLBACK = "TF_FALLBACK"


class AVError(RuntimeError):
    pass


@dataclass
class AVStep:
    t0: float
    t1: float
    frame_path: str
    audio_path: str
    frame_sha: str = ""
    audio_sha: str = ""


@dataclass
class AVClip:
    lecture_id: str
    media_path: str
    t0: float
    t1: float
    step_s: float
    steps: List[AVStep]
    workdir: str
    dropped_steps: List[float] = field(default_factory=list)
    segments: List[Tuple[float, float]] = field(default_factory=list)       # the source intervals the steps were cut from (original lecture time); one contiguous clip has one
    citation_id: Optional[str] = None                                       # the canonical identifier of the evidence moment (made by the application) that the model must cite

    @property
    def tokens(self) -> int:
        return len(self.steps) * step_tokens(self.step_s)

    def step_offsets(self) -> List[float]:
        """Where each step starts inside the clip as the model hears it (seconds from the first step): the clip-relative time axis."""
        out, pos = [], 0.0
        for s in self.steps:
            out.append(round(pos, 3))
            pos += s.t1 - s.t0
        return out

    def duration(self) -> float:
        return round(sum(s.t1 - s.t0 for s in self.steps), 3)

    def manifest(self) -> Dict[str, Any]:
        """Everything actually delivered, with the mapping between the original lecture time and the clip-relative time: per step the source start/end, the time of the frame (the middle of
        the step), the audio interval and the offset inside the clip."""
        return {"lecture_id": self.lecture_id, "media": self.media_path, "t0": self.t0, "t1": self.t1, "step_s": self.step_s, "dropped_steps": self.dropped_steps,
                "segments": [list(x) for x in self.segments] or [[self.t0, self.t1]], "clip_duration_s": self.duration(),
                "steps": [{"t0": s.t0, "t1": s.t1, "frame_time": round((s.t0 + s.t1) / 2.0, 3), "audio_t0": s.t0, "audio_t1": s.t1, "clip_offset": o, "frame": Path(s.frame_path).name,
                           "audio": Path(s.audio_path).name, "frame_sha": s.frame_sha, "audio_sha": s.audio_sha} for s, o in zip(self.steps, self.step_offsets())],
                "estimated_tokens": self.tokens}


def step_tokens(step_s: float) -> int:
    return FRAME_TOKENS + int(round(AUDIO_TOKENS_PER_S * step_s)) + STEP_TOKEN_OVERHEAD


def max_steps(step_s: float, question_tokens: int = 60, context: int = CONTEXT) -> int:
    return max(1, (context - SCAFFOLD_TOKENS - ANSWER_TOKENS - question_tokens) // step_tokens(step_s))


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def decode_audio(path: Path) -> np.ndarray:
    import av

    out: List[np.ndarray] = []
    with av.open(str(path)) as c:
        s = next((x for x in c.streams if x.type == "audio"), None)
        if s is None:
            raise AVError(f"{path} has no audio stream")
        rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for fr in c.decode(s):
            for r in rs.resample(fr):
                out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) / 32768.0 if out else np.zeros(0, np.float32)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


_AUDIO_CACHE: Dict[Any, np.ndarray] = {}
_AUDIO_LOCK = threading.Lock()


def decode_audio_cached(path: Path) -> np.ndarray:
    """``decode_audio`` once per file (keyed by path, size and mtime) and shared by every request: decoding a whole lecture takes about 30 s and 220 MB, so a request must not repeat it.  One decode at a time."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    t0 = time.perf_counter()
    with _AUDIO_LOCK:                                    # callers are worker threads (never the event loop); the first waits for the decode, the others wait for it to finish
        hit = _AUDIO_CACHE.get(key)
        if hit is None:
            hit = decode_audio(p)
            hit.setflags(write=False)                    # shared and read-only: a clip only reads slices of it
            _AUDIO_CACHE.clear()                         # keep at most one lecture's audio resident
            _AUDIO_CACHE[key] = hit
        _TL.wait_s = getattr(_TL, "wait_s", 0.0) + (time.perf_counter() - t0)
        return hit


_TL = threading.local()


def pop_audio_wait_s() -> float:
    """Seconds THIS thread spent waiting for (or doing) the shared audio decode since the last call: the initialization cost a request paid."""
    w = getattr(_TL, "wait_s", 0.0)
    _TL.wait_s = 0.0
    return w


def assemble_clip(video_path: Path, t0: float, t1: float, workdir: Path, lecture_id: str = "", step_s: float = 1.0, question_tokens: int = 60,
                  context: int = CONTEXT, audio: Optional[np.ndarray] = None) -> AVClip:
    """Cut ``[t0, t1)`` of a video into steps; each step gets its middle frame (JPEG, <= 448 px) and its audio (16 kHz mono WAV).  If the clip does not fit the 8,192-token context
    the steps are thinned evenly (never truncated at one end) and the dropped step times are recorded.  A video without an audio stream is an error: that is not joint input."""
    import cv2

    video_path, workdir = Path(video_path), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    audio = decode_audio(video_path) if audio is None else audio
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AVError(f"cannot open {video_path}")
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, cap.get(cv2.CAP_PROP_FPS))
    t0, t1 = max(0.0, t0), min(t1, duration)
    if t1 <= t0:
        raise AVError("empty clip")
    rem = (t1 - t0) % step_s
    if 1e-6 < rem < 0.5 * step_s:                         # a trailing sliver of less than half a step has too little audio to be a step: the clip ends at the last whole step
        t1 -= rem
    starts = [t0 + k * step_s for k in range(int((t1 - t0) // step_s + (1 if (t1 - t0) % step_s > 1e-6 else 0)))]
    keep_n = max_steps(step_s, question_tokens, context)
    dropped: List[float] = []
    if len(starts) > keep_n:
        idx = sorted({int(round(i * (len(starts) - 1) / max(1, keep_n - 1))) for i in range(keep_n)})
        dropped = [s for i, s in enumerate(starts) if i not in set(idx)]
        starts = [starts[i] for i in idx]
    steps: List[AVStep] = []
    try:
        for s in starts:
            e = min(s + step_s, t1)
            cap.set(cv2.CAP_PROP_POS_MSEC, (s + e) / 2 * 1000.0)
            ok, frame = cap.read()
            if not ok:
                raise AVError(f"no frame at {s}")
            h, w = frame.shape[:2]
            k = min(1.0, FRAME_MAX_SIDE / max(h, w))
            if k < 1.0:
                frame = cv2.resize(frame, (int(w * k), int(h * k)))
            fp = workdir / f"f_{int(round(s * 1000)):08d}.jpg"
            cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            chunk = audio[int(s * SR):int(e * SR)]
            if len(chunk) < SR * 0.2:
                raise AVError(f"no audio at {s}")
            ap = workdir / f"a_{int(round(s * 1000)):08d}.wav"
            write_wav(ap, chunk)
            steps.append(AVStep(s, e, str(fp.resolve()), str(ap.resolve()), _sha(fp), _sha(ap)))
    finally:
        cap.release()
    return AVClip(lecture_id, str(video_path), t0, steps[-1].t1 if steps else t1, step_s, steps, str(workdir.resolve()), dropped, [(t0, steps[-1].t1 if steps else t1)])


def assemble_clip_segments(video_path: Path, segments: Sequence[Tuple[float, float]], workdir: Path, lecture_id: str = "", step_s: float = 1.0, question_tokens: int = 60,
                           context: int = CONTEXT) -> AVClip:
    """One clip from several source intervals of the same video, in lecture-time order (for example the speech before and after an excluded interval).  Every step keeps its ORIGINAL lecture
    time (its tag, its frame and its audio come from that second), so nothing is renumbered and an excluded gap stays a gap; the clip-relative offsets are recorded in the manifest.  The
    steps of all segments together must fit the context (the segments are not thinned against each other: choose them to fit)."""
    segments = sorted((float(a), float(b)) for a, b in segments)
    if not segments:
        raise AVError("no segment")
    for (a0, b0), (a1, b1) in zip(segments, segments[1:]):
        if a1 < b0:
            raise AVError("segments overlap")
    audio = decode_audio_cached(video_path)
    parts = [assemble_clip(video_path, a, b, Path(workdir) / f"seg{k}", lecture_id, step_s, question_tokens, context, audio=audio) for k, (a, b) in enumerate(segments)]
    steps = [s for c in parts for s in c.steps]
    if len(steps) > max_steps(step_s, question_tokens, context):
        raise AVError(f"{len(steps)} steps do not fit the context: choose shorter segments")
    return AVClip(lecture_id, str(video_path), parts[0].t0, parts[-1].t1, step_s, steps, str(Path(workdir).resolve()), [d for c in parts for d in c.dropped_steps], [(c.t0, c.t1) for c in parts])


# ---------------------------------------------------------------------------
# native MiniCPM-o request
# ---------------------------------------------------------------------------

def _data_uri(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


INSTRUCTION = ("You are given a lecture excerpt as a sequence of one-second steps. Each step starts with its time tag, then the picture shown at that time, then the sound of the same second. "
               "Use both the pictures and the sound. Answer only from the excerpt, cite the time tags you rely on like [t=0:10], and say so if the excerpt does not contain the answer.")


def instruction_for(clip: "AVClip") -> str:
    """The instruction with a real tag of THIS clip as the citation example (with a placeholder example the model copied it, or counted time from the start of the excerpt), and the statement
    that the tags are the original lecture time."""
    example = f"[t={clock(clip.steps[0].t0)}]" if clip.steps else "[t=10:00]"
    gaps = len(clip.segments) > 1
    if clip.citation_id:
        return ("You are given a lecture excerpt as a sequence of one-second steps" + (" taken from several stretches of the lecture" if gaps else "") + ". Each step starts with a time tag, then the picture shown at that time, then the sound of the same second. "
                "Use both the pictures and the sound. Answer only from the excerpt and say so if it does not contain the answer. Cite the excerpt after each claim with its identifier, copied exactly: "
                f"[{clip.citation_id}]. Do not write time tags or time ranges as citations: the source times of the excerpt are recorded by the application.")
    return ("You are given a lecture excerpt as a sequence of one-second steps" + (" taken from several stretches of the lecture (the time tags jump where material is left out)" if gaps else "")
            + ". Each step starts with its time tag, then the picture shown at that time, then the sound of the same second. The time tags are the ORIGINAL lecture time in minutes:seconds, not time counted from the start of the excerpt. "
            f"Use both the pictures and the sound. Answer only from the excerpt, cite the time tags you rely on exactly as written, like {example}, and say so if the excerpt does not contain the answer.")


LAYOUTS = ("flat", "per_message")


def build_minicpmo_payload(clip: AVClip, question: str, max_tokens: int = ANSWER_TOKENS, layout: str = "flat") -> Dict[str, Any]:
    """A ``/v1/chat/completions`` request: per step ``[t=m:ss]`` + image + audio.  Order and tags are the synchronization.

    ``flat``: all steps in ONE user message.  The model's ``chat()`` merges the audio parts of one message into a single audio stream (``merge_audio_from_same_content``), so the
    per-second interleaving is lost on the audio side.  ``per_message``: one user message per step (tag, image, audio) and the instruction and question in the first and last: audio
    parts of different messages are not merged, so each second's audio stays attached to its frame.  Both use only part types the deployed server handles."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    step_parts = lambda s: [{"type": "text", "text": f"[t={clock(s.t0)}]"}, {"type": "image_url", "image_url": {"url": _data_uri(s.frame_path)}},
                            {"type": "audio_url", "audio_url": {"url": s.audio_path}}]          # the deployed server reads the audio from its own filesystem
    if layout == "flat":
        parts: List[Dict[str, Any]] = [{"type": "text", "text": instruction_for(clip)}]
        for s in clip.steps:
            parts += step_parts(s)
        parts.append({"type": "text", "text": f"Question: {question}"})
        return {"messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": 0.0}
    msgs = []
    for k, s in enumerate(clip.steps):
        content = ([{"type": "text", "text": instruction_for(clip)}] if k == 0 else []) + step_parts(s) + ([{"type": "text", "text": f"Question: {question}"}] if k == len(clip.steps) - 1 else [])
        msgs.append({"role": "user", "content": content})
    return {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0}


class ContractError(AVError):
    pass


def server_contract(server_py: Path) -> Dict[str, Any]:
    """What the deployed MiniCPM-o server accepts, read from its source (offline): the content part types its message formatter handles and the options it forwards to ``MODEL.chat``."""
    import re

    src = Path(server_py).read_text()
    fmt = src[src.index("def _format_chat_messages"):src.index('@app.post("/chat")')]
    types = sorted(set(re.findall(r'ptype == "([a-z_]+)"', fmt)))
    call = src[src.index("MODEL.chat("):src.index("**extra", src.index("MODEL.chat("))]
    forwarded = sorted(set(re.findall(r"(\w+)=", call)))
    return {"part_types": types, "chat_options_forwarded": forwarded, "omni_mode_forwarded": "omni_mode" in forwarded,
            "merge_audio_from_same_content_forwarded": "merge_audio_from_same_content" in forwarded, "video_url_handled": "video_url" in types}


def check_contract(payload: Dict[str, Any], contract: Dict[str, Any]) -> None:
    """Raise ``ContractError`` if the request uses a part type the server would silently drop."""
    used = {p.get("type") for m in payload["messages"] for p in (m["content"] if isinstance(m["content"], list) else [])}
    unsupported = sorted(t for t in used if t not in contract["part_types"])
    if unsupported:
        raise ContractError(f"the deployed server ignores content part type(s) {unsupported}: they would be dropped without an error")


def build_video_url_payload(video_path: str, question: str, max_tokens: int = ANSWER_TOKENS, use_audio: bool = True) -> Dict[str, Any]:
    """The model package's own joint format (``video_url``: frames interleaved with one-second audio segments, built inside the model's utilities).  The deployed server does NOT
    handle this part type (see ``server_contract``): this request is for after the smallest server-side change (``omni_patch.diff``)."""
    return {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": video_path, "use_audio": use_audio}}, {"type": "text", "text": f"{INSTRUCTION}\nQuestion: {question}"}]}],
            "max_tokens": max_tokens, "temperature": 0.0}


def verify_payload(payload: Dict[str, Any], clip: AVClip) -> Dict[str, Any]:
    """Raise ``AVError`` unless the request really carries both modalities for every step, in time order, with its time tag.  Returns the summary the test and the report use."""
    parts = [p for m in payload["messages"] for p in m["content"]]
    tags = [p["text"] for p in parts if p.get("type") == "text" and p["text"].startswith("[t=")]
    imgs = [p for p in parts if p.get("type") == "image_url"]
    auds = [p for p in parts if p.get("type") == "audio_url"]
    if not imgs or not auds:
        raise AVError(f"joint input needs images and audio: {len(imgs)} image(s), {len(auds)} audio part(s)")
    if not (len(tags) == len(imgs) == len(auds) == len(clip.steps)):
        raise AVError(f"{len(tags)} tags, {len(imgs)} images, {len(auds)} audio parts for {len(clip.steps)} steps")
    seq = [p["type"] for p in parts if p["type"] != "text" or p["text"].startswith("[t=")]
    if seq != ["text", "image_url", "audio_url"] * len(clip.steps):
        raise AVError("parts are not interleaved tag, image, audio per step")
    want = [f"[t={clock(s.t0)}]" for s in clip.steps]
    if tags != want:
        raise AVError("time tags do not match the steps")
    if [s.t0 for s in clip.steps] != sorted(s.t0 for s in clip.steps):
        raise AVError("steps are not in time order")
    return {"steps": len(clip.steps), "images": len(imgs), "audio_parts": len(auds), "tags": tags, "estimated_tokens": clip.tokens}


@dataclass
class AVResult:
    text: str
    mode: str
    simulated: bool
    validated_on_real_endpoint: bool
    request: Dict[str, Any]
    latency_s: float
    cited_times: List[float] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)


def cited_times(text: str) -> List[float]:
    import re

    return [int(m.group(1)) * 60 + int(m.group(2)) for m in re.finditer(r"\[t=(\d+):(\d{2})\]", text)]


_TAG_RE = __import__("re").compile(r"\[(?:t=)?(\d+):(\d{2})(?:\s*[-\u2013]\s*(?:t=)?(\d+):(\d{2}))?\]")


def resolve_av_citations(text: str, clip: AVClip, slack_s: float = 0.5) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Make the time tags of an audio-video answer mean original lecture time, or reject them.

    A tag is read on two axes: as ORIGINAL lecture time (it falls inside a stretch the clip delivered) or as time counted from the start of the excerpt (it falls inside the clip's
    duration and maps to one delivered stretch).  If exactly one reading is possible the tag is rewritten as an original-time tag ``[t=m:ss]`` / ``[t=m:ss-m:ss]``; if both are possible
    (ambiguous) or neither (it points at nothing that was delivered) it is left out of the text and returned as rejected, so it can never count as a citation.  Returns
    (new text, one log row per tag, rejected tags)."""
    spans: List[List[float]] = []
    for s in clip.steps:
        if spans and abs(s.t0 - spans[-1][1]) < 1e-6:
            spans[-1][1] = s.t1
        else:
            spans.append([s.t0, s.t1])
    offs = clip.step_offsets()
    total = clip.duration()

    def absolute_ok(a: float, b: float) -> bool:
        return any(x - slack_s <= a and b <= y + slack_s for x, y in spans)

    def to_absolute(r: float) -> Optional[float]:
        for st, o in zip(clip.steps, offs):
            if o - 1e-6 <= r <= o + (st.t1 - st.t0) + 1e-6:
                return st.t0 + (r - o)
        return None

    log: List[Dict[str, Any]] = []
    rejected: List[str] = []

    def one(m):
        a = int(m.group(1)) * 60 + int(m.group(2))
        b = int(m.group(3)) * 60 + int(m.group(4)) if m.group(3) is not None else a
        raw = m.group(0)
        abs_ok = b >= a and absolute_ok(a, b)
        ra, rb = (to_absolute(a), to_absolute(b)) if 0 <= a <= b <= total + slack_s else (None, None)
        rel_ok = ra is not None and rb is not None and absolute_ok(ra, rb)
        if abs_ok and not rel_ok:
            log.append({"tag": raw, "read_as": "original lecture time", "original": [a, b]})
            return raw if raw.startswith("[t=") else raw.replace("[", "[t=", 1)
        if rel_ok and not abs_ok:
            ra, rb = int(round(ra)), int(round(rb))
            new = f"[t={clock(ra)}]" if ra == rb else f"[t={clock(ra)}-{clock(rb)}]"
            log.append({"tag": raw, "read_as": "clip-relative time", "clip_relative": [a, b], "original": [ra, rb], "rewritten": new})
            return new
        why = "ambiguous: it is valid both as original lecture time and as clip-relative time" if abs_ok and rel_ok else "points at nothing that was delivered"
        log.append({"tag": raw, "read_as": None, "rejected": why})
        rejected.append(f"{raw} ({why})")
        return ""

    return _TAG_RE.sub(one, text), log, rejected


class HttpTransport:
    """The real endpoint: loopback only, one POST.  Never constructed by a test or a demo mode that is not REAL-OMNI."""

    def __init__(self, endpoint: str, timeout: float = 120.0):
        host = endpoint.split("//", 1)[-1].split(":")[0].split("/")[0]
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("the MiniCPM-o adapter talks to a loopback endpoint only")
        self.endpoint, self.timeout = endpoint.rstrip("/"), timeout

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import requests

        from src.gateway.minicpm_budget import current_budget, note_model_post
        budget = current_budget()
        def send():
            timeout = self.timeout
            if budget is not None and budget.deadline_at is not None:
                timeout = min(timeout, max(0.001, budget.deadline_at-budget.clock()))
            note_model_post("minicpm")
            r = requests.post(f"{self.endpoint}/v1/chat/completions", json=payload, timeout=timeout)
            if r.status_code != 200:
                raise AVError(f"endpoint answered HTTP {r.status_code}: {r.text[:200]}")
            return r.json()
        return budget.invoke('/v1/chat/completions', send) if budget is not None else send()


class MiniCPMoAVAdapter:
    def __init__(self, transport: Any, simulated: bool, real_endpoint: bool = False, layout: str = "flat"):
        self.transport, self.simulated, self.real_endpoint, self.layout = transport, simulated, real_endpoint, layout

    def answer(self, clip: AVClip, question: str) -> AVResult:
        payload = build_minicpmo_payload(clip, question, layout=self.layout)
        summary = verify_payload(payload, clip)
        t0 = time.time()
        body = self.transport.post(payload)
        choice = body["choices"][0]
        text = choice["message"]["content"]
        return AVResult(text=text, mode=AV_JOINT_NATIVE, simulated=self.simulated, validated_on_real_endpoint=self.real_endpoint and not self.simulated, request=summary,
                        latency_s=round(time.time() - t0, 4), cited_times=cited_times(text),
                        detail={"manifest": clip.manifest(), "finish_reason": choice.get("finish_reason"), "truncated": choice.get("finish_reason") == "length", "max_tokens": payload.get("max_tokens")})


class MockMiniCPMo:
    """A stand-in for the endpoint that *checks* what it receives and answers from what it could perceive.  It decodes every audio part (frequency -> which segment of the synthetic
    lecture is heard) and every image (mean colour as a fingerprint), refuses a request that lacks audio or images or whose parts are out of order, and answers with the segment
    it heard and the time tags it saw.  Its answers are simulated and say nothing about the real model."""

    def __init__(self, segment_of_audio: Optional[Callable[[np.ndarray], int]] = None, delay_s: float = 0.0, fail: Optional[str] = None, require_both: bool = True):
        self.require_both = require_both               # False: accept audio-only and video-only control requests
        self.segment_of_audio = segment_of_audio
        self.delay_s, self.fail = delay_s, fail
        self.requests: List[Dict[str, Any]] = []

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.fail:
            raise AVError(self.fail)
        if self.delay_s:
            time.sleep(self.delay_s)
        parts = [p for m in payload["messages"] for p in m["content"]]
        tags, heard, seen = [], [], 0
        for p in parts:
            if p.get("type") == "text" and p["text"].startswith("[t="):
                tags.append(p["text"])
            elif p.get("type") == "audio_url":
                path = Path(p["audio_url"]["url"])
                if not path.exists():
                    raise AVError(f"audio file not found: {path}")
                with wave.open(str(path)) as w:
                    samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                heard.append(self.segment_of_audio(samples) if self.segment_of_audio else -1)
            elif p.get("type") == "image_url":
                url = p["image_url"]["url"]
                if not url.startswith("data:image"):
                    raise AVError("image part is not a data URI")
                seen += 1
        if (not heard or not seen) if self.require_both else (not heard and not seen):
            raise AVError("request lacks audio or images")
        self.requests.append({"tags": tags, "audio_parts": len(heard), "images": seen, "heard_segments": heard})
        text = f"(simulated) I heard segment {max(set(heard), key=heard.count) if heard else None} over {len(heard)} audio steps and saw {seen} frames: [t={tags[0][3:-1] if tags else '0:00'}]"
        return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"latency_ms": 1.0}}


# ---------------------------------------------------------------------------
# the Qwen alternative: transcript plus frames (NOT joint audio-video)
# ---------------------------------------------------------------------------

def build_qwen_tf_request(frames: Sequence[Tuple[float, str]], transcript: Sequence[Tuple[float, float, str]], question: str, max_tokens: int = ANSWER_TOKENS) -> Dict[str, Any]:
    """Frames (time, path) and timestamped transcript lines as one chat message for the Qwen reader.  Mode ``TF_FALLBACK``: the sound is represented by text, so a correct
    answer from it is not evidence that audio was processed."""
    parts: List[Dict[str, Any]] = []
    for t, path in sorted(frames):
        parts.append({"type": "text", "text": f"[frame at {clock(t)}]"})
        parts.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})
    lines = "\n".join(f"({clock(a)}-{clock(b)}) {text}" for a, b, text in transcript)
    parts.append({"type": "text", "text": f"Transcript of the same excerpt:\n{lines}\n\nAnswer only from the frames and the transcript, cite times like [t=0:10], and say so if they do not contain the answer.\nQuestion: {question}"})
    return {"messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": 0.0, "mode": TF_FALLBACK}
