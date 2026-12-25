"""CPU stand-ins and synthetic fixtures for the generic audio/video path (M5-A).  No model, no GPU, no service.

``FakeEmbedders``       deterministic vectors in the real dimensions (2048 joint space, 512 audio space) computed from the CONTENT given: text -> hashed stems; keyframes -> a colour histogram; audio -> log-band
                        energy statistics of the waveform.  The joint-space vector of a video window is [text part | picture part], so a text query matches through the shadows and an image query through the
                        pixels; the audio vector depends on the sound itself, so audio->audio retrieval is genuine signal processing.  ``embed_audio_text`` is a small lexicon that stands in for the CLAP text tower
                        (words naming a sound class -> that class's band profile): text->audio retrieval over the synthetic assets tests the plumbing, NOT CLAP's quality.
``ScriptedTranscriber`` returns the timed cues registered for a file name (a stand-in for ASR).
``PerceivingMiniCPMo``  a stand-in AV endpoint that reports what it actually RECEIVES: the dominant frequency and level of each step's audio and the dominant colour of each step's picture, as Heard/Seen
                        lines.  So a test can tell whether the right seconds of the right asset reached the model.
``make_synthetic_corpus`` owner-generated (rights: OWNED) assets with ground truth known to the second: a clip with a red square and a high beep exactly at 4-6 s, a blue clip with a low rumble, a silent
                        green clip (no audio stream), a bird-chirp WAV (chirps at 3-4 s and 9-10 s) and a low-hum WAV.
"""

from __future__ import annotations

import base64
import io
import re
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from bench.omni_multi_fakes import ExtractiveReader
from src.omni import clip_select as cs

SR = 16000
DENSE_DIM, AUDIO_DIM = 2048, 512
TEXT_DIMS, HIST_OFFSET = 1024, 1024
BANDS = 64
EDGES = np.geomspace(50.0, 7800.0, BANDS + 1)
LEXICON = {                                   # stand-in for CLAP's text tower: a word naming a sound class -> (band range, burstiness)
    "beep": ((40, 56), 1.0), "tone": ((40, 56), 1.0), "whistle": ((40, 56), 1.0), "chirp": ((46, 60), 1.0), "bird": ((46, 60), 1.0), "birds": ((46, 60), 1.0), "birdsong": ((46, 60), 1.0),
    "rumble": ((0, 14), 0.0), "hum": ((0, 14), 0.0), "engine": ((0, 14), 0.0), "thunder": ((0, 14), 0.0), "drone": ((0, 14), 0.0)}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Vocabulary:
    """Collision-free bag of words: a stem gets the next free dimension the first time it is SEEN at indexing time; a query stem nobody indexed contributes nothing (as an unseen word does in a bag of words)."""

    def __init__(self) -> None:
        self.index: Dict[str, int] = {}

    def add(self, stem: str) -> Optional[int]:
        if stem not in self.index and len(self.index) < TEXT_DIMS:
            self.index[stem] = len(self.index)
        return self.index.get(stem)


def text_part(text: str, vocab: Optional[Vocabulary] = None, grow: bool = True) -> np.ndarray:
    v = np.zeros(DENSE_DIM, np.float32)
    for s in cs.terms_of(text):
        i = (vocab.add(s) if grow else vocab.index.get(s)) if vocab is not None else None
        if i is not None:
            v[i] += 1.0
    return _unit(v)


def hist_part(frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
    import cv2

    v = np.zeros(DENSE_DIM, np.float32)
    for img in frames_bgr:
        hsv = cv2.cvtColor(cv2.resize(img, (64, 48)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
        v[HIST_OFFSET:HIST_OFFSET + 128] += h / max(1.0, h.sum())
    return _unit(v)


def band_profile(samples: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(samples, np.float32)
    if len(x) < 512:
        x = np.pad(x, (0, 512 - len(x)))
    hop, win = 256, 512
    frames = np.stack([x[i:i + win] * np.hanning(win) for i in range(0, len(x) - win + 1, hop)]) if len(x) >= win else x[None, :win]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    bands = np.stack([spec[:, (freqs >= EDGES[b]) & (freqs < EDGES[b + 1])].sum(axis=1) if ((freqs >= EDGES[b]) & (freqs < EDGES[b + 1])).any() else np.zeros(len(spec)) for b in range(BANDS)], axis=1)
    lg = np.log1p(bands * 1e3)
    v = np.zeros(AUDIO_DIM, np.float32)
    v[:BANDS] = lg.mean(axis=0)
    v[BANDS:2 * BANDS] = lg.std(axis=0)
    return v


class FakeEmbedders:
    models = {"dense_multimodal": "fake:text-hash+colour-hist (stands in for Qwen3-VL-Embedding-2B)", "audio_native": "fake:log-band-statistics (stands in for CLAP)"}

    def __init__(self, audio_text: bool = True) -> None:
        self.calls: Dict[str, int] = {"embed_documents": 0, "embed_query": 0, "embed_window": 0, "embed_audio": 0, "embed_audio_text": 0}
        self.vocab = Vocabulary()
        self.audio_text = audio_text                           # False: the audio text tower has no representation for ANY text (use it on real recordings, where a hand-made lexicon would be a guess)

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        self.calls["embed_documents"] += 1
        return [text_part(t, self.vocab, grow=True) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        self.calls["embed_query"] += 1
        return text_part(text, self.vocab, grow=False)

    def embed_window(self, frame_paths: Sequence[str], text: str) -> np.ndarray:
        import cv2

        self.calls["embed_window"] += 1
        imgs = [cv2.imread(p) for p in frame_paths]
        v = 0.4 * hist_part([i for i in imgs if i is not None]) + (text_part(text, self.vocab, grow=True) if text.strip() else 0.0)
        return _unit(v)

    def embed_image_query(self, image) -> np.ndarray:
        """A picture (a file path, or a BGR array) in the joint space of the windows: its colour histogram."""
        import cv2

        self.calls["embed_image_query"] = self.calls.get("embed_image_query", 0) + 1
        return hist_part([cv2.imread(str(image)) if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__") else image])

    def embed_frames_query(self, paths: Sequence[str]) -> np.ndarray:
        import cv2

        self.calls["embed_frames_query"] = self.calls.get("embed_frames_query", 0) + 1
        return hist_part([cv2.imread(str(p)) for p in paths])

    def embed_audio(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        self.calls["embed_audio"] += 1
        return _unit(band_profile(samples, sample_rate) - 0.0)

    def embed_audio_text(self, text: str) -> Optional[np.ndarray]:
        """A vocabulary of sound words (matched on their first five letters).  A text with none of them has NO audio-space representation: ``None`` (the channel then does not search that space).  A real CLAP
        text tower always returns a vector, so a real corpus gets an audio ranking for every query; whether that helps or hurts a non-sound query is what the authorised smoke must measure."""
        self.calls["embed_audio_text"] += 1
        if not self.audio_text:
            return None
        v = np.zeros(AUDIO_DIM, np.float32)
        hit = False
        for w in re.findall(r"[a-z]+", text.lower()):
            key = next((k for k in LEXICON if len(w) >= 4 and w[:5] == k[:5]), None)
            if key:
                (a, b), burst = LEXICON[key]
                v[a:b] += 3.0
                v[BANDS + a:BANDS + b] += 2.0 * burst
                hit = True
        return _unit(v) if hit else None


class ScriptedTranscriber:
    producer = "scripted ASR stand-in"

    def __init__(self, by_name: Dict[str, List[Dict[str, Any]]]):
        self.by_name, self.calls = by_name, 0

    def transcribe(self, path: str) -> List[Dict[str, Any]]:
        self.calls += 1
        return list(self.by_name.get(Path(path).name, []))


# ------------------------------------------------------------------------------------------------- what the stand-in endpoint perceives
def _dominant(samples: np.ndarray, sr: int) -> Dict[str, float]:
    if len(samples) < 64:
        return {"rms": 0.0, "freq": 0.0}
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return {"rms": rms, "freq": float(np.fft.rfftfreq(len(samples), 1.0 / sr)[int(np.argmax(spec[1:])) + 1])}


def _colour_name(img_bgr: np.ndarray) -> str:
    b, g, r = img_bgr.reshape(-1, 3).mean(axis=0)
    px = img_bgr.reshape(-1, 3).astype(float)
    red = float(np.mean((px[:, 2] > 150) & (px[:, 1] < 90) & (px[:, 0] < 90)))
    if red > 0.03:
        return "a red square on a grey background"
    if b > r + 40 and b > g + 40:
        return "a blue frame"
    if g > r + 40 and g > b + 40:
        return "a green frame"
    return "a plain grey frame"


def sound_name(freq: float, rms: float) -> Optional[str]:
    if rms < 0.01:
        return None
    return "a high-pitched beep" if freq > 600 else "a low rumble" if freq < 200 else "a mid-range tone"


class PerceivingMiniCPMo:
    """Transport for the joint request: reports Heard/Seen per distinct observation from the audio and pictures it was sent, and records what it received (the test reads ``requests``)."""

    def __init__(self, bad_seen: Optional[str] = None):
        self.requests: List[Dict[str, Any]] = []
        self.bad_seen = bad_seen                                   # a deliberately wrong picture line (to test that the original frames, not this line, carry the visual evidence)

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import cv2

        parts = [p for m in payload["messages"] for p in m["content"]]
        steps, tags = [], []
        pending: Dict[str, Any] = {}
        for p in parts:
            if p.get("type") == "text" and p["text"].startswith("[t="):
                mm = re.match(r"\[t=(\d+):(\d+)\]", p["text"])
                pending = {"tag_s": int(mm.group(1)) * 60 + int(mm.group(2))}
                tags.append(pending["tag_s"])
            elif p.get("type") == "image_url":
                raw = base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
                pending["colour"] = _colour_name(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
            elif p.get("type") == "audio_url":
                with wave.open(p["audio_url"]["url"]) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    pending.update(_dominant(x, w.getframerate()))
                steps.append(pending)
        self.requests.append({"tags": tags, "steps": steps, "prompt": parts[-1].get("text", "") if parts else ""})
        lines, said = [], set()
        for s in steps:
            snd = sound_name(s["freq"], s["rms"])
            if snd and snd not in said:
                said.add(snd)
                lines.append(f"- Heard: {snd} [t={s['tag_s'] // 60}:{s['tag_s'] % 60:02d}]")
        seen = []
        for s in steps:
            if s["colour"] not in seen:
                seen.append(s["colour"])
        for c in seen:
            lines.append(f"- Seen: {self.bad_seen or c} [t={steps[0]['tag_s'] // 60}:{steps[0]['tag_s'] % 60:02d}]")
        if not lines:
            lines = ["- Heard: nothing [t=0:00]"]
        return {"choices": [{"message": {"role": "assistant", "content": "\n".join(lines)}, "finish_reason": "stop"}], "usage": {}}


class PerceivingAudioTransport:
    """Callable ``(prompt, wav_b64) -> text`` for the audio route: reports the sounds it received (chirp bursts and hum) from the actual samples."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []

    def __call__(self, prompt: str, wav_b64: str) -> str:
        with wave.open(io.BytesIO(base64.b64decode(wav_b64))) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            sr = w.getframerate()
        sec = [_dominant(x[i * sr:(i + 1) * sr], sr) for i in range(max(1, len(x) // sr))]
        self.requests.append({"prompt": prompt, "seconds": len(sec), "samples": int(len(x)), "per_second": sec})
        names = []
        for s in sec:
            n = sound_name(s["freq"], s["rms"])
            if n and n not in names:
                names.append(n)
        return "\n".join(f"- Heard: {n}" for n in names) or "- Heard: nothing"


# ------------------------------------------------------------------------------------------------- synthetic assets with known ground truth
def _wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _tone(f: float, dur: float, amp: float = 0.4, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _mux(frames: List[np.ndarray], fps: int, wav: Optional[Path], out: Path, work: Path) -> None:
    import cv2
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    silent = work / (out.stem + "_v.mp4")
    vw = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent)] + (["-i", str(wav), "-c:a", "aac", "-shortest"] if wav else []) + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-300:])


def make_synthetic_corpus(root: Path) -> Dict[str, Path]:
    """Writes the five assets under ``root`` and returns name -> path.  Ground truth (seconds on the asset clock):
    ``beep_red.mp4``   12 s, 10 fps, 320x240: grey, a RED SQUARE exactly at 4-6 s; audio: quiet 110 Hz hum, a 1760 Hz BEEP exactly at 4-6 s
    ``rumble_blue.mp4`` 10 s: blue frames; audio: 80 Hz rumble throughout
    ``silent_green.mp4`` 8 s: green frames, NO audio stream
    ``birdsong.wav``    14 s: silence with 3 kHz chirps at 3-4 s and 9-10 s
    ``hum.wav``         12 s: a steady 100 Hz hum"""
    root.mkdir(parents=True, exist_ok=True)
    work = root / "_work"
    work.mkdir(exist_ok=True)
    fps = 10
    out: Dict[str, Path] = {}

    def frames(n: int, fn) -> List[np.ndarray]:
        return [fn(i / fps) for i in range(n)]

    def grey_with_square(t: float) -> np.ndarray:
        img = np.full((240, 320, 3), 128, np.uint8)
        if 4.0 <= t < 6.0:
            img[80:160, 120:200] = (0, 0, 220)                      # BGR red
        return img

    a = _tone(110, 12, 0.03)
    a[int(4 * SR):int(6 * SR)] += _tone(1760, 2, 0.5)
    _wav(work / "beep_red.wav", a)
    _mux(frames(12 * fps, grey_with_square), fps, work / "beep_red.wav", root / "beep_red.mp4", work)
    out["beep_red.mp4"] = root / "beep_red.mp4"

    _wav(work / "rumble_blue.wav", _tone(80, 10, 0.5))
    _mux(frames(10 * fps, lambda t: np.full((240, 320, 3), (200, 60, 30), np.uint8)), fps, work / "rumble_blue.wav", root / "rumble_blue.mp4", work)
    out["rumble_blue.mp4"] = root / "rumble_blue.mp4"

    _mux(frames(8 * fps, lambda t: np.full((240, 320, 3), (40, 180, 40), np.uint8)), fps, None, root / "silent_green.mp4", work)
    out["silent_green.mp4"] = root / "silent_green.mp4"

    b = np.zeros(14 * SR, np.float32)
    for s in (3, 9):
        b[s * SR:(s + 1) * SR] += _tone(3000, 1, 0.5)
    _wav(root / "birdsong.wav", b)
    out["birdsong.wav"] = root / "birdsong.wav"
    _wav(root / "hum.wav", _tone(100, 12, 0.5))
    out["hum.wav"] = root / "hum.wav"
    return out


class EchoReader(ExtractiveReader):
    """Quotes every block that shares words with the question (also AUTOMATIC TRANSCRIPT) and records the images it was given."""

    def __init__(self):
        super().__init__()
        self.media_seen = []

    def read(self, prompt, media=None):
        self.media_seen.append(list(media or []))
        q = set(re.findall(r"[a-z]{4,}", re.search(r"Question: (.*)\n", prompt).group(1).lower()))
        out = []
        for m in re.finditer(r"^(SOURCE TEXT|OBSERVATION|AUTOMATIC TRANSCRIPT) \[([^\]]+)\][^\n]*?: (.*?)(?=\n\n|\Z)", prompt, re.M | re.S):
            kind, bid, body = m.groups()
            if q & set(re.findall(r"[a-z]{4,}", body.lower())):
                out.append(("The recording was observed to show or say: " if kind == "OBSERVATION" else "The automatic transcript says: " if kind == "AUTOMATIC TRANSCRIPT" else "") + " ".join(body.split())[:300] + f" [{bid}]")
        self.prompts.append(prompt)
        return {"text": " ".join(out) or "The evidence does not answer the question.", "model": "echo-fake", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}
