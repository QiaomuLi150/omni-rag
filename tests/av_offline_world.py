"""Offline stand-ins for searching audio and video collections.

Real ingestion and the real search controller run over an in-memory Qdrant.  The
encoders, the reranker, the reader and the speech recogniser are small
deterministic fakes, so no model and no service is used.  The fakes are only
good enough to rank synthetic material: a tone by its pitch, a picture by its
colour, a passage by the words it shares with the question.
"""

from __future__ import annotations

import hashlib
import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from qdrant_client import QdrantClient, models

from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.request_media import MediaSettings
from src.prototype.av_ingestion import build_av_index
from src.search.corpus_registry import CorpusRegistry

MB = 1024 * 1024
_SILENT = object()  # a recogniser that hears no speech
RATE = 16_000
ALARM, HUM, CHIME, VOICE = 880, 220, 440, 660
_TONE_AXIS = {ALARM: 1, HUM: 2, CHIME: 3, VOICE: 4}
_SOUND_WORDS = {"alarm": 1, "beeping": 1, "humming": 2, "chime": 3}
_COLOURS = {"red": (0, 0, 220), "green": (0, 200, 0), "blue": (220, 0, 0)}  # BGR
_COMMON = {"a", "an", "and", "are", "at", "be", "does", "in", "is", "of", "on", "the", "to", "what", "when", "where"}


def words(text) -> list[str]:
    return re.findall(r"[a-z]+", str(text or "").lower())


def text_vector(text) -> np.ndarray:
    vector = np.zeros(2048, np.float32)
    for word in words(text):
        vector[int(hashlib.sha1(word.encode()).hexdigest()[:8], 16) % 2048] += 1.0
    if not vector.any():
        vector[0] = 1.0
    return vector / np.linalg.norm(vector)


def _axis(index: int) -> np.ndarray:
    vector = np.zeros(512, np.float32)
    vector[index] = 1.0
    return vector


def acoustic_vector(samples, rate) -> np.ndarray:
    """The axis of the loudest pitch, so that a recording matches others of its kind."""
    spectrum = np.abs(np.fft.rfft(np.asarray(samples, np.float64)))
    peak = float(np.argmax(spectrum)) * rate / len(samples)
    return _axis(_TONE_AXIS[min(_TONE_AXIS, key=lambda tone: abs(tone - peak))])


def sound_text_vector(text) -> np.ndarray:
    for word in words(text):
        if word in _SOUND_WORDS:
            return _axis(_SOUND_WORDS[word])
    return _axis(0)


def colour_of(frame_path) -> str:
    mean = cv2.imread(str(frame_path)).reshape(-1, 3).mean(axis=0)
    return min(_COLOURS, key=lambda name: float(np.linalg.norm(mean - np.array(_COLOURS[name]))))


def tone(seconds: float, pitch: int) -> np.ndarray:
    return 0.3 * np.sin(2 * np.pi * pitch * np.arange(int(seconds * RATE)) / RATE)


def write_wav(path: Path, seconds: float, pitch: int) -> Path:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(RATE)
        output.writeframes((tone(seconds, pitch) * 32767).astype("<i2").tobytes())
    return path


def write_video(path: Path, scenes, *, pitch: int | None = None, fps: int = 6) -> Path:
    """An MP4 whose ``scenes`` are (seconds, colour) in order, with a tone as its soundtrack if ``pitch`` is given."""
    import av

    with av.open(str(path), "w") as container:
        picture = container.add_stream("mpeg4", rate=fps)
        picture.width, picture.height, picture.pix_fmt = 64, 48, "yuv420p"
        sound = container.add_stream("aac", rate=RATE, layout="mono") if pitch else None
        for seconds, colour in scenes:
            image = np.full((48, 64, 3), _COLOURS[colour], np.uint8)
            for _ in range(int(seconds * fps)):
                container.mux(picture.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(picture.encode())
        if sound is not None:
            samples = (tone(sum(seconds for seconds, _ in scenes), pitch) * 32767).astype(np.int16)
            for start in range(0, len(samples), 1024):
                block = av.AudioFrame.from_ndarray(samples[start:start + 1024].reshape(1, -1), format="s16", layout="mono")
                block.sample_rate, block.pts = RATE, start
                container.mux(sound.encode(block))
            container.mux(sound.encode())
    return path


class Embedders:
    """The ingestion side of the encoders."""

    models = {"dense_multimodal": "fake-visual", "audio_native": "fake-acoustic"}

    def embed_window(self, frame_paths, text):
        return text_vector(colour_of(frame_paths[0]))

    def embed_audio(self, samples, sample_rate):
        return acoustic_vector(samples, sample_rate)

    def embed_documents(self, texts):
        return [text_vector(text) for text in texts]

    def embed_query(self, text):
        return text_vector(text)

    def embed_audio_text(self, text):
        return sound_text_vector(text)


class Recogniser:
    """Says what ``cues`` lists for a file name; fails on ``fail``, is incomplete on ``partial``."""

    def __init__(self, cues=None, *, fail=(), partial=()):
        self.cues, self.fail, self.partial = dict(cues or {}), set(fail), set(partial)
        self.heard: list[str] = []
        self.last_calls = self.last_failed = 0

    def transcribe(self, path):
        name = Path(path).name
        self.heard.append(name)
        if name in self.fail:
            self.last_calls, self.last_failed = 1, 1
            raise ConnectionError("recogniser unavailable")
        cues = self.cues.get(name, [])
        self.last_calls, self.last_failed = max(1, len(cues)), int(name in self.partial)
        return [dict(cue) for cue in cues]


def cue(start: float, end: float, text: str) -> dict:
    return {"start": start, "end": end, "text": text, "asr_model": "fake-asr", "language": "en"}


class Gateway:
    """Query embedding, reranking and the text/image reader."""

    def __init__(self):
        self.embedded: list[str] = []
        self.generated: list[dict] = []

    def embed_text(self, texts, instruction=None):
        self.embedded += list(texts)
        return SimpleNamespace(vectors=[text_vector(text).tolist() for text in texts])

    def embed_multimodal(self, *_args, **_kwargs):
        raise AssertionError("no test here searches by picture")

    def rerank(self, query, candidates, top_k=None, **_kwargs):
        asked = set(words(query)) - _COMMON
        scored = []
        for candidate in candidates:
            said = set(words(candidate.get("content"))) | set(words(candidate.get("ocr_text")))
            said |= {colour_of(path) for path in candidate.get("frame_paths") or []}
            scored.append(SimpleNamespace(id=candidate["id"], score=len(asked & said) / max(1, len(asked)), metadata={}))
        scored.sort(key=lambda item: -item.score)
        return SimpleNamespace(candidates=scored[:top_k], degraded=False)

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, **_kwargs):
        self.generated.append({"prompt": prompt, "media": list(media or [])})
        return SimpleNamespace(text=_answer(prompt), prompt_tokens=50, completion_tokens=10)


def _answer(prompt: str) -> str:
    tokens = re.findall(r"\[[^\[\]\s]+\]", prompt)
    return f"A supported answer {tokens[0] if tokens else ''}".strip()


class Reader:
    """The audio and video reader.  Keeps what it was given, as it was when it was given it."""

    def __init__(self):
        self.calls: list[dict] = []

    def generate_audio(self, prompt, audio_path=None, **_kwargs):
        self.calls.append({"kind": "audio", "prompt": prompt, "path": audio_path,
                           "sound": sound_in(audio_path) if audio_path else None})
        return {"text": _answer(prompt)}

    def generate_video(self, prompt, video_path=None, **_kwargs):
        self.calls.append({"kind": "video", "prompt": prompt, "path": video_path, "frames": colours_in(video_path)})
        return {"text": _answer(prompt)}


def sound_in(path) -> int:
    """The pitch of a WAV file, to tell which recording was sent."""
    with wave.open(str(path), "rb") as handle:
        samples = np.frombuffer(handle.readframes(handle.getnframes()), "<i2").astype(np.float64)
        rate = handle.getframerate()
    return int(np.argmax(acoustic_vector(samples, rate)))


def colours_in(path) -> list[str]:
    capture = cv2.VideoCapture(str(path))
    found = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        mean = frame.reshape(-1, 3).mean(axis=0)
        found.append(min(_COLOURS, key=lambda name: float(np.linalg.norm(mean - np.array(_COLOURS[name])))))
    capture.release()
    return found


class World:
    """One temporary installation: a registry, a Qdrant, and the corpora built into them."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.client = QdrantClient(":memory:")
        self.registry_path = self.root / "corpus_registry.json"
        self.registry_path.write_text(json.dumps({
            "version": "test", "default_scope": "shared_default",
            "scopes": {"shared_default": {
                "collection_name": "shared_collection", "modality": "text", "dense_vector_name": "dense_multimodal",
                "dense_dim": 2048, "dense_model": "Qwen/Qwen3-VL-Embedding-2B", "request_selectable": True,
                "authorization_mode": "explicit",
            }},
        }), encoding="utf-8")
        self.gateway, self.reader = Gateway(), Reader()

    def scope(self, name: str) -> dict:
        return json.loads(self.registry_path.read_text())["scopes"][name]

    def build(self, scope: str, kind: str, source_dir: Path, recogniser=_SILENT) -> dict:
        """Index ``source_dir``; ``recogniser=None`` leaves the choice to ingestion, as the upload route does."""
        return build_av_index(
            scope=scope, kind=kind, source_dir=source_dir, derived_dir=self.root / "derived" / scope,
            index_root=self.root / "data" / "indices" / f"corpus_{scope}", registry_path=self.registry_path,
            description="Synthetic test media",
            rights={"licence_key": "OWNED", "rights_status": "cleared", "basis": "generated by the test"},
            client=self.client, embedders=Embedders(), transcriber=Recogniser() if recogniser is _SILENT else recogniser,
        )

    def add_text_corpus(self, scope: str, passages, *, role: str = "ingested_corpus") -> None:
        collection = f"corpus_{scope}"
        self.client.create_collection(collection, vectors_config={
            "dense_multimodal": models.VectorParams(size=2048, distance=models.Distance.COSINE)})
        self.client.upsert(collection, points=[
            models.PointStruct(id=number, vector={"dense_multimodal": text_vector(text).tolist()}, payload={
                "item_id": f"{scope}:{number}", "source_id": f"{scope}.txt", "source_name": f"{scope}.txt",
                "text": text, "modality": "TEXT"})
            for number, text in enumerate(passages, start=1)
        ])
        registry = json.loads(self.registry_path.read_text())
        registry["scopes"][scope] = {
            "collection_name": collection, "serving_role": role, "request_selectable": True,
            "authorization_mode": "explicit_scope_only", "modality": "text", "dense_vector_name": "dense_multimodal",
            "dense_dim": 2048, "dense_model": "Qwen/Qwen3-VL-Embedding-2B",
        }
        self.registry_path.write_text(json.dumps(registry), encoding="utf-8")

    def controller(self, monkeypatch) -> ProductionMultimodalController:
        monkeypatch.setenv("MMR_CORPUS_REGISTRY", str(self.registry_path))
        monkeypatch.setenv("MMR_TEMPORAL_HANDOFF_DIR", str(self.root / "excerpts"))
        controller = ProductionMultimodalController(model_gateway=self.gateway, minicpm_client=self.reader)
        controller.corpus_registry = CorpusRegistry.from_file(self.registry_path, root=self.root)
        controller.document_search_engine = SimpleNamespace(client=self.client, _build_filter=lambda _filters: None)
        controller.media_settings = MediaSettings(
            roots=[self.root.resolve()], max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB})
        controller._check_minicpm_ready = lambda: True
        acoustic = NativeAudioRetriever(manifest_path=self.root / "no_manifest.jsonl")
        acoustic._client = self.client
        acoustic.search_text = lambda query, top_k=20, collection_name=None: acoustic._query(
            sound_text_vector(query).tolist(), top_k, collection_name=collection_name)

        def by_example(path, top_k=20, collection_name=None):
            with wave.open(str(path), "rb") as handle:
                samples = np.frombuffer(handle.readframes(handle.getnframes()), "<i2")
                rate = handle.getframerate()
            return acoustic._query(acoustic_vector(samples, rate).tolist(), top_k, collection_name=collection_name)

        acoustic.search_audio = by_example
        controller.native_audio = acoustic
        return controller
