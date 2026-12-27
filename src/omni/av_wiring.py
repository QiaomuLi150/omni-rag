"""Production embedders and app wiring for the generic AV path (M5-A).  Nothing here runs at import time and nothing here is exercised against a live service until an authorised smoke run.

``RealAVEmbedders``  the project's own spaces behind the ``Embedders`` interface of ``src.omni.av_ingest``:
    ``dense_multimodal``  Qwen3-VL-Embedding-2B through the gateway provider.  A text (query or shadows) is embedded with the video corpus instruction of the registry ("Find a video that matches the given
                          description."), exactly as ``p30c_msrvtt_v3`` is queried.  A video window is the sum of two unit vectors, the keyframes' mean and the text shadows' vector, normalised: the recipe the
                          ingester measured for page image+text units (the two separate vectors beat sending image and text together; ``scripts/ingest_corpus._unit_sum``).
    ``audio_native``      CLAP (``laion/clap-htsat-unfused``, local files only, ``MMR_CLAP_DEVICE`` default cpu) as ``src.gateway.native_audio`` loads it, but WITHOUT that class's connection to the shared
                          Qdrant: only the model is loaded here.
``build_av_stack``   reads ``MMR_OMNI_AV_CORPORA`` (``name=directory`` pairs, comma separated; each directory holds a catalogue and a local on-disk index) and ``MMR_OMNI_AV_SCOPES`` (the app principal's scopes;
                     empty = every corpus is refused) and returns ``(AVChannel, AVObserver)``.  The observer's endpoints are ``MMR_OMNI_AV_TRANSPORT_URL`` (MiniCPM-o chat, loopback only) and the MiniCPM-o audio route
                     of ``src.minicpmo_client`` when ``MMR_OMNI_AV_AUDIO=1``; absent endpoints mean the observer reports ``unavailable`` and the runner degrades to text shadows. Production AV observation is question-aware by default; ``MMR_OMNI_AV_OBSERVATION_MODE=descriptive`` remains an explicit legacy override.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.omni.av_channel import AVChannel, AVCorpus, AVMediaStore
from src.omni.av_observer import AVObserver
from src.omni.av_store import AUDIO_DIM, DENSE_DIM, AVCatalogue, AVIndex

logger = logging.getLogger(__name__)
VIDEO_QUERY_INSTRUCTION = "Find a video that matches the given description."        # = the registry's default for video corpora (src.search.corpus_registry.MODALITY_RETRIEVAL_DEFAULTS)
DENSE_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
AUDIO_MODEL = "laion/clap-htsat-unfused"
AUDIO_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
CLAP_SR = 48_000


def _unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else a


class RealAVEmbedders:
    models = {"dense_multimodal": DENSE_MODEL, "audio_native": AUDIO_MODEL}

    def __init__(self, provider: Any, clap_loader: Optional[Callable[[], Tuple[Any, Any, str]]] = None):
        self.provider, self._clap_loader, self._clap = provider, clap_loader or self._load_clap, None
        self._lock = threading.Lock()
        self.calls: Dict[str, int] = {"embed_documents": 0, "embed_query": 0, "embed_window": 0, "embed_audio": 0, "embed_audio_text": 0, "embed_image_query": 0, "embed_frames_query": 0}

    # -- joint text / visual space ---------------------------------------------------------------
    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        """The DOCUMENT form: no task instruction (the video corpora were indexed without one; the registry's instruction applies to queries only)."""
        self.calls["embed_documents"] += 1
        return [_unit(v) for v in self.provider.embed_text(list(texts)).vectors]

    def embed_query(self, text: str) -> np.ndarray:
        self.calls["embed_query"] += 1
        return _unit(self.provider.embed_text([text], instruction=VIDEO_QUERY_INSTRUCTION).vectors[0])

    def embed_window(self, frame_paths: Sequence[str], text: str) -> np.ndarray:
        from src.gateway.base import MultimodalInputItem

        self.calls["embed_window"] += 1
        vis = self.provider.embed_multimodal([MultimodalInputItem(image_path=p) for p in frame_paths]).vectors
        v = _unit(np.mean([_unit(x) for x in vis], axis=0))
        if text.strip():
            v = v + _unit(self.provider.embed_text([text]).vectors[0])                  # document form, as above
        return _unit(v)

    def embed_image_query(self, path: str) -> np.ndarray:
        """A picture as a query, in the joint space of the indexed windows (image only: the same item form a window's frames use)."""
        from src.gateway.base import MultimodalInputItem

        self.calls["embed_image_query"] = self.calls.get("embed_image_query", 0) + 1
        return _unit(self.provider.embed_multimodal([MultimodalInputItem(image_path=str(path))]).vectors[0])

    def embed_frames_query(self, paths: Sequence[str]) -> np.ndarray:
        """A bounded set of frames as ONE request, the mean of their unit vectors (the picture half of a window's recipe)."""
        from src.gateway.base import MultimodalInputItem

        self.calls["embed_frames_query"] = self.calls.get("embed_frames_query", 0) + 1
        vis = self.provider.embed_multimodal([MultimodalInputItem(image_path=str(p)) for p in paths]).vectors
        return _unit(np.mean([_unit(x) for x in vis], axis=0))

    # -- audio space -------------------------------------------------------------------------------
    @staticmethod
    def _load_clap() -> Tuple[Any, Any, str]:
        import torch                                                       # noqa: F401
        from transformers import ClapModel, ClapProcessor

        device = os.environ.get("MMR_CLAP_DEVICE", "cpu")
        proc = ClapProcessor.from_pretrained(AUDIO_MODEL, revision=AUDIO_REVISION, local_files_only=True)
        model = ClapModel.from_pretrained(AUDIO_MODEL, revision=AUDIO_REVISION, local_files_only=True).eval().to(device)
        return proc, model, device

    def _clap_ready(self) -> Tuple[Any, Any, str]:
        with self._lock:
            if self._clap is None:
                self._clap = self._clap_loader()
            return self._clap

    def embed_audio(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch

        from src.gateway.native_audio import _resample_waveform, clap_audio_vector

        self.calls["embed_audio"] += 1
        proc, model, device = self._clap_ready()
        x = _resample_waveform(np.asarray(samples, np.float32), sample_rate, CLAP_SR) if sample_rate != CLAP_SR else np.asarray(samples, np.float32)
        return clap_audio_vector(proc, model, device, x, CLAP_SR).numpy()

    def embed_audio_text(self, text: str) -> np.ndarray:
        import torch

        from src.gateway.native_audio import _feature_tensor

        self.calls["embed_audio_text"] += 1
        proc, model, device = self._clap_ready()
        inputs = {k: v.to(device) for k, v in proc(text=[text], return_tensors="pt", padding=True).items()}
        with torch.inference_mode():
            vec = _feature_tensor(model.get_text_features(**inputs))
            return torch.nn.functional.normalize(vec.float(), p=2, dim=-1)[0].cpu().numpy()


_ASR_LOCK = threading.Lock()


class AsrCallCap(RuntimeError):
    pass


class SrcAudioTranscriber:
    """The project's own MiniCPM-o ASR (``src.audio``: voice-activity spans of at most ``MMR_ASR_WINDOW_SECONDS``, one MiniCPM-o request per span) as a ``Transcriber``, with its model calls COUNTED AND CAPPED.

    * the MiniCPM-o path is called directly, so a failure is a typed error and never a silent Whisper fallback (loading a different model);
    * ``max_model_calls`` bounds the requests one transcription may make (a client wrapper counts each ``generate_audio`` and refuses the next one before it is sent): a question with more speech spans than that fails typed
      instead of making an unbounded number of calls;
    * ``tolerate_failures=True`` (corpus ingestion) keeps what was recognised: a span whose request fails, or that is beyond the cap, is left out and counted in ``last_failed``;
    * ``retry_without_vad=False`` (the module's own advice for recordings treated as evidence); ``last_calls`` says how many requests the last transcription made.
    Timestamps are the module's own chunk spans."""

    producer = "src.audio MiniCPM-o 4.5 ASR (voice-activity spans; one request per span)"

    def __init__(self, max_model_calls: int = 2, tolerate_failures: bool = False):
        self.max_model_calls, self.tolerate_failures = int(max_model_calls), bool(tolerate_failures)
        self.last_calls, self.last_failed = 0, 0

    def transcribe(self, path: str) -> List[Dict[str, Any]]:
        import src.audio as audio

        calls, failed = [0], [0]
        cap, tolerate = self.max_model_calls, self.tolerate_failures

        class Capped:
            def __init__(self, inner: Any):
                self.inner = inner
                self.max_model_calls = cap

            def generate_audio(self, *a: Any, **k: Any) -> Any:
                if calls[0] >= cap:
                    if tolerate:
                        failed[0] += 1
                        return {"text": ""}
                    raise AsrCallCap(f"the transcription would need more than {cap} MiniCPM-o requests; nothing further was sent")
                calls[0] += 1
                try:
                    return self.inner.generate_audio(*a, **k)
                except Exception as exc:
                    if not tolerate:
                        raise
                    failed[0] += 1
                    logger.warning("One span of a recording was not transcribed: %s", type(exc).__name__)
                    return {"text": ""}

        with _ASR_LOCK:                                              # the client factory is module-global: one capped transcription at a time
            orig = audio._minicpm_client
            owner = threading.get_ident()

            def factory(timeout: float) -> Any:                      # a transcription on another thread keeps its own, uncapped client
                return Capped(orig(timeout)) if threading.get_ident() == owner else orig(timeout)

            audio._minicpm_client = factory
            try:
                chunks, _status = audio._transcribe_with_minicpm(path, Path(path).name, False, None)
            finally:
                audio._minicpm_client = orig
                self.last_calls, self.last_failed = calls[0], failed[0]
        cues: List[Dict[str, Any]] = []
        for c in chunks:
            md = getattr(c, "metadata", None) or {}
            if getattr(c, "modality", None) == "audio_transcript" and "start_seconds" in md and "end_seconds" in md and str(getattr(c, "text", "")).strip():       # a "no speech detected" status chunk has no span and is not a cue
                cues.append({"start": float(md["start_seconds"]), "end": float(md["end_seconds"]), "text": c.text, "asr_model": md.get("asr_model"), "language": md.get("language")})
        return cues


def parse_corpora(raw: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for part in (raw or "").split(","):
        if "=" in part:
            name, d = part.split("=", 1)
            if name.strip() and d.strip():
                out[name.strip()] = Path(d.strip())
    return out


def build_av_stack(provider: Any, env: Optional[Dict[str, str]] = None, embedders: Optional[Any] = None, av_transport: Any = None, audio_transport: Optional[Callable[[str, str], str]] = None,
                   roots: Optional[Sequence[Path]] = None) -> Optional[Tuple[AVChannel, AVObserver]]:
    """``None`` when no corpus is configured.  ``embedders`` / transports are injectable (tests); by default the real embedders and the loopback endpoints named by the environment are used."""
    from src.security.principals import Principal

    env = dict(os.environ) if env is None else dict(env)
    corpora_dirs = parse_corpora(env.get("MMR_OMNI_AV_CORPORA", ""))
    if not corpora_dirs:
        return None
    scopes = frozenset(x.strip() for x in env.get("MMR_OMNI_AV_SCOPES", "").split(",") if x.strip())
    principal = Principal("omni-av-app", scopes)                        # empty scopes: allows() is False for every scope, so every corpus is refused (fail closed)
    emb = embedders or RealAVEmbedders(provider)
    corpora: Dict[str, AVCorpus] = {}
    for name, d in corpora_dirs.items():
        cat = AVCatalogue(d / "catalogue", name)
        if not cat.assets:
            continue
        idx = AVIndex.local(f"av_{name.lower().replace('-', '_')}_v1", str(d / "qdrant"))
        corpora[name] = AVCorpus(cat, idx, AVMediaStore(cat, roots, d / "work"))
    if not corpora:
        return None
    if av_transport is None and env.get("MMR_OMNI_AV_TRANSPORT_URL"):
        from src.lectures.avsync import HttpTransport

        av_transport = HttpTransport(env["MMR_OMNI_AV_TRANSPORT_URL"], timeout=float(env.get("MMR_OMNI_AV_TIMEOUT_S", "55")))
    if audio_transport is None and env.get("MMR_OMNI_AV_AUDIO") == "1":
        def audio_transport(prompt: str, b64: str) -> str:                        # noqa: F811
            from src.minicpmo_client import MiniCPMOClient

            return MiniCPMOClient(timeout=55.0).generate_audio(prompt, audio_base64=b64, max_new_tokens=220)["text"]
    timestamped_enabled = env.get("MMR_OMNI_TIMESTAMPED_AUDIO_WINDOWS", "0").strip().lower() in {"1", "true", "yes", "on"}
    timestamped_audio_transport = None
    if timestamped_enabled:
        def timestamped_audio_transport(prompt: str, windows: Any, **generation: Any) -> Dict[str, Any]:  # noqa: F811
            from src.minicpmo_client import MiniCPMOClient

            endpoint = env.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
            return MiniCPMOClient(base_url=endpoint, timeout=55.0).generate_timestamped_audio_windows(prompt, windows, **generation)
    channel = AVChannel(corpora, lambda: principal, emb)
    # Audio-only and joint AV are separate capability paths.  An audio route
    # is still a real native endpoint when no joint transport is configured.
    observation_mode = env.get("MMR_OMNI_AV_OBSERVATION_MODE", "question_aware")
    observer = AVObserver(corpora, lambda: principal, av_transport=av_transport, audio_transport=audio_transport, ablate=env.get("MMR_OMNI_OBSERVER_ABLATE") or None,
                          workdir_base=None, real_endpoint=av_transport is not None or audio_transport is not None, observation_mode=observation_mode,
                          timestamped_audio_transport=timestamped_audio_transport, timestamped_audio_windows=timestamped_enabled)
    return channel, observer
