"""Runtime adapter for the independently certified P29A native-audio index.

The adapter uses only candidate assets and persistent candidate IDs at serving
time.  P29A annotations and query gold are deliberately not loaded here.
"""

from __future__ import annotations

import json
import os
import threading
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from src.search.retrieval_errors import RetrievalUnavailableError


class NativeAudioUnavailable(RuntimeError):
    """Raised when the native-audio capability cannot be used safely."""


class NativeAudioRetriever:
    MODEL_ID = "laion/clap-htsat-unfused"
    MODEL_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
    COLLECTION = "p29a_native_audio_v1"
    SAMPLE_RATE = 48_000

    def __init__(
        self,
        qdrant_url: str = "http://127.0.0.1:6333",
        collection: str = COLLECTION,
        manifest_path: Optional[Path] = None,
    ) -> None:
        self.qdrant_url = qdrant_url
        self.collection = collection
        self.manifest_path = manifest_path or (
            Path(__file__).resolve().parents[2]
            / "reports"
            / "P29A_test_evidence"
            / "candidate_manifests"
            / "clotho_audio_candidates.jsonl"
        )
        self._client = None
        self._processor = None
        self._model = None
        self._device = None
        self._load_lock = threading.Lock()
        self._verified_collections: set[str] = set()
        self._asset_by_candidate: Dict[str, str] = {}
        self._asset_by_filename: Dict[str, str] = {}
        self._load_asset_manifest()

    def _load_asset_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        with self.manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                candidate_id = str(row.get("candidate_id") or "")
                asset_path = str(row.get("asset_path") or "")
                filename = str(row.get("asset_filename") or "")
                if candidate_id and asset_path:
                    self._asset_by_candidate[candidate_id] = asset_path
                if filename and asset_path:
                    self._asset_by_filename[filename] = asset_path

    def _ensure_loaded(self, collection: Optional[str] = None) -> None:
        # Requests run on worker threads; without the lock two first requests
        # would each load the CLAP model.
        with self._load_lock:
            self._ensure_loaded_locked(collection or self.collection)

    def _ensure_loaded_locked(self, collection: str) -> None:
        if self._client is None:
            try:
                from qdrant_client import QdrantClient

                self._client = QdrantClient(url=self.qdrant_url, timeout=30)
            except Exception as exc:  # pragma: no cover - depends on live service
                raise NativeAudioUnavailable(f"native audio collection unavailable: {exc}") from exc
        if collection not in self._verified_collections:
            try:
                self._client.get_collection(collection)
                self._verified_collections.add(collection)
            except Exception as exc:  # pragma: no cover - depends on live service
                raise NativeAudioUnavailable(f"native audio collection unavailable: {exc}") from exc

        if self._model is None:
            try:
                import torch
                from transformers import ClapModel, ClapProcessor

                self._device = os.environ.get("MMR_CLAP_DEVICE", "cpu")
                self._processor = ClapProcessor.from_pretrained(
                    self.MODEL_ID, revision=self.MODEL_REVISION, local_files_only=True,
                )
                self._model = ClapModel.from_pretrained(
                    self.MODEL_ID, revision=self.MODEL_REVISION, local_files_only=True,
                ).eval().to(self._device)
            except Exception as exc:  # pragma: no cover - depends on local model cache
                raise NativeAudioUnavailable(f"native audio CLAP model unavailable: {exc}") from exc

    def search_text(self, query: str, top_k: int = 20, collection_name: Optional[str] = None) -> List[Dict[str, Any]]:
        collection = collection_name or self.collection
        self._ensure_loaded(collection)
        import torch

        inputs = self._processor(text=[query], return_tensors="pt", padding=True)
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.get_text_features(**inputs)
            vector = _feature_tensor(output)
            vector = torch.nn.functional.normalize(vector.float(), p=2, dim=-1)[0].cpu().tolist()
        return self._query(vector, top_k, collection_name=collection)

    def search_audio(self, audio_path: str, top_k: int = 20, collection_name: Optional[str] = None) -> List[Dict[str, Any]]:
        collection = collection_name or self.collection
        self._ensure_loaded(collection)
        import torch

        try:
            samples, sample_rate = _read_wav(Path(audio_path))
        except (wave.Error, EOFError):  # MP3, FLAC, OGG, M4A or floating-point WAV
            from src.lectures.avsync import SR, decode_audio

            samples, sample_rate = decode_audio(Path(audio_path)), SR
        # P29A candidate assets are 44.1 kHz, while CLAP's feature extractor
        # is fixed at 48 kHz.  Passing the source rate through unchanged makes
        # transformers.ClapFeatureExtractor reject every real P29A waveform,
        # causing the controller to silently fall back to the unrelated
        # p28f_audio index.  Resample before feature extraction so waveform
        # queries use the same native CLAP space as text queries.
        if sample_rate != self.SAMPLE_RATE:
            samples = _resample_waveform(samples, sample_rate, self.SAMPLE_RATE)
            sample_rate = self.SAMPLE_RATE
        vector = clap_audio_vector(self._processor, self._model, self._device, samples, sample_rate).tolist()
        return self._query(vector, top_k, collection_name=collection)

    def _query(self, vector: List[float], top_k: int, collection_name: Optional[str] = None) -> List[Dict[str, Any]]:
        collection = collection_name or self.collection
        try:
            response = self._client.query_points(
                collection_name=collection, query=vector, using="audio_native",
                limit=max(1, int(top_k)), with_payload=True, with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalUnavailableError.from_exception(exc, "Qdrant", self.collection) from exc
        rows: List[Dict[str, Any]] = []
        for rank, point in enumerate(getattr(response, "points", response), start=1):
            payload = dict(point.payload or {})
            cid = str(payload.get("candidate_id") or payload.get("item_id") or point.id)
            asset_path = (
                self._asset_by_candidate.get(cid)
                or self._asset_by_filename.get(str(payload.get("asset_filename") or ""))
                or payload.get("audio_path")
                or payload.get("asset_path")
            )
            rows.append({
                "id": cid,
                "candidate_id": cid,
                "source_id": payload.get("asset_filename") or cid,
                "content": None,
                "modality": "AUDIO",
                "audio_path": asset_path,
                "asset_path": asset_path,
                "source_name": payload.get("source_name"),
                "start_timestamp": payload.get("start_timestamp"),
                "end_timestamp": payload.get("end_timestamp"),
                "score": float(point.score),
                "first_stage_rank": rank,
                "first_stage_ranks": {"audio_native": rank},
                "first_stage_scores": {"audio_native": float(point.score)},
                "retrieval_tracks": ["audio_native"],
                "channel": "audio_native",
                "metadata": {
                    "dataset": payload.get("dataset"),
                    "asset_filename": payload.get("asset_filename"),
                    "asset_sha256": payload.get("asset_sha256"),
                    "representation": payload.get("representation"),
                    "native_audio_collection": collection,
                    "start_timestamp": payload.get("start_timestamp"),
                    "end_timestamp": payload.get("end_timestamp"),
                    "asset_sha256": payload.get("asset_sha256"),
                    "audio_sha256": payload.get("audio_sha256"),
                    "corpus_scope": payload.get("corpus_scope"),
                },
            })
        return rows


def _feature_tensor(output: Any):
    for name in ("pooler_output", "audio_embeds", "text_embeds", "last_hidden_state"):
        value = getattr(output, name, None)
        if value is not None:
            if name == "last_hidden_state" and value.ndim == 3:
                value = value.mean(dim=1)
            return value
    if hasattr(output, "shape"):
        return output
    raise TypeError(f"cannot extract CLAP feature tensor from {type(output)!r}")


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        width = handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise NativeAudioUnavailable(f"unsupported WAV sample width: {width}")
    if channels > 1:
        values = values.reshape(-1, channels).mean(axis=1)
    return np.clip(values, -1.0, 1.0), sample_rate


CLAP_INPUT_SECONDS = 10   # the longest input the encoder takes; it crops a longer one at a random place


def clap_windows(samples: np.ndarray, sample_rate: int) -> List[np.ndarray]:
    """Consecutive pieces the encoder takes whole.  A last piece under one second is left out."""
    size = CLAP_INPUT_SECONDS * int(sample_rate)
    pieces = [samples[start:start + size] for start in range(0, max(1, len(samples)), size)]
    if len(pieces) > 1 and len(pieces[-1]) < sample_rate:
        pieces.pop()
    return pieces


def clap_audio_vector(processor: Any, model: Any, device: Any, samples: np.ndarray, sample_rate: int) -> Any:
    """One unit vector for a recording of any length, the same every time.

    A recording of at most ten seconds is embedded as before.  A longer one is
    the mean of its pieces, instead of one randomly chosen ten seconds of it.
    """
    import torch

    inputs = processor(audio=clap_windows(samples, sample_rate), sampling_rate=sample_rate,
                       return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        vectors = _feature_tensor(model.get_audio_features(**inputs)).float()
        vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
        return torch.nn.functional.normalize(vectors.mean(dim=0), p=2, dim=-1).cpu()


def _resample_waveform(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample a mono float waveform without an optional audio dependency.

    The serving environment intentionally does not require scipy/librosa.  A
    linear interpolator is sufficient for the P29A 44.1 kHz -> 48 kHz
    conversion (an upsample), keeps the implementation deterministic, and
    produces the float waveform expected by ClapProcessor.
    """
    source_rate = int(source_rate)
    target_rate = int(target_rate)
    if source_rate <= 0 or target_rate <= 0:
        raise NativeAudioUnavailable(
            f"invalid audio sample rate for resampling: {source_rate} -> {target_rate}"
        )
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == target_rate:
        return values
    if values.size == 0:
        return values.copy()

    target_length = max(1, int(round(values.size * target_rate / source_rate)))
    source_positions = np.linspace(0.0, values.size - 1, num=target_length, dtype=np.float64)
    left = np.floor(source_positions).astype(np.int64)
    right = np.minimum(left + 1, values.size - 1)
    fraction = (source_positions - left).astype(np.float32)
    resampled = values[left] + (values[right] - values[left]) * fraction
    return np.clip(resampled.astype(np.float32), -1.0, 1.0)
