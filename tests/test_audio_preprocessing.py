"""One recording gives one acoustic vector, at ingestion and at query time.

The encoder takes ten seconds.  Its own preprocessing cuts a longer recording at
a random place, so the same file could be indexed, or searched for, as different
audio each time.  These tests run the real feature extractor with a stand-in for
the network weights.
"""

from __future__ import annotations

import wave

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.gateway.native_audio import NativeAudioRetriever, clap_audio_vector, clap_windows  # noqa: E402

RATE = 48_000


class _Processor:
    """What ``ClapProcessor`` does with audio, with its default cropping."""

    def __init__(self):
        self.extractor = transformers.ClapFeatureExtractor(truncation="rand_trunc", max_length_s=10)

    def __call__(self, audio=None, sampling_rate=None, return_tensors=None, **_kwargs):
        return self.extractor(audio, sampling_rate=sampling_rate, return_tensors=return_tensors)


class _Model:
    def get_audio_features(self, input_features=None, **_kwargs):
        return input_features.float().mean(dim=(1, 2))


def _sweep(seconds: float, rate: int = RATE) -> np.ndarray:
    """A rising tone: every ten seconds of it sounds different."""
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * (200 + 100 * t) * t)).astype(np.float32)


def _vector(samples, seed):
    np.random.seed(seed)
    return clap_audio_vector(_Processor(), _Model(), "cpu", samples, RATE).numpy()


def test_the_extractor_alone_reads_a_random_part_of_a_long_recording():
    processor, samples = _Processor(), _sweep(25)
    np.random.seed(0)
    first = processor(audio=samples, sampling_rate=RATE, return_tensors="np")["input_features"]
    np.random.seed(1)
    second = processor(audio=samples, sampling_rate=RATE, return_tensors="np")["input_features"]

    assert not np.array_equal(first, second)


def test_a_long_recording_gives_the_same_vector_every_time():
    samples = _sweep(25)

    assert np.array_equal(_vector(samples, 0), _vector(samples, 1))
    assert np.linalg.norm(_vector(samples, 0)) == pytest.approx(1.0, abs=1e-5)


def test_a_recording_the_encoder_takes_whole_is_embedded_as_before():
    samples, processor, model = _sweep(8), _Processor(), _Model()
    whole = model.get_audio_features(**processor(audio=samples, sampling_rate=RATE, return_tensors="pt"))
    whole = torch.nn.functional.normalize(whole.float(), dim=-1)[0].numpy()

    assert _vector(samples, 0) == pytest.approx(whole, abs=1e-6)


@pytest.mark.parametrize("seconds, pieces", [
    (0.5, [0.5]), (8, [8]), (10, [10]), (25, [10, 10, 5]), (20.5, [10, 10]), (21, [10, 10, 1]),
])
def test_a_recording_is_cut_into_consecutive_pieces(seconds, pieces):
    samples = np.zeros(int(seconds * RATE), np.float32)

    assert [len(piece) / RATE for piece in clap_windows(samples, RATE)] == pieces


def test_ingestion_and_search_by_example_agree_about_a_long_recording(tmp_path, monkeypatch):
    from src.omni.av_wiring import RealAVEmbedders

    samples = _sweep(23)
    path = tmp_path / "long.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((samples * 32767).astype("<i2").tobytes())

    embedders = object.__new__(RealAVEmbedders)
    embedders.calls = {"embed_audio": 0}
    monkeypatch.setattr(embedders, "_clap_ready", lambda: (_Processor(), _Model(), "cpu"), raising=False)

    retriever = NativeAudioRetriever(manifest_path=tmp_path / "none.jsonl")
    retriever._client, retriever._processor, retriever._model, retriever._device = object(), _Processor(), _Model(), "cpu"
    retriever._verified_collections = {retriever.collection}
    searched = []
    monkeypatch.setattr(retriever, "_query", lambda vector, top_k, collection_name=None: searched.append(vector) or [])

    np.random.seed(0)
    stored = embedders.embed_audio(np.round(samples * 32767).astype(np.float32) / 32768, RATE)
    np.random.seed(1)
    retriever.search_audio(str(path))

    assert np.dot(stored, searched[0]) == pytest.approx(1.0, abs=1e-3)
