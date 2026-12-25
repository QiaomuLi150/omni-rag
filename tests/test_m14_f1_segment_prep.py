"""M14-F1: the authorized Clotho full-recording segment, offline only.

These tests use the actual ``/v1/omni/ask`` route but replace every downstream
provider with deterministic local stand-ins.  They deliberately do not build
retrieval vectors or call a shared Qdrant/model service.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import wave
from pathlib import Path

import pytest

from bench.omni_av_fakes import EchoReader, FakeEmbedders
from src.omni.av_channel import AV, AVChannel, AVCorpus, AVMediaStore
from src.omni.av_contract import segment_id_for, validate_all
from src.omni.av_observer import AVObserver
from src.omni.av_store import AVCatalogue
from src.omni.multichannel import MultiChannelRunner, MultiConfig
from src.security.principals import Principal


ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "docs/sdd/omni/m14/m14_f1_catalogue"
HISTORICAL = ROOT / "docs/sdd/omni/m6/real/audio/catalogue"
ASSET_ID = "av:5b19a506355fb906"
CORPUS = "m6_audio"
SOURCE_SHA256 = "5b19a506355fb9061664f2314c7c011e53f7179f002acfbde180c8a957c458f7"
FULL_ID = segment_id_for(ASSET_ID, 0.0, 27.655)


class FullRecordingAudioFake:
    """Fake MiniCPM audio endpoint that records the exact received WAV."""

    def __init__(self) -> None:
        self.requests = []

    def __call__(self, prompt: str, wav_b64: str) -> str:
        with wave.open(io.BytesIO(base64.b64decode(wav_b64)), "rb") as stream:
            raw = stream.readframes(stream.getnframes())
            self.requests.append(
                {
                    "prompt": prompt,
                    "sample_rate": stream.getframerate(),
                    "channels": stream.getnchannels(),
                    "sample_width": stream.getsampwidth(),
                    "samples": stream.getnframes(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        return "- Heard: garage door noise [t=0:00]"


class NoRetrievalIndex:
    """A test sentinel: source-bound execution must never call ``search``."""

    def __init__(self) -> None:
        self.search_calls = 0

    def search(self, *args, **kwargs):  # pragma: no cover - any call is a failure
        self.search_calls += 1
        raise AssertionError("source-bound M14-F1 execution performed retrieval")


@pytest.fixture()
def source_stack(tmp_path):
    cat = AVCatalogue(OVERLAY)
    asset = cat.assets[ASSET_ID]
    source = Path(asset.path)
    assert source.is_file()
    principal = Principal("m14-f1-test", frozenset({asset.access.acl_scope}))
    index = NoRetrievalIndex()
    emb = FakeEmbedders(audio_text=False)
    corpus = AVCorpus(cat, index, AVMediaStore(cat, [source.parent], tmp_path / "media_work"))
    channel = AVChannel({CORPUS: corpus}, lambda: principal, emb)
    audio = FullRecordingAudioFake()
    observer = AVObserver({CORPUS: corpus}, lambda: principal, audio_transport=audio, workdir_base=tmp_path)
    reader = EchoReader()
    runner = MultiChannelRunner(
        {AV: channel},
        None,
        reader,
        MultiConfig(require_native_observer=True, guard_derived_figures=True, guard_typed_attribution=True),
        av_observer=observer,
    )
    return {
        "cat": cat,
        "asset": asset,
        "source": source,
        "principal": principal,
        "index": index,
        "emb": emb,
        "audio": audio,
        "reader": reader,
        "runner": runner,
    }


def test_full_recording_segment_is_canonical_authorized_and_preserves_history(source_stack):
    cat = source_stack["cat"]
    asset = source_stack["asset"]
    seg = cat.get_segment(FULL_ID)
    assert validate_all(cat.assets.values(), cat.segments.values()) == []
    assert seg.asset_id == ASSET_ID and (seg.t0, seg.t1) == (0.0, 27.655)
    assert seg.source_bound_only and not seg.embeddings
    assert asset.sha256 == SOURCE_SHA256
    assert asset.bytes == 2_439_212
    assert asset.access.licence_key == "CC0-1.0"
    assert asset.access.acl_scope == "corpus:m6_audio"
    assert "model_processing" in (asset.access.allowed_uses or [])
    assert hashlib.sha256(source_stack["source"].read_bytes()).hexdigest() == SOURCE_SHA256

    historical = AVCatalogue(HISTORICAL)
    historical_ids = [s.segment_id for s in historical.segments.values() if s.asset_id == ASSET_ID]
    overlay_ids = [s.segment_id for s in cat.segments.values() if s.asset_id == ASSET_ID]
    assert overlay_ids[:4] == historical_ids
    assert [cat.segments[sid].to_dict() for sid in historical_ids] == [historical.segments[sid].to_dict() for sid in historical_ids]
    assert overlay_ids[4] == FULL_ID


def test_actual_source_bound_route_reads_full_recording_without_retrieval(source_stack, monkeypatch):
    from api.admission import global_admission_controller
    from api.omni_app import create_app
    from api.routes.omni import MultiExecutor
    from fastapi.testclient import TestClient
    from src.lectures.avsync import decode_audio

    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(source_stack["source"].parent))
    global_admission_controller.reset()
    app = create_app(executors={"multi": MultiExecutor(lambda: source_stack["runner"])}, load_env=False)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/omni/ask",
                json={
                    "query": "what is in this recording?",
                    "channels": [{"channel": "av", "corpus": CORPUS}],
                    "source_id": ASSET_ID,
                    "segment_id": FULL_ID,
                },
            )
            assert response.status_code == 200, response.text
            body = response.json()
            native = body["native"]
            assert native["source_binding"] == {"source_id": ASSET_ID, "segment_id": FULL_ID, "corpus": CORPUS, "no_retrieval": True}
            assert native["channels"]["av"]["searched"]["searched"] is False
            assert native["channels"]["av"]["calls"] == {"embedding": 0, "audio_text_embedding": 0, "qdrant_reads": 0}
            assert source_stack["emb"].calls == {k: 0 for k in source_stack["emb"].calls}
            assert source_stack["index"].search_calls == 0

            assert len(source_stack["audio"].requests) == 1
            sent = source_stack["audio"].requests[0]
            decoded = decode_audio(source_stack["source"])
            assert sent["sample_rate"] == 16_000 and sent["channels"] == 1 and sent["sample_width"] == 2
            assert sent["samples"] == len(decoded)
            assert sent["samples"] / sent["sample_rate"] == pytest.approx(27.6539375, abs=1e-6)
            obs = next(x for x in native["reader_calls"] if x["stage"] == "observer")
            assert obs["clip"]["segments"] == [[0.0, 27.655]]
            assert obs["clip"]["source_sha256"] == SOURCE_SHA256
            assert [x["stage"] for x in native["reader_calls"] if x["stage"] in ("observer", "final_reader")] == ["observer", "final_reader"]
            originals = [x for x in native["manifest"]["entries"] if x["origin"] == "original"]
            derived = [x for x in native["manifest"]["entries"] if x["origin"] == "model_derived"]
            assert len(originals) == 1 and originals[0]["source_id"] == ASSET_ID and originals[0]["locator"]["segment_id"] == FULL_ID
            assert derived and all(x["derived_from"] == [originals[0]["entry_id"]] for x in derived)
    finally:
        global_admission_controller.reset()


def test_source_bound_route_rejects_mismatched_binding_before_fake_inference(source_stack, monkeypatch):
    from api.admission import global_admission_controller
    from api.omni_app import create_app
    from api.routes.omni import MultiExecutor
    from fastapi.testclient import TestClient

    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(source_stack["source"].parent))
    global_admission_controller.reset()
    app = create_app(executors={"multi": MultiExecutor(lambda: source_stack["runner"])}, load_env=False)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/omni/ask",
                json={
                    "query": "what is in this recording?",
                    "channels": [{"channel": "av", "corpus": CORPUS}],
                    "source_id": "av:not-the-selected-source",
                    "segment_id": FULL_ID,
                },
            )
            assert response.status_code == 422
            assert response.json()["error_code"] == "AV_SOURCE_MISMATCH"
            assert not source_stack["audio"].requests
            assert source_stack["emb"].calls == {k: 0 for k in source_stack["emb"].calls}
            assert source_stack["index"].search_calls == 0
    finally:
        global_admission_controller.reset()
