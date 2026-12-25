"""M14-L offline inventory and actual-route fake-provider validation.

This test intentionally binds the committed catalogue overlay to the already
authenticated local development audio at runtime.  The overlay stores a path
token, so no private machine path is committed.  No model, embedding, CLAP,
Qdrant or shared service is used.
"""

from __future__ import annotations

import base64
import asyncio
import concurrent.futures
import hashlib
import io
import json
import re
import wave
from pathlib import Path

import httpx
import pytest

from bench.omni_av_fakes import EchoReader, FakeEmbedders
from src.omni import question_obs
from src.omni.av_channel import AV, AVChannel, AVCorpus, AVMediaStore
from src.omni.av_contract import validate_all
from src.omni.av_observer import AVObserver
from src.omni.av_store import AVCatalogue
from src.omni.multichannel import MultiChannelRunner, MultiConfig
from src.security.principals import Principal


ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs/sdd/omni/m14/m14_l/selection.json"
CATALOGUE = ROOT / "docs/sdd/omni/m14/m14_l_catalogue"
AUDIO_ROOT = ROOT.parents[2] / "MultiModalRAG/data/benchmarks_universal/phase7a3_clotho_aqa_audio/audio"
CORPUS = "m6_audio"
_PATH_SCRUB = re.compile(r"/mnt/[^\s'\")\]]+|/home/[^\s'\")\]]+")


def _offline_route_scrub(data):
    """Keep the route test independent of api.dependencies' heavyweight import tree.

    ``api.routes.omni.scrub`` delegates to the same recursive path replacement,
    but importing ``api.dependencies`` also imports sentence-transformers in
    this shared environment.  The application route and all provider wiring
    remain real; only this response-scrubbing seam is replaced locally.
    """
    if isinstance(data, dict):
        return {key: _offline_route_scrub(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_offline_route_scrub(value) for value in data]
    if isinstance(data, str):
        return _PATH_SCRUB.sub("[server_path]", data)
    return data


class _InlineExecutor(concurrent.futures.Executor):
    """ASGI-only executor shim; keeps route admission/release observable."""

    def submit(self, fn, /, *args, **kwargs):
        future = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        return None


class FullRecordingQuestionFake:
    def __init__(self, cases):
        self.cases = cases
        self.requests = []

    def __call__(self, prompt: str, wav_b64: str) -> str:
        case = next((c for c in self.cases if c["question"] in prompt), None)
        assert case is not None, "the actual observer did not preserve the frozen question"
        with wave.open(io.BytesIO(base64.b64decode(wav_b64)), "rb") as stream:
            raw = stream.readframes(stream.getnframes())
            self.requests.append(
                {
                    "case_id": case["case_id"],
                    "prompt": prompt,
                    "prompt_mode": question_obs.build_prompt("question_aware", case["question"], 8, "")["prompt_mode"],
                    "sample_rate": stream.getframerate(),
                    "channels": stream.getnchannels(),
                    "sample_width": stream.getsampwidth(),
                    "samples": stream.getnframes(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        return f"- Heard: complete source-bound audio was received\n- Heard: answer: {case['gold_aliases'][0]}"


class NoRetrievalIndex:
    def __init__(self):
        self.search_calls = 0

    def search(self, *args, **kwargs):  # pragma: no cover - any call fails the test
        self.search_calls += 1
        raise AssertionError("M14-L source-bound execution performed retrieval")


@pytest.fixture(scope="module")
def selection():
    return json.loads(SELECTION.read_text())


@pytest.fixture()
def source_stack(tmp_path, selection):
    cat = AVCatalogue(CATALOGUE)
    assert validate_all(cat.assets.values(), cat.segments.values()) == []
    assert len(cat.assets) == len(selection["cases"]) == 6
    assert len(cat.segments) == 6
    for asset in cat.assets.values():
        asset.path = str(AUDIO_ROOT / asset.source["source_filename"])
        assert Path(asset.path).is_file()
    principal = Principal("m14-l-test", frozenset({f"corpus:{CORPUS}"}))
    index = NoRetrievalIndex()
    emb = FakeEmbedders(audio_text=False)
    corpus = AVCorpus(cat, index, AVMediaStore(cat, [AUDIO_ROOT], tmp_path / "media_work"))
    channel = AVChannel({CORPUS: corpus}, lambda: principal, emb)
    audio = FullRecordingQuestionFake(selection["cases"])
    observer = AVObserver(
        {CORPUS: corpus},
        lambda: principal,
        audio_transport=audio,
        observation_mode="question_aware",
        workdir_base=tmp_path,
    )
    reader = EchoReader()
    runner = MultiChannelRunner(
        {AV: channel},
        None,
        reader,
        MultiConfig(
            max_reader_calls=2,
            require_native_observer=True,
            guard_derived_figures=True,
            guard_typed_attribution=True,
        ),
        av_observer=observer,
    )
    return {"selection": selection, "cat": cat, "index": index, "emb": emb, "audio": audio, "reader": reader, "runner": runner}


def test_m14l_overlay_is_source_bound_and_embedding_free(source_stack):
    cat = source_stack["cat"]
    assert all(s.source_bound_only and not s.embeddings for s in cat.segments.values())
    assert all(a.access.acl_scope == f"corpus:{CORPUS}" and a.access.rights_status == "cleared" for a in cat.assets.values())


@pytest.mark.parametrize("case_index", range(6))
def test_m14l_actual_route_uses_complete_question_aware_source(case_index, source_stack, monkeypatch):
    from api.admission import global_admission_controller
    from api.omni_app import create_app
    from api.routes import omni as omni_routes
    from api.routes.omni import MultiExecutor
    from src.lectures.avsync import decode_audio_cached

    case = source_stack["selection"]["cases"][case_index]
    asset = source_stack["cat"].assets[case["asset_id"]]
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(AUDIO_ROOT))
    global_admission_controller.reset()
    monkeypatch.setattr(global_admission_controller, "_executor", _InlineExecutor())
    monkeypatch.setattr(omni_routes, "scrub", _offline_route_scrub)
    executor = MultiExecutor(lambda: source_stack["runner"])
    app = create_app(executors={"multi": executor}, load_env=False)
    try:
        async def request_without_lifespan():
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                return await client.post(
                    "/v1/omni/ask",
                    json={
                        "query": case["question"],
                        "channels": [{"channel": "av", "corpus": CORPUS}],
                        "source_id": case["asset_id"],
                        "segment_id": case["segment_id"],
                    },
                )

        response = asyncio.run(request_without_lifespan())
        assert response.status_code == 200, response.text
        body = response.json()
        native = body["native"]
        assert native["source_binding"] == {"source_id": case["asset_id"], "segment_id": case["segment_id"], "corpus": CORPUS, "no_retrieval": True}
        av = native["channels"]["av"]
        assert av["searched"]["searched"] is False
        assert av["searched"]["source_bound"] is True
        assert av["calls"] == {"embedding": 0, "audio_text_embedding": 0, "qdrant_reads": 0}
        assert source_stack["index"].search_calls == 0
        assert all(v == 0 for k, v in source_stack["emb"].calls.items())
        assert len(source_stack["audio"].requests) == 1
        request = source_stack["audio"].requests[0]
        assert request["case_id"] == case["case_id"]
        assert request["prompt_mode"] == case["prompt_mode"]
        assert case["question"] in request["prompt"]
        decoded = decode_audio_cached(Path(asset.path))
        assert request["sample_rate"] == 16000 and request["channels"] == 1 and request["sample_width"] == 2
        assert request["samples"] == len(decoded)
        assert hashlib.sha256(Path(asset.path).read_bytes()).hexdigest() == case["source_sha256"]
        obs = next(x for x in native["reader_calls"] if x["stage"] == "observer")
        assert obs["clip"]["source_sha256"] == case["source_sha256"]
        assert obs["clip"]["segments"] == [[0.0, case["duration_s"]]]
        assert obs["prompt_mode"] == case["prompt_mode"]
        assert obs["question_result"]["answer"] == case["gold_aliases"][0]
        assert [x["stage"] for x in native["reader_calls"] if x["stage"] in ("observer", "final_reader")] == ["observer", "final_reader"]
        assert len(source_stack["reader"].prompts) == 1
    finally:
        global_admission_controller.reset()
