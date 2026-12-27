"""A request that names a corpus and attaches media searches it, says it cannot, or says nothing came of it.

Fake models and injected retrieval; no service is used.
"""

import base64
import io
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.request_media import MediaSettings
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError

MB = 1024 * 1024


class _Gateway:
    def generate(self, prompt, media=None, **_kwargs):
        return SimpleNamespace(text="It is blue [user_image]", prompt_tokens=1, completion_tokens=1)

    def embed_text(self, *_a, **_k):
        raise AssertionError("retrieval is injected")

    embed_multimodal = rerank = embed_text


class _Reader:
    base_url = "http://minicpm.test.invalid"

    def generate_audio(self, *_a, **_k):
        raise AssertionError("no model is asked")

    generate_video = generate_text = generate_audio


def _scope(modality):
    return {"collection_name": f"corpus_{modality}", "modality": modality, "dense_vector_name": "dense_multimodal",
            "dense_dim": 2048, "dense_model": "Qwen/Qwen3-VL-Embedding-2B", "request_selectable": True,
            "authorization_mode": "explicit"}


def _controller(tmp_path):
    ctrl = ProductionMultimodalController(model_gateway=_Gateway(), minicpm_client=_Reader())
    kinds = ("text", "audio", "video", "image", "visual_document_page")
    ctrl.corpus_registry = CorpusRegistry(
        {"default_scope": "text", "scopes": {kind: _scope(kind) for kind in kinds}}, root=tmp_path)
    ctrl.media_settings = MediaSettings(
        roots=[tmp_path.resolve()], max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB})
    ctrl.attachment_evidence_enabled = True
    ctrl.attachment_corpus_retrieval = "auto"
    ctrl._check_minicpm_ready = lambda: True

    def never(*_a, **_k):
        raise AssertionError("nothing is searched")

    ctrl._retrieve_media_audio_channel = ctrl._retrieve_media_visual_channel = never
    ctrl._retrieve_media_text_channel = ctrl._retrieve_scoped_text_channel = never
    return ctrl


def _image():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _audio():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x10" * 1600)
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("scope, attachment", [
    ("audio", {"image": _image()}),
    ("video", {"audio": _audio()}),
    ("image", {"audio": _audio()}),
    ("visual_document_page", {"audio": _audio()}),
])
def test_a_corpus_the_attachment_cannot_search_is_refused_by_name(tmp_path, scope, attachment):
    with pytest.raises(CorpusScopeError) as refused:
        _controller(tmp_path).execute(query="What is this?", corpus_scope=scope, **attachment)

    assert refused.value.code == "ATTACHMENT_CORPUS_UNSUPPORTED"
    assert f"'{scope}'" in refused.value.message


def test_the_refusal_for_a_recording_corpus_says_how_to_search_it(tmp_path):
    with pytest.raises(CorpusScopeError) as refused:
        _controller(tmp_path).execute(query="What is this?", corpus_scope="audio", audio=_audio())

    assert "prefer_retrieved_audio_for_reader" in refused.value.message


@pytest.mark.parametrize("scope", ["audio", "video"])
def test_the_refusal_comes_before_the_recording_is_transcribed(tmp_path, scope):
    ctrl = _controller(tmp_path)

    def heard(*_a, **_k):
        raise AssertionError("the recording was processed before the request was refused")

    ctrl._inspect_attached_recording = heard

    with pytest.raises(CorpusScopeError):
        ctrl.execute(query="What is this?", corpus_scope=scope, audio=_audio())


def test_named_documents_are_not_silently_dropped_beside_an_attachment(tmp_path):
    with pytest.raises(CorpusScopeError) as refused:
        _controller(tmp_path).execute(query="What is this?", document_ids=["handbook"], image=_image())

    assert refused.value.code == "ATTACHMENT_CORPUS_UNSUPPORTED"
    assert "corpus_scope" in refused.value.message


def test_an_operator_who_turned_corpus_search_off_gets_a_warning_instead(tmp_path):
    ctrl = _controller(tmp_path)
    ctrl.attachment_corpus_retrieval = "never"

    response = ctrl.execute(query="What colour is it?", corpus_scope="text", image=_image())

    assert response.status.value == "ANSWERED"
    assert response.metrics["warnings"] == [
        "Corpus 'text' was not searched: the request was answered from the attachment only."]


def test_an_answer_that_owes_nothing_to_the_searched_corpus_says_so(tmp_path):
    ctrl = _controller(tmp_path)
    ctrl._retrieve_scoped_text_channel = lambda *_a, **_k: []

    response = ctrl.execute(query="What colour is it?", corpus_scope="text", image=_image())

    assert response.status.value == "ANSWERED"
    assert response.metrics["warnings"] == [
        "Nothing from corpus 'text' was given to the reader; only the attachment was."]


def test_an_attachment_alone_raises_no_warning(tmp_path):
    response = _controller(tmp_path).execute(query="What colour is it?", image=_image())

    assert "warnings" not in response.metrics


def test_a_search_recording_that_is_not_wav_is_decoded(tmp_path):
    import av
    import torch

    path = tmp_path / "query.flac"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("flac", rate=16_000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(np.full((1, 4096), 1000, dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 16_000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    seen = {}

    def processor(audio, sampling_rate, **_kwargs):
        seen.update(samples=len(audio[0]), rate=sampling_rate)
        return {}

    retriever = NativeAudioRetriever(manifest_path=tmp_path / "none.jsonl")
    retriever._ensure_loaded = lambda _collection=None: None
    retriever._processor, retriever._device = processor, "cpu"
    retriever._model = SimpleNamespace(get_audio_features=lambda: torch.ones(1, 512))
    retriever._query = lambda vector, top_k, collection_name=None: len(vector)

    assert retriever.search_audio(str(path)) == 512
    assert seen["rate"] == 48_000 and seen["samples"] == 3 * 4096
