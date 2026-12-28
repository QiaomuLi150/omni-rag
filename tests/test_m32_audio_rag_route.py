"""M32: real /v1/search route with local Qdrant and fake CLAP/MiniCPM."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from api import dependencies
from api.admission import global_admission_controller
from api.main import app
from src.agent.service import SearchAgent
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway import production_controller as controller_module
from src.gateway.native_audio import NativeAudioRetriever
from src.search.corpus_registry import CorpusRegistry
from bench.provider_isolation import (
    ProviderReceiptJournal,
    StrictFakeProvider,
    assert_fake_provider_attached,
    block_network_connections,
)


@pytest.fixture(autouse=True)
def _fake_route_has_no_network_access():
    with block_network_connections() as attempts:
        yield
    assert attempts == [], f"fake M32 route attempted network access: {attempts}"


def _wav(path: Path, tone_hz: int) -> str:
    import math
    import struct

    rate = 16_000
    samples = [int(5000 * math.sin(2 * math.pi * tone_hz * i / rate)) for i in range(rate)]
    path.write_bytes(b"")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _NoOtherProvider:
    def embed_text(self, *args, **kwargs):
        raise AssertionError("native audio retrieval must not call the embedding service")

    def embed_multimodal(self, *args, **kwargs):
        raise AssertionError("native audio retrieval must not call multimodal embedding")

    def rerank(self, *args, **kwargs):
        raise AssertionError("native audio route must not dispatch the Qwen reranker")


class _FakeMiniCPM:
    __omni_fake_provider__ = True

    def __init__(self) -> None:
        self.calls = []

    def generate_audio(self, prompt, *, audio_path=None, max_new_tokens=128, temperature=0.0, **kwargs):
        self.calls.append({
            "prompt": prompt,
            "audio_path": str(audio_path),
            "audio_sha256": hashlib.sha256(Path(audio_path).read_bytes()).hexdigest(),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        })
        tokens = re.findall(r"\[[^\[\]\s]+\]", prompt)
        assert tokens, "the retrieved audio must be represented by an authorized citation token"
        return {"text": f"A steady sound is audible {tokens[-1]}", "model": "fake-minicpm"}


def _build_route(
    tmp_path: Path,
    monkeypatch,
    *,
    target_inside_root: bool = True,
    native_collection: str | None = None,
    serving_role: str = "m32_isolated_test",
):
    scope = "m32_audio_test"
    collection = "m32_test_audio"
    query_path = tmp_path / "query.wav"
    query_hash = _wav(query_path, 440)
    target_root = tmp_path if target_inside_root else tmp_path.parent
    target_path = target_root / "target.wav"
    target_hash = _wav(target_path, 880)
    distractor_path = tmp_path / "distractor.wav"
    distractor_hash = _wav(distractor_path, 220)

    manifest = tmp_path / "candidate_manifest.jsonl"
    rows = [
        {"candidate_id": "m32_target", "asset_path": str(target_path), "asset_filename": "target.wav"},
        {"candidate_id": "m32_distractor", "asset_path": str(distractor_path), "asset_filename": "distractor.wav"},
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    registry_path = tmp_path / "corpus_registry.json"
    registry_path.write_text(json.dumps({
        "version": "m32-test-v1",
        "default_scope": scope,
        "scopes": {scope: {
            "collection_name": collection,
            "collection_alias": None,
            "serving_role": serving_role,
            "request_selectable": True,
            "authorization_mode": "explicit_bounded_evaluation_scope",
            "modality": "audio",
            "dense_vector_name": "audio_native",
            "dense_dim": 512,
            "dense_model": "laion/clap-htsat-unfused",
            "dense_revision": NativeAudioRetriever.MODEL_REVISION,
            "sparse_vector_name": None,
            "bm25_path": None,
            "identity_field": "candidate_id",
            "uses_persistent_engine": False,
            "allow_degraded_fallback": False,
            "required_payload": {},
        }},
    }), encoding="utf-8")

    monkeypatch.setenv("MMR_CORPUS_REGISTRY", str(registry_path))
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))
    monkeypatch.setenv("MMR_NATIVE_AUDIO_COLLECTION", native_collection or collection)
    monkeypatch.delenv("MMR_READER_TYPED_CONTRACT", raising=False)
    monkeypatch.delenv("MMR_READER_ANSWER_CONTRACT", raising=False)
    monkeypatch.delenv("MMR_M18B_EVIDENCE_HANDLES", raising=False)
    monkeypatch.delenv("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", raising=False)

    client = QdrantClient(path=str(tmp_path / "qdrant"))
    client.create_collection(
        collection_name=collection,
        vectors_config={"audio_native": models.VectorParams(size=512, distance=models.Distance.COSINE)},
    )
    target_vec = [1.0] + [0.0] * 511
    distractor_vec = [0.0, 1.0] + [0.0] * 510
    client.upsert(collection_name=collection, points=[
        models.PointStruct(
            id=1,
            vector={"audio_native": target_vec},
            payload={"candidate_id": "m32_target", "asset_filename": "target.wav", "asset_sha256": target_hash,
                     "dataset": "Clotho", "representation": "native_waveform_clap_audio_embedding"},
        ),
        models.PointStruct(
            id=2,
            vector={"audio_native": distractor_vec},
            payload={"candidate_id": "m32_distractor", "asset_filename": "distractor.wav", "asset_sha256": distractor_hash,
                     "dataset": "Clotho", "representation": "native_waveform_clap_audio_embedding"},
        ),
    ])

    fake_minicpm = _FakeMiniCPM()
    receipt_journal = ProviderReceiptJournal(tmp_path / "fake_provider_receipts.jsonl")
    strict_fake = StrictFakeProvider(fake_minicpm, receipt_journal, provider_name="fake.m32.minicpm")
    monkeypatch.setattr("src.gateway.controller_retrieval.PersistentSearchEngine", lambda **_kwargs: object())
    controller = ProductionMultimodalController(
        model_gateway=_NoOtherProvider(),
        minicpm_client=strict_fake,
        max_generation_tokens=128,
        max_model_calls=1,
    )
    assert_fake_provider_attached(controller, strict_fake)
    controller._check_minicpm_ready = lambda: True
    controller.hierarchical_router = None
    controller.corpus_registry = CorpusRegistry.from_file(registry_path, root=controller_module.ROOT)
    retriever = NativeAudioRetriever(collection=native_collection or collection, manifest_path=manifest)
    retriever._client = client
    # Deterministic fake CLAP query vector; the production retriever still
    # executes its Qdrant query and the actual HTTP route/controller pipeline.
    retriever.search_audio = lambda _path, top_k=20: retriever._query(target_vec, top_k)
    retriever.search_text = lambda _query, top_k=20, collection_name=None: retriever._query(
        target_vec, top_k, collection_name=collection_name,
    )
    controller.native_audio = retriever
    monkeypatch.setattr(dependencies, "_agent_instance", SearchAgent.__new__(SearchAgent))
    monkeypatch.setattr(controller_module, "_controller_instance", controller)
    global_admission_controller.reset()
    return query_path, query_hash, target_path, target_hash, fake_minicpm, receipt_journal, client


def test_actual_search_route_delivers_selected_audio_not_the_search_clip(tmp_path, monkeypatch):
    query_path, query_hash, target_path, target_hash, minicpm, receipt_journal, qdrant = _build_route(tmp_path, monkeypatch)
    try:
        with block_network_connections() as attempts, TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is audible?",
                "corpus_scope": "m32_audio_test",
                "audio": str(query_path),
                "filters": {"p30c_task": "native_audio_retrieval"},
                "request_options": {
                    "include_evidence": True,
                    "include_trace": True,
                    "retrieval_k": 2,
                    "max_evidence_segments": 1,
                    "prefer_retrieved_audio_for_reader": True,
                },
            }, headers={"X-Request-ID": "m32-fake-route"})

        assert response.status_code == 200, response.text
        assert attempts == []
        receipt_journal.assert_complete()
        assert len(receipt_journal._events()) == 2
        body = response.json()
        assert body["status"] == "ANSWERED"
        assert body["route"] == "MINICPM_AUDIO"
        assert body["evidence"][0]["candidate_id"] == "m32_target"
        assert body["citations"][0]["candidate_id"] == "m32_target"
        assert body["citations"][0]["citation_valid"] is True
        assert len(minicpm.calls) == 1
        assert minicpm.calls[0]["audio_path"] == str(target_path)
        assert minicpm.calls[0]["audio_sha256"] == target_hash
        assert minicpm.calls[0]["audio_sha256"] != query_hash
        assert "Listen to the recording and answer the question about it." in minicpm.calls[0]["prompt"]
        assert "giving your best judgment" in minicpm.calls[0]["prompt"]
        assert "Do not use the separate audio search cue as answer evidence" in minicpm.calls[0]["prompt"]
        assert "The attached recording is the selected, authorized corpus audio" in minicpm.calls[0]["prompt"]
        assert "You are a multimodal search reasoner" not in minicpm.calls[0]["prompt"]
        assert "If uncertain, say insufficient evidence" not in minicpm.calls[0]["prompt"]
        assert "if it does not establish the answer, abstain" not in minicpm.calls[0]["prompt"]
        assert qdrant.get_collection("m32_test_audio").points_count == 2
    finally:
        qdrant.close()
        global_admission_controller.reset()


def test_text_question_over_audio_corpus_uses_native_retrieval_and_selected_segment(tmp_path, monkeypatch):
    _query_path, _query_hash, target_path, target_hash, minicpm, receipt_journal, qdrant = _build_route(
        tmp_path, monkeypatch, native_collection="p29a_native_audio_v1",
        serving_role="prototype_ingested_corpus",
    )
    try:
        with block_network_connections() as attempts, TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is in the indexed recording?",
                "corpus_scope": "m32_audio_test",
                "request_options": {"include_evidence": True, "include_trace": False},
            }, headers={"X-Request-ID": "m32-audio-text-query"})

        assert response.status_code == 200, response.text
        assert attempts == []
        receipt_journal.assert_complete()
        body = response.json()
        assert body["route"] == "MINICPM_AUDIO"
        assert body["status"] == "ANSWERED"
        assert body["evidence"][0]["candidate_id"] == "m32_target"
        assert len(minicpm.calls) == 1
        assert minicpm.calls[0]["audio_path"] == str(target_path)
        assert minicpm.calls[0]["audio_sha256"] == target_hash
    finally:
        qdrant.close()
        global_admission_controller.reset()


def test_default_request_still_uses_attached_audio(tmp_path, monkeypatch):
    query_path, query_hash, target_path, target_hash, minicpm, receipt_journal, qdrant = _build_route(tmp_path, monkeypatch)
    try:
        with block_network_connections() as attempts, TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is audible?",
                "corpus_scope": "m32_audio_test",
                "audio": str(query_path),
                "filters": {"p30c_task": "native_audio_retrieval"},
                "request_options": {"include_evidence": True, "retrieval_k": 2, "max_evidence_segments": 1},
            }, headers={"X-Request-ID": "m32-default-route"})

        assert response.status_code == 200, response.text
        assert attempts == []
        receipt_journal.assert_complete()
        assert len(receipt_journal._events()) == 2
        assert len(minicpm.calls) == 1
        assert minicpm.calls[0]["audio_path"] == str(query_path)
        assert minicpm.calls[0]["audio_sha256"] == query_hash
        assert minicpm.calls[0]["audio_sha256"] != target_hash
        assert "You are a multimodal search reasoner" in minicpm.calls[0]["prompt"]
        assert "The attached recording is the selected, authorized corpus audio" not in minicpm.calls[0]["prompt"]
        assert target_path.is_file()
    finally:
        qdrant.close()
        global_admission_controller.reset()


def test_retrieved_audio_mode_refuses_an_unapproved_candidate_path(tmp_path, monkeypatch):
    query_path, _query_hash, _target_path, _target_hash, minicpm, receipt_journal, qdrant = _build_route(
        tmp_path, monkeypatch, target_inside_root=False
    )
    try:
        with block_network_connections() as attempts, TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is audible?",
                "corpus_scope": "m32_audio_test",
                "audio": str(query_path),
                "filters": {"p30c_task": "native_audio_retrieval"},
                "request_options": {
                    "include_evidence": True,
                    "retrieval_k": 2,
                    "max_evidence_segments": 1,
                    "prefer_retrieved_audio_for_reader": True,
                },
            }, headers={"X-Request-ID": "m32-no-authorized-reader-audio"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["abstained"] is True
        assert minicpm.calls == []
        assert attempts == []
        receipt_journal.assert_complete()
        assert receipt_journal._events() == []
    finally:
        qdrant.close()
        global_admission_controller.reset()


def test_an_uploaded_recording_searches_the_corpus_and_the_retrieved_one_is_answered_from(tmp_path, monkeypatch):
    query_path, query_hash, target_path, target_hash, minicpm, _journal, qdrant = _build_route(tmp_path, monkeypatch)
    try:
        upload = "data:audio/wav;base64," + base64.b64encode(query_path.read_bytes()).decode()
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is audible?",
                "corpus_scope": "m32_audio_test",
                "audio": upload,
                "request_options": {"include_evidence": True, "prefer_retrieved_audio_for_reader": True},
            }, headers={"X-Request-ID": "m32-uploaded-search"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "ANSWERED"
        assert [c["candidate_id"] for c in body["citations"]] == ["m32_target"]
        assert [call["audio_sha256"] for call in minicpm.calls] == [target_hash]
        assert minicpm.calls[0]["audio_sha256"] != query_hash
        assert body["warnings"] == []
    finally:
        qdrant.close()
        global_admission_controller.reset()


def test_the_response_says_when_a_searched_corpus_did_not_reach_the_reader(tmp_path, monkeypatch):
    query_path, query_hash, _target_path, _target_hash, minicpm, _journal, qdrant = _build_route(tmp_path, monkeypatch)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/search", json={
                "query": "What sound is audible?",
                "corpus_scope": "m32_audio_test",
                "audio": str(query_path),
                "filters": {"p30c_task": "native_audio_retrieval"},
                "request_options": {"include_evidence": True},
            }, headers={"X-Request-ID": "m32-corpus-unused"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert [c["candidate_id"] for c in body["citations"]] == ["user_audio"]
        assert [call["audio_sha256"] for call in minicpm.calls] == [query_hash]
        assert body["warnings"] == [
            "Nothing from corpus 'm32_audio_test' was given to the reader; only the attachment was."
        ]
    finally:
        qdrant.close()
        global_admission_controller.reset()
