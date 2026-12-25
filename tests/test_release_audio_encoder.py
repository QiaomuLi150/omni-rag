"""An audio scope is queried only if it declares the encoder that serves the query."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError

CONFIG = Path(__file__).resolve().parents[1] / "config"
MODEL, REVISION = NativeAudioRetriever.MODEL_ID, NativeAudioRetriever.MODEL_REVISION
COLLECTION = NativeAudioRetriever.COLLECTION


def _controller(**declared):
    scope = SimpleNamespace(
        modality="audio", collection_name=COLLECTION, serving_role="",
        dense_vector_name="audio_native", dense_dim=512, **declared,
    )
    queried = []
    controller = object.__new__(ProductionMultimodalController)
    controller.corpus_registry = SimpleNamespace(resolve=lambda _scope: scope)
    controller.native_audio = SimpleNamespace(
        collection=COLLECTION, search_text=lambda query, **_kwargs: queried.append(query) or [],
    )
    controller._retrieve_qdrant_media = lambda *a, **k: pytest.fail("a refused scope must not fall back")
    return controller, queried


def test_the_declared_encoder_is_accepted():
    controller, queried = _controller(dense_model=MODEL, dense_revision=REVISION)

    controller._retrieve_media_audio_channel("a dog barking", corpus_scope="scope")

    assert queried == ["a dog barking"]


@pytest.mark.parametrize("declared", [
    {"dense_model": "laion/larger_clap_general", "dense_revision": REVISION},   # same width, other space
    {"dense_model": MODEL, "dense_revision": "another-revision"},
    {"dense_model": "native_audio_encoder", "dense_revision": "existing_collection"},
    {},
], ids=["other-model", "other-revision", "placeholders", "undeclared"])
def test_any_other_declaration_is_refused_before_the_query(declared):
    controller, queried = _controller(**declared)

    with pytest.raises(CorpusScopeError, match="native audio encoder"):
        controller._retrieve_media_audio_channel("a dog barking", corpus_scope="scope")

    assert queried == []


def test_every_shipped_audio_scope_declares_the_serving_encoder():
    scopes = [
        (path.name, name, entry)
        for path in sorted(CONFIG.glob("*registry*.json"))
        for name, entry in json.loads(path.read_text())["scopes"].items()
        if entry.get("dense_vector_name") == "audio_native"
    ]

    assert scopes, "the release ships at least one native-audio scope"
    for path, name, entry in scopes:
        assert (entry["dense_model"], entry["dense_revision"]) == (MODEL, REVISION), (path, name)


def test_the_reference_scope_stays_closed_to_requests():
    registry = CorpusRegistry.from_file(CONFIG / "corpus_registry.json")

    with pytest.raises(CorpusScopeError, match="not authorized for public serving"):
        registry.resolve("p29a_native_audio")


def test_ingestion_records_the_serving_encoder():
    from src.prototype import av_ingestion

    assert (av_ingestion.CLAP_MODEL, av_ingestion.CLAP_REVISION) == (MODEL, REVISION)
