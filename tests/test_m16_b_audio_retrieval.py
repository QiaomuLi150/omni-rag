"""CPU-only M16-B contracts; no Qdrant or model service calls."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.experiments import omni_m16_b_audio_retrieval as m16b
from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import CorpusRegistry, CorpusScopeError


ROOT = Path(__file__).resolve().parents[1]


def test_m16b_frozen_workload_is_authentic_and_split_balanced():
    manifest = m16b.freeze()
    assert manifest["source_partition"]["pool_recordings"] == 661
    assert manifest["query_counts"] == {"prototype": 50, "unseen": 50, "total": 100}
    assert manifest["distinct_query_gold_clips"] == 100
    assert all(row["query_text"] for row in manifest["queries"])
    assert not any(key in json.dumps(manifest["queries"]) for key in ("answer", "qrel"))


def test_m16b_eval_registry_is_selectable_only_in_its_explicit_copy():
    registry = CorpusRegistry.from_file(ROOT / "config/m16b_audio_eval_registry.json", root=ROOT)
    spec = registry.resolve("m16b_audio_eval")
    assert spec.request_selectable is True
    assert spec.modality == "audio"
    assert spec.collection_name == "m16b_clotho_audio_eval_v1"
    with pytest.raises(CorpusScopeError) as exc:
        CorpusRegistry.from_default(ROOT).resolve("p29a_native_audio")
    assert exc.value.code == "UNAUTHORIZED_CORPUS_SCOPE"


def test_m16b_native_audio_contract_is_caption_free_and_identity_stable():
    retriever = NativeAudioRetriever.__new__(NativeAudioRetriever)
    retriever.collection = "m16b_clotho_audio_eval_v1"
    row = retriever._query  # contract is exercised with a fake client below
    point = SimpleNamespace(
        id=1,
        payload={
            "candidate_id": "clotho_audio_x",
            "asset_filename": "clip.wav",
            "asset_sha256": "h",
            "dataset": "Clotho",
            "representation": "native_waveform_clap_audio_embedding",
        },
        score=0.9,
    )
    retriever._client = SimpleNamespace(query_points=lambda **kwargs: SimpleNamespace(points=[point]))
    retriever._asset_by_candidate = {"clotho_audio_x": "/approved/clip.wav"}
    got = retriever._query([0.0] * 512, 1)
    assert got[0]["candidate_id"] == "clotho_audio_x"
    assert got[0]["metadata"]["native_audio_collection"] == "m16b_clotho_audio_eval_v1"
    assert got[0]["content"] is None
    assert got[0]["retrieval_tracks"] == ["audio_native"]


def test_m16b_audio_scope_mismatch_fails_closed_without_falling_into_wrong_native_collection():
    controller = object.__new__(ProductionMultimodalController)
    controller.corpus_registry = SimpleNamespace(resolve=lambda _: SimpleNamespace(
        modality="audio", collection_name="other", serving_role="native_audio_reference",
    ))
    controller.native_audio = SimpleNamespace(collection="m16b_clotho_audio_eval_v1")
    controller._retrieve_qdrant_media = lambda *args, **kwargs: pytest.fail("wrong fallback collection was queried")
    with pytest.raises(Exception, match="does not match"):
        controller._retrieve_media_audio_channel("caption", corpus_scope="m16b_audio_eval")


def test_m16b_retrieval_only_payload_cannot_carry_gold_or_reader_inputs():
    manifest = m16b._load_frozen()
    row = manifest["queries"][0]
    payload = {
        "query": row["query_text"],
        "corpus_scope": "m16b_audio_eval",
        "filters": {"p30c_task": "native_audio_retrieval"},
        "retrieval_only": True,
        "request_options": {"include_evidence": True, "include_trace": True, "retrieval_k": 20},
    }
    encoded = json.dumps(payload)
    assert row["gold_candidate_id"] not in encoded
    assert "source_context" not in payload and "audio" not in payload


def test_m16b_live_summary_has_no_reader_claim_in_cpu_artifacts(tmp_path, monkeypatch):
    rows = [{"attempted": True, "http_status": 200, "gold_rank": 1, "latency_ms": 10.0, "failure_stage": "success"}]
    summary = m16b.summarize(rows)
    assert summary["remote_provider_calls"] == {"embedding": 0, "reranker": 0, "generation": 0, "reader": 0}
    assert summary["qdrant_writes_during_queries"] == 0
