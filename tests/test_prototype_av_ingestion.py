"""CPU-only AV corpus ingestion contract using local Qdrant and fake embeddings."""

import base64
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient
from PIL import Image

from scripts.ingest_corpus import remove as remove_ingested_corpus
from src.prototype import ingestion as prototype_ingestion
from src.prototype.av_ingestion import build_av_index


class FakeAVEmbedders:
    models = {
        "dense_multimodal": "fake-qwen-visual",
        "audio_native": "fake-clap-audio",
    }

    def __init__(self):
        self.calls = {"embed_window": 0, "embed_audio": 0, "embed_documents": 0}

    def embed_window(self, frame_paths, text):
        assert frame_paths and all(Path(path).is_file() for path in frame_paths)
        self.calls["embed_window"] += 1
        return np.ones(2048, dtype=np.float32)

    def embed_audio(self, samples, sample_rate):
        assert sample_rate == 16_000 and len(samples) > 0
        self.calls["embed_audio"] += 1
        return np.ones(512, dtype=np.float32)

    def embed_documents(self, texts):
        self.calls["embed_documents"] += 1
        return [np.ones(2048, dtype=np.float32) for _ in texts]

    def embed_query(self, text):
        return np.ones(2048, dtype=np.float32)

    def embed_audio_text(self, text):
        return np.ones(512, dtype=np.float32)


class FakeDocumentGateway:
    def __init__(self):
        self.text_calls = []
        self.image_calls = []

    @staticmethod
    def _vector():
        return np.ones(2048, dtype=np.float32).tolist()

    def embed_text(self, texts):
        self.text_calls.append(list(texts))
        return SimpleNamespace(vectors=[self._vector() for _ in texts])

    def embed_multimodal(self, items, instruction=None):
        assert instruction
        for item in items:
            assert Path(item.image_path).is_file()
        self.image_calls.append(len(items))
        return SimpleNamespace(vectors=[self._vector() for _ in items])


def _patch_prototype_roots(monkeypatch, tmp_path):
    config_root = tmp_path / "config"
    config_root.mkdir()
    production_registry = config_root / "corpus_registry.json"
    production_registry.write_text(json.dumps({
        "version": "test",
        "default_scope": "default",
        "scopes": {"default": {"collection_name": "unused-test-default"}},
    }))
    prototype_root = tmp_path / "data" / "prototype"
    monkeypatch.setattr(prototype_ingestion, "ROOT", tmp_path)
    monkeypatch.setattr(prototype_ingestion, "PROTOTYPE_ROOT", prototype_root)
    monkeypatch.setattr(prototype_ingestion, "UPLOAD_ROOT", prototype_root / "uploads")
    monkeypatch.setattr(prototype_ingestion, "REGISTRY_PATH", prototype_root / "corpus_registry.json")
    monkeypatch.setattr(prototype_ingestion, "PRODUCTION_REGISTRY_PATH", production_registry)


def _prototype_upload(name, kind, files):
    return {
        "name": name,
        "kind": kind,
        "description": "Offline prototype integration fixture",
        "elements": False,
        "files": [
            {"filename": filename, "content_base64": base64.b64encode(content).decode("ascii")}
            for filename, content in files
        ],
    }


def test_prototype_text_build_runs_real_parse_chunk_embed_and_index_with_fakes(monkeypatch, tmp_path):
    _patch_prototype_roots(monkeypatch, tmp_path)
    client = QdrantClient(":memory:")
    gateway = FakeDocumentGateway()
    stages = []
    content = (
        b"Operations handbook\nNorth warehouse has 12 daily orders. South warehouse has 9. "
        b"The dispatch team reviews the totals each morning."
    )
    try:
        result = prototype_ingestion.build_prototype_corpus(
            _prototype_upload("ops_notes", "text", [("orders.txt", content)]),
            client=client,
            gateway=gateway,
            trace_callback=stages.append,
        )
        rows, _ = client.scroll(result["collection"], limit=10, with_payload=True, with_vectors=True)
        registry = json.loads(prototype_ingestion.REGISTRY_PATH.read_text())

        assert result["items"] == len(rows) == 1
        assert result["manifest_sha256"]
        assert gateway.text_calls and not gateway.image_calls
        assert rows[0].payload["ingested_by"] == "core_system.ingest_corpus"
        assert "North warehouse has 12" in json.dumps(rows[0].payload)
        assert len(rows[0].vector["dense_multimodal"]) == 2048
        assert registry["scopes"][result["scope"]]["collection_name"] == result["collection"]
        assert result["scope"].startswith("proto_ops_notes_")
        stage_names = {row["stage"] for row in stages}
        assert {
            "request_validation", "source_staging", "parse_chunk", "collection_create",
            "sparse_index_fit", "dense_embedding", "qdrant_upsert", "index_validation",
            "manifest_write", "registry_activation", "ingestion_complete",
        } <= stage_names
        assert "orders.txt" not in json.dumps(stages)
        assert "North warehouse has 12" not in json.dumps(stages)
    finally:
        client.close()


def test_prototype_image_caption_build_stores_native_image_and_cross_modal_vector(monkeypatch, tmp_path):
    _patch_prototype_roots(monkeypatch, tmp_path)
    image_bytes = io.BytesIO()
    Image.new("RGB", (48, 32), "blue").save(image_bytes, format="PNG")
    client = QdrantClient(":memory:")
    gateway = FakeDocumentGateway()
    try:
        result = prototype_ingestion.build_prototype_corpus(
            _prototype_upload("warehouse_cards", "images", [
                ("zone.png", image_bytes.getvalue()),
                ("zone.txt", b"ASTER identifies warehouse zone 73."),
            ]),
            client=client,
            gateway=gateway,
        )
        rows, _ = client.scroll(result["collection"], limit=10, with_payload=True, with_vectors=True)

        assert result["items"] == len(rows) == 1
        assert gateway.image_calls == [1] and len(gateway.text_calls) == 1
        assert rows[0].payload["modality"] == "IMAGE"
        assert Path(rows[0].payload["image_path"]).is_file()
        assert "ASTER identifies warehouse zone 73" in json.dumps(rows[0].payload)
        assert len(rows[0].vector["dense_multimodal"]) == 2048
    finally:
        client.close()


def _registry(path):
    path.write_text(json.dumps({"version": "test", "default_scope": "default", "scopes": {"default": {}}}))


def _rights(**overrides):
    result = {"licence_key": "OWNED", "rights_status": "cleared", "basis": "operator-owned test recording"}
    result.update(overrides)
    return result


def _write_wav(path: Path, seconds: float):
    rate = 16_000
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(np.zeros(int(seconds * rate), dtype="<i2").tobytes())


def _build(tmp_path, kind, source_dir, client, stage_observer=None):
    registry_path = tmp_path / "registry.json"
    _registry(registry_path)
    return build_av_index(
        scope=f"proto_{kind}_test",
        kind=kind,
        source_dir=source_dir,
        derived_dir=tmp_path / "derived",
        index_root=tmp_path / "data" / "indices" / f"corpus_proto_{kind}_test",
        registry_path=registry_path,
        description="Synthetic CPU test media",
        rights=_rights(),
        client=client,
        embedders=FakeAVEmbedders(),
        stage_observer=stage_observer,
    ), registry_path


def test_audio_ingestion_stores_native_vectors_and_segment_payload(tmp_path):
    source = tmp_path / "uploads"
    source.mkdir()
    _write_wav(source / "alarm.wav", 2.0)
    client = QdrantClient(":memory:")
    stages = []
    try:
        result, registry_path = _build(tmp_path, "audio", source, client, stages.append)
        rows, _ = client.scroll(result["collection"], limit=10, with_payload=True, with_vectors=True)
        assert len(rows) == result["items"] == 1
        payload = rows[0].payload
        assert payload["ingested_by"] == "core_system.ingest_corpus"
        assert payload["corpus_scope"] == "proto_audio_test"
        assert Path(payload["audio_path"]).is_file()
        assert payload["audio_sha256"]
        assert len(rows[0].vector["audio_native"]) == 512
        assert payload["rights_status"] == "cleared"
        assert json.loads(registry_path.read_text())["scopes"]["proto_audio_test"]["dense_vector_name"] == "audio_native"
        stage_names = {row["stage"] for row in stages}
        assert {"av_media_probe", "av_segment_embed_upsert", "av_index_validation", "av_manifest_registry_activation"} <= stage_names
        assert "alarm.wav" not in json.dumps(stages)
        remove_ingested_corpus(
            "proto_audio_test", client=client, registry_path=registry_path, root=tmp_path, progress=lambda _message: None,
        )
        assert not client.collection_exists(result["collection"])
        assert "proto_audio_test" not in json.loads(registry_path.read_text())["scopes"]
    finally:
        client.close()


def test_video_ingestion_indexes_keyframes_and_preserves_native_source(tmp_path):
    cv2 = pytest.importorskip("cv2")
    source = tmp_path / "uploads"
    source.mkdir()
    path = source / "walkthrough.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (48, 32))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable in this environment")
    for index in range(12):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[:, :, index % 3] = 80 + index
        writer.write(frame)
    writer.release()

    client = QdrantClient(":memory:")
    try:
        result, registry_path = _build(tmp_path, "video", source, client)
        rows, _ = client.scroll(result["collection"], limit=10, with_payload=True, with_vectors=True)
        assert len(rows) == result["items"] == 1
        payload = rows[0].payload
        assert payload["modality"] == "VIDEO_SEGMENT"
        assert Path(payload["video_path"]).resolve() == path.resolve()
        assert len(payload["frame_paths"]) == 4
        assert all(Path(frame).is_file() for frame in payload["frame_paths"])
        assert len(rows[0].vector["dense_multimodal"]) == 2048
        assert json.loads(registry_path.read_text())["scopes"]["proto_video_test"]["modality"] == "video"
    finally:
        client.close()


def test_audio_window_budget_refuses_before_creating_a_collection(tmp_path):
    source = tmp_path / "uploads"
    source.mkdir()
    _write_wav(source / "long.wav", 150.0)  # 25 windows at a 6-second stride.
    registry_path = tmp_path / "registry.json"
    _registry(registry_path)
    client = QdrantClient(":memory:")
    try:
        with pytest.raises(ValueError, match="limit is 24"):
            build_av_index(
                scope="proto_audio_over",
                kind="audio",
                source_dir=source,
                derived_dir=tmp_path / "derived",
                index_root=tmp_path / "data" / "indices" / "corpus_proto_audio_over",
                registry_path=registry_path,
                description="oversized test recording",
                rights=_rights(),
                client=client,
                embedders=FakeAVEmbedders(),
            )
        assert not client.get_collections().collections
        assert not json.loads(registry_path.read_text())["scopes"].get("proto_audio_over")
    finally:
        client.close()


def test_audio_rights_pending_refuses_before_collection_creation(tmp_path):
    source = tmp_path / "uploads"
    source.mkdir()
    _write_wav(source / "pending.wav", 1.0)
    registry_path = tmp_path / "registry.json"
    _registry(registry_path)
    client = QdrantClient(":memory:")
    try:
        with pytest.raises(ValueError, match="rights status"):
            build_av_index(
                scope="proto_audio_pending",
                kind="audio",
                source_dir=source,
                derived_dir=tmp_path / "derived",
                index_root=tmp_path / "data" / "indices" / "corpus_proto_audio_pending",
                registry_path=registry_path,
                description="rights gate test",
                rights=_rights(rights_status="needs_review"),
                client=client,
                embedders=FakeAVEmbedders(),
            )
        assert not client.get_collections().collections
        assert "proto_audio_pending" not in json.loads(registry_path.read_text())["scopes"]
    finally:
        client.close()
