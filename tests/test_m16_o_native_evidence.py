"""Deterministic M16-O native-evidence packaging checks."""

from types import SimpleNamespace
from pathlib import Path

from src.agent.schemas import SearchEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute, _m16o_native_image_cap

import pytest


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))


class _Reader:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            text="answer [image:i1]",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=8,
            model="fake-qwen",
        )


def _controller(reader):
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.gateway = reader
    controller.max_image_pages = 10
    controller.max_generation_tokens = 128
    controller.max_model_calls = 4
    controller.attachment_prompt_enabled = True
    controller.calculation_prompt = "auto"
    return controller


def _evidence(tmp_path):
    paths = []
    for name in ("i1.jpg", "i2.jpg", "i3.jpg"):
        path = tmp_path / name
        path.write_bytes(b"not-read-by-E0-packaging")
        paths.append(path)
    return [
        SearchEvidence(
            evidence_id=f"image:{path.stem}",
            candidate_id=f"image:{path.stem}",
            source_id=path.stem,
            source_name=path.stem,
            modality="IMAGE",
            image_path=str(path),
            citation_token=f"[image:{path.stem}]",
        )
        for path in paths
    ]


def test_native_image_cap_is_bounded_by_controller_limit(monkeypatch):
    monkeypatch.setenv("MMR_M16O_NATIVE_IMAGE_CAP", "99")
    assert _m16o_native_image_cap(4) == 4
    monkeypatch.setenv("MMR_M16O_NATIVE_IMAGE_CAP", "not-an-int")
    assert _m16o_native_image_cap(4) == 4


def test_default_e0_keeps_single_image_payload(monkeypatch, tmp_path):
    monkeypatch.delenv("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", raising=False)
    reader = _Reader()
    controller = _controller(reader)
    _answer, meta = controller._generate_answer("which image?", ProductionRoute.QWEN_IMAGE, _evidence(tmp_path), 30.0)
    assert len(reader.calls) == 1
    assert len(reader.calls[0]["media"]) == 1
    assert meta["native_evidence_packaging"]["enabled"] is False
    assert meta["native_evidence_packaging"]["payload_count"] == 1


def test_opt_in_native_packaging_preserves_candidate_to_payload_identity(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", "1")
    monkeypatch.setenv("MMR_M16O_NATIVE_IMAGE_CAP", "3")
    reader = _Reader()
    controller = _controller(reader)
    _answer, meta = controller._generate_answer("which image?", ProductionRoute.QWEN_IMAGE, _evidence(tmp_path), 30.0)
    assert len(reader.calls) == 1
    assert [Path(item).name for item in reader.calls[0]["media"]] == ["i1.jpg", "i2.jpg", "i3.jpg"]
    packaging = meta["native_evidence_packaging"]
    assert packaging["enabled"] is True
    assert packaging["candidate_ids"] == ["image:i1", "image:i2", "image:i3"]
    assert packaging["provider_consumption"] == "UNOBSERVABLE"


def test_e0_table_observation_is_structural_and_not_source_text(tmp_path):
    reader = _Reader()
    controller = _controller(reader)
    table = SearchEvidence(
        evidence_id="table:t1",
        candidate_id="table:t1",
        source_id="t1",
        source_name="table",
        modality="TABLE",
        text="Header A | Header B\nrow a | row b",
        citation_token="[table:t1]",
    )
    _answer, meta = controller._generate_answer("table?", ProductionRoute.QWEN_IMAGE, [table], 30.0)
    observation = meta["evidence_pack_observation"]
    assert observation["table_blocks_available"] == 1
    assert observation["table_blocks_serialized"] == 1
    assert all("row a" not in str(value) for value in observation.values())
