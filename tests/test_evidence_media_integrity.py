"""Regression coverage for media authorization across candidate boundaries."""

from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from PIL import Image
from requests.adapters import BaseAdapter

from src.gateway.canonical_evidence import CanonicalEvidence
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.gateway.request_media import MediaSettings
from src.gateway.vllm_provider import VLLMProvider


class _CaptureAdapter(BaseAdapter):
    def __init__(self, scores: list[float] | None = None, status_code: int = 200) -> None:
        self.requests: list[requests.PreparedRequest] = []
        self.scores = scores
        self.status_code = status_code

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        self.requests.append(request)
        response = requests.Response()
        response.status_code = self.status_code
        response.url = request.url
        response.request = request
        response.headers["Content-Type"] = "application/json"
        if self.status_code == 200:
            payload = json.loads(request.body)
            if "documents" in payload:
                scores = self.scores or [0.5] * len(payload["documents"])
                response._content = json.dumps({"results": [
                    {"index": index, "relevance_score": score}
                    for index, score in enumerate(scores)
                ]}).encode()
            else:
                response._content = json.dumps({"choices": [{
                    "message": {"content": "ok"}, "finish_reason": "stop"
                }], "usage": {}}).encode()
        else:
            response._content = b'{"error":"injected provider failure"}'
        return response

    def close(self) -> None:
        return None


def _controller(roots: list[Path]) -> ProductionMultimodalController:
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.media_settings = MediaSettings(roots=[root.resolve() for root in roots], max_bytes={})
    controller.max_evidence_segments = 5
    controller.max_reranked_candidates = 20
    controller.rerank_images = "all"
    controller.rerank_image_leaders = 5
    controller._m15g6_optimization = "off"
    controller._rerank_result_cache_size = 0
    return controller


def _png(path: Path, color: str = "red") -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path, format="PNG")
    return path.read_bytes()


def _provider(adapter: _CaptureAdapter) -> VLLMProvider:
    provider = VLLMProvider(reranker_url="http://reranker.test.invalid", max_retries=0, resend_on_500=False)
    provider.session.mount("http://", adapter)
    return provider


class _GatewayAdapter:
    def __init__(self, provider: VLLMProvider) -> None:
        self.provider = provider

    def rerank(self, *, query: str, candidates: list[dict[str, Any]], top_k: int, **kwargs: Any) -> Any:
        return self.provider.rerank(query, candidates, top_k=top_k)


@pytest.mark.parametrize(
    ("modality", "field", "suffix"),
    [
        ("IMAGE", "image_path", ".png"),
        ("AUDIO", "audio_path", ".wav"),
        ("VIDEO", "video_path", ".mp4"),
        ("VIDEO_SEGMENT", "frame_paths", ".png"),
    ],
)
def test_rejected_paths_cannot_reenter_through_metadata_or_canonical_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modality: str, field: str, suffix: str
) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(); outside.mkdir()
    asset = outside / ("private" + suffix)
    if suffix == ".png":
        _png(asset)
    else:
        asset.write_bytes(b"synthetic-media")
    payload: dict[str, Any] = {"item_id": "candidate-1", "source_id": "source-1", "modality": modality, "text": "OCR or transcript"}
    payload[field] = [str(asset)] if field == "frame_paths" else str(asset)
    controller = _controller([allowed])

    candidate = controller._payload_to_candidate(payload, 0.8, "dense", 1)
    canonical = CanonicalEvidence.from_candidate(candidate)
    evidence, _ = controller._assemble_evidence([candidate], ProductionRoute.QWEN_IMAGE)

    assert candidate.get(field) in (None, [])
    assert not any(key in candidate["metadata"] for key in ("image_path", "audio_path", "video_path", "frame_paths", "asset_path"))
    assert canonical.image_path is None
    assert canonical.audio_path is None
    assert canonical.video_path is None
    assert canonical.frame_references == []
    assert evidence[0].metadata.get("image_path") is None
    assert evidence[0].metadata.get("audio_path") is None
    assert evidence[0].metadata.get("video_path") is None
    assert evidence[0].metadata.get("frame_paths") == []
    assert str(asset) not in repr(candidate)
    assert str(asset) not in repr(evidence[0].metadata)
    state_key = "frames" if field == "frame_paths" else field.removesuffix("_path")
    assert candidate["metadata"]["media_integrity"][state_key]["authorization"] == "DENIED"


def test_missing_and_symlink_media_are_distinguished_from_authorized_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(); outside.mkdir()
    good = allowed / "good.png"
    good_bytes = _png(good)
    absent = allowed / "missing.png"
    external = outside / "external.png"
    _png(external, "blue")
    link = allowed / "link.png"
    link.symlink_to(external)
    controller = _controller([allowed])

    authorized = controller._payload_to_candidate({"item_id": "good", "modality": "IMAGE", "image_path": str(good)}, 0.5, "dense", 1)
    missing = controller._payload_to_candidate({"item_id": "missing", "modality": "IMAGE", "image_path": str(absent)}, 0.5, "dense", 1)
    symlink = controller._payload_to_candidate({"item_id": "link", "modality": "IMAGE", "image_path": str(link)}, 0.5, "dense", 1)

    assert authorized["image_path"] == str(good.resolve())
    assert authorized["metadata"]["media_integrity"]["image"]["availability"] == "PRESENT"
    assert missing["image_path"] is None
    assert missing["metadata"]["media_integrity"]["image"]["availability"] == "MISSING"
    assert symlink["image_path"] is None
    assert symlink["metadata"]["media_integrity"]["image"]["authorization"] == "DENIED"
    assert good.read_bytes() == good_bytes


def test_authorized_image_wire_payload_and_score_mapping_are_observable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    root = tmp_path / "authorized"
    first, second = root / "one.png", root / "two.png"
    first_bytes, second_bytes = _png(first, "red"), _png(second, "blue")
    controller = _controller([root])
    candidates = [
        controller._payload_to_candidate({"item_id": "image:one", "source_id": "source:one", "modality": "IMAGE", "image_path": str(first)}, 0.7, "dense", 1),
        controller._payload_to_candidate({"item_id": "image:two", "source_id": "source:two", "modality": "IMAGE", "image_path": str(second)}, 0.6, "dense", 2),
    ]
    adapter = _CaptureAdapter([0.1, 0.9])
    controller.gateway = _GatewayAdapter(_provider(adapter))

    ranked, degraded, status = controller._rerank_candidates("which image is blue", candidates, "off", 5, image_mode="all")

    assert not degraded and status == "APPLIED"
    assert [item["candidate_id"] for item in ranked] == ["image:two", "image:one"]
    assert [item["metadata"]["media_integrity"]["reranker"]["status"] for item in ranked] == ["SERIALIZED", "SERIALIZED"]
    body = json.loads(adapter.requests[0].body)
    wire_images = [
        base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        for doc in body["documents"] if isinstance(doc, dict)
        for part in doc.get("content", []) if part.get("type") == "image_url"
    ]
    assert wire_images == [first_bytes, second_bytes]


def test_reader_provider_reports_only_serialized_native_image_parts(tmp_path: Path) -> None:
    image = tmp_path / "reader.png"; image_bytes = _png(image, "green")
    adapter = _CaptureAdapter()
    provider = VLLMProvider(generation_url="http://reader.test.invalid/v1", max_retries=0, resend_on_500=False)
    provider.session.mount("http://", adapter)

    result = provider.generate("Describe the supplied image", media=[str(image)], max_tokens=24)

    payload = json.loads(adapter.requests[0].body)
    parts = payload["messages"][0]["content"]
    assert result.native_image_parts_serialized == 1
    assert parts[0]["type"] == "image_url"
    assert base64.b64decode(parts[0]["image_url"]["url"].split(",", 1)[1]) == image_bytes


def test_text_only_fallback_is_permitted_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    root = tmp_path / "allowed"; root.mkdir()
    controller = _controller([root])
    candidate = controller._payload_to_candidate({
        "item_id": "image:text-fallback", "modality": "IMAGE", "text": "OCR provides the extracted value",
        "image_path": str(root / "missing.png"),
    }, 0.5, "dense", 1)
    adapter = _CaptureAdapter([0.6]); controller.gateway = _GatewayAdapter(_provider(adapter))

    ranked, degraded, status = controller._rerank_candidates("what value", [candidate], "off", 5, image_mode="all")

    assert not degraded and status == "APPLIED"
    assert ranked[0]["metadata"]["media_integrity"]["image"]["availability"] == "MISSING"
    assert ranked[0]["metadata"]["media_integrity"]["reranker"]["status"] == "TEXT_ONLY"
    assert isinstance(json.loads(adapter.requests[0].body)["documents"][0], str)


def test_native_required_reader_gate_refuses_missing_image_before_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.gateway.native_media_integrity as integrity
    from src.gateway.native_media_integrity import MediaIntegrityError

    monkeypatch.setattr(integrity, "runtime_gate", lambda: {
        "modes": {"native_reader": True},
        "roots": [str(tmp_path.resolve())],
        "images": {"image:required": {"sha256": "expected"}},
        "image_cap": 1,
    })
    evidence = [SimpleNamespace(candidate_id="image:required", modality="IMAGE")]

    with pytest.raises(MediaIntegrityError, match="missing_or_reordered_native_payload"):
        integrity.guard_reader_media(evidence, [])


def test_local_degraded_fallback_also_checks_roots_and_does_not_retain_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(); outside.mkdir()
    image = outside / "private.png"; _png(image)
    chunk = SimpleNamespace(id="local-1", metadata={"item_id": "local-1", "image_path": str(image)}, text="OCR", modality="IMAGE", source_name="source")
    candidate = _controller([allowed])._chunk_to_candidate(chunk, 0.4, "local_degraded")

    assert candidate["image_path"] is None
    assert "image_path" not in candidate["metadata"]
    assert CanonicalEvidence.from_candidate(candidate).image_path is None


def test_internal_cache_fallbacks_do_not_bypass_configured_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.gateway.production_controller as controller_module

    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    internal = tmp_path / "internal"
    image = internal / "data" / "vidore_cache" / "images" / "vidore_private.jpg"
    video = internal / "eval" / "benchmarks" / "msrvtt_video" / "videos" / "video-private.mp4"
    _png(image)
    video.parent.mkdir(parents=True, exist_ok=True); video.write_bytes(b"synthetic-video")
    monkeypatch.setattr("src.gateway.controller_retrieval.ROOT", internal)  # _payload_to_candidate reads it there
    allowed = tmp_path / "allowed"; allowed.mkdir()
    controller = _controller([allowed])

    image_candidate = controller._payload_to_candidate({"item_id": "vidore_private", "modality": "IMAGE", "text": "OCR"}, 0.5, "dense", 1)
    video_candidate = controller._payload_to_candidate({"item_id": "video-private_seg_0000", "video_id": "video-private", "modality": "VIDEO_SEGMENT"}, 0.5, "dense", 1)

    assert image_candidate["image_path"] is None
    assert image_candidate["metadata"]["media_integrity"]["image"]["authorization"] == "DENIED"
    assert video_candidate["video_path"] is None
    assert video_candidate["metadata"]["media_integrity"]["video"]["authorization"] == "DENIED"


def test_provider_failure_is_not_misclassified_as_media_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    root = tmp_path / "allowed"; root.mkdir()
    image = root / "good.png"; _png(image)
    controller = _controller([root])

    class _FailingGateway:
        def rerank(self, **kwargs: Any) -> Any:
            raise RuntimeError("injected provider failure")

    controller.gateway = _FailingGateway()
    candidate = controller._payload_to_candidate({"item_id": "image:good", "modality": "IMAGE", "image_path": str(image)}, 0.5, "dense", 1)
    ranked, degraded, status = controller._rerank_candidates("describe", [candidate], "off", 5, image_mode="all")

    assert degraded and status == "FALLBACK_SERVICE_ERROR"
    assert ranked[0]["metadata"]["media_integrity"]["image"]["availability"] == "PRESENT"
    assert ranked[0]["metadata"]["media_integrity"]["reranker"]["status"] == "PROVIDER_ERROR"
    assert ranked[0]["rerank_status"] == "FALLBACK_SERVICE_ERROR"


def test_concurrent_candidates_keep_source_and_media_state_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(); outside.mkdir()
    good = allowed / "good.png"; _png(good, "red")
    bad = outside / "bad.png"; _png(bad, "blue")
    controller = _controller([allowed])
    payloads = [
        {"item_id": "good", "source_id": "source-good", "modality": "IMAGE", "image_path": str(good)},
        {"item_id": "bad", "source_id": "source-bad", "modality": "IMAGE", "image_path": str(bad)},
    ] * 8
    with ThreadPoolExecutor(max_workers=8) as pool:
        candidates = list(pool.map(lambda item: controller._payload_to_candidate(item, 0.5, "dense", 1), payloads))

    for index, candidate in enumerate(candidates):
        if index % 2 == 0:
            assert candidate["source_id"] == "source-good"
            assert candidate["image_path"] == str(good.resolve())
            assert candidate["metadata"]["media_integrity"]["image"]["authorization"] == "ALLOWED"
        else:
            assert candidate["source_id"] == "source-bad"
            assert candidate["image_path"] is None
            assert candidate["metadata"]["media_integrity"]["image"]["authorization"] == "DENIED"
