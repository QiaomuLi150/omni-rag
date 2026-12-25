"""Provider-bound visual reranker contract; all HTTP is intercepted locally."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import requests
from PIL import Image
from requests.adapters import BaseAdapter

from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.request_media import MediaSettings
from src.gateway.vllm_provider import VLLMProvider


class _RerankerCaptureAdapter(BaseAdapter):
    """Capture the actual PreparedRequest and synthesize an indexed v2 reply."""

    def __init__(
        self,
        scores: list[float] | None = None,
        reverse_results: bool = False,
    ) -> None:
        self.requests: list[requests.PreparedRequest] = []
        self.scores = scores
        self.reverse_results = reverse_results

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        self.requests.append(request)
        payload = json.loads(request.body)
        scores = self.scores or [0.5] * len(payload["documents"])
        response = requests.Response()
        response.status_code = 200
        response.url = request.url
        response.request = request
        response.headers["Content-Type"] = "application/json"
        results = [
            {"index": index, "relevance_score": score}
            for index, score in enumerate(scores)
        ]
        if self.reverse_results:
            results.reverse()
        response._content = json.dumps({"results": results}).encode("utf-8")
        return response

    def close(self) -> None:
        return None


def _provider(adapter: _RerankerCaptureAdapter) -> VLLMProvider:
    provider = VLLMProvider(
        reranker_url="http://reranker.test.invalid",
        max_retries=0,
        resend_on_500=False,
    )
    # requests dispatches through this local adapter; no DNS lookup or socket
    # connection can reach a serving endpoint.
    provider.session.mount("http://", adapter)
    return provider


def _controller_with_roots(roots: list[Path]) -> ProductionMultimodalController:
    controller = ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.media_settings = MediaSettings(
        roots=[root.resolve() for root in roots],
        max_bytes={},
    )
    controller.corpus_registry = None
    return controller


def _image(path: Path, color: str) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (9, 7), color).save(path, format="PNG")
    return path.read_bytes()


def _wire_images(request: requests.PreparedRequest) -> list[bytes]:
    body = json.loads(request.body)
    encoded = []
    for document in body["documents"]:
        if not isinstance(document, dict):
            continue
        for part in document.get("content", []):
            if part.get("type") == "image_url":
                encoded.append(part["image_url"]["url"].split(",", 1)[1])
    import base64

    return [base64.b64decode(value, validate=True) for value in encoded]


@pytest.fixture(autouse=True)
def _disable_optional_live_media_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests exercise the normal media-root authorization path. A separate
    # opt-in manifest gate is not part of this provider-contract fixture.
    monkeypatch.delenv("MMR_NATIVE_MEDIA_GATE_FILE", raising=False)
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "1")


def test_authorized_pixel_changes_change_provider_payload_hash(tmp_path: Path) -> None:
    allowed = tmp_path / "authorized"
    red_path, blue_path = allowed / "red.png", allowed / "blue.png"
    red_bytes, blue_bytes = _image(red_path, "red"), _image(blue_path, "blue")
    controller = _controller_with_roots([allowed])
    provider_adapter = _RerankerCaptureAdapter([0.8])
    provider = _provider(provider_adapter)

    def resolved(path: Path) -> dict[str, Any]:
        return controller._payload_to_candidate(
            {
                "item_id": "image:stable-candidate",
                "source_id": "source:stable",
                "modality": "IMAGE",
                "image_path": str(path),
            },
            score=0.5,
            channel="dense",
            rank=1,
        )

    red_candidate = resolved(red_path)
    blue_candidate = resolved(blue_path)
    assert red_candidate["image_path"] == str(red_path)
    assert blue_candidate["image_path"] == str(blue_path)

    provider.rerank("find the red shape", [red_candidate])
    provider.rerank("find the red shape", [blue_candidate])
    assert len(provider_adapter.requests) == 2
    requests_by_body = provider_adapter.requests
    body_hashes = [hashlib.sha256(request.body).hexdigest() for request in requests_by_body]
    assert body_hashes[0] != body_hashes[1]
    assert _wire_images(requests_by_body[0]) == [red_bytes]
    assert _wire_images(requests_by_body[1]) == [blue_bytes]
    assert hashlib.sha256(red_bytes).digest() != hashlib.sha256(blue_bytes).digest()


def test_score_indexes_restore_local_candidate_identity(tmp_path: Path) -> None:
    allowed = tmp_path / "authorized"
    first_path, second_path = allowed / "first.png", allowed / "second.png"
    _image(first_path, "red")
    _image(second_path, "blue")
    controller = _controller_with_roots([allowed])
    candidates = [
        controller._payload_to_candidate(
            {"item_id": cid, "source_id": source, "modality": "IMAGE", "image_path": str(path)},
            score=0.5,
            channel="dense",
            rank=index + 1,
        )
        for index, (cid, source, path) in enumerate(
            [("image:first", "source:first", first_path), ("image:second", "source:second", second_path)]
        )
    ]
    # The service response is deliberately returned in reverse index order.
    adapter = _RerankerCaptureAdapter([0.1, 0.9], reverse_results=True)
    provider = _provider(adapter)

    result = provider.rerank("which image is blue", candidates)

    assert len(adapter.requests) == 1
    assert [candidate.id for candidate in result.candidates] == ["image:second", "image:first"]
    assert [candidate.score for candidate in result.candidates] == [0.9, 0.1]
    assert [hashlib.sha256(image).hexdigest() for image in _wire_images(adapter.requests[0])] == [
        hashlib.sha256(first_path.read_bytes()).hexdigest(),
        hashlib.sha256(second_path.read_bytes()).hexdigest(),
    ]


@pytest.mark.parametrize("field", ["image_path", "asset_path"])
def test_path_outside_media_roots_is_logged_and_never_serialized_as_image(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    field: str,
) -> None:
    allowed, secret_root = tmp_path / "authorized", tmp_path / "outside"
    secret_path = secret_root / "private.png"
    secret_bytes = _image(secret_path, "green")
    controller = _controller_with_roots([allowed])
    payload: dict[str, Any] = {
        "item_id": f"image:blocked-{field}",
        "source_id": "source:blocked",
        "modality": "IMAGE",
        field: str(secret_path),
    }

    candidate = controller._payload_to_candidate(payload, score=0.5, channel="dense", rank=1)

    assert candidate["image_path"] is None
    assert "outside MMR_MEDIA_ROOTS" in caplog.text
    adapter = _RerankerCaptureAdapter([0.5])
    result = _provider(adapter).rerank("describe the image", [candidate])

    assert len(adapter.requests) == 1
    request = adapter.requests[0]
    wire = request.body.decode("utf-8")
    body = json.loads(wire)
    assert not _wire_images(request)
    assert str(secret_path) not in wire
    assert __import__("base64").b64encode(secret_bytes).decode("ascii") not in wire
    assert body["documents"] == ["<|im_end|>\n<|im_start|>assistant\n"]
    assert result.candidates[0].id == f"image:blocked-{field}"
