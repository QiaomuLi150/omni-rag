"""A generation request with images is sent again once after vLLM's multi-modal cache error."""

from types import SimpleNamespace

import pytest

from src.gateway.base import ModelUnavailableError
from src.gateway.vllm_provider import VLLMProvider

OK = {"choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 1}}


def _provider(monkeypatch, statuses):
    provider = VLLMProvider()
    sent = []

    def post(url, payload, request_id, timeout=None):
        status = statuses[min(len(sent), len(statuses) - 1)]
        sent.append(payload)
        # Match the requests.Response interface consumed by the provider's
        # response-digest accounting, including on non-200 responses.
        return SimpleNamespace(
            status_code=status,
            text="Internal server error",
            content=b"Internal server error",
            json=lambda: OK,
        )

    monkeypatch.setattr(provider, "_post_with_retry", post)
    monkeypatch.setattr("src.gateway.vllm_provider.encode_image_to_data_uri", lambda **kw: "data:image/png;base64,AAAA")
    monkeypatch.setattr("src.gateway.vllm_provider.validate_media_url_security", lambda uri: None)
    return provider, sent


def test_a_request_with_an_image_is_sent_again_after_a_server_error(monkeypatch):
    provider, sent = _provider(monkeypatch, [500, 200])
    assert provider.generate("q", media=[b"png"]).text == "fine"
    assert len(sent) == 2


def test_a_second_server_error_is_reported(monkeypatch):
    provider, sent = _provider(monkeypatch, [500, 500])
    with pytest.raises(ModelUnavailableError):
        provider.generate("q", media=[b"png"])
    assert len(sent) == 2


def test_a_text_request_is_not_sent_again(monkeypatch):
    provider, sent = _provider(monkeypatch, [500, 200])
    with pytest.raises(ModelUnavailableError):
        provider.generate("q")
    assert len(sent) == 1
