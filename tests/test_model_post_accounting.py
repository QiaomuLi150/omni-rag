"""Every generation-model POST of a request is tallied by role, whichever budget (if any) covers it."""

import base64
import json
import urllib.request
from types import SimpleNamespace

import pytest
import requests

from src.gateway.base import ModelUnavailableError
from src.gateway.hierarchical_router import L2MiniCPMRouter
from src.gateway.minicpm_budget import budget_scope, model_post_summary, note_model_post
from src.gateway.model_gateway import ModelGateway
from src.gateway.reader_accounting import public_usage
from src.gateway.vllm_provider import VLLMProvider
from src.lectures.avsync import HttpTransport
from src.minicpmo_client import MiniCPMOClient
from src.omni.evidence import normalise_live_response
from tests.test_attachment_evidence import _controller, _png_uri

PICTURE = base64.b64decode(_png_uri().split(",", 1)[1])


def _reply(status=200):
    content = json.dumps({"choices": [{"message": {"content": "A blue square [user_image]"}}]}).encode()
    return SimpleNamespace(status_code=status, text="", content=content, json=lambda: json.loads(content))


def _readers(monkeypatch, *statuses):
    """The real provider with only its transport replaced; returns the addresses posted to."""
    monkeypatch.setenv("GENERATION_VISION_URL", "http://127.0.0.1:2")
    monkeypatch.setenv("GENERATION_VISION_MODEL_ID", "sees")
    posts, left = [], list(statuses)

    def post(self, url, payload, req_id, timeout=None):
        posts.append(url)
        return _reply(left.pop(0) if left else 200)

    monkeypatch.setattr(VLLMProvider, "_post_with_retry", post)
    return posts


def _urlopen_returns(monkeypatch, body):
    class Reply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(body).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: Reply())


def test_text_and_vision_reader_posts_are_tallied_apart_and_spend_no_minicpm_budget(monkeypatch):
    posts = _readers(monkeypatch)
    provider = VLLMProvider(generation_url="http://127.0.0.1:1")
    with budget_scope("readers") as budget:
        provider.generate("text")
        provider.generate("picture", media=[PICTURE])
    snapshot = budget.snapshot()
    assert snapshot["model_posts"] == {"reader": 1, "vision_reader": 1}
    assert snapshot["attempted"] == 0
    assert model_post_summary(snapshot)["total"] == len(posts) == 2


def test_a_resent_request_counts_twice_and_a_failed_one_still_counts(monkeypatch):
    _readers(monkeypatch, 500, 200, 503)
    provider = VLLMProvider(generation_url="http://127.0.0.1:1")
    with budget_scope("resend") as budget:
        provider.generate("picture", media=[PICTURE])
        with pytest.raises(ModelUnavailableError):
            provider.generate("text")
    assert budget.snapshot()["model_posts"] == {"vision_reader": 2, "reader": 1}


def test_minicpm_router_and_audiovisual_posts_are_tallied(monkeypatch):
    _urlopen_returns(monkeypatch, {"text": "{}"})
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: {}))
    with budget_scope("others") as budget:
        MiniCPMOClient(base_url="http://127.0.0.1:1")._post("/generate_text", {"prompt": "x"})
        L2MiniCPMRouter(endpoint_url="http://127.0.0.1:1/generate_text").route("a question")
        HttpTransport("http://127.0.0.1:1").post({})
    snapshot = budget.snapshot()
    assert snapshot["model_posts"] == {"minicpm": 2, "router": 1}
    assert snapshot["attempted"] == 2          # the router's call is outside the stage budget, and is still counted


def test_outside_a_request_nothing_is_recorded_and_nothing_fails(monkeypatch):
    _readers(monkeypatch)
    note_model_post("reader")
    assert VLLMProvider(generation_url="http://127.0.0.1:1").generate("text").text


def test_an_attached_image_request_reports_its_vision_reader_call(monkeypatch, tmp_path):
    posts = _readers(monkeypatch)
    ctrl = _controller(tmp_path, gateway=ModelGateway(generation_url="http://127.0.0.1:1"))
    response = ctrl.execute("What colour is it?", image=_png_uri(), request_id="image")
    usage = public_usage(response.metrics, response.metrics)
    assert posts == ["http://127.0.0.1:2/v1/chat/completions"]
    assert usage["generation_model_posts"] == {"vision_reader": 1, "total": 1}
    assert usage["model_calls"] == 1 and usage["minicpm_provider_calls"] == 0


def test_the_unified_response_carries_the_tally_when_no_stage_was_budgeted():
    with budget_scope("unified") as budget:
        note_model_post("vision_reader")
    native = {"telemetry": {"minicpm_request_budget": budget.snapshot()}, "answer": "x",
              "status": "ANSWERED", "outcome": "ANSWERED_SUPPORTED"}
    assert normalise_live_response(native).model_calls["generation_model_posts"] == {"vision_reader": 1, "total": 1}
