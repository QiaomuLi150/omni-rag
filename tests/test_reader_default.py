"""The default reader is Qwen3.8 on loopback, images go to the vision reader, and every client follows the settings."""

import io
import json
from pathlib import Path

from PIL import Image

from src.gateway.model_gateway import ModelGateway
from src.gateway.vllm_provider import VLLMProvider
from src.runtime_config import parse_env_text

ROOT = Path(__file__).resolve().parents[1]


def test_clients_take_the_model_name_from_the_setting(monkeypatch):
    monkeypatch.setenv("GENERATION_MODEL_ID", "some-served-name")
    assert VLLMProvider().generation_model == "some-served-name"
    assert ModelGateway().provider.generation_model == "some-served-name"
    assert VLLMProvider(generation_model="explicit").generation_model == "explicit"


def test_without_the_setting_the_built_in_name_is_unchanged(monkeypatch):
    monkeypatch.delenv("GENERATION_MODEL_ID", raising=False)
    assert VLLMProvider().generation_model == "Qwen/Qwen3.8-27B"


def test_shipped_settings_name_no_host_specific_reader_and_route_images_to_the_vision_reader():
    values = parse_env_text((ROOT / "config" / "runtime.env").read_text())
    assert "GENERATION_SERVICE_URL" not in values and "GENERATION_MODEL_ID" not in values      # built-in defaults apply
    assert values["GENERATION_VISION_URL"] == "http://127.0.0.1:8004"
    assert values["GENERATION_VISION_MODEL_ID"] == "openbmb/MiniCPM-o-4_5"


def test_the_search_agent_follows_the_environment_over_its_config_file(monkeypatch):
    from src.agent.service import SearchAgent
    monkeypatch.setenv("GENERATION_SERVICE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("GENERATION_MODEL_ID", "some-served-name")
    provider = SearchAgent().gateway.provider
    assert (provider.generation_url, provider.generation_model) == ("http://127.0.0.1:1", "some-served-name")


def _sent(monkeypatch, vision_url):
    """Where a text request and an image request go, and which model each names."""
    monkeypatch.setenv("GENERATION_VISION_URL", vision_url)
    monkeypatch.setenv("GENERATION_VISION_MODEL_ID", "sees")
    provider = VLLMProvider(generation_url="http://127.0.0.1:1", generation_model="reads")
    posts = []

    class Reply:
        status_code, text = 200, ""
        content = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

        def json(self):
            return json.loads(self.content)

    monkeypatch.setattr(provider, "_post_with_retry", lambda url, payload, req_id: posts.append((url, payload["model"])) or Reply())
    picture = io.BytesIO()
    Image.new("RGB", (4, 4)).save(picture, "PNG")
    provider.generate("text only")
    provider.generate("with a picture", media=[picture.getvalue()])
    return posts


def test_only_requests_with_images_go_to_the_vision_reader(monkeypatch):
    chat = "/v1/chat/completions"
    assert _sent(monkeypatch, "http://127.0.0.1:2") == [("http://127.0.0.1:1" + chat, "reads"), ("http://127.0.0.1:2" + chat, "sees")]


def test_without_a_vision_reader_images_go_to_the_main_reader(monkeypatch):
    chat = "/v1/chat/completions"
    assert _sent(monkeypatch, "") == [("http://127.0.0.1:1" + chat, "reads")] * 2
