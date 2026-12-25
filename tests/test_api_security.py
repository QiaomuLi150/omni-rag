"""API keys, request size limit and cross-origin settings."""

import pytest
from fastapi.testclient import TestClient

from api.admission import global_admission_controller
from api.dependencies import set_search_agent
from api.main import app
from api.security import cors_settings
from src.agent.schemas import AgentOutcome, AgentResponse, AgentTrace, AnswerStatus, StopReason


class _OkAgent:
    def run(self, query: str, **kwargs) -> AgentResponse:
        return AgentResponse(
            agent_run_id="t", query=query, status=AnswerStatus.ANSWERED, answer="ok",
            stop_reason=StopReason.EVIDENCE_SUFFICIENT, outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True, trace=AgentTrace(agent_run_id="t", original_query=query),
        )


@pytest.fixture()
def client(monkeypatch):
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_MAX_REQUEST_MB", "MMR_CORS_ORIGINS"):
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    set_search_agent(_OkAgent())
    yield TestClient(app)
    global_admission_controller.reset()
    set_search_agent(None)


def _search(client, **headers):
    return client.post("/v1/search", json={"query": "anything"}, headers=headers)


def test_open_when_no_key_is_configured(client):
    assert _search(client).status_code == 200


def test_key_is_required_once_configured(client, monkeypatch):
    monkeypatch.setenv("MMR_API_KEYS", "alpha-key, beta-key")
    resp = _search(client)
    assert resp.status_code == 401
    assert resp.json()["error_code"] == "UNAUTHORIZED"
    assert resp.headers["WWW-Authenticate"] == "Bearer"
    assert _search(client, **{"X-API-Key": "wrong"}).status_code == 401
    assert _search(client, Authorization="Bearer alpha-ke").status_code == 401, "a prefix of a key is not a key"


def test_valid_key_is_accepted_in_either_header(client, monkeypatch):
    monkeypatch.setenv("MMR_API_KEYS", "alpha-key, beta-key")
    assert _search(client, Authorization="Bearer alpha-key").status_code == 200
    assert _search(client, Authorization="bearer beta-key").status_code == 200
    assert _search(client, **{"X-API-Key": "beta-key"}).status_code == 200


def test_keys_can_come_from_a_file(client, monkeypatch, tmp_path):
    key_file = tmp_path / "keys.txt"
    key_file.write_text("# service accounts\nfile-key-1\n\nfile-key-2\n")
    monkeypatch.setenv("MMR_API_KEYS_FILE", str(key_file))
    assert _search(client).status_code == 401
    assert _search(client, **{"X-API-Key": "file-key-2"}).status_code == 200
    assert _search(client, **{"X-API-Key": "# service accounts"}).status_code == 401


def test_metrics_need_the_key_but_liveness_does_not(client, monkeypatch):
    monkeypatch.setenv("MMR_API_KEYS", "alpha-key")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "alpha-key"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/health/live").status_code == 200


def test_oversized_body_is_refused_before_it_is_processed(client, monkeypatch):
    monkeypatch.setenv("MMR_MAX_REQUEST_MB", "0.001")  # about one kilobyte
    big = client.post("/v1/search", json={"query": "q", "image": "A" * 5000})
    assert big.status_code == 413
    assert big.json()["error_code"] == "REQUEST_TOO_LARGE"
    assert _search(client).status_code == 200


def test_default_body_limit_admits_a_normal_upload(client):
    resp = client.post("/v1/search", json={"query": "q", "filters": {"padding": "A" * 200_000}})
    assert resp.status_code == 200


def test_no_cross_origin_access_unless_configured(monkeypatch):
    monkeypatch.delenv("MMR_CORS_ORIGINS", raising=False)
    settings = cors_settings()
    assert settings["allow_origins"] == [] and settings["allow_credentials"] is False


def test_wildcard_origin_never_carries_credentials(monkeypatch):
    monkeypatch.setenv("MMR_CORS_ORIGINS", "*")
    settings = cors_settings()
    assert settings["allow_origins"] == ["*"] and settings["allow_credentials"] is False


def test_named_origins_may_carry_credentials(monkeypatch):
    monkeypatch.setenv("MMR_CORS_ORIGINS", "https://search.example.com, https://admin.example.com")
    settings = cors_settings()
    assert settings["allow_origins"] == ["https://search.example.com", "https://admin.example.com"]
    assert settings["allow_credentials"] is True
