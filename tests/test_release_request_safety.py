"""Public request limits and who may call a gateway that has no API key."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.admission import global_admission_controller
from api.dependencies import set_search_agent
from api.main import app
from api.routes import search as search_route
from api.routes.omni import OmniAskRequest, OmniRequestOptions
from src.gateway import production_controller as controller_module
from src.gateway.request_limits import (
    MAX_DOCUMENT_IDS, MAX_EVIDENCE_SEGMENTS, MAX_MAPPING_BYTES, MAX_RETRIEVAL_K,
)


class _Recorder:
    """Stands where the production controller does; any call means the request got through."""

    def __init__(self):
        self.calls = []

    def execute(self, query, **kwargs):
        from src.agent.schemas import AgentOutcome, AgentResponse, AgentTrace, AnswerStatus, StopReason

        self.calls.append(kwargs)
        return AgentResponse(
            agent_run_id="t", query=query, answer="ok", status=AnswerStatus.ANSWERED, outcome=AgentOutcome.ANSWERED_SUPPORTED, citations=[], evidence=[],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT, controller_sufficient=True,
            trace=AgentTrace(agent_run_id="t", original_query=query),
        )


@pytest.fixture()
def agent(monkeypatch):
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_CORS_ORIGINS", "MMR_ALLOW_UNAUTHENTICATED_NETWORK",
                 "MMR_MAX_REQUEST_MB"):
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    recorder = _Recorder()
    # Treat the recorder as the real agent, so the route dispatches to the controller.
    monkeypatch.setattr(search_route, "SearchAgent", _Recorder)
    monkeypatch.setattr(controller_module, "_controller_instance", recorder)
    set_search_agent(recorder)
    yield recorder
    global_admission_controller.reset()
    set_search_agent(None)


def _post(body, client=None, **headers):
    return (client or TestClient(app)).post("/v1/search", json={"query": "anything", **body}, headers=headers)


def _options(**options):
    return {"request_options": options}


# ------------------------------------------------------------------------ limits
@pytest.mark.parametrize("body", [
    _options(retrieval_k=1), _options(retrieval_k=MAX_RETRIEVAL_K),
    _options(max_evidence_segments=1), _options(max_evidence_segments=MAX_EVIDENCE_SEGMENTS),
    _options(reranker_bypass_mode="active"), _options(context_budget_mode="bounded_visual"),
    {"document_ids": [f"d{i}" for i in range(MAX_DOCUMENT_IDS)]},
])
def test_values_at_the_limit_are_accepted_unchanged(agent, body):
    assert _post(body).status_code == 200
    assert len(agent.calls) == 1
    for name, value in body.get("request_options", {}).items():
        assert agent.calls[0][name] == value, "nothing is clipped"


@pytest.mark.parametrize("body", [
    _options(retrieval_k=0), _options(retrieval_k=-1), _options(retrieval_k=MAX_RETRIEVAL_K + 1),
    _options(retrieval_k=10_000_000),
    _options(max_evidence_segments=0), _options(max_evidence_segments=-1),
    _options(max_evidence_segments=MAX_EVIDENCE_SEGMENTS + 1), _options(max_evidence_segments=1_000_000),
    _options(reranker_bypass_mode="anything"), _options(context_budget_mode="everything"),
    _options(evidence_replay_ids=["x" * 10_000]),
    {"document_ids": [f"d{i}" for i in range(MAX_DOCUMENT_IDS + 1)]},
    {"document_ids": ["x" * 10_000]},
    {"filters": {f"k{i}": 1 for i in range(200)}},
    {"filters": {"k": "x" * (MAX_MAPPING_BYTES + 1)}},
    {"source_context": {"text": "x" * (MAX_MAPPING_BYTES + 1)}},
    {"source_context": {"a": [[[[[[[[[[[["deep"]]]]]]]]]]]]}},
])
def test_excessive_values_are_rejected_before_any_work(agent, body):
    assert _post(body).status_code == 422
    assert agent.calls == []


@pytest.mark.parametrize("options", [{"retrieval_k": 10_000_000}, {"max_evidence_segments": -1}, {"reranker_bypass_mode": "x"}])
def test_the_omni_app_has_the_same_option_limits(options):
    with pytest.raises(ValidationError):
        OmniRequestOptions(**options)


def test_the_omni_app_bounds_supplied_context():
    with pytest.raises(ValidationError):
        OmniAskRequest(query="q", source_context={"text": "x" * (MAX_MAPPING_BYTES + 1)})


# ---------------------------------------------------------------------- exposure
def _client(peer="127.0.0.1", base="http://127.0.0.1:8000"):
    return TestClient(app, base_url=base, client=(peer, 50000))


def test_without_a_key_this_machine_is_served(agent):
    assert _post({}, _client()).status_code == 200
    assert _post({}, _client("::1", "http://localhost:8000")).status_code == 200


@pytest.mark.parametrize("peer", ["10.1.2.3", "192.168.1.20", "203.0.113.9", "::ffff:10.1.2.3"])
def test_without_a_key_other_machines_are_refused(agent, peer):
    response = _post({}, _client(peer))
    assert response.status_code == 403 and response.json()["error_code"] == "LOCAL_ACCESS_ONLY"
    assert agent.calls == []


def test_without_a_key_liveness_still_answers_other_machines(agent):
    assert _client("10.1.2.3").get("/health").status_code == 200
    assert _client("10.1.2.3").get("/metrics").status_code == 403


def test_without_a_key_a_rebound_host_name_is_refused(agent):
    assert _post({}, _client(base="http://attacker.example:8000")).status_code == 403
    assert agent.calls == []


@pytest.mark.parametrize("origin", ["http://attacker.example", "null"])
def test_without_a_key_a_foreign_web_page_is_refused(agent, origin):
    assert _post({}, _client(), Origin=origin).status_code == 403
    assert agent.calls == []


def test_local_and_listed_web_origins_are_served(agent, monkeypatch):
    assert _post({}, _client(), Origin="http://localhost:3000").status_code == 200
    monkeypatch.setenv("MMR_CORS_ORIGINS", "https://search.example.com")
    assert _post({}, _client(), Origin="https://search.example.com").status_code == 200


def test_network_access_without_a_key_needs_an_explicit_opt_in(agent, monkeypatch):
    monkeypatch.setenv("MMR_ALLOW_UNAUTHENTICATED_NETWORK", "1")
    assert _post({}, _client("10.1.2.3")).status_code == 200


def test_with_a_key_other_machines_are_served_when_they_present_it(agent, monkeypatch):
    monkeypatch.setenv("MMR_API_KEYS", "alpha-key")
    assert _post({}, _client("10.1.2.3")).status_code == 401
    assert _post({}, _client("10.1.2.3"), **{"X-API-Key": "alpha-key"}).status_code == 200


def test_an_unreadable_key_file_does_not_open_the_gateway(agent, monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_API_KEYS_FILE", str(tmp_path / "missing_keys.txt"))
    assert _post({}, _client()).status_code == 401
    assert _post({}, _client("10.1.2.3")).status_code == 401
    assert agent.calls == []
