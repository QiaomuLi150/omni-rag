"""An agent injected for tests is called once, with the first call form its signature accepts."""

from types import SimpleNamespace

import pytest

from api.routes import search as search_route


def _request():
    return SimpleNamespace(query="q", filters={"f": 1}, request_options=SimpleNamespace(reranker_bypass_mode=None))


class _Recorder:
    def __init__(self):
        self.calls = []


def test_a_type_error_raised_inside_run_is_not_retried_with_other_arguments():
    class Broken(_Recorder):
        def run(self, query, **kwargs):
            self.calls.append(kwargs)
            raise TypeError("a bug inside the agent")

    agent = Broken()
    with pytest.raises(TypeError, match="a bug inside the agent"):
        search_route._execute_agent_sync(agent, _request(), "rid", 5.0)
    assert len(agent.calls) == 1


@pytest.mark.parametrize("form, expected", [
    ("modern", {"optional_filters", "custom_deadline_seconds", "reranker_bypass_mode"}),
    ("legacy", {"filters", "agent_run_id", "deadline_sec"}),
    ("bare", set()),
])
def test_each_supported_signature_gets_its_own_call_form(form, expected):
    class Modern(_Recorder):
        def run(self, query, optional_filters=None, custom_deadline_seconds=60.0, reranker_bypass_mode=None):
            self.calls.append({"optional_filters", "custom_deadline_seconds", "reranker_bypass_mode"})
            return "ok"

    class Legacy(_Recorder):
        def run(self, query, filters=None, agent_run_id="x", deadline_sec=60.0):
            self.calls.append({"filters", "agent_run_id", "deadline_sec"})
            return "ok"

    class Bare(_Recorder):
        def run(self, query):
            self.calls.append(set())
            return "ok"

    agent = {"modern": Modern, "legacy": Legacy, "bare": Bare}[form]()
    assert search_route._execute_agent_sync(agent, _request(), "rid", 5.0) == "ok"
    assert agent.calls == [expected]


def test_an_agent_with_no_supported_signature_is_refused_without_a_call():
    class Odd(_Recorder):
        def run(self, q, request_id, deadline_s):
            self.calls.append(1)

    agent = Odd()
    with pytest.raises(TypeError, match="none of the supported call forms"):
        search_route._execute_agent_sync(agent, _request(), "rid", 5.0)
    assert agent.calls == []
