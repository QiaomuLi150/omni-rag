"""Requests are spread over several MiniCPM-o instances; an unreachable one is skipped."""

import threading
import time

import pytest

import src.minicpmo_client as mc


def test_endpoints_are_parsed_from_a_comma_list():
    assert mc.parse_endpoints("http://a:1/, http://b:2 ,") == ["http://a:1", "http://b:2"]
    assert mc.parse_endpoints("") == ["http://127.0.0.1:8004"]
    client = mc.MiniCPMOClient(base_url="http://a:1,http://b:2")
    assert client.base_urls == ["http://a:1", "http://b:2"] and client.base_url == "http://a:1"


def test_concurrent_requests_go_to_the_least_busy_instance(monkeypatch):
    # Other client tests may leave idle endpoints in the process-local pool.
    # Isolate this test's pool instead of weakening its exact cleanup check.
    monkeypatch.setattr(mc, "_IN_FLIGHT", {})
    seen, gate = [], threading.Barrier(4)

    class _Resp(dict):
        pass

    def fake_post_to(self, base, endpoint, payload):
        seen.append(base)
        gate.wait(timeout=5)  # hold every request in flight until all four have been placed
        return _Resp({"text": base})

    monkeypatch.setattr(mc.MiniCPMOClient, "_post_to", fake_post_to)
    client = mc.MiniCPMOClient(base_url="http://a:1,http://b:2")
    threads = [threading.Thread(target=client.generate_text, args=("q",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert sorted(seen) == ["http://a:1", "http://a:1", "http://b:2", "http://b:2"]
    assert mc.in_flight() == {"http://a:1": 0, "http://b:2": 0}


def test_unreachable_instance_is_skipped(monkeypatch):
    class _Resp(dict):
        pass

    calls = []

    def fake_post_to(self, base, endpoint, payload):
        calls.append(base)
        if base == "http://down:1":
            raise mc.MiniCPMOConnectionError("refused")
        return _Resp({"text": "ok"})

    monkeypatch.setattr(mc.MiniCPMOClient, "_post_to", fake_post_to)
    client = mc.MiniCPMOClient(base_url="http://down:1,http://up:2")
    for _ in range(3):
        assert client.generate_text("q")["text"] == "ok"
    assert "http://up:2" in calls


def test_errors_other_than_connection_are_not_retried_elsewhere(monkeypatch):
    calls = []

    def fake_post_to(self, base, endpoint, payload):
        calls.append(base)
        raise mc.MiniCPMOInvalidMediaError("bad audio")

    monkeypatch.setattr(mc.MiniCPMOClient, "_post_to", fake_post_to)
    with pytest.raises(mc.MiniCPMOInvalidMediaError):
        mc.MiniCPMOClient(base_url="http://a:1,http://b:2").generate_text("q")
    assert len(calls) == 1


def test_all_instances_unreachable_raises(monkeypatch):
    def fake_post_to(self, base, endpoint, payload):
        raise mc.MiniCPMOConnectionError(f"refused {base}")

    monkeypatch.setattr(mc.MiniCPMOClient, "_post_to", fake_post_to)
    with pytest.raises(mc.MiniCPMOConnectionError):
        mc.MiniCPMOClient(base_url="http://a:1,http://b:2").generate_text("q")
