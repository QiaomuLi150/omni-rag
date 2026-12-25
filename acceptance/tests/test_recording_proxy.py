"""Fault-injection tests for the recording proxy.  Fake providers only."""

import base64
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recording_proxy import (HTTP_ERROR, MALFORMED, NOT_SENT, OK, QDRANT_READS, UNKNOWN,  # noqa: E402
                             Listener, Operation, RecordingProxy)

KEY = b"0123456789abcdef-test"
CHAT = r"/v1/chat/completions"


class Fake:
    """A provider that records what reached it and misbehaves on request."""

    def __init__(self):
        self.mode = "ok"
        self.bodies = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.bodies.append(body)
                if fake.mode == "drop":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if fake.mode == "slow":
                    time.sleep(1.0)
                status = {"e500": 500, "e400": 400}.get(fake.mode, 200)
                data = b"not json" if fake.mode == "garbage" else json.dumps(
                    {"model": "m", "usage": {"prompt_tokens": 7, "completion_tokens": 2}}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            do_GET = do_PUT = do_DELETE = do_POST

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.address = ("127.0.0.1", self.server.server_address[1])

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    provider = Fake()
    yield provider
    provider.stop()


def make(tmp_path, upstream, *, ceiling=3, total=5, roots=(), timeout=5.0, journal="journal.jsonl", **op):
    listener = Listener("reader", upstream, [Operation("POST", CHAT, ceiling=ceiling, models=("m",), **op),
                                             Operation("GET", "/health", "read", 2)], timeout=timeout)
    return RecordingProxy([listener], tmp_path / journal, key=KEY, total_model_ceiling=total,
                          media_roots=roots).start()


def post(proxy, payload, path=CHAT, listener="reader", method="POST", headers=None):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    request = urllib.request.Request(proxy.url(listener) + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def body(text="q", **extra):
    return {"model": "m", "messages": [{"role": "user", "content": text}], **extra}


def reasons(proxy):
    return [r["reason"] for r in proxy.records if r["event"] == "refused"]


def outcomes(proxy):
    return [r["outcome"] for r in proxy.records if r["event"] == "outcome"]


def test_forwards_the_exact_bytes_and_journals_intent_before_outcome(tmp_path, fake):
    proxy = make(tmp_path, fake.address)
    proxy.begin_case("c", {"reader": 1})
    raw = b'{"model":"m",  "messages":[],"unicode":"\\u00e9"}'
    assert post(proxy, raw, headers={"X-Request-ID": "rid-1"})[0] == 200
    assert fake.bodies == [raw]
    assert [r["event"] for r in proxy.records] == ["intent", "outcome"]
    assert proxy.records[0]["request_id"] == "rid-1" and proxy.records[1]["usage"]["prompt_tokens"] == 7
    proxy.stop()


@pytest.mark.parametrize("payload,kwargs,reason", [
    (body(), {"path": "/v1/completions"}, "OPERATION_NOT_AUTHORIZED"),
    (body(), {"method": "PUT"}, "OPERATION_NOT_AUTHORIZED"),
    ({"model": "other"}, {}, "MODEL_NOT_AUTHORIZED"),
    (b"{broken", {}, "SERIALIZATION_FAILED_JSONDecodeError"),
    ([1], {}, "BODY_NOT_AN_OBJECT"),
    (body(image_base64="***"), {}, "MEDIA_NOT_DECODABLE"),
    (body(video_path="/etc/hostname"), {}, "MEDIA_PATH_OUTSIDE_APPROVED_ROOTS"),
    (body(url="http://example.invalid/a.png"), {}, "REMOTE_MEDIA_URL"),
])
def test_refusals_happen_before_transport(tmp_path, fake, payload, kwargs, reason):
    proxy = make(tmp_path, fake.address, roots=[tmp_path])
    proxy.begin_case("c", {"reader": 1})
    assert post(proxy, payload, **kwargs)[0] == 403
    assert fake.bodies == [] and reasons(proxy) == [reason]
    assert post(proxy, body())[0] == 403 and reasons(proxy)[-1] == "HALTED" and fake.bodies == []
    proxy.stop()


@pytest.mark.parametrize("case,op,total,reason", [
    ({"reader": 0}, 3, 5, "CASE_CEILING"), ({"reader": 9}, 0, 5, "OPERATION_CEILING"),
    ({"reader": 9}, 3, 0, "TOTAL_CEILING"), ({}, 3, 5, "CASE_CEILING"),
])
def test_an_exhausted_budget_never_reaches_the_provider(tmp_path, fake, case, op, total, reason):
    proxy = make(tmp_path, fake.address, ceiling=op, total=total)
    proxy.begin_case("c", case)
    assert post(proxy, body())[0] == 403 and fake.bodies == [] and reasons(proxy) == [reason]
    proxy.stop()


def test_no_model_dispatch_outside_a_case(tmp_path, fake):
    proxy = make(tmp_path, fake.address)
    assert post(proxy, body())[0] == 403 and fake.bodies == [] and reasons(proxy) == ["NO_ACTIVE_CASE"]
    proxy.stop()


def test_ceiling_is_exact_under_concurrency(tmp_path, fake):
    proxy = make(tmp_path, fake.address, ceiling=50, total=50)
    proxy.begin_case("c", {"reader": 4})
    threads = [threading.Thread(target=post, args=(proxy, body(str(i)))) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(fake.bodies) == 4 and proxy.model_attempts == 4
    proxy.stop()


def test_identical_resend_is_refused(tmp_path, fake):
    proxy = make(tmp_path, fake.address)
    proxy.begin_case("c", {"reader": 3})
    assert post(proxy, body())[0] == 200
    assert post(proxy, body())[0] == 403
    assert len(fake.bodies) == 1 and reasons(proxy) == ["RESEND_OF_IDENTICAL_REQUEST"]
    proxy.stop()


@pytest.mark.parametrize("mode,outcome", [("e500", HTTP_ERROR), ("e400", HTTP_ERROR), ("garbage", MALFORMED),
                                          ("drop", UNKNOWN), ("slow", UNKNOWN)])
def test_failures_are_classified_counted_and_halt_without_resend(tmp_path, fake, mode, outcome):
    fake.mode = mode
    proxy = make(tmp_path, fake.address, timeout=0.3)
    proxy.begin_case("c", {"reader": 3})
    post(proxy, body())
    assert outcomes(proxy) == [outcome] and len(fake.bodies) == 1 and proxy.model_attempts == 1
    fake.mode = "ok"
    assert post(proxy, body("again"))[0] == 403 and len(fake.bodies) == 1
    proxy.stop()


def test_unreachable_provider_is_not_sent_but_still_spends_the_slot(tmp_path):
    spare = socket.socket()
    spare.bind(("127.0.0.1", 0))
    address = spare.getsockname()
    spare.close()
    proxy = make(tmp_path, address)
    proxy.begin_case("c", {"reader": 3})
    assert post(proxy, body())[0] == 502 and outcomes(proxy) == [NOT_SENT] and proxy.model_attempts == 1
    proxy.stop()


def test_ceilings_and_halts_survive_a_restart(tmp_path, fake):
    proxy = make(tmp_path, fake.address, ceiling=1)
    proxy.begin_case("c", {"reader": 1})
    post(proxy, body())
    proxy.stop()
    again = make(tmp_path, fake.address, ceiling=1)
    again.begin_case("c", {"reader": 1})
    assert again.model_attempts == 1 and post(again, body("new"))[0] == 403
    assert reasons(again)[-1] == "OPERATION_CEILING" and len(fake.bodies) == 1
    again.stop()


def test_an_intent_without_outcome_halts_the_next_run(tmp_path, fake):
    proxy = make(tmp_path, fake.address)
    proxy.begin_case("c", {"reader": 1})
    post(proxy, body())
    proxy.stop()
    journal = tmp_path / "journal.jsonl"
    journal.write_text(journal.read_text().splitlines()[0] + "\n")     # crash after the intent
    again = make(tmp_path, fake.address)
    assert again.halt_reason == "PRIOR_INTENT_WITHOUT_OUTCOME"
    again.stop()


def test_nothing_is_forwarded_if_the_intent_cannot_be_made_durable(tmp_path, fake, monkeypatch):
    proxy = make(tmp_path, fake.address)
    proxy.begin_case("c", {"reader": 1})
    real = proxy._write

    def full_disk(entry):
        if entry["event"] == "intent":
            raise OSError("disk full")
        real(entry)

    monkeypatch.setattr(proxy, "_write", full_disk)
    assert post(proxy, body())[0] == 403 and fake.bodies == []
    proxy.stop()


def test_journal_holds_no_prompt_media_header_or_path(tmp_path, fake):
    media = tmp_path / "secret-name.mp4"
    media.write_bytes(b"video-bytes")
    image = base64.b64encode(b"private-image-bytes").decode()
    proxy = make(tmp_path, fake.address, roots=[tmp_path])
    proxy.begin_case("c", {"reader": 1})
    payload = body("a very private prompt", video_path=str(media), image_url={"url": "data:image/png;base64," + image})
    assert post(proxy, payload, headers={"Authorization": "Bearer sk-secret"})[0] == 200
    text = (tmp_path / "journal.jsonl").read_text()
    for forbidden in ("private prompt", "secret-name", str(tmp_path), "sk-secret", image):
        assert forbidden not in text
    parts = proxy.records[0]["media"]
    assert [(p["kind"], p["origin"], p["bytes"]) for p in parts] == [("video", "path", 11), ("image", "inline", 19)]
    proxy.stop()


def test_qdrant_listener_lets_reads_through_and_refuses_writes(tmp_path, fake):
    proxy = RecordingProxy([Listener("qdrant", fake.address, QDRANT_READS)], tmp_path / "q.jsonl", key=KEY,
                           total_model_ceiling=0).start()
    assert post(proxy, {}, "/collections/c/points/query", "qdrant")[0] == 200
    for method, path in [("PUT", "/collections/c/points"), ("POST", "/collections/c/points/delete"),
                         ("DELETE", "/collections/c"), ("PUT", "/collections/c"),
                         ("POST", "/collections/c/points/payload"), ("POST", "/collections/aliases")]:
        assert post(proxy, {}, path, "qdrant", method)[0] == 403, (method, path)
    assert len(fake.bodies) == 1
    proxy.stop()


def test_upstreams_must_be_loopback(tmp_path):
    with pytest.raises(ValueError):
        RecordingProxy([Listener("x", ("10.0.0.1", 80), [])], tmp_path / "j", key=KEY, total_model_ceiling=1)
    assert OK == "RESPONSE_OK"


def test_watched_markers_are_recorded_by_name_only(tmp_path, fake):
    proxy = make(tmp_path, fake.address)
    try:
        proxy.begin_case("c", {"reader": 2}, watch={"restricted": "ZQV-7341", "other": "NOT-THERE-1"})
        assert post(proxy, {"model": "m", "messages": [{"role": "user", "content": "number ZQV-7341."}]})[0] == 200
        assert post(proxy, {"model": "m", "messages": [{"role": "user", "content": "nothing"}]})[0] == 200
    finally:
        proxy.stop()
    assert [r["markers"] for r in proxy.records if r["event"] == "intent"] == [["restricted"], []]
    assert "ZQV-7341" not in (tmp_path / "journal.jsonl").read_text()


@pytest.mark.parametrize("marker", ["", "a/b", 'a"b', "a\\b", "a\nb"])
def test_a_marker_that_json_could_rewrite_is_refused(tmp_path, fake, marker):
    proxy = make(tmp_path, fake.address)
    try:
        with pytest.raises(ValueError):
            proxy.begin_case("c", {"reader": 1}, watch={"m": marker})
    finally:
        proxy.stop()
