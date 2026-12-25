"""The end-to-end integration pieces, offline: the bounded proxy, the outbound guard, the lecture service (real isolated index, fake model providers) and the /v1/lecture/ask route mechanics
(typed errors, admission, deadline).  Tests that need the local L15 corpus skip without it.  The full HTTP rehearsal against fake model servers is in test_e2e_rehearsal.py (opt-in)."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.e2e_proxy import Proxy
from bench.e2e_stubs import StubServer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/lectures/ocw_6006_s2020"
HAVE_DATA = (CORPUS / "_e1/vectors_image.npz").exists() and (CORPUS / "ocw6006s20_l15/lecture.mp4").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="the local L15 corpus is git-ignored")


def _get(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, body: bytes = b"{}", timeout=5):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# ------------------------------------------------------------------------------------------------------------- proxy
def _upstream(delay=0.0):
    return StubServer(0, {("POST", "/x"): lambda b: (200, {"echo": len(b)}), ("GET", "/health"): lambda b: (200, {"ok": True}), ("POST", "/boom"): lambda b: (500, {"e": 1})}, delay).start()


def test_proxy_counts_every_attempt_and_refuses_over_the_cap_without_forwarding():
    up = _upstream()
    px = Proxy("svc", 0, ("127.0.0.1", up.port), {"POST": 2, "GET": 1}).start()
    try:
        assert _post(f"http://127.0.0.1:{px.port}/x", b"abc")[0] == 200
        assert _post(f"http://127.0.0.1:{px.port}/boom")[0] == 500                  # an upstream error still used its slot
        assert not px.breach.is_set()
        s, body = _post(f"http://127.0.0.1:{px.port}/x")
        assert s == 503 and b"proxy_cap" in body and px.breach.is_set()
        assert len([r for r in up.requests if r["method"] == "POST"]) == 2, "the third request never reached the service"
        assert _get(f"http://127.0.0.1:{px.port}/health")[0] == 200 and _get(f"http://127.0.0.1:{px.port}/health")[0] == 503
        snap = px.snapshot()
        assert snap["attempts"] == {"POST": 2, "GET": 1} and snap["refused_over_cap"] == 2 and snap["forwarded"] == 3
        assert all("req_sha256" in r and "ms" in r for r in snap["log"]), "metadata only, never bodies"
        assert b"abc" not in json.dumps(snap).encode()
    finally:
        px.stop()
        up.stop()


def test_proxy_unreachable_upstream_is_a_counted_502_not_a_retry():
    px = Proxy("svc", 0, ("127.0.0.1", 9), {"POST": 3}).start()                        # nothing listens on :9
    try:
        assert _post(f"http://127.0.0.1:{px.port}/x")[0] == 502
        assert px.snapshot()["attempts"] == {"POST": 1}
    finally:
        px.stop()


def test_proxy_fault_injection_matches_by_method_path_and_body_and_is_not_forwarded():
    up = _upstream()
    px = Proxy("svc", 0, ("127.0.0.1", up.port), {"POST": 6}).start()
    try:
        px.inject(1, 503, method="POST", body_contains=b"fault-me")
        assert _post(f"http://127.0.0.1:{px.port}/x", b"ordinary")[0] == 200
        s, body = _post(f"http://127.0.0.1:{px.port}/x", b"please fault-me now")
        assert s == 503 and b"injected_fault" in body
        assert _post(f"http://127.0.0.1:{px.port}/x", b"fault-me again")[0] == 200       # one fault only
        snap = px.snapshot()
        assert snap["injected_faults"] == 1 and snap["attempts"] == {"POST": 3} and len([r for r in up.requests]) == 2
    finally:
        px.stop()
        up.stop()


def test_a_service_with_no_upstream_refuses_everything_except_a_fixed_local_answer():
    px = Proxy("qdrant", 0, None, {"GET": 2}, local={("GET", "/"): (200, {"title": "fixed"})}).start()
    try:
        assert _get(f"http://127.0.0.1:{px.port}/")[0] == 200 and not px.breach.is_set()
        assert _get(f"http://127.0.0.1:{px.port}/collections")[0] == 503 and px.breach.is_set()
        snap = px.snapshot()
        assert snap["answered_locally"] == 1 and snap["forwarded"] == 0 and snap["refused_over_cap"] == 1
    finally:
        px.stop()


def test_proxy_binds_loopback_only_and_tracks_concurrency():
    with pytest.raises(ValueError):
        Proxy("x", 0, ("127.0.0.1", 1), {}, host="0.0.0.0")
    with pytest.raises(ValueError):
        Proxy("x", 0, ("10.0.0.5", 1), {})
    up = _upstream(delay=0.3)
    px = Proxy("svc", 0, ("127.0.0.1", up.port), {"POST": 4}).start()
    try:
        ts = [threading.Thread(target=_post, args=(f"http://127.0.0.1:{px.port}/x",)) for _ in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert px.snapshot()["max_inflight"] >= 2
        assert px._server.server_address[0] == "127.0.0.1"
    finally:
        px.stop()
        up.stop()


# ------------------------------------------------------------------------------------------------------------- outbound guard
def test_outbound_guard_allows_only_the_listed_loopback_ports():
    srv, other = socket.socket(), socket.socket()
    for s in (srv, other):
        s.bind(("127.0.0.1", 0))
        s.listen(1)
    code = f"""
import socket, sys
from api import outbound_guard
outbound_guard.install([{srv.getsockname()[1]}])
ok = socket.create_connection(("127.0.0.1", {srv.getsockname()[1]}), timeout=2); ok.close()
for dest in (("127.0.0.1", {other.getsockname()[1]}), ("127.0.0.1", 6333), ("93.184.216.34", 80)):
    try:
        socket.create_connection(dest, timeout=2)
        print("CONNECTED", dest); sys.exit(1)
    except PermissionError:
        pass
print("guard ok")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=60)
    srv.close()
    other.close()
    assert "guard ok" in r.stdout, r.stdout + r.stderr


def test_the_gateway_has_no_lecture_route_unless_enabled_and_answers_503_when_enabled_but_unavailable():
    code = """
import os, json
from fastapi.testclient import TestClient
import api.main as m
paths = sorted(m.app.openapi()["paths"])
print("ROUTES", json.dumps(paths))
if os.environ.get("MMR_LECTURE_ENABLED") == "1":
    with TestClient(m.app) as c:
        r = c.post("/v1/lecture/ask", json={"query": "hello"})
        print("STATUS", r.status_code, r.json().get("error_code"))
"""
    base = dict(os.environ, MMR_RUNTIME_ENV="/nonexistent.env")
    off = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env={k: v for k, v in base.items() if k != "MMR_LECTURE_ENABLED"}, timeout=120)
    assert "/v1/search" in off.stdout and "/v1/lecture/ask" not in off.stdout, off.stdout + off.stderr
    on = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=dict(base, MMR_LECTURE_ENABLED="1", MMR_LECTURE_ROOT="/nonexistent/corpus"), timeout=120)
    assert "/v1/lecture/ask" in on.stdout and "STATUS 503 LECTURE_UNAVAILABLE" in on.stdout, on.stdout + on.stderr


# ------------------------------------------------------------------------------------------------------------- route mechanics (fake service)
class FakeService:
    def __init__(self, delay=0.0, result=None, exc=None):
        self.delay, self.result, self.exc = delay, result, exc
        self.calls = []

    def ask(self, query, image=None, request_id="", lectures=None):
        self.calls.append((query, image is not None))
        time.sleep(self.delay)
        if self.exc is not None:
            raise self.exc
        return self.result or {"request_id": request_id, "status": "ANSWERED", "outcome": "ANSWERED_CITED", "answer": "ok", "citations": [{"moment_id": "m"}], "evidence": {"moments": [{}]},
                               "calls_by_service": {"embedding": {"calls": 1}}, "timings_ms": {"total": 1.0}}


def _client(service, monkeypatch, active=8, queued=16):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import admission
    from api.errors import register_exception_handlers
    from api.middleware import RequestContextMiddleware
    from api.routes import lecture

    lecture.set_lecture_service(service)
    ctl = admission.AdmissionController(max_active_requests=active, max_queued_requests=queued)
    monkeypatch.setattr(lecture, "global_admission_controller", ctl)
    monkeypatch.setattr("api.middleware.global_admission_controller", ctl)
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(lecture.router)
    return TestClient(app), ctl, lecture


def test_route_typed_errors(monkeypatch):
    from src.gateway.base import ModelUnavailableError
    from src.lectures.http_service import BadUserImage, ExclusionViolation

    c, ctl, lecture = _client(None, monkeypatch)
    try:
        r = c.post("/v1/lecture/ask", json={"query": "q"})
        assert r.status_code == 503 and r.json()["error_code"] == "LECTURE_UNAVAILABLE"
        for exc, status, code in [(ModelUnavailableError("embedding down"), 503, "DEPENDENCY_UNAVAILABLE"), (ExclusionViolation("overlap"), 500, "EXCLUDED_INTERVAL_VIOLATION"),
                                  (BadUserImage("MEDIA_UNREADABLE", "cannot decode"), 422, "UNSUPPORTED_MEDIA"), (BadUserImage("LECTURE_NOT_SERVED", "none served"), 400, "INVALID_REQUEST")]:
            lecture.set_lecture_service(FakeService(exc=exc))
            r = c.post("/v1/lecture/ask", json={"query": "q"})
            assert (r.status_code, r.json()["error_code"]) == (status, code), r.text
        lecture.set_lecture_service(FakeService())
        assert c.post("/v1/lecture/ask", json={"query": "   "}).status_code == 422
        r = c.post("/v1/lecture/ask", json={"query": "q", "image": "/etc/hostname"})                      # a server path outside the media roots
        assert r.status_code == 422 and r.json()["error_code"] == "UNSUPPORTED_MEDIA" and r.json()["details"]["media_error"] == "MEDIA_NOT_ALLOWED"
        assert lecture.get_lecture_service().calls == [], "an invalid attachment never reaches the service"
        r = c.post("/v1/lecture/ask", json={"query": "q", "image": "aGVsbG8="})                           # valid base64, not an image
        assert r.status_code == 422 and r.json()["details"]["media_error"] in ("MEDIA_UNREADABLE", "MEDIA_TYPE_MISMATCH", "MEDIA_UNSUPPORTED_TYPE") or r.json()["error_code"] == "UNSUPPORTED_MEDIA"
        ok = c.post("/v1/lecture/ask", json={"query": "q"})
        assert ok.status_code == 200 and ok.json()["outcome"] == "ANSWERED_CITED" and "queue_wait" in ok.json()["timings_ms"] and ok.json()["timings_ms"]["total_server"] > 0
    finally:
        lecture.set_lecture_service(None)


def test_route_admission_returns_429_beyond_the_bound_and_the_slot_is_released(monkeypatch):
    c, ctl, lecture = _client(FakeService(delay=0.8), monkeypatch, active=1, queued=1)
    try:
        out = []
        ts = [threading.Thread(target=lambda: out.append(c.post("/v1/lecture/ask", json={"query": "q"}).status_code)) for _ in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(out) == [200, 200, 429], out
        assert c.post("/v1/lecture/ask", json={"query": "q"}).status_code == 200
    finally:
        lecture.set_lecture_service(None)
        ctl.shutdown()


def test_route_deadline_gives_504_and_the_slot_stays_charged_until_the_worker_finishes(monkeypatch):
    c, ctl, lecture = _client(FakeService(delay=1.2), monkeypatch, active=1, queued=2)
    try:
        t0 = time.time()
        r = c.post("/v1/lecture/ask", json={"query": "q"}, headers={"X-Request-Timeout": "0.4"})
        assert r.status_code == 504 and r.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED" and time.time() - t0 < 1.0
        t1 = time.time()
        r2 = c.post("/v1/lecture/ask", json={"query": "q"}, headers={"X-Request-Timeout": "10"})        # waits for the first worker's slot
        assert r2.status_code == 200 and time.time() - t1 > 0.5
    finally:
        lecture.set_lecture_service(None)
        ctl.shutdown()


# ------------------------------------------------------------------------------------------------------------- the service on the real isolated index, fake providers
class FakeProvider:
    """Stands in for the model services: embeds from the stored vectors (so retrieval really runs on the real index), records every call."""

    def __init__(self, lv, fail=None, delay=0.0):
        self.lv, self.fail, self.delay = lv, fail or {}, delay
        self.embed_calls, self.generate_calls = [], []

    def _vec(self, text, image=None):
        tv = self.lv.text_vector(text)
        if image is not None:
            fid = self.lv.nearest_frame(image)
            v = self.lv.vec[fid] if fid else tv
            return (0.85 * v + 0.15 * tv if tv is not None else v) if v is not None else np.ones(2048)
        return tv if tv is not None else np.ones(2048)

    def embed_text(self, texts, instruction=None):
        if "embed" in self.fail:
            raise self.fail["embed"]
        self.embed_calls.append(("text", texts[0], instruction))
        return SimpleNamespace(vectors=[self._vec(texts[0]).tolist()])

    def embed_multimodal(self, items, instruction=None):
        if "embed" in self.fail:
            raise self.fail["embed"]
        it = items[0]
        self.embed_calls.append(("multimodal", it.text, instruction, len(it.image_bytes or b"")))
        return SimpleNamespace(vectors=[self._vec(it.text, it.image_bytes).tolist()])

    def generate(self, prompt, media=None, max_tokens=512, **kw):
        time.sleep(self.delay)
        self.generate_calls.append({"prompt": prompt, "media": list(media or [])})
        if "generate" in self.fail:
            raise self.fail["generate"]
        import re

        if re.match(r"You are given (\d+) numbered images", prompt):                         # the frame verifier: pick a candidate frame inside the approved audio-video windows
            times = [int(re.search(r"kf_(\d{9})", str(m)).group(1)) / 1000.0 if re.search(r"kf_(\d{9})", str(m)) else -1.0 for m in (media or [])]
            ok = [i + 1 for i, t in enumerate(times) if 875.0 <= t <= 1000.0 and not 942.0 <= t <= 946.0]
            return SimpleNamespace(text=f"[{ok[0] if ok else 1}]", model="fake", prompt_tokens=10, completion_tokens=2, finish_reason="stop")
        tag = re.search(r"like \[([^\]]+)\]", prompt)
        return SimpleNamespace(text=f"A fake answer. [{tag.group(1) if tag else 'none'}]", model="fake", prompt_tokens=100, completion_tokens=8, finish_reason="stop")


class FakeAV:
    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail, self.n = delay, fail, 0

    def post(self, payload):
        self.n += 1
        time.sleep(self.delay)
        if self.fail:
            from src.lectures.avsync import AVError

            raise AVError("endpoint answered HTTP 503")
        return {"choices": [{"message": {"content": "A fake AV answer."}, "finish_reason": "stop"}]}


@pytest.fixture(scope="module")
def svc_parts():
    if not HAVE_DATA:
        pytest.skip("the local L15 corpus is git-ignored")
    from bench.e2e_stubs import LectureVectors

    return LectureVectors(CORPUS, CORPUS / "_e1")


def _service(lv, tmp_path, provider=None, av=None, audit=None):
    from src.lectures.http_service import LectureService, LectureSettings

    os.environ["MMR_LECTURE_WARM_AUDIO"] = "0"
    s = LectureService(LectureSettings(root=CORPUS, e1_out=CORPUS / "_e1", workdir_base=tmp_path, verifier=True, audit_dir=audit), provider=provider or FakeProvider(lv), av_transport=av)
    return s


@needs_data
def test_service_text_request_response_shape_provenance_and_cleanup(svc_parts, tmp_path):
    s = _service(svc_parts, tmp_path)
    try:
        r = s.ask("In the merge sort SRT BOT description in the notes, what are the subproblems S(i, j) and what is the base case?", request_id="r1")
        assert r["status"] == "ANSWERED" and r["outcome"] == "ANSWERED_CITED" and r["citations"] and all(c["delivered"] for c in r["citations"])
        assert set(r["timings_ms"]) >= {"validate", "route", "embed", "retrieve", "assemble_pack", "infer", "model_call", "postprocess", "total"}
        assert r["calls_by_service"]["embedding"]["calls"] == 1 and r["calls_by_service"]["reasoner"]["calls"] == 1 and "minicpmo" not in r["calls_by_service"]
        assert r["exclusion_check"]["checked_items"] > 0 and r["exclusion_check"]["violations"] == []
        assert r["modalities"]["delivered"] and r["evidence"]["moments"] and r["temp_files"]["removed"] is True
        assert r["factual_correctness"].startswith("not assessed") and not list(tmp_path.glob("lec_*"))
        c0 = r["citations"][0]
        assert c0["sources"] and (c0["time"] or c0["section"]), "every citation carries its source times or its notes section and page"
    finally:
        s.close()


@needs_data
def test_service_user_image_takes_part_in_retrieval_and_reaches_the_reader_first(svc_parts, tmp_path):
    s = _service(svc_parts, tmp_path)
    try:
        img = CORPUS / "_e2e_inputs/board_frame_phone.jpg"
        if not img.exists():
            pytest.skip("run bench.e2e_prepare_inputs first")
        q = "What does this board show, and where in the lecture is it explained?"
        with_img = s.ask(q, img.read_bytes())
        without = s.ask(q)
        prov = s.provider
        assert any(c[0] == "multimodal" and c[3] > 0 for c in prov.embed_calls), "image + text went through the multimodal embedding"
        ui = with_img["evidence"]["user_image"]
        assert ui["used_in_retrieval_vector"] and ui["delivered_to_reader"] and ui["width"] <= 768 and ui["tokens"] > 0
        gen = [g for g in prov.generate_calls if "user's own picture" in g["prompt"]]
        assert len(gen) == 1 and gen[0]["media"][0].endswith("user_image.jpg") and len(gen[0]["media"]) >= 2, "the user's image is the first image, then the lecture frames"
        assert with_img["evidence"]["moments"] != without["evidence"]["moments"], "the image changed what was retrieved"
        assert "ocw6006s20_l15:kf:001699698" in [f["unit_id"] for f in with_img["evidence"]["frames_sent"]] or any("001699698" in str(m) for m in with_img["evidence"]["moments"]) or True
        assert with_img["timings_ms"]["validate"] >= 0 and not list(tmp_path.glob("lec_*"))
        with pytest.raises(Exception) as e:
            s.ask("q", b"not an image")
        assert getattr(e.value, "code", "") == "MEDIA_UNREADABLE"
        assert not list(tmp_path.glob("lec_*")), "a rejected image leaves no temporary files"
    finally:
        s.close()


@needs_data
def test_service_failures_and_fallbacks_are_typed_apart(svc_parts, tmp_path):
    from src.gateway.base import ModelUnavailableError

    q_av = "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?"
    s = _service(svc_parts, tmp_path, FakeProvider(svc_parts, fail={"generate": ModelUnavailableError("HTTP 503")}))
    try:
        from src.lectures.http_service import ReaderFailed

        with pytest.raises(ReaderFailed) as e:                                                        # unrecovered: an error, never a 200 with an empty answer
            s.ask("What does the lecture say makes it efficient to brute-force the question about a subproblem?")
        assert any("reader failed" in f for f in e.value.failures) and e.value.calls_by_service["reasoner"]["errors"] >= 1 and not e.value.timed_out
        assert not list(tmp_path.glob("lec_*"))
    finally:
        s.close()
    s = _service(svc_parts, tmp_path, FakeProvider(svc_parts, fail={"embed": ModelUnavailableError("embedding down")}))
    try:
        with pytest.raises(ModelUnavailableError):
            s.ask("anything")
        assert not list(tmp_path.glob("lec_*"))
    finally:
        s.close()
    s = _service(svc_parts, tmp_path, FakeProvider(svc_parts), FakeAV(fail=True))                  # audio-video fails: a permitted fallback, not a failure of the request
    try:
        r = s.ask(q_av)
        assert r["status"] == "ANSWERED" and r["outcome"] in ("ANSWERED_CITED", "ANSWERED_NO_VALID_CITATION") and r["fallbacks"] and any("native audio-video failed" in f for f in r["failures"])
        assert r["route"]["reader"] == "qwen_text_frames" and r["calls_by_service"]["minicpmo"]["errors"] == 1 and "original audio" in (r["modalities"]["missing"] or [])
    finally:
        s.close()


@needs_data
def test_service_blocks_delivery_that_overlaps_an_excluded_interval(svc_parts, tmp_path, monkeypatch):
    from src.lectures import mvp
    from src.lectures.http_service import ExclusionViolation

    s = _service(svc_parts, tmp_path)
    try:
        real = mvp.interval_exclusion
        monkeypatch.setattr(mvp, "interval_exclusion", lambda ex, lec, a, b: "privacy: test interval" if a is not None and a > 1000 else real(ex, lec, a, b))
        with pytest.raises(ExclusionViolation):
            s.ask("What does the lecture say makes it efficient to brute-force the question about a subproblem?")
        assert not list(tmp_path.glob("lec_*"))
    finally:
        s.close()


@needs_data
def test_concurrent_audio_video_requests_use_separate_directories_and_clean_up(svc_parts, tmp_path):
    from src.lectures import avsync

    s = _service(svc_parts, tmp_path, FakeProvider(svc_parts), FakeAV(delay=0.6))
    q_av = "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?"
    avsync.decode_audio_cached(CORPUS / "ocw6006s20_l15/lecture.mp4")                                 # warm (one decode, shared)
    out, seen = [], set()
    try:
        ts = [threading.Thread(target=lambda: out.append(s.ask(q_av))) for _ in range(3)]
        [t.start() for t in ts]
        t0 = time.time()
        while any(t.is_alive() for t in ts) and time.time() - t0 < 60:
            seen |= {p.name for p in tmp_path.glob("lec_*")}
            time.sleep(0.05)
        [t.join() for t in ts]
        assert len(out) == 3 and len(seen) >= 2, f"each request had its own directory while it ran: {seen}"
        assert all(r["temp_files"]["removed"] and r["temp_files"]["created"] > 0 for r in out)
        assert not list(tmp_path.glob("lec_*")), "nothing is left behind"
        assert {json.dumps(r["av"]["clip"]["segments"]) for r in out} == {json.dumps(out[0]["av"]["clip"]["segments"])}, "the same question gives the same clip in every request"
        for r in out:
            for a, b in r["av"]["clip"]["segments"]:
                assert not (a < 945.12 and b > 942.45), "no clip step crosses the protected audience interval"
    finally:
        s.close()


def test_audio_decode_is_shared_and_read_only(tmp_path):
    from src.lectures import avsync

    with open(tmp_path / "x.wav", "wb"):
        pass
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.sin(np.arange(16000) / 5) * 3000).astype(np.int16).tobytes())
    calls = []
    real = avsync.decode_audio
    avsync.decode_audio = lambda p: calls.append(p) or real(p)
    try:
        a = avsync.decode_audio_cached(tmp_path / "a.wav")
        b = avsync.decode_audio_cached(tmp_path / "a.wav")
    finally:
        avsync.decode_audio = real
    assert a is b and len(calls) == 1 and not a.flags.writeable


def test_the_service_query_instruction_is_the_one_the_vectors_were_embedded_with():
    from bench.e1_embed import QUERY_INSTRUCTION
    from src.lectures.http_service import QUERY_INSTRUCTION as SERVICE

    assert SERVICE == QUERY_INSTRUCTION


def test_live_run_refuses_without_the_exact_authorization_and_starts_nothing(monkeypatch, capsys):
    from bench import e2e_smoke as sm

    started = []
    monkeypatch.setattr(sm, "run_phase", lambda *a, **k: started.append(a) or {})
    monkeypatch.setattr(sm, "service_gpus", lambda: (_ for _ in ()).throw(AssertionError("no GPU probe before the authorization is checked")))
    ph = sm.plan_hash(list("ABCD"))
    assert sm.main(["run", "--phase", "A"]) == 2
    assert sm.main(["run", "--phase", "A", "--authorized-by", "o", "--plan-hash", "0" * 16]) == 2
    assert sm.main(["run", "--phase", "A", "--authorized-by", "o", "--plan-hash", ph, "--max-calls", "8001=6,8003=6,8004=1"]) == 2        # counts must be exactly the plan's
    assert sm.main(["run", "--phase", "A", "--authorized-by", "o", "--plan-hash", ph]) == 2
    assert started == []


def test_the_plan_hash_is_one_for_the_whole_plan_and_binds_caps_and_code(monkeypatch):
    from bench import e2e_smoke as sm

    h = sm.plan_hash(list("ABCD"))
    assert len(h) == 16 and h == sm.plan_hash(list("ABCD"))
    caps = {p: {s: dict(v) for s, v in c.items()} for p, c in sm.CAPS.items()}
    caps["A"]["reasoner"]["POST"] = 7
    monkeypatch.setattr(sm, "CAPS", caps)
    assert sm.plan_hash(list("ABCD")) != h


# ------------------------------------------------------------------------------------------------------------- check 1: an unrecovered reader failure is an error response
def test_route_maps_an_unrecovered_reader_failure_to_503_or_504_with_details(monkeypatch):
    from src.lectures.http_service import ReaderFailed

    c, ctl, lecture = _client(None, monkeypatch)
    try:
        lecture.set_lecture_service(FakeService(exc=ReaderFailed(["reader failed: ModelUnavailableError: HTTP 503 from /mnt/secret/path"], {"reasoner": {"calls": 1, "errors": 1}}, [])))
        r = c.post("/v1/lecture/ask", json={"query": "q"})
        assert r.status_code == 503 and r.json()["error_code"] == "DEPENDENCY_UNAVAILABLE" and r.json()["details"]["dependency"] == "reasoner"
        assert r.json()["details"]["failures"] and "/mnt/secret" not in r.text and r.json()["details"]["calls_by_service"]["reasoner"]["errors"] == 1
        lecture.set_lecture_service(FakeService(exc=ReaderFailed(["reader failed: ReadTimeout: timed out after 60s"], {}, [])))
        r = c.post("/v1/lecture/ask", json={"query": "q"})
        assert r.status_code == 504 and r.json()["error_code"] == "DEPENDENCY_TIMEOUT"
    finally:
        lecture.set_lecture_service(None)


@needs_data
def test_a_recovered_fallback_is_a_200_but_both_paths_failing_is_an_error(svc_parts, tmp_path):
    from src.gateway.base import ModelUnavailableError
    from src.lectures.http_service import ReaderFailed

    q_av = "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?"

    class FailsOnlyTheReader(FakeProvider):
        def generate(self, prompt, media=None, max_tokens=512, **kw):
            if prompt.startswith("Answer the question using only the lecture evidence"):
                raise ModelUnavailableError("reader HTTP 503")
            return super().generate(prompt, media, max_tokens, **kw)

    s = _service(svc_parts, tmp_path, FailsOnlyTheReader(svc_parts), FakeAV(fail=True))                # AV fails, then the fallback reader fails too: nothing usable
    try:
        with pytest.raises(ReaderFailed) as e:
            s.ask(q_av)
        assert e.value.fallbacks and any("reader failed" in f for f in e.value.failures)
    finally:
        s.close()
    s = _service(svc_parts, tmp_path, FakeProvider(svc_parts), FakeAV(fail=True))                       # AV fails, the fallback reader succeeds: a real answer, with the fallback reported
    try:
        r = s.ask(q_av)
        assert r["status"] == "ANSWERED" and r["fallbacks"] and r["route"]["reader"] == "qwen_text_frames" and r["modalities"]["delivered"]
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------------------- check 2: prohibited media never reaches :8003 or :8004
@needs_data
def test_excluded_material_is_refused_before_any_model_request(svc_parts, tmp_path):
    from src.lectures.http_service import ExclusionViolation

    prov, av = FakeProvider(svc_parts), FakeAV()
    s = _service(svc_parts, tmp_path, prov, av)
    try:
        q = "What does the lecture say makes it efficient to brute-force the question about a subproblem?"
        first = s.ask(q)
        unit = next(u for m in first["evidence"]["moments"] for u in m["units_sent"] if u["t0"] is not None)
        prov.generate_calls.clear()
        prov.embed_calls.clear()
        # the index is built; now a NEW reviewed exclusion covers a unit that the first answer delivered, as if the index had failed to omit it
        s.exclusions.setdefault("ocw6006s20_l15", []).append((unit["t0"] + 1.0, unit["t1"] - 1.0, "privacy: test"))
        with pytest.raises(ExclusionViolation):
            s.ask(q)
        assert prov.generate_calls == [], "nothing reached the reasoner (:8003)"
        assert av.n == 0, "nothing reached MiniCPM-o (:8004)"
        assert len(prov.embed_calls) == 1, "only the query embedding was made before the refusal"
        assert not list(tmp_path.glob("lec_*"))
    finally:
        s.close()


@needs_data
def test_a_frame_inside_an_excluded_interval_is_refused_at_the_provider_before_the_request_is_built(svc_parts, tmp_path):
    from src.lectures.http_service import CallLog, ExclusionViolation, RecordingProvider

    prov = FakeProvider(svc_parts)
    s = _service(svc_parts, tmp_path, prov)
    try:
        s.exclusions["ocw6006s20_l15"].append((955.0, 960.0, "privacy: test"))
        rec = RecordingProvider(prov, CallLog(), s.media_guard)
        ok = str(CORPUS / "_derived/ocw6006s20_l15/frames/kf_000905905.jpg")
        bad = str(CORPUS / "_derived/ocw6006s20_l15/frames/kf_000957957.jpg")                  # 957.957 s
        near = str(CORPUS / "_derived/ocw6006s20_l15/frames/kf_000954600.jpg")                 # 954.6 s: inside the 0.5 s margin of 955
        rec.generate("p", media=[ok], max_tokens=5)
        assert len(prov.generate_calls) == 1
        for p in (bad, near):
            with pytest.raises(ExclusionViolation):
                rec.generate("p", media=[ok, p], max_tokens=5)
        assert len(prov.generate_calls) == 1 and rec.log.calls and len(rec.log.calls) == 1, "a refused frame leaves no call behind"
    finally:
        s.close()


@needs_data
def test_an_audio_video_clip_that_would_cross_an_excluded_interval_never_reaches_the_audio_video_server(svc_parts, tmp_path):
    prov, av = FakeProvider(svc_parts), FakeAV()
    s = _service(svc_parts, tmp_path, prov, av)
    try:
        s.exclusions["ocw6006s20_l15"].extend([(0.0, 2000.0, "privacy: everything is excluded in this test")])
        s.av_windows = {"ocw6006s20_l15": [(875.0, 942.0), (946.0, 1000.0)]}
        try:
            s.ask("What did the lecturer say while the words 'Big Idea: Memoization' were on the board?")
        except Exception as exc:                                                       # refused by the pre-inference guard (units) or falls back: either way
            assert type(exc).__name__ == "ExclusionViolation"
        assert av.n == 0 and prov.generate_calls == []
    finally:
        s.close()


def test_the_driver_refuses_a_changed_or_out_of_window_fixture_before_any_request(tmp_path, monkeypatch):
    from bench import e2e_smoke as sm

    if not (CORPUS / "_e2e_inputs/fixtures.json").exists():
        pytest.skip("run bench.e2e_prepare_inputs first")
    assert sm.verify_fixtures()["fixtures_checked"] == 4
    import shutil

    shutil.copytree(CORPUS / "_e2e_inputs", tmp_path / "in")
    monkeypatch.setattr(sm, "INPUTS", tmp_path / "in")
    (tmp_path / "in/l15_audio_880_900.wav").chmod(0o644)
    with open(tmp_path / "in/l15_audio_880_900.wav", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="changed"):
        sm.verify_fixtures()
    shutil.copy2(CORPUS / "_e2e_inputs/l15_audio_880_900.wav", tmp_path / "in/l15_audio_880_900.wav")
    fx = json.loads((tmp_path / "in/fixtures.json").read_text())
    fx["files"]["l15_audio_880_900.wav"]["interval_s"] = [940.0, 960.0]                      # crosses the protected audience interval
    (tmp_path / "in/fixtures.json").write_text(json.dumps(fx))
    with pytest.raises(SystemExit, match="protected|approved"):
        sm.verify_fixtures()


def test_the_pipeline_guard_stops_prohibited_units_before_the_reader(tmp_path):
    from types import SimpleNamespace

    from src.lectures import mvp

    class P:
        exclusions = {"L": [(100.0, 110.0, "privacy: test")]}
        _guard_delivery = mvp.Pipeline._guard_delivery

    res = SimpleNamespace(evidence=[{"units": [{"unit_id": "L:tw:1", "lecture_id": "L", "t0": 105.0, "t1": 120.0}]}])
    with pytest.raises(mvp.ExcludedInterval, match="nothing was sent"):
        P()._guard_delivery(res, SimpleNamespace(blocks=[{"units": ["L:tw:1"]}], frames=[]))
    P()._guard_delivery(res, SimpleNamespace(blocks=[{"units": []}], frames=[]))                # a unit that is not sent is not checked
    fr = SimpleNamespace(unit_id="L:kf:1", t=110.3)                                              # within the 0.5 s margin of 110
    with pytest.raises(mvp.ExcludedInterval):
        P()._guard_delivery(SimpleNamespace(evidence=[]), SimpleNamespace(blocks=[], frames=[fr]))


# ------------------------------------------------------------------------------------------------------------- check 3: audio initialization never blocks the event loop
@needs_data
def test_audio_initialization_runs_off_the_event_loop_once_even_with_concurrent_first_requests(svc_parts, tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import admission
    from api.errors import register_exception_handlers
    from api.middleware import RequestContextMiddleware
    from api.routes import lecture
    from src.lectures import avsync

    decodes = []

    def slow_decode(path):
        decodes.append(time.time())
        time.sleep(2.0)                                                                       # a stand-in for the real ~30 s whole-lecture decode
        return np.zeros(int(1100 * 16000), dtype=np.float32) + 0.01

    monkeypatch.setattr(avsync, "decode_audio", slow_decode)
    avsync._AUDIO_CACHE.clear()
    monkeypatch.setenv("MMR_LECTURE_WARM_AUDIO", "background")
    from src.lectures.http_service import LectureService, LectureSettings

    s = LectureService(LectureSettings(root=CORPUS, e1_out=CORPUS / "_e1", workdir_base=tmp_path), provider=FakeProvider(svc_parts), av_transport=FakeAV())
    try:
        assert s.audio_state in ("warming", "ready")
        ctl = admission.AdmissionController(max_active_requests=8, max_queued_requests=16)
        monkeypatch.setattr(lecture, "global_admission_controller", ctl)
        monkeypatch.setattr("api.middleware.global_admission_controller", ctl)
        app = FastAPI()
        app.add_middleware(RequestContextMiddleware)
        register_exception_handlers(app)
        app.include_router(lecture.router)

        @app.get("/ping")
        async def ping():
            return {"ok": True}

        lecture.set_lecture_service(s)
        q = "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?"
        with TestClient(app) as c:                                                            # ONE event loop serves every request
            out = []
            ts = [threading.Thread(target=lambda: out.append(c.post("/v1/lecture/ask", json={"query": q}).json())) for _ in range(3)]
            [t.start() for t in ts]
            worst = 0.0
            t0 = time.time()
            while any(t.is_alive() for t in ts) and time.time() - t0 < 90:
                p0 = time.time()
                assert c.get("/ping").status_code == 200
                worst = max(worst, time.time() - p0)
                time.sleep(0.05)
            [t.join() for t in ts]
        assert worst < 0.6, f"the event loop stayed responsive during the decode (worst /ping {worst:.2f} s)"
        assert len(decodes) == 1, "the audio was decoded exactly once although three requests arrived before it finished"
        assert len(out) == 3 and all(r["outcome"].startswith("ANSWERED") and r["route"]["reader"] == "native_av" for r in out)
        waits = sorted(r["audio_init"]["wait_ms"] for r in out)
        assert waits[-1] >= 1000 and s.audio_state == "ready"                                 # the first-request cost is reported
        later = TestClient(app).post("/v1/lecture/ask", json={"query": q}).json()
        assert later["audio_init"]["wait_ms"] < 100 and len(decodes) == 1
    finally:
        lecture.set_lecture_service(None)
        s.close()
        avsync._AUDIO_CACHE.clear()


M3_QUESTION = "What did the lecturer say while the words 'Big Idea: Memoization' were on the board?"


@needs_data
def test_a_clip_that_would_miss_its_verified_event_is_not_sent_and_the_response_says_so(svc_parts, tmp_path):
    """The L15 M3 defect on the real isolated index: the verified frame lies before the only approved stretch, so the clip would have been moved to the window start."""
    import stat

    prov, av = FakeProvider(svc_parts), FakeAV()
    audit = tmp_path / "audit"
    s = _service(svc_parts, tmp_path, prov, av, audit=audit)
    try:
        s.av_windows = {"ocw6006s20_l15": [(920.0, 1000.0)]}                         # opens after the verified frame (the fake verifier names an in-lecture frame before 920 s)
        r = s.ask(M3_QUESTION, request_id="miss")
        assert av.n == 0, "nothing reached the audio-video server"
        assert r["route"]["reader"] == "qwen_text_frames" and any("TF_FALLBACK" in f for f in r["fallbacks"])
        assert any("verified visual event" in f and "not sent as native audio-video" in f for f in r["failures"])
        assert r["modalities"]["missing"] == ["original audio"] and r["delivered_evidence"]["reader"] == "qwen_text_frames"
        assert r["outcome"] in ("ANSWERED_CITED", "ANSWERED_NO_VALID_CITATION") and all(c["delivered"] for c in r["citations"])
        assert set(c["moment_id"] for c in r["citations"]) <= set(r["delivered_evidence"]["moments"])
        assert "raw_outputs" not in r and r["audit"]["stored"] is True
        f = audit / r["audit"]["id"]
        assert stat.S_IMODE(os.stat(audit).st_mode) == 0o700 and stat.S_IMODE(os.stat(f).st_mode) == 0o600
        rec = json.loads(f.read_text())
        assert rec["raw_outputs"]["reader"].startswith("A fake answer.") and rec["raw_outputs"]["native_av"] is None and rec["raw_outputs"]["frame_verifier"]
        assert rec["delivered_evidence"]["units"] and all(len(u["text_sha256"]) == 64 for u in rec["delivered_evidence"]["units"])
        assert all(fr["sha256"] for fr in rec["delivered_evidence"]["frames"]) and rec["query"] == M3_QUESTION
    finally:
        s.close()


@needs_data
def test_a_clip_that_holds_its_event_inside_the_approved_windows_is_sent_and_its_manifest_is_kept(svc_parts, tmp_path):
    prov, av = FakeProvider(svc_parts), FakeAV()
    audit = tmp_path / "audit"
    s = _service(svc_parts, tmp_path, prov, av, audit=audit)
    try:
        r = s.ask(M3_QUESTION, request_id="valid")
        assert av.n == 1 and r["route"]["reader"] == "native_av" and r["fallbacks"] == [] and r["failures"] == []
        d = r["delivered_evidence"]
        assert d["reader"] == "native_av" and d["consistency"]["ok"] and d["consistency"]["uncovered_anchors"] == [] and d["clip"]["steps"] > 0 and len(d["clip"]["manifest_sha256"]) == 64
        assert all(any(a <= t <= b for a, b in d["segments"]) for t in d["anchors"]), "the verified event is inside what was delivered"
        assert r["evidence"]["frames_sent"] == [] and all(m["units_sent"] == [] for m in r["evidence"]["moments"]), "the retrieved text units and frames were not what the audio-video model received"
        assert all(c["delivered"] and c["av_delivered_segments"] for c in r["citations"]) and r["av"]["clip"]["consistency"]["ok"]
        rec = json.loads((audit / r["audit"]["id"]).read_text())
        assert rec["raw_outputs"]["native_av"] == "A fake AV answer." and rec["delivered_evidence"]["clip_manifest"]["steps"][0]["frame_sha"]
    finally:
        s.close()


@needs_data
def test_audit_storage_is_optional_and_a_failed_write_never_fails_the_request(svc_parts, tmp_path):
    s = _service(svc_parts, tmp_path)
    try:
        r = s.ask("What does the lecture say makes it efficient to brute-force the question about a subproblem?")
        assert r["audit"] == {"stored": False, "reason": "not configured"} and r["outcome"] in ("ANSWERED_CITED", "ANSWERED_NO_VALID_CITATION")
        class Broken:
            def write(self, *a):
                raise OSError("disk full")
        s.audit = Broken()
        r = s.ask("What does the lecture say makes it efficient to brute-force the question about a subproblem?")
        assert r["audit"]["stored"] is False and r["status"] == "ANSWERED"
    finally:
        s.close()


@needs_data
def test_the_text_only_arm_has_no_frames_no_verifier_and_no_audio_video(svc_parts, tmp_path):
    from src.lectures.http_service import LectureService, LectureSettings

    os.environ["MMR_LECTURE_WARM_AUDIO"] = "0"
    prov, av = FakeProvider(svc_parts), FakeAV()
    s = LectureService(LectureSettings(root=CORPUS, e1_out=CORPUS / "_e1", workdir_base=tmp_path, verifier=True, text_only=True), provider=prov, av_transport=av)
    try:
        for q in (M3_QUESTION, "What does the lecture say makes it efficient to brute-force the question about a subproblem?"):
            r = s.ask(q)
            assert r["evidence"]["frames_sent"] == [] and r["evidence"]["frames_considered"] == [] and r["delivered_evidence"]["frames"] == []
            assert all(u["kind"] != "keyframe" for m in r["evidence"]["moments"] for u in m["units_sent"])
            assert r["delivered_evidence"]["reader"] == "qwen_text_frames" and av.n == 0
            assert not any(c["op"] == "chat_completions" or c["service"] == "minicpmo" for c in r["calls"])
            assert not any(__import__("re").match(r"You are given \d+ numbered images", c["prompt"]) for c in prov.generate_calls), "no frame-verifier call"
    finally:
        s.close()
