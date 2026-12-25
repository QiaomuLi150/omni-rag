"""WP3: the Federated MVP v0 app, end to end on CPU. The REAL route, middleware, admission controller, dispatcher, executors and normalisers run; only the controller and the lecture service are fakes."""

import base64
import json
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.admission import global_admission_controller
from api.omni_app import REFUSED_PORTS, create_app
from api.routes.omni import LectureExecutor, LiveExecutor
from bench.omni_fakes import FakeController, FakeLectureService
from src.agent.schemas import AgentOutcome
from src.gateway.base import ModelUnavailableError
from src.lectures.http_service import ReaderFailed
from src.omni.evidence import to_json

KEY = "k-test-123"


def png_b64() -> str:
    ok, buf = cv2.imencode(".png", np.full((16, 16, 3), 120, np.uint8))
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH", "MMR_MEDIA_ROOTS"):          # MMR_MEDIA_ROOTS: other API tests import api.main, which loads runtime.env into os.environ
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    yield
    global_admission_controller.max_active_requests, global_admission_controller.max_queued_requests = 8, 16
    global_admission_controller.reset()


class Stack:
    def __init__(self, controller=None, service=None, with_live=True, with_lecture=True, **app_kw):
        self.controller = controller or FakeController()
        self.service = service or FakeLectureService()
        ex = {}
        if with_live:
            ex["live"] = LiveExecutor(lambda: self.controller)
        if with_lecture:
            ex["lecture"] = LectureExecutor(lambda: self.service)
        self.app = create_app(executors=ex, load_env=False, **app_kw)
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def ask(self, body, headers=None):
        return self.client.post("/v1/omni/ask", json=body, headers=headers or {})


@pytest.fixture
def stack():
    return Stack()


# ------------------------------------------------------------------------------------------------- both routes
def test_text_request_reaches_the_live_controller_and_only_it(stack):
    r = stack.ask({"query": "what is a b-tree?"}, headers={"X-Request-ID": "rid-1"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "rid-1"
    b = r.json()
    assert len(stack.controller.calls) == 1 and stack.service.calls == []
    call = stack.controller.calls[0]
    assert call["query"] == "what is a b-tree?" and call["request_id"] == "rid-1" and call["image"] is None and call["audio"] is None and call["video"] is None
    assert call["retrieval_only"] is False and 0 < call["custom_deadline_seconds"] <= 60
    assert (b["backend"], b["dispatch"]["rule"], b["request_id"], b["ok"], b["supported"]) == ("live", "R2", "rid-1", True, True)
    assert b["route"]["backend_route"] == "FAKE_ROUTE" and b["evidence"]["delivered_ids"] and b["native_format"] == "AgentResponse.to_dict"
    assert "one backend per request" in b["system"] and "two-channel" in b["system"]


def test_lecture_scoped_request_reaches_the_lecture_service_and_only_it(stack):
    r = stack.ask({"query": "what does the lecture say about hashing?", "lectures": ["fakelec"]}, headers={"X-Request-ID": "rid-2"})
    assert r.status_code == 200
    b = r.json()
    assert stack.service.calls == [{"query": "what does the lecture say about hashing?", "image_bytes": None, "request_id": "rid-2", "lectures": ["fakelec"]}] and stack.controller.calls == []
    assert (b["backend"], b["dispatch"]["rule"], b["route"]["reader"]) == ("lecture", "R1", "qwen_text_frames")
    assert b["evidence"]["selected_ids"][0] == "fakelec@10-40" and b["citations"][0]["id_kind"] == "moment_id" and b["native_format"] == "LectureService.ask"
    assert b["native"]["factual_correctness"] == "not assessed (human-only)"


def test_lecture_request_with_a_user_image_sends_the_decoded_bytes():
    s = Stack()
    r = s.ask({"query": "what is this?", "backend": "lecture", "image": png_b64()})
    assert r.status_code == 200 and s.service.calls[0]["image_bytes"] > 0 and r.json()["modalities"]["user_image"]["delivered_to_reader"] is True
    bad = s.ask({"query": "what is this?", "backend": "lecture", "image": "!!!not an image!!!"})
    assert bad.status_code == 422 and bad.json()["error_code"] == "UNSUPPORTED_MEDIA"
    assert bad.json()["details"]["backend"] == "lecture" and bad.json()["details"]["dispatch"]["rule"] == "R1", "a backend error keeps the dispatch provenance"


def test_a_server_path_outside_the_media_roots_is_refused_before_the_lecture_service_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))
    s = Stack()
    outside = tmp_path.parent / "outside.png"
    outside.write_bytes(b"x")
    r = s.ask({"query": "q", "lectures": [], "image": str(outside)})
    assert r.status_code == 422 and r.json()["error_code"] == "MEDIA_NOT_COVERED" and s.service.calls == [], "the omni media gate refuses it first (the lecture route would answer UNSUPPORTED_MEDIA)"


@pytest.mark.parametrize("kind", ["image", "audio", "video"])
def test_single_attachment_reaches_the_live_controller_unchanged(kind):
    s = Stack()
    r = s.ask({"query": "describe it", kind: f"/data/{kind}.bin"})
    assert r.status_code == 200 and r.json()["dispatch"]["input_handling"] == "single_verified"
    call = s.controller.calls[0]
    assert call[kind] == f"/data/{kind}.bin" and all(call[o] is None for o in ("image", "audio", "video") if o != kind)


def test_live_options_reach_the_controller_and_unknown_ones_are_rejected():
    s = Stack()
    r = s.ask({"query": "q", "corpus_scope": "nfcorpus_dev", "retrieval_only": True, "filters": {"p30c_task": "text_retrieval"}, "request_options": {"retrieval_k": 5}})
    assert r.status_code == 200
    c = s.controller.calls[0]
    assert (c["corpus_scope"], c["retrieval_only"], c["filters"], c["retrieval_k"], c["reranker_bypass_mode"]) == ("nfcorpus_dev", True, {"p30c_task": "text_retrieval"}, 5, "off")
    assert s.ask({"query": "q", "request_options": {"include_trace": False}}).status_code == 422
    assert s.ask({"query": "q", "audio2": "x"}).status_code == 422, "an unknown field is an error, not ignored"
    assert len(s.controller.calls) == 1


# ------------------------------------------------------------------------------------------------- mixed inputs
def test_mixed_attachments_are_rejected_by_name_and_no_backend_runs(stack):
    for body, code in [({"image": "i", "audio": "a"}, "UNSUPPORTED_INPUT_COMBINATION"), ({"audio": "a", "video": "v"}, "UNSUPPORTED_INPUT_COMBINATION"),
                       ({"image": "i", "audio": "a", "video": "v"}, "UNSUPPORTED_INPUT_COMBINATION"), ({"lectures": [], "audio": "a"}, "INPUT_NOT_USABLE"),
                       ({"image": "i", "video": "v", "lectures": ["x"]}, "UNSUPPORTED_INPUT_COMBINATION")]:
        r = stack.ask({"query": "q", **body})
        assert r.status_code == 422 and r.json()["error_code"] == code, (body, r.json())
        d = r.json()["details"]
        attached = [k for k in ("image", "audio", "video") if k in body]
        assert d["attached"] == attached and d["unusable"], "the error names every attached kind and what cannot be used"
    assert stack.controller.calls == [] and stack.service.calls == [] and global_admission_controller.backend_executions_active == 0


def test_experimental_mixed_probe_forwards_every_attachment_and_labels_it_unverified():
    s = Stack()
    r = s.ask({"query": "q", "image": "i.png", "audio": "a.wav", "experimental_mixed": True})
    assert r.status_code == 200
    c = s.controller.calls[0]
    assert (c["image"], c["audio"], c["video"]) == ("i.png", "a.wav", None)
    b = r.json()
    assert b["dispatch"]["input_handling"] == "mixed_forwarded_unverified" and b["modalities"]["reported"] is False and "NOT verified" in b["dispatch"]["notes"][0]


def test_unsupported_answer_modes_and_options_are_typed(stack):
    r = stack.ask({"query": "q", "video": "v", "answer_mode": "av"})
    assert r.status_code == 503 and r.json()["error_code"] == "AV_JOINT_UNAVAILABLE"
    r = stack.ask({"query": "q", "lectures": ["x"], "corpus_scope": "nfcorpus_dev"})
    assert r.status_code == 422 and r.json()["error_code"] == "CONFLICTING_TARGETS"
    r = stack.ask({"query": "q", "answer_mode": "visual", "image": "i"})
    assert r.status_code == 422 and r.json()["error_code"] == "UNSUPPORTED_OPTION"
    assert stack.controller.calls == [] and stack.service.calls == []


# ------------------------------------------------------------------------------------------------- failures keep provenance and are never 200
def test_backend_reported_failure_is_never_a_200_and_keeps_the_original_output():
    s = Stack(controller=FakeController(outcome=AgentOutcome.FAILED, failure_reason="UNSUPPORTED_MEDIA"))
    r = s.ask({"query": "q", "image": "x"})
    assert r.status_code == 422 and r.json()["error_code"] == "BACKEND_REPORTED_FAILURE"
    d = r.json()["details"]
    assert d["ok"] is False and d["outcome_class"] == "failed" and d["errors"][0]["code"] == "UNSUPPORTED_MEDIA" and d["native"]["outcome"] == "FAILED" and d["backend"] == "live"
    s = Stack(controller=FakeController(outcome=AgentOutcome.FAILED, failure_reason="MODEL_ERROR"))
    assert s.ask({"query": "q"}).status_code == 502


def test_abstention_is_a_200_with_its_own_class():
    r = Stack(controller=FakeController(outcome=AgentOutcome.ABSTAINED_NO_EVIDENCE)).ask({"query": "q"})
    b = r.json()
    assert r.status_code == 200 and b["ok"] and b["abstained"] and b["supported"] is False and b["outcome_class"] == "abstained"


@pytest.mark.parametrize("exc, status, code", [(ModelUnavailableError("embedding down"), 503, "DEPENDENCY_UNAVAILABLE"), (TimeoutError("Request r exceeded deadline of 20.0s"), 504, "REQUEST_DEADLINE_EXCEEDED")])
def test_live_exceptions_map_like_the_search_route_and_carry_the_backend(exc, status, code):
    r = Stack(controller=FakeController(raises=exc)).ask({"query": "q"})
    assert r.status_code == status and r.json()["error_code"] == code
    assert r.json()["details"]["backend"] == "live" and r.json()["details"]["dispatch"]["rule"] == "R2"


def test_lecture_reader_failure_maps_like_the_lecture_route():
    class Boom(FakeLectureService):
        def ask(self, *a, **k):
            raise ReaderFailed(["reasoner timed out after 60 s"], {"reasoner": {"calls": 1}}, [])

    r = Stack(service=Boom()).ask({"query": "q", "lectures": []})
    assert r.status_code == 504 and r.json()["error_code"] == "DEPENDENCY_TIMEOUT" and r.json()["details"]["backend"] == "lecture"
    assert r.json()["details"]["backend_details"]["dependency"] == "reasoner"


def test_unexpected_exception_is_a_500_without_leaking_detail():
    r = Stack(controller=FakeController(raises=RuntimeError("secret /mnt/internal/path"))).ask({"query": "q"})
    assert r.status_code == 500 and "/mnt/internal" not in r.text


def test_unconfigured_backend_is_503_and_names_what_is_configured():
    r = Stack(with_lecture=False).ask({"query": "q", "lectures": []})
    assert r.status_code == 503 and r.json()["error_code"] == "BACKEND_UNAVAILABLE" and r.json()["details"]["configured"] == ["live"]
    assert Stack(with_live=False).ask({"query": "q"}).json()["error_code"] == "BACKEND_UNAVAILABLE"


def test_server_paths_are_scrubbed_from_the_whole_response_as_in_the_existing_routes():
    class Leaky(FakeController):
        def execute(self, query, **kw):
            resp = super().execute(query, **kw)
            resp.evidence[0].image_path = "/mnt/secret/store/page.png"
            return resp

    r = Stack(controller=Leaky()).ask({"query": "q"})
    assert r.status_code == 200 and "/mnt/secret" not in r.text and "[server_path]" in r.text


# ------------------------------------------------------------------------------------------------- the inherited protections, checked rather than assumed
def test_the_request_deadline_is_enforced_with_a_504_and_the_slot_is_freed():
    class Slow(FakeController):
        def execute(self, query, **kw):
            time.sleep(1.0)
            return super().execute(query, **kw)

    s = Stack(controller=Slow())
    r = s.ask({"query": "q"}, headers={"X-Request-Timeout": "0.2"})
    assert r.status_code == 504 and r.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED" and r.json()["details"]["backend"] == "live"
    for _ in range(30):
        if global_admission_controller.backend_executions_active == 0:
            break
        time.sleep(0.1)
    assert global_admission_controller.backend_executions_active == 0


def test_admission_control_bounds_concurrency_with_a_429():
    gate, entered = threading.Event(), threading.Event()

    class Blocking(FakeController):
        def execute(self, query, **kw):
            entered.set()
            gate.wait(5)
            return super().execute(query, **kw)

    global_admission_controller.max_active_requests, global_admission_controller.max_queued_requests = 1, 0
    s = Stack(controller=Blocking())
    first = {}
    t = threading.Thread(target=lambda: first.update(r=s.ask({"query": "first"})))
    t.start()
    assert entered.wait(5)
    second = Stack().ask({"query": "second"})
    gate.set()
    t.join(10)
    assert second.status_code == 429 and second.json()["error_code"] == "ADMISSION_REJECTED" and second.headers["Retry-After"] == "1"
    assert first["r"].status_code == 200


def test_metrics_request_id_and_body_limit_come_from_the_gateway_stack(monkeypatch):
    s = Stack()
    r = s.ask({"query": "q"})
    assert r.headers["X-Request-ID"].startswith("req_")
    assert '/v1/omni/ask' in s.client.get("/metrics").text
    monkeypatch.setenv("MMR_MAX_REQUEST_MB", "0.0001")
    big = s.client.post("/v1/omni/ask", content=json.dumps({"query": "q" * 1000, "image": "A" * 5000}), headers={"Content-Type": "application/json"})
    assert big.status_code == 413 and big.json()["error_code"] == "REQUEST_TOO_LARGE"


# ------------------------------------------------------------------------------------------------- authentication: behaviour, not just presence
def test_with_no_key_configured_the_app_serves_this_machine_and_says_so():
    s = Stack()
    caps = s.client.get("/v1/omni/capabilities")
    assert caps.status_code == 200 and caps.json()["auth"]["api_key_required"] is False and "only its own machine" in caps.json()["auth"]["note"]
    assert s.ask({"query": "q"}).status_code == 200


def test_production_multi_profile_keeps_native_observer_strictness_opt_in(monkeypatch):
    from api.routes.omni import production_multi_config

    monkeypatch.delenv("MMR_OMNI_AV_REQUIRE_NATIVE", raising=False)
    assert production_multi_config().require_native_observer is False
    monkeypatch.setenv("MMR_OMNI_AV_REQUIRE_NATIVE", "1")
    assert production_multi_config().require_native_observer is True


def test_with_a_key_configured_every_omni_route_and_metrics_require_it(monkeypatch):
    monkeypatch.setenv("MMR_API_KEYS", KEY)
    s = Stack()
    for call in (lambda: s.ask({"query": "q"}), lambda: s.client.get("/v1/omni/capabilities"), lambda: s.client.get("/metrics")):
        r = call()
        assert r.status_code == 401 and r.json()["error_code"] == "UNAUTHORIZED" and r.headers["WWW-Authenticate"] == "Bearer"
    assert s.ask({"query": "q"}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert s.ask({"query": "q"}, headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert s.ask({"query": "q"}, headers={"X-API-Key": KEY}).status_code == 200
    assert s.client.get("/v1/omni/capabilities", headers={"X-API-Key": KEY}).json()["auth"]["api_key_required"] is True
    assert s.controller.calls and len(s.controller.calls) == 2, "the unauthenticated and wrong-key requests never reached a backend"


def test_require_auth_refuses_to_build_an_open_app(monkeypatch):
    with pytest.raises(RuntimeError, match="no API key"):
        create_app(executors={}, load_env=False, require_auth=True)
    monkeypatch.setenv("MMR_OMNI_REQUIRE_AUTH", "1")
    with pytest.raises(RuntimeError, match="no API key"):
        create_app(executors={}, load_env=False)
    monkeypatch.setenv("MMR_API_KEYS", KEY)
    assert create_app(executors={}, load_env=False) is not None


def test_the_launcher_refuses_the_live_gateway_and_shared_service_ports():
    assert {8000, 8001, 8002, 8003, 8004, 6333} <= REFUSED_PORTS
    from api import omni_app

    with pytest.raises(SystemExit):
        omni_app.main(["--port", "8000"])
    with pytest.raises(SystemExit):
        omni_app.main([])


# ------------------------------------------------------------------------------------------------- no side effects at import; the live app is untouched
def test_importing_the_omni_app_opens_no_connection_loads_no_model_and_reads_no_settings():
    code = r"""
import os, socket, sys
def refuse(*a, **k): raise AssertionError("network used at import")
socket.socket.connect = refuse; socket.socket.connect_ex = refuse
before = dict(os.environ)
import api.omni_app, api.routes.omni, src.omni.dispatch, src.omni.evidence
assert dict(os.environ) == before, "importing changed os.environ"
heavy = [m for m in ("torch", "cv2", "qdrant_client", "transformers", "faster_whisper", "onnxruntime") if m in sys.modules]
assert not heavy, heavy
assert "src.gateway.production_controller" not in sys.modules and "api.main" not in sys.modules
print("IMPORT-CLEAN")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    assert out.returncode == 0 and "IMPORT-CLEAN" in out.stdout, out.stderr[-800:]


def test_the_gateway_app_has_no_omni_route_and_the_omni_app_has_no_search_route():
    from api.main import app as gateway

    gw = set(gateway.openapi()["paths"])
    om = set(create_app(executors={}, load_env=False).openapi()["paths"])
    assert not any(p.startswith("/v1/omni") for p in gw) and {"/v1/omni/ask", "/v1/omni/capabilities"} <= om and "/v1/search" not in om and "/v1/lecture/ask" not in om


def test_native_output_is_preserved_byte_for_byte_up_to_the_path_scrub():
    s = Stack()
    b = s.ask({"query": "q"}).json()
    from api.dependencies import sanitize_data_structure

    expected = sanitize_data_structure(json.loads(to_json(FakeController().execute("q", request_id=b["request_id"], corpus_scope=None, retrieval_only=False).to_dict())))
    got = json.loads(json.dumps(b["native"], default=str))
    assert got["answer"] == expected["answer"] and got["metrics"]["stage_ledger"] == expected["metrics"]["stage_ledger"] and got["evidence"] == expected["evidence"]


def test_retrieval_only_request_returns_candidates_and_never_a_supported_answer():
    s = Stack()
    b = s.ask({"query": "q", "corpus_scope": "nfcorpus_dev", "retrieval_only": True}).json()
    assert b["outcome_class"] == "retrieved" and b["supported"] is False and b["answer"] is None and b["evidence"]["delivered_ids"] == [] and len(b["evidence"]["candidate_ids"]) == 5
    assert s.controller.calls[0]["retrieval_only"] is True


def test_lifespan_starts_and_stops_cleanly_without_touching_a_backend():
    s = Stack()
    with TestClient(s.app) as c:
        assert c.get("/v1/omni/capabilities").json()["backends_configured"] == ["live", "lecture"]
    assert s.controller.calls == [] and s.service.calls == []


def test_retrieval_only_response_has_no_answer_no_citations_and_keeps_native_unchanged():
    s = Stack()
    b = s.ask({"query": "q", "corpus_scope": "nfcorpus_dev", "retrieval_only": True}).json()
    assert b["answer"] is None and b["supported"] is False and b["citations"] == [] and b["abstained"] is False
    assert b["evidence"]["candidate_ids"] and b["evidence"]["selected_ids"] and b["evidence"]["delivered_ids"] == []
    native_here = FakeController().execute("q", request_id="x", retrieval_only=True).to_dict()
    assert b["native"]["answer"] == native_here["answer"] and b["native"]["answer"].startswith("Retrieved "), "the controller's own canned answer is kept in native"
    assert "no answer and no citation" in b["citation_issues"]["note"]


class _RecordingController(FakeController):
    """A fake controller whose execute() makes the model calls the real one makes, through its own client objects."""

    def __init__(self):
        super().__init__()
        import types

        from src.gateway.base import RerankResult, ScoredGatewayCandidate, EmbeddingResult
        from src.minicpmo_client import MiniCPMOClient

        outer = self

        class GW:
            provider = types.SimpleNamespace(embedding_url="http://emb", reranker_url="http://rrk", generation_url="http://gen")

            def embed_text(self, texts, instruction=None):
                return EmbeddingResult([[0.6, 0.8]], 2, "m", "b", 1.0, "e1")

            def embed_multimodal(self, items, instruction=None): ...

            def rerank(self, query, candidates, instruction=None, top_k=None, allow_fallback=True, timeout_sec=None):
                sc = [ScoredGatewayCandidate(str(c["id"]), 1.0 - i / 10, i + 1, "") for i, c in enumerate(candidates)]
                return RerankResult(query, sc, "rr-model", "stub", 1.0, "r1")

            def generate(self, prompt, media=None, max_tokens=1, temperature=0.0): ...

        self.gateway, self.minicpm = GW(), MiniCPMOClient(base_url="http://127.0.0.1:1")

    def execute(self, query, **kw):
        self.gateway.embed_text([query])
        cands = [{"id": f"c{i}", "content": "t"} for i in range(3)]
        self.gateway.rerank(query, cands)
        self.gateway.rerank(query, [{**cands[0], "image_path": "/x/p.png"}])
        return super().execute(query, **kw)


def test_the_recorder_summary_reaches_the_unified_response_and_a_private_record_file(tmp_path):
    from src.omni.recorder import RecorderHub

    ctrl = _RecordingController()
    app = create_app(executors={"live": LiveExecutor(lambda: ctrl, recorder=RecorderHub(str(tmp_path / "rec")))}, load_env=False)
    r = TestClient(app, raise_server_exceptions=False).post("/v1/omni/ask", json={"query": "q", "corpus_scope": "nfcorpus_dev", "retrieval_only": True}, headers={"X-Request-ID": "rid-rec"})
    b = r.json()
    assert r.status_code == 200 and b["modalities"]["reported"] is True and b["modalities"]["reader_called"] is False and b["modalities"]["by_purpose"]["rerank"]["calls"] == 2
    assert [p["pass"] for p in b["evidence"]["rerank_passes"]] == [1, 2] and b["evidence"]["rerank_passes"][1]["input_candidates"][0]["image_sent"] is True
    assert b["model_calls"]["n_calls"] == 3 and b["model_calls"]["record_file"] == "rid-rec.json" and (tmp_path / "rec" / "rid-rec.json").is_file()
    assert b["route"]["reader"] is None and b["evidence"]["rerank_score_by_candidate"]
    assert b["native"]["metrics"]["route_selected"] == "FAKE_ROUTE", "native is untouched"
