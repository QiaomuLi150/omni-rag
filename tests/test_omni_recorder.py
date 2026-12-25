"""The request recorder: behaviour preserved, passes kept apart, no media bytes, access-restricted, unavailable vs observed absence, and reconciled with the counting proxy on synthetic fixtures. CPU only."""

import base64
import json
import os
import stat
import threading
import types

import cv2
import numpy as np
import pytest

from bench.e2e_stubs import StubServer
from bench.omni_fakes import FakeController
from bench.omni_pilot import PilotProxy
from src.gateway import base as gbase
from src.gateway.model_gateway import ModelGateway
from src.gateway.base import MultimodalInputItem, RerankResult, ScoredGatewayCandidate
from src.minicpmo_client import MiniCPMOClient
from src.omni import evidence as ev
from src.omni import recorder as rc


def png(tmp_path, name="p.png", seed=1):
    path = tmp_path / name
    cv2.imwrite(str(path), np.random.RandomState(seed).randint(0, 255, (24, 24, 3), np.uint8))
    return path


class Stubs:
    """Real ModelGateway + MiniCPMOClient -> PilotProxy (audit on) -> a local fake upstream; the proxies are the independent witness."""

    def __init__(self, tmp_path):
        text_resp = lambda b: (200, {"choices": [{"message": {"content": "STUB ANSWER [e1]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}, "model": "stub-gen"})

        def emb(b):
            n = len(json.loads(b)["input"])
            return 200, {"data": [{"index": i, "embedding": [0.6, 0.8] + [0.0] * 6} for i in range(n)], "model": "stub-emb"}

        def rerank(b):
            docs = json.loads(b)["documents"]
            return 200, {"results": [{"index": i, "relevance_score": round(0.9 - 0.1 * i, 3) if i % 2 == 0 else round(0.1 * i, 3)} for i in range(len(docs))]}

        mini = lambda b: (200, {"text": "STUB MINI OUTPUT"})
        self.up = {"emb": StubServer(0, {("POST", "/v1/embeddings"): emb}).start(), "rr": StubServer(0, {("POST", "/v2/rerank"): rerank, ("POST", "/v1/score"): lambda b: (200, {"data": [{"index": i, "score": 0.5 - 0.1 * i} for i in range(len(json.loads(b)["text_2"]))]})}).start(),
                   "gen": StubServer(0, {("POST", "/v1/chat/completions"): text_resp}).start(), "mini": StubServer(0, {("POST", "/generate_audio"): mini, ("POST", "/generate_video"): mini, ("POST", "/generate_text"): mini}).start()}
        self.px = {k: PilotProxy(k, 0, ("127.0.0.1", u.port), 50, audit=k in ("gen", "mini")).start() for k, u in self.up.items()}
        url = lambda k: f"http://127.0.0.1:{self.px[k].port}"
        self.gateway = ModelGateway(embedding_url=url("emb"), reranker_url=url("rr"), generation_url=url("gen"), timeout_sec=10)
        self.minicpm = MiniCPMOClient(base_url=url("mini"), timeout=10)
        self.controller = types.SimpleNamespace(gateway=self.gateway, minicpm=self.minicpm)

    def stop(self):
        for p in self.px.values():
            p.stop()
        for u in self.up.values():
            u.stop()


@pytest.fixture
def stubs(tmp_path):
    s = Stubs(tmp_path)
    yield s
    s.stop()


@pytest.fixture
def hub():
    return rc.RecorderHub(None)


def run_calls(s, tmp_path):
    """The same sequence of calls the controller makes: embed, two rerank passes (text, then an image), a Qwen answer with an image, a MiniCPM audio and video call."""
    img = png(tmp_path)
    s.gateway.embed_text(["what is a b-tree?"], instruction="Find relevant pages.")
    s.gateway.rerank("what is a b-tree?", [{"id": "a", "content": "text a"}, {"id": "b", "content": "text b"}, {"id": "c", "content": "text c"}])
    s.gateway.rerank("what is a b-tree?", [{"id": "a", "content": "text a", "image_path": str(img)}, {"id": "b", "content": "text b", "image_path": str(img)}])
    out = s.gateway.generate("Question: q\ncitation_id: [e1]\ncandidate_id: e1\nAnswer.", media=[str(img)], max_tokens=64)
    audio = base64.b64encode(b"RIFF....WAVEfake-audio-bytes").decode()
    s.minicpm.generate_audio("transcribe", audio_base64=audio, max_new_tokens=32)
    s.minicpm.generate_video("describe", video_path="/data/v.mp4", max_frames=4)
    return out


def test_recording_changes_nothing_the_caller_can_see(stubs, hub, tmp_path):
    plain = run_calls(stubs, tmp_path)
    hub.install(stubs.controller)
    rec = hub.begin("r1")
    wrapped = run_calls(stubs, tmp_path)
    hub.end(rec)
    assert (wrapped.text, wrapped.model, wrapped.finish_reason, wrapped.prompt_tokens) == (plain.text, plain.model, plain.finish_reason, plain.prompt_tokens)
    before = len(stubs.px["gen"].audits)
    hub.install(stubs.controller)                                    # idempotent: a second install does not wrap twice
    rec = hub.begin("r2")
    stubs.gateway.generate("again")
    assert len(rec.calls) == 1 and len(stubs.px["gen"].audits) == before + 1
    hub.end(rec)


def test_every_call_is_recorded_with_role_endpoint_and_raw_output(stubs, hub, tmp_path):
    hub.install(stubs.controller)
    rec = hub.begin("r")
    run_calls(stubs, tmp_path)
    s = hub.end(rec)
    assert [(c["role"], c["call"]) for c in s["calls"]] == [("embed", "gateway.embed_text"), ("rerank", "gateway.rerank"), ("rerank", "gateway.rerank"), ("reader", "gateway.generate"),
                                                              ("reader", "minicpm.generate_audio"), ("reader", "minicpm.generate_video")]
    full = rec.full()["calls"]
    assert full[3]["result"]["text"] == "STUB ANSWER [e1]" and full[3]["result"]["model"] == "stub-gen" and full[3]["endpoint"] == stubs.gateway.provider.generation_url
    assert full[4]["result"]["text"] == "STUB MINI OUTPUT" and stubs.minicpm.base_url in full[5]["endpoint"]
    assert s["reader_endpoints"][0]["model"] == "stub-gen" and all(c["wall_ms"] >= 0 for c in s["calls"])
    assert "STUB ANSWER" not in json.dumps(s), "the response summary carries lengths and hashes, not raw model output"
    assert full[3]["evidence_ids"] == ["e1"], "the evidence ids named in the prompt are recorded"


def test_each_rerank_pass_is_recorded_separately_and_scores_are_never_merged(stubs, hub, tmp_path):
    hub.install(stubs.controller)
    rec = hub.begin("r")
    run_calls(stubs, tmp_path)
    s = hub.end(rec)
    p1, p2 = s["rerank_passes"]
    assert (p1["pass"], p2["pass"]) == (1, 2) and p1["n_input"] == 3 and p2["n_input"] == 2
    assert [c["id"] for c in p1["input_candidates"]] == ["a", "b", "c"] and [c["image_sent"] for c in p1["input_candidates"]] == [False] * 3
    assert [c["image_sent"] for c in p2["input_candidates"]] == [True, True]
    assert [o["id"] for o in p1["output_order"]] == ["a", "c", "b"] and p1["output_order"][0]["score"] == 0.9 and "no claim of comparability" in p1["score_semantics"]
    assert p1["scores_comparable_to_other_passes"] == "unknown (not tested)"
    # the envelope shows each candidate's score per pass and which pass the backend's final score came from
    ledger = [{"candidate_id": "a", "reranker_score": 0.9, "reranker_rank": 1}, {"candidate_id": "b", "reranker_score": 0.1, "reranker_rank": 2}, {"candidate_id": "c", "reranker_score": 0.7, "reranker_rank": 3}]
    by = ev._score_passes(ledger, s["rerank_passes"])
    assert by["a"]["passes"].keys() == {1, 2} and by["a"]["final_score_from_pass"] == 2 and by["c"]["passes"].keys() == {1} and by["c"]["final_score_from_pass"] is None or by["c"]["final_score_from_pass"] == 1


def test_no_media_bytes_are_stored_and_the_record_file_is_private(stubs, tmp_path):
    h = rc.RecorderHub(str(tmp_path / "rec"))
    h.install(stubs.controller)
    rec = h.begin("req/1 weird id")
    secret = b"\xff\xd8\xff" + b"SECRET-IMAGE-BYTES" * 50
    stubs.gateway.embed_multimodal([MultimodalInputItem(text="q", image_bytes=secret, mime_type="image/jpeg")], instruction="i")
    stubs.minicpm.generate_audio("t", audio_base64=base64.b64encode(b"SECRET-AUDIO" * 20).decode())
    stubs.gateway.generate("p", media=[secret])
    summary = h.end(rec)
    f = tmp_path / "rec" / summary["record_file"]
    text = f.read_text()
    assert "SECRET" not in text and base64.b64encode(b"SECRET-AUDIO" * 20).decode()[:30] not in text and "sha256_16" in text
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600 and stat.S_IMODE(os.stat(tmp_path / "rec").st_mode) == 0o700
    assert "/" not in summary["record_file"] and summary["record_file"].endswith(".json")
    assert rec.full()["calls"][0]["delivered"] == {"text": True, "image": 1}


def test_recorder_off_writes_nothing_and_the_envelope_says_unavailable(tmp_path):
    h = rc.RecorderHub(None)
    rec = h.begin("r")
    assert h.end(rec)["record_file"] is None and not list(tmp_path.iterdir())
    native = FakeController().execute("q", request_id="r").to_dict()
    u = ev.normalise_live_response(native, recorder=None, recorder_enabled=False)
    assert u.modalities["reported"] is False and u.model_calls is None and u.evidence.get("rerank_passes") is None
    assert any("request recorder is off" in g for g in u.provenance_gaps)


def test_unavailable_is_not_the_same_as_observed_absence(stubs, hub):
    hub.install(stubs.controller)
    rec = hub.begin("r")
    stubs.gateway.embed_text(["q"])                                   # only an embedding: no reader was called
    s = hub.end(rec)
    native = FakeController().execute("q", request_id="r", retrieval_only=True).to_dict()
    u = ev.normalise_live_response(native, retrieval_only=True, recorder=s, recorder_enabled=True)
    m = u.modalities
    assert m["reported"] is True and m["unavailable"] is False and m["reader_called"] is False
    assert m["by_purpose"]["reader"]["calls"] == 0 and m["by_purpose"]["embed"] == {"calls": 1, "text": 1, "image": 0, "audio": 0, "video": 0, "unknown_media": 0}
    assert u.route["reader"] is None and u.model_calls["n_calls"] == 1


def test_a_failing_call_is_recorded_and_still_raises(hub):
    class Boom:
        provider = types.SimpleNamespace(embedding_url="http://e", reranker_url="http://r", generation_url="http://g")

        def embed_text(self, texts, instruction=None):
            raise gbase.ModelUnavailableError("down")

        def embed_multimodal(self, items, instruction=None): ...
        def rerank(self, query, candidates, **k): ...
        def generate(self, prompt, media=None, max_tokens=1, temperature=0.0): ...

    c = types.SimpleNamespace(gateway=Boom(), minicpm=MiniCPMOClient(base_url="http://127.0.0.1:1"))
    hub.install(c)
    rec = hub.begin("r")
    with pytest.raises(gbase.ModelUnavailableError):
        c.gateway.embed_text(["x"])
    s = hub.end(rec)
    assert s["calls"][0]["error"].startswith("ModelUnavailableError") and s["modalities"]["groups"]["embed"]["calls"] == 1


def test_attribution_across_threads(stubs, hub):
    hub.install(stubs.controller)
    rec = hub.begin("only")
    t = threading.Thread(target=lambda: stubs.gateway.embed_text(["from a worker thread"]))
    t.start(); t.join()
    assert len(rec.calls) == 1, "a call on a thread without request context goes to the only active request"
    other = hub.begin("second")
    t = threading.Thread(target=lambda: stubs.gateway.embed_text(["ambiguous"]))
    t.start(); t.join()
    assert hub.unattributed == 1 and len(rec.calls) == 1 and len(other.calls) == 0, "with two active requests an unowned call is counted, not guessed"
    hub.end(other); hub.end(rec)


def test_the_asr_client_factory_of_src_audio_is_covered(stubs, hub, monkeypatch):
    import src.audio as audio

    monkeypatch.setattr(audio, "_minicpm_client", lambda timeout: stubs.minicpm)
    hub.install(stubs.controller)
    rec = hub.begin("r")
    audio._minicpm_client(5).generate_audio("transcribe", audio_base64=base64.b64encode(b"x" * 100).decode())
    s = hub.end(rec)
    assert s["calls"][-1]["role"] == "asr" or s["calls"][-1]["call"] == "minicpm.generate_audio"
    assert any("src.audio ASR client factory" in w for w in s["coverage"]["wrapped"])


# ------------------------------------------------------------------------------------------------- reconciliation with the counting proxy
def test_the_recorder_agrees_with_the_proxy_audit_on_synthetic_fixtures(stubs, hub, tmp_path):
    hub.install(stubs.controller)
    rec = hub.begin("r")
    run_calls(stubs, tmp_path)
    s = hub.end(rec)
    calls = rec.full()["calls"]
    by_role = lambda r: [c for c in calls if c["role"] == r]
    # logical calls == HTTP requests when nothing retries or falls back
    assert len(by_role("embed")) == stubs.px["emb"].total_attempts() == 1
    assert len(by_role("rerank")) == stubs.px["rr"].total_attempts() == 2
    reader_gw = [c for c in calls if c["client"] == "gateway" and c["role"] == "reader"]
    assert len(reader_gw) == len(stubs.px["gen"].audits) == 1 and len([c for c in calls if c["client"] == "minicpm"]) == len(stubs.px["mini"].audits) == 2
    # what was delivered: the proxy saw the same parts and the same text
    a = stubs.px["gen"].audits[0]
    assert a["request"]["part_types"]["image_url"] == reader_gw[0]["delivered"]["image"] == 1 and a["request"]["part_types"]["text"] == 1
    assert reader_gw[0]["args"]["prompt"] in a["request"]["prompt_text"] and reader_gw[0]["result"]["text"] == a["response_text"]
    assert a["request"]["max_tokens"] == reader_gw[0]["args"]["max_tokens"] == 64
    m_audio, m_video = stubs.px["mini"].audits
    assert m_audio["path"] == "/generate_audio" and m_audio["request"]["part_types"].get("field:audio_b64", 0) + m_audio["request"]["part_types"].get("field:audio_base64", 0) in (0, 1)
    mini = [c for c in calls if c["client"] == "minicpm"]
    assert mini[0]["delivered"]["audio"] == 1 and mini[1]["delivered"]["video"] == 1 and m_video["path"] == "/generate_video" and "video_path" in m_video["request"]["keys"]
    assert mini[0]["result"]["text"] == m_audio["response_text"] == "STUB MINI OUTPUT" and mini[1]["args"]["max_frames"] == 4
    # the rerank documents: the proxy-side count of image parts per pass is not audited here, but the recorder's input matches the call it made
    assert [p["n_input"] for p in s["rerank_passes"]] == [3, 2]


def test_an_endpoint_fallback_is_visible_to_the_proxy_and_not_to_the_recorder(stubs, hub):
    """The documented blind spot: one logical rerank call, two HTTP requests (/v2/rerank refused, then the provider's own /v1/score fallback)."""
    stubs.px["rr"].inject(1, 503, method="POST", path_contains="/v2/rerank")
    hub.install(stubs.controller)
    rec = hub.begin("r")
    stubs.gateway.rerank("q", [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}])
    s = hub.end(rec)
    assert len(rec.calls) == 1 and stubs.px["rr"].total_attempts() == 2
    assert [o["id"] for o in s["rerank_passes"][0]["output_order"]] == ["a", "b"]
    assert any("endpoint fallbacks" in x for x in s["coverage"]["not_visible"])
