"""What the page and the reply tell the user about delivery, refusals and server paths.

Offline: the page runs under Streamlit's AppTest, and the replies marked "real" come
from ``/v1/search`` with the real controller and stand-in models.
"""

import base64
import hashlib
import io
import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

import src.gateway.production_controller as production_controller
from api.admission import global_admission_controller
from api.dependencies import set_search_agent
from api.main import app
from api.sanitize import sanitize_data_structure
from src.agent.service import SearchAgent
from tests.test_attachment_evidence import FakeGateway, FakeMiniCPM, _controller, _fake_recording
from tests.real_media import mp4_bytes, wav_bytes
from tests.test_reader_handoff import QUESTION, TEXT_HINT, _controller as _page_controller, _image_only, _sheet1
from tests.test_release_evidence_boundary import _Store, env  # noqa: F401  (env: fixture with approved folders)
from ui import prototype


# --------------------------------------------------------------------------- the page
class _Unavailable:
    status_code = 503
    ok = False
    text = "offline"

    @staticmethod
    def json():
        return {"detail": "offline"}


def _show(monkeypatch, reply):
    """Render one reply as the Ask tab would.  Returns (page, tables the page drew)."""
    monkeypatch.setenv("PROTOTYPE_API_KEY", "p" * 32)
    tables = []
    monkeypatch.setattr(prototype.st, "dataframe", lambda data, *args, **kwargs: tables.append(data))
    monkeypatch.setattr(prototype.requests, "get", lambda *args, **kwargs: _Unavailable())
    page = AppTest.from_file(str(prototype.__file__), default_timeout=30).run()
    page.session_state["omni_prototype_last"] = {
        "query": "q", "mode": "Ask an ingested corpus", "elapsed_ms": 10.0, "response": reply,
    }
    page.run()
    assert not page.exception
    return page, tables


def _item(candidate_id, page=None, withheld=None):
    metadata = {"reader_delivery": {"status": "WITHHELD", "reason": withheld}} if withheld else {}
    return {"candidate_id": candidate_id, "source_name": "notices.pdf", "page_number": page,
            "modality": "PDF_PAGE", "text": "", "metadata": metadata}


def _reply(telemetry=None, **fields):
    reply = {"request_id": "req_ui", "route": "QWEN_IMAGE", "outcome": "ANSWERED_SUPPORTED", "abstained": False,
             "answer": "7319 [notices.pdf#p1]", "citations": [], "evidence": [], "public_action_trace": [],
             "timings_ms": {}, "usage": {"model_calls": 1}} | fields
    reply["telemetry"] = {"context_budget_status": "E0_CURRENT_DELIVERED", "reader_provider_call_count": 1,
                          "citation_verifier_status": "VERIFIED"} | (telemetry or {})
    return reply


def _abstention(telemetry, **fields):
    return _reply(
        telemetry=telemetry, abstained=True, outcome="ABSTAINED_NO_EVIDENCE",
        answer="Unable to answer request: the evidence does not contain it.",
        public_action_trace=[{"step": 1, "action": "ABSTAIN", "reason_code": "RETRIEVAL_INSUFFICIENT",
                              "candidates_returned": 0, "new_evidence_count": 0, "latency_ms": 5.0}],
        **fields)


def _notices(page):
    return [w.value for w in page.warning if "the reader" in w.value]


def _evidence_lines(page):
    expander, = [e for e in page.expander if e.label.startswith("Retrieved evidence")]
    return [m.value for m in expander.markdown]


def _position(lines, needle):
    return next(i for i, line in enumerate(lines) if needle in line)


def _said(page):
    return " ".join([*(c.value for c in page.caption), *(i.value for i in page.info)])


def test_a_withheld_page_is_marked_with_its_reason(monkeypatch):
    page, _ = _show(monkeypatch, _reply(
        evidence=[_item("notices.pdf#p1", 1), _item("notices.pdf#p2", 2, "IMAGE_BUDGET_EXHAUSTED")],
        telemetry={"reader_withheld_count": 1}))

    notice, = _notices(page)
    assert "notices.pdf, page 2" in notice and "IMAGE_BUDGET_EXHAUSTED" in notice and "page 1" not in notice

    lines = _evidence_lines(page)
    sent, held = _position(lines, "Sent to the reader (1)"), _position(lines, "Withheld from the reader (1)")
    assert sent < _position(lines, "`notices.pdf#p1`") < held < _position(lines, "`notices.pdf#p2`")


def test_a_partly_delivered_page_says_what_was_not_sent(monkeypatch):
    item = _item("notices.pdf#p1", 1)
    item["metadata"] = {"reader_delivery": {"status": "PARTIAL", "not_sent": ["IMAGE_NOT_SENT"], "cause": "TEXT_ONLY_ROUTE",
                                            "text_truncated": True, "source_text_chars": 12000, "delivered_text_chars": 2400}}
    page, _ = _show(monkeypatch, _reply(evidence=[item], telemetry={"reader_partial_count": 1, "reader_truncated_count": 1}))

    assert _notices(page) == [], "partial delivery is not reported as withholding"
    said = _said(page)
    assert "page image not sent (TEXT_ONLY_ROUTE)" in said and "2400 of 12000 characters" in said
    assert "1 selected item sent as text without its image" in said and "1 selected item sent with shortened text" in said


def test_an_abstention_shows_the_withheld_count_and_names_no_page(monkeypatch):
    page, _ = _show(monkeypatch, _abstention({"reader_withheld_count": 2, "reader_provider_call_count": 0,
                                              "citation_verifier_status": "UNSET"}))

    notice, = _notices(page)
    assert "2 selected items" in notice and "does not say which" in notice
    assert "#p" not in notice and "page " not in notice


def test_nothing_is_marked_when_nothing_was_withheld(monkeypatch):
    page, _ = _show(monkeypatch, _reply(evidence=[_item("notices.pdf#p1", 1)]))

    assert _notices(page) == []
    lines = _evidence_lines(page)
    assert _position(lines, "Sent to the reader (1)") < _position(lines, "`notices.pdf#p1`")
    assert not any("Withheld" in line for line in lines)


@pytest.mark.parametrize("route,telemetry", [
    ("QWEN_TEXT", {"context_budget_status": "NOT_APPLIED"}),                # this reply carries no delivery record
    ("QWEN_TEXT", {"reader_provider_call_count": 0}),                       # retrieval only: no reader was called
    ("MINICPM_AUDIO", {"reader_provider_call_count": 0}),                   # retrieval only, on the audio route
])
def test_no_delivery_is_claimed_where_the_reply_does_not_record_it(monkeypatch, route, telemetry):
    page, _ = _show(monkeypatch, _reply(route=route, telemetry=telemetry, evidence=[_item("notices.pdf#p1", 1)]))

    lines = _evidence_lines(page)
    assert not any("Sent to the reader" in line for line in lines)
    assert any("`notices.pdf#p1`" in line for line in lines)


def test_the_audio_route_says_what_was_sent_and_what_was_not(monkeypatch):
    page, _ = _show(monkeypatch, _reply(
        route="MINICPM_AUDIO", telemetry={"context_budget_status": "NOT_APPLIED", "reader_withheld_count": 1},
        evidence=[_item("sent_window", 1), _item("other_window", 2, "AUDIO_NOT_SENT")]))

    notice, = _notices(page)
    assert "AUDIO_NOT_SENT" in notice
    lines = _evidence_lines(page)
    sent, held = _position(lines, "Sent to the reader (1)"), _position(lines, "Withheld from the reader (1)")
    assert sent < _position(lines, "`sent_window`") < held < _position(lines, "`other_window`")


def test_a_reader_refusal_is_not_presented_as_a_retrieval_failure(monkeypatch):
    page, tables = _show(monkeypatch, _abstention(
        {"citation_verifier_status": "NO_CITATIONS_MODEL_DECLINED", "candidate_count_after_reranking": 5}))

    assert "The reader declined" in _said(page)
    assert "5 candidates were reranked" in _said(page)
    row = next(t for t in tables if t and "Reason code" in t[0])[0]
    assert row["Reason code"] == "RETRIEVAL_INSUFFICIENT (reader declined)"


def test_a_refusal_before_any_reader_call_is_not_attributed_to_the_reader(monkeypatch):
    page, tables = _show(monkeypatch, _abstention(
        {"citation_verifier_status": "NOT_RELEVANT_TO_CORPUS", "reader_provider_call_count": 0}))

    assert "reader declined" not in _said(page).lower()
    row = next(t for t in tables if t and "Reason code" in t[0])[0]
    assert row["Reason code"] == "RETRIEVAL_INSUFFICIENT"


# ----------------------------------------------------------- replies from the real route
@pytest.fixture
def search(monkeypatch):
    """POST to /v1/search, answered by the given controller."""
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OPERATOR_TRACE_PATH", "MMR_READER_TYPED_CONTRACT",
                 "MMR_TEXT_ROUTE_IMAGE_HANDOFF", "GENERATION_VISION_URL", "GENERATION_VISION_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    set_search_agent(SearchAgent.__new__(SearchAgent))       # the route then asks for the production controller

    def post(controller, payload):
        monkeypatch.setattr(production_controller, "get_production_controller", lambda: controller)
        response = TestClient(app).post("/v1/search", json=payload)
        assert response.status_code == 200, response.text
        return response

    yield post
    set_search_agent(None)
    global_admission_controller.reset()


@pytest.fixture
def temp_folder(monkeypatch):
    """A temporary folder like the default one: outside /mnt, /home and the media folders."""
    folder = tempfile.mkdtemp(prefix="evp_", dir="/tmp")
    monkeypatch.setattr(tempfile, "tempdir", folder)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
    return buffer.getvalue()


UPLOADS = {
    "image": ("image/png", _png()),
    "audio": ("audio/wav", wav_bytes()),
    "video": ("video/mp4", mp4_bytes()),
}


@pytest.mark.parametrize("kind", sorted(UPLOADS))
def test_an_uploaded_attachment_leaves_no_temporary_path_in_the_reply(
        monkeypatch, tmp_path, search, temp_folder, kind):
    mime, data = UPLOADS[kind]
    received = []                                              # (path, SHA-256) as the model server would read it

    def read(path):
        received.append((str(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()))

    class Gateway(FakeGateway):
        def generate(self, prompt, media=None, **kwargs):
            for item in media or []:
                read(item)
            return super().generate(prompt, media=media, **kwargs)

    class MiniCPM(FakeMiniCPM):
        def generate_audio(self, prompt, audio_path=None, **kwargs):
            read(audio_path)
            return {"text": "Three beeps [user_audio]"}

        def generate_video(self, prompt, video_path=None, **kwargs):
            read(video_path)
            return {"text": "Red, then blue [user_video]"}

    _fake_recording(monkeypatch, duration=3.0, speech_seconds=0.0)
    controller = _controller(tmp_path, Gateway("A blue square [user_image]"), MiniCPM())

    response = search(controller, {"query": "What is in the attachment?",
                                   kind: f"data:{mime};base64,{base64.b64encode(data).decode()}"})

    assert "mmr_request_" not in response.text and temp_folder not in response.text
    reply = response.json()
    item, = reply["evidence"]
    assert item["candidate_id"] == f"user_{kind}"
    assert [c["candidate_id"] for c in reply["citations"]] == [f"user_{kind}"]
    assert item["metadata"][f"{kind}_path"] == "[server_path]"          # the field stays, the location does not
    # the reader was still given the uploaded bytes, from the temporary file
    (path, digest), = received
    assert path.startswith(temp_folder) and digest == hashlib.sha256(data).hexdigest()


def test_only_server_paths_are_scrubbed():
    data = {
        "answer": "The log is written to /tmp/app.log [doc].",
        "warnings": ["could not read /var/tmp/x/mmr_request_ab12/audio.wav"],
        "evidence": [{"image_path": "/srv/scratch/page.png", "source_name": "notes.md", "frame_references": ["/tmp/v/f2.jpg"],
                      "metadata": {"section_path": "/Chapter 1", "frame_paths": ["/data/tmp/f1.jpg"],
                                   "video_path": None, "asset_path": "data/corpora/x.png"}}],
    }

    clean = sanitize_data_structure(data)

    assert clean["answer"] == data["answer"], "text that mentions a path is content"
    assert clean["warnings"] == ["could not read [server_path]"]
    item = clean["evidence"][0]
    assert item["image_path"] == "[server_path]" and item["source_name"] == "notes.md"
    assert item["frame_references"] == ["[server_path]"]
    assert item["metadata"] == {"section_path": "/Chapter 1", "frame_paths": ["[server_path]"],
                                "video_path": None, "asset_path": "data/corpora/x.png"}


def test_a_real_reply_with_a_withheld_page_is_marked_on_the_page(env, monkeypatch, search):  # noqa: F811
    page2, _ = _image_only(env, 2, "green")
    controller, models = _page_controller(env, _Store([_sheet1(env)], neighbours=[page2]))
    # the provider keeps one session per thread and the route answers on another: share the stand-in's
    session = controller.gateway.provider.session
    monkeypatch.setattr(type(controller.gateway.provider), "session", property(lambda self: session))

    reply = search(controller, {
        "query": QUESTION, "filters": dict(TEXT_HINT),
        "request_options": {"enable_page_expansion": True, "retrieval_k": 1, "max_evidence_segments": 2},
    }).json()

    assert reply["outcome"] == "ANSWERED_SUPPORTED" and len(models.chats) == 1
    assert reply["telemetry"]["reader_withheld_count"] == 1
    assert reply["telemetry"]["reader_partial_count"] == 1, "sheet 1 has a page image and went as text"
    page, _ = _show(monkeypatch, reply)
    notice, = _notices(page)
    assert "page 2" in notice and "HANDOFF_DISABLED" in notice
    assert "page image not sent (TEXT_ONLY_ROUTE)" in _said(page)
    lines = _evidence_lines(page)
    assert _position(lines, "Sent to the reader (1)") < _position(lines, "Withheld from the reader (1)")
    assert _position(lines, "Withheld from the reader (1)") < _position(lines, "`doc_p2`")


def test_a_real_refusal_is_marked_on_the_page(monkeypatch, tmp_path, search):
    controller = _controller(tmp_path, FakeGateway("I cannot determine the trend from this image."))

    reply = search(controller, {"query": "What trend does the chart show?",
                                "image": "data:image/png;base64," + base64.b64encode(_png()).decode()}).json()

    assert reply["primary_failure_reason"] == "RETRIEVAL_INSUFFICIENT", "the reply contract is unchanged"
    page, _ = _show(monkeypatch, reply)
    assert "The reader declined" in _said(page)


# --------------------------------------------------------------------------- what was sent, and where it is
def _markdown(page):
    return [m.value for m in page.markdown]


def test_the_page_shows_the_status_the_media_sent_and_the_time_of_each_item(monkeypatch):
    item = {"candidate_id": "av:1@00000000-00008000", "source_name": "talk.wav", "modality": "AUDIO",
            "start_timestamp": 0.0, "end_timestamp": 8.0, "text": "", "metadata": {"delivered_as": "NATIVE_AUDIO"}}
    reply = _reply(telemetry={"media_representation": "AUDIO_SEGMENT"}, route="MINICPM_AUDIO",
                   outcome_class="ANSWERED", evidence=[item],
                   citations=[{"citation_id": item["candidate_id"], "source_name": "talk.wav", "modality": "AUDIO",
                               "start_timestamp": 0.0, "end_timestamp": 8.0}])
    page, _ = _show(monkeypatch, reply)
    assert any(metric.value == "ANSWERED" for metric in page.metric)
    assert "**Media sent to the model:** one window of a recording (`AUDIO_SEGMENT`)." in _markdown(page)
    assert any("talk.wav**, 0.0–8.0 s" in line and "sent as audio" in line for line in _evidence_lines(page))
    assert any("talk.wav, 0.0–8.0 s" in line for line in _markdown(page))


def test_a_withheld_item_is_not_said_to_have_been_sent(monkeypatch):
    item = _item("notices.pdf#p2", 2, "IMAGE_BUDGET_EXHAUSTED")
    item["metadata"]["delivered_as"] = "NATIVE_IMAGE"
    page, _ = _show(monkeypatch, _reply(evidence=[item]))
    line, = [line for line in _evidence_lines(page) if "notices.pdf" in line]
    assert "page 2" in line and "sent as" not in line


def test_a_refused_request_shows_its_error_code():
    class Refused:
        status_code = 415
        text = ""

        @staticmethod
        def json():
            return {"error_code": "UNSUPPORTED_MEDIA_TYPE", "message": "The image attachment is not an image."}

    assert prototype._response_error(Refused) == (
        "HTTP 415. `UNSUPPORTED_MEDIA_TYPE` The image attachment is not an image.")
