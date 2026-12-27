"""What the reader is actually given for each piece of selected evidence.

Requests run through the real controller and the real provider client; a
capturing HTTP adapter stands in for the reranker, the text reader and the
vision reader.  The assertions are on the bytes and text each model would
receive.  Every image has its own colour, so a digest identifies its file.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from src.gateway.vllm_provider import VLLMProvider
from tests.prompt_names import record_prompt_names, with_canonical_tokens
from tests.test_release_evidence_boundary import (
    TEXT_HINT, _Gateway, _Reranker, _Store, _controller as _boundary_controller, _digest, _page, _png, env,  # noqa: F401
)

READER = "http://reader.test.invalid"
VISION = "http://vision.test.invalid"
QUESTION = "What is the berth number for Project Tern?"
SHEET_1 = "Project Tern mooring sheet. Sheet 1. The berth for Project Tern is shown on the next sheet."
DECLINE = "The provided evidence does not contain the berth number."


class _Models(_Reranker):
    """Reranker, both readers and the vision reader's health check."""

    def __init__(self):
        super().__init__()
        self.chats: list[dict] = []
        self.probes = 0
        self.health_status = 200
        self.chat_status = 200
        self.answer = None      # callable(chat) -> str

    def health(self, url, timeout):
        self.probes += 1
        if self.health_status is None:
            raise requests.exceptions.ConnectTimeout("no answer")
        return SimpleNamespace(status_code=self.health_status)

    def send(self, request, **kwargs):
        if not request.url.endswith("/v1/chat/completions"):
            return super().send(request, **kwargs)
        body = json.loads(request.body)
        parts = body["messages"][0]["content"]
        chat = {
            "url": request.url.rsplit("/v1/", 1)[0],
            "model": body["model"],
            "max_tokens": body["max_tokens"],
            "images": [hashlib.sha256(base64.b64decode(p["image_url"]["url"].split(",", 1)[1])).hexdigest()
                       for p in parts if p["type"] == "image_url"],
            "prompt": "".join(p["text"] for p in parts if p["type"] == "text"),
        }
        self.chats.append(chat)
        if self.chat_status != 200:
            return self._reply(request, self.chat_status, {"error": "down"})
        text = self.answer(chat) if self.answer else f"Stated in the evidence {_tokens(chat)[0]}."
        return self._reply(request, 200, {
            "model": chat["model"], "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    @staticmethod
    def _reply(request, status, payload):
        response = requests.Response()
        response.status_code, response.url, response.request = status, request.url, request
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(payload).encode()
        return response


def _tokens(chat) -> list[str]:
    return re.findall(r"^citation_id: (\S+)$", chat["prompt"], flags=re.M)


_NAMED: list = []  # the prompt labels of the latest requests, newest last


def _name(candidate_id) -> str:
    """What the last prompt calls this item: its label, or its ID when none was assigned."""
    return _NAMED[-1].label(candidate_id) if _NAMED and _NAMED[-1] else candidate_id


def _block(chat, candidate_id) -> str:
    found = [b for b in re.findall(r"<EVIDENCE>.*?</EVIDENCE>", chat["prompt"], flags=re.S)
             if f"candidate_id: {_name(candidate_id)}\n" in b]
    assert len(found) == 1, f"one block for {candidate_id}, got {len(found)}"
    return found[0]


class _WiredGateway(_Gateway):
    def __init__(self, vision: bool):
        self.models = _Models()
        self.reranker = self.models
        self.provider = VLLMProvider(reranker_url="http://reranker.test.invalid", generation_url=READER,
                                     generation_model="text-reader", max_retries=0, resend_on_500=False)
        self.provider.vision_url = VISION if vision else ""
        self.provider.vision_model = "vision-reader" if vision else ""
        self.provider.session.mount("http://", self.models)
        self.provider.health_get = self.models.health

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, **kwargs):
        return self.provider.generate(prompt, media=media, max_tokens=max_tokens, temperature=temperature, **kwargs)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("MMR_READER_TYPED_CONTRACT", "GENERATION_VISION_URL", "GENERATION_VISION_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    # The hand-off is opt-in.  These cases switch it on; the default-configuration cases remove it.
    monkeypatch.setenv("MMR_TEXT_ROUTE_IMAGE_HANDOFF", "1")
    global _NAMED
    _NAMED = record_prompt_names(monkeypatch)


@pytest.fixture
def by_default(monkeypatch):
    monkeypatch.delenv("MMR_TEXT_ROUTE_IMAGE_HANDOFF", raising=False)


def _controller(env, store, vision=True):
    ctrl, _, _ = _boundary_controller(env, store)
    gateway = _WiredGateway(vision)
    ctrl.gateway = gateway
    return ctrl, gateway.models


def _ask(ctrl, **kwargs):
    kwargs.setdefault("filters", dict(TEXT_HINT))
    kwargs.setdefault("enable_page_expansion", True)
    kwargs.setdefault("retrieval_k", 1)
    return ctrl.execute(query=QUESTION, **kwargs)


def _sheet1(env, image=True):
    return _page(1, _png(env.approved / "sheet1.png", "red") if image else None, text=SHEET_1)


def _image_only(env, number, color, folder=None):
    path = _png((folder or env.approved) / f"sheet{number}.png", color)
    return _page(number, path, text=""), path


def _reads_berth(digest, candidate_id):
    """A reader that knows the answer only if it was shown that page."""
    def answer(chat):
        return f"BERTH 17 [{candidate_id}]." if digest in chat["images"] else DECLINE
    return answer


def _sent(models) -> set[str]:
    return models.images | {d for chat in models.chats for d in chat["images"]}


def _reasons(response) -> dict:
    return {row["candidate_id"]: row["reason"]
            for row in (response.metrics.get("reader_delivery") or {}).get("withheld", [])}


# --------------------------------------------------- 1, 3: image-only and mixed
def test_image_only_neighbour_is_shown_to_the_vision_reader(env):
    page2, path = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))
    models.answer = _reads_berth(_digest(path), "doc_p2")

    response = _ask(ctrl, max_evidence_segments=2)

    assert len(models.chats) == 1, "one reader dispatch, as before"
    chat = models.chats[0]
    assert (chat["url"], chat["model"]) == (VISION, "vision-reader")
    assert chat["images"] == [_digest(path)], "only the image-only page; sheet 1 has text and stays text"
    assert "It is the attached image" in _block(chat, "doc_p2")
    assert SHEET_1 in _block(chat, "doc_p1")
    assert [c.candidate_id for c in response.citations] == ["doc_p2"]
    assert response.citations[0].page == 2 and "BERTH 17" in response.answer
    assert response.metrics["reader_delivery"]["handed_to_vision_reader"] == ["doc_p2"]
    assert response.metrics["reasoner_model"] == "vision-reader"
    assert response.metrics["reasoner_gpu"] == VISION
    assert "IMAGE_EVIDENCE_HANDED_TO_VISION_READER" in response.metrics["fallbacks"]
    assert response.metrics["reader_physical_dispatch_count"] == 1


# ----------------------------------------------------- 2, 9: text-only requests
@pytest.mark.parametrize("expansion", [True, False])
def test_text_only_evidence_keeps_the_text_reader_and_costs_nothing_extra(env, expansion):
    page2 = _page(2, None, text="The berth is 17.")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, enable_page_expansion=expansion, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert models.probes == 0, "no health check unless an image is waiting"
    # Sheet 1 has a page image; this route sends its text only, and the record says so.
    assert response.metrics["reader_delivery"] == {"partial": [
        {"candidate_id": "doc_p1", "source_id": "doc", "page": 1, "reason": "IMAGE_NOT_SENT", "cause": "TEXT_ONLY_ROUTE"}]}
    assert not {"IMAGE_EVIDENCE_HANDED_TO_VISION_READER",
                "EVIDENCE_WITHHELD_FROM_READER"} & set(response.metrics["fallbacks"])


def test_a_page_with_text_and_an_image_stays_on_the_text_reader(env):
    page2 = _page(2, _png(env.approved / "sheet2.png", "green"), text="The berth is 17.")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    _ask(ctrl, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert models.probes == 0


@pytest.mark.parametrize("field", ["ocr_text", "content_text"])
def test_text_stored_under_another_field_counts_on_an_expanded_page(env, field):
    """A retrieved page is read from any of these fields; its neighbour must be too."""
    page2 = _page(2, _png(env.approved / "sheet2.png", "green"), text="", **{field: "The berth is 17."})
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert "The berth is 17." in _block(models.chats[0], "doc_p2")
    assert set(response.metrics["reader_delivery"]) == {"partial"} and models.probes == 0, "nothing withheld"
    assert [r["candidate_id"] for r in response.metrics["reader_delivery"]["partial"]] == ["doc_p1", "doc_p2"]


@pytest.mark.parametrize("suffix,kind", [(".jpg", "JPEG"), (".webp", "WEBP"), (".tif", "TIFF")])
def test_every_page_image_format_can_be_handed_over(env, suffix, kind):
    path = env.approved / f"sheet2{suffix}"
    Image.new("RGB", (16, 16), "green").save(path, format=kind)
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[_page(2, str(path), text="")]))

    _ask(ctrl, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(VISION, [_digest(str(path))])]


# --------------------------------------------------------- 4, 5, 6: not allowed
class _ScopedStore(_Store):
    def scroll(self, collection_name, scroll_filter, limit=1, **kwargs):
        found, offset = super().scroll(collection_name, scroll_filter, limit=100, **kwargs)
        wanted = {c.key: c.match.value for c in scroll_filter.must if hasattr(c.match, "value")}
        return [p for p in found if "tenant" not in wanted or p.payload.get("tenant") == wanted["tenant"]][:limit], offset


def test_restricted_neighbour_reaches_no_model(env):
    page2, path = _image_only(env, 2, "blue")
    page2["tenant"] = "beta"
    ctrl, models = _controller(env, _ScopedStore([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, filters={**TEXT_HINT, "tenant": "alpha"}, max_evidence_segments=2)

    assert _digest(path) not in _sent(models)
    assert "doc_p2" not in [e.candidate_id for e in response.evidence]
    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert "[doc_p2]" not in with_canonical_tokens(models.chats[0]["prompt"], _NAMED)


@pytest.mark.parametrize("case", ["outside_roots", "missing_file"])
def test_refused_or_missing_image_is_not_recovered(env, case):
    if case == "outside_roots":
        page2, path = _image_only(env, 2, "blue", folder=env.private)
        digest = _digest(path)
    else:
        page2 = _page(2, str(env.approved / "gone.png"), text="")
        digest = None
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, max_evidence_segments=2)

    assert digest not in _sent(models)
    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert "[doc_p2]" not in with_canonical_tokens(models.chats[0]["prompt"], _NAMED)
    assert models.probes == 0
    assert "UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD" in response.metrics["fallbacks"]
    assert str(env.private) not in json.dumps(response.to_dict(), default=str)


def test_an_image_refused_at_the_last_check_is_recorded_and_withheld(env):
    page2, path = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))
    real = ctrl._authorize_evidence_media

    def vanishes(evidence):
        Path(path).unlink()          # disappears between retrieval and reading
        return real(evidence)
    ctrl._authorize_evidence_media = vanishes

    response = _ask(ctrl, max_evidence_segments=2)

    delivery = response.metrics["reader_delivery"]
    assert delivery["media_removed"] == [{"candidate_id": "doc_p2", "kind": "image", "reason": "MEDIA_FILE_MISSING"}]
    assert _reasons(response) == {"doc_p2": "MEDIA_FILE_MISSING"}
    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert "[doc_p2]" not in with_canonical_tokens(models.chats[0]["prompt"], _NAMED)


# ------------------------------------------------------------- 7: image budget
def test_only_one_image_is_handed_over_and_the_rest_is_recorded(env):
    page1, first = _image_only(env, 1, "red")
    page3, third = _image_only(env, 3, "blue")
    page2 = _page(2, None, text=SHEET_1)
    ctrl, models = _controller(env, _Store([page2], neighbours=[page1, page3]))

    response = _ask(ctrl, max_evidence_segments=3)

    chat, = models.chats
    assert chat["images"] == [_digest(first)]
    assert _tokens(chat) == [f"[{_name('doc_p2')}]", f"[{_name('doc_p1')}]"]
    assert _reasons(response) == {"doc_p3": "IMAGE_BUDGET_EXHAUSTED"}
    withheld = next(e for e in response.evidence if e.candidate_id == "doc_p3")
    assert withheld.metadata["reader_delivery"] == {"status": "WITHHELD", "reason": "IMAGE_BUDGET_EXHAUSTED"}
    assert (withheld.source_id, withheld.page_number) == ("doc", 3), "identity stays traceable"


def test_visual_route_withholds_the_pages_beyond_its_one_image(env):
    page1, first = _image_only(env, 1, "red")
    page2, second = _image_only(env, 2, "blue")
    ctrl, models = _controller(env, _Store([page1, page2]))

    response = _ask(ctrl, filters={"p30c_task": "image_retrieval"}, enable_page_expansion=False, retrieval_k=5)

    chat, = models.chats
    assert chat["url"] == VISION and len(chat["images"]) == 1
    assert len(_tokens(chat)) == 1, "no block and no citation token for a page that was not shown"
    assert list(_reasons(response).values()) == ["IMAGE_BUDGET_EXHAUSTED"]
    assert "It is the attached image" not in chat["prompt"], "this route's wording is unchanged"


# ------------------------------------------------------- 8: no vision reader
@pytest.mark.parametrize("vision,health,reason", [
    (False, 200, "VISION_READER_NOT_CONFIGURED"),
    (True, 503, "VISION_READER_UNAVAILABLE"),
    (True, None, "VISION_READER_UNAVAILABLE"),
])
def test_without_a_vision_reader_the_page_is_withheld_and_text_still_answers(env, vision, health, reason):
    page2, path = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]), vision=vision)
    models.health_status = health

    response = _ask(ctrl, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert "[doc_p2]" not in with_canonical_tokens(models.chats[0]["prompt"], _NAMED)
    assert models.probes == (1 if vision else 0), "one try, no retry"
    assert _reasons(response) == {"doc_p2": reason}
    assert [c.candidate_id for c in response.citations] == ["doc_p1"]
    assert "EVIDENCE_WITHHELD_FROM_READER" in response.metrics["fallbacks"]


def test_a_vision_reader_that_fails_after_the_check_ends_the_request_without_a_second_call(env):
    page2, _ = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))
    models.chat_status = 503

    response = _ask(ctrl, max_evidence_segments=2)

    assert [c["url"] for c in models.chats] == [VISION]
    assert response.citations == [] and response.answer.startswith("Unable to answer")
    assert response.metrics["reader_delivery"]["handed_to_vision_reader"] == ["doc_p2"]


@pytest.mark.parametrize("setting,reason", [
    ({"MMR_TEXT_ROUTE_IMAGE_HANDOFF": "0"}, "HANDOFF_DISABLED"),
    ({"MMR_READER_TYPED_CONTRACT": "typed_answer_citations_v1"}, "READER_CONTRACT_UNSUPPORTED"),
])
def test_handoff_can_be_off_and_the_omission_is_still_recorded(env, monkeypatch, setting, reason):
    for name, value in setting.items():
        monkeypatch.setenv(name, value)
    page2, path = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, max_evidence_segments=2)

    assert _digest(path) not in {d for c in models.chats for d in c["images"]}
    assert models.probes == 0
    assert _reasons(response) == {"doc_p2": reason}


def test_nothing_readable_means_no_reader_call(env):
    page1, _ = _image_only(env, 1, "red")
    ctrl, models = _controller(env, _Store([page1]), vision=False)

    response = _ask(ctrl, enable_page_expansion=False)

    assert models.chats == []
    assert response.citations == [] and response.answer.startswith("Unable to answer")
    assert response.metrics["reader_physical_dispatch_count"] == 0
    assert _reasons(response) == {"doc_p1": "VISION_READER_NOT_CONFIGURED"}


def test_public_telemetry_carries_counts_and_no_identities(env):
    from api.operator_trace import public_telemetry_projection

    page1, _ = _image_only(env, 1, "red")
    page3, _ = _image_only(env, 3, "blue")
    ctrl, _models = _controller(env, _Store([_page(2, None, text=SHEET_1)], neighbours=[page1, page3]))

    public = public_telemetry_projection(_ask(ctrl, max_evidence_segments=3).metrics)

    assert (public["reader_image_handoff_count"], public["reader_withheld_count"]) == (1, 1)
    assert "doc_p" not in json.dumps(public)


# ----------------------------------------------- 10: citing what was not given
@pytest.mark.parametrize("cited", ["[doc_p2]", "[doc_p1] [doc_p2]"])
def test_a_citation_of_withheld_evidence_is_refused(env, cited):
    page2, _ = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]), vision=False)
    models.answer = lambda chat: f"The berth is 17 {cited}."

    response = _ask(ctrl, max_evidence_segments=2)

    assert response.citations == [] and response.answer.startswith("Unable to answer")
    assert response.metrics["citation_verifier_status"] == "INVALID_CITATIONS"


def test_picture_evidence_without_stored_text_is_not_silently_blank_on_any_qwen_route(env):
    """The invariant, checked on what the reader received: every block has content or an attached image."""
    page2, path = _image_only(env, 2, "green")
    for vision in (True, False):
        ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]), vision=vision)
        _ask(ctrl, max_evidence_segments=2)
        for chat in models.chats:
            for block in re.findall(r"content:\n(.*?)</EVIDENCE>", chat["prompt"], flags=re.S):
                assert block.strip(), "an empty evidence block was offered for citation"


# ------------------------------------------- the default: withhold, say so, do not switch readers
def test_by_default_the_page_is_withheld_recorded_and_not_citable(env, by_default):
    from api.operator_trace import public_telemetry_projection

    page2, path = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    response = _ask(ctrl, max_evidence_segments=2)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])], "a healthy vision reader is not used"
    assert models.probes == 0
    assert _digest(path) not in {d for c in models.chats for d in c["images"]}
    assert "doc_p2" not in with_canonical_tokens(models.chats[0]["prompt"], _NAMED)
    assert _reasons(response) == {"doc_p2": "HANDOFF_DISABLED"}
    assert [c.candidate_id for c in response.citations] == ["doc_p1"]
    public = public_telemetry_projection(response.metrics)
    assert (public.get("reader_image_handoff_count", 0), public["reader_withheld_count"]) == (0, 1)


def test_by_default_a_citation_of_the_withheld_page_is_refused(env, by_default):
    page2, _ = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))
    models.answer = lambda chat: "The berth is 17 [doc_p2]."

    response = _ask(ctrl, max_evidence_segments=2)

    assert response.citations == [] and response.answer.startswith("Unable to answer")


def test_by_default_nothing_readable_on_a_text_route_means_no_reader_call(env, by_default):
    page1, _ = _image_only(env, 1, "red")
    ctrl, models = _controller(env, _Store([page1]))

    response = _ask(ctrl, enable_page_expansion=False)

    assert models.chats == [] and response.answer.startswith("Unable to answer")
    assert _reasons(response) == {"doc_p1": "HANDOFF_DISABLED"}


def test_by_default_the_visual_route_still_reads_its_one_image(env, by_default):
    page1, first = _image_only(env, 1, "red")
    page2, _ = _image_only(env, 2, "blue")
    ctrl, models = _controller(env, _Store([page1, page2]))

    response = _ask(ctrl, filters={"p30c_task": "image_retrieval"}, enable_page_expansion=False, retrieval_k=5)

    assert [(c["url"], c["images"]) for c in models.chats] == [(VISION, [_digest(first)])]
    assert list(_reasons(response).values()) == ["IMAGE_BUDGET_EXHAUSTED"]


@pytest.mark.parametrize("value,on", [("1", True), ("true", True), ("ON", True),
                                      ("0", False), ("", False), ("enabled", False)])
def test_only_an_explicit_value_switches_the_handoff_on(env, monkeypatch, value, on):
    monkeypatch.setenv("MMR_TEXT_ROUTE_IMAGE_HANDOFF", value)
    page2, _ = _image_only(env, 2, "green")
    ctrl, models = _controller(env, _Store([_sheet1(env)], neighbours=[page2]))

    _ask(ctrl, max_evidence_segments=2)

    assert [c["url"] for c in models.chats] == [VISION if on else READER]
