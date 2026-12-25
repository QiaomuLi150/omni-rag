"""What the public response says when the reader got less than was selected.

Two losses other than complete withholding: an item delivered as text while its
page image, recording or video was not sent, and text shortened to fit the
context budget.  Requests run through the real controller and provider client;
the models are stand-ins (tests/test_reader_handoff.py).
"""

from __future__ import annotations

import json

import pytest

from api.operator_trace import public_telemetry_projection
from src.agent.schemas import SearchEvidence
from src.gateway.reader_delivery import plan_reader_delivery
from tests.test_release_evidence_boundary import TEXT_HINT, _digest, _page, _png, env  # noqa: F401
from tests.test_reader_handoff import (  # noqa: F401
    DECLINE, READER, VISION, _Store, _ask, _block, _clean, _controller, _sent,
)

IMAGE_HINT = {"p30c_task": "visual_document_qa"}
MARK = " …[evidence_text_truncated]"


def _public(response):
    return public_telemetry_projection(response.metrics)


def _rows(response, key):
    return (response.metrics.get("reader_delivery") or {}).get(key, [])


def _item(response, candidate_id):
    return next(e for e in response.evidence if e.candidate_id == candidate_id)


def _long(label, chars):
    body = f"{label} " + "harbour ledger entry. " * (chars // 10)
    return body[:chars - 1] + "."


# ------------------------------------------- a page image that was never sent
@pytest.mark.parametrize("layer", ["2", "Page 2"])
def test_a_scanned_page_with_only_a_page_number_is_reported_as_text_only(env, layer):
    path = _png(env.approved / "scan.png", "green")
    ctrl, models = _controller(env, _Store([_page(2, path, text=layer)]))

    response = _ask(ctrl, enable_page_expansion=False)

    assert [(c["url"], c["images"]) for c in models.chats] == [(READER, [])]
    assert _rows(response, "partial") == [
        {"candidate_id": "doc_p2", "source_id": "doc", "page": 2,
         "reason": "IMAGE_NOT_SENT", "cause": "TEXT_ONLY_ROUTE"}]
    assert _rows(response, "withheld") == [], "partial delivery is not withholding"
    assert _public(response)["reader_partial_count"] == 1
    assert _public(response).get("reader_withheld_count", 0) == 0
    assert _item(response, "doc_p2").metadata["reader_delivery"] == {
        "status": "PARTIAL", "not_sent": ["IMAGE_NOT_SENT"], "cause": "TEXT_ONLY_ROUTE"}
    assert "doc_p" not in json.dumps(_public(response))


@pytest.mark.parametrize("case,cause", [("outside_roots", "MEDIA_OUTSIDE_ALLOWED_ROOTS"),
                                        ("missing", "MEDIA_FILE_MISSING")])
def test_a_refused_or_missing_image_beside_text_says_why(env, case, cause):
    path = (_png(env.private / "scan.png", "blue") if case == "outside_roots"
            else str(env.approved / "gone.png"))
    ctrl, models = _controller(env, _Store([_page(2, path, text="Page 2")]))

    response = _ask(ctrl, enable_page_expansion=False)

    assert [r["cause"] for r in _rows(response, "partial")] == [cause]
    assert case == "missing" or _digest(path) not in _sent(models)
    assert str(env.tmp) not in json.dumps(_public(response))


def test_a_plain_text_document_reports_nothing(env):
    ctrl, _models = _controller(env, _Store([_page(1, None, text="The berth is 17.")]))

    response = _ask(ctrl, enable_page_expansion=False)

    assert "reader_delivery" not in response.metrics
    assert not {"reader_partial_count", "reader_truncated_count"} & set(_public(response))


def test_the_visual_route_reports_only_the_image_over_its_limit(env):
    first = _png(env.approved / "a.png", "red")
    second = _png(env.approved / "b.png", "green")
    store = _Store([_page(1, first, text="Page 1"), _page(2, second, text="Page 2")])
    ctrl, models = _controller(env, store)

    response = _ask(ctrl, filters=dict(IMAGE_HINT), enable_page_expansion=False,
                    retrieval_k=5, max_evidence_segments=5)

    sent = models.chats[-1]["images"]
    assert len(sent) == 1, "the visual route sends one image by default"
    not_sent = {e.candidate_id for e in response.evidence if e.image_path and _digest(e.image_path) not in sent}
    assert not_sent, "a second page was selected"
    assert {(r["candidate_id"], r["cause"]) for r in _rows(response, "partial")} == {
        (candidate, "IMAGE_BUDGET_EXHAUSTED") for candidate in not_sent}


def test_a_declined_answer_still_counts_the_partial_delivery(env):
    path = _png(env.approved / "scan.png", "green")
    ctrl, models = _controller(env, _Store([_page(2, path, text="2")]))
    models.answer = lambda chat: DECLINE

    response = _ask(ctrl, enable_page_expansion=False)

    assert response.status.name == "INSUFFICIENT_EVIDENCE" and not response.evidence
    assert _public(response)["reader_partial_count"] == 1


def test_a_failed_reader_call_keeps_the_record(env):
    path = _png(env.approved / "scan.png", "green")
    ctrl, models = _controller(env, _Store([_page(2, path, text="2")]))
    models.chat_status = 500

    response = _ask(ctrl, enable_page_expansion=False)

    assert response.status.name == "TOOL_FAILURE"
    assert _public(response)["reader_partial_count"] == 1


# -------------------------------------------------------- shortened evidence
def test_a_long_page_among_five_items_is_reported_as_shortened(env):
    pages = [_page(1, None, text=_long("first", 12000))] + [
        _page(n, None, text=f"Short note {n}.") for n in range(2, 6)]
    ctrl, models = _controller(env, _Store(pages))

    response = _ask(ctrl, enable_page_expansion=False, retrieval_k=5, max_evidence_segments=5)

    assert _rows(response, "truncated") == [
        {"candidate_id": "doc_p1", "source_id": "doc", "page": 1,
         "reason": "CONTEXT_BUDGET", "source_text_chars": 12000, "delivered_text_chars": 2400}]
    delivered = _block(models.chats[0], "doc_p1").split("content:\n", 1)[1].rsplit("\n</EVIDENCE>", 1)[0]
    assert delivered.endswith(MARK) and len(delivered) - len(MARK) == 2400
    assert _public(response)["reader_truncated_count"] == 1
    assert "reader_partial_count" not in _public(response)
    assert _item(response, "doc_p1").metadata["reader_delivery"] == {
        "status": "PARTIAL", "text_truncated": True, "source_text_chars": 12000, "delivered_text_chars": 2400}
    assert [c.candidate_id for c in response.citations] == ["doc_p1"]


@pytest.mark.parametrize("chars,shortened", [(12000, 0), (12001, 1)])
def test_the_exact_budget_boundary(env, chars, shortened):
    ctrl, _models = _controller(env, _Store([_page(1, None, text=_long("only", chars))]))

    response = _ask(ctrl, enable_page_expansion=False)

    assert _public(response).get("reader_truncated_count", 0) == shortened


def test_each_shortened_item_is_counted_and_a_declined_answer_keeps_the_count(env):
    pages = [_page(n, None, text=_long(f"page{n}", 9000)) for n in (1, 2)]
    ctrl, models = _controller(env, _Store(pages))
    models.answer = lambda chat: DECLINE

    response = _ask(ctrl, enable_page_expansion=False, retrieval_k=2, max_evidence_segments=2)

    assert response.status.name == "INSUFFICIENT_EVIDENCE" and not response.evidence
    assert [r["delivered_text_chars"] for r in _rows(response, "truncated")] == [6000, 6000]
    assert _public(response)["reader_truncated_count"] == 2


def test_an_item_cut_to_nothing_is_withheld_and_not_citable(env):
    """After a context-length refusal the block headers alone can fill the smaller budget."""
    name = "ledger-" + "x" * 200
    pages = [_page(n, None, text=_long(f"page{n}", 4000), item_id=f"{name}_p{n}", source_id=name)
             for n in range(1, 6)]
    ctrl, models = _controller(env, _Store(pages))
    real_send = models.send

    def refuse_first(request, **kwargs):
        if request.url.endswith("/v1/chat/completions") and not getattr(models, "refused", False):
            models.refused = True
            return models._reply(request, 400, {"error": "Input length (60000) exceeds model's maximum context length"})
        return real_send(request, **kwargs)

    models.send = refuse_first

    response = _ask(ctrl, enable_page_expansion=False, retrieval_k=5, max_evidence_segments=5)

    assert {r["reason"] for r in _rows(response, "withheld")} == {"CONTEXT_BUDGET_OMITTED"}
    assert _public(response)["reader_withheld_count"] == 5
    assert "reader_truncated_count" not in _public(response), "omitted is not merely shortened"
    assert response.citations == []


def test_a_recording_or_clip_read_as_its_text_is_reported():
    spoken = SearchEvidence(evidence_id="e1", candidate_id="talk_c1", source_id="talk", source_name="talk",
                            modality="AUDIO", text="The berth is 17.", metadata={"audio_path": "talk.wav"})
    shown = SearchEvidence(evidence_id="e2", candidate_id="talk_c2", source_id="talk", source_name="talk",
                           modality="VIDEO", text="A slide lists the berths.", metadata={"video_path": "talk.mp4"})

    delivery = plan_reader_delivery([spoken, shown], sends_images=False, image_cap=1)

    assert [(r["candidate_id"], r["reason"]) for r in delivery.partial] == [
        ("talk_c1", "AUDIO_NOT_SENT"), ("talk_c2", "VIDEO_NOT_SENT")]
    assert delivery.withheld == []
