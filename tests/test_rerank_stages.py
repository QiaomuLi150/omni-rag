"""Reranking pages that come with their text: text first, images for the leaders.

The reranker is a fake that records what it was sent.
"""

from types import SimpleNamespace

import pytest
from PIL import Image

from src.gateway.production_controller import ProductionMultimodalController


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))

LONG_TEXT = "Net revenue rose in the fourth quarter on higher volumes. " * 6  # well over 200 characters


class _Reranker:
    """Scores by a table per pass; ``fail_pass`` makes one pass raise."""

    def __init__(self, text_scores, image_scores=None, fail_pass=None):
        self.passes = [text_scores, image_scores or {}]
        self.fail_pass = fail_pass
        self.calls = []

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        index = len(self.calls)
        self.calls.append([{"id": c["id"], "image": bool(c.get("image_path")), "modality": c.get("modality")} for c in candidates])
        if self.fail_pass == index:
            raise RuntimeError("reranker busy")
        scores = self.passes[min(index, 1)]
        ordered = sorted((SimpleNamespace(id=c["id"], score=scores.get(c["id"], 0.0)) for c in candidates), key=lambda x: -x.score)
        return SimpleNamespace(candidates=ordered, degraded=False)


def _controller(gateway, mode="leaders", leaders=3) -> ProductionMultimodalController:
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl._init_caches()
    ctrl.gateway = gateway
    ctrl.max_reranked_candidates = 20
    ctrl.rerank_images = mode
    ctrl.rerank_image_leaders = leaders
    return ctrl


@pytest.fixture()
def pages(tmp_path):
    def make(count, text=LONG_TEXT):
        rows = []
        for index in range(1, count + 1):
            picture = tmp_path / f"page_{index}.png"
            Image.new("RGB", (8, 8), "white").save(picture)
            rows.append({
                "id": f"p{index}", "candidate_id": f"p{index}", "modality": "PDF_PAGE",
                "content": text, "image_path": str(picture), "rrf_score": 1.0 / index,
            })
        return rows

    return make


def _ids(candidates):
    return [c["id"] for c in candidates]


def test_text_pass_for_everyone_then_images_for_the_leaders(pages):
    text_scores = {"p6": 0.9, "p2": 0.8, "p4": 0.7, "p1": 0.6, "p3": 0.5, "p5": 0.4}
    image_scores = {"p4": 0.95, "p6": 0.6, "p2": 0.2}
    gateway = _Reranker(text_scores, image_scores)
    ranked, degraded, status = _controller(gateway)._rerank_candidates("revenue in the fourth quarter", pages(6), "off", 30.0)

    assert (degraded, status) == (False, "APPLIED")
    first, second = gateway.calls
    assert len(first) == 6 and not any(c["image"] for c in first), "the first pass reads text only"
    assert _ids(second) == ["p6", "p2", "p4"] and all(c["image"] for c in second), "the leaders are judged again with images"
    assert _ids(ranked) == ["p4", "p6", "p2", "p1", "p3", "p5"]
    assert [c["rerank_rank"] for c in ranked] == [1, 2, 3, 4, 5, 6]
    assert ranked[0]["rerank_score"] == 0.95 and ranked[0]["rerank_image_pass"] is True
    assert ranked[3]["rerank_score"] == 0.6 and "rerank_image_pass" not in ranked[3]


def test_every_image_is_judged_when_asked(pages):
    gateway = _Reranker({"p2": 0.9, "p1": 0.1})
    ranked, _, status = _controller(gateway, mode="all")._rerank_candidates("q", pages(6), "off", 30.0)
    assert len(gateway.calls) == 1 and all(c["image"] for c in gateway.calls[0])
    assert status == "APPLIED" and _ids(ranked)[:2] == ["p2", "p1"]


def test_no_image_is_judged_when_switched_off(pages):
    gateway = _Reranker({"p3": 0.9})
    ranked, _, _ = _controller(gateway, mode="none")._rerank_candidates("q", pages(2), "off", 30.0)
    assert len(gateway.calls) == 1 and not any(c["image"] for c in gateway.calls[0])
    assert _ids(ranked) == ["p1", "p2"]


def test_a_pool_no_larger_than_the_leaders_is_judged_once_with_images(pages):
    gateway = _Reranker({"p2": 0.9, "p3": 0.5, "p1": 0.1})
    ranked, _, _ = _controller(gateway, leaders=3)._rerank_candidates("q", pages(3), "off", 30.0)
    assert len(gateway.calls) == 1 and all(c["image"] for c in gateway.calls[0])
    assert _ids(ranked) == ["p2", "p3", "p1"]


def test_a_page_without_enough_text_keeps_its_image(pages):
    rows = pages(5)
    rows[1]["content"] = "Figure 3"  # a chart page: the text says nothing
    gateway = _Reranker({"p2": 0.9, "p1": 0.8, "p3": 0.7, "p4": 0.2, "p5": 0.1}, {"p2": 0.9, "p1": 0.8, "p3": 0.7})
    _controller(gateway)._rerank_candidates("q", rows, "off", 30.0)
    first = {c["id"]: c["image"] for c in gateway.calls[0]}
    assert first == {"p1": False, "p2": True, "p3": False, "p4": False, "p5": False}


def test_pictures_and_video_segments_are_judged_as_before(pages, tmp_path):
    rows = pages(5, text="")  # pictures: nothing but the image
    rows.append({"id": "v1", "candidate_id": "v1", "modality": "VIDEO_SEGMENT", "content": LONG_TEXT, "frame_paths": [rows[0]["image_path"]]})
    gateway = _Reranker({"p3": 0.9, "v1": 0.8})
    ranked, _, status = _controller(gateway)._rerank_candidates("q", rows, "off", 30.0)
    assert len(gateway.calls) == 1, "nothing was held back, so there is no second pass"
    assert all(c["image"] for c in gateway.calls[0] if c["id"].startswith("p"))
    assert status == "APPLIED" and _ids(ranked)[:2] == ["p3", "v1"]


def test_text_ranking_stands_when_the_image_pass_fails(pages):
    gateway = _Reranker({"p6": 0.9, "p2": 0.8, "p4": 0.7, "p1": 0.6}, fail_pass=1)
    ranked, degraded, status = _controller(gateway)._rerank_candidates("q", pages(6), "off", 30.0)
    assert (degraded, status) == (False, "APPLIED")
    assert _ids(ranked)[:4] == ["p6", "p2", "p4", "p1"]
    assert all("rerank_image_pass" not in c for c in ranked)


def test_image_pass_is_skipped_when_no_time_is_left(pages):
    gateway = _Reranker({"p6": 0.9, "p2": 0.8, "p4": 0.7})
    ranked, degraded, _ = _controller(gateway)._rerank_candidates("q", pages(6), "off", 0.2)
    assert len(gateway.calls) == 1 and not degraded
    assert _ids(ranked)[:3] == ["p6", "p2", "p4"]


def test_settings_are_read_from_the_environment(monkeypatch):
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    monkeypatch.setenv("MMR_RERANK_IMAGES", "ALL")
    monkeypatch.setenv("MMR_RERANK_IMAGE_LEADERS", "8")
    ctrl._init_media_settings()
    assert (ctrl.rerank_images, ctrl.rerank_image_leaders) == ("all", 8)
    monkeypatch.setenv("MMR_RERANK_IMAGES", "sometimes")
    monkeypatch.delenv("MMR_RERANK_IMAGE_LEADERS")
    ctrl._init_media_settings()
    assert (ctrl.rerank_images, ctrl.rerank_image_leaders) == ("leaders", 5)
