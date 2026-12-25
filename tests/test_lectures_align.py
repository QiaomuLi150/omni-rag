"""Anchor alignment on synthetic lectures with known revisits, skipped anchors and off-anchor stretches."""

import numpy as np
import pytest

from src.lectures import align as al
from src.lectures.schema import Kind, Unit

VOCAB = {
    0: "hashing hash table collision chaining bucket load factor",
    1: "sorting merge recursion recurrence subproblem divide conquer",
    2: "graph vertex edge breadth traversal shortest path queue",
    3: "dynamic memoization fibonacci bowling dag topological order",
    4: "heap priority binary tree insert extract maximum sift",
}
ASIDE = "the exam will be on thursday please bring pencils homework deadline friday office hours"


def _windows(plan, per=3):
    texts, spans, t = [], [], 0.0
    for key in plan:
        for _ in range(per):
            base = ASIDE if key is None else VOCAB[key]
            words = base.split()
            texts.append(" ".join(words[:5]) + " " + (" ".join(words[3:]) if key is not None else "tests are fair"))
            spans.append((t, t + 30.0))
            t += 30.0
    return texts, spans


def test_forward_lecture_is_labelled_in_order_with_spans():
    texts, spans = _windows([0, 1, 2])
    res = al.align(texts, spans, [VOCAB[0], VOCAB[1], VOCAB[2]])
    assert res.labels == [0] * 3 + [1] * 3 + [2] * 3
    assert res.spans[1] == [(90.0, 180.0)] and res.summary["revisits"] == 0 and res.summary["none_share"] == 0
    assert min(res.confidence) > 0.6


def test_a_revisit_gives_two_spans_and_is_counted():
    texts, spans = _windows([0, 1, 2, 1, 3])
    res = al.align(texts, spans, [VOCAB[i] for i in range(4)])
    assert res.labels == [0] * 3 + [1] * 3 + [2] * 3 + [1] * 3 + [3] * 3
    assert res.spans[1] == [(90.0, 180.0), (270.0, 360.0)]
    assert res.summary["revisits"] == 1


def test_a_skipped_anchor_gets_no_span_and_is_reported():
    texts, spans = _windows([0, 2, 3])
    res = al.align(texts, spans, [VOCAB[i] for i in range(5)])
    assert 1 not in res.spans and 4 not in res.spans
    assert res.summary["anchors_never_covered"] == [1, 4]
    assert res.labels == [0] * 3 + [2] * 3 + [3] * 3


def test_off_anchor_stretch_is_none_and_a_revisit_through_it_is_not_free():
    texts, spans = _windows([0, 1, None, 1, 2])
    res = al.align(texts, spans, [VOCAB[i] for i in range(3)])
    assert res.labels[6:9] == [None] * 3
    assert res.labels[9:12] == [1] * 3, "back to the anchor it left: the resume cost, not the revisit cost"
    assert res.summary["revisits"] == 0
    assert res.summary["none_share"] == pytest.approx(3 / 15)
    texts, spans = _windows([0, 1, 2, None, 0, 3])
    res = al.align(texts, spans, [VOCAB[i] for i in range(4)])
    assert res.labels[12:15] == [0] * 3 and res.summary["revisits"] == 1, "a revisit after an aside still counts as one"


def test_a_stray_window_does_not_break_the_run():
    texts, spans = _windows([0, 1, 2])
    texts[4] = ASIDE                                   # one noisy window inside anchor 1
    res = al.align(texts, spans, [VOCAB[i] for i in range(3)])
    assert res.labels[3:6] == [1, 1, 1] or res.labels[3:6] == [1, None, 1]
    assert res.labels[:3] == [0] * 3 and res.labels[6:] == [2] * 3


def test_empty_inputs_and_applying_to_units():
    assert al.align([], [], ["x"]).labels == []
    texts, spans = _windows([0, 1])
    res = al.align(texts, spans, [VOCAB[0], VOCAB[1]])
    mk = lambda i, kind, **kw: Unit(item_id=i, kind=kind, course_id="c", lecture_id="L", source_id="L", acl_scope="course:c", asset_ids=["a"], license_keys=["k"], **kw)
    wins = [mk(f"L:tw:{i:09d}", Kind.TRANSCRIPT_WINDOW, text=t, start_timestamp=s, end_timestamp=e, transcript_source="provided_captions") for i, (t, (s, e)) in enumerate(zip(texts, spans))]
    anchors = [mk("L:ns:p001s01", Kind.NOTES_SECTION, text=VOCAB[0], section_title="A", page_number=1), mk("L:ns:p001s02", Kind.NOTES_SECTION, text=VOCAB[1], section_title="B", page_number=1)]
    al.apply_alignment(wins, anchors, res)
    assert anchors[0].covered_spans == [(0.0, 90.0)] and anchors[1].covered_spans == [(90.0, 180.0)]
    assert wins[0].links["notes_section"] == ["L:ns:p001s01"] and 0.0 < wins[0].link_confidence["L:ns:p001s01"] <= 1.0
    assert all(u.validate() == [] for u in wins + anchors)
