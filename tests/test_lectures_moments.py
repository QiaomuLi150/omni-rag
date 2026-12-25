"""Link building and moment assembly on a small synthetic lecture."""

import pytest

from src.lectures import moments as mo
from src.lectures.schema import Kind, Unit, unit_id, time_position, notes_position


def _u(kind, **kw):
    base = dict(kind=kind, course_id="c", lecture_id="L", source_id="L", acl_scope="course:c", asset_ids=["a"], license_keys=["k"])
    base.update(kw)
    return Unit(**base)


def W(t0, t1, text="speech"):
    return _u(Kind.TRANSCRIPT_WINDOW, item_id=unit_id("L", Kind.TRANSCRIPT_WINDOW, time_position(t0)), text=text, start_timestamp=t0, end_timestamp=t1, transcript_source="provided_captions")


def F(t, t1=None):
    return _u(Kind.KEYFRAME, item_id=unit_id("L", Kind.KEYFRAME, time_position(t)), start_timestamp=t, end_timestamp=t1 if t1 is not None else t + 8, image_path=f"/f/{t}.jpg")


def N(page, ordinal, spans):
    return _u(Kind.NOTES_SECTION, item_id=unit_id("L", Kind.NOTES_SECTION, notes_position(page, ordinal)), text="notes", section_title=f"S{page}.{ordinal}", page_number=page, covered_spans=spans)


def lecture():
    wins = [W(i * 30, i * 30 + 30) for i in range(20)]                  # 0..600 s
    frames = [F(t) for t in range(5, 600, 25)]
    notes = [N(1, 1, [(0.0, 300.0)]), N(1, 2, [(300.0, 600.0)])]
    for w in wins:
        n = notes[0] if w.start_timestamp < 300 else notes[1]
        w.links["notes_section"] = [n.item_id]
        w.link_confidence[n.item_id] = 0.9
    mo.build_links(wins, frames, notes)
    return wins, frames, notes


def test_links_windows_to_nearby_frames_and_frames_to_window_and_notes():
    wins, frames, notes = lecture()
    w = wins[2]                                                       # 60..90
    assert all(60 - 5 <= int(i.split(":")[2]) / 1000 <= 90 + 5 for i in w.links["keyframes"])
    f = next(f for f in frames if f.start_timestamp == 130)           # inside window 120..150
    assert f.links["windows"] == [unit_id("L", Kind.TRANSCRIPT_WINDOW, time_position(120))]
    assert f.links["notes_section"] == [notes[0].item_id] and f.link_confidence[notes[0].item_id] == 0.9
    assert all(u.validate() == [] for u in wins + frames + notes)


def test_candidates_cluster_by_time_and_a_cross_modal_cluster_outscores_a_single_one():
    wins, frames, notes = lecture()
    store = mo.UnitStore(wins + frames + notes)
    cands = [(wins[2], 0.80), (next(f for f in frames if f.start_timestamp == 80), 0.60),     # one moment around 60..90: speech + board
             (wins[12], 0.82)]                                                                   # a lone window at 360..390, slightly higher relevance
    asm = mo.assemble(cands, store, required_kinds=["transcript_window", "keyframe"])
    assert len(asm.moments) == 2
    first, second = asm.moments
    assert first.lecture_id == "L" and first.t0 <= 60 and first.t1 >= 90 and "keyframe" in first.kinds and "transcript_window" in first.kinds
    assert first.score > second.score, "two kinds and an agreeing notes section beat a slightly higher single-kind score"
    assert first.score - 0.80 <= 0.10 + 1e-9, "the bonus is capped"
    assert first.completeness == 1.0 and second.completeness == 1.0, "expansion delivers the board frame next to the lone window"
    assert mo.assemble(cands, store, required_kinds=["transcript_window", "slide_page"]).moments[0].completeness == 0.5
    assert first.notes_section == notes[0].item_id and first.links_used


def test_span_cap_dedupe_max_moments_and_unplaced_are_reported_not_silent():
    wins, frames, notes = lecture()
    store = mo.UnitStore(wins + frames + notes)
    many = [(wins[i], 0.5 + i / 100) for i in range(0, 20, 2)]       # a candidate every 60 s
    asm = mo.assemble(many, store, mo.AssembleConfig(max_moments=3))
    assert len(asm.moments) == 3 and all(m.t1 - m.t0 <= 90.0 + 1e-9 for m in asm.moments)
    assert asm.dropped and {d["reason"] for d in asm.dropped} <= {"beyond max_moments", "within dedupe gap of a better moment", "overlaps a better moment"}
    for a, b in zip(asm.moments, asm.moments[1:]):
        assert abs(a.t0 - b.t0) > 0
    unaligned = N(2, 1, [])
    asm2 = mo.assemble([(unaligned, 0.9), (wins[0], 0.5)], mo.UnitStore(wins + frames + notes + [unaligned]))
    assert [x["item_id"] for x in asm2.unplaced] == [unaligned.item_id] and len(asm2.moments) == 1


def test_a_notes_candidate_is_placed_by_its_covered_span_and_delivers_that_section():
    wins, frames, notes = lecture()
    default = mo.assemble([(notes[1], 0.7)], mo.UnitStore(wins + frames + notes))
    assert default.moments == [] and any("too broad" in x["reason"] for x in default.unplaced), "a 300 s notes section cannot found a moment by default (see test_lectures_evidence_selection)"
    asm = mo.assemble([(notes[1], 0.7)], mo.UnitStore(wins + frames + notes), mo.AssembleConfig(broad_notes_seed=True))   # the original behaviour, kept switchable
    assert asm.moments and asm.moments[0].t0 >= 300 - 1 and asm.moments[0].notes_section == notes[1].item_id
    ids = [u.item_id for u in asm.evidence[asm.moments[0].moment_id]]
    assert ids[0] == notes[1].item_id and ids[1:] == sorted(ids[1:], key=lambda i: (i.split(":")[1] != "tw", i))


def test_moment_ids_round_outward_and_parse_back():
    from src.lectures.schema import moment_id, parse_moment_id
    assert moment_id("L", 60.4, 90.2) == "L@60-91" and parse_moment_id("[L@60-91]") == ("L", 60.0, 91.0)


def test_a_long_chain_of_neighbouring_candidates_is_split_around_its_best_candidates_not_capped_around_the_wrong_one():
    wins, frames, notes = lecture()                        # 20 windows of 30 s, no gap between them: any retrieved neighbours chain into one cluster
    scores = {i: 0.30 for i in range(2, 16)}
    scores[4], scores[11] = 0.90, 0.80                      # the best evidence is far apart inside one long chain
    asm = mo.assemble([(wins[i], s) for i, s in scores.items()], mo.UnitStore(wins + frames + notes), mo.AssembleConfig(max_moments=3))
    spans = [(m.t0, m.t1) for m in asm.moments]
    assert all(b - a <= 90.0 + 1e-9 for a, b in spans), spans
    first, second = asm.moments[0], asm.moments[1]
    assert first.t0 <= 4 * 30 and first.t1 >= 4 * 30 + 30, "the best window is inside the best moment"
    assert second.t0 <= 11 * 30 and second.t1 >= 11 * 30 + 30, "the second best window is inside the second moment, not lost to a cap centred elsewhere"
    assert first.score > second.score and len(asm.moments) == 3
    for i, a in enumerate(asm.moments):
        for b in asm.moments[i + 1:]:
            assert a.t1 <= b.t0 or b.t1 <= a.t0, "moments of one cluster do not overlap"


def test_dedupe_by_gap_still_applies_between_different_clusters_but_not_inside_one():
    wins, frames, notes = lecture()
    store = mo.UnitStore(wins + frames + notes)
    cfg = mo.AssembleConfig(max_moments=5, cluster_gap_s=10.0, dedupe_gap_s=100.0)
    far_apart_clusters = mo.assemble([(wins[0], 0.9), (wins[3], 0.8)], store, cfg)     # 90 s apart: two clusters, closer than the 100 s dedupe gap
    assert len(far_apart_clusters.moments) == 1 and far_apart_clusters.dropped[0]["reason"] == "within dedupe gap of a better moment"
    one_cluster = mo.assemble([(wins[i], 0.9 - i * 0.01) for i in range(0, 8)], store, mo.AssembleConfig(max_moments=5, dedupe_gap_s=100.0))
    assert len(one_cluster.moments) >= 2, "slices of a single long cluster are not 'duplicates' of each other"


def test_the_bonus_is_on_the_relevance_scale_and_can_not_outrank_it():
    wins, frames, notes = lecture()
    store = mo.UnitStore(wins + frames + notes)
    # relevance on a 0..1 scale: a clearly relevant lone window against a weak candidate that has three kinds of evidence and an agreeing notes section
    strong = (wins[2], 0.90)
    weak = [(wins[12], 0.40), (next(f for f in frames if 360 <= f.start_timestamp <= 390), 0.40), (notes[1], 0.40)]
    asm = mo.assemble([strong] + weak, store)
    assert asm.moments[0].t0 <= 60 and asm.moments[0].t1 >= 90, "agreement and breadth reorder close scores; they never lift a weak candidate over a strong one"
    assert asm.moments[1].score - 0.40 <= 0.10 + 1e-9
    # the same two on a raw RRF scale (0.032 vs 0.015) would invert: this is why callers must normalise before assembling
    raw = mo.assemble([(wins[2], 0.032)] + [(u, 0.015) for u, _ in weak], store)
    assert raw.moments[0].t0 > 300, "documented hazard: a bonus tuned for 0..1 swamps a 0.03 scale"
