"""Evidence selection: broad notes cannot found a moment, standalone notes reach the reader with their own section/page citation, standalone blocks keep their packing budget.
Deterministic and synthetic (plus a saved-vector mechanics check that skips without the L15 data); no question, evidence id, timestamp or answer of the evaluation appears in the code under test."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench.lecturebench.staging import StagingIndex
from src.lectures import moments as mo
from src.lectures import mvp
from src.lectures import reader as rd
from src.lectures import retriever as rt
from src.lectures.moments import AssembleConfig, UnitStore
from src.lectures.packer import PackConfig, pack
from src.lectures.schema import Kind, Unit, notes_position, time_position, unit_id
from src.security.principals import Principal

PR = Principal("p", frozenset({"course:c"}))


def _u(kind, **kw):
    base = dict(kind=kind, course_id="c", lecture_id="L", source_id="L", acl_scope="course:c", asset_ids=["a"], license_keys=["k"])
    base.update(kw)
    return Unit(**base)


def W(t0, t1, text="speech"):
    return _u(Kind.TRANSCRIPT_WINDOW, item_id=unit_id("L", Kind.TRANSCRIPT_WINDOW, time_position(t0)), text=text, start_timestamp=t0, end_timestamp=t1, transcript_source="provided_captions")


def N(page, ordinal, spans, text="notes text", title=None):
    return _u(Kind.NOTES_SECTION, item_id=unit_id("L", Kind.NOTES_SECTION, notes_position(page, ordinal)), text=text, section_title=title or f"S{page}.{ordinal}", page_number=page, covered_spans=spans)


def test_a_broad_notes_section_does_not_found_a_moment_but_a_narrow_one_still_does():
    wins = [W(i * 30, i * 30 + 30) for i in range(30)]                              # 0..900 s
    broad = N(1, 1, [(0.0, 700.0)])                                                  # covers 700 s: it cannot say where it is relevant
    store = UnitStore(wins + [broad])
    cands = [(broad, 1.0), (wins[20], 0.9)]
    old = mo.assemble(cands, store, AssembleConfig(broad_notes_seed=True))
    new = mo.assemble(cands, store, AssembleConfig())
    assert any(m.t0 <= 350 <= m.t1 and not (m.t0 <= 610 <= m.t1) for m in old.moments), "the hub: a moment centred on the middle of the notes span (350 s) although the speech evidence is at 610 s"
    assert [round(m.t0) for m in new.moments] == [595] and new.moments[0].seed_kinds == ["transcript_window"], "only the speech candidate founds a moment"
    assert broad.item_id in {u.item_id for u in new.evidence[new.moments[0].moment_id]} or not new.moments[0].units, "context, not a seed"
    assert any("too broad" in x["reason"] and x["item_id"] == broad.item_id for x in new.unplaced), "reported, not silently dropped"
    narrow = N(1, 2, [(600.0, 660.0)])
    seeded = mo.assemble([(narrow, 1.0)], UnitStore(wins + [narrow]), AssembleConfig())
    assert len(seeded.moments) == 1 and seeded.moments[0].seed_kinds == ["notes_section"], "a notes section no longer than one moment still founds a moment"


def test_the_best_speech_moment_is_not_crowded_out_by_notes_founded_moments():
    wins = [W(i * 30, i * 30 + 30) for i in range(30)]
    notes = [N(1, k + 1, [(k * 300.0, k * 300.0 + 290.0)]) for k in range(3)]       # three broad sections (relevance 1.0 each)
    store = UnitStore(wins + notes)
    cands = [(n, 1.0) for n in notes] + [(wins[28], 0.9)]
    cfg = dict(max_moments=3, cluster_gap_s=15.0)
    old = mo.assemble(cands, store, AssembleConfig(broad_notes_seed=True, **cfg))
    new = mo.assemble(cands, store, AssembleConfig(**cfg))
    assert not any(m.t0 <= 855 <= m.t1 for m in old.moments), "old: three notes hubs take every slot"
    assert any(m.t0 <= 855 <= m.t1 for m in new.moments), "new: the speech evidence keeps its slot"


def _index(tmp_path, notes_bm25_hit=True):
    rng = np.random.RandomState(11)

    def vec(base=None, mix=0.0):
        v = rng.randn(2048)
        if base is not None:
            v = mix * base * np.linalg.norm(v) + (1 - mix) * v
        return v / np.linalg.norm(v)

    wins = [W(i * 30.0, i * 30.0 + 30.0, f"window {i} about topicw{i}") for i in range(20)]
    standalone = N(4, 1, [], text="coined by quasarname because funding was needed" if notes_bm25_hit else "unrelated words entirely", title="Origin of the name")
    q = vec()
    vectors = {w.item_id: vec() for w in wins}
    vectors[standalone.item_id] = q                                                    # the notes section matches the question densely
    idx = StagingIndex.build_from_arrays(wins + [standalone], vectors, tmp_path / "ix")
    return idx, q, standalone


def test_an_unaligned_notes_section_that_both_channels_rank_first_is_delivered_standalone_with_its_own_citation(tmp_path):
    idx, q, notes = _index(tmp_path)
    try:
        res = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("who coined quasarname", q, PR)
        sa = [m for m in res.evidence if m.get("standalone")]
        assert len(sa) == 1 and sa[0]["moment_id"] == "L@notes-p004s01" and sa[0]["t0"] is None and sa[0]["t1"] is None, "no video timestamp is invented"
        assert [u["unit_id"] for u in sa[0]["units"]] == [notes.item_id] and sa[0]["units"][0]["section_title"] == "Origin of the name" and sa[0]["units"][0]["page"] == 4
        assert res.evidence[-1] is sa[0], "after the timed moments"
        old = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8, standalone_notes=False).search("who coined quasarname", q, PR)
        assert not any(m.get("standalone") for m in old.evidence) and notes.item_id not in {u["unit_id"] for m in old.evidence for u in m["units"]}, "the defect: it was dropped"
        packed = pack(res.assembly)
        block = next(b for b in packed.blocks if b["moment"] == "L@notes-p004s01")
        assert "lecture notes, section \"Origin of the name\", page 4 (no video timestamp)" in block["text"] and "Notes, Origin of the name:" in block["text"]
        g = rd.ground("The name was coined because funding was needed [L@notes-p004s01].", res, False, "T")
        c = g.citations[0]
        assert c["standalone_notes"] and c["section"] == "Origin of the name" and c["page"] == 4 and c["time"] is None and c["t0"] is None and g.invalid_citations == []
        assert g.claims[0]["status"] == "supported" and g.grounded
        assert rd.ground("It was said at [t=0:10] [L@notes-p004s01].", res, False, "T").invalid_citations, "a time tag never resolves to a standalone notes moment"
    finally:
        idx.close()


def test_a_standalone_notes_section_needs_both_text_channels_to_agree(tmp_path):
    idx, q, notes = _index(tmp_path, notes_bm25_hit=False)
    try:
        res = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("who coined quasarname", q, PR)
        assert not any(m.get("standalone") for m in res.evidence), "dense says yes, the lexical channel says no: not delivered"
    finally:
        idx.close()


def test_a_standalone_block_is_budgeted_first_and_keeps_its_place_after_the_timed_moments():
    from src.lectures.moments import Assembly
    from src.lectures.schema import Moment

    big = [W(i * 30.0, i * 30.0 + 30.0, "word " * 700) for i in range(3)]
    m1 = Moment("L@0-90", "L", 0.0, 90.0, 1.0, [w.item_id for w in big])
    notes = N(4, 1, [], text="short notes text", title="Origin")
    sa = Moment("L@notes-p004s01", "L", None, None, 0.9, [notes.item_id], ["notes_section"], notes.item_id, standalone=True)
    asm = Assembly([m1, sa], {m1.moment_id: big, sa.moment_id: [notes]})
    packed = pack(asm, PackConfig(text_cap=1500))
    assert [b["moment"] for b in packed.blocks] == ["L@0-90", "L@notes-p004s01"], "prompt order: timed first, standalone after"
    assert packed.blocks[1]["units"] == [notes.item_id], "the short notes block survived although the timed moment used the budget"


def test_with_only_standalone_moments_there_is_no_clip_to_cut():
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.exclusions, pipe.av_windows = {}, {}
    res = type("R", (), {"evidence": [{"moment_id": "L@notes-p004s01", "standalone": True, "lecture_id": "L", "t0": None, "t1": None, "units": []}]})()
    assert pipe._joint("q", res) is None


L15 = Path(__file__).resolve().parents[1] / "data/lectures/ocw_6006_s2020"


@pytest.mark.skipif(not (L15 / "_eval_l15_v1/question_vectors.npz").exists(), reason="needs the saved L15 question vectors")
def test_saved_vector_mechanics_standalone_notes_reach_the_reader_and_the_speech_moment_is_not_crowded_out(tmp_path):
    """A mechanics check, not an accuracy claim: the frozen evaluation's own saved vectors, old against new configuration."""
    from research.experiments.l15_eval_offline_mechanics import main

    out = tmp_path / "m.json"
    assert main(["--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["e10"]["old"]["ref_notes_sent"] is False and d["e10"]["new"]["ref_notes_sent"] is True and d["e11"]["new"]["ref_notes_sent"] is True
    assert d["e06"]["old"]["ref_speech_in_sent_text"] == 0.0 and d["e06"]["new"]["ref_speech_in_sent_text"] == 1.0
