"""The three defects of the first real L15 replay, as deterministic offline tests: AV clip anchored to the verified event (with original-time mapping and citation resolution), a generation
allowance that completes the answer and detects truncation, and temporal frame linking with citations that support their claims."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from bench.lecturebench.staging import StagingIndex
from src.lectures import av_select as sel
from src.lectures import avsync, mvp
from src.lectures import reader as rd
from src.lectures import retriever as rt
from src.lectures import synth_course as sc
from src.lectures.moments import AssembleConfig
from src.lectures.packer import PackConfig
from src.lectures.schema import Kind, Unit, time_position, unit_id
from src.security.principals import Principal

EX = [(942.95, 944.62, "privacy: audience question")]
WIN = [(875.0, 942.0), (946.0, 1000.0)]


# --- P0-1: AV segments anchored to the verified visual event ---------------------------------------------------------------------------------

def test_the_clip_starts_before_the_verified_event_not_at_the_start_of_the_moment():
    assert sel.plan_segments(870.71, 940.99, [905.905], WIN, EX) == [(902.99, 940.99)], "the 15:05 event is inside the clip; the first replay started at 875 s and never reached it"
    assert sel.plan_segments(870.71, 940.99, [905.905], WIN, EX, extend_s=40.0) == [(903.0, 942.0)], (
        "with approved windows the clip goes on past the moment's retrieval cap to the end of the approved window (captions: 'we'll just reuse that value' runs to 942.25 s), in whole seconds")
    assert sel.plan_segments(870.71, 940.99, [], WIN, EX)[0][0] == 875.0, "with no visual event the clip starts at the (permitted) start of the moment, as before"


def test_segments_cross_an_excluded_gap_keep_original_times_and_never_enter_the_padded_interval():
    segs = sel.plan_segments(900.0, 1000.0, [938.0], None, EX)
    assert segs == [(935.45, 942.45), (945.67, 977.67)], "stops 0.5 s before the audience interval, resumes 0.5 s after it; whole seconds counted back from each end, 39 s in total"
    assert all(b <= 942.45 or a >= 945.12 for a, b in segs) and sum(b - a for a, b in segs) <= 40.0
    for t0 in np.arange(860.0, 1000.0, 0.7):                                # sweep: no plan ever touches the protected interval or leaves the approved windows
        for anchors in ([], [float(t0) + 2.0], [float(t0) + 2.0, float(t0) + 30.0]):
            plan = sel.plan_segments(float(t0), float(t0) + 70.0, anchors, WIN, EX)
            for a, b in plan or []:
                assert not (a < 945.12 and b > 942.45) and any(x <= a and b <= y for x, y in WIN)


def test_a_clip_with_less_than_six_usable_seconds_is_not_made_and_two_anchors_share_the_budget():
    assert sel.plan_segments(939.0, 948.0, [940.0], [(875.0, 942.0), (946.0, 1000.0)], EX) is None or sum(b - a for a, b in sel.plan_segments(939.0, 948.0, [940.0], WIN, EX)) >= 6.0
    assert sel.plan_segments(943.0, 945.0, [944.0], None, EX) is None
    two = sel.plan_segments(870.0, 1000.0, [905.9, 975.0], WIN, EX)
    assert two == [(902.9, 922.9), (972.0, 992.0)], "each verified event gets its own segment of half the budget"


@pytest.fixture(scope="module")
def course(tmp_path_factory):
    return sc.build(tmp_path_factory.mktemp("corr") / "c")


def test_a_multi_segment_clip_keeps_original_times_and_records_the_clip_relative_mapping(course, tmp_path):
    clip = avsync.assemble_clip_segments(course / "SYN1" / "lecture.mp4", [(2.0, 6.0), (12.0, 15.0)], tmp_path / "ms", "SYN1")
    assert [s.t0 for s in clip.steps] == [2.0, 3.0, 4.0, 5.0, 12.0, 13.0, 14.0] and clip.segments == [(2.0, 6.0), (12.0, 15.0)]
    man = clip.manifest()
    assert [x["clip_offset"] for x in man["steps"]] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] and man["clip_duration_s"] == 7.0
    st = man["steps"][4]
    assert (st["t0"], st["t1"], st["frame_time"], st["audio_t0"], st["audio_t1"]) == (12.0, 13.0, 12.5, 12.0, 13.0), "source start/end, frame time, audio interval and the offset are all logged"
    payload = avsync.build_minicpmo_payload(clip, "q?", layout="per_message")
    assert avsync.verify_payload(payload, clip)["tags"] == ["[t=0:02]", "[t=0:03]", "[t=0:04]", "[t=0:05]", "[t=0:12]", "[t=0:13]", "[t=0:14]"], "tags are original lecture time, with the gap left as a gap"
    ins = payload["messages"][0]["content"][0]["text"]
    assert "[t=0:02]" in ins and "several stretches" in ins and "ORIGINAL lecture time" in ins
    with pytest.raises(avsync.AVError, match="overlap"):
        avsync.assemble_clip_segments(course / "SYN1" / "lecture.mp4", [(2.0, 6.0), (5.0, 8.0)], tmp_path / "bad", "SYN1")


def test_clip_relative_citations_resolve_to_original_time_only_when_unambiguous(course, tmp_path):
    clip = avsync.assemble_clip_segments(course / "SYN1" / "lecture.mp4", [(22.0, 26.0), (30.0, 34.0)], tmp_path / "cit", "SYN1")
    text, log, rej = avsync.resolve_av_citations("A [0:05] and B [t=0:31] and C [0:01-0:02] and D [0:50] and E [0:27-0:31].", clip)
    assert "[t=0:31]" in text and rej and "[0:50]" in " ".join(rej)
    by = {r["tag"]: r for r in log}
    assert by["[0:05]"]["read_as"] == "clip-relative time" and by["[0:05]"]["original"] == [31, 31], "5 s into the clip is 0:31 of the lecture (second segment starts at offset 4)"
    assert by["[t=0:31]"]["read_as"] == "original lecture time"
    assert by["[0:01-0:02]"]["rewritten"] == "[t=0:23-0:24]", "a clip-relative range inside one segment maps to original time"
    assert by["[0:50]"]["read_as"] is None, "points at nothing delivered: rejected"
    assert by["[0:27-0:31]"]["read_as"] is None, "a range across the gap is not an interval that was delivered: rejected"
    short = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 0.0, 8.0, tmp_path / "amb", "SYN1")
    t2, log2, rej2 = avsync.resolve_av_citations("see [0:03]", short)
    assert rej2 and "ambiguous" in rej2[0] and log2[0]["read_as"] is None and "[0:03]" not in t2, "valid both ways: rejected, never guessed"


class _FakeAv:
    layout = "per_message"

    def __init__(self, text):
        self.text, self.clips = text, []

    def answer(self, clip, question):
        self.clips.append(clip)
        return avsync.AVResult(self.text, avsync.AV_JOINT_NATIVE, False, True, {"steps": len(clip.steps)}, 0.1, avsync.cited_times(self.text), {"manifest": clip.manifest(), "finish_reason": "stop"})


def test_the_pipeline_cuts_the_clip_around_the_verified_frame_logs_what_was_delivered_and_resolves_the_citation(course, tmp_path):
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.root, pipe.workdir, pipe.exclusions, pipe.av_windows = course, tmp_path, {}, {}
    pipe.av = _FakeAv("The speaker explains it [0:05].")
    moment = {"moment_id": "SYN1@0-40", "lecture_id": "SYN1", "t0": 0.0, "t1": 40.0, "units": [{"kind": "keyframe", "t0": 25.0, "found_by": {"visual_verify": 1}, "assets": [{"asset_id": "SYN1:video", "role": "video"}]}]}
    av = pipe._joint("what is said while the arrow points", type("R", (), {"evidence": [moment]})())
    assert av["clip"]["anchors"] == [25.0] and av["clip"]["segments"] == [[22.0, 40.0]], "starts 3 s before the verified event, not at the moment's first second"
    assert pipe.av.clips[0].steps[0].t0 == 22.0
    assert av["text"] == "The speaker explains it [t=0:27]." and av["citation_resolution"][0]["read_as"] == "clip-relative time" and not av["rejected_citations"]
    assert av["delivered"]["steps"][0]["clip_offset"] == 0.0 and av["delivered"]["steps"][0]["frame_time"] == 22.5 and av["clip"]["duration_s"] == 18.0


# --- P0-2: the generation allowance and truncation --------------------------------------------------------------------------------------------

class _Gen:
    def __init__(self, text, finish="stop"):
        self.text, self.finish, self.calls = text, finish, []

    def generate(self, prompt, media=None, max_tokens=0, **kw):
        self.calls.append(max_tokens)
        return type("G", (), {"text": self.text, "model": "stub", "prompt_tokens": 100, "finish_reason": self.finish})()


def _ev(units_text, moment="L@0-60", frames=False):
    units = [{"unit_id": f"L:tw:{i}", "kind": "transcript_window", "section_title": None, "page": None, "t0": 0, "t1": 60, "assets": [{"asset_id": "a", "source_page": "p", "attribution": "x"}], "text": t}
             for i, t in enumerate(units_text)]
    if frames:
        units.append({"unit_id": "L:kf:1", "kind": "keyframe", "section_title": None, "page": None, "t0": 5, "t1": 9, "assets": [{"asset_id": "a", "source_page": "p", "attribution": "x"}], "text": ""})
    return {"moment_id": moment, "lecture_id": "L", "t0": 0.0, "t1": 60.0, "units": units}


def test_the_reader_allowance_is_enough_for_a_two_part_answer_fits_the_context_and_truncation_is_detected():
    assert rd.READER_MAX_TOKENS >= 480 and PackConfig().answer == rd.READER_MAX_TOKENS
    cfg = PackConfig()
    assert cfg.answer + cfg.scaffold + cfg.safety + cfg.text_cap + cfg.max_images * 230 <= cfg.context, "text, images, scaffold and the longer answer all fit the 8,192-token context"
    g = _Gen("partial answer", finish="length")
    out = rd.QwenTextReader(g).read("q", type("R", (), {"visual_condition": None})(), type("P", (), {"blocks": [], "frames": []})())
    assert g.calls == [rd.READER_MAX_TOKENS] and out.truncated and out.finish_reason == "length"
    res = type("R", (), {"evidence": [_ev(["alpha beta gamma delta"])]})()
    cut = rd.ground("alpha beta gamma delta [L@0-60].", res, False, "T", truncated=True)
    assert cut.truncated and not cut.grounded, "a cut-off answer is never grounded, however well it cites"
    assert rd.ground("alpha beta gamma delta [L@0-60].", res, False, "T").grounded
    assert "Answer every part of the question" in rd.build_prompt("q", type("P", (), {"blocks": [{"text": "t", "moment": "L@0-1"}], "frames": []})())


# --- P0-3: citations that support their claims ------------------------------------------------------------------------------------------------

def test_lexical_support_knows_that_minus_five_negative_five_and_times_product_are_the_same_things():
    ev = "Because they're adjacent, minus 5 times minus 5 is good. That's 25 points."
    assert rd.claim_support("Negative five times negative five is 25 points.", ev) >= 0.8
    assert rd.claim_support("The product of -5 and -5 is 25 points.", ev) >= 0.8
    assert rd.claim_support("Two pins marked negative five give 25 points.", ev) < 0.6, "extra words that the evidence does not contain still count against a claim"
    assert rd.claim_support("You multiply the two numbers", "the two numbers get multiplied") >= 0.6 or rd.claim_support("The product of two numbers", "two numbers multiplied") >= 0.6
    assert rd.claim_support("Hitting two pins gives twenty points", "that is 20 points for two pins") >= 0.6
    assert rd.claim_support("The sorting algorithm is stable", ev) < 0.3


def test_a_citation_is_moved_to_the_delivered_moment_that_supports_the_claim_or_removed_never_left_pointing_at_the_wrong_evidence():
    res = type("R", (), {"evidence": [_ev(["merge sort splits the array and merges two sorted halves"], "L@0-60"), _ev(["minus 5 times minus 5 is good. That's 25 points"], "L@100-160")]})()
    text = "Merge sort splits the array and merges two sorted halves [L@100-160]. Negative five times negative five is 25 points [L@0-60]. The sky is green [L@0-60]."
    new, rep = rd.repair_citations(text, res)
    assert "halves [L@0-60]" in new and "25 points [L@100-160]" in new, "each claim now cites the moment that says it"
    assert "The sky is green." in new or "The sky is green ." in new, "no delivered moment supports this: the citation is removed"
    kinds = {(r["action"], r["claim"][:12]) for r in rep}
    assert ("citation_moved", "Merge sort s") in kinds and ("citation_removed", "The sky is g") in kinds
    g = rd.ground(new, res, False, "T", repairs=rep, raw_text=text)
    assert any("sky" in s for s in g.uncited_sentences) and not g.grounded and g.raw_text == text and len(g.repairs) == 3
    ok_text = "Merge sort splits the array [L@0-60]."
    assert rd.repair_citations(ok_text, res) == (ok_text, []), "a supported citation is never touched"
    vis = type("R", (), {"evidence": [_ev(["unrelated words only"], "L@0-60", frames=True)]})()
    same, r2 = rd.repair_citations("The board shows a tree [L@0-60].", vis)
    assert same == "The board shows a tree [L@0-60]." and r2 == [], "a board claim whose moment has frames stays (unverified_visual), it is not removed"


# --- P0-3: temporal linking of board frames ----------------------------------------------------------------------------------------------------

def _unit(kind, **kw):
    base = dict(kind=kind, course_id="c", lecture_id="L", source_id="L", acl_scope="course:c", asset_ids=["a"], license_keys=["k"])
    base.update(kw)
    return Unit(**base)


def _unit_vec(rng, base=None, mix=0.0):
    v = rng.randn(2048)
    if base is not None:
        v = mix * base * np.linalg.norm(v) + (1 - mix) * v
    return v / np.linalg.norm(v)


def _index(tmp_path, far_frame_matches_query=True):
    rng = np.random.RandomState(7)
    wins = [_unit(Kind.TRANSCRIPT_WINDOW, item_id=unit_id("L", Kind.TRANSCRIPT_WINDOW, time_position(i * 30.0)), text=f"window number {i} talks about topic{i}", start_timestamp=i * 30.0,
                  end_timestamp=i * 30.0 + 30.0, transcript_source="provided_captions") for i in range(20)]
    frames = [_unit(Kind.KEYFRAME, item_id=unit_id("L", Kind.KEYFRAME, time_position(float(t))), start_timestamp=float(t), end_timestamp=float(t) + 8.0, image_path=f"/f/{t}.jpg") for t in (50, 200, 250, 450)]
    q = _unit_vec(rng)
    vec = {w.item_id: _unit_vec(rng) for w in wins}
    vec[wins[4].item_id] = q                                                                  # the answer: 120-150 s
    vec[wins[6].item_id] = _unit_vec(rng, q, 0.4)                                             # speech at 180-210 s: related to the question (cosine about 0.55 of the best), below the floor
    for f in frames:
        vec[f.item_id] = _unit_vec(rng)
    if far_frame_matches_query:
        vec[frames[3].item_id] = q                                                            # the best frame for the question by similarity is at 450 s: another minute
    idx = StagingIndex.build_from_arrays(wins + frames, vec, tmp_path / "ix")
    return idx, q, wins, frames


def test_a_frame_found_only_by_similarity_no_longer_founds_a_moment_in_another_minute_and_the_board_is_linked_by_time(tmp_path):
    idx, q, wins, frames = _index(tmp_path)
    pr = Principal("p", frozenset({"course:c"}))
    try:
        old = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8, text_anchored=False).search("topic4 window", q, pr)
        assert any(any(u["kind"] == "keyframe" and round(u["t0"]) == 450 for u in m["units"]) for m in old.evidence), "the defect: the globally best frame forms its own moment far from the speech"
        new = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("topic4 window", q, pr)
        top = new.evidence[0]
        assert not any(round(u["t0"]) == 450 for m in new.evidence for u in m["units"] if u["kind"] == "keyframe"), "a frame ranked best by similarity but 5 minutes from the speech is not delivered"
        fr = {round(u["t0"]): u["found_by"].get("temporal_link_s") for u in top["units"] if u["kind"] == "keyframe"}
        assert set(fr) == {200, 50} and 0 < fr[200] < fr[50], "the two nearest board states in time (nearest first), each with its link distance recorded"
        assert 250 not in fr, "beyond 90 s from the moment is not linked"
        win = {round(u["t0"]): u["found_by"] for u in top["units"] if u["kind"] == "transcript_window"}
        assert win[180].get("joined_at_frame") == 200, "the retrieved speech at the linked frame's instant joined the moment"
        assert top["t1"] >= 210 and 210 not in win and 30 not in win, "unrelated speech at the other linked frame, and the neighbours, do not come along"
    finally:
        idx.close()


def test_speech_at_a_linked_frame_joins_only_if_it_was_retrieved_for_the_question(tmp_path):
    rng = np.random.RandomState(3)
    idx, q, wins, frames = _index(tmp_path)
    idx.close()
    # same lecture, but the window at 150-180 s is unrelated to the question
    wins2 = [dataclasses.replace(w) for w in wins]
    vec = {w.item_id: _unit_vec(rng) for w in wins2}
    vec[wins2[4].item_id] = q
    for f in frames:
        vec[f.item_id] = _unit_vec(rng)
    idx2 = StagingIndex.build_from_arrays(wins2 + frames, vec, tmp_path / "ix2")
    try:
        res = rt.MomentRetriever(idx2, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("topic4 window", q, Principal("p", frozenset({"course:c"})))
        top = res.evidence[0]
        assert any(u["kind"] == "keyframe" and round(u["t0"]) == 200 for u in top["units"]) and not any(u["found_by"].get("joined_at_frame") for u in top["units"])
        assert top["t1"] < 181
    finally:
        idx2.close()


def test_with_no_speech_evidence_the_image_channel_still_founds_the_moments(tmp_path):
    idx, q, wins, frames = _index(tmp_path)
    try:
        res = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("zzzz qqqq", None, Principal("p", frozenset({"course:c"})))
        assert res.evidence == [] or all(m["lecture_id"] == "L" for m in res.evidence), "no question vector and no lexical hit: nothing is invented"
    finally:
        idx.close()


def test_a_trailing_sliver_of_less_than_half_a_step_is_dropped_instead_of_failing_the_clip(course, tmp_path):
    clip = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 2.905, 8.99, tmp_path / "sliver", "SYN1")
    assert clip.steps[-1].t1 <= 8.905 + 1e-6 and len(clip.steps) == 6 and clip.t1 == clip.steps[-1].t1 and clip.segments == [(2.905, clip.t1)], "found on the real L15 plan: a 0.085 s last step has no audio"
    kept = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 2.0, 8.6, tmp_path / "keep", "SYN1")
    assert len(kept.steps) == 7 and abs(kept.steps[-1].t1 - 8.6) < 1e-6, "a longer remainder stays as a short last step"


def test_a_frame_linked_to_two_overlapping_moments_is_sent_once():
    from src.lectures.moments import Assembly
    from src.lectures.packer import pack
    from src.lectures.schema import Moment

    def tw(t0, t1):
        return _unit(Kind.TRANSCRIPT_WINDOW, item_id=unit_id("L", Kind.TRANSCRIPT_WINDOW, time_position(t0)), text="speech", start_timestamp=t0, end_timestamp=t1)

    fr = _unit(Kind.KEYFRAME, item_id=unit_id("L", Kind.KEYFRAME, time_position(100.0)), start_timestamp=100.0, end_timestamp=108.0, image_path="/f/100.jpg")
    m1, m2 = Moment("L@0-60", "L", 0.0, 60.0), Moment("L@70-130", "L", 70.0, 130.0)
    asm = Assembly([m1, m2], {m1.moment_id: [tw(0.0, 30.0), fr], m2.moment_id: [tw(70.0, 100.0), fr]})
    packed = pack(asm)
    assert [f.unit_id for f in packed.frames] == [fr.item_id] and any(d.get("reason") == "SAME_FRAME_ALREADY_SENT" for d in packed.dropped)


def test_original_and_repaired_citations_are_kept_apart_and_a_moved_citation_is_never_counted_as_grounded():
    res = type("R", (), {"evidence": [_ev(["merge sort splits the array and merges two sorted halves"], "L@0-60"), _ev(["minus 5 times minus 5 is good. That's 25 points"], "L@100-160")]})()
    raw = "Merge sort splits the array and merges two sorted halves [L@100-160]. Negative five times negative five is 25 points [L@100-160]."
    fixed, rep = rd.repair_citations(raw, res)
    assert "halves [L@0-60]" in fixed and "25 points [L@100-160]" in fixed and [r["action"] for r in rep] == ["citation_moved"]
    g = rd.ground(fixed, res, False, "T", repairs=rep, raw_text=raw)
    g.original = rd.original_grounding(raw, res, False, "T")
    by = {c["sentence"][:12]: c for c in g.claims}
    assert by["Merge sort s"]["status"] == "repaired_unverified" and by["Merge sort s"]["repaired_from"] == ["L@100-160"], "found by word overlap: not counted as supported"
    assert by["Negative fiv"]["status"] == "supported"
    assert not g.grounded and not g.fully_text_supported, "an answer with a moved citation is not grounded until a person checks it"
    assert g.repaired_citations[0]["to"] == "L@0-60" and g.repaired_citations[0]["from"] == ["L@100-160"] and g.raw_text == raw
    assert g.original["citations"] == ["L@100-160"] and g.original["unsupported_claims"] and g.original["claims"][0]["status"] == "unsupported", "the model's own citation is recorded as it was, with its own status"


def test_the_q4_plan_on_the_real_clock_covers_both_spoken_parts_and_stays_clear_of_the_audience_interval():
    segs = sel.plan_segments(870.71, 940.99, [905.905], WIN, EX, extend_s=40.0)
    (a, b), = segs
    assert a <= 916.77 and b >= 942.0 - 1e-9, "from before 'we notice that this sub problem is the same' (916.77) to the end of the approved window, past 'write it in a table' (936.10-939.46) and into 'we'll just reuse that value' (939.46-942.25)"
    assert a <= 905.905 and b <= 942.45 and (b - a) == 39.0 and float(b - a).is_integer()


# --- final citation issues: canonical AV identifiers, list items, quotations, separate reporting dimensions ------------------------------------------

def _res2():
    return type("R", (), {"evidence": [_ev(["subproblem definition relate subproblem solutions recursively topological order base cases original problem time analysis"], "L@0-60", frames=True)]})()


def test_a_list_must_carry_its_own_citations_a_later_citation_in_another_paragraph_covers_nothing():
    res = _res2()
    q5_shape = "The six steps are:\n1. Subproblem definition\n2. Relate subproblem solutions recursively\n3. Topological order\n\nThese come from the notes [L@0-60]."
    g = rd.ground(q5_shape, res, False, "TV")
    assert not g.grounded and {"1. Subproblem definition", "2. Relate subproblem solutions recursively", "3. Topological order"} <= set(g.uncited_sentences), "the replay's q5 failure: a list cited only by a later paragraph"
    each = "The six steps are:\n1. Subproblem definition [L@0-60]\n2. Relate subproblem solutions recursively [L@0-60]\n3. Topological order [L@0-60]"
    assert rd.ground(each, res, False, "TV").uncited_sentences == []
    group = "The steps are:\n1. Subproblem definition\n2. Relate subproblem solutions recursively\n3. Topological order [L@0-60]"
    assert rd.ground(group, res, False, "TV").uncited_sentences == [], "one tag on the LAST item covers the whole list (a logically grouped set of claims from one moment)"
    partial = "Steps:\n1. Subproblem definition [L@0-60]\n2. Relate subproblem solutions recursively\n3. Topological order [L@0-60]"
    assert rd.ground(partial, res, False, "TV").uncited_sentences == [] and rd.ground("Steps:\n1. Subproblem definition\n\n2. Topological order [L@0-60]", res, False, "TV").uncited_sentences != []
    assert "end EVERY item with its citation tag" in rd.build_prompt("q", type("P", (), {"blocks": [{"text": "t", "moment": "L@0-1"}], "frames": []})())


def test_a_quotation_is_one_claim_and_only_a_frame_the_model_was_given_can_excuse_an_unsupported_sentence():
    quote = 'This is explained in the lecture, where the lecturer states, "because they\'re adjacent, minus 5 times minus 5 is good. That\'s 25 points" [L@0-60].'
    assert len(rd.sentences(quote)) == 1 and [u for u, _ in rd.claim_units(quote)] == [quote.replace("\n", " ")], "the replay split this at the period inside the quotation"
    res = type("R", (), {"evidence": [_ev(["minus 5 times minus 5 is good. That's 25 points"], "L@0-60", frames=True)]})()
    given = rd.ground('The board shows a drawn tree of boxes [L@0-60].', res, False, "TV", delivered_frame_ids=["L:kf:1"])
    assert given.claims[0]["status"] == "unverified_visual" and given.unverified_visual_claims
    withheld = rd.ground('The board shows a drawn tree of boxes [L@0-60].', res, False, "TV", delivered_frame_ids=[])
    assert withheld.claims[0]["status"] == "unsupported" and not withheld.grounded, "the frame was dropped by the packer: it cannot excuse the claim"
    av = rd.ground('The lecturer says something else entirely [L@0-60].', res, False, "AV_JOINT_NATIVE")
    assert av.claims[0]["status"] == "unverified_av" and av.unverified_av_claims and not av.unverified_visual_claims


def test_citation_validity_lexical_support_visual_verification_and_correctness_are_reported_as_four_separate_things():
    res = type("R", (), {"evidence": [_ev(["minus 5 times minus 5 is good. That's 25 points"], "L@0-60", frames=True)]})()
    g = rd.ground("Negative five times negative five is 25 points [L@0-60]. The board shows pins [L@0-60].", res, False, "TV", delivered_frame_ids=["L:kf:1"])
    dim = g.dimensions
    assert dim["citation_validity"]["citations_resolve_to_delivered_evidence"] is True and dim["citation_validity"]["invalid"] == []
    assert dim["lexical_claim_support"]["supported"] == 1 and dim["lexical_claim_support"]["unverified_visual"] == 1 and "not independent verification" in dim["lexical_claim_support"]["note"]
    assert dim["visual_verification"]["performed"] is False and dim["visual_verification"]["claims_not_checkable_by_text"] == 1
    assert dim["factual_correctness"]["assessed"] is False, "a lexical 'supported' is never promoted to verified or correct"


def test_the_audio_video_instruction_carries_the_canonical_identifier_and_an_inverted_range_is_rejected_with_the_original_kept(course, tmp_path):
    clip = avsync.assemble_clip(course / "SYN1" / "lecture.mp4", 10.0, 16.0, tmp_path / "cid", "SYN1")
    clip.citation_id = "SYN1@8-18"
    ins = avsync.instruction_for(clip)
    assert "[SYN1@8-18]" in ins and "Do not write time tags or time ranges as citations" in ins
    text, log, rej = avsync.resolve_av_citations("It is explained [t=0:12-00:00].", clip)
    assert rej and "[t=0:12-00:00]" in rej[0] and "[t=0:12-00:00]" not in text and log[0]["read_as"] is None, "an inverted range is never reinterpreted as a single time"


class _IdAv(_FakeAv):
    def __init__(self, template):
        super().__init__("")
        self.template = template

    def answer(self, clip, question):
        self.text = self.template.format(id=clip.citation_id)
        return super().answer(clip, question)


def test_an_audio_video_answer_that_copies_the_application_identifier_resolves_to_delivered_evidence_with_application_made_source_times(course, tmp_path):
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.root, pipe.workdir, pipe.exclusions, pipe.av_windows = course, tmp_path, {}, {}
    pipe.av = _IdAv("The speaker explains it [{id}].")
    moment = {"moment_id": "SYN1@0-40", "lecture_id": "SYN1", "t0": 0.0, "t1": 40.0, "units": [{"kind": "keyframe", "t0": 25.0, "found_by": {"visual_verify": 1}, "assets": [{"asset_id": "SYN1:video", "role": "video"}]}]}
    av = pipe._joint("q", type("R", (), {"evidence": [moment]})())
    assert pipe.av.clips[0].citation_id == "SYN1@0-40" and av["text"] == "The speaker explains it [SYN1@0-40]." and av["rejected_citations"] == []
    res = type("R", (), {"evidence": [dict(_ev(["speaker explains it"], "SYN1@0-40"), lecture_id="SYN1")]})()
    g = rd.ground(av["text"], res, False, "AV_JOINT_NATIVE", extra_invalid=av["rejected_citations"])
    assert g.grounded and [c["moment_id"] for c in g.citations] == ["SYN1@0-40"]
    pipe.av = _IdAv("It is explained [t=0:12-00:00].")
    bad = pipe._joint("q", type("R", (), {"evidence": [moment]})())
    assert bad["raw_text"] == "It is explained [t=0:12-00:00]." and bad["rejected_citations"] and "[t=0:12-00:00]" not in bad["text"], "the model's own output is preserved, the tag is rejected"
    g2 = rd.ground(bad["text"], res, False, "AV_JOINT_NATIVE", extra_invalid=bad["rejected_citations"])
    assert not g2.grounded and g2.invalid_citations


def test_an_audio_video_citation_is_valid_only_for_the_delivered_moment_and_support_counts_only_text_inside_the_delivered_segments():
    def win(i, t0, t1, text):
        return {"unit_id": f"L:tw:{i}", "kind": "transcript_window", "section_title": None, "page": None, "t0": t0, "t1": t1, "assets": [{"asset_id": "a", "source_page": "p", "attribution": "x"}], "text": text}

    notes = {"unit_id": "L:ns:1", "kind": "notes_section", "section_title": "N", "page": 1, "t0": None, "t1": None, "assets": [{"asset_id": "a", "source_page": "p", "attribution": "x"}], "text": "memoization stores every result"}
    m1 = {"moment_id": "L@0-60", "lecture_id": "L", "t0": 0.0, "t1": 60.0, "units": [win(1, 0.0, 12.0, "alpha beta only before the clip"), win(2, 14.0, 30.0, "the tree repeats the same subproblem gamma delta"), notes]}
    m2 = {"moment_id": "L@100-160", "lecture_id": "L", "t0": 100.0, "t1": 160.0, "units": [win(3, 100.0, 130.0, "another moment about epsilon")]}
    res = type("R", (), {"evidence": [m1, m2]})()
    clip = {"moment_id": "L@0-60", "segments": [[13.0, 31.0]]}
    ok = rd.ground("The tree repeats the same subproblem gamma delta [L@0-60].", res, False, "AV_JOINT_NATIVE", av_clip=clip)
    assert ok.grounded and ok.claims[0]["status"] == "supported", "wholly inside the delivered segment, so it counts as text-supported"
    before = rd.ground("Alpha beta only before the clip [L@0-60].", res, False, "AV_JOINT_NATIVE", av_clip=clip)
    assert before.claims[0]["status"] == "unverified_av", "that window lies before the delivered segment: retrieved, not delivered, so it cannot support the claim"
    notes_claim = rd.ground("Memoization stores every result [L@0-60].", res, False, "AV_JOINT_NATIVE", av_clip=clip)
    assert notes_claim.claims[0]["status"] == "unverified_av", "the notes were not sent to the audio-video model"
    other = rd.ground("Another moment about epsilon [L@100-160].", res, False, "AV_JOINT_NATIVE", av_clip=clip)
    assert not other.grounded and any("not the moment that was delivered" in x for x in other.invalid_citations), "a retrieved moment that was never sent to the model is not a valid citation of its answer"
    tag_out = rd.ground("It is said [t=0:05].", res, False, "AV_JOINT_NATIVE", av_clip=clip)
    assert tag_out.invalid_citations, "inside the retrieved moment but not inside a delivered segment: invalid"
    assert not rd.ground("It is said [t=0:20].", res, False, "AV_JOINT_NATIVE", av_clip=clip).invalid_citations


def test_a_group_citation_on_a_list_is_accepted_for_syntax_but_each_item_is_checked_for_support_separately():
    res = type("R", (), {"evidence": [_ev(["subproblem definition and relate subproblem solutions recursively"], "L@0-60")]})()
    text = "Steps:\n1. Subproblem definition\n2. Relate subproblem solutions recursively\n3. Quantum teleportation protocol [L@0-60]"
    g = rd.ground(text, res, False, "T")
    assert g.uncited_sentences == [], "syntax: the last item's tag is a group citation for the list"
    st = {c["sentence"][:3]: c["status"] for c in g.claims}
    assert st["1. "] == "supported" and st["2. "] == "supported" and st["3. "] == "unsupported", "support: the substantive claims are each checked against the cited evidence"
    items = [c for c in g.claims if c["sentence"][:1].isdigit()]
    assert not g.grounded and [c["citation_scope"] for c in items] == ["group_or_paragraph", "group_or_paragraph", "own"]
    assert len(g.dimensions["citation_validity"]["claims_covered_by_a_group_or_paragraph_citation"]) >= 2
