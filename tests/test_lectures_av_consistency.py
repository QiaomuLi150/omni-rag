"""A native audio-video clip must contain the event that justified selecting it, and a citation may name only evidence the model was actually given.

The M3 case of the L15 HTTP run (docs/sdd/L15_E2E_M3_F1_AUDIT.md): the verified frame was at 852.852 s, the approved windows opened at 875 s, ``plan_segments`` moved the clip to 875.167-909.167 s and
the answer was reported as fully cited audio-video evidence although the clip held none of the event.  The first test reproduces those recorded numbers as DATA; nothing below is in production code.
"""

import pytest

from src.lectures import av_select as sel
from src.lectures import mvp
from src.lectures import reader as rd

WINDOWS_L15 = [(875.0, 942.0), (946.0, 1000.0)]
AUDIENCE = [(942.95, 944.62, "audience")]


def _plan(t0, t1, anchors, windows, exclusions=()):
    return sel.plan_segments(t0, t1, anchors, windows, list(exclusions), 0.5, lead_s=3.0, max_total_s=40.0, min_total_s=6.0, extend_s=40.0 if windows else 0.0)


def test_the_recorded_m3_clip_is_reproduced_and_rejected_as_not_containing_its_event():
    segs = _plan(828.0, 869.167, [852.852], WINDOWS_L15, AUDIENCE)
    assert segs == [(875.167, 909.167)], "the plan the live run delivered"
    chk = sel.clip_consistency(828.0, 869.167, [852.852], segs)
    assert not chk["ok"] and chk["uncovered_anchors"] == [852.852] and chk["moment_overlap_s"] == 0.0
    assert "852.9" in chk["reason"] and "not sent as native audio-video" in chk["reason"]


def test_a_clip_that_holds_its_verified_event_inside_an_approved_window_is_consistent():
    segs = _plan(880.0, 960.0, [905.905], WINDOWS_L15, AUDIENCE)
    chk = sel.clip_consistency(880.0, 960.0, [905.905], segs)
    assert chk["ok"] and chk["uncovered_anchors"] == [] and chk["moment_overlap_s"] > 0 and chk["reason"] is None
    assert 905.905 - 4.0 <= segs[0][0] <= 905.905 and segs[0][1] >= 905.905, "the clip starts a few seconds before the event (whole seconds back from its end) and runs through it"


@pytest.mark.parametrize("anchor,moment,windows,ok", [
    (100.0, (90.0, 130.0), [(150.0, 200.0)], False),            # the event lies before the only approved stretch
    (160.0, (150.0, 190.0), [(150.0, 200.0)], True),
    (210.0, (190.0, 230.0), [(150.0, 200.0)], False),           # after it: the planner falls back to the nearest stretch BEFORE the event
    (60.0, (40.0, 80.0), None, True),                           # no approved windows: nothing moves the clip
])
def test_consistency_is_a_function_of_times_only(anchor, moment, windows, ok):
    segs = _plan(moment[0], moment[1], [anchor], windows)
    assert sel.clip_consistency(moment[0], moment[1], [anchor], segs)["ok"] is ok


def test_without_a_verified_event_the_clip_must_still_overlap_the_cited_moment():
    far = _plan(100.0, 130.0, [], [(150.0, 200.0)])             # window entirely after the moment
    assert far and not sel.clip_consistency(100.0, 130.0, [], far)["ok"]
    near = _plan(140.0, 170.0, [], [(150.0, 200.0)])
    assert sel.clip_consistency(140.0, 170.0, [], near)["ok"]


def test_every_anchor_must_be_covered_not_just_one():
    chk = sel.clip_consistency(0.0, 100.0, [10.0, 90.0], [(5.0, 30.0)])
    assert not chk["ok"] and chk["uncovered_anchors"] == [90.0]


class _Av:
    def __init__(self):
        self.asked, self.layout, self.transport = 0, "per_message", None

    def answer(self, clip, question):
        from src.lectures import avsync

        self.asked += 1
        text = f"The speaker explained it [t={avsync.clock(clip.steps[1].t0)}]."
        req = {"steps": len(clip.steps), "images": len(clip.steps), "audio_parts": len(clip.steps), "tags": []}
        return avsync.AVResult(text, "AV_JOINT_NATIVE", False, True, req, 0.1, avsync.cited_times(text))


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    pipe, embed, idx = mvp.build_synthetic_omni(tmp_path_factory.mktemp("mvp_consistency"))
    yield pipe, embed
    idx.close()


def test_the_pipeline_never_sends_a_clip_that_misses_its_verified_event_and_says_so(synthetic):
    pipe, embed = synthetic

    class Pix:
        def verify(self, frames, condition):
            return [len(frames) - 1] if frames else []

    pipe.policy, pipe.verifier = "provisional", Pix()
    q = "What did the speaker say while the arrow pointed at the second box?"
    try:
        av = _Av()
        pipe.av = av
        ok = pipe.ask(q, None)                                                     # no approved windows: the clip holds the event
        clip = ok.av["clip"]
        anchor = clip["anchors"][0]
        lec = clip["moment_id"].split("@")[0]
        assert av.asked == 1 and clip["consistency"]["ok"] and any(a <= anchor <= b for a, b in clip["segments"])
        pipe.av_windows = {lec: [(anchor + 8.0, anchor + 40.0)]}                   # the only approved stretch opens after the event
        before = av.asked
        moved = pipe.ask(q, None)
        pol = moved.reader["policy"]
        assert av.asked == before and moved.av is None, "nothing was sent to the audio-video model"
        assert pol["chosen"] == "qwen_text_frames" and any("TF_FALLBACK" in d for d in pol["degraded"]), "an explicit permitted fallback, not a silent shift"
        assert any("verified visual event" in f and "not sent as native audio-video" in f for f in pol["failures"])
        assert "original audio" in pol["missing_modalities"] and "original audio (waveform)" not in pol["delivered_modalities"]
        pipe.av_windows = {lec: [(anchor - 2.0, anchor + 30.0)]}                   # the approved stretch contains the event
        valid = pipe.ask(q, None)
        assert av.asked == before + 1 and valid.av["clip"]["consistency"]["ok"] and valid.reader["policy"]["chosen"] == "native_av"
    finally:
        pipe.policy, pipe.verifier, pipe.av, pipe.av_windows = "both", None, None, {}


def test_a_moment_the_reader_was_not_shown_cannot_be_cited(synthetic):
    pipe, embed = synthetic
    q = "how many slots does the hash table drawn on the board have, and why do the chains stay short?"
    res = pipe.retriever.search(q, embed(q), pipe.principal, None)
    mid = res.evidence[0]["moment_id"]
    text = f"The table has five slots. [{mid}]"
    shown = rd.ground(text, res, False, "TV", delivered_moment_ids={mid})
    assert [c["moment_id"] for c in shown.citations] == [mid] and not shown.invalid_citations
    hidden = rd.ground(text, res, False, "TV", delivered_moment_ids=set())
    assert hidden.citations == [] and hidden.invalid_citations == [f"{mid} (retrieved but not delivered to the reader)"], "one entry, saying why"
    repaired, changes = rd.repair_citations(text, res, only=set())
    assert changes == [] and repaired == text, "a citation is never moved onto a moment the reader did not see"


def test_one_delivery_step_of_slack_is_allowed_but_not_more():
    assert sel.clip_consistency(0.0, 100.0, [10.0], [(10.9, 40.0)])["ok"], "the event shows in the first one-second step"
    assert not sel.clip_consistency(0.0, 100.0, [10.0], [(11.5, 40.0)])["ok"]
