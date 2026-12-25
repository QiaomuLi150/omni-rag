"""M4.1: transcript-aware clip selection, the question-free observer prompt, observation diagnostics and ablation.  CPU only; the lecture backend's synthetic course gives a real moment, a real clip assembly and
a scripted endpoint that reports what its audio and pictures contain."""

import json
from pathlib import Path

import pytest

from bench.omni_multi_fakes import ScriptedMiniCPMo, build_stack
from src.omni import clip_select as cs
from src.omni.channels import LectureChannel
from src.omni.observer import LectureObserver, PROMPT_DESCRIBE, diagnose_observations, parse_observations

REAL = Path(__file__).resolve().parents[1] / "data" / "lectures" / "ocw_6006_s2020"


def cues(*rows):
    return [cs.Cue(a, b, t) for a, b, t in rows]


C = cues((100, 104, "welcome everyone to the lecture"), (104, 108, "today we study caching in a web server"), (108, 112, "a cache stores recent results so repeated requests are fast"),
         (112, 116, "the eviction policy removes the least recently used entry"), (116, 120, "now a different topic entirely about graphs"), (120, 124, "graphs have vertices and edges"),
         (124, 128, "we draw a graph on the board"), (128, 132, "end of the first part"))
MOM = {"moment_id": "L@100-132", "lecture_id": "L", "t0": 100.0, "t1": 132.0}


def test_the_clip_is_cut_around_the_caption_window_that_matches_the_question_not_at_the_moment_start():
    p = cs.plan_clip("What eviction policy does the cache use?", MOM, C, None, [], legacy_clip=(100, 136))
    a = p.anchor
    assert p.ok and 108 <= a["t0"] <= 112 and "evict" in " ".join(a["matched_terms"]) and "cache" in " ".join(a["matched_terms"])
    (c0, c1), = p.segments
    assert c0 <= a["t0"] and c1 >= a["t1"] and c1 - c0 <= 36 and p.legacy_clip == [100, 136] and p.anchor_fraction_in_clip == 1.0
    assert "anchored on the captions" in p.reason and p.moment["moment_id"] == "L@100-132"


def test_the_clip_stays_inside_approved_windows_and_outside_exclusions_and_refuses_when_the_anchor_is_not_authorised():
    q = "What eviction policy does the cache use?"
    p = cs.plan_clip(q, MOM, C, [[90, 118]], [], lecture_end=140)
    assert p.ok and p.segments[0][1] <= 118 and "approved window or reviewed exclusion" in p.clipped_by
    p2 = cs.plan_clip(q, MOM, C, [[90, 118]], [(113.0, 114.0, "audience")], lecture_end=140)
    assert not any(a < 114.5 and b > 112.5 for a, b in p2.segments), "no second of the clip lies within the margin of an excluded interval"
    nope = cs.plan_clip(q, MOM, C, [[120, 132]], [], lecture_end=140)
    assert not nope.ok and "outside the approved media" in nope.reason and nope.anchor and not nope.no_anchor
    barely = cs.plan_clip(q, MOM, C, [[110, 113]], [], lecture_end=140)
    assert not barely.ok and "approved media" in barely.reason


def test_no_matching_caption_is_reported_as_no_anchor_and_a_close_runner_up_joins_the_passage():
    assert cs.plan_clip("Which colour is the arrow?", MOM, C, None, []).no_anchor
    assert cs.plan_clip("Which colour is the arrow?", MOM, [], None, []).no_anchor
    p = cs.plan_clip("How does the cache eviction policy handle repeated requests and recent results?", MOM, C, None, [], lecture_end=140)
    assert p.ok and p.segments[0][1] - p.segments[0][0] <= 36
    q = cs.plan_clip("graph", MOM, C, None, [], lecture_end=140, max_total_s=9.0)
    assert q.ok and q.segments[0][1] - q.segments[0][0] <= 9.0 + 1e-6 and q.segments[0][0] <= q.anchor["t0"] and q.segments[0][1] >= q.anchor["t1"] - 3


@pytest.mark.skipif(not (REAL / "ocw6006s20_l15" / "captions.vtt").exists(), reason="needs the local lecture data")
def test_on_the_real_lecture_the_new_clip_holds_the_answering_sentence_the_old_one_missed():
    """M4 smoke round 1: moment 870-941 s, old clip 875-915 s; the lecturer's answer ('write it in a table ... reuse') is at 932-964 s.  Round 3: moment 958-1001, old clip 958.6-998.6 s."""
    cu = cs.parse_vtt((REAL / "ocw6006s20_l15" / "captions.vtt").read_text())
    wins = json.loads((REAL / "approved_av_windows.json").read_text())["ocw6006s20_l15"]
    ex = [(942.95, 944.62, "audience question")]
    table = next(c for c in cu if "write it in a table" in c.text)
    q1 = "In the lecture's recursion tree for the Fibonacci numbers, what does the lecturer do about a sub-problem that appears twice, and for n = 40 how many recursive calls does the plain recursion make compared with the additions needed when the results are saved?"
    old = (875.0, 915.0)
    p = cs.plan_clip(q1, {"moment_id": "m", "lecture_id": "l", "t0": 870.7, "t1": 941.0}, cu, wins, ex, legacy_clip=old, lecture_end=3900)
    c0, c1 = p.segments[0]
    assert p.ok and not (old[0] <= table.t0 and table.t1 <= old[1]), "the old clip did not contain the sentence"
    assert c0 <= table.t0 and c1 >= table.t1 - 0.5, "the new clip contains the whole cue with the answering sentence"
    assert all(wins[0][0] <= a and b <= wins[0][1] for a, b in p.segments) and not any(a < 944.62 + 0.5 and b > 942.95 - 0.5 for a, b in p.segments)
    reuse = next(c for c in cu if "write it down and reuse it" in c.text)
    q3 = "In the lecture, how does the simple tweak make the Fibonacci algorithm efficient: what happens once the first of two identical sub-problems has been computed? And for n = 40, how many recursive calls does the plain recursion make compared with the additions needed with memoization?"
    p3 = cs.plan_clip(q3, {"moment_id": "m3", "lecture_id": "l", "t0": 958.58, "t1": 1000.06}, cu, wins, ex, legacy_clip=(958.58, 998.58), lecture_end=3900)
    assert p3.ok and p3.segments[0][0] <= reuse.t0 and p3.segments[0][1] >= reuse.t1, "both the sentence that restates the question and the one that answers it are in the clip"


# ------------------------------------------------------------------------------------------------- the observer on the synthetic course
def observe(h, runner, question, **kw):
    obs = LectureObserver(lambda: h.service, **kw)
    cand = runner.channels["lecture"].search(question, {"channel": "lecture", "lectures": h.lecture_ids}, 3, 10.0, "r").candidates[0]
    return obs, cand, obs.observe(cand, question, 30.0)


def test_the_default_prompt_does_not_contain_the_question_and_observations_are_typed_with_diagnostics(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        q = "Why do the chains stay short in the hash table?"
        obs, cand, r = observe(h, runner, q)
        assert r.status == "ok" and r.prompt_mode == "describe" and r.plan["kind"] == "transcript_anchor" and r.plan["anchor"]["matched_terms"]
        tail = h.transport.captured[-1]["prompt_tail"]
        assert tail.startswith("Question: Describe this excerpt") and "chains" not in tail and "hash" not in tail.lower() and PROMPT_DESCRIBE[:40] in tail
        kinds = {o["kind"]: o for o in r.observations}
        assert set(kinds) == {"seen", "heard"} and kinds["seen"]["caption_check"] == "not_applicable"
        assert kinds["heard"]["caption_check"] == "consistent" and kinds["heard"]["caption_overlap"] >= 0.5, "the spoken line matches the captions of the same seconds"
        assert kinds["heard"]["echo_suspect"] is False and 0 <= kinds["heard"]["question_overlap"] < 0.5
        assert r.plan["actual_clip"][0] >= r.plan["moment"]["t0"] - 31 and r.plan["legacy_clip"], "before/after clip is recorded"
        _, _, old = observe(h, runner, q, prompt_mode="question", clip_mode="moment_start")
        assert old.prompt_mode == "question" and old.plan["mode"] == "moment_start" and "chains" in h.transport.captured[-1]["prompt_tail"], "the M4 behaviour stays reachable for comparisons"
    finally:
        h.close()


def test_an_observation_that_restates_the_question_and_is_not_in_the_captions_is_flagged_as_an_echo():
    o = parse_observations("- Heard: the simple tweak makes the algorithm efficient by reusing solutions [t=0:10]\n- Heard: the cat sat on the mat [t=0:12]\n- Seen: nothing\n- Heard: nothing", 0, 30)
    assert [x["kind"] for x in o] == ["heard", "heard"]
    d = diagnose_observations(o, "we write it down and reuse it, magically this is efficient", "How does the simple tweak make the algorithm efficient?")
    assert d[0]["question_overlap"] >= 0.5 and d[0]["caption_check"] == "weak" and d[0]["echo_suspect"] is True
    assert d[1]["echo_suspect"] is False and d[1]["caption_check"] == "weak"
    assert diagnose_observations(parse_observations("- Heard: caching removes repeated work [t=0:05]", 0, 30), "", "q")[0]["caption_check"] == "no_captions"


def test_audio_and_video_ablation_remove_exactly_one_modality_from_what_the_endpoint_receives(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        q = "Why do the chains stay short in the hash table?"
        _, _, full = observe(h, runner, q)
        s0 = h.transport.captured[-1]
        _, _, no_audio = observe(h, runner, q, ablate="audio")
        s1 = h.transport.captured[-1]
        _, _, no_video = observe(h, runner, q, ablate="video")
        s2 = h.transport.captured[-1]
        assert max(s0["audio_rms"]) > 100 and max(s0["picture_std"]) > 10
        assert max(s1["audio_rms"]) == 0.0 and max(s1["picture_std"]) > 10 and no_audio.ablation == "audio"
        assert max(s2["picture_std"]) < 1.0 and max(s2["audio_rms"]) > 100 and no_video.ablation == "video"
        with pytest.raises(ValueError):
            LectureObserver(lambda: h.service, ablate="text")
    finally:
        h.close()


def test_a_question_whose_words_are_not_in_the_captions_falls_back_to_the_moments_own_clip_and_says_so(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        _, _, r = observe(h, runner, "How many slots does the hash table drawn on the board have?")
        assert r.status == "ok" and r.plan["kind"] == "moment_start_fallback" and "fell back to the moment's own clip" in r.plan["reason"]
    finally:
        h.close()


def test_an_unauthorised_anchor_blocks_the_observer_before_anything_is_sent(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        h.service.av_windows = {"SYN1": [(0.0, 8.0)]}                # the hash segment (10-20 s) is not approved
        n = len(h.transport.requests)
        _, cand, r = observe(h, runner, "Why do the chains stay short in the hash table?")
        assert r.status == "blocked" and r.error["code"] == "NO_AUTHORISED_CLIP" and len(h.transport.requests) == n
    finally:
        h.close()


def test_a_tag_the_frozen_resolver_rejects_as_ambiguous_is_kept_when_the_clip_starts_at_zero():
    """M4.1 real smoke: for a clip cut from second 0 the lecture time and the clip time of '[t=0:05]' are the same second, yet the resolver drops the tag and every observation lost its time."""
    raw = "- Heard: caching removes repeated work [t=00:05]\n- Seen: arrow moves from C to A [t=00:05]"
    resolved = "- Heard: caching removes repeated work\n- Seen: arrow moves from C to A"
    plain = parse_observations(resolved, 0.0, 15.0)
    assert [o["link"] for o in plain] == ["clip", "clip"]
    fixed = parse_observations(resolved, 0.0, 15.0, raw_text=raw)
    assert [(o["link"], o["t0"]) for o in fixed] == [("time_tag", 5), ("time_tag", 5)]
    far = parse_observations(resolved, 700.0, 715.0, raw_text=raw)
    assert [o["link"] for o in far] == ["clip", "clip"], "a clip that starts later: a raw tag stays unresolved when the resolver could not place it"
