"""Which evidence reaches the reader, what is sent with it, and which times can be cited.

The unit tests inject reranker results directly.  The end-to-end tests run real
ingestion and the real controller over the fakes of ``tests/av_offline_world.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agent.schemas import SearchEvidence
from src.gateway.native_delivery import (
    NativeDelivery, arrange_spoken, as_delivered, plan_native_delivery,
)
from tests.av_offline_world import ALARM, HUM, VOICE, Recogniser, World, colour_of, cue, write_video, write_wav

DOCK = "The loading dock closes at six in the evening"
SPOKEN = {"evidence_kind": "speech_transcript"}


def window(name, score=None, modality="VIDEO_SEGMENT"):
    status = "NOT_RERANKABLE" if score is None else "APPLIED"
    return {"candidate_id": name, "modality": modality, "rerank_score": score, "rerank_status": status}


def passage(name, score, status="APPLIED"):
    return {"candidate_id": name, "modality": "AUDIO", "metadata": dict(SPOKEN),
            "rerank_score": score, "rerank_status": status}


def head(candidates, limit=5):
    return [c["candidate_id"] for c in arrange_spoken(candidates, limit)[:limit]]


# -- evidence selection -------------------------------------------------------------------------

def test_the_recorded_short_event_scores_keep_the_event_segment():
    # Reranker order and scores of the failed live question (Phase B, short_event_qa).
    found = [window("event@0", 0.60), window("other@0", 0.59), window("event@24", 0.507),
             window("event@8", 0.583), window("event@16", 0.583), window("event@32", 0.583),
             passage("briefing#1", 0.172)]
    ranked = sorted(found, key=lambda c: -c["rerank_score"])

    assert "event@24" in head(ranked, 6) and "briefing#1" not in head(ranked, 6)
    assert arrange_spoken(ranked, 6)[-1]["candidate_id"] == "briefing#1"  # ranked last, not dropped


def recorded_mixed_question():
    """Reranker order and scores of the failed live question (2026-12-26, mixed_qa)."""
    scores = [0.4989, 0.4887, 0.4802, 0.4773, 0.4653, 0.4588, 0.4588, 0.4588, 0.4588]
    return ([window(f"v{i}", score) for i, score in enumerate(scores)]
            + [passage("briefing#1", 0.4531), window("v9", 0.3081), window("v10", 0.3025)])


def test_the_recorded_mixed_question_scores_keep_the_passage():
    chosen = head(recorded_mixed_question(), 5)

    assert chosen == ["v0", "v1", "v2", "v3", "briefing#1"]  # it takes the lowest ranked picture's place


@pytest.mark.parametrize("score, taken", [
    (0.257, False),  # highest score of a sentence unrelated to the question, in the saved live runs
    (0.361, False),  # highest score of "And", recognised in a file that holds only a hum
    (0.453, True),   # lowest score of a sentence that answers the question
])
def test_the_recorded_speech_scores_fall_on_the_right_side(score, taken):
    found = [window(f"v{i}", 0.3) for i in range(5)] + [passage("talk#1", score)]

    assert ("talk#1" in head(found, 5)) is taken


def test_picture_only_evidence_is_left_in_its_order():
    found = [window(f"v{i}", 0.9 - i / 10) for i in range(7)]
    assert arrange_spoken(found, 5) == found


def test_speech_only_evidence_is_ordered_relevant_first():
    found = [passage("a#1", 0.2), passage("b#1", 0.8), passage("c#1", 0.1)]
    assert head(found, 2) == ["b#1", "a#1"]


def test_competing_irrelevant_speech_takes_no_place_from_pictures():
    found = [window("v0", 0.6), passage("x#1", 0.3), passage("y#1", 0.34), window("v1", 0.55), window("v2", 0.51)]
    assert head(found, 3) == ["v0", "v1", "v2"]


def test_competing_irrelevant_pictures_do_not_crowd_out_a_relevant_passage():
    found = [window(f"v{i}", 0.58) for i in range(5)] + [passage("talk#1", 0.7)]
    chosen = head(found, 5)
    assert "talk#1" in chosen and chosen[0] == "v0" and len(chosen) == 5


def test_mixed_evidence_keeps_both_kinds():
    found = [window("v0", 0.9), window("v1", 0.8), passage("talk#1", 0.75), window("v2", 0.7), passage("talk#2", 0.6),
             window("v3", 0.55)]
    assert head(found, 4) == ["v0", "v1", "talk#1", "talk#2"]


def test_at_most_two_passages_are_promoted():
    found = [window(f"v{i}", 0.6) for i in range(5)] + [passage(f"t#{i}", 0.9) for i in range(4)]
    assert sum(name.startswith("t#") for name in head(found, 5)) == 2


def test_a_passage_that_was_not_judged_keeps_its_first_stage_place():
    found = [window("v0"), passage("t#1", None, "FALLBACK_FIRST_STAGE"), window("v1")]
    assert arrange_spoken(found, 2) == found


def test_a_relevant_passage_brings_a_sound_window_of_its_own_recording():
    found = [window("hum@0", modality="AUDIO"), window("alarm@0", modality="AUDIO"), passage("talk#1", 0.8),
             window("talk@0", modality="AUDIO")]
    assert "talk@0" in head(found, 3)


# -- what is sent with a passage ----------------------------------------------------------------

def evidence(identity, path, start, end, *, modality="AUDIO", text="", score=0.0, kind="audio", spoken=False):
    metadata = {f"{kind}_path": str(path), "rerank_status": "APPLIED" if spoken else "NOT_RERANKABLE",
                **(SPOKEN if spoken else {})}
    return SearchEvidence(evidence_id=identity, candidate_id=identity, source_id=path.stem, source_name=path.name,
                          modality=modality, text=text, start_timestamp=start, end_timestamp=end,
                          reranker_score=score, citation_token=f"[{identity}]", metadata=metadata)


@pytest.fixture
def two_recordings(tmp_path):
    hum, talk = tmp_path / "hum.wav", tmp_path / "talk.wav"
    hum.write_bytes(b"x")
    talk.write_bytes(b"x")
    return hum, talk


@pytest.mark.parametrize("score, sent", [(0.8, "talk.wav"), (0.3, "hum.wav")])
def test_the_recording_sent_is_the_one_the_relevant_passage_came_from(two_recordings, score, sent):
    hum, talk = two_recordings
    found = [evidence("hum@0", hum, 0, 6), evidence("talk@0", talk, 0, 6),
             evidence("talk#1", talk, 1, 4, text=DOCK, score=score, spoken=True)]

    delivery = plan_native_delivery(found, takes_video=False)

    assert delivery.path.endswith(sent)
    assert any(item.candidate_id == "talk#1" for item in delivery.evidence)


# -- which video is shown -----------------------------------------------------------------------

def scenes(tmp_path, score):
    """A video ranked first, and a lower ranked one in which a passage with ``score`` is spoken."""
    other, briefing = tmp_path / "shapes.mp4", tmp_path / "briefing.mp4"
    other.write_bytes(b"x")
    briefing.write_bytes(b"x")

    def item(identity, path, start, end, **more):
        return evidence(identity, path, start, end, modality="VIDEO_SEGMENT", kind="video", **more)

    return [item("av:s@0", other, 0, 16), item("av:b@0", briefing, 0, 10),
            item("av:b#speech", briefing, 5.9, 9.2, text=DOCK, score=score, spoken=True)]


@pytest.mark.parametrize("score, shown", [(0.449, "briefing.mp4"), (0.172, "shapes.mp4")])
def test_the_video_shown_is_the_one_a_relevant_passage_was_spoken_in(tmp_path, score, shown):
    delivery = plan_native_delivery(scenes(tmp_path, score), takes_video=True)

    assert delivery.path.endswith(shown)
    assert any(item.candidate_id == "av:b#speech" for item in delivery.evidence)


def test_the_excerpt_holds_the_time_of_the_passage(tmp_path):
    other, at_start, when_said = scenes(tmp_path, 0.449)
    late = evidence("av:b@24", tmp_path / "briefing.mp4", 24, 34, modality="VIDEO_SEGMENT", kind="video")

    delivery = plan_native_delivery([other, late, at_start, when_said], takes_video=True, max_intervals=1)

    assert delivery.excerpt[0].candidate_id == "av:b@0"  # ranked below 24-34 s, but it is when it was said


def test_a_passage_without_a_retrieved_picture_still_brings_its_own_video(tmp_path):
    other, _picture, said = scenes(tmp_path, 0.449)

    delivery = plan_native_delivery([other, said], takes_video=True)

    assert delivery.path.endswith("briefing.mp4")
    assert [(i.start_timestamp, i.end_timestamp) for i in delivery.excerpt] == [(5.9, 9.2)]


# -- the times that can be cited ----------------------------------------------------------------

def segments(tmp_path, *spans):
    video = tmp_path / "event.mp4"
    video.write_bytes(b"x")
    return [evidence(f"av:e@{start:08d}", video, start, end, modality="VIDEO_SEGMENT", kind="video", text=f"at {start}")
            for start, end in spans]


def delivered(items, intervals, duration, counts=()):
    native = NativeDelivery(evidence=items, media=[], media_ids=[i.candidate_id for i in items], kind="video",
                            path=items[0].metadata["video_path"])
    return as_delivered(native, intervals, duration, counts)


def test_a_whole_video_is_cited_once_as_the_whole_video(tmp_path):
    items = segments(tmp_path, (0, 10), (8, 18), (16, 26), (24, 34), (32, 40))

    result, replaced, new = delivered(items, [(0.0, 40.0)], 40.0, [16])

    (only,) = new
    assert (only.start_timestamp, only.end_timestamp) == (0.0, 40.0) and only.metadata["covers_whole_source"]
    assert only.metadata["localization"] == "DELIVERED_INTERVAL" and only.metadata["frames_in_interval"] == 16
    assert result.media_ids == [only.candidate_id] and len(replaced) == 5
    assert "[av:e@00000032]" not in {item.citation_token for item in result.evidence}  # 32-40 s cannot be cited


def test_separate_intervals_stay_separate_and_keep_their_own_text(tmp_path):
    items = segments(tmp_path, (0, 10), (24, 34))

    result, _replaced, new = delivered(items, [(0.0, 10.0), (24.0, 34.0)], 40.0, [8, 8])

    assert [(i.start_timestamp, i.end_timestamp, i.text) for i in new] == [(0, 10, "at 0"), (24, 34, "at 24")]
    assert new == result.evidence and not new[0].metadata["covers_whole_source"]
    assert [i.candidate_id for i in new] == [i.candidate_id for i in items]  # delivered as retrieved


def test_merged_segments_are_cited_by_the_span_that_holds_the_event(tmp_path):
    items = segments(tmp_path, (16, 26), (24, 34))

    _result, _replaced, new = delivered(items, [(16.0, 34.0)], 40.0)

    (only,) = new
    assert only.start_timestamp <= 29 and only.end_timestamp >= 32 and only.text == "at 16\nat 24"
    assert only.metadata["retrieved_segments"] == ["av:e@00000016", "av:e@00000024"]


# -- end to end ---------------------------------------------------------------------------------

@pytest.fixture
def world(tmp_path):
    built = World(tmp_path)
    yield built
    built.client.close()


def recordings(world, tmp_path):
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "briefing.wav", 6.0, VOICE)
    write_wav(source / "alarm.wav", 6.0, ALARM)
    write_wav(source / "hum.wav", 6.0, HUM)
    world.build("proto_audio_site", "audio", source, Recogniser({"briefing.wav": [cue(1.0, 4.0, DOCK)]}))


def events(world, tmp_path):
    source = tmp_path / "videos"
    source.mkdir()
    write_video(source / "event.mp4", [(29, "blue"), (3, "red"), (8, "green")])
    world.build("proto_video_site", "video", source)


def test_a_spoken_question_sends_the_recording_it_was_said_in(world, tmp_path, monkeypatch):
    recordings(world, tmp_path)

    response = world.controller(monkeypatch).execute(
        query="when does the loading dock close", corpus_scope="proto_audio_site")

    (call,) = world.reader.calls  # no additional reader call
    assert call["sound"] == 4  # the speaker's pitch, not the hum's or the alarm's
    delivery = response.metrics["media_delivery"]
    assert delivery["files"] == ["briefing.wav"]
    forms = {row["candidate_id"].split("#")[0].split("@")[0]: row["form"] for row in delivery["reader_inputs"]}
    assert sorted(row["form"] for row in delivery["reader_inputs"]) == ["NATIVE_AUDIO", "SPEECH_TEXT"]
    assert len(forms) == 1  # both come from the same recording


def test_a_sound_question_still_sends_the_matching_sound(world, tmp_path, monkeypatch):
    recordings(world, tmp_path)

    response = world.controller(monkeypatch).execute(query="alarm beeping", corpus_scope="proto_audio_site")

    (call,) = world.reader.calls
    assert call["sound"] == 1 and response.metrics["media_delivery"]["files"] == ["alarm.wav"]


def test_a_passage_scored_like_the_pictures_still_reaches_the_video_reader(world, tmp_path, monkeypatch):
    source = tmp_path / "videos"
    source.mkdir()
    write_video(source / "briefing.mp4", [(14, "blue")], pitch=VOICE)
    write_video(source / "event.mp4", [(40, "green")])
    said = "The emergency exit is behind the cafeteria"
    world.build("proto_video_site", "video", source, Recogniser({"briefing.mp4": [cue(6.0, 9.0, said)]}))

    def rerank(query, candidates, top_k=None, **_):
        scored = [SimpleNamespace(id=c["id"], score=0.453 if said in str(c.get("content")) else 0.49, metadata={})
                  for c in candidates]
        return SimpleNamespace(candidates=sorted(scored, key=lambda item: -item.score)[:top_k], degraded=False)

    monkeypatch.setattr(world.gateway, "rerank", rerank)

    response = world.controller(monkeypatch).execute(
        query="what is on screen while the emergency exit is mentioned", corpus_scope="proto_video_site",
        max_evidence_segments=5)

    (call,) = world.reader.calls
    assert said in call["prompt"]
    assert "SPEECH_TEXT" in [row["form"] for row in response.metrics["media_delivery"]["reader_inputs"]]


def test_a_mixed_question_shows_the_video_in_which_the_sentence_is_spoken(world, tmp_path, monkeypatch):
    source = tmp_path / "videos"
    source.mkdir()
    write_video(source / "briefing.mp4", [(14, "blue")], pitch=VOICE)
    write_video(source / "shapes.mp4", [(16, "green")])
    said = "The emergency exit is behind the cafeteria"
    world.build("proto_video_site", "video", source, Recogniser({"briefing.mp4": [cue(6.0, 9.0, said)]}))

    def rerank(query, candidates, top_k=None, **_):
        def score(candidate):  # the recorded order: the other video just above the one with the sentence
            if said in str(candidate.get("content")):
                return 0.449
            return 0.497 if colour_of(candidate["frame_paths"][0]) == "green" else 0.493
        scored = [SimpleNamespace(id=c["id"], score=score(c), metadata={}) for c in candidates]
        return SimpleNamespace(candidates=sorted(scored, key=lambda item: -item.score)[:top_k], degraded=False)

    monkeypatch.setattr(world.gateway, "rerank", rerank)

    response = world.controller(monkeypatch).execute(
        query="what is on screen while the emergency exit is mentioned", corpus_scope="proto_video_site",
        max_evidence_segments=5)

    (call,) = world.reader.calls
    assert set(call["frames"]) == {"blue"}
    assert response.metrics["media_delivery"]["files"] == ["briefing.mp4"]
    assert said in call["prompt"]


def test_an_event_in_a_video_is_cited_by_what_was_delivered(world, tmp_path, monkeypatch):
    events(world, tmp_path)

    response = world.controller(monkeypatch).execute(query="what is in the red scene", corpus_scope="proto_video_site")

    (call,) = world.reader.calls
    assert "red" in call["frames"]
    shown = response.metrics["media_delivery"]["intervals_s"]
    cited = [(c.start_timestamp, c.end_timestamp) for c in response.citations]
    assert cited and all(list(span) in [list(map(float, s)) for s in shown] for span in cited)
    assert all(start <= 29 and end >= 32 for start, end in cited)
    forms = [row["form"] for row in response.metrics["media_delivery"]["reader_inputs"]]
    assert forms == ["NATIVE_VIDEO"] * len(shown)


def test_a_narrower_time_than_was_delivered_cannot_be_cited(world, tmp_path, monkeypatch):
    events(world, tmp_path)
    controller = world.controller(monkeypatch)
    probe = controller.execute(query="what is in the red scene", corpus_scope="proto_video_site", retrieval_only=True)
    late = next(e for e in probe.evidence if e.start_timestamp == 32.0)
    monkeypatch.setattr(world.reader, "generate_video",
                        lambda prompt, video_path=None, **_: {"text": f"It happens late [{late.candidate_id}]"})

    response = controller.execute(query="what is in the red scene", corpus_scope="proto_video_site")

    assert late.candidate_id not in {c.candidate_id for c in response.citations}
    assert not any(c.start_timestamp == 32.0 for c in response.citations)
