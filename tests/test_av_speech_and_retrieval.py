"""Audio and video collections searched end to end: by sound and picture, and by what is said.

Real ingestion and the real controller over an in-memory Qdrant; see
``tests/av_offline_world.py`` for the fakes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.search.retrieval_errors import RetrievalUnavailableError
from tests.av_offline_world import (
    ALARM, HUM, VOICE, Recogniser, World, cue, write_video, write_wav,
)

DOCK = "The loading dock closes at six in the evening"
DESK = "Visitors must sign in at the north desk"
EXIT = "The emergency exit is behind the cafeteria"


@pytest.fixture
def world(tmp_path):
    built = World(tmp_path)
    yield built
    built.client.close()


@pytest.fixture
def recordings(world, tmp_path):
    """A spoken briefing and two recordings of sounds, in one audio corpus."""
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "briefing.wav", 12.0, VOICE)
    write_wav(source / "alarm.wav", 4.0, ALARM)
    write_wav(source / "hum.wav", 4.0, HUM)
    recogniser = Recogniser({"briefing.wav": [cue(1.0, 4.0, DOCK), cue(8.5, 11.0, DESK)]})
    result = world.build("proto_audio_site", "audio", source, recogniser)
    return result, recogniser, source


@pytest.fixture
def videos(world, tmp_path):
    """A tour with a soundtrack, and a silent clip with no audio stream at all."""
    source = tmp_path / "videos"
    source.mkdir()
    write_video(source / "tour.mp4", [(10, "red"), (10, "blue")], pitch=VOICE)
    write_video(source / "yard.mp4", [(6, "green")])
    recogniser = Recogniser({"tour.mp4": [cue(12.0, 15.0, EXIT)]})
    result = world.build("proto_video_site", "video", source, recogniser)
    return result, recogniser, source


def _ask(controller, query, scope, **kwargs):
    return controller.execute(query=query, corpus_scope=scope, **kwargs)


def _warnings(response):
    return response.signals.get("warnings") or response.metrics.get("warnings") or []


def _speech(response):
    return [item for item in response.evidence if item.metadata.get("evidence_kind") == "speech_transcript"]


def _points(world, scope):
    rows, _ = world.client.scroll(world.scope(scope)["collection_name"], limit=100, with_payload=True, with_vectors=True)
    return rows


# -- indexing -----------------------------------------------------------------------------------

def test_speech_is_indexed_as_passages_and_the_sound_windows_are_unchanged(world, recordings):
    result, recogniser, _ = recordings
    rows = _points(world, "proto_audio_site")
    spoken = [row for row in rows if row.payload.get("evidence_kind") == "speech_transcript"]
    windows = [row for row in rows if row not in spoken]

    assert sorted(recogniser.heard) == ["alarm.wav", "briefing.wav", "hum.wav"]
    assert all(set(row.vector) == {"audio_native"} for row in windows)
    assert all(set(row.vector) == {"transcript"} for row in spoken)
    assert [(row.payload["start_timestamp"], row.payload["end_timestamp"]) for row in
            sorted(spoken, key=lambda row: row.payload["start_timestamp"])] == [(1.0, 4.0), (8.5, 11.0)]
    assert all(Path(row.payload["audio_path"]).is_file() for row in spoken)
    assert result["item_kinds"] == {"audio_segment": len(windows), "speech_passage": 2}
    entry = world.scope("proto_audio_site")
    assert entry["transcript_vector_name"] == "transcript"
    assert entry["transcripts"] == {
        "status": "TRANSCRIBED", "passages": 2, "recognition_requests": 4, "files_not_fully_transcribed": []}


def test_a_video_soundtrack_is_transcribed_and_a_silent_video_is_not_sent_to_the_recogniser(world, videos):
    result, recogniser, _ = videos
    spoken = [row for row in _points(world, "proto_video_site") if row.payload.get("evidence_kind")]

    assert recogniser.heard == ["tour.mp4"]
    assert [row.payload["modality"] for row in spoken] == ["VIDEO_SEGMENT"]
    assert spoken[0].payload["video_path"].endswith("tour.mp4")
    assert result["transcripts"]["status"] == "TRANSCRIBED"


@pytest.mark.parametrize("failure, status", [({"fail": {"briefing.wav"}}, "PARTIAL"), ({"partial": {"briefing.wav"}}, "PARTIAL")])
def test_a_failed_transcription_is_named_and_the_file_stays_searchable_by_sound(
    world, tmp_path, monkeypatch, failure, status
):
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "briefing.wav", 6.0, VOICE)
    write_wav(source / "alarm.wav", 4.0, ALARM)
    recogniser = Recogniser({"alarm.wav": [cue(0.5, 2.0, "All clear")]}, **failure)

    result = world.build("proto_audio_broken", "audio", source, recogniser)
    response = _ask(world.controller(monkeypatch), "alarm", "proto_audio_broken", retrieval_only=True)

    assert result["transcripts"]["status"] == status
    assert result["transcripts"]["files_not_fully_transcribed"] == ["briefing.wav"]
    assert {item.source_name for item in response.evidence} >= {"alarm.wav", "briefing.wav"}
    assert any("briefing.wav was not fully transcribed" in warning for warning in _warnings(response))


def test_a_corpus_in_which_nothing_is_said_is_searched_by_sound_only(world, tmp_path, monkeypatch):
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "alarm.wav", 4.0, ALARM)

    result = world.build("proto_audio_sounds", "audio", source, Recogniser())
    response = _ask(world.controller(monkeypatch), "alarm", "proto_audio_sounds", retrieval_only=True)

    assert result["transcripts"]["status"] == "NO_SPEECH"
    assert "transcript_vector_name" not in world.scope("proto_audio_sounds")
    assert response.metrics["retrieval_channels"] == ["audio_dense"]
    assert world.gateway.embedded == []  # no text index, so the text encoder is not asked
    assert not _warnings(response)


def test_transcripts_can_be_switched_off(world, tmp_path, monkeypatch):
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "alarm.wav", 4.0, ALARM)
    monkeypatch.setenv("MMR_AV_TRANSCRIPTS", "0")

    result = world.build("proto_audio_quiet", "audio", source, recogniser=None)

    assert result["transcripts"] == {
        "status": "NOT_REQUESTED", "passages": 0, "recognition_requests": 0, "files_not_fully_transcribed": []}
    assert "transcript_vector_name" not in world.scope("proto_audio_quiet")


# -- retrieval only -----------------------------------------------------------------------------

def test_retrieval_only_on_an_audio_corpus_ranks_the_matching_sound_and_calls_no_reader(world, recordings, monkeypatch):
    controller = world.controller(monkeypatch)
    response = _ask(controller, "an alarm beeping", "proto_audio_site", retrieval_only=True)

    assert response.metrics["route_selected"] == "MINICPM_AUDIO"
    assert response.metrics["retrieval_channels"] == ["audio_dense", "transcript"]
    assert response.evidence[0].source_name == "alarm.wav"
    assert (response.evidence[0].start_timestamp, response.evidence[0].end_timestamp) == (0.0, 4.0)
    assert {item.metadata.get("corpus_scope") for item in response.evidence} <= {"proto_audio_site", None}
    assert {item.source_name for item in response.evidence} <= {"alarm.wav", "briefing.wav", "hum.wav"}
    assert world.reader.calls == [] and world.gateway.generated == []


def test_retrieval_only_can_search_an_audio_corpus_with_a_recording(world, recordings, monkeypatch, tmp_path):
    example = write_wav(tmp_path / "example.wav", 2.0, HUM)

    response = _ask(world.controller(monkeypatch), "find this sound", "proto_audio_site",
                    audio=str(example), retrieval_only=True)

    assert response.evidence[0].source_name == "hum.wav"
    assert response.metrics["retrieval_channels"] == ["audio_dense"]  # the example is the query, not the words
    assert world.reader.calls == []


def test_retrieval_only_reports_a_failed_search_and_queries_no_other_collection(world, recordings, monkeypatch):
    controller = world.controller(monkeypatch)
    queried = []
    real = world.client.query_points

    def failing(*args, **kwargs):
        queried.append(kwargs["collection_name"])
        raise ConnectionError("index unavailable")

    monkeypatch.setattr(world.client, "query_points", failing)
    with pytest.raises(RetrievalUnavailableError):
        _ask(controller, "alarm", "proto_audio_site", retrieval_only=True)
    monkeypatch.setattr(world.client, "query_points", real)

    assert set(queried) == {world.scope("proto_audio_site")["collection_name"]}


@pytest.mark.parametrize("field, value", [("dense_model", "another/encoder"), ("dense_revision", "0" * 40)])
def test_an_audio_corpus_of_another_encoder_is_refused(world, recordings, monkeypatch, field, value):
    from src.search.corpus_registry import CorpusScopeError

    registry = json.loads(world.registry_path.read_text())
    registry["scopes"]["proto_audio_site"][field] = value
    world.registry_path.write_text(json.dumps(registry))

    with pytest.raises(CorpusScopeError) as refused:
        _ask(world.controller(monkeypatch), "alarm", "proto_audio_site", retrieval_only=True)

    assert refused.value.code == "CORPUS_AUDIO_CONTRACT_UNSUPPORTED"


# -- searching speech ---------------------------------------------------------------------------

def test_what_was_said_in_a_recording_is_found_with_its_time(world, recordings, monkeypatch):
    response = _ask(world.controller(monkeypatch), "when does the loading dock close",
                    "proto_audio_site", retrieval_only=True)

    found = [item for item in _speech(response) if item.text == DOCK]
    assert found and found[0].source_name == "briefing.wav"
    assert (found[0].start_timestamp, found[0].end_timestamp) == (1.0, 4.0)
    assert found[0].candidate_id in {citation.candidate_id for citation in response.citations}


def test_the_reader_is_given_the_passage_as_text_and_told_where_it_was_said(world, recordings, monkeypatch):
    response = _ask(world.controller(monkeypatch), "when does the loading dock close", "proto_audio_site")

    prompt = world.reader.calls[0]["prompt"]
    assert f'Speech recognised in briefing.wav, 1.0–4.0 s: "{DOCK}"' in prompt
    assert "The attached recording is " in prompt and "answer evidence." not in prompt
    delivery = response.metrics["media_delivery"]
    # The other passage of the briefing was judged irrelevant, so sound windows took the places.
    assert delivery["representation"] == "AUDIO_SEGMENT" and len(delivery["speech_passages_as_text"]) == 1
    # Only what was sent can be cited: the one recording, and passages that went as text.
    allowed = prompt.split("Allowed citation tokens: ")[1].split(". ")[0]
    tokens = {token.strip("[]") for token in re.findall(r"\[[^\[\]\s]+\]", allowed)}
    sent = [row["candidate_id"] for row in delivery["reader_inputs"]]  # E1, E2, … in the order given
    assert tokens == {f"E{number}" for number in range(1, len(sent) + 1)}
    passages = set(delivery["speech_passages_as_text"])
    assert passages <= set(sent) and len(set(sent) - passages) == 1
    assert {citation.candidate_id for citation in response.citations} <= set(sent)


def test_a_question_about_a_sound_still_sends_the_sound(world, recordings, monkeypatch):
    _ask(world.controller(monkeypatch), "what is the alarm like", "proto_audio_site")

    call = world.reader.calls[0]
    assert call["kind"] == "audio" and call["sound"] == 1  # the alarm's pitch, not the speaker's


def test_speech_in_a_video_is_found_and_the_excerpt_shown_is_from_that_video(world, videos, monkeypatch):
    response = _ask(world.controller(monkeypatch), "where is the emergency exit", "proto_video_site")

    found = [item for item in _speech(response) if item.text == EXIT]
    assert found and (found[0].start_timestamp, found[0].end_timestamp) == (12.0, 15.0)
    call = world.reader.calls[0]
    assert f'Speech recognised in tour.mp4, 12.0–15.0 s: "{EXIT}"' in call["prompt"]
    assert call["kind"] == "video" and set(call["frames"]) <= {"red", "blue"} and "blue" in call["frames"]
    assert "hear no sound" in call["prompt"]
    delivery = response.metrics["media_delivery"]
    assert delivery["representation"] == "VIDEO_EXCERPT" and delivery["sound"] is False
    assert delivery["files"] == ["tour.mp4"]
    assert any(start <= 12.0 and end >= 15.0 for start, end in delivery["intervals_s"])


def test_a_picture_question_is_answered_from_the_frames_of_the_matching_video(world, videos, monkeypatch):
    response = _ask(world.controller(monkeypatch), "what is in the green scene", "proto_video_site")

    call = world.reader.calls[0]
    assert set(call["frames"]) == {"green"}
    assert response.metrics["media_delivery"]["files"] == ["yard.mp4"]


def test_a_corpus_built_without_transcripts_is_searched_as_before(world, recordings, monkeypatch):
    registry = json.loads(world.registry_path.read_text())
    del registry["scopes"]["proto_audio_site"]["transcript_vector_name"]
    del registry["scopes"]["proto_audio_site"]["transcripts"]
    world.registry_path.write_text(json.dumps(registry))

    response = _ask(world.controller(monkeypatch), "alarm", "proto_audio_site", retrieval_only=True)

    assert response.metrics["retrieval_channels"] == ["audio_dense"]
    assert not _speech(response) and response.evidence[0].source_name == "alarm.wav"


# -- missing media ------------------------------------------------------------------------------

def test_a_video_that_is_gone_is_not_shown_or_cited(world, videos, monkeypatch):
    _, _, source = videos
    controller = world.controller(monkeypatch)
    (source / "yard.mp4").unlink()

    response = _ask(controller, "what is in the green scene", "proto_video_site")

    assert all("green" not in call["frames"] for call in world.reader.calls)
    assert "yard.mp4" not in response.metrics.get("media_delivery", {}).get("files", [])
    assert not any(item.source_name == "yard.mp4" and item.metadata.get("video_path") for item in response.evidence)


def test_a_video_that_cannot_be_decoded_is_not_shown_and_leaves_no_excerpt_behind(world, videos, monkeypatch, tmp_path):
    _, _, source = videos
    controller = world.controller(monkeypatch)
    (source / "yard.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 256)

    response = _ask(controller, "what is in the green scene", "proto_video_site")

    assert all("green" not in call["frames"] for call in world.reader.calls)
    assert "yard.mp4" not in response.metrics.get("media_delivery", {}).get("files", [])
    assert not list((tmp_path / "excerpts").glob("*.partial*"))


# -- a request plan over the operator's own corpora ----------------------------------------------

def _plan(second: str, **scopes):
    channels = ["text", second]
    return {"requested_modalities": channels, "retrieval_channels": channels, "scopes": scopes,
            "require_all_modalities": False}


@pytest.mark.parametrize("second, scope_fixture, scope, route", [
    ("video", "videos", "proto_video_site", "MINICPM_AV"),
    ("audio", "recordings", "proto_audio_site", "MINICPM_AUDIO"),
])
def test_a_plan_may_combine_the_operators_own_text_corpus_with_a_media_corpus(
    world, request, monkeypatch, second, scope_fixture, scope, route
):
    request.getfixturevalue(scope_fixture)
    world.add_text_corpus("manual", ["The alarm and the green yard are described in section four."])

    response = world.controller(monkeypatch).execute(
        query="alarm in the green yard", multi_modal_plan=_plan(second, text="manual", **{second: scope}))

    assert response.metrics["route_selected"] == route
    sources = {item.source_name for item in response.evidence}
    assert "manual.txt" in sources and len(sources) >= 2
    assert "section four" in world.reader.calls[0]["prompt"]


@pytest.mark.parametrize("scopes, reason", [
    ({"video": "proto_video_site"}, "M15B_OWN_CORPUS_PLAN_NEEDS_EVERY_SCOPE"),
    ({"text": "proto_video_site", "video": "proto_video_site"}, "M15B_UNAUTHORIZED_SCOPE"),
    ({"text": "shared_default", "video": "proto_video_site"}, "M15B_UNAUTHORIZED_SCOPE"),
    ({"text": "not_registered", "video": "proto_video_site"}, "M15B_UNAUTHORIZED_SCOPE"),
])
def test_a_plan_still_refuses_what_is_not_the_operators_corpus_of_that_kind(world, videos, monkeypatch, scopes, reason):
    response = world.controller(monkeypatch).execute(
        query="alarm", multi_modal_plan=_plan("video", **scopes))

    assert response.metrics["routing_reason"] == reason
    assert response.evidence == [] and world.reader.calls == []


def test_a_plan_cannot_name_a_corpus_that_requests_may_not_select(world, videos, monkeypatch):
    world.add_text_corpus("manual", ["private"])
    registry = json.loads(world.registry_path.read_text())
    registry["scopes"]["manual"]["request_selectable"] = False
    world.registry_path.write_text(json.dumps(registry))

    response = world.controller(monkeypatch).execute(
        query="private", multi_modal_plan=_plan("video", text="manual", video="proto_video_site"))

    assert response.metrics["routing_reason"] == "M15B_UNAUTHORIZED_SCOPE"
    assert response.evidence == []


# -- what the reader is shown and may cite ------------------------------------------------------

def test_an_excerpt_is_removed_once_the_reader_has_answered(world, videos, monkeypatch):
    controller = world.controller(monkeypatch)
    monkeypatch.delenv("MMR_TEMPORAL_HANDOFF_DIR")

    _ask(controller, "where is the emergency exit", "proto_video_site")

    clip = Path(world.reader.calls[0]["path"])
    assert clip.name != "tour.mp4" and not clip.exists() and not clip.parent.exists()


def test_the_whole_video_can_still_be_sent_for_comparison(world, videos, monkeypatch):
    _, _, source = videos
    monkeypatch.setenv("MMR_TEMPORAL_VIDEO_HANDOFF", "0")

    response = _ask(world.controller(monkeypatch), "where is the emergency exit", "proto_video_site")

    assert Path(world.reader.calls[0]["path"]).resolve() == (source / "tour.mp4").resolve()
    delivery = response.metrics["media_delivery"]
    assert delivery["representation"] == "WHOLE_VIDEO" and "intervals_s" not in delivery
    assert delivery["frames"] == "CHOSEN_BY_THE_VIDEO_MODEL" and delivery["sound"] is False


def test_media_outside_the_allowed_folders_is_never_sent(world, videos, monkeypatch, tmp_path):
    from src.gateway.request_media import MediaSettings

    controller = world.controller(monkeypatch)
    allowed = tmp_path / "derived"  # frames live here, the source videos do not
    controller.media_settings = MediaSettings(roots=[allowed.resolve()], max_bytes={"video": 1 << 29})
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(allowed))

    response = _ask(controller, "what is in the green scene", "proto_video_site")

    assert world.reader.calls == []
    assert not any(item.metadata.get("video_path") for item in response.evidence)
    assert "files" not in response.metrics.get("media_delivery", {})


class _Item:
    def __init__(self, candidate_id, start, end, text=""):
        self.candidate_id, self.start_timestamp, self.end_timestamp, self.text = candidate_id, start, end, text
        self.source_name, self.modality, self.metadata = "v.mp4", "VIDEO_SEGMENT", {}
        self.source_id, self.page_number = candidate_id, None


def test_a_time_span_that_got_no_frame_is_not_claimed():
    from src.gateway.native_delivery import NativeDelivery, without_unseen

    seen, silent, spoken = _Item("a", 0.0, 4.0), _Item("b", 40.0, 40.1), _Item("c", 60.0, 60.1, "words")
    delivery = NativeDelivery(evidence=[seen, silent, spoken], media=["v.mp4"], media_ids=["a", "b", "c"],
                              kind="video", path="v.mp4", excerpt=[seen, silent, spoken])

    shown = without_unseen(delivery, [0.5, 2.0, 3.5])

    assert shown.media_ids == ["a"] and shown.excerpt == [seen]
    assert shown.evidence == [seen, spoken]  # its words still stand, its picture does not
    assert [(row["candidate_id"], row["reason"]) for row in shown.withheld] == [("b", "NO_FRAME_IN_INTERVAL")]
    assert [(row["candidate_id"], row["cause"]) for row in shown.partial] == [("c", "NO_FRAME_IN_INTERVAL")]


def test_separate_parts_of_a_video_are_not_described_as_one_stretch():
    from src.gateway.native_delivery import excerpt_note

    one = excerpt_note("v.mp4", [(2.0, 8.0)], [16])
    two = excerpt_note("v.mp4", [(2.0, 4.0), (30.0, 33.0)], [6, 10])

    assert one == "The excerpt shows source time 2.0–8.0 s of v.mp4."
    assert "frames 1–6 show 2.0–4.0 s" in two and "frames 7–16 show 30.0–33.0 s" in two
    assert "Time is skipped" in two and "2.0–33.0" not in two


# -- the recogniser ingestion uses -------------------------------------------------------------

def _spoken_file(monkeypatch, tmp_path, replies, during=None):
    """Three spans of speech, and a speech service that answers ``replies`` in turn."""
    import src.audio as audio

    path = write_wav(tmp_path / "talk.wav", 9.0, VOICE)
    monkeypatch.setattr(audio, "_speech_spans", lambda _samples, *_args: [(0, 32_000), (48_000, 80_000), (96_000, 128_000)])
    sent = []

    class Service:
        def generate_audio(self, *_args, **_kwargs):
            sent.append(1)
            if during:
                during(audio)
            reply = replies[len(sent) - 1]
            if isinstance(reply, Exception):
                raise reply
            return {"text": reply}

    def factory(_timeout):
        return Service()

    monkeypatch.setattr(audio, "_minicpm_client", factory)
    return path, sent, factory


@pytest.mark.parametrize("replies, status, spoken, failed", [
    (["one", "two", "three"], "TRANSCRIBED", 3, 0),
    (["one", ConnectionError("down"), "three"], "PARTIAL", 2, 1),
    ([ConnectionError("down")] * 3, "FAILED", 0, 3),
    (["", "", ""], "NO_SPEECH", 0, 0),
])
def test_one_failed_span_does_not_lose_the_rest(monkeypatch, tmp_path, replies, status, spoken, failed):
    import src.audio as audio
    from src.omni.av_wiring import SrcAudioTranscriber
    from src.prototype.av_transcripts import transcribe_file

    path, sent, factory = _spoken_file(monkeypatch, tmp_path, replies)

    heard = transcribe_file(path, SrcAudioTranscriber(max_model_calls=16, tolerate_failures=True), has_audio=True)

    assert (heard.status, len(heard.cues), heard.failed_spans, heard.requests) == (status, spoken, failed, len(sent))
    assert audio._minicpm_client is factory


def test_the_per_file_limit_stops_requests_and_is_reported(monkeypatch, tmp_path):
    from src.omni.av_wiring import SrcAudioTranscriber
    from src.prototype.av_transcripts import transcribe_file

    path, sent, _ = _spoken_file(monkeypatch, tmp_path, ["one", "two", "three"])

    heard = transcribe_file(path, SrcAudioTranscriber(max_model_calls=2, tolerate_failures=True), has_audio=True)

    assert len(sent) == 2 and heard.status == "PARTIAL" and [c["text"] for c in heard.cues] == ["one", "two"]


def test_a_transcription_on_another_thread_keeps_its_own_client(monkeypatch, tmp_path):
    import threading

    from src.omni.av_wiring import SrcAudioTranscriber

    seen = []

    def elsewhere(audio):
        worker = threading.Thread(target=lambda: seen.append(type(audio._minicpm_client(1.0)).__name__))
        worker.start()
        worker.join()

    path, _, _ = _spoken_file(monkeypatch, tmp_path, ["one", "two", "three"], during=elsewhere)

    SrcAudioTranscriber(max_model_calls=8, tolerate_failures=True).transcribe(str(path))

    assert seen == ["Service"] * 3


# -- other requests -----------------------------------------------------------------------------

def test_retrieval_only_on_a_video_corpus_uses_pictures_and_speech_and_calls_no_reader(world, videos, monkeypatch):
    response = _ask(world.controller(monkeypatch), "where is the emergency exit", "proto_video_site",
                    retrieval_only=True)

    assert response.metrics["retrieval_channels"] == ["visual_dense", "transcript"]
    assert [item.text for item in _speech(response)] == [EXIT]
    assert world.reader.calls == [] and world.gateway.generated == []


def test_a_text_corpus_is_searched_as_before(world, monkeypatch):
    world.add_text_corpus("manual", ["The loading dock closes at six.", "Parking is free."])

    response = _ask(world.controller(monkeypatch), "when does the loading dock close", "manual", retrieval_only=True)

    assert response.metrics["route_selected"] == "QWEN_TEXT"
    assert response.evidence[0].text == "The loading dock closes at six."


def test_a_sound_file_that_is_gone_is_not_sent(world, recordings, monkeypatch, tmp_path):
    controller = world.controller(monkeypatch)
    segments = tmp_path / "derived" / "proto_audio_site" / "audio_segments"
    for path in segments.glob("*.wav"):
        path.unlink()

    response = _ask(controller, "what is the alarm like", "proto_audio_site")

    assert world.reader.calls == []
    assert response.metrics.get("media_delivery", {}).get("representation") is None


def test_the_single_recording_mode_is_refused_for_a_video_corpus(world, videos, monkeypatch):
    from src.search.corpus_registry import CorpusScopeError

    with pytest.raises(CorpusScopeError) as refused:
        _ask(world.controller(monkeypatch), "exit", "proto_video_site", prefer_retrieved_audio_for_reader=True)

    assert refused.value.code == "AUDIO_RAG_SCOPE_INVALID"
    assert world.reader.calls == []


def test_a_picture_or_video_sent_to_an_audio_corpus_is_refused_before_any_search(
    world, recordings, monkeypatch, tmp_path
):
    from PIL import Image

    from src.search.corpus_registry import CorpusScopeError

    picture = tmp_path / "picture.png"
    Image.new("RGB", (40, 30), "blue").save(picture)
    clip = write_video(tmp_path / "query.mp4", [(3, "green")])
    controller = world.controller(monkeypatch)
    queried = []
    monkeypatch.setattr(world.client, "query_points", lambda *_a, **k: queried.append(k["collection_name"]))

    for attachment in ({"image": str(picture)}, {"video": str(clip)}):
        for retrieval_only in (True, False):
            with pytest.raises(CorpusScopeError) as refused:
                _ask(controller, "what is this", "proto_audio_site", retrieval_only=retrieval_only, **attachment)
            assert refused.value.code == "ATTACHMENT_CORPUS_UNSUPPORTED"

    assert queried == [] and world.reader.calls == []


def _speech_page():
    from ui import prototype

    prototype._render_evidence_item(1, {
        "source_name": "briefing.wav", "candidate_id": "av:1#speech", "modality": "AUDIO",
        "metadata": {"evidence_kind": "speech_transcript", "start_timestamp": 1.0, "end_timestamp": 4.0},
    })
    prototype._render_ingestion_record({"result": {
        "scope": "proto_audio_site", "items": 4, "documents": 2,
        "transcripts": {"passages": 1, "files_not_fully_transcribed": ["broken.wav"]},
    }})


def test_the_prototype_page_marks_a_speech_passage_and_names_an_untranscribed_file():
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_function(_speech_page, default_timeout=30).run()

    assert not page.exception
    assert any("speech transcript 1.0–4.0 s" in block.value for block in page.markdown)
    assert any("broken.wav" in warning.value for warning in page.warning)


def test_api_clients_are_told_the_form_of_what_was_sent_but_not_its_name(world, videos, monkeypatch):
    from api.operator_trace import public_telemetry_projection

    response = _ask(world.controller(monkeypatch), "where is the emergency exit", "proto_video_site")

    public = public_telemetry_projection(response.metrics)
    assert public["media_representation"] == "VIDEO_EXCERPT" and public["reader_speech_passage_count"] == 1
    assert "tour.mp4" not in json.dumps(public)
