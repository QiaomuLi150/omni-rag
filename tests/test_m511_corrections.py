"""M51.1 corrections, each with the cases that must not change.

No service, model or vector store is used: model clients are fakes, and media are
small files written by the tests.
"""

import ast
import base64
import io
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import src.audio
from src.gateway.citations import declines_to_answer, strip_citations
from src.gateway.native_delivery import _asset_window, arrange_pictured, arrange_spoken, passage_without_its_sound
from src.gateway.outcomes import classify
from src.gateway.production_controller import ProductionMultimodalController, _modality_delivery
from src.gateway.request_media import AttachmentError, MediaSettings, RequestMedia
from src.gateway.speech_evidence import asks_for_spoken_words, speech_evidence

MB = 1024 * 1024
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Media written by the tests
# ---------------------------------------------------------------------------

def _png(path: Path) -> Path:
    Image.new("RGB", (32, 32), "blue").save(path, format="PNG")
    return path


def _wav(path: Path, seconds: float = 0.2) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def _video(path: Path, fps: float, frames: int) -> Path:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for index in range(frames):
        writer.write(np.full((48, 64, 3), (index * 20) % 255, dtype=np.uint8))
    writer.release()
    return path


def _media(tmp_path) -> RequestMedia:
    return RequestMedia(MediaSettings(roots=[tmp_path.resolve()], max_bytes={"image": MB, "audio": MB, "video": 4 * MB}))


def _data_uri(mime: str, data: bytes) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


# ---------------------------------------------------------------------------
# 1. Attachments are judged by their content
# ---------------------------------------------------------------------------

TEXT = b"Quarterly notes.\nThis is plain text, not media.\n" * 4


@pytest.mark.parametrize("kind", ["image", "audio", "video"])
@pytest.mark.parametrize("given_as", ["path", "upload"])
def test_a_text_file_is_not_media(tmp_path, kind, given_as):
    path = tmp_path / f"notes.{ {'image': 'png', 'audio': 'wav', 'video': 'mp4'}[kind] }"
    path.write_bytes(TEXT)
    value = str(path) if given_as == "path" else _data_uri(f"{kind}/x", TEXT)
    with _media(tmp_path) as media, pytest.raises(AttachmentError) as refused:
        media.add(kind, value)
    assert refused.value.code == "MEDIA_WRONG_TYPE"


@pytest.mark.parametrize("kind, head", [
    ("image", b"\x89PNG\r\n\x1a\n"),
    ("audio", b"RIFF\x24\x00\x00\x00WAVEfmt "),
    ("video", b"\x00\x00\x00\x18ftypisom"),
])
def test_a_media_header_over_nothing_decodable_is_refused(tmp_path, kind, head):
    path = tmp_path / "damaged.bin"
    path.write_bytes(head + b"\x00" * 64)
    with _media(tmp_path) as media, pytest.raises(AttachmentError) as refused:
        media.add(kind, str(path))
    assert refused.value.code == "MEDIA_UNREADABLE"


@pytest.mark.parametrize("name, kind, body", [
    ("notes.txt", "video", TEXT),  # FFmpeg renders a .txt file as video when it may pick any demuxer
    ("notes.nfo", "video", TEXT),
    ("list.m3u8", "video", b"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:a.wav\n#EXT-X-ENDLIST\n"),
    ("list.ffconcat", "audio", b"ffconcat version 1.0\nfile a.wav\n"),
])
def test_the_decoder_neither_renders_text_nor_follows_a_playlist(tmp_path, name, kind, body):
    _wav(tmp_path / "a.wav")
    (tmp_path / name).write_bytes(body)
    with _media(tmp_path) as media, pytest.raises(AttachmentError) as refused:
        media.add(kind, str(tmp_path / name))
    assert refused.value.code == "MEDIA_WRONG_TYPE"


def test_content_no_decoder_reads_keeps_the_code_of_the_unified_request(tmp_path):
    from src.omni.query_plan import InputRejected, QueryInputs

    (tmp_path / "bad.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"nonsense" * 10)
    with _media(tmp_path) as media, pytest.raises(InputRejected) as refused:
        QueryInputs.from_request("What is this?", image=str(tmp_path / "bad.jpg"), media=media)
    assert refused.value.error_code == "IMAGE_UNREADABLE"


def test_real_media_are_accepted_and_a_stream_that_is_absent_is_not(tmp_path):
    image, sound = _png(tmp_path / "a.png"), _wav(tmp_path / "a.wav")
    silent_video = _video(tmp_path / "a.mp4", 10, 10)
    with _media(tmp_path) as media:
        assert media.add("image", str(image)) and media.add("audio", str(sound)) and media.add("video", str(silent_video))
        assert media.add("image", _data_uri("image/png", image.read_bytes())).origin == "upload"
        with pytest.raises(AttachmentError) as refused:
            media.add("audio", str(silent_video))  # an MP4 may hold sound, but this one does not
    assert refused.value.code == "MEDIA_WRONG_TYPE"


# ---------------------------------------------------------------------------
# 2. A reply that is nothing but a refusal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer, question", [
    ("The total number of pages is not specified in the provided evidence [a:1].", "How many pages are there?"),
    ("The document does not provide the director's phone number [a:1].", "What is the director's phone number?"),
    ("No deadline is mentioned in the provided evidence blocks. [av:ab12@00001000-00002000]", "What is the deadline?"),
    ("The serial number cannot be determined from the provided evidence [a:1].", "What is the serial number?"),
    ("Based on the provided evidence, there is no information about the colour; the table lists the models but does "
     "not describe their colour [a:1].", "What colour is the newest model?"),
    ("The video does not provide sufficient evidence to say how she felt. [av:ab12@00000000-00010000]",
     "How did she feel?"),
])
def test_a_reply_that_only_says_the_source_lacks_it_is_a_refusal(answer, question):
    assert declines_to_answer(answer, question)


@pytest.mark.parametrize("answer, question", [
    # Partial answers: something is answered.
    ("The code is HV-1 [a:1]. The price is not provided in the evidence.", "What are the code and the price?"),
    ("The code is HV-1 [a:1], but the price is not provided in the evidence.", "What are the code and the price?"),
    ("The document does not contain article 5; it only shows the title \"Programme\" [a:1].", "What is article 5?"),
    ("The table lists eight systems but does not specify which have wheels [a:1].", "Which systems have wheels?"),
    # Findings about the subject, not about what the source holds.
    ("No coffee mug is visible on the table [a:1].", "What is printed on the coffee mug?"),
    ("The video does not show a parrot [av:ab12@00000000-00010000].", "How does the parrot move?"),
    ("The tax is not included in the price listed in the document [a:1].", "How does the price treat tax?"),
    # The absence is the answer.
    ("The document does not mention a penalty clause [a:1].", "Does the document mention a penalty clause?"),
    ("The signature is not included in the document [a:1].", "What is missing from the form?"),
])
def test_an_answer_is_not_taken_for_a_refusal(answer, question):
    assert not declines_to_answer(answer, question)


def test_without_a_question_only_the_opening_is_judged():
    assert declines_to_answer("The evidence does not mention the warranty period [a:1].")
    assert not declines_to_answer("The total is not specified in the provided evidence [a:1].")


def test_recording_and_video_identifiers_are_stripped_from_text():
    text = "Not stated [av:ab12@00144000-00152000], [av:ab12#speech00058960-00067600]."
    assert strip_citations(text) == "Not stated."
    assert strip_citations("See [step #3] of the [list].") == "See [step #3] of the [list]."


class _Reader:
    """A reader that replies as told, cut at the length limit for the first ``cut`` calls."""

    def __init__(self, text="The sky is blue [user_image].", cut=0):
        self.text, self.cut, self.calls = text, cut, []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, **_ignored):
        self.calls.append(max_tokens)
        clipped = len(self.calls) <= self.cut
        return SimpleNamespace(text=self.text, prompt_tokens=50, completion_tokens=max_tokens if clipped else 10,
                               finish_reason="length" if clipped else "stop", model="fake")


class _Listener:
    def __init__(self):
        self.calls = []

    def generate_audio(self, prompt, audio_path=None, **kwargs):
        self.calls.append(audio_path)
        return {"text": "A tone sounds [user_audio]."}


def _controller(tmp_path, gateway=None, minicpm=None) -> ProductionMultimodalController:
    ctrl = ProductionMultimodalController(model_gateway=gateway or _Reader(), minicpm_client=minicpm or _Listener())
    ctrl.media_settings = MediaSettings(roots=[tmp_path.resolve()], max_bytes={"image": MB, "audio": MB, "video": MB})
    ctrl.attachment_evidence_enabled = True
    ctrl.attachment_corpus_retrieval = "auto"
    return ctrl


def _outcome(resp):
    return classify(resp.outcome.value, resp.metrics)


def test_an_invalid_attachment_reaches_no_model(tmp_path):
    reader = _Reader()
    path = tmp_path / "notes.png"
    path.write_bytes(TEXT)
    resp = _controller(tmp_path, reader).execute(query="What does the picture show?", image=str(path))
    assert resp.status.value != "ANSWERED" and not reader.calls and not resp.citations


@pytest.mark.parametrize("reply, abstains", [
    ("The total is not specified in the provided evidence [user_image].", True),
    ("The total is 5 [user_image]. The date is not provided in the evidence.", False),
])
def test_a_refusal_releases_no_citation(tmp_path, reply, abstains):
    ctrl = _controller(tmp_path, _Reader(reply))
    resp = ctrl.execute(query="What are the total and the date?", image=str(_png(tmp_path / "a.png")))
    if abstains:
        assert _outcome(resp)[0] == "MODEL_ABSTAINED" and not resp.citations and "[user_image]" not in resp.answer
    else:
        assert _outcome(resp)[0] == "ANSWERED" and resp.citations


# ---------------------------------------------------------------------------
# 3. A reply cut at the output limit
# ---------------------------------------------------------------------------

def _ask(reader, monkeypatch, calls=None, prompt="never"):
    """``prompt`` "never" keeps the grounded prompt, whose cut reply is asked again; "auto" gives the table prompt."""
    if calls:
        monkeypatch.setenv("MMR_EVAL_MAX_MODEL_CALLS", str(calls))
    else:
        monkeypatch.delenv("MMR_EVAL_MAX_MODEL_CALLS", raising=False)
    ctrl = ProductionMultimodalController(model_gateway=reader, minicpm_client=SimpleNamespace())
    ctrl.calculation_prompt = prompt
    return ctrl.execute(query="What colour is the sky?", source_context={"text": "The sky is blue."})


def test_a_cut_reply_with_no_call_left_says_so_and_releases_nothing(monkeypatch):
    reader = _Reader("The sky is", cut=9)
    resp = _ask(reader, monkeypatch, calls=1)
    assert len(reader.calls) == 1 and not resp.citations
    assert "length limit" in resp.answer
    assert _outcome(resp) == ("REQUEST_FAILED", ["ANSWER_INCOMPLETE"])


def test_a_cut_reply_is_asked_again_once_when_the_request_allows(monkeypatch):
    reader = _Reader("The sky is blue [request_context].", cut=1)
    resp = _ask(reader, monkeypatch)
    assert len(reader.calls) == 2 and reader.calls[1] > reader.calls[0]
    assert "ANSWER_INCOMPLETE" not in _outcome(resp)[1]


def test_a_reply_still_cut_after_the_second_try_is_marked(monkeypatch):
    reader = _Reader("The sky is", cut=9)
    resp = _ask(reader, monkeypatch)
    assert len(reader.calls) == 2 and not resp.citations
    assert "length limit" in resp.answer and "ANSWER_INCOMPLETE" in _outcome(resp)[1]


def test_a_cut_reply_that_is_not_asked_again_is_withheld_and_says_why(monkeypatch):
    reader = _Reader("The sky is", cut=9)
    resp = _ask(reader, monkeypatch, prompt="auto")
    assert len(reader.calls) == 1 and not resp.citations and "length limit" in resp.answer
    assert _outcome(resp) == ("ANSWER_WITHHELD", ["ANSWER_INCOMPLETE"])


def test_a_complete_reply_carries_no_mark(monkeypatch):
    resp = _ask(_Reader("Unsupported words."), monkeypatch)
    assert "length limit" not in resp.answer and _outcome(resp)[1] == []


# ---------------------------------------------------------------------------
# 4. Video excerpts of low-frame-rate sources
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fps, frames", [(2, 12), (1, 6), (25, 150)])
def test_an_excerpt_that_reaches_the_end_of_a_video_is_cut(tmp_path, fps, frames):
    from src.gateway.temporal_video_handoff import _frame_times, build_temporal_handoff

    source = _video(tmp_path / "v.mp4", fps, frames)
    made = build_temporal_handoff(str(source), [(0.0, 6.0)], workdir=tmp_path / "work", allowed_roots=[tmp_path])
    assert len(made.frame_times_s) == 16 and max(made.frame_times_s) <= (frames - 1) / fps + 1e-6
    if fps == 25:  # a usual frame rate samples exactly the times it did before
        assert list(made.frame_times_s) == _frame_times(made.intervals, made.interval_frame_counts)


# ---------------------------------------------------------------------------
# 5. Images in a corpus that mixes them with text
# ---------------------------------------------------------------------------

def _row(cid, modality, score=None, status="APPLIED"):
    row = {"candidate_id": cid, "id": cid, "modality": modality}
    if score is not None:
        row.update(rerank_score=score, rerank_status=status)
    return row


def _pooled(candidates, images, filters=None, cap=20):
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.max_reranked_candidates = cap
    asked = []

    def query(collection, vector, name, top_k, searched, channel, **_ignored):
        asked.append((top_k, searched))
        return [dict(row) for row in images]

    ctrl._query_qdrant = query
    scope = SimpleNamespace(dense_vector_name="dense")
    return ctrl._add_image_candidates([dict(c) for c in candidates], "c", [0.0], scope, filters or {}), asked


def test_images_of_a_mixed_corpus_get_a_bounded_place_in_the_pool():
    passages = [_row(f"t{i}", "TEXT") for i in range(5)]
    pool, asked = _pooled(passages, [_row("i1", "IMAGE"), _row("i2", "IMAGE")], {"scope": "s"})
    assert [c["id"] for c in pool] == ["t0", "t1", "t2", "t3", "t4", "i1", "i2"]
    assert asked == [(3, {"scope": "s", "modality": "IMAGE"})]


def test_the_pool_stays_within_what_the_reranker_reads():
    pool, _ = _pooled([_row(f"t{i}", "TABLE") for i in range(20)], [_row("i1", "IMAGE")])
    assert len(pool) == 20 and pool[-1]["id"] == "i1" and pool[0]["id"] == "t0"


@pytest.mark.parametrize("candidates, filters", [
    ([_row("p1", "IMAGE"), _row("p2", "IMAGE")], {}),            # a corpus of page images
    ([_row("t1", "TEXT")], {"modality": "TEXT"}),                # the caller chose a modality
])
def test_no_image_search_where_it_does_not_belong(candidates, filters):
    pool, asked = _pooled(candidates, [_row("i1", "IMAGE")], filters)
    assert not asked and [c["id"] for c in pool] == [c["id"] for c in candidates]


def test_the_text_channel_of_a_mixed_request_searches_no_images():
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.corpus_registry = SimpleNamespace(resolve=lambda name: SimpleNamespace(modality="text_and_visual_documents", collection_name="c"))
    asked = {}

    def search(query, document_ids, filters, **options):
        asked.update(options)
        return []

    ctrl._retrieve_document_candidates = search
    assert ctrl._retrieve_scoped_text_channel("q", "mixed") == [] and asked["search_images"] is False


def test_a_relevant_image_takes_the_last_place_only():
    ranked = [_row("t1", "TEXT", 0.9), _row("t2", "TEXT", 0.8), _row("t3", "TEXT", 0.7), _row("i1", "IMAGE", 0.6)]
    assert [c["id"] for c in arrange_pictured(ranked, 3)] == ["t1", "t2", "i1", "t3"]


@pytest.mark.parametrize("image", [
    _row("i1", "IMAGE", 0.39),                              # judged irrelevant
    _row("i1", "IMAGE", 0.9, status="NOT_RERANKABLE"),      # not judged
    _row("i1", "IMAGE"),
])
def test_an_image_without_a_relevant_judgement_is_not_moved_up(image):
    ranked = [_row("t1", "TEXT", 0.9), _row("t2", "TEXT", 0.8), image]
    assert arrange_pictured(ranked, 2) == ranked


def test_an_image_already_among_the_evidence_changes_nothing():
    ranked = [_row("i0", "IMAGE", 0.5), _row("t1", "TEXT", 0.4), _row("i1", "IMAGE", 0.9)]
    assert arrange_pictured(ranked, 2) == ranked


# ---------------------------------------------------------------------------
# 5b. The recording played is the one the words are in
# ---------------------------------------------------------------------------

def _passage(start, end, score=0.9, source="av:talk"):
    return {"id": f"{source}#speech{start:08d}-{end:08d}", "source_id": source, "modality": "AUDIO", "content": "words",
            "start_ms": start, "end_ms": end, "rerank_score": score, "rerank_status": "APPLIED",
            "metadata": {"evidence_kind": "speech_transcript"}}


def _window(start, end, source="av:talk"):
    """A row as the sound search returns it: times in seconds, and no ``start_ms``."""
    return {"id": f"{source}@{start:08d}-{end:08d}", "candidate_id": f"{source}@{start:08d}-{end:08d}",
            "source_id": "talk.wav", "modality": "AUDIO", "content": None,
            "start_timestamp": start / 1000, "end_timestamp": end / 1000, "metadata": {}}


def test_the_window_that_holds_the_words_is_preferred_to_an_earlier_one_of_the_same_file():
    early, holding = _window(6000, 14000), _window(18000, 26000)
    other = _window(0, 8000, "av:other")
    ranked = [other, early, _passage(20000, 25000), _window(30000, 38000), holding]
    head = arrange_spoken(ranked, 3)[:3]
    assert holding in head and head[0] is other
    assert passage_without_its_sound(ranked) is None


def test_the_holding_window_gets_a_place_even_when_passages_fill_them_all():
    best, weaker = _passage(20000, 25000), [_passage(t, t + 4000, score=0.6) for t in (40000, 50000)]
    first, holding = _passage(60000, 64000, score=0.7), _window(18000, 26000)
    head = arrange_spoken([first, best, *weaker, holding], 4)[:4]
    assert head == [first, best, weaker[0], holding]


@pytest.mark.parametrize("ranked", [
    [_window(0, 8000), _passage(20000, 25000)],  # the right file at another time
    [_window(18000, 26000, "av:other"), _passage(20000, 25000)],  # the right time in another file
])
def test_a_passage_whose_window_was_not_found_is_named(ranked):
    assert passage_without_its_sound(ranked) is ranked[-1]


def test_no_window_is_fetched_for_a_passage_judged_irrelevant_or_for_video():
    assert passage_without_its_sound([_window(0, 8000), _passage(20000, 25000, score=0.1)]) is None
    video = {**_passage(20000, 25000), "modality": "VIDEO_SEGMENT"}  # a video is excerpted at the passage itself
    assert passage_without_its_sound([video]) is None


class _WindowStore:
    def __init__(self, spans, fails=False):
        self.spans, self.fails, self.asked = spans, fails, []

    def scroll(self, **request):
        self.asked.append(request)
        if self.fails:
            raise RuntimeError("store unavailable")
        return [SimpleNamespace(id=n, payload={"item_id": f"av:talk@{a:08d}-{b:08d}", "source_id": "av:talk",
                                               "modality": "AUDIO", "start_timestamp": a / 1000, "end_timestamp": b / 1000})
                for n, (a, b) in enumerate(self.spans)], None


def _windowed(store):
    ctrl = ProductionMultimodalController.__new__(ProductionMultimodalController)
    ctrl.document_search_engine = SimpleNamespace(client=store)
    ctrl._ensure_document_search_engine = lambda collection=None: ctrl.document_search_engine
    ctrl._choose_checked_media_reference = lambda references: (None, {"reason_code": "NO_MEDIA_REFERENCE"})
    return ctrl, SimpleNamespace(collection_name="corpus_talks", required_payload={"corpus_scope": "talks"})


def test_a_window_that_only_touches_the_passage_does_not_stand_for_it():
    edge = _window(14000, 22000)  # two of the passage's five seconds
    ctrl, scope = _windowed(_WindowStore([(18000, 26000)]))
    pool = [_window(0, 8000), edge, _passage(20000, 25000)]
    found = ctrl._add_spoken_window(pool, scope)
    assert [c["id"] for c in found[3:]] == ["av:talk@00018000-00026000"]
    assert found[3] in arrange_spoken(found, 3)[:3]


def test_the_fuller_of_two_retrieved_windows_is_the_one_played():
    def item(start, end, evidence_kind=None, score=None):
        metadata = {"audio_path": __file__}
        if evidence_kind:
            metadata.update(evidence_kind=evidence_kind, rerank_status="APPLIED")
        suffix = f"#speech{start}" if evidence_kind else f"@{start}"
        return SimpleNamespace(candidate_id="av:talk" + suffix, modality="AUDIO", metadata=metadata,
                               reranker_score=score, start_timestamp=float(start), end_timestamp=float(end))

    evidence = [item(14, 22), item(18, 26), item(20, 25, "speech_transcript", 0.9)]
    assert _asset_window(evidence, "audio").candidate_id == "av:talk@18"


def test_the_window_with_most_of_the_passage_is_read_by_file_and_time():
    ctrl, scope = _windowed(_WindowStore([(12000, 20000), (18000, 26000), (24000, 32000)]))
    pool = [_window(0, 8000), _passage(20000, 25000)]
    found = ctrl._add_spoken_window(pool, scope)
    assert found[:2] == pool and [c["id"] for c in found[2:]] == ["av:talk@00018000-00026000"]
    asked = ctrl.document_search_engine.client.asked[0]
    wanted = asked["scroll_filter"]
    assert asked["collection_name"] == "corpus_talks" and asked["with_vectors"] is False
    assert [c.key for c in wanted.must] == ["corpus_scope", "source_id", "start_timestamp", "end_timestamp"]
    assert [c.key for c in wanted.must_not] == ["evidence_kind"]
    assert (wanted.must[2].range.lt, wanted.must[3].range.gt) == (25.0, 20.0)


@pytest.mark.parametrize("held, read", [((18000, 26000), False), ((14000, 22000), True)])
def test_a_window_the_search_already_returned_is_not_added_twice(held, read):
    ctrl, scope = _windowed(_WindowStore([held]))
    pool = [_window(*held), _passage(20000, 25000)]
    assert ctrl._add_spoken_window(pool, scope) is pool
    assert bool(ctrl.document_search_engine.client.asked) is read  # no read when all of the passage is held


def test_a_failed_window_read_leaves_the_candidates_as_they_were():
    ctrl, scope = _windowed(_WindowStore([], fails=True))
    pool = [_window(0, 8000), _passage(20000, 25000)]
    assert ctrl._add_spoken_window(pool, scope) is pool


# ---------------------------------------------------------------------------
# 6. Questions about spoken words, asked of a recording without speech
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "What did the speaker say?",
    "What password does the narrator announce?",
    "Which flight number was called over the loudspeaker?",
    "What topic is discussed in the recording?",
    "Can you tell me what the man says?",
    "Transcribe this audio.",
    "According to the recording, what time does the shop open?",
    "What is the price, according to the announcement?",
])
def test_questions_that_need_words(question):
    assert asks_for_spoken_words(question)


@pytest.mark.parametrize("question", [
    "What sound can be heard?",
    "What would you say this noise is?",
    "Is anyone speaking?",
    "Are there people talking?",
    "Did the speaker say goodbye?",
    "How many beeps are there?",
    "According to the clip, how many times does it beep?",
    "Which animal is making the noise?",
    "What time of day does this soundscape suggest?",
    "What can be said about the mood?",
])
def test_questions_about_sounds_are_left_to_the_audio_model(question):
    assert not asks_for_spoken_words(question)


def _probe(monkeypatch, speech_seconds):
    monkeypatch.setattr(src.audio, "probe_speech", lambda _path: {"duration": 2.0, "speech_seconds": speech_seconds})


def test_speech_is_checked_only_when_the_recording_stands_alone(monkeypatch):
    _probe(monkeypatch, 0.0)
    alone = [SimpleNamespace(text="")]
    assert speech_evidence("What did they say?", "a.wav", alone)["status"] == "NO_SPEECH_DETECTED"
    assert speech_evidence("What did they say?", "a.wav", alone + [SimpleNamespace(text="hello")]) == {}
    assert speech_evidence("What sound is this?", "a.wav", alone) == {}


def test_a_recording_that_cannot_be_probed_is_treated_as_before(monkeypatch):
    def broken(_path):
        raise RuntimeError("no detector")

    monkeypatch.setattr(src.audio, "probe_speech", broken)
    assert speech_evidence("What did they say?", "a.wav", []) == {"status": "NOT_CHECKED"}


@pytest.mark.parametrize("question, speech_seconds, asked", [
    ("What did the speaker announce?", 0.0, False),
    ("What did the speaker announce?", 1.5, True),
    ("What sound is this?", 0.0, True),
])
def test_the_audio_model_is_not_asked_for_words_that_are_not_there(tmp_path, monkeypatch, question, speech_seconds, asked):
    _probe(monkeypatch, speech_seconds)
    listener = _Listener()
    resp = _controller(tmp_path, minicpm=listener).execute(query=question, audio=str(_wav(tmp_path / "a.wav", 2.0)))
    assert bool(listener.calls) is asked
    if not asked:
        assert _outcome(resp)[0] == "INSUFFICIENT_EVIDENCE" and "No speech was detected" in resp.answer
        assert resp.metrics["speech_evidence"]["status"] == "NO_SPEECH_DETECTED" and not resp.citations


# ---------------------------------------------------------------------------
# 7. What a mixed request was given
# ---------------------------------------------------------------------------

def _delivered(channel, form):
    return SimpleNamespace(metadata={"m15b_channel": channel, "delivered_as": form})


def test_complete_and_partial_delivery_are_told_apart():
    text, frames = _delivered("text", "TEXT"), _delivered("video", "NATIVE_VIDEO")
    assert _modality_delivery(["text", "video"], [text, frames])["status"] == "COMPLETE"
    # A video segment that reached the reader only as its caption did not bring the video.
    partial = _modality_delivery(["text", "video"], [text, _delivered("video", "TEXT")])
    assert (partial["status"], partial["missing"]) == ("PARTIAL", ["video"])
    assert _modality_delivery(["text", "audio"], [text, _delivered("audio", "SPEECH_TEXT")])["missing"] == []
    assert _modality_delivery(["text", "visual"], [text, _delivered("visual", "TEXT")])["missing"] == ["visual"]


def test_partial_delivery_and_unsupported_combinations_are_named():
    assert classify("ANSWERED_SUPPORTED", {"fallbacks": ["MODALITY_NOT_DELIVERED:video"]}) == (
        "ANSWERED", ["MODALITY_NOT_DELIVERED"])
    assert classify("ABSTAINED_NO_EVIDENCE", {"fallbacks": ["UNSUPPORTED_MODALITY_COMBINATION"]}) == (
        "REQUEST_FAILED", ["UNSUPPORTED_MODALITY_COMBINATION"])


def test_an_unsupported_combination_is_not_reported_as_missing_evidence(tmp_path):
    plan = {"requested_modalities": ["audio", "video"], "retrieval_channels": ["audio", "video"]}
    reader = _Reader()
    resp = _controller(tmp_path, reader).execute(query="What happens?", multi_modal_plan=plan)
    assert _outcome(resp)[0] == "REQUEST_FAILED" and not reader.calls


# ---------------------------------------------------------------------------
# 8. The audio and video server's cache limit (the server itself needs a GPU)
# ---------------------------------------------------------------------------

def _server_functions(allocated_gib, reserved_gib):
    tree = ast.parse((REPO / "deploy" / "minicpmo45" / "server.py").read_text(encoding="utf-8"))
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name in ("get_allocator_info", "release_cache_above")]
    emptied = []
    torch = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, empty_cache=lambda: emptied.append(True),
        memory_allocated=lambda: allocated_gib * 1024**3, memory_reserved=lambda: reserved_gib * 1024**3))
    space = {"torch": torch, "Dict": dict}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "server.py", "exec"), space)
    return space, emptied


@pytest.mark.parametrize("limit, reserved, released", [(0, 40, False), (4, 19, False), (4, 25, True)])
def test_the_cache_is_released_only_above_a_set_limit(limit, reserved, released):
    space, emptied = _server_functions(17, reserved)
    assert space["release_cache_above"](limit) is released and bool(emptied) is released
    assert space["get_allocator_info"]()["cached_gib"] == reserved - 17
