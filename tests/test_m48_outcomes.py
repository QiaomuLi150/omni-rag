"""A response says what kind of result it is: answer, abstention, or failure; degraded or not."""

from __future__ import annotations

import pytest

from src.gateway.citations import declines_to_answer
from src.gateway.outcomes import classify
from tests.av_offline_world import ALARM, HUM, VOICE, Recogniser, World, cue, write_wav


@pytest.mark.parametrize("outcome, telemetry, expected", [
    ("ANSWERED_SUPPORTED", {}, "ANSWERED"),
    ("ABSTAINED_NO_EVIDENCE", {"primary_failure_reason": "RETRIEVAL_INSUFFICIENT"}, "INSUFFICIENT_EVIDENCE"),
    ("ABSTAINED_NO_EVIDENCE", {"primary_failure_reason": "RETRIEVAL_INSUFFICIENT",
                               "citation_verifier_status": "OK_MODEL_DECLINED"}, "MODEL_ABSTAINED"),
    ("ABSTAINED_NO_EVIDENCE", {"primary_failure_reason": "UNSUPPORTED_ANSWER"}, "ANSWER_WITHHELD"),
    ("FAILED", {"primary_failure_reason": "MODEL_ERROR"}, "DEPENDENCY_FAILURE"),
    ("FAILED", {"primary_failure_reason": "MODEL_TIMEOUT"}, "DEPENDENCY_FAILURE"),
    ("FAILED", {"primary_failure_reason": "MODEL_ERROR",
                "fallbacks": ["INFERENCE_DISPATCH_FENCED:BUDGET"]}, "REQUEST_FAILED"),
    ("FAILED", {"primary_failure_reason": "INTERNAL_ERROR"}, "REQUEST_FAILED"),
    ("ABSTAINED_NO_EVIDENCE", {"fallbacks": ["RETRIEVAL_CHANNEL_FAILED:audio"]}, "DEPENDENCY_FAILURE"),
])
def test_the_class_follows_the_typed_record(outcome, telemetry, expected):
    assert classify(outcome, telemetry)[0] == expected


def test_an_answer_made_with_a_lesser_step_says_so():
    outcome_class, degradations = classify("ANSWERED_SUPPORTED", {"fallbacks": ["RERANKER_FALLBACK_TO_RRF", "OTHER"]})
    assert (outcome_class, degradations) == ("ANSWERED", ["RERANKER_UNAVAILABLE"])


@pytest.mark.parametrize("answer", [
    "The dock closes at six, but I cannot determine on which day [x:1].",
    "It is a triangle [x:1]. The colour cannot be determined.",
])
def test_a_partial_answer_is_not_an_abstention(answer):
    assert not declines_to_answer(answer)


# -- through the controller ---------------------------------------------------------------------

@pytest.fixture
def world(tmp_path):
    built = World(tmp_path)
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "talk.wav", 6.0, VOICE)
    write_wav(source / "alarm.wav", 6.0, ALARM)
    write_wav(source / "hum.wav", 6.0, HUM)
    built.build("proto_audio_site", "audio", source, Recogniser({"talk.wav": [cue(1.0, 1.8, "Gate seven")]}))
    yield built
    built.client.close()


def ask(world, monkeypatch, query="alarm beeping", **reader):
    for name, value in reader.items():
        monkeypatch.setattr(world.reader, name, value)
    response = world.controller(monkeypatch).execute(query=query, corpus_scope="proto_audio_site")
    return response, classify(response.outcome.value, response.metrics)


def test_a_reader_outage_is_a_dependency_failure(world, monkeypatch):
    def down(*_args, **_kwargs):
        raise ConnectionError("reader is down")

    response, (outcome_class, _) = ask(world, monkeypatch, generate_audio=down)

    assert (outcome_class, response.outcome.value) == ("DEPENDENCY_FAILURE", "FAILED")


def test_an_empty_reply_is_a_dependency_failure(world, monkeypatch):
    response, (outcome_class, _) = ask(world, monkeypatch, generate_audio=lambda *a, **k: {"text": "  "})

    assert outcome_class == "DEPENDENCY_FAILURE" and response.outcome.value == "FAILED"


def test_a_refusal_is_a_model_abstention_and_an_uncited_claim_is_withheld(world, monkeypatch):
    _, (declined, _) = ask(world, monkeypatch,
                           generate_audio=lambda *a, **k: {"text": "Sorry, I can't answer that from the audio."})
    _, (uncited, _) = ask(world, monkeypatch, generate_audio=lambda *a, **k: {"text": "It is a siren."})

    assert (declined, uncited) == ("MODEL_ABSTAINED", "ANSWER_WITHHELD")


def test_a_two_word_utterance_reaches_the_reader(world, monkeypatch):
    response, (outcome_class, _) = ask(world, monkeypatch, query="gate seven")

    (call,) = world.reader.calls
    assert "Gate seven" in call["prompt"] and outcome_class == "ANSWERED"
    assert "SPEECH_TEXT" in [row["form"] for row in response.metrics["media_delivery"]["reader_inputs"]]


def test_an_answer_records_what_each_item_was_given_as_and_an_abstention_names_nothing(world, monkeypatch):
    response, _ = ask(world, monkeypatch, query="gate seven")
    assert {item.metadata.get("delivered_as") for item in response.evidence} - {None} == {"NATIVE_AUDIO", "SPEECH_TEXT"}

    declined, _ = ask(world, monkeypatch, query="gate seven",
                      generate_audio=lambda *a, **k: {"text": "I cannot determine that."})
    assert declined.evidence == []
