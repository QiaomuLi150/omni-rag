"""M14-J deterministic audio QA contracts; no model or shared service calls."""

from __future__ import annotations

import wave

from src.omni import question_obs
from src.omni.av_observer import AVObserver
from src.omni.audio_qa_grading import grade_audio_answer
from src.omni.claims import assess
from src.omni.grounding import ground_answer


def test_m14j_classifier_adds_tasks_without_changing_m9_request_strata():
    assert question_obs.task_type("Did the engine eventually stop?") == "temporal"
    assert question_obs.task_type("Are people talking?") == "binary_event"
    assert question_obs.task_type("What kind of animal is making the high pitch noises?") == "sound_identification"
    assert question_obs.task_type("What is the car doing?") == "action"
    assert question_obs.request_type("What kind of animal is making the high pitch noises?") == "general"
    assert question_obs.request_type("What is the car doing?") == "action"


def test_m14j_ambiguous_yes_no_question_keeps_descriptive_fallback():
    assert question_obs.task_type("Is the recording interesting?") == "general"
    descriptive = "Describe this audio excerpt."
    built = question_obs.build_prompt("question_aware", "Is the recording interesting?", 8, descriptive)
    assert built == {"prompt": descriptive, "request_type": "general", "prompt_mode": "describe_audio"}


def test_m14j_prompts_preserve_the_full_question_and_use_one_task_branch():
    q = "What kind of animal is making the high-pitched noises at the end?"
    built = question_obs.build_prompt("question_aware", q, 8, "original descriptive prompt")
    assert built["request_type"] == "sound_identification"
    assert built["prompt_mode"] == "sound_audio"
    assert q in built["prompt"] and "do not copy" in built["prompt"]


def test_m14j_actual_observer_route_uses_question_conditioned_fake_provider(tmp_path):
    audio_path = tmp_path / "fixture.wav"
    with wave.open(str(audio_path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 16000)

    calls = []

    def fake_provider(prompt, audio_b64):
        calls.append((prompt, audio_b64))
        return "- Heard: a voice\n- Heard: answer: yes"

    observer = AVObserver(
        {},
        lambda: None,
        audio_transport=fake_provider,
        observation_mode="question_aware",
        workdir_base=str(tmp_path),
    )
    result = observer.observe_file(
        str(audio_path),
        kind="audio",
        question="Are people talking?",
        timeout_s=10,
        label="m14j-fake",
        max_total_s=10,
    )

    assert len(calls) == 1
    assert "Are people talking?" in calls[0][0]
    assert result.prompt_mode == "binary_audio"
    assert result.question_result["answer"] == "yes"
    assert result.model_calls == 1


def test_m14j_binary_parser_requires_an_explicit_answer_line():
    assert question_obs.parse_result("- Heard: a person may be talking", "binary_event")["status"] == "descriptive_only"
    yes = question_obs.parse_result("- Heard: voices\n- Heard: answer: yes", "binary_event")
    assert (yes["status"], yes["answer"], yes["verified"]) == ("reported", "yes", False)
    uncertain = question_obs.parse_result("- Heard: voices\n- Heard: answer: uncertain", "binary_event")
    assert uncertain["status"] == "uncertain" and uncertain["answer"] is None


def test_m14j_temporal_parser_accepts_binary_or_relation_but_never_question_text():
    assert question_obs.parse_result("- Heard: answer: yes", "temporal")["answer"] == "yes"
    assert question_obs.parse_result("- Heard: answer: engine before horn", "temporal")["answer"] == "before"
    assert question_obs.parse_result("- Heard: engine and horn", "temporal")["status"] == "descriptive_only"


def test_m14j_native_sound_grading_ignores_unconditioned_description():
    result = grade_audio_answer("sound_identification", "- Heard: a birdlike sound\n- Heard: answer: bird", ["bird"], native=True)
    assert result["verdict"] == "CORRECT_EXPLICIT" and result["grader_version"] == "m14-j-category-grader-1"
    vague = grade_audio_answer("sound_identification", "- Heard: birdlike sound", ["bird"], native=True)
    assert vague["verdict"] == "UNGRADABLE"


def test_m14j_binary_grading_preserves_polarity_and_abstention():
    assert grade_audio_answer("binary_event", "Answer: yes", ["yes"])["verdict"] == "CORRECT_EXPLICIT"
    assert grade_audio_answer("binary_event", "Answer: no", ["yes"])["verdict"] == "INCORRECT_EXPLICIT"
    assert grade_audio_answer("binary_event", "Answer: yes, not no", ["yes"])["verdict"] == "UNGRADABLE"
    assert grade_audio_answer("binary_event", "Answer: uncertain", ["yes"])["verdict"] == "ABSTAINED"


def test_m14j_open_grading_does_not_credit_synonyms_or_negated_aliases():
    assert grade_audio_answer("sound_identification", "Answer: bird", ["bird"])["verdict"] == "CORRECT_EXPLICIT"
    assert grade_audio_answer("sound_identification", "Answer: avian", ["bird"])["verdict"] == "UNGRADABLE"
    assert grade_audio_answer("sound_identification", "Answer: not a bird", ["bird"])["verdict"] == "UNGRADABLE"


def test_m14j_invalid_citation_cleanup_cannot_promote_an_unsupported_claim():
    delivered = {"obs:audio": {"text": "a steady hum", "channel": "av", "origin": "model_derived", "kind": "heard"}}
    result = ground_answer("The sound is a trumpet [obs:missing].", "what is heard?", delivered)
    assert result["claims"][0]["status"] == "invalid_citation"
    assert result["claims"][0]["keep"] is False
    assert "trumpet" not in result["kept_answer"]


def test_m14j_unknown_diagnostics_do_not_promote_model_observations():
    delivered = {"obs:audio": {"text": "a machine hum", "channel": "av", "origin": "model_derived", "kind": "heard"}}
    result = ground_answer("The recording contains a machine hum [obs:audio].", "what is heard?", delivered)
    claim = assess(result, delivered)["claims"][0]
    assert claim["status"] == "model_observation" and result["semantic_verification"] == "not_performed"
    assert claim["can_assert_as_fact"] is False
