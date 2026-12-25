"""The input matrix: for every combination x answer_mode x capability state, either every attached kind is used or the request is rejected with a typed error."""

import itertools

import pytest

from src.gateway import omni_inputs as oi

CAPS = [oi.OmniCapabilities(False, False), oi.OmniCapabilities(True, False), oi.OmniCapabilities(True, True), oi.OmniCapabilities(True, True, clip_available=False)]


def test_nothing_is_silently_dropped_over_the_whole_matrix():
    seen_plans = seen_rejections = 0
    for attached in oi.all_combinations():
        for mode, caps, allow, offset in itertools.product(oi.ANSWER_MODES, CAPS, (False, True), (None, 0)):
            try:
                plan = oi.plan_inputs(attached, mode, caps, allow, offset)
            except oi.InputRejected as e:
                seen_rejections += 1
                assert e.status in (422, 503) and e.error_code in (oi.UNSUPPORTED_INPUT_COMBINATION, oi.INPUT_NOT_USABLE, oi.AV_JOINT_UNAVAILABLE)
                assert set(e.attached) == set(attached)
                continue
            seen_plans += 1
            assert set(plan.used) == set(attached) and all(plan.used[k] for k in attached), (attached, mode, caps)
            assert plan.mode in oi.MODES and plan.to_telemetry()["used"] == plan.used
            assert plan.genuine_av == (plan.mode == "AV_JOINT")
            assert (plan.mode == "TF_FALLBACK") == bool(plan.fallback_reason), "a fallback always says why; nothing else carries a reason"
    assert seen_plans > 100 and seen_rejections > 50


def test_fallback_is_never_labelled_as_joint_and_av_without_validation_is_503_unless_allowed():
    caps = oi.OmniCapabilities(av_joint_validated=False, minicpmo_available=True)
    with pytest.raises(oi.InputRejected) as e:
        oi.plan_inputs(["video"], "av", caps)
    assert e.value.status == 503 and e.value.error_code == oi.AV_JOINT_UNAVAILABLE and e.value.modes_that_could == ["TF_FALLBACK"]
    plan = oi.plan_inputs(["video"], "av", caps, allow_fallback=True)
    assert plan.mode == "TF_FALLBACK" and not plan.genuine_av and "not validated" in plan.fallback_reason
    ready = oi.plan_inputs(["video"], "av", oi.OmniCapabilities(True, True))
    assert ready.mode == "AV_JOINT" and ready.genuine_av and ready.fallback_reason is None
    busy = oi.plan_inputs(["video"], "auto", oi.OmniCapabilities(True, False))
    assert busy.mode == "TF_FALLBACK" and "busy" in busy.fallback_reason


def test_text_mode_cannot_take_an_image_and_the_error_names_what_could():
    with pytest.raises(oi.InputRejected) as e:
        oi.plan_inputs(["image"], "text")
    assert e.value.status == 422 and e.value.unusable == ["image"] and "TV" in e.value.modes_that_could
    with pytest.raises(oi.InputRejected) as e:
        oi.plan_inputs(["image", "audio"], "text")
    assert e.value.error_code == oi.UNSUPPORTED_INPUT_COMBINATION and e.value.unusable == ["image"]


def test_separate_audio_with_video_needs_an_offset_and_auto_picks_the_obvious_mode():
    with pytest.raises(oi.InputRejected) as e:
        oi.plan_inputs(["audio", "video"], "auto")
    assert e.value.unusable == ["audio"] and "audio_offset_ms" in str(e.value)
    assert oi.plan_inputs(["audio", "video"], "auto", audio_offset_ms=120).used["audio"]
    assert oi.plan_inputs([], "auto").mode == "T" and oi.plan_inputs(["image"], "auto").mode == "TV" and oi.plan_inputs(["audio"], "auto").mode == "T"
    assert oi.plan_inputs(["image", "audio"], "auto").used == {"image": ["image_query_vector", "visual_evidence"], "audio": ["asr_text"]}
    with pytest.raises(oi.InputRejected):
        oi.plan_inputs(["image"], "bogus")


def test_asr_failure_is_a_422_and_strict_legacy_rejects_ignored_media_only_when_asked():
    plan = oi.plan_inputs(["audio"], "auto")
    with pytest.raises(oi.InputRejected) as e:
        oi.check_asr(plan, "   ")
    assert e.value.error_code == oi.AUDIO_NOT_PROCESSABLE
    oi.check_asr(plan, "hello")
    oi.check_asr(plan, "", speech_expected=False)
    oi.check_strict_legacy(["image", "audio"], ["image"], strict=False)            # v0.4.9 behaviour: unchanged
    with pytest.raises(oi.InputRejected) as e:
        oi.check_strict_legacy(["image", "audio"], ["image"], strict=True)
    assert e.value.unusable == ["audio"]
