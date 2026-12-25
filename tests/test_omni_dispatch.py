"""WP2: the decision table. Every attachment combination either reaches a backend that takes it or is rejected with a typed error naming it; no option is dropped."""

import itertools

import pytest

from src.gateway import omni_inputs as oi
from src.omni import dispatch as dp

KINDS = oi.KINDS


def q(**kw):
    kw.setdefault("query", "what is a hash table?")
    return dp.OmniQuery(**kw)


def attach(*kinds):
    return {k: f"{k}-payload" for k in kinds}


def reject(**kw):
    with pytest.raises(oi.InputRejected) as e:
        dp.decide(q(**kw))
    return e.value


def test_defaults_and_rules():
    d = dp.decide(q())
    assert (d.backend, d.rule, d.input_handling, d.attached) == ("live", "R2", "none", [])
    assert dp.decide(q(lectures=[])).backend == "lecture" and dp.decide(q(lectures=[])).rule == "R1", "an empty list selects the lecture backend (all served lectures)"
    assert dp.decide(q(backend="lecture")).backend == "lecture"
    assert dp.decide(q(backend="live")).reason == "backend=live"
    assert dp.decide(q(corpus_scope="nfcorpus_dev")).reason.startswith("live-only fields corpus_scope")
    t = dp.decide(q(**attach("image"))).to_dict()
    assert t["single_backend"] is True and t["planner"].endswith("plan_inputs") and "not in this field" in t["planner_note"] and t["planned"]["attached"] == ["image"]


def test_the_query_text_never_chooses_the_backend():
    assert dp.decide(q(query="In lecture 15, what does the lecturer say about the lecture notes?")).backend == "live"


@pytest.mark.parametrize("fields", [{"corpus_scope": "x"}, {"document_ids": ["d"]}, {"filters": {"a": 1}}, {"source_context": {"table": []}}, {"retrieval_only": True}, {"request_options": {"retrieval_k": 5}}])
def test_a_lecture_target_with_a_live_only_field_is_a_conflict_not_a_silent_drop(fields):
    e = reject(lectures=["l"], **fields)
    assert e.error_code == dp.CONFLICTING_TARGETS and e.status == 422 and list(fields)[0] in e.to_dict()["live_only_fields"]
    assert reject(backend="lecture", **fields).error_code == dp.CONFLICTING_TARGETS


def test_backend_live_with_lectures_conflicts_and_an_unknown_backend_is_rejected():
    assert reject(backend="live", lectures=["l"]).error_code == dp.CONFLICTING_TARGETS
    assert reject(backend="both").error_code == dp.UNSUPPORTED_OPTION


@pytest.mark.parametrize("kinds", [c for r in range(0, 4) for c in itertools.combinations(KINDS, r)], ids=lambda c: "+".join(c) or "text")
@pytest.mark.parametrize("target", ["live", "lecture"])
def test_every_attachment_combination_is_served_whole_or_rejected_by_name(kinds, target):
    kw = dict(attach(*kinds), **({"lectures": ["l"]} if target == "lecture" else {}))
    accepts = {t for t in dp.V0_ACCEPTS[target]}
    try:
        d = dp.decide(q(**kw))
    except oi.InputRejected as e:
        assert e.status in (422, 503) and set(e.attached) == set(kinds)
        if kinds == ("audio", "video"):
            assert e.error_code == oi.UNSUPPORTED_INPUT_COMBINATION                     # the planner's own rule: a separate audio file needs audio_offset_ms
        elif "audio" in kinds and "video" in kinds:
            assert e.error_code == oi.UNSUPPORTED_INPUT_COMBINATION
        else:
            assert tuple(kinds) not in accepts and e.unusable, "a rejected request names what it cannot use"
        return
    assert d.backend == target and tuple(kinds) in accepts and d.attached == list(kinds), "nothing is dropped: the whole attachment set is accepted as sent"
    assert d.input_handling == ("none" if not kinds else "single_verified")


def test_lecture_takes_one_image_only_live_takes_one_of_any():
    for k in ("audio", "video"):
        e = reject(lectures=["l"], **attach(k))
        assert e.error_code == oi.INPUT_NOT_USABLE and e.unusable == [k] and "lecture backend does not take" in str(e)
    for k in KINDS:
        assert dp.decide(q(**attach(k))).input_handling == "single_verified"
    e = reject(**attach("image", "audio"))
    assert e.error_code == oi.UNSUPPORTED_INPUT_COMBINATION and e.unusable == ["image", "audio"] and "experimental_mixed=true" in str(e)
    assert reject(lectures=["l"], **attach("image", "audio")).error_code == oi.UNSUPPORTED_INPUT_COMBINATION


def test_planner_errors_come_through_typed():
    assert reject(answer_mode="bogus").error_code == oi.INPUT_NOT_USABLE
    e = reject(answer_mode="av", **attach("video"))
    assert (e.status, e.error_code) == (503, oi.AV_JOINT_UNAVAILABLE), "v0 never plans a joint audio-video answer"
    assert reject(**attach("audio", "video")).error_code == oi.UNSUPPORTED_INPUT_COMBINATION
    assert reject(answer_mode="text", **attach("image")).error_code == oi.INPUT_NOT_USABLE


def test_planned_but_unexecutable_options_are_rejected_not_ignored():
    e = reject(answer_mode="visual", **attach("image"))
    assert e.error_code == dp.UNSUPPORTED_OPTION and e.to_dict()["field"] == "answer_mode" and e.to_dict()["planned"]["mode"] == "TV"
    assert reject(answer_mode="av", allow_fallback=True, **attach("video")).error_code == dp.UNSUPPORTED_OPTION
    assert reject(allow_fallback=True).to_dict()["field"] == "allow_fallback"
    e = reject(audio_offset_ms=0, **attach("audio", "video"))
    assert e.error_code == dp.UNSUPPORTED_OPTION and e.to_dict()["field"] == "audio_offset_ms"
    assert reject(audio_offset_ms=5).to_dict()["field"] == "audio_offset_ms"


def test_experimental_mixed_is_a_labelled_probe_on_the_live_backend_only():
    d = dp.decide(q(experimental_mixed=True, **attach("image", "audio")))
    assert d.backend == "live" and d.input_handling == "mixed_forwarded_unverified" and d.attached == ["image", "audio"] and "NOT verified" in d.notes[0]
    assert dp.decide(q(experimental_mixed=True, **attach("image", "video"))).input_handling == "mixed_forwarded_unverified"
    assert reject(experimental_mixed=True, lectures=["l"], **attach("image", "audio")).error_code == oi.UNSUPPORTED_INPUT_COMBINATION
    assert reject(experimental_mixed=True, **attach("audio", "video")).error_code == oi.UNSUPPORTED_INPUT_COMBINATION, "the planner still needs audio_offset_ms, which v0 cannot use"
    assert "no effect" in dp.decide(q(experimental_mixed=True, **attach("image"))).notes[0]


def test_blank_attachment_strings_count_as_absent_and_whitespace_does_not():
    assert dp.decide(q(image="", audio="  ")).attached == []
    assert dp.decide(q(image="x")).attached == ["image"]


def test_catalogue_source_binding_is_explicitly_multi_av_only_and_never_treated_as_a_path_or_attachment():
    av = [{"channel": "av", "corpus": "synth"}]
    d = dp.decide(q(channels=av, source_id="av:asset", segment_id="av:asset@00000000-00001000"))
    assert d.backend == "multi" and d.rule == "R0"
    assert reject(source_id="av:asset").error_code == dp.UNSUPPORTED_OPTION
    assert reject(channels=[{"channel": "document", "corpus_scope": "notes"}], source_id="av:asset").error_code == "SOURCE_BINDING_REQUIRES_ONE_AV"
    assert reject(channels=[{"channel": "av", "corpus": "synth"}, {"channel": "document", "corpus_scope": "notes"}], source_id="av:asset").error_code == "SOURCE_BINDING_REQUIRES_ONE_AV"
    assert reject(channels=av, source_id="av:asset", audio="uploaded-audio").error_code == "SOURCE_BINDING_ATTACHMENT_CONFLICT"
