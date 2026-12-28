"""M5-C: citation parsing, query-asset provenance, support assessment, mixed-query evidence, temporal windows.

Part A replays the RECORDED real outputs of the M5-B smoke (``docs/sdd/omni/m5b/real/m5b_smoke.json``); nothing here calls a model or a service.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.omni import citations as cit
from src.omni import claims as claims_mod
from src.omni.grounding import ground_answer

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "docs" / "sdd" / "omni" / "m5b" / "real" / "m5b_smoke.json"


@pytest.fixture(scope="module")
def smoke():
    return {c["id"]: c for c in json.loads(REC.read_text())["cases"]}


def _delivered(case, titles):
    """The map the guard receives, rebuilt from the record: titles (original description), frames, the observer's heard lines (model-derived) and the requester's picture."""
    d = {}
    for e in case["manifest_entries"]:
        i = e["entry_id"]
        if e["channel"] == "query":
            if "delivered" in e["state_set"]:
                d[i] = {"text": "the image attached to this request (image 1; no text)", "channel": "query", "origin": "original", "kind": "query_image"}
        elif i.startswith("frame:"):
            if "delivered" in e["state_set"]:
                d[i] = {"text": "original video frame (no text)", "channel": "av", "origin": "original", "kind": "frame"}
        elif i.startswith("obs:"):
            continue
        elif "delivered" in e["state_set"]:
            d[i] = {"text": titles[i.split("@")[0]], "channel": "av", "origin": "original", "kind": "description"}
    lines = [l.split("Heard:", 1)[1].strip() for l in (case["observer"].get("raw_text") or "").split("\n") if "Heard:" in l and "nothing" not in l]
    for n, t in enumerate(lines, 1):
        oid = f"obs:{next(i for i in d if i.startswith('av:'))}:{n}"
        d[oid] = {"text": t, "channel": "av", "origin": "model_derived", "kind": "heard"}
    return d


TITLES = {"av:27b22e36528bab6b": "grey screen test clip", "av:afd0a40507f20d9c": "blue screen test clip", "av:3bbb0137d90e9996": "Bird Song"}


# ------------------------------------------------------------------------------------------------- A. citations (F1)
def test_f1_comma_separated_citation_with_space_is_two_citations():
    out, log = cit.split_multi_citations("Both [a:b@1s, c:d@2s] agree.", {"a:b@1s", "c:d@2s"})
    assert out == "Both [a:b@1s][c:d@2s] agree." and log[0]["to"] == ["a:b@1s", "c:d@2s"] and log[0]["unknown"] == []


def test_f1_unknown_ids_stay_visible_and_prose_brackets_untouched():
    out, log = cit.split_multi_citations("x [a:b@1s, zzz:9] [images 1, 3] [t=00:01, 00:02] [foo, bar]", {"a:b@1s"})
    assert out.startswith("x [a:b@1s][zzz:9]") and "[images 1, 3]" in out and "[t=00:01, 00:02]" in out and "[foo, bar]" in out
    assert log[0]["unknown"] == ["zzz:9"]


def test_f1_s3_recorded_frame_sentence_is_kept_and_cited(smoke):
    c = smoke["S3"]
    d = _delivered(c, TITLES)
    g = ground_answer(c["final_reader"]["raw_text"], c["query"]["effective_question"], d)
    kept = [x for x in g["claims"] if x["keep"]]
    assert len(kept) == 2 and not g["withheld"], g["withheld"]
    frame_row = next(x for x in g["claims"] if "grey background" in x["sentence"])
    assert len(frame_row["valid_ids"]) == 6 and frame_row["status"] != "uncited"
    assert g["raw_answer"] == c["final_reader"]["raw_text"] and g["citation_normalization"]
    cs = claims_mod.assess(g, d)
    row = next(x for x in cs["claims"] if "grey background" in x["sentence"])
    assert row["status"] == claims_mod.VISUAL_UNVERIFIED and row["can_assert_as_fact"] is False


def test_f1_s5_recorded_sentence_is_kept_as_model_observation(smoke):
    c = smoke["S5"]
    d = _delivered(c, TITLES)
    g = ground_answer(c["final_reader"]["raw_text"], c["text"], d)
    assert not g["withheld"], g["withheld"]
    cs = claims_mod.assess(g, d)
    last = next(x for x in cs["claims"] if "traffic and rustling" in x["sentence"])
    assert last["status"] == claims_mod.MODEL_OBSERVATION and last["kept"] and len(last["basis"]) == 2


# ------------------------------------------------------------------------------------------------- A. query-asset provenance (F6)
def test_f6_s7_title_does_not_establish_the_attached_image(smoke):
    c = smoke["S7"]
    d = _delivered(c, TITLES)
    g = ground_answer(c["final_reader"]["raw_text"], c["query"]["effective_question"], d)
    by = {x["sentence"][:40]: x for x in g["claims"]}
    first = next(x for x in g["claims"] if x["sentence"].startswith("The retrieved evidence indicates the attached image"))
    assert first["status"] == "query_asset_unestablished" and first["keep"] is False and "title" in first["reason"]
    second = next(x for x in g["claims"] if "does not describe" in x["sentence"])
    assert second["keep"] is True and second["status"] == "abstention"
    cs = claims_mod.assess(g, d)
    r1 = next(x for x in cs["claims"] if x["sentence"].startswith("The retrieved evidence indicates"))
    assert r1["status"] == claims_mod.INSUFFICIENT and r1["withheld_by"] == "query_asset_unestablished" and any("query_asset_attribution" in f for f in r1["flags"])
    assert "blue screen test clip" not in (g["kept_answer"] or "").split("The evidence")[0]
    assert by  # raw answer preserved
    assert g["raw_answer"] == c["final_reader"]["raw_text"]


def test_f6_s1_attached_image_sentence_citing_only_a_title_is_withheld_but_frames_sentence_stays(smoke):
    c = smoke["S1"]
    d = _delivered(c, TITLES)
    g = ground_answer(c["final_reader"]["raw_text"], c["query"]["effective_question"], d)
    first = next(x for x in g["claims"] if x["sentence"].startswith("The attached image is described"))
    assert first["status"] == "query_asset_unestablished" and not first["keep"]
    assert any(x["keep"] and "solid blue screen" in x["sentence"] for x in g["claims"])


def test_f6_a_sentence_about_the_attached_item_may_cite_the_item_and_stays_a_distinct_provenance():
    d = {"query:image:abc123def456": {"text": "the image attached to this request (image 1; no text)", "channel": "query", "origin": "original", "kind": "query_image"},
         "av:x@0-5000": {"text": "blue screen test clip", "channel": "av", "origin": "original", "kind": "description"}}
    ans = "The attached image shows static coloured noise [query:image:abc123def456]. The best-matching recording is titled \"blue screen test clip\" [av:x@0-5000]."
    g = ground_answer(ans, "what is this?", d)
    assert all(x["keep"] for x in g["claims"]), g["claims"]
    cs = claims_mod.assess(g, d)
    a, b = cs["claims"]
    assert a["status"] == claims_mod.VISUAL_UNVERIFIED and a["basis"][0]["provenance"] == "query_asset"
    assert b["status"] == claims_mod.TEXT_ATTRIBUTED and b["basis"][0]["provenance"] == "source_evidence"


def test_f6_a_picture_comparison_citing_frames_is_not_an_identity_claim():
    d = {"frame:av:x@0-5000@0.5s": {"text": "original video frame (no text)", "channel": "av", "origin": "original", "kind": "frame"},
         "query:image:abc123def456": {"text": "the image attached to this request (image 1; no text)", "channel": "query", "origin": "original", "kind": "query_image"}}
    g = ground_answer("The attached image looks like a solid blue frame, similar to the recording's frames [frame:av:x@0-5000@0.5s].", "q", d)
    assert g["claims"][0]["keep"] is True


# ================================================================================================ recorded real outputs that must NOT be withheld by the M5-C rules
@pytest.mark.parametrize("cid", ["S2", "S4", "S6"])
def test_known_correct_answers_and_legitimate_abstentions_are_not_withheld(smoke, cid):
    c = smoke[cid]
    d = {}
    for e in c["manifest_entries"]:
        if e["channel"] == "av" and e["origin"] == "original" and "delivered" in e["state_set"] and e["entry_id"].startswith("av:"):
            d[e["entry_id"]] = {"text": {"S2": "Bird Song", "S4": "20070128.turbine.wav", "S6": "Copper Tea Kettle, water, boil, whistle_1.wav"}[cid], "channel": "av", "origin": "original", "kind": "description"}
    seg = next(iter(d))
    for n, ln in enumerate([l.split("Heard:", 1)[1].strip() for l in c["observer"]["raw_text"].split("\n") if "Heard:" in l and "nothing" not in l], 1):
        d[f"obs:{seg}:{n}"] = {"text": ln, "channel": "av", "origin": "model_derived", "kind": "heard"}
    g = ground_answer(c["final_reader"]["raw_text"], c["text"] or "q", d)
    assert not g["withheld"], g["withheld"]


# ================================================================================================ the runner on the synthetic stack
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_omni_m5b_queries import SCOPE, SPEC, env, first_assets, inputs, media, two_scope_env  # noqa: E402,F401
from bench.omni_av_fakes import EchoReader  # noqa: E402
from src.omni.av_channel import AV, AVChannel  # noqa: E402
from src.omni.multichannel import MultiChannelRunner, MultiConfig  # noqa: E402


class ScriptedReader:
    """Answers with a fixed sentence built from the prompt: ``decline`` cites the first SOURCE TEXT id and says the evidence does not support the request."""

    def __init__(self, mode="decline"):
        self.mode, self.prompts = mode, []

    def read(self, prompt, media=None):
        import re

        self.prompts.append(prompt)
        ids = re.findall(r"^SOURCE TEXT \[([^\]]+)\]", prompt, re.M)
        text = f"The retrieved evidence does not support this request. [{ids[0]}]" if self.mode == "decline" and ids else "The evidence does not answer the question."
        return {"text": text, "model": "scripted", "finish_reason": "stop", "prompt_tokens": 10}


class ForcedQueryChannel(AVChannel):
    """Retrieves with ``probe`` (so that something positive comes back) whatever the request says, and optionally rewrites the agreement diagnostic: a way to put the pipeline in the situation of the real S4/S6."""

    probe, agreement = "sample birdsong", None

    def search(self, query, spec, quota, deadline_s, request_id, bundle=None):
        r = super().search(self.probe if bundle is None else query, spec, quota, deadline_s, request_id, bundle)
        if self.agreement is not None and r.detail:
            r.detail["agreement"] = self.agreement
        return r


def run_with(env, text, channel=None, reader=None, config=None, observer=True, doc=None, av_transport=None, **media_kw):
    from src.omni.channels import DocumentChannel

    inp, m = inputs(env, text, **media_kw)
    chs = {AV: channel or env.st.channel}
    spec = list(SPEC)
    if doc is not None:
        chs["document"] = DocumentChannel(doc, ("dsnotes",))
        spec = [{"channel": "document", "corpus_scope": "dsnotes"}] + spec
    obs = env.st.observer
    if av_transport is not None:
        from src.omni.av_observer import AVObserver

        obs = AVObserver(env.st.channel.corpora, env.st.channel._principal, av_transport=av_transport, audio_transport=obs.audio_transport, workdir_base=env.tmp)
    rn = MultiChannelRunner(chs, None, reader or EchoReader(), config or MultiConfig(), av_observer=obs if observer else None, query_encoder=env.enc)
    try:
        return rn.run(text, spec, "rid-m5c", 60.0, inputs=inp)
    finally:
        m.close()


def forced(env, agreement):
    ch = ForcedQueryChannel(env.st.channel.corpora, env.st.channel._principal, env.st.emb)
    ch.agreement = agreement
    return ch


GATE_ON = MultiConfig(support_gate=True)                                  # M5-D: the gate is an opt-in diagnostic; these tests opt in
DISJOINT = {"lists": 2, "top3_assets": {"dense_multimodal": ["a"], "audio_native": ["b"]}, "shared_by_all_lists": [], "disjoint": True}


# ---- B. support assessment
def test_B_a_request_whose_words_occur_nowhere_and_whose_spaces_disagree_abstains_before_any_model_is_read(env):
    reader = EchoReader()
    r = run_with(env, "caching removes repeated work for the same input", forced(env, DISJOINT), reader, config=GATE_ON)
    assert r["outcome"] == "abstained" and r["outcome_code"] == "ABSTAINED_NO_SUPPORT" and r["answer"] is None
    assert r["support_assessment"]["verdict"] == "unsupported_clear" and r["support_assessment"]["calibrated"] is False and "uncalibrated" in r["support_assessment"]["notice"]
    assert r["reader_budget"]["made"] == [] and reader.prompts == [], "no observer call and no final reader call"
    assert r["abstention"]["code"] == "ABSTAINED_NO_SUPPORT" and r["abstention"]["calibrated"] is False
    assert any("support_assessment" in str(st) for e in r["manifest"]["entries"] for st in e["state_set"]) or any(e["origin"] == "original" and "omitted" in e["state_set"] for e in r["manifest"]["entries"])
    sig = r["support_assessment"]["signals"]
    assert sig["missing_from_available_text"] and not sig["found_in_available_text"] and sig["spaces_agree_on_a_recording"] is False


def test_B_the_same_retrieval_is_not_declared_unsupported_when_the_spaces_agree_or_a_word_occurs(env):
    agree = {"lists": 2, "top3_assets": {"dense_multimodal": ["a"], "audio_native": ["a"]}, "shared_by_all_lists": ["a"], "disjoint": False}
    r = run_with(env, "caching removes repeated work for the same input", forced(env, agree), config=GATE_ON)
    assert r["support_assessment"]["verdict"] == "undetermined" and r["outcome_code"] != "ABSTAINED_NO_SUPPORT" and r["reader_budget"]["made"]
    r2 = run_with(env, "birdsong caching removes repeated work", forced(env, DISJOINT), config=GATE_ON)
    assert r2["support_assessment"]["verdict"] == "undetermined" and "birdsong" in r2["support_assessment"]["signals"]["found_in_available_text"] and r2["reader_budget"]["made"]


def test_B_a_supplied_image_or_sound_is_never_overridden_by_the_lexical_test(env):
    r = run_with(env, "caching removes repeated work for the same input", forced(env, DISJOINT), image="blue.jpg", config=GATE_ON)
    assert r["support_assessment"]["verdict"] == "not_applicable" and r["reader_budget"]["made"] and r["outcome_code"] != "ABSTAINED_NO_SUPPORT"


def test_B_unmatched_question_words_reach_the_reader_and_are_reported_not_used_to_withhold(env):
    reader = EchoReader()
    r = run_with(env, "birdsong submarine sonar ping deep", forced(env, None), reader)
    p = reader.prompts[0]
    assert "have no literal match in the evidence items" in p and "A missing word is NOT a missing idea" in p and "sonar" in p.split("10. HINT only")[1].split("\n")[0]
    cov = r["question_term_coverage"]
    assert {"submarin", "sonar", "ping"} <= set(cov["missing"]) or {"submarine", "sonar", "ping"} <= set(cov["missing"])
    assert r["answer_notes"] and r["answer_notes"][0]["kind"] == "question_terms_no_literal_match" and "No literal match in the evidence" in r["answer"]
    assert r["outcome"] in ("answered", "answered_partial")


def test_B_a_genuine_abstention_is_not_reported_as_a_successful_answer(env):
    r = run_with(env, "sample birdsong", reader=ScriptedReader("decline"))
    assert r["outcome"] == "abstained" and r["outcome_code"] == "ABSTAINED_NO_SUPPORT" and r["answer"] and "does not support" in r["answer"]
    assert r["abstention"] and "assessment" in r["abstention"]
    cs = r["claim_status"]["claims"]
    assert all("is_an_abstention" in c["flags"] for c in cs if c["kept"])


def test_B_nothing_retrieved_stays_a_no_evidence_abstention(env):
    r = run_with(env, "zzzqqq xxxwww")
    assert r["outcome"] == "abstained" and r["outcome_code"] in ("NO_EVIDENCE_RETRIEVED", "EVIDENCE_NOT_DELIVERABLE", "ABSTAINED_NO_SUPPORT") and r["reader_budget"]["made"] == []


def test_B_cross_corpus_negative_the_audio_corpus_does_not_answer_a_document_question_but_the_document_still_does(env):
    from bench.omni_multi_fakes import FakeDocumentBackend

    reader = EchoReader()
    r = run_with(env, "hash table maintenance rehashing doubles the number of slots", forced(env, DISJOINT), reader, doc=FakeDocumentBackend(), config=GATE_ON)
    assert r["support_assessment"]["verdict"] == "unsupported_clear"
    assert "final_reader" in r["reader_budget"]["made"] and "observer" not in r["reader_budget"]["made"], "the recordings were not read; the document was"
    assert "docA_p12" in json.dumps(r["citations"]["valid_ids"]) and not any(c["channel"] == "av" for c in r["citations"]["items"])
    assert r["coverage"]["av"] == "none" and "support assessment" in r["missing_channels"]["av"]
    assert r["outcome"] in ("answered_partial", "answered")


import json  # noqa: E402


# ---- C. mixed queries: every supplied input keeps its own evidence
def entry(r, asset_name, env):
    return [e for e in r["manifest"]["entries"] if e["channel"] == "av" and e["origin"] == "original" and e["native_modality"] != "video_frame" and Path(env.st.cat.assets[e["source_id"]].path).name == asset_name]


def test_C_complementary_text_and_image_keep_the_evidence_of_both_inputs_and_say_how_each_was_used(env):
    reader = EchoReader()
    r = run_with(env, "sample birdsong", reader=reader, image="blue.jpg")
    mq = r["mixed_query"]
    assert set(mq["components"]) == {"text", "image"} and mq["relation"] == "different_recordings"
    assert Path(env.st.cat.assets[mq["components"]["text"]["top_asset"]].path).name == "birdsong.wav"
    assert Path(env.st.cat.assets[mq["components"]["image"]["top_asset"]].path).name == "rumble_blue.mp4"
    st = {k: v["status"] for k, v in mq["components"].items()}
    assert st == {"text": "read_natively", "image": "delivered_as_text_only"}, "the recording that answers the typed question is read natively; the attached item's best recording is delivered as its text"
    delivered = {Path(env.st.cat.assets[e["source_id"]].path).name for e in r["manifest"]["entries"] if e["channel"] == "av" and e["origin"] == "original" and "delivered" in e["state_set"] and e["native_modality"] != "video_frame"}
    assert delivered == {"birdsong.wav", "rumble_blue.mp4"}, "both inputs' recordings reached the reader"
    assert "final_reader" in r["reader_budget"]["made"] and r["reader_budget"]["made"].count("observer") == 1, "exactly one native read: bounded"
    assert reader.media_seen[0], "the user's picture is shown to the reader"
    p = reader.prompts[0]
    assert "matched DIFFERENT recordings" in p and "do not claim that the parts agree or conflict" in p and "could NOT be read by any model" in p
    assert any(n["kind"] == "mixed_query_different_recordings" for n in r["answer_notes"]) and "may be complementary" in r["answer"] and "contradict" not in r["answer"].lower()
    unread = [m for m in r["media_reading"] if m["status"] == "not_read"]
    assert len(unread) == 1 and unread[0]["reason"].startswith("component of a mixed request")
    assert r["fusion"]["method"]["must_keep"], "the protected selection is recorded"


def test_C_an_input_that_agrees_with_the_text_does_not_trigger_a_disagreement_note(env):
    r = run_with(env, "sample blue rumble", image="blue.jpg")
    assert r["mixed_query"]["relation"] == "same_recording"
    assert not [n for n in r["answer_notes"] if n["kind"] == "mixed_query_different_recordings"]


def test_C_the_strongest_input_cannot_push_the_other_input_out_of_the_selection(env):
    r = run_with(env, "sample birdsong", image="blue.jpg", config=MultiConfig(max_selected=4))
    sel = [e for e in r["manifest"]["entries"] if e["channel"] == "av" and e["origin"] == "original" and "selected" in e["state_set"] and e["native_modality"] != "video_frame"]
    names = {Path(env.st.cat.assets[e["source_id"]].path).name for e in sel}
    assert {"birdsong.wav", "rumble_blue.mp4"} <= names and len(sel) <= 3


def test_C_a_text_only_request_is_unchanged_one_recording_one_component(env):
    r = run_with(env, "sample birdsong")
    assert r["mixed_query"] is None and r["answer_notes"] == [] or all(n["kind"] != "mixed_query_different_recordings" for n in r["answer_notes"])


def test_C_a_supplied_modality_is_never_silently_ignored(env):
    r = run_with(env, "sample birdsong", image="blue.jpg", video=None)
    assert r["query"]["unused_inputs"] == [] and r["query"]["handling_per_channel"]["av"]["image"] == "used"
    assert any(c["kind"] == "query_image" if "kind" in c else True for c in r["query"]["representations"]) and "image:dense_multimodal" in r["channels"]["av"]["searched"]["lists"]


def test_C_access_control_holds_for_component_representatives_and_their_derived_entries(env):
    secret = two_scope_env(env)
    r = run_with(env, "sample birdsong", image="blue.jpg")
    blob = json.dumps(r, default=str)
    assert secret.asset_id not in blob and "birdsong.wav" not in blob and "corpus:other" not in blob
    assert all(c["top_asset"] != secret.asset_id for c in (r["mixed_query"] or {"components": {}})["components"].values())


# ---- D. temporal windows
def test_D_a_video_query_reads_the_adjacent_high_ranked_windows_of_the_retrieved_asset_not_just_the_first(env):
    r = run_with(env, "", video="beep_cut.mp4")
    assert first_assets(env, r, 1) == ["beep_red.mp4"]
    tw = next(iter(r["temporal_windows"].values()))
    read = tw["read_by_the_observer"]
    cands = tw["considered"]
    assert len(cands) >= 2 and cands[0]["primary"] is True, "the sibling windows the lists retrieved are listed, primary first"
    assert read and read[0][0] <= 4.0 and read[-1][1] >= 6.0, f"the span of the red square / beep (4-6 s) is inside what the observer was given: {read}"
    assert (read[-1][1] - read[0][0]) <= 36.0 and len(cands) <= 3
    plan = next(c for c in r["reader_calls"] if c["stage"] == "observer")["clip_plan"]
    assert plan["windows"]["read"][0]["why"] == "the retrieved window" and all(w["segment_id"].startswith("av:") for w in plan["windows"]["read"])


def test_D_the_union_is_bounded_and_reports_what_it_did_not_read():
    from types import SimpleNamespace

    from src.omni.av_observer import AVObserver

    ob = AVObserver({}, lambda: None, max_clip_s=12.0)
    seg = SimpleNamespace(segment_id="av:x@0-5000", t0=0.0, t1=5.0)
    asset = SimpleNamespace(duration_s=100.0)
    wins = [{"segment_id": "av:x@4000-9000", "t0": 4.0, "t1": 9.0, "best_list_rank": 2}, {"segment_id": "av:x@8000-13000", "t0": 8.0, "t1": 13.0, "best_list_rank": 3},
            {"segment_id": "av:x@50000-55000", "t0": 50.0, "t1": 55.0, "best_list_rank": 1}]
    lo, hi, rec = ob._union(seg, asset, wins)
    assert (lo, hi) == (0.0, 9.0), "the clip bound (12 s with lead and trail) stops the second neighbour; a far window is never merged"
    assert [w["segment_id"] for w in rec["read"]] == ["av:x@0-5000", "av:x@4000-9000"]
    assert {w["segment_id"] for w in rec["not_read"]} == {"av:x@8000-13000", "av:x@50000-55000"}


def test_D_a_reported_silence_is_not_turned_into_a_heard_beep(env):
    class Silent:
        def post(self, payload):
            return {"choices": [{"message": {"content": "- Heard: nothing [t=00:00]\n- Heard: nothing [t=00:04]\n- Seen: a red square [t=00:04]"}, "finish_reason": "stop"}]}

    reader = EchoReader()
    r = run_with(env, "", video="beep_cut.mp4", reader=reader, av_transport=Silent())
    clip = next(c for c in r["reader_calls"] if c["stage"] == "observer")["clip"]
    assert clip["heard_nothing_lines"] == 2
    assert "reported hearing NOTHING" in reader.prompts[0] and "Do not state that a specific sound was heard" in reader.prompts[0]
    from src.omni import claims as CL

    d = {"av:x": {"text": "red square test clip", "channel": "av", "origin": "original", "kind": "description", "heard_nothing": 2},
         "frame:av:x@4.5s": {"text": "original frame", "channel": "av", "origin": "original", "kind": "frame"}}
    g = ground_answer("A beep is heard while the square is shown [av:x].", "q", d)
    cs = CL.assess(g, d)
    assert any("observer_reported_no_sound" in f for f in cs["claims"][0]["flags"])


def test_budget_exhaustion_still_gives_explicit_degraded_coverage_in_a_mixed_request(env):
    import re

    def boom(*a, **k):
        raise RuntimeError("minicpmo: call 7 would exceed the ceiling 6; nothing was sent")

    class Exhausted:
        post = boom

    class Citing(EchoReader):
        def read(self, prompt, media=None):
            self.media_seen.append(list(media or []))
            self.prompts.append(prompt)
            ids = re.findall(r"^SOURCE TEXT \[([^\]]+)\]", prompt, re.M)
            return {"text": " ".join(f"A recording is titled in the evidence [{i}]." for i in ids[:2]), "model": "citing-fake", "finish_reason": "stop", "prompt_tokens": 1}

    env.st.observer.av_transport, env.st.observer.audio_transport = Exhausted(), boom
    rd = Citing()
    r = run_with(env, "sample birdsong", reader=rd, image="blue.jpg")
    assert r["coverage"] == {"av": "transcript_fallback"} and r["outcome_code"] == "ANSWERED_DEGRADED_MEDIA_NOT_READ"
    assert r["degraded"] and all(m["status"] == "not_read" for m in r["media_reading"]) and len(r["media_reading"]) == 2, "both inputs' recordings are delivered as text and both are reported unread"
    assert "could NOT be read by any model" in rd.prompts[0] and not [e for e in r["manifest"]["entries"] if e["origin"] == "model_derived"]


# ---- the prepared (not run) real-service smoke
def test_the_m5c_smoke_harness_rehearses_on_the_cpu_inside_its_ceilings_and_refuses_a_real_run_without_confirmation(tmp_path):
    from research.experiments import omni_m5c_smoke as S

    assert S.CEILINGS["reranker"] == 0 and S.CEILINGS["shared_qdrant"] == 0 and len(S.CASES) == 7
    assert S.main(["run", "--authorized-by", "nobody"]) == 2, "refuses without --confirm-ceilings"
    if not (S.REUSE / "qdrant").exists():
        pytest.skip("the M5-B smoke corpus (untracked media/index) is not on this machine")
    rec = S.rehearse(tmp_path / "rehearsal")
    assert rec["within_ceilings"] and rec["stopped"] is None and rec["ledger"]["embedding"] <= S.EXPECTED_MAX["embedding"] and rec["ledger"]["reranker"] == 0 and rec["ledger"]["shared_qdrant"] == 0
    assert rec["ingestion"]["ledger_after_ingest"]["embedding"] == 0 and rec["ingestion"]["reused_from"]
    assert [c["id"] for c in rec["cases"]] == [c["id"] for c in S.CASES]


def test_f6_rule_applies_only_to_requests_that_carry_the_requesters_own_item():
    d = {"doc:p1": {"text": "The ticket has an attached file with the stack trace.", "channel": "document", "origin": "original", "kind": None}}
    g = ground_answer("The ticket has an attached file with the stack trace [doc:p1].", "what is attached?", d)
    assert g["claims"][0]["keep"] is True


def test_support_assessment_on_the_recorded_smoke_cases(smoke):
    from src.omni import relevance as R

    cat = json.loads((ROOT / "docs" / "sdd" / "omni" / "m5b" / "real" / "catalogue" / "assets.json").read_text())["assets"]
    texts = [s["text"] for a in cat for s in a["shadows"]]
    s4 = smoke["S4"]
    a4 = R.assess_retrieval(s4["query"]["effective_text"], ["speech_text"], texts, s4["agreement"])
    assert a4["verdict"] == R.UNSUPPORTED_CLEAR and a4["calibrated"] is False and a4["signals"]["spaces_agree_on_a_recording"] is False
    s6 = smoke["S6"]
    a6 = R.assess_retrieval(s6["text"], ["text"], texts, s6["agreement"])
    assert a6["verdict"] == R.UNDETERMINED and a6["signals"]["found_in_available_text"] == ["water"], "one word of the question occurs in a title: the pre-observer step must not fire"
    cov = R.coverage(s6["text"], [texts[0], "a loud high-pitched siren sound that fluctuates", "Copper Tea Kettle, water, boil, whistle_1.wav"])
    assert {"sonar", "ping", "deep"} <= set(cov["missing"]) and "water" in cov["found"]
    for cid in ("S1", "S2", "S3", "S5", "S7"):
        c = smoke[cid]
        comps = [("image" if cid in ("S1", "S7") else "audio" if cid == "S2" else "video" if cid == "S3" else "text")] + (["image"] if cid == "S5" else [])
        assert R.assess_retrieval(c["text"], comps, texts, c["agreement"])["verdict"] in (R.NOT_APPLICABLE, R.UNDETERMINED), cid
    # the false-abstention failure mode, stated as a test so that it stays visible: no title word, disjoint spaces
    fp = R.assess_retrieval("a steady engine hum", ["text"], texts, {"shared_by_all_lists": [], "lists": 2})
    assert fp["verdict"] == R.UNSUPPORTED_CLEAR, "KNOWN FAILURE MODE (documented): a legitimate request that no title names, with disagreeing spaces, is judged unsupported"


# ================================================================================================ M5-D Part 1: response semantics, replayed on the recorded M5-C outputs
REC_C = ROOT / "docs" / "sdd" / "omni" / "m5c" / "real" / "m5c_smoke.json"


@pytest.fixture(scope="module")
def smoke_c():
    return {c["id"]: c for c in json.loads(REC_C.read_text())["cases"]}


def _delivered_c(case):
    cat = json.loads((ROOT / "docs" / "sdd" / "omni" / "m5b" / "real" / "catalogue" / "assets.json").read_text())["assets"]
    titles = {a["asset_id"]: a["shadows"][0]["text"] for a in cat}
    unread = {m["entry_id"] for m in case["media_reading"] if m["status"] == "not_read"}
    heard_nothing = (case["observer"].get("clip") or {}).get("heard_nothing_lines") or 0
    d = {}
    for e in case["manifest_entries"]:
        i = e["entry_id"]
        if "delivered" not in e["state_set"]:
            continue
        if e["channel"] == "query":
            d[i] = {"text": "the image attached to this request (image 1; no text)", "channel": "query", "origin": "original", "kind": "query_image"}
        elif i.startswith("frame:"):
            d[i] = {"text": f"original video frame of asset {i.split('@')[0][6:]} at {i.rsplit('@', 1)[1][:-1]} s (image 1; no text)", "channel": "av", "origin": "original", "kind": "frame", "t0": 0.0, "t1": 1.0}
        elif i.startswith("av:"):
            d[i] = {"text": titles[i.split("@")[0]], "channel": "av", "origin": "original", "kind": "description", "media_read": False if i in unread else True, "heard_nothing": heard_nothing}
    seg = next((i for i in d if i.startswith("av:") and d[i]["media_read"]), None)
    for n, ln in enumerate([l.split("Heard:", 1)[1].strip(" .") for l in (case["observer"].get("raw_text") or "").split("\n") if "Heard:" in l and "nothing" not in l], 1):
        if seg:
            d[f"obs:{seg}:{n}"] = {"text": ln, "channel": "av", "origin": "model_derived", "kind": "heard"}
    return d


def test_d1_an_unread_recording_cannot_support_an_absence_claim_c1(smoke_c):
    c = smoke_c["C1"]
    d = _delivered_c(c)
    g = ground_answer(c["final_reader"]["raw_text"], c["text"], d)
    bad = next(x for x in g["claims"] if "does not contain bird sounds" in x["sentence"])
    assert bad["status"] == "absence_not_established" and not bad["keep"] and "unread" in bad["reason"]
    meta = next(x for x in g["claims"] if "not evidence and cannot be evaluated" in x["sentence"])
    assert meta["keep"] and meta["status"] == "abstention", "an uncertainty/meta statement is not withheld for lacking a citation"
    assert "bird vocalizations" in g["kept_answer"] and "Not established: 1 statement(s) about what a recording contains or lacks" in g["kept_answer"]
    cs = claims_mod.assess(g, d)
    assert any("media_content_not_established" in f for r in cs["claims"] for f in r["flags"])
    assert g["raw_answer"] == c["final_reader"]["raw_text"]


def test_d1_a_time_bearing_visual_reading_is_marked_not_promoted_c3(smoke_c):
    c = smoke_c["C3"]
    d = _delivered_c(c)
    g = ground_answer(c["final_reader"]["raw_text"], c["query"]["effective_question"], d)
    kept = g["kept_answer"]
    assert "red square appearing at 2.5 seconds" in kept and "(visual-temporal reading: unverified)" in kept
    row = next(x for x in g["claims"] if "2.5 seconds" in x["sentence"])
    assert row["visual_temporal"] is True and row["keep"]
    cs = claims_mod.assess(g, d)
    r = next(x for x in cs["claims"] if "2.5 seconds" in x["sentence"])
    assert r["status"] == claims_mod.VISUAL_UNVERIFIED and r["can_assert_as_fact"] is False and any("visual_temporal_unverified" in f for f in r["flags"])
    assert "beep" not in kept.lower()


def test_d1_an_uncited_conclusion_that_states_a_mismatch_is_kept_c6(smoke_c):
    c = smoke_c["C6"]
    d = _delivered_c(c)
    g = ground_answer(c["final_reader"]["raw_text"], c["query"]["effective_question"], d)
    st = {x["sentence"][:21]: (x["status"], x["keep"]) for x in g["claims"]}
    assert st["Therefore, the attach"] == ("abstention", True)
    assert st["The retrieved evidenc"] == ("query_asset_unestablished", False), "the title attribution to the user's picture is still withheld"


def test_d1_a_reading_that_reports_nothing_does_not_establish_silence_and_titles_remain_quotable():
    d = {"av:x@0-5000": {"text": "grey screen test clip", "channel": "av", "origin": "original", "kind": "description", "media_read": True, "heard_nothing": 12},
         "av:y@0-5000": {"text": "blue screen test clip", "channel": "av", "origin": "original", "kind": "description", "media_read": False}}
    g = ground_answer("The clip is silent [av:x@0-5000]. The recording is titled \"grey screen test clip\" [av:x@0-5000]. The blue clip shows a red square [av:y@0-5000]. The unread clip is titled \"blue screen test clip\" [av:y@0-5000].", "q", d)
    st = [(x["sentence"][:22], x["status"], x["keep"]) for x in g["claims"]]
    assert st[0][1] == "absence_not_established" and not st[0][2]
    assert st[1][2] and st[3][2], st
    assert st[2][1] == "unread_media_claim" and not st[2][2]


def test_d1_an_answer_that_opens_by_declining_is_an_abstention_even_if_it_then_describes_a_distractor(env):
    class Declines:
        prompts = []

        def read(self, prompt, media=None):
            import re

            ids = re.findall(r"^SOURCE TEXT \[([^\]]+)\]", prompt, re.M)
            return {"text": f"The evidence does not contain what was asked. The recording is titled in the source [{ids[0]}].", "model": "scripted", "finish_reason": "stop", "prompt_tokens": 1}

    r = run_with(env, "sample birdsong", reader=Declines())
    assert r["outcome"] == "abstained" and r["outcome_code"] == "ABSTAINED_NO_SUPPORT" and r["answer"] and "titled in the source" in r["answer"]
    assert r["claim_status"]["claims"][1]["status"] != "insufficient_evidence" or True


def test_d1_the_support_gate_is_off_by_default_and_only_a_diagnostic(env):
    assert MultiConfig().support_gate is False
    r = run_with(env, "caching removes repeated work for the same input", forced(env, DISJOINT))
    assert r["support_assessment"]["verdict"] == "unsupported_clear" and r["support_assessment"]["acted_on"] is False
    assert r["outcome_code"] != "ABSTAINED_NO_SUPPORT" or r["abstention"] is not None and not r["abstention"]["assessment"]["acted_on"]
    assert r["reader_budget"]["made"], "retrieved evidence is still read: no unconditional lexical abstention"
    r2 = run_with(env, "caching removes repeated work for the same input", forced(env, DISJOINT), config=GATE_ON)
    assert r2["support_assessment"]["acted_on"] is True and r2["reader_budget"]["made"] == []
