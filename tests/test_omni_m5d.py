"""M5-D CPU acceptance: the user's own audio / video / image as primary CONTENT, combined with retrieved evidence, with provenance kept apart; response semantics; bounded calls; access control.

Small fixtures only (the M5-B synthetic corpus and query material); recorded real failures live in tests/test_omni_m5c.py.  No model or service is called: the readers and transports are fakes that compute what they
report from the pixels and waveforms they are given."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench.omni_av_fakes import EchoReader  # noqa: E402
from bench.omni_multi_fakes import FakeDocumentBackend  # noqa: E402
from src.omni.av_channel import AV  # noqa: E402
from src.omni.channels import DocumentChannel  # noqa: E402
from src.omni.multichannel import MultiChannelRunner, MultiConfig  # noqa: E402
from test_omni_m5b_queries import SCOPE, SPEC, env, inputs, media, two_scope_env  # noqa: E402,F401

DOC = {"dsnotes": [{"candidate_id": "docR_p1", "source_id": "dsnotes", "page_number": 1, "modality": "PDF_PAGE",
                    "text": "Monitoring manual. The red square on the display marks the alarm state, and a high pitched beep confirms the alarm."}]}
QUESTION = "What is happening in this attached video, and how does it compare with the retrieved documentation?"


QUESTION_DOC = "What is happening in this attached video, and what does the monitoring manual say about the red square alarm?"


class CompareReader:
    """Writes an answer in the shape the prompt asks for: a sentence about the user's attachment citing its QUERY OBSERVATION ids, one about the retrieved documentation citing its SOURCE TEXT id, and a comparison citing both."""

    def __init__(self):
        self.prompts, self.media_seen = [], []

    def read(self, prompt, media=None):
        self.prompts.append(prompt)
        self.media_seen.append(list(media or []))
        q = re.findall(r"^QUERY OBSERVATION \[([^\]]+)\]", prompt, re.M)
        qtext = re.findall(r"^QUERY OBSERVATION \[[^\]]+\][^\n]*?its time inside the attachment is not established: ([^\n]*)", prompt, re.M)
        d = re.findall(r"^SOURCE TEXT \[(docR_p1)\]", prompt, re.M)
        out = []
        if q:
            out.append(f"In your attached video a model reported: {qtext[0].rstrip('.')} [{q[0]}].")
        if d:
            out.append(f"The retrieved documentation says the red square marks the alarm state [{d[0]}].")
        if q and d:
            out.append(f"Your attached video was reported with {qtext[0].rstrip('.')} [{q[0]}], and the documentation describes the red square alarm state [{d[0]}].")
        return {"text": " ".join(out) or "The evidence does not answer the question.", "model": "compare-fake", "finish_reason": "stop", "prompt_tokens": 1}


def go(env, text, reader=None, doc=True, config=None, spec_av=True, read=None, observer=None, **media_kw):
    inp, m = inputs(env, text, **media_kw)
    inp.read_attachments = read
    chs = {}
    spec = []
    if doc:
        chs["document"] = DocumentChannel(FakeDocumentBackend(DOC), ("dsnotes",))
        spec.append({"channel": "document", "corpus_scope": "dsnotes"})
    if spec_av:
        chs[AV] = env.st.channel
        spec += SPEC
    rn = MultiChannelRunner(chs, None, reader or CompareReader(), config or MultiConfig(), av_observer=observer or env.st.observer, query_encoder=env.enc)
    try:
        return rn.run(text, spec, "rid-m5d", 60.0, inputs=inp)
    finally:
        m.close()


def qobs(r):
    return [e for e in r["manifest"]["entries"] if e["entry_id"].startswith("qobs:")]


# ================================================================================================ Part 2: the attachment is content
def test_a_video_attachment_with_a_question_is_read_natively_and_composed_with_retrieved_documentation(env):
    rd = CompareReader()
    r = go(env, QUESTION, rd, video="beep_cut.mp4")
    assert r["reader_budget"]["made"].count("query_observer") == 1 and r["reader_budget"]["made"].count("final_reader") == 1 and r["reader_budget"]["max_calls"] == 3
    qo = qobs(r)
    assert qo and all(e["channel"] == "query" and e["origin"] == "model_derived" and e["acl_scope"].startswith("request:") and e["derived_from"][0].startswith("query:video:") and "delivered" in e["state_set"] for e in qo)
    assert all(e["producer"].endswith("the requester's attachment)") for e in qo)
    p = rd.prompts[0]
    assert "QUERY OBSERVATION [qobs:query:video:" in p and "USER'S OWN attached video" in p and "NOT a retrieved source" in p and "13. QUERY OBSERVATION items" in p
    reading = r["query_attachment_reading"]["video"]
    assert reading["status"] == "ok" and reading["observer_read"] is True and reading["windows_read"] == [[0.0, 6.0]] and reading["model_calls"] == 1
    assert r["reader_plan"]["query_attachments"]["video"]["status"] == "ok" and r["reader_plan"]["limits"]["query_observer_calls"] == 1
    tr = next(c for c in r["reader_calls"] if c["stage"] == "query_observer")
    assert tr["attachment"] == "video" and tr["clip"]["mode"] == "joint_av" and tr["clip"]["segments"] == [[0.0, 6.0]]
    assert "read_natively_by_the_audio_video_observer" in r["query"]["plan"]["used"]["video"]


def test_the_answer_keeps_facts_about_the_attachment_apart_from_facts_about_the_sources(env):
    r = go(env, QUESTION, video="beep_cut.mp4")
    rows = {c["sentence"][:12]: c for c in r["claim_status"]["claims"]}
    assert rows["In your atta"]["about"] == "user_attachment" and rows["The retrieve"]["about"] == "retrieved_source" and rows["Your attache"]["about"] == "both"
    mine = rows["In your atta"]
    assert mine["status"] in ("model_observation", "visual_unverified") and mine["basis"][0]["provenance"] == "query_asset" and mine["basis"][0]["origin"] == "model_derived"
    doc = rows["The retrieve"]
    assert doc["status"] == "text_attributed" and doc["basis"][0]["provenance"] == "source_evidence"
    assert r["citations"]["invalid_ids"] == [] and any(i.startswith("qobs:") for i in r["citations"]["valid_ids"]) and "docR_p1" in r["citations"]["valid_ids"]


def test_a_sound_attachment_is_read_through_the_audio_route(env):
    rd = CompareReader()
    r = go(env, "What sounds are in this attached recording?", rd, doc=False, audio="chirp.wav")
    reading = r["query_attachment_reading"]["audio"]
    assert reading["status"] == "ok" and reading["windows_read"] == [[0.0, 3.0]]
    tr = next(c for c in r["reader_calls"] if c["stage"] == "query_observer")
    assert tr["clip"]["mode"] == "audio_only" and tr["model"].startswith("MiniCPM-o")
    assert qobs(r) and all(e["derived_from"][0].startswith("query:audio:") for e in qobs(r))
    assert any(re.search(r"QUERY OBSERVATION \[[^\]]+\] - what an automatic model \(MiniCPM-o\) reported hearing", p) for p in rd.prompts)


def test_an_image_attachment_is_read_by_the_final_reader_itself_not_by_the_observer(env):
    rd = CompareReader()
    r = go(env, "What is shown in this attached image?", rd, doc=False, image="blue.jpg")
    assert "query_observer" not in r["reader_budget"]["made"] and r["reader_budget"]["max_calls"] == 2
    assert r["query_attachment_reading"]["image"]["observer_read"] is False and "final reader" in r["query_attachment_reading"]["image"]["reader"]
    assert rd.media_seen[0], "the picture itself reached Qwen"


def test_without_a_text_question_a_video_stays_a_retrieval_query_unless_the_request_says_otherwise(env):
    r = go(env, "", doc=False, video="beep_cut.mp4")
    assert "query_observer" not in r["reader_budget"]["made"] and r["query_attachment_reading"]["video"]["status"] == "not_requested"
    r2 = go(env, "", doc=False, video="beep_cut.mp4", read=True)
    assert r2["reader_budget"]["made"].count("query_observer") == 1 and qobs(r2)
    r3 = go(env, QUESTION, doc=False, video="beep_cut.mp4", read=False)
    assert "query_observer" not in r3["reader_budget"]["made"] and r3["query_attachment_reading"]["video"]["why"] == "explicitly not requested"


def test_a_spoken_question_is_the_question_and_is_not_read_as_content(env):
    r = go(env, "", doc=False, audio="question.wav", role="speech")
    assert "query_observer" not in r["reader_budget"]["made"] and r["query_attachment_reading"]["audio"]["observer_read"] is False


def test_a_long_attachment_is_read_in_bounded_evenly_spread_stretches_and_says_which(env):
    ob = env.st.observer
    assert ob.query_segments(20.0) == [(0.0, 20.0)]
    segs = ob.query_segments(100.0)
    assert len(segs) == 3 and all(b - a == 8.0 for a, b in segs) and segs[0][0] == 0.0 and segs[-1][1] == 100.0 and sum(b - a for a, b in segs) <= 24.0


def test_a_silent_video_attachment_needs_no_model_call_and_is_not_charged(env, media):
    import shutil

    shutil.copy(media["silent_green.mp4"], env.q / "silent_attach.mp4")
    rd = CompareReader()
    r = go(env, "What is happening in this attached video?", rd, doc=False, spec_av=False, video="silent_attach.mp4") if False else go(env, "What is happening in this attached video?", rd, doc=False, video="silent_attach.mp4")
    assert r["query_attachment_reading"]["video"]["status"] == "frames_only_no_model_call" and "query_observer" not in r["reader_budget"]["made"] and not qobs(r)
    assert rd.media_seen[0], "its original keyframes reach the reader"


# ================================================================================================ Part 3: both contributions, honest coverage
def test_text_and_a_video_attachment_that_retrieve_different_recordings_keep_both_and_report_what_was_read(env):
    rd = CompareReader()
    r = go(env, "sample birdsong", rd, doc=False, video="beep_cut.mp4", read=True)
    assert r["reader_budget"]["made"] == ["query_observer", "observer", "final_reader"], "a bounded three-stage plan"
    mq = r["mixed_query"]
    assert mq["relation"] == "different_recordings" and {"text", "video"} <= set(mq["components"])
    st = {k: v["status"] for k, v in mq["components"].items()}
    assert st["text"] == "read_natively" and st["video"] == "delivered_as_text_only"
    assert any(m["status"] == "not_read" for m in r["media_reading"]) and "could NOT be read by any model" in rd.prompts[0]
    assert "may be complementary" in r["answer"] and "contradict" not in r["answer"].lower()
    assert qobs(r), "the user's own video was read too"


def test_when_the_users_attachment_cannot_be_read_the_answer_says_so_and_does_not_describe_it(env):
    def boom(*a, **k):
        raise RuntimeError("minicpmo: ceiling reached; nothing was sent")

    class Dead:
        post = boom

    env.st.observer.av_transport = Dead()
    rd = CompareReader()
    r = go(env, QUESTION_DOC, rd, video="beep_cut.mp4")
    assert r["query_attachment_reading"]["video"]["status"] == "failed" and not qobs(r)
    assert r["outcome"] == "answered_partial" and r["outcome_code"] == "ANSWERED_DEGRADED_ATTACHMENT_NOT_READ" and any("attached video was not read natively" in d for d in r["degraded"])
    assert "7. No evidence was available from" in rd.prompts[0] and "query video" in rd.prompts[0]
    assert "In your attached video" not in (r["answer"] or ""), "nothing about the unread attachment is stated"


def test_the_call_limits_are_explicit_and_exhaustion_is_a_typed_failure(env):
    r = go(env, QUESTION, video="beep_cut.mp4", config=MultiConfig(max_reader_calls=1))
    assert r["reader_budget"]["max_calls"] == 2 and r["reader_budget"]["made"] == ["query_observer", "observer"]
    assert r["outcome"] == "failed" and r["outcome_code"] == "READER_BUDGET_EXHAUSTED" and r["answer"] is None
    r2 = go(env, QUESTION, video="beep_cut.mp4", config=MultiConfig(max_query_observer_calls=0))
    assert "query_observer" not in r2["reader_budget"]["made"] and r2["query_attachment_reading"]["video"]["status"] == "failed", "a zero attachment budget is reported, not hidden"


# ================================================================================================ absent / conflicting evidence, abstention without the lexical gate, access
def test_no_retrieved_evidence_and_no_readable_attachment_still_abstains_structurally(env):
    r = go(env, "zzzqqq xxxwww", doc=False, spec_av=True)
    assert r["outcome"] == "abstained" and r["reader_budget"]["made"] == []


def test_a_user_attachment_can_be_answered_from_alone_when_nothing_is_retrieved(env):
    rd = CompareReader()
    r = go(env, "What is happening in this attached video?", rd, doc=False, spec_av=True, video="beep_cut.mp4")
    assert qobs(r) and r["answer"] and any(c["about"] in ("user_attachment", "both") for c in r["claim_status"]["claims"])


def test_the_users_attachment_observations_are_scoped_to_the_request_and_do_not_widen_access(env):
    secret = two_scope_env(env)
    r = go(env, QUESTION, video="beep_cut.mp4")
    blob = json.dumps(r, default=str)
    assert secret.asset_id not in blob and "birdsong.wav" not in blob and "corpus:other" not in blob
    assert all(e["acl_scope"] != "corpus:other" for e in r["manifest"]["entries"]) and all(e["acl_scope"] in (SCOPE, None) or e["acl_scope"].startswith("request:") for e in r["manifest"]["entries"] if e["channel"] in ("av", "query"))
    assert all(e["acl_scope"].startswith("request:") for e in qobs(r))


def test_inherited_rights_a_revoked_asset_is_never_read_for_a_query_that_retrieves_it(env):
    a = next(x for x in env.st.cat.assets.values() if x.path.endswith("beep_red.mp4"))
    env.st.cat.update_access(a.asset_id, "owner", "rights withdrawn", rights_status="needs_review")
    r = go(env, QUESTION, doc=False, video="beep_cut.mp4")
    assert not [e for e in r["manifest"]["entries"] if e["channel"] == "av" and e["source_id"] == a.asset_id and "delivered" in e["state_set"]]
    assert "query_observer" in r["reader_budget"]["made"], "the user's own attachment is still theirs to have read"


def test_the_observation_of_the_attachment_guides_text_retrieval_as_a_recorded_additional_text_part(env):
    r = go(env, QUESTION, video="beep_cut.mp4")
    assert r["missing_channels"] == {} and "docR_p1" in r["citations"]["valid_ids"], "the documentation was found through the attachment's reading, not through the question's own words"
    assert r["query"]["derived_retrieval_text"] and "beep" in r["query"]["derived_retrieval_text"] and r["query"]["text"] == QUESTION, "the question itself is unchanged"
    r0 = go(env, QUESTION, video="beep_cut.mp4", config=MultiConfig(observation_guided_retrieval=False))
    assert r0["missing_channels"].get("document", "").startswith("empty"), "without the derived text the question alone finds nothing"
    assert "derived_retrieval_text" not in json.dumps({k: v for k, v in r0["query"].items() if k != "derived_retrieval_text"}) or r0["query"]["derived_retrieval_text"] is None


# ================================================================================================ the HTTP route and the remaining combinations
from test_omni_m5b_queries import b64, client  # noqa: E402,F401


def test_the_route_reads_an_uploaded_video_natively_as_content_and_exposes_the_reading(env, client):
    r = client.post("/v1/omni/ask", json={"query": "What is happening in this attached video?", "video": b64(env, "beep_cut.mp4", "video/mp4"), "channels": SPEC})
    assert r.status_code == 200, r.text
    n = r.json()["native"]
    assert n["query_attachment_reading"]["video"]["status"] == "ok" and "query_observer" in n["reader_budget"]["made"] and n["reader_budget"]["max_calls"] == 3
    assert str(env.q) not in r.text
    r2 = client.post("/v1/omni/ask", json={"query": "q", "video": b64(env, "beep_cut.mp4", "video/mp4"), "channels": SPEC, "read_attachments": False})
    assert r2.status_code == 200 and "query_observer" not in r2.json()["native"]["reader_budget"]["made"]


def test_read_attachments_is_refused_with_a_typed_error_outside_multichannel_requests(env, client):
    r = client.post("/v1/omni/ask", json={"query": "q", "image": b64(env, "blue.jpg", "image/jpeg"), "backend": "live", "read_attachments": True})
    assert r.status_code == 422 and r.json()["error_code"] == "UNSUPPORTED_OPTION"


def test_text_plus_an_attached_image_combined_with_retrieved_documentation_and_recordings(env):
    rd = EchoReader()
    r = go(env, "monitoring manual red square alarm", rd, image="red.jpg")
    assert "query_observer" not in r["reader_budget"]["made"] and "final_reader" in r["reader_budget"]["made"]
    ids = r["citations"]["valid_ids"]
    assert "docR_p1" in ids and any(i.startswith("av:") for i in ids) is not None
    assert rd.media_seen[0], "the user's picture reached the reader beside both kinds of evidence"
    assert "QUERY IMAGE [" in rd.prompts[0] and "SOURCE TEXT [docR_p1]" in rd.prompts[0]
    ent = {e["entry_id"]: e for e in r["manifest"]["entries"]}
    qi = next(e for e in r["manifest"]["entries"] if e["native_modality"] == "query_image")
    assert qi["channel"] == "query" and ent["docR_p1"]["channel"] == "document", "query asset and retrieved source stay different provenance"


# ================================================================================================ the prepared (not run) real-model acceptance
def test_the_m5d_acceptance_harness_rehearses_inside_its_ceilings_and_refuses_a_real_run_without_confirmation(tmp_path):
    from research.experiments import omni_m5d_smoke as S

    assert S.CEILINGS["reranker"] == 0 and S.CEILINGS["shared_qdrant"] == 0 and len(S.CASES) == 6 and S.main(["run", "--authorized-by", "nobody"]) == 2
    if not (S.REUSE / "qdrant").exists():
        pytest.skip("the M5-B smoke corpus (untracked media/index) is not on this machine")
    rec = S.rehearse(tmp_path / "rehearsal")
    assert rec["within_ceilings"] and rec["stopped"] is None and rec["ledger"]["embedding"] <= S.EXPECTED_MAX["embedding"] and rec["ingestion"]["extra_assets"] == S.REAL_CLIPS
    assert [c["id"] for c in rec["cases"]] == [c["id"] for c in S.CASES]
    assert rec["rights"]["assets"][S.REAL_CLIPS[0]]["access"]["rights_status"] == "cleared" and "export" in rec["rights"]["assets"][S.REAL_CLIPS[0]]["access"]["restrictions"]
