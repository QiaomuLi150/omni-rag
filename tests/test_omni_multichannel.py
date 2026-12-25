"""M4: the cross-backend workflow on CPU.  The REAL lecture channel, retriever, moment assembly and audio-video observer stage (the frozen Pipeline._joint) run on the lecture backend's synthetic course; the
document backend, the AV endpoint's perception and the final reader are fakes that can only report what they were given.  Nothing here calls a service or says anything about the quality of the real system."""

import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from api.admission import global_admission_controller
from api.omni_app import create_app
from api.routes.omni import MultiExecutor
from bench import omni_pilot as pl
from bench.omni_multi_fakes import DOC_FACT, ExtractiveReader, FakeDocumentBackend, build_stack
from src.omni import parity
from src.omni.channels import DENIED, EMPTY, ERROR, OK, TIMEOUT, ChannelCandidate, ChannelResult, DocumentChannel
from src.omni.dispatch import OmniQuery, OmniRejected, decide
from src.omni.fusion import fuse
from src.omni.multichannel import MultiConfig, ReaderBudget, BudgetExhausted, parse_observations
from src.gateway.canonical_evidence import CanonicalEvidence

Q = "How many slots does the hash table on the board have, and when should the table be resized?"
BOARD_FACT = "m = 5 slots"
BOTH = lambda h: [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture", "lectures": h.lecture_ids}]


@pytest.fixture
def stack(tmp_path):
    runner, h = build_stack(tmp_path)
    yield runner, h
    h.close()


# ------------------------------------------------------------------------------------------------- configuration parity
def test_production_parity_is_the_default_and_every_override_is_recorded(tmp_path, monkeypatch):
    import src.runtime_config as rc

    fake_env = tmp_path / "synthetic_runtime.env"
    fake_env.write_text("MMR_MEDIA_ROOTS=/some/wide/root\nMMR_RERANK_IMAGES=none\nMMR_ROUTE_PROBE_REUSE=1\n", encoding="utf-8")
    monkeypatch.setattr(rc, "DEFAULT_PATH", fake_env)
    env = pl.app_env("k", [tmp_path], tmp_path)
    rec = json.loads(env["MMR_OMNI_CONFIG_RECORD"])
    assert rec["production_parity"] is True and env["MMR_RERANK_IMAGES"] == "none" and rec["applied"]["MMR_RERANK_IMAGES"] == "none"
    assert env["MMR_MEDIA_ROOTS"] == str(tmp_path) and "MMR_MEDIA_ROOTS" in rec["blocked_keys"], "the live gateway's wide media roots are never copied"
    over = pl.app_env("k", [tmp_path], tmp_path, overrides={"MMR_RERANK_IMAGES": "leaders", "MMR_OMNI_EVIDENCE_ADAPTER": "headwindow"})
    r2 = json.loads(over["MMR_OMNI_CONFIG_RECORD"])
    assert over["MMR_RERANK_IMAGES"] == "leaders" and r2["explicit_overrides"] == {"MMR_RERANK_IMAGES": "leaders", "MMR_OMNI_EVIDENCE_ADAPTER": "headwindow"} and r2["applied"]["MMR_RERANK_IMAGES"] == "none"
    assert (tmp_path / "config_record.json").exists()
    for bad in ({"EMBEDDING_SERVICE_URL": "http://x"}, {"MMR_MEDIA_ROOTS": "/"}, {"MMR_API_KEYS": "x"}, {"MMR_OUTBOUND_ALLOW_PORTS": "1"}, {"CUDA_VISIBLE_DEVICES": "0"}):
        with pytest.raises(ValueError):
            pl.app_env("k", [tmp_path], tmp_path, overrides=bad)


def test_the_effective_configuration_is_reported_and_drift_from_the_launch_record_is_visible(tmp_path):
    env = pl.app_env("k", [tmp_path], tmp_path, overrides={"MMR_OMNI_EVIDENCE_ADAPTER": "headwindow"})
    d = parity.describe(env)
    assert d["production_parity"] and d["effective"]["MMR_RERANK_IMAGES"] == "none" and d["effective"]["MMR_OMNI_EVIDENCE_ADAPTER"] == "headwindow" and not d["drift_from_record"]
    env["MMR_RERANK_IMAGES"] = "leaders"
    assert parity.describe(env)["drift_from_record"]["MMR_RERANK_IMAGES"] == {"recorded": "none", "effective": "leaders"}
    plain = pl.app_env("k", [tmp_path], tmp_path, production_parity=False)
    assert parity.describe(plain)["production_parity"] is False and "NOT production parity" in parity.describe(plain)["note"]
    assert parity.describe({})["record_present"] is False


# ------------------------------------------------------------------------------------------------- the two channel adapters
def test_the_document_channel_turns_the_live_retrieval_only_output_into_ranked_canonical_candidates_without_a_reader():
    doc = FakeDocumentBackend()
    ch = DocumentChannel(doc, ["dsnotes"])
    r = ch.search(Q, {"channel": "document", "corpus_scope": "dsnotes"}, 3, 10.0, "r1")
    assert r.status == OK and [c.native_rank for c in r.candidates] == list(range(1, len(r.candidates) + 1)) and r.candidates[0].candidate_id == "docA_p12"
    c = r.candidates[0]
    assert isinstance(c.evidence, CanonicalEvidence) and c.locator["page"] == 12 and c.native_modality == "document_page" and c.text_shadow_kind == "extracted_text" and c.origin == "original"
    assert c.native_scores == {"reranker_score": 0.9} and c.acl_scope == "corpus:dsnotes" and c.license_status == "not_recorded_by_backend"
    assert doc.calls[0]["opts"]["max_evidence_segments"] == 3 and len(doc.calls) == 1, "one retrieval call, bounded by the quota"
    assert "answer" not in json.dumps(r.to_dict()).lower().replace("answered", ""), "the backend's canned retrieval-only sentence is not carried"


def test_the_document_channel_refuses_an_unauthorised_scope_before_calling_anything_and_reports_failures_as_data():
    doc = FakeDocumentBackend()
    ch = DocumentChannel(doc, ["dsnotes"])
    assert ch.search(Q, {"channel": "document", "corpus_scope": "financial_private"}, 3, 5.0, "r").status == DENIED and not doc.calls
    assert ch.search(Q, {"channel": "document"}, 3, 5.0, "r").status == DENIED and not doc.calls, "no default scope"
    for exc, status in ((RuntimeError("boom"), ERROR), (TimeoutError("slow"), TIMEOUT)):
        r = DocumentChannel(FakeDocumentBackend(raises=exc), ["dsnotes"]).search(Q, {"channel": "document", "corpus_scope": "dsnotes"}, 3, 5.0, "r")
        assert r.status == status and r.error and not r.candidates
    assert DocumentChannel(FakeDocumentBackend(outcome="FAILED"), ["dsnotes"]).search(Q, {"channel": "document", "corpus_scope": "dsnotes"}, 3, 5.0, "r").status == ERROR
    assert DocumentChannel(FakeDocumentBackend(scopes={"dsnotes": []}), ["dsnotes"]).search(Q, {"channel": "document", "corpus_scope": "dsnotes"}, 3, 5.0, "r").status == EMPTY


def test_the_lecture_channel_retrieves_moments_from_the_real_retriever_and_never_asks_the_lecture_pipeline_to_answer(stack):
    runner, h = stack
    ch = runner.channels["lecture"]
    assert not hasattr(h.service, "ask"), "the stand-in service has no answering path: a lecture answer cannot be used as retrieval"
    r = ch.search(Q, {"channel": "lecture", "lectures": h.lecture_ids}, 3, 10.0, "r")
    assert r.status == OK and r.calls == {"embedding": 1} and r.searched["lectures"] == h.lecture_ids
    c = r.candidates[0]
    assert c.candidate_id.startswith("SYN1@") and c.locator["t0"] < c.locator["t1"] and c.native_modality == "audio_video_segment" and c.text_shadow_kind == "speech_transcript"
    assert set(c.native_scores) == {"moment_score", "seed_relevance"} and c.acl_scope and c.evidence.start_ms is not None and c.extra["moment"]["units"]
    assert "load factor below one" in c.text_shadow and BOARD_FACT not in c.text_shadow, "the board-only fact is not in the text shadow: only the video has it"
    denied = ch.search(Q, {"channel": "lecture", "lectures": ["not_served"]}, 3, 10.0, "r")
    assert denied.status == DENIED and denied.calls == {} and not denied.candidates, "an unserved lecture is refused before the question is embedded"


# ------------------------------------------------------------------------------------------------- fusion
def cand(channel, rank, cid, text="", scores=None):
    ev = CanonicalEvidence.from_candidate({"candidate_id": cid, "modality": "TEXT", "text": text})
    return ChannelCandidate(channel, "b", rank, scores or {"s": 1.0}, ev, "text", text or None, "extracted_text" if text else None, "src", {})


def result(channel, *cands):
    return ChannelResult(channel, "b", OK if cands else EMPTY, list(cands))


def test_fusion_uses_ranks_only_so_a_huge_score_in_one_channel_cannot_win():
    a = result("document", cand("document", 1, "d1", scores={"reranker_score": 0.999}), cand("document", 2, "d2", scores={"reranker_score": 0.998}))
    b = result("lecture", cand("lecture", 1, "l1", scores={"moment_score": 0.001}), cand("lecture", 2, "l2", scores={"moment_score": 0.0001}))
    f = fuse([a, b], {"document": 2, "lecture": 2}, max_selected=4)
    assert [i.candidate.candidate_id for i in f.items] == ["d1", "l1", "d2", "l2"], "rank-interleave with a deterministic tie-break, whatever the native scores"
    assert f.method["scores_compared_across_channels"] is False and f.method["learned_reranker"] is False
    assert [i.candidate.native_scores for i in f.items][1] == {"moment_score": 0.001}, "native scores pass through unchanged"
    assert [i.key for i in fuse([b, a], {"document": 2, "lecture": 2}, max_selected=4).items] == [i.key for i in f.items], "input order does not matter"


def test_fusion_quota_selection_minimum_and_no_backfill_across_channels():
    docs = result("document", *[cand("document", k, f"d{k}", f"document page number {k} text") for k in range(1, 6)])
    lec = result("lecture", cand("lecture", 1, "l1", "lecture moment one"))
    f = fuse([docs, lec], {"document": 3, "lecture": 3}, max_selected=3, per_channel_min=1)
    assert {i.candidate.candidate_id for i in f.selected} == {"d1", "d2", "l1"}, "each channel's best first, then the fused order"
    assert any(o["reason"].startswith("beyond the per-channel candidate quota") for o in f.omitted) and len([i for i in f.items if i.candidate.channel == "document"]) == 3
    only_docs = fuse([docs, result("lecture")], {"document": 5, "lecture": 3}, max_selected=4, max_per_channel={"document": 2, "lecture": 1})
    assert [i.candidate.channel for i in only_docs.selected] == ["document", "document"], "an empty channel's share is not back-filled beyond the other channel's cap"


def test_fusion_deduplicates_deterministically_and_records_what_it_merged():
    text = "the very same paragraph of text appearing twice in different places"
    f = fuse([result("document", cand("document", 1, "d1", text), cand("document", 2, "d2", text), cand("document", 3, "d3", "something else entirely different here"))], {"document": 3}, max_selected=3)
    assert [i.candidate.candidate_id for i in f.items] == ["d1", "d3"] and f.merged == [{"dropped": "document:d2", "kept": "document:d1", "reason": "identical text shadow"}]
    assert f.items[0].merged and f.items[0].rrf > 1 / 61, "the merged duplicate's reciprocal rank is added to the kept item"


# ------------------------------------------------------------------------------------------------- the workflow
def answer_of(runner, h, specs=None, q=Q, deadline=60.0):
    return runner.run(q, specs if specs is not None else BOTH(h), "rid", deadline)


def test_one_request_invokes_both_backends_and_the_answer_holds_a_distinct_fact_from_each_source(stack):
    runner, h = stack
    r = answer_of(runner, h)
    assert len(h.doc.calls) == 1 and len(h.transport.requests) == 1, "one retrieval call per backend, one audio-video request"
    assert r["outcome"] == "answered" and DOC_FACT in r["answer"] and BOARD_FACT in r["answer"] and r["coverage"] == {"document": "native", "lecture": "native"}
    assert set(r["citations"]["by_channel"]) == {"document", "lecture"} and not r["citations"]["invalid_ids"]
    assert r["reader_budget"]["made"] == ["observer", "final_reader"] and len(h.reader.prompts) == 1
    prompt = h.reader.prompts[0]
    assert "SOURCE TEXT [docA_p12]" in prompt and "OBSERVATION [obs:" in prompt, "both evidence types reached the final reader"
    assert r["citation_support"]["semantic_verification"] == "not_performed"


def test_removing_either_source_removes_its_fact_and_nothing_is_borrowed_from_the_other(tmp_path):
    for keep, absent, present in (("lecture", DOC_FACT, BOARD_FACT), ("document", BOARD_FACT, DOC_FACT)):
        runner, h = build_stack(tmp_path / keep)
        try:
            spec = [s for s in BOTH(h) if s["channel"] == keep]
            r = answer_of(runner, h, spec)
            assert present in r["answer"] and absent not in r["answer"], keep
            assert absent not in h.reader.prompts[0], "the removed source's fact never reached the reader"
            assert r["outcome"] == "answered" and list(r["citations"]["by_channel"]) == [keep]
        finally:
            h.close()


def test_a_channel_that_is_not_configured_leaves_an_explicit_gap_not_a_fabricated_fact(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        del runner.channels["lecture"]
        r = answer_of(runner, h)
        assert r["outcome"] == "answered_partial" and "lecture" in r["missing_channels"] and r["plan"]["excluded"][0]["channel"] == "lecture"
        assert DOC_FACT in r["answer"] and BOARD_FACT not in r["answer"] and "unavailable" in r["answer"]
        assert "No evidence was available from: the lecture source" in h.reader.prompts[0] and r["reader_budget"]["made"] == ["final_reader"], "no observer call without lecture evidence"
    finally:
        h.close()


def test_an_unauthorised_document_scope_is_denied_and_the_request_is_partial_not_unsupported_certainty(stack):
    runner, h = stack
    r = answer_of(runner, h, [{"channel": "document", "corpus_scope": "financial_private"}, {"channel": "lecture", "lectures": h.lecture_ids}])
    assert not h.doc.calls and r["channels"]["document"]["status"] == "denied" and r["outcome"] == "answered_partial"
    assert DOC_FACT not in r["answer"] and BOARD_FACT in r["answer"] and "document" in r["missing_channels"] and "DOCUMENT_SCOPE_NOT_AUTHORIZED" in json.dumps(r["channels"]["document"])


def test_every_channel_failing_is_a_failure_with_no_reader_call_and_no_answer(tmp_path):
    runner, h = build_stack(tmp_path, doc=FakeDocumentBackend(raises=RuntimeError("qdrant down")))
    try:
        r = answer_of(runner, h, [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture", "lectures": ["not_served"]}])
        assert r["outcome"] == "failed" and r["answer"] is None and r["reader_budget"]["made"] == [] and not h.reader.prompts and not h.transport.requests
        assert r["channels"]["document"]["status"] == "error" and r["channels"]["lecture"]["status"] == "denied"
        nothing = answer_of(runner, h, [{"channel": "document", "corpus_scope": "dsnotes"}], q="zzz qqq unrelated words")
        assert nothing["outcome"] == "failed", "the only channel errored"
    finally:
        h.close()


def test_no_relevant_evidence_abstains_without_any_reader_call(tmp_path):
    runner, h = build_stack(tmp_path, doc=FakeDocumentBackend(scopes={"dsnotes": []}))
    try:
        r = answer_of(runner, h, [{"channel": "document", "corpus_scope": "dsnotes"}])
        assert r["outcome"] == "abstained" and r["answer"] is None and r["reader_budget"]["made"] == [] and "empty" in json.dumps(r["missing_channels"])
    finally:
        h.close()


def test_provenance_survives_every_transformation_and_model_derived_text_is_never_presented_as_source(stack):
    runner, h = stack
    r = answer_of(runner, h)
    entries = {e["entry_id"]: e for e in r["manifest"]["entries"]}
    doc = entries["docA_p12"]
    assert (doc["backend"], doc["channel"], doc["origin"], doc["source_id"], doc["locator"]["page"], doc["native_modality"], doc["text_shadow_kind"]) == ("live", "document", "original", "dsnotes", 12, "document_page", "extracted_text")
    assert doc["state_set"] == ["retrieved", "selected", "delivered"] and doc["acl_scope"] == "corpus:dsnotes" and doc["license_status"] == "not_recorded_by_backend"
    assert doc["states"][-1]["form"] == "text_shadow" and doc["states"][-1]["native_image_delivered"] is False, "the page text, not its native image, reached the reader, and the record says so"
    moment = next(e for e in entries.values() if e["channel"] == "lecture" and e["origin"] == "original")
    assert moment["state_set"] == ["retrieved", "selected", "transformed", "delivered"] and moment["backend"] == "lecture" and moment["native_modality"] == "audio_video_segment" and moment["acl_scope"]
    assert moment["locator"]["t0"] is not None and moment["locator"]["lecture_id"] == "SYN1"
    delivered_obs = next(s for s in moment["states"] if s["state"] == "delivered")
    assert delivered_obs["stage"] == "observer" and delivered_obs["form"] == "native_av_clip" and delivered_obs["clip"]["moment_id"] == moment["entry_id"]
    obs = [e for e in entries.values() if e["origin"] == "model_derived"]
    assert obs and all(e["derived_from"] == [moment["entry_id"]] and e["producer"].startswith("MiniCPM-o") and e["acl_scope"] == moment["acl_scope"] and e["locator"]["moment_id"] == moment["entry_id"] for e in obs)
    assert r["manifest"]["model_derived"] == [e["entry_id"] for e in obs]
    prompt = h.reader.prompts[0]
    block = next(l for l in prompt.splitlines() if l.startswith("OBSERVATION") and BOARD_FACT in l)
    assert "not a quotation of the source and it may be wrong" in block and BOARD_FACT in block
    assert not any(BOARD_FACT in l for l in prompt.splitlines() if l.startswith("SOURCE TEXT")), "the model-derived board fact is never in a SOURCE TEXT block"
    cite = next(c for c in r["citations"]["items"] if c["origin"] == "model_derived")
    assert cite["derived_from"] == [moment["entry_id"]] and cite["channel"] == "lecture" and cite["valid"]


def test_the_reader_budget_is_two_calls_and_an_observer_failure_degrades_to_the_transcript_visibly(tmp_path):
    class Broken:
        calls = 0

        def observe(self, candidate, question, timeout_s):
            Broken.calls += 1
            raise RuntimeError("MiniCPM-o returned HTTP 500")

    runner, h = build_stack(tmp_path, observer=Broken())
    try:
        r = answer_of(runner, h)
        assert Broken.calls == 1 and r["reader_budget"]["made"] == ["observer", "final_reader"] and len(r["reader_budget"]["made"]) <= 2
        assert BOARD_FACT not in r["answer"] and DOC_FACT in r["answer"] and "load factor below one" in r["answer"], "only the transcript reached the reader: the board fact is unavailable"
        assert any("observation unavailable (failed)" in d for d in r["degraded"]) and any("transcript" in d for d in r["degraded"])
        moment = next(e for e in r["manifest"]["entries"] if e["origin"] == "original" and e["channel"] == "lecture")
        assert [s["form"] for s in moment["states"] if s["state"] == "delivered"] == ["text_shadow"] and "transformed" not in moment["state_set"]
    finally:
        h.close()
    b = ReaderBudget(2)
    b.spend("observer"), b.spend("final_reader")
    for stage in ("observer", "final_reader", "third"):
        with pytest.raises(BudgetExhausted):
            b.spend(stage)


def test_without_an_audio_video_endpoint_the_lecture_text_is_used_and_the_gap_is_stated(tmp_path):
    runner, h = build_stack(tmp_path, with_av=False)
    try:
        r = answer_of(runner, h)
        assert r["reader_budget"]["made"] == ["final_reader"] and not h.transport.requests and BOARD_FACT not in r["answer"] and DOC_FACT in r["answer"]
        assert [c["stage"] for c in r["reader_calls"]] == ["final_reader"] and any("no native audio-video endpoint" in d for d in r["degraded"])
        assert r["outcome"] == "answered_partial" and r["coverage"] == {"document": "native", "lecture": "transcript_fallback"}, "a transcript-only lecture is partial coverage, not native AV integration"
        assert any("transcript text only" in x for x in r["outcome_reasons"])
        moment = next(e for e in r["manifest"]["entries"] if e["origin"] == "original" and e["channel"] == "lecture")
        assert [s["form"] for s in moment["states"] if s["state"] == "delivered"] == ["text_shadow"]
    finally:
        h.close()


def test_a_citation_of_something_never_delivered_and_an_uncited_answer_are_flagged_not_trusted(tmp_path):
    runner, h = build_stack(tmp_path, reader=ExtractiveReader(cite_invalid=True))
    try:
        r = answer_of(runner, h)
        assert [w["status"] for w in r["grounding"]["withheld"]] == ["invalid_citation"] and "made-up-id" in r["answer_raw"] and "made-up-id" not in r["answer"], "withheld from the answer, kept in the raw answer"
        assert r["outcome"] == "answered" and any("withheld by the grounding guard" in x for x in r["outcome_reasons"]) and r["unsupported_claims"] == ["An extra claim. [made-up-id]"]
    finally:
        h.close()
    runner, h = build_stack(tmp_path / "b", reader=ExtractiveReader(cite=False))
    try:
        r2 = answer_of(runner, h)
        assert r2["outcome"] == "answered_unsupported" and r2["answer"] == "The requested information is not available in the retrieved evidence." and r2["answer_raw"], "nothing cited: nothing is presented as grounded"
    finally:
        h.close()


def test_timeouts_are_enforced_abandoned_calls_are_declared_and_the_other_channel_still_answers(tmp_path):
    cfg = MultiConfig(retrieval_timeout_s=0.5, reader_timeout_s=0.5)
    runner, h = build_stack(tmp_path, config=cfg, doc=FakeDocumentBackend(delay_s=2.0))
    try:
        t0 = time.perf_counter()
        r = answer_of(runner, h)
        assert time.perf_counter() - t0 < 5.0 and r["channels"]["document"]["status"] == "timeout" and r["outcome"] == "answered_partial" and BOARD_FACT in r["answer"]
        assert any("abandoned" in x and "cannot be cancelled" in x for x in r["limits"]) and "best effort" in r["deadline"]["cancellation"]
    finally:
        h.close()
    runner, h = build_stack(tmp_path / "r", config=cfg, reader=ExtractiveReader(delay_s=2.0))
    try:
        r = answer_of(runner, h)
        assert r["outcome"] == "failed" and r["answer"] is None and r["reader_calls"][-1]["status"] == "timeout" and r["reader_budget"]["made"] == ["observer", "final_reader"], "the timed-out call still counts against the budget"
    finally:
        h.close()


def test_a_short_request_deadline_skips_the_observer_and_the_reader_instead_of_overrunning(stack):
    runner, h = stack
    r = answer_of(runner, h, deadline=6.0)
    assert not h.transport.requests and r["reader_budget"]["made"] == ["final_reader"] and r["reader_calls"][0]["stage"] == "observer" and r["reader_calls"][0]["made"] is False
    assert any("DEADLINE_BEFORE_OBSERVER" in json.dumps(c["error"]) for c in r["reader_calls"][:1]) and any("observation unavailable" in d for d in r["degraded"])
    assert r["deadline"]["budget_s"] == 6.0 and r["stages_ms"]["total"] < 6000 and BOARD_FACT not in r["answer"]
    r2 = answer_of(runner, h, deadline=1.0)
    assert r2["outcome"] == "failed" and r2["reader_budget"]["made"] == [] and r2["answer"] is None


def test_observations_keep_a_valid_time_tag_or_are_linked_to_the_whole_clip():
    obs = parse_observations("- The board shows m = 5 slots [t=0:12]\n- The lecturer talks about chains\n- nothing relevant\n- bad tag line here [t=9:59]\nx", 10.0, 20.0)
    assert [(o["link"], o["t0"], o["t1"]) for o in obs] == [("time_tag", 12, 12), ("clip", 10.0, 20.0), ("clip", 10.0, 20.0)]
    assert "nothing relevant" not in json.dumps(obs) and "[t=" not in json.dumps(obs)


# ------------------------------------------------------------------------------------------------- the front door
def test_dispatch_selects_the_multi_channel_workflow_only_from_explicit_channels_and_rejects_conflicts():
    chans = [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture"}]
    d = decide(OmniQuery(query="q", channels=chans))
    assert d.backend == "multi" and d.rule == "R0" and d.to_dict()["single_backend"] is False
    assert decide(OmniQuery(query="q", lectures=["l"])).backend == "lecture" and decide(OmniQuery(query="q")).backend == "live"
    for kw in ({"lectures": ["l"]}, {"corpus_scope": "x"}, {"retrieval_only": True}, {"backend": "live"}):
        with pytest.raises(OmniRejected) as e:
            decide(OmniQuery(query="q", channels=chans, **kw))
        assert e.value.error_code == "CONFLICTING_TARGETS"
    d_img = decide(OmniQuery(query="q", channels=chans, image="data:image/png;base64,AAAA"))              # M5-B: an image is a supported query input of the multi-channel workflow
    assert d_img.backend == "multi" and d_img.plan.mode == "MULTI_QUERY" and d_img.plan.used["image"]
    from src.gateway.omni_inputs import InputRejected

    with pytest.raises(InputRejected) as e:                                                                   # a video with a separate audio file is ambiguous and refused, typed
        decide(OmniQuery(query="q", channels=chans, video="data:video/mp4;base64,AAAA", audio="data:audio/wav;base64,AAAA"))
    assert e.value.error_code == "UNSUPPORTED_INPUT_COMBINATION"
    for q in (OmniQuery(query="q", channels=[]), OmniQuery(query="q", backend="multi")):
        with pytest.raises(OmniRejected) as e:
            decide(q)
        assert e.value.error_code == "UNSUPPORTED_OPTION"


@pytest.fixture
def api(tmp_path, monkeypatch):
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    runner, h = build_stack(tmp_path)
    app = create_app(executors={"multi": MultiExecutor(lambda: runner)}, load_env=False)
    yield TestClient(app, raise_server_exceptions=False), h
    h.close()
    global_admission_controller.reset()


def test_the_route_serves_the_workflow_in_the_unified_envelope_with_the_manifest(api):
    client, h = api
    body = {"query": Q, "channels": BOTH(h)}
    caps = client.get("/v1/omni/capabilities").json()
    assert "multi" in caps["backends_configured"] and "config" in caps and caps["config"]["note"]
    r = client.post("/v1/omni/ask", json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["backend"] == "multi" and j["dispatch"]["rule"] == "R0" and j["outcome"] == "answered" and j["ok"] and DOC_FACT in j["answer"] and BOARD_FACT in j["answer"]
    assert j["evidence"]["manifest"]["counts"]["delivered"] >= 3 and j["evidence"]["missing_channels"] == {} and j["route"]["reader_calls"] == ["observer", "final_reader"]
    assert {c["id"] for c in j["citations"]} >= {"docA_p12"} and j["native"]["schema"] == "omni.multichannel/v1"


def test_the_route_rejects_malformed_channel_requests_with_typed_errors_and_never_a_200(api):
    client, h = api
    cases = [({"query": "q", "channels": [{"channel": "web"}]}, 422), ({"query": "q", "channels": [{"channel": "document"}, {"channel": "document"}]}, 422),
             ({"query": "q", "channels": [{"channel": "lecture", "corpus_scope": "x"}]}, 422), ({"query": "q", "channels": [{"channel": "document", "lectures": ["a"]}]}, 422),
             ({"query": "q", "channels": [{"channel": "document", "corpus_scope": "x", "quota": 99}]}, 422), ({"query": "q", "channels": []}, 422),
             ({"query": "q", "channels": [{"channel": "lecture"}], "lectures": ["a"]}, 422)]
    for body, status in cases:
        assert client.post("/v1/omni/ask", json=body).status_code == status, body
    failing = client.post("/v1/omni/ask", json={"query": Q, "channels": [{"channel": "document", "corpus_scope": "not_authorised"}]})
    j = failing.json()
    assert failing.status_code == 502 and j["error_code"] == "BACKEND_REPORTED_FAILURE" and j["details"]["outcome"] == "failed" and j["details"]["evidence"]["manifest"]["entries"] == []


def test_an_app_without_the_workflow_answers_503_for_channels(tmp_path, monkeypatch):
    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    global_admission_controller.reset()
    app = create_app(executors={"live": object()}, load_env=False)
    r = TestClient(app, raise_server_exceptions=False).post("/v1/omni/ask", json={"query": "q", "channels": [{"channel": "document", "corpus_scope": "x"}]})
    assert r.status_code == 503 and "multi" in json.dumps(r.json())
    global_admission_controller.reset()


# ------------------------------------------------------------------------------------------------- approved audio-video windows
def test_a_moment_outside_the_approved_windows_is_never_sent_to_the_observer_and_the_gap_is_recorded(tmp_path):
    runner, h = build_stack(tmp_path)
    try:
        h.service.av_windows = {"SYN1": [(100.0, 200.0)]}                  # the synthetic lecture is 40 s long: no moment can yield an approved clip
        r = answer_of(runner, h)
        assert not h.transport.requests and r["reader_budget"]["made"] == ["final_reader"], "nothing was sent to the audio-video model"
        assert BOARD_FACT not in r["answer"] and DOC_FACT in r["answer"] and any("approved windows" in d for d in r["degraded"])
        moment = next(e for e in r["manifest"]["entries"] if e["origin"] == "original" and e["channel"] == "lecture")
        assert [s["form"] for s in moment["states"] if s["state"] == "delivered"] == ["text_shadow"] and "transformed" not in moment["state_set"]
    finally:
        h.close()


def test_the_best_ranked_clip_eligible_moment_is_observed_when_the_top_one_is_not():
    from src.omni.channels import ChannelResult
    from src.omni.multichannel import MultiChannelRunner, ObserverResult

    def moment(rank, mid, t0):
        c = cand("lecture", rank, mid, f"spoken words of {mid} about hash tables and slots")
        c.native_modality, c.locator, c.extra = "audio_video_segment", {"moment_id": mid, "lecture_id": "L", "t0": t0, "t1": t0 + 60}, {"moment": {"moment_id": mid}}
        return c

    class Lec:
        backend = "lecture"

        def search(self, q, spec, quota, deadline_s, rid):
            return ChannelResult("lecture", "lecture", OK, [moment(1, "L@10-70", 10.0), moment(2, "L@500-560", 500.0)], quota=quota)

    class Picky:
        def __init__(self):
            self.asked, self.observed = [], []

        def preflight(self, c, question=None):
            self.asked.append(c.candidate_id)
            return {"ok": c.candidate_id == "L@500-560", "reason": "outside the approved windows"}

        def observe(self, c, question, timeout_s):
            self.observed.append(c.candidate_id)
            return ObserverResult("ok", [{"text": "the board shows m = 5 slots", "t0": 505.0, "t1": 505.0, "link": "time_tag"}], {"moment_id": c.candidate_id, "t0": 500.0, "t1": 530.0, "segments": [[500.0, 530.0]]}, "raw", None, "MiniCPM-o")

    picky = Picky()
    reader = ExtractiveReader()
    r = MultiChannelRunner({"lecture": Lec()}, picky, reader, MultiConfig()).run("how many slots on the board", [{"channel": "lecture"}], "rid", 60.0)
    assert picky.asked == ["L@10-70", "L@500-560"] and picky.observed == ["L@500-560"], "the top moment was skipped without a model call"
    assert r["outcome"] == "answered" and "m = 5 slots" in r["answer"] and r["reader_budget"]["made"] == ["observer", "final_reader"]
    ent = {e["entry_id"]: e for e in r["manifest"]["entries"]}
    top, used = ent["L@10-70"], ent["L@500-560"]
    assert "omitted" in top["state_set"] and "delivered" not in top["state_set"] and any(s["stage"] == "observer" and "not clip-eligible" in s["reason"] for s in top["states"])
    assert used["state_set"] == ["retrieved", "selected", "transformed", "omitted", "delivered"] and [s["stage"] for s in used["states"] if s["state"] == "omitted"] == ["fusion"], "omitted by fusion first, then chosen by the clip-eligibility step"
    assert [e["derived_from"] for e in ent.values() if e["origin"] == "model_derived"] == [["L@500-560"]]


def test_a_citation_range_over_existing_ids_is_expanded_and_nothing_else_is_rewritten():
    from src.omni.multichannel import expand_citation_ranges

    known = {"obs:m@1-2:1", "obs:m@1-2:2", "obs:m@1-2:3", "doc#1"}
    assert expand_citation_ranges("Seen [obs:m@1-2:1-3]. Also [doc#1].", known) == "Seen [obs:m@1-2:1][obs:m@1-2:2][obs:m@1-2:3]. Also [doc#1]."
    assert expand_citation_ranges("Seen [obs:m@1-2:1-4].", known) == "Seen [obs:m@1-2:1-4].", "an id that does not exist is not invented"
    assert expand_citation_ranges("[t=0:10-0:20]", known) == "[t=0:10-0:20]"


def test_uncited_sentences_that_are_not_statements_of_missing_evidence_are_reported_as_unsupported_claims():
    from src.omni.multichannel import unsupported_claims

    sup = {"uncited_sentences": ["Memoization stores the result so that later calls reuse it.", "However, the evidence does not specify the number of calls.", "The lecturer does not explicitly describe this.",
                                 "No evidence was available from the lecture."]}
    assert unsupported_claims(sup) == ["Memoization stores the result so that later calls reuse it."]
    assert unsupported_claims(None) == []


def test_a_reader_that_asserts_the_missing_sources_fact_has_it_withheld_and_the_gap_stated(tmp_path):
    """The C3 / C6 failure of the real smoke: the lecture is absent (not requested, or not served) and the reader writes the lecture's fact from its own knowledge."""
    class Leaky(ExtractiveReader):
        def read(self, prompt, media=None):
            out = super().read(prompt, media)
            out["text"] += f" The lecturer explains that the board shows {BOARD_FACT}."
            return out

    for spec_fn in (lambda h: [{"channel": "document", "corpus_scope": "dsnotes"}],
                    lambda h: [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "lecture", "lectures": ["not_served"]}]):
        runner, h = build_stack(tmp_path / str(id(spec_fn)), reader=Leaky())
        try:
            r = answer_of(runner, h, spec_fn(h))
            assert BOARD_FACT in r["answer_raw"] and BOARD_FACT not in r["answer"] and DOC_FACT in r["answer"], "the leak is in the raw answer only"
            assert [w["status"] for w in r["grounding"]["withheld"]] == ["uncited"] and r["unsupported_claims"]
            assert r["citations"]["by_channel"] == {"document": ["docA_p12"]} and any("withheld" in x for x in r["outcome_reasons"])
        finally:
            h.close()
