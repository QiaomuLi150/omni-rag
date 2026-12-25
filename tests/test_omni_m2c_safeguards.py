"""M2-C Part A safeguards, on CPU with fakes: fail-closed media-root coverage, pass-specific reranker/floor records, observed (not masked) embedding failures, fail-closed ASR."""

import logging
import types

import pytest
from fastapi.testclient import TestClient

from api.admission import global_admission_controller
from api.omni_app import create_app
from api.routes.omni import LiveExecutor
from bench.omni_fakes import FakeController
from src.agent.schemas import AgentOutcome
from src.omni import asr_guard
from src.omni import evidence as ev
from src.omni import media as md
from src.omni import recorder as rc


# ------------------------------------------------------------------------------------------------- media-root coverage
def test_an_asset_inside_an_approved_root_is_covered_and_one_outside_is_refused_with_a_typed_code(tmp_path):
    a, b = tmp_path / "ok", tmp_path / "other"
    a.mkdir(); b.mkdir()
    good, bad = a / "x.png", b / "y.png"
    good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20); bad.write_bytes(b"\x89PNG" + b"0" * 20)
    assert md.check_asset("image", str(good), [a.resolve()])["covered"] is True
    with pytest.raises(md.MediaCoverageError) as e:
        md.check_asset("image", str(bad), [a.resolve()])
    assert e.value.code == md.NOT_COVERED and str(tmp_path) not in str(e.value.details), "details carry the file name, not server paths"


def test_missing_empty_traversal_symlink_and_unset_roots_all_fail_closed(tmp_path):
    root = tmp_path / "root"; outside = tmp_path / "outside"
    root.mkdir(); outside.mkdir()
    (outside / "secret.wav").write_bytes(b"RIFF" + b"0" * 30)
    (root / "empty.wav").write_bytes(b"")
    (root / "link.wav").symlink_to(outside / "secret.wav")
    codes = {}
    for label, value, roots in (("missing", str(root / "nope.wav"), [root.resolve()]), ("empty", str(root / "empty.wav"), [root.resolve()]),
                                ("traversal", str(root / ".." / "outside" / "secret.wav"), [root.resolve()]), ("symlink", str(root / "link.wav"), [root.resolve()]),
                                ("no_roots", str(root / "empty.wav"), [])):
        with pytest.raises(md.MediaCoverageError) as e:
            md.check_asset("audio", value, roots)
        codes[label] = e.value.code
    assert codes == {"missing": md.NOT_FOUND, "empty": md.EMPTY, "traversal": md.NOT_COVERED, "symlink": md.NOT_COVERED, "no_roots": md.ROOTS_UNSET}


def test_uploads_are_not_paths_and_unset_media_roots_approve_nothing(tmp_path, monkeypatch):
    assert md.check_request_media({"image": "data:image/png;base64,AAAA"}, [])[0]["origin"] == "upload"
    monkeypatch.delenv("MMR_MEDIA_ROOTS", raising=False)
    assert md.approved_roots() == [], "unlike the gateway there is no wide default: unset approves nothing"
    monkeypatch.setenv("MMR_OMNI_REQUIRE_MEDIA_ROOTS", "1")
    with pytest.raises(RuntimeError):
        md.require_roots_from_env()
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))
    md.require_roots_from_env()


def test_roots_must_be_the_folders_of_the_required_assets_not_wider(tmp_path):
    d = tmp_path / "a"; d.mkdir()
    f = d / "x.wav"; f.write_bytes(b"1")
    assert md.roots_are_minimal([d.resolve()], [str(f)])["ok"]
    wide = md.roots_are_minimal([tmp_path.resolve()], [str(f)])
    assert not wide["ok"] and wide["roots_not_the_folder_of_a_required_asset"]
    assert md.roots_are_minimal([d.resolve()], [str(f), str(tmp_path / "gone.wav")])["uncovered"] == [str(tmp_path / "gone.wav")]


@pytest.fixture
def live_app(monkeypatch):
    for n in ("MMR_API_KEYS", "MMR_API_KEYS_FILE", "MMR_OMNI_REQUIRE_AUTH"):
        monkeypatch.delenv(n, raising=False)
    global_admission_controller.reset()
    ctl = FakeController()
    app = create_app(executors={"live": LiveExecutor(lambda: ctl)}, load_env=False)
    yield TestClient(app, raise_server_exceptions=False), ctl
    global_admission_controller.reset()


def test_the_route_refuses_an_uncovered_attachment_before_any_backend_runs(live_app, tmp_path, monkeypatch):
    client, ctl = live_app
    root = tmp_path / "root"; root.mkdir()
    other = tmp_path / "other"; other.mkdir()
    inside, outside = root / "a.wav", other / "b.wav"
    inside.write_bytes(b"RIFF" + b"0" * 40); outside.write_bytes(b"RIFF" + b"0" * 40)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(root))
    n0 = len(getattr(ctl, "calls", []))
    r = client.post("/v1/omni/ask", json={"query": "transcribe", "audio": str(outside)})
    assert r.status_code == 422 and r.json()["error_code"] == md.NOT_COVERED and len(getattr(ctl, "calls", [])) == n0, "typed validation failure; no substitute, no backend call"
    ok = client.post("/v1/omni/ask", json={"query": "what is this", "audio": str(inside)})
    assert ok.status_code == 200 and ok.json()["media_coverage"] == [{"kind": "audio", "name": "a.wav", "bytes": 44, "covered": True}]


def test_a_media_root_that_is_set_but_empty_refuses_server_paths(live_app, tmp_path, monkeypatch):
    client, _ = live_app
    f = tmp_path / "a.wav"; f.write_bytes(b"RIFF" + b"0" * 40)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", "")
    r = client.post("/v1/omni/ask", json={"query": "q", "audio": str(f)})
    assert r.status_code == 422 and r.json()["error_code"] == md.ROOTS_UNSET


def test_a_corpus_media_file_dropped_by_the_gateway_is_visible_on_the_request(tmp_path):
    h = rc.RecorderHub(None)
    h.install(types.SimpleNamespace(gateway=types.SimpleNamespace(provider=None, embed_text=lambda *a, **k: None, embed_multimodal=lambda *a, **k: None, rerank=lambda *a, **k: None, generate=lambda *a, **k: None),
                                    minicpm=types.SimpleNamespace(generate_text=lambda *a, **k: None, generate_image=lambda *a, **k: None, generate_audio=lambda *a, **k: None, generate_video=lambda *a, **k: None,
                                                                  base_url="http://x")))
    rec = h.begin("r-drop")
    logging.getLogger("production_controller").warning("Media file %s of a corpus item is outside MMR_MEDIA_ROOTS; it is not served", "/data/msrvtt/frames/f1.jpg")
    logging.getLogger("production_controller").warning("something unrelated")
    s = h.end(rec)
    assert s["events"] == [{"kind": "media_dropped_outside_roots", "t_offset_ms": s["events"][0]["t_offset_ms"], "name": "f1.jpg"}], "the file NAME is kept, not the server path"


# ------------------------------------------------------------------------------------------------- ASR fail-closed
def test_the_whisper_fallback_raises_and_nothing_is_loaded_when_minicpm_asr_fails(monkeypatch, tmp_path):
    import src.audio as audio

    monkeypatch.setattr(audio, "_transcribe_with_whisper", audio._transcribe_with_whisper)      # snapshot for restoration
    monkeypatch.setattr(audio, "_load_whisper_model", audio._load_whisper_model)
    monkeypatch.setattr(asr_guard.GUARD, "installed", False)
    monkeypatch.setattr(asr_guard.GUARD, "attempts", [])
    loaded = []
    monkeypatch.setattr(audio, "_transcribe_with_minicpm", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("MiniCPM-o unreachable")))
    asr_guard.install()
    h = rc.RecorderHub(None)
    rec = h.begin("asr1")
    with pytest.raises(asr_guard.AsrFallbackBlocked) as e:
        audio.transcribe_audio_path(str(tmp_path / "x.wav"), "x.wav")
    s = h.end(rec)
    assert e.value.error_code == "ASR_FALLBACK_BLOCKED" and asr_guard.GUARD.status() == {"fail_closed": True, "blocked_attempts": 1} and not loaded
    assert [x["kind"] for x in s["events"]] == ["asr_fallback_blocked"], "the blocked attempt is recorded on the request"
    with pytest.raises(asr_guard.AsrFallbackBlocked):
        audio._load_whisper_model("base")                               # the loader itself is closed too


def test_the_guard_is_off_unless_the_experiment_enables_it(monkeypatch):
    monkeypatch.delenv(asr_guard.ENV, raising=False)
    monkeypatch.setattr(asr_guard.GUARD, "installed", False)
    assert asr_guard.install_from_env() is None and asr_guard.GUARD.status()["fail_closed"] is False


# ------------------------------------------------------------------------------------------------- pass-specific scores, the floor, abstention cause
def passes(*specs):
    return [{"pass": i + 1, "output_order": [{"rank": r + 1, "id": cid, "score": sc} for r, (cid, sc) in enumerate(sorted(p.items(), key=lambda kv: -kv[1]))]} for i, p in enumerate(specs)]


def test_the_floor_record_names_the_pass_that_supplied_the_best_score_and_does_not_merge_passes():
    ledger = [{"candidate_id": "a", "reranker_score": 0.36, "reranker_rank": 1}, {"candidate_id": "b", "reranker_score": 0.53, "reranker_rank": 2}]
    ps = passes({"a": 0.30, "b": 0.53}, {"a": 0.36})                 # pass 1 text over all, pass 2 image for the leader only
    rec = ev.relevance_floor_record({"best_relevance": 0.53, "citation_verifier_status": "VERIFIED"}, ledger, ps, {"value": 0.5, "source": "registry scope vidore_dev"}, ev.ANSWERED)
    assert rec["decision"] == "passed" and rec["best_from_recorded_passes"]["pass"] == 1 and rec["reconciles_with_recorded_passes"] is True
    assert [(p["pass"], p["clears_floor"]) for p in rec["per_pass"]] == [(1, True), (2, False)], "pass 2 alone would NOT clear the floor; the controller counts the higher score"
    fr = ev.final_ranking_record(ev._score_passes(ledger, ps))
    assert fr["mixed_passes_in_final_ranking"] is True and fr["candidates_by_pass_of_final_score"] == {"2": 1, "1": 1}


def test_a_threshold_abstention_is_recorded_separately_from_other_abstentions():
    ps = passes({"a": 0.2, "b": 0.1})
    tel = {"best_relevance": 0.2, "citation_verifier_status": "NOT_RELEVANT_TO_CORPUS", "primary_failure_reason": "RETRIEVAL_INSUFFICIENT"}
    rec = ev.relevance_floor_record(tel, [{"candidate_id": "a"}, {"candidate_id": "b"}], ps, {"value": 0.5, "source": "env MMR_RELEVANCE_FLOOR"}, ev.ABSTAINED)
    assert rec["threshold_abstention"] is True
    assert ev.abstention_cause(tel, ev.ABSTAINED, rec) == {"cause": "relevance_floor", "primary_failure_reason": "RETRIEVAL_INSUFFICIENT", "citation_verifier_status": "NOT_RELEVANT_TO_CORPUS", "potentially_caused_by_threshold": True}
    other = ev.abstention_cause({"primary_failure_reason": "ASR_FAILED"}, ev.ABSTAINED, None)
    assert other["cause"] == "asr_failed" and other["potentially_caused_by_threshold"] is False
    assert ev.abstention_cause({}, ev.ANSWERED, None) is None


def test_no_floor_is_recorded_for_requests_it_does_not_apply_to():
    rec = ev.relevance_floor_record({"best_relevance": None}, None, [], None, ev.ANSWERED)
    assert rec["evaluated"] is False and rec["decision"] == "not_evaluated" and rec["threshold_abstention"] is False


# ------------------------------------------------------------------------------------------------- embedding failures are not empty retrievals
def recorder_summary(embed_error=None, embed_ok_after=False, zero_vector=False):
    hub = rc.RecorderHub(None)
    r = hub.begin("e1")
    base = {"_t_start": r.started, "client": "gateway", "method": "embed_text", "role": "embed", "endpoint": "http://emb", "args": {"n_texts": 1}}
    if embed_error:
        r.add({**base, "wall_ms": 5.0, "error": embed_error, "sent": True})
    if embed_ok_after or zero_vector or not embed_error:
        r.add({**base, "_t_start": r.started, "wall_ms": 5.0, "result": {"n_vectors": 1, "dimension": 2048, "any_zero_or_nan": zero_vector}})
    return hub.end(r)


def abstained_native():
    return FakeController(outcome=AgentOutcome.ABSTAINED_NO_EVIDENCE, ranked=0, deliver=False).execute("q", request_id="e1", corpus_scope="coco_dev").to_dict() | {"evidence": [], "citations": []}


def test_an_unrecovered_embedding_error_is_a_failure_not_an_empty_retrieval():
    u = ev.normalise_live_response(abstained_native(), recorder=recorder_summary(embed_error="ConnectionError: refused"), recorder_enabled=True)
    assert u.outcome_class == ev.FAILED and not u.ok and u.native["outcome"] != "FAILED", "the backend's own outcome stays in native"
    assert u.errors[-1]["code"] == "UPSTREAM_EMBEDDING_FAILED_MASKED" and u.evidence["upstream_errors_observed"][0]["recovered"] is False
    assert any("not distinguishable" in g for g in u.provenance_gaps), "the limitation is disclosed"


def test_a_recovered_embedding_error_and_a_clean_empty_result_are_not_called_failures():
    rec = ev.normalise_live_response(abstained_native(), recorder=recorder_summary(embed_error="Timeout", embed_ok_after=True), recorder_enabled=True)
    assert rec.outcome_class == ev.ABSTAINED and "UPSTREAM_EMBED_ERROR_RECOVERED" in rec.failures
    clean = ev.normalise_live_response(abstained_native(), recorder=recorder_summary(), recorder_enabled=True)
    assert clean.outcome_class == ev.ABSTAINED and not clean.failures and clean.evidence["abstention"]["cause"] in ("other", "retrieval_empty")


def test_a_zero_embedding_vector_is_an_anomaly_that_masks_nothing_silently():
    u = ev.normalise_live_response(abstained_native(), recorder=recorder_summary(zero_vector=True), recorder_enabled=True)
    assert u.outcome_class == ev.FAILED and u.evidence["upstream_anomalies_observed"][0]["any_zero_or_nan"] is True


def test_without_the_recorder_the_limitation_is_stated_not_a_failure_invented():
    u = ev.normalise_live_response(abstained_native(), recorder=None, recorder_enabled=False)
    assert u.outcome_class == ev.ABSTAINED and u.evidence["abstention"]["cause"].startswith("unknown")


def test_evidence_forms_separate_native_media_from_asr_derived_text():
    def calls(*roles):
        hub = rc.RecorderHub(None)
        r = hub.begin("f")
        for role, deliv in roles:
            r.add({"_t_start": r.started, "client": "c", "method": "m", "role": role, "endpoint": "e", "wall_ms": 1.0, "delivered": deliv, "result": {}})
        return hub.end(r)

    native = ev.evidence_forms(calls(("reader", {"text": True, "audio": 1})))
    asr_only = ev.evidence_forms(calls(("asr", {"text": True, "audio": 1})))
    both = ev.evidence_forms(calls(("asr", {"audio": 1}), ("reader", {"text": True, "video": 1})))
    assert native["native_media_to_reader"] == {"audio": 1} and not native["answer_is_asr_transcript"] and native["asr_calls"] == 0
    assert asr_only["answer_is_asr_transcript"] is True and asr_only["native_media_to_reader"] == {}
    assert both["native_media_to_reader"] == {"video": 1} and both["asr_derived_text_in_reader_input"] is True


def asr_summary(error=True, blocked=True):
    hub = rc.RecorderHub(None)
    r = hub.begin("a1")
    if error:
        r.add({"_t_start": r.started, "client": "asr_client", "method": "generate_audio", "role": "asr", "endpoint": "http://mini", "args": {}, "wall_ms": 3.0, "error": "HTTP 503", "sent": True})
    if blocked:
        r.note_event("asr_fallback_blocked", {"what": "_transcribe_with_whisper"})
    return hub.end(r)


def test_an_asr_failure_reported_as_no_speech_is_a_failure_when_the_asr_call_raised():
    native = abstained_native()
    native["metrics"]["primary_failure_reason"] = "ASR_FAILED"
    u = ev.normalise_live_response(native, recorder=asr_summary(), recorder_enabled=True)
    assert u.outcome_class == ev.FAILED and u.errors[-1]["code"] == "UPSTREAM_ASR_FAILED_MASKED" and u.errors[-1]["asr_fallback_blocked"] == 1
    quiet = ev.normalise_live_response(native, recorder=asr_summary(error=False, blocked=False), recorder_enabled=True)
    assert quiet.outcome_class == ev.ABSTAINED, "an abstention with no observed ASR error stays an abstention (the clip may really hold no speech)"


# ------------------------------------------------------------------------------------------------- M2-D Part A: configured scope is not a search; ASR reader label
def native_with_timings(**timings):
    n = FakeController().execute("q", request_id="r9", corpus_scope="nfcorpus_dev").to_dict()
    n["metrics"]["timings"] = timings
    return n


def rec_with(*roles):
    hub = rc.RecorderHub(None)
    r = hub.begin("s")
    for role in roles:
        r.add({"_t_start": r.started, "client": "gateway", "method": "m", "role": role, "endpoint": "e", "wall_ms": 1.0, "args": {"candidates": [], "n_texts": 1}, "result": {"output": [], "n_vectors": 1, "dimension": 2048, "any_zero_or_nan": False}})
    return hub.end(r)


def test_a_corpus_is_reported_as_searched_only_when_a_search_is_observed():
    none = ev.normalise_live_response(native_with_timings(retrieval_total_ms=0.0))
    assert none.route["retrieval_performed"] is False and none.route["corpus_scope"] is None and none.route["corpus_collection"] is None
    assert none.route["corpus_configured"]["scope"] == "nfcorpus_dev", "the configured scope stays visible, labelled as not a search"
    timed = ev.normalise_live_response(native_with_timings(retrieval_total_ms=18.0))
    assert timed.route["retrieval_performed"] is True and timed.route["corpus_scope"] == "nfcorpus_dev"
    seen = ev.normalise_live_response(native_with_timings(), recorder=rec_with("embed", "rerank"), recorder_enabled=True)
    assert seen.route["retrieval_performed"] is True and seen.evidence["retrieval"]["signals"] == ["recorder: 1 embedding call(s)", "recorder: 1 rerank pass(es)"]
    unsearched = ev.normalise_live_response(native_with_timings(), recorder=rec_with("reader"), recorder_enabled=True)
    assert unsearched.route["corpus_scope"] is None and unsearched.evidence["retrieval"]["performed"] is False, "a stage ledger alone (supplied evidence, attachments) is not a retrieval"


def test_the_asr_route_never_reports_the_unconditional_whisper_label_as_the_reader():
    n = native_with_timings()
    n["metrics"].update(route_selected="ASR_QWEN", reasoner_model="faster-whisper auto")
    off = ev.normalise_live_response(n)
    assert off.route["reader"] is None and off.route["reader_label_trusted"] is False and off.route["reader_reported_by_backend"] == "faster-whisper auto"
    assert any("labels the reader 'faster-whisper' unconditionally" in g for g in off.provenance_gaps)
    hub = rc.RecorderHub(None)
    r = hub.begin("a")
    r.add({"_t_start": r.started, "client": "asr_client", "method": "generate_audio", "role": "asr", "endpoint": "http://mini:8004", "wall_ms": 1.0, "delivered": {"audio": 1}, "result": {"model": "openbmb/MiniCPM-o-4_5", "text_chars": 5}})
    on = ev.normalise_live_response(n, recorder=hub.end(r), recorder_enabled=True)
    assert on.route["reader"] == "openbmb/MiniCPM-o-4_5 @ http://mini:8004" and on.route["reader_label_conflict"] is True and on.route["reader_reported_by_backend"] == "faster-whisper auto"
