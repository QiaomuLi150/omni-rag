"""M2-C harness: preflight, staging, the fail-closed gate, delivery and classification rules, and the whole run with NO upstream. CPU only; no shared service is contacted."""

import json
from pathlib import Path

import pytest

from bench import dev_bench as db
from research.experiments import omni_m2c as m2c
from bench import omni_smoke as sm

pytestmark = pytest.mark.skipif(not (db.BENCH_DIR / "dev_cases.jsonl").is_file(), reason="DEV-UNIFIED-v2 not present")
ROW = {r.id: r for r in sm.MATRIX}


@pytest.fixture(scope="module")
def pre(tmp_path_factory):
    return m2c.preflight(tmp_path_factory.mktemp("pre"), keep_staged=False)


def test_the_43_cases_split_18_and_25_and_equal_the_predetermined_plan(pre):
    cases = m2c.m2c_cases()
    assert [sum(1 for c in cases if c[0] == s) for s in (3, 4)] == [18, 25] and len({c[2]["case_id"] for c in cases}) == 43
    assert pre["ok"], [c for c in pre["checks"] if not c["ok"]]
    assert {r.id for _, r, _, _ in cases} == set(m2c.STAGE_ROWS[3]) | set(m2c.STAGE_ROWS[4])


def test_caps_are_the_authorised_new_ceilings_and_the_predicted_use_fits_them(pre):
    assert m2c.CAPS_M2C == {"embedding": 48, "reranker": 80, "qdrant": 120, "reasoner": 40, "minicpmo": 60}
    st = pre["stage_totals"]
    for s in ("3", "4"):
        assert all(st[s]["ceiling"][k] <= m2c.CAPS_M2C[k] for k in m2c.CAPS_M2C)
    assert st["3"]["expected"]["reasoner"] + st["4"]["expected"]["reasoner"] <= 40 and st["3"]["expected"]["minicpmo"] + st["4"]["expected"]["minicpmo"] <= 60
    assert all(st[s]["expected"][k] == 0 for s in ("3", "4") for k in ("embedding", "reranker", "qdrant")), "no retrieval service is planned for these requests"


def test_the_prediction_reproduces_the_pilots_measured_minicpm_calls_for_its_clips(pre):
    by = {p["case_id"]: p for p in pre["predicted_use"]}
    assert by["msr-vtt_143814"]["expected"]["minicpmo"] == 3, "the pilot measured 3 MiniCPM-o calls (2 ASR windows + 1 video) for this 13 s video"
    cv = by["common_voice_7ff76622d69454b" + next(c for c in by if c.startswith("common_voice_7ff76622d69454b"))[len("common_voice_7ff76622d69454b"):]]
    assert cv["expected"]["minicpmo"] == 1, "the pilot measured 1 call for this 9.5 s clip"


def test_staging_copies_only_the_required_assets_verifies_hashes_and_is_private(tmp_path):
    cases = m2c.m2c_cases(stage=4)[:3]
    staged = m2c.stage_media(cases, tmp_path / "s")
    assert len(staged) == 3 and all(s["matches_dev_manifest_hash"] for s in staged.values())
    assert (tmp_path / "s").stat().st_mode & 0o777 == 0o700 and all(Path(s["staged"]).stat().st_mode & 0o777 == 0o600 for s in staged.values())
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == sorted(s["staged_name"] for s in staged.values())
    req = cases[0][3]
    assert m2c.staged_request(req, staged[cases[0][2]["case_id"]])[staged[cases[0][2]["case_id"]]["kind"]] == staged[cases[0][2]["case_id"]]["staged"]


def call(role, **kw):
    return {"seq": 1, "role": role, "client": "c", "method": "m", "endpoint": "e", "wall_ms": 1.0, **kw}


def test_delivery_check_tells_native_media_from_asr_text_and_from_nothing():
    staged = {"staged_name": "05_x.png", "sha256_16": "abcd" * 4}
    img = m2c.delivery_check(ROW["IMG-QA-DOC"], staged, [call("reader", args={"media": [{"kind": "image", "name": "05_x.png"}]})], ["user_image"])
    assert img["state"] == "native_media_to_answering_model" and img["identity_verified_by_name_or_hash"] is True and img["intended_input_delivered"] is True
    other = m2c.delivery_check(ROW["IMG-QA-DOC"], staged, [call("reader", args={"media": [{"kind": "image", "name": "other.png"}]})], [])
    assert other["identity_verified_by_name_or_hash"] is False, "an image arrived but it is not the intended file"
    none = m2c.delivery_check(ROW["IMG-QA-DOC"], staged, [call("reader", args={"media": []})], [])
    assert none["state"] == "not_delivered" and none["intended_input_delivered"] is False
    aud = {"staged_name": "20_a.wav", "sha256_16": "ffff" * 4}
    asr = m2c.delivery_check(ROW["AUD-QA-CLO"], aud, [call("asr", args={"media": [{"kind": "audio", "sha256_16": "0" * 16}]}), call("reader", args={"media": []})], [])
    assert asr["state"] == "asr_text_only" and asr["intended_input_delivered"] is False, "a sound question answered from a transcript did not get the audio"
    cv = m2c.delivery_check(ROW["AUD-ASR-CV"], aud, [call("asr", args={"media": [{"kind": "audio"}]})], [])
    assert cv["state"] == "asr_text_only" and cv["intended_input_delivered"] is True, "for a transcription request the ASR call IS the intended delivery"
    vid = m2c.delivery_check(ROW["VID-FUN-MSR"], {"staged_name": "v.mp4", "sha256_16": "1" * 16}, [call("asr", args={"media": [{"kind": "audio"}]}), call("reader", args={"media": [{"kind": "video", "name": "v.mp4"}]})], [])
    assert vid["state"] == "native_media_to_answering_model" and vid["asr_derived_text_also_used"] is True


def test_delivery_check_for_supplied_context_requires_the_evidence_id_in_the_reader_prompt():
    ok = m2c.delivery_check(ROW["TXT-QA-FIN"], None, [call("reader", args={"prompt_chars": 100}, evidence_ids=["request_context_ab"])], ["request_context_ab"])
    assert ok["intended_input_delivered"] is True
    bad = m2c.delivery_check(ROW["TXT-QA-FIN"], None, [call("reader", args={"prompt_chars": 100}, evidence_ids=[])], ["request_context_ab"])
    assert bad["intended_input_delivered"] is False


def rec(row_id, **kw):
    base = {"ok": True, "outcome_class": "answered", "route": {"backend_route": m2c.EXPECTED_ROUTE[row_id][0], "backend_route_reason": m2c.EXPECTED_ROUTE[row_id][1]}, "delivery": {"intended_input_delivered": True},
            "scoring": {"answer": {}}, "evidence_record": {"abstention": None}}
    base.update(kw)
    return base


def test_each_answer_is_classified_into_exactly_one_layer():
    cls = lambda rid, **kw: m2c.classify_answer(ROW[rid], rec(rid, **kw))["label"]
    assert cls("TXT-QA-FIN", scoring={"answer": {"numeric_match": 1.0}}) == "correct"
    assert cls("TXT-QA-FIN", scoring={"answer": {"numeric_match": 0.0}}) == "reader_error"
    assert cls("TXT-QA-FIN", scoring={"answer": {"numeric_match": 0.0, "numeric_any": 1.0}}) == "wrong_by_primary_but_gold_present_in_answer"
    assert cls("IMG-QA-DOC", scoring={"answer": {"anls": 0.4, "contains_gold": 0.0}}) == "reader_error" and cls("IMG-QA-DOC", scoring={"answer": {"anls": 0.9}}) == "correct"
    assert cls("AUD-ASR-CV", scoring={"answer": {"wer": 0.07}}) == "correct" and cls("AUD-ASR-CV", scoring={"answer": {"wer": 0.5}}) == "reader_error"
    assert cls("AUD-QA-CLO", scoring={"answer": {"word_match": 0.0, "yes_no_parsed": 0.0}}) == "unparseable_answer"
    assert cls("AUD-QA-CLO", delivery={"intended_input_delivered": False}) == "evidence_delivery_failure"
    assert cls("TXT-QA-FIN", ok=False, error={"error_code": "BACKEND_REPORTED_FAILURE"}) == "runtime_failure"
    assert cls("TXT-QA-FIN", outcome_class="abstained", evidence_record={"abstention": {"cause": "relevance_floor"}}) == "abstained"
    assert cls("VID-FUN-MSR") == "functional_completed" and cls("VID-FUN-MSR", outcome_class="abstained") == "abstained"
    dev = m2c.classify_answer(ROW["IMG-QA-DOC"], rec("IMG-QA-DOC", route={"backend_route": "QWEN_TEXT", "backend_route_reason": "X"}, scoring={"answer": {"anls": 1.0}}))
    assert dev["label"] == "correct" and dev["routing_deviation"]["got"] == ["QWEN_TEXT", "X"], "a route other than the pilot's is reported, not hidden"


def test_rehearsal_runs_all_43_cases_without_an_upstream_and_blocks_whisper(tmp_path):
    rc = m2c.run(tmp_path, live=False, authorized_by="rehearsal")
    t = json.loads((tmp_path / "m2c_traces.json").read_text())
    assert rc == 0 and len(t["traces"]) == 43 and all(v == 0 for v in t["totals_used"].values()) and t["caps"] == m2c.CAPS_M2C
    assert t["staged_media_removed"] is True and not (tmp_path / "staged_media").exists() and t["app_log_whisper_loaded"] == 0 and t["app_log_media_outside_roots"] == 0 and t["app_log_guard_refusals"] == 0
    assert len(t["media_roots"]) == 1 and t["media_roots"][0].endswith("staged_media")
    required = ("stage", "matrix_id", "dataset", "case_id", "query", "attached", "route", "selected_ids", "delivered_ids", "candidates", "raw_model_output", "answer_returned", "answer_scored_text", "gold_answer",
                "scoring", "citations", "grounding", "delivery", "evidence_record", "recorder", "timings_ms", "service_calls", "abstained", "fallbacks", "failures", "classification", "unexpected_service_use")
    for x in t["traces"]:
        assert all(k in x for k in required), [k for k in required if k not in x]
    cv = [x for x in t["traces"] if x["matrix_id"] == "AUD-ASR-CV"]
    assert cv and all(not x["ok"] and x["classification"]["label"] == "runtime_failure" for x in cv), "a failed transcription (MiniCPM-o refused, Whisper blocked) is a failure, not an empty transcript"
    assert all(any(e["kind"] == "asr_fallback_blocked" for e in x["recorder"]["events"]) for x in cv)
    s = json.loads((tmp_path / "scores_derived.json").read_text())
    assert s["n"] == 43 and s["differs_from_in_run_scores"] == []
    assert (tmp_path / "stage3_traces.json").is_file() and (tmp_path / "stage4_traces.json").is_file()


def test_a_case_whose_staged_asset_is_missing_is_not_sent_and_no_substitute_runs(tmp_path, monkeypatch):
    real = m2c.stage_media

    def stage_then_lose_one(cases, dest):
        out = real(cases, dest)
        victim = next(s for cid, s in out.items() if s["kind"] == "audio")
        Path(victim["staged"]).unlink()
        stage_then_lose_one.victim = next(cid for cid, s in out.items() if s is victim)
        return out

    monkeypatch.setattr(m2c, "stage_media", stage_then_lose_one)
    # the preflight itself must refuse (a required asset is not readable) ...
    rc = m2c.run(tmp_path, live=False, authorized_by="rehearsal")
    assert rc == 2 and not (tmp_path / "m2c_traces.json").exists() and not (tmp_path / "staged_media").exists(), "nothing was evaluated and the staging folder was removed"
    pre = json.loads((tmp_path / "preflight.json").read_text())
    assert any(not c["ok"] and "covered and readable" in c["check"] for c in pre["checks"])
