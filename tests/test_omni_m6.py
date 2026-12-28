"""M6 CPU acceptance: the frozen manifest, the per-stage funnel, the normal / oracle / closed-book / leave-one-modality-out harness (rehearsed with stand-in services), the review sheet and the relevance-signal comparison.

No model or service is called.  The tests that need the local DEV benchmark or the OCW lecture data skip when those are absent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.experiments import omni_m6_eval as E
from research.experiments import omni_m6_manifest as MF
from research.experiments import omni_m6_relevance as RL
from research.experiments import omni_m12_exposure_integrity as EI
from src.omni import funnel as FN

ROOT = Path(__file__).resolve().parents[1]
M6 = ROOT / "docs" / "sdd" / "omni" / "m6"
HAVE_DATA = MF.BENCH.exists() and MF.LECTURE_ROOT.exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="needs the local DEV-UNIFIED-v2 benchmark and the OCW lecture data")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((M6 / "manifest.json").read_text())


# ================================================================================================================================================================================================
# A. the frozen manifest
# ================================================================================================================================================================================================
def test_the_manifest_file_equals_its_recorded_hash(manifest):
    assert hashlib.sha256((M6 / "manifest.json").read_bytes()).hexdigest() == (M6 / "MANIFEST.sha256").read_text().split()[0]
    assert manifest["frozen_before_any_model_output"] is True and manifest["config"]["multi_config"]["support_gate"] is False


@needs_data
def test_the_selection_recomputed_from_the_sources_equals_the_frozen_manifest():
    ok, msg = MF.check()
    if not ok:
        assert EI.check()[0] and EI.m6_drift_is_only_recorded_exposure(), msg


def test_the_strata_label_kinds_and_sizes(manifest):
    cs = manifest["cases"]
    by = lambda k, v: [c for c in cs if c[k] == v]
    assert 15 <= len(cs) <= 25 and len({c["id"] for c in cs}) == len(cs)
    assert {c["stratum"] for c in cs} == {"regression_exposed", "validation_new", "negative"}
    assert len(by("stratum", "negative")) == 4 and all(c["expected_abstain"] for c in by("stratum", "negative"))
    assert {c["label_kind"] for c in cs} == {"answer_labeled", "retrieval_only", "abstention_control"}
    assert all(c["gold"].get("answer_aliases") or c["gold"].get("reference_answer") for c in cs if c["label_kind"] == "answer_labeled")
    assert all(c["gold"].get("relevance") for c in cs if c["label_kind"] == "retrieval_only")
    assert {c["modality"] for c in cs} >= {"text", "image", "audio", "lecture_video"}


def test_validation_cases_were_never_run_or_discussed_in_an_omni_milestone_artifact(manifest):
    val = [c for c in manifest["cases"] if c["stratum"] == "validation_new"]
    assert val and all(not c["exposure"]["omni_artifacts"] for c in val)
    assert manifest["exposure"]["validation_new_cases_with_an_omni_artifact"] == 0
    assert "DEV baseline, not an unbiased estimate" in manifest["exposure"]["statement"]
    assert all(c["exposure"]["omni_artifacts"] for c in manifest["cases"] if c["stratum"] == "regression_exposed")


def test_no_final_data_no_msrvtt_and_the_rights_gaps_are_stated(manifest):
    assert manifest["final_data"] == {"reservation_manifest": manifest["final_data"]["reservation_manifest"], "reserved_case_ids": 0, "accessed": False}
    assert not [c for c in manifest["cases"] if c["dataset"] == "MSR-VTT"] and not json.dumps(manifest["pools"]).count("MSR-VTT:")
    gaps = " ".join(manifest["rights_gaps"])
    assert "MSR-VTT" in gaps and "owner-recorded" in gaps and "Synthetic clips" in gaps and "approved windows" in gaps
    clotho = [c for c in manifest["cases"] if c["dataset"] == "Clotho" and c["stratum"] != "negative"]
    assert clotho and all(c["rights"]["status"] == "cleared_restricted" and c["rights"]["hash_equals_acquisition_provenance_and_p29a_manifest"] and "export, redistribution and public serving disabled" in c["rights"]["permitted"] for c in clotho)
    assert all(c["rights"]["status"] == "dataset_level_record_only" for c in manifest["cases"] if c["dataset"] in ("FinQA", "TAT-QA", "SciFact", "DocVQA", "ChartQA", "NFCorpus", "FiQA") and c["stratum"] != "negative")
    lec = [c for c in manifest["cases"] if c["pool"] == "lecture_l15"]
    assert lec and all(c["rights"]["licence"] == "CC-BY-NC-SA-4.0" for c in lec if "licence" in c["rights"])


def test_arms_follow_the_label_kind(manifest):
    for c in manifest["cases"]:
        arms = set(c["arms"])
        assert "normal" in arms
        if c["label_kind"] == "abstention_control":
            assert arms == {"normal"}
        if c["label_kind"] == "answer_labeled":
            assert {"oracle", "closed_book"} <= arms
        if c["label_kind"] == "retrieval_only":
            assert "closed_book" not in arms and "oracle" in arms
        if c["dataset"] == "Clotho" and c["stratum"] != "negative":
            assert "leave_one_modality_out" in arms


def test_pools_hold_their_gold_and_the_sources_of_the_negatives_exist(manifest):
    for pid, p in manifest["pools"].items():
        gold = {i["corpus_id"] for i in p["items"] if i["role"] == "gold"}
        need = {g for c in manifest["cases"] if c["pool"] == pid and c["stratum"] != "negative" for g in c["gold"]["corpus_ids"]}
        assert need == gold and p["n_distractors"] > 0 and not ({i["corpus_id"] for i in p["items"] if i["role"] == "distractor"} & gold)
    for c in manifest["cases"]:
        if c["stratum"] == "negative":
            assert c["channels"][0]["pool"] in manifest["pools"] and c["derived_from"]
    audio = manifest["pools"]["audio"]
    assert "neutral title" in audio["text_source"] and "no file name" in audio["text_source"]


@needs_data
def test_a_finqa_page_is_rendered_without_the_stored_gold_sentence_field():
    dev = MF.load_dev()
    c = next(x for x in dev if x["dataset_name"] == "FinQA")
    page = MF.render_page(c)
    assert page and "gold_inds" not in page and not page.lstrip().startswith("{")
    t = next(x for x in dev if x["dataset_name"] == "TAT-QA")
    assert "gold_inds" not in (MF.render_page(t) or "")


# ================================================================================================================================================================================================
# B. the funnel
# ================================================================================================================================================================================================
def entry(eid, channel="document", modality="document_page", states=(), locator=None, origin="original", notes=None, rank=1, source=None, derived_from=()):
    return {"entry_id": eid, "channel": channel, "native_modality": modality, "origin": origin, "locator": locator or {}, "native_rank": rank, "fused_rank": rank, "source_id": source or eid, "notes": notes or {},
            "states": [dict(s) for s in states], "derived_from": list(derived_from)}


def S(state, stage, **kw):
    return {"state": state, "stage": stage, "reason": "x", **kw}


CASE = {"id": "c1", "stratum": "validation_new", "label_kind": "answer_labeled", "expected_abstain": False, "required_native_modality": "text", "gold": {"answer_aliases": ["28%"]}}


def result(entries, **kw):
    r = {"manifest": {"entries": entries}, "outcome": "answered", "outcome_code": "ANSWERED", "answer_raw": "It was 28% [d1].", "answer": "It was 28% [d1].", "citations": {"valid_ids": ["d1"]},
         "reader_calls": [], "claim_status": {"claims": []}, "media_reading": []}
    r.update(kw)
    return r


def test_funnel_has_eight_separate_stages_and_no_combined_score():
    rec = FN.evaluate(result([entry("d1", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow")])]), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert tuple(rec["stages"]) == FN.STAGES and len(FN.STAGES) == 8
    assert not any(k in rec for k in ("score", "success", "correct", "total")) and not any(k in rec["stages"] for k in ("score", "success"))
    st = {k: v["status"] for k, v in rec["stages"].items()}
    assert st["retrieved"] == st["selected"] == st["native_modality"] == "pass"
    assert st["observer_fact"] == "na" and st["time_window"] == "na"
    assert st["evidence_used"] == st["response"] == "needs_review", "meaning is a person's judgement"
    assert st["attribution"] == "na", "no kept claim to attribute"
    assert FN.first_loss(rec) is None


def test_a_gold_item_retrieved_but_dropped_by_selection_is_a_selection_loss():
    rec = FN.evaluate(result([entry("d1", states=[S("retrieved", "document_channel"), S("omitted", "fusion")])]), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert rec["stages"]["retrieved"]["status"] == "pass" and rec["stages"]["selected"]["status"] == "fail" and rec["stages"]["selected"]["retrieved_not_selected"] == ["d1"]
    assert FN.first_loss(rec) == "selected"
    miss = FN.evaluate(result([entry("zzz", states=[S("retrieved", "document_channel")])]), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert miss["stages"]["retrieved"]["status"] == "fail" and miss["stages"]["native_modality"]["status"] == "fail" and FN.first_loss(miss) == "retrieved"


def test_a_page_image_that_only_reached_the_reader_as_text_fails_the_modality_stage():
    case = dict(CASE, required_native_modality="page_image")
    delivered_text = entry("p1", modality="image_page", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow", native_image_delivered=False)])
    rec = FN.evaluate(result([delivered_text]), case, [{"kind": "entry_id", "value": "p1"}])
    assert rec["stages"]["native_modality"]["status"] == "fail" and "IMAGE did not reach" in rec["stages"]["native_modality"]["summary"] and FN.first_loss(rec) == "native_modality"
    sent = entry("p1", modality="image_page", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="native_image")])
    assert FN.evaluate(result([sent]), case, [{"kind": "entry_id", "value": "p1"}])["stages"]["native_modality"]["status"] == "pass"


def test_audio_must_have_been_read_not_only_titled():
    case = dict(CASE, required_native_modality="audio")
    seg = lambda read: entry("av:aa@0-10000", channel="av", modality="audio_segment", source="av:aa", notes={"media_read": read}, states=[S("retrieved", "av_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow")])
    refs = [{"kind": "source_id", "value": "av:aa"}]
    assert FN.evaluate(result([seg(False)], media_reading=[{"entry_id": "av:aa@0-10000", "status": "not_read"}]), case, refs)["stages"]["native_modality"]["status"] == "fail"
    assert FN.evaluate(result([seg(True)], media_reading=[{"entry_id": "av:aa@0-10000", "status": "read"}]), case, refs)["stages"]["native_modality"]["status"] == "pass"


def test_the_time_window_stage_compares_delivered_moments_with_the_gold_span_and_a_board_frame_needs_a_frame():
    case = dict(CASE, id="L", required_native_modality="audio_video", gold={})
    mom = lambda t0, t1, deliver=True: entry(f"lec@{int(t0)}-{int(t1)}", channel="lecture", modality="audio_video_segment", locator={"t0": t0, "t1": t1},
                                              states=[S("retrieved", "lecture_channel"), S("selected", "fusion"), S("transformed", "observer")] + ([S("delivered", "final_reader", form="text_shadow")] if deliver else []))
    refs = [{"kind": "span", "t0": 100.0, "t1": 160.0}]
    hit = FN.evaluate(result([mom(120.0, 190.0)]), case, refs)
    assert hit["stages"]["time_window"]["status"] == "pass" and hit["stages"]["time_window"]["spans"][0]["delivered_moment_coverage"] == 0.667
    miss = FN.evaluate(result([mom(300.0, 350.0)]), case, refs)
    assert miss["stages"]["retrieved"]["status"] == "fail" and miss["stages"]["time_window"]["status"] == "fail"
    board = [{"kind": "frame_time", "value": 140.0}]
    no_frame = FN.evaluate(result([mom(120.0, 190.0)]), case, board)
    assert no_frame["stages"]["retrieved"]["status"] == "pass" and no_frame["stages"]["native_modality"]["status"] == "fail" and "no original frame near" in no_frame["stages"]["native_modality"]["summary"]
    fr = entry("frame:x", channel="lecture", modality="video_frame", locator={"t": 141.0}, states=[S("delivered", "final_reader", form="native_image")])
    assert FN.evaluate(result([mom(120.0, 190.0), fr]), case, board)["stages"]["native_modality"]["status"] == "pass"


def test_closed_book_and_abstention_controls_are_marked_not_failed():
    rec = FN.evaluate({"manifest": {"entries": []}, "outcome": "answered", "answer_raw": "I do not know.", "citations": {"valid_ids": []}, "reader_calls": []}, CASE, [{"kind": "entry_id", "value": "d1"}], "closed_book")
    assert rec["stages"]["retrieved"]["status"] == "na" and rec["stages"]["selected"]["status"] == "na" and rec["arm_note"]
    neg = dict(CASE, id="n", label_kind="abstention_control", expected_abstain=True, required_native_modality="none")
    declined = FN.evaluate(result([entry("x", states=[S("retrieved", "document_channel")])], outcome="abstained", outcome_code="ABSTAINED_NO_SUPPORT", answer_raw="The evidence does not say.", answer="The evidence does not say."), neg, [])
    assert declined["stages"]["response"]["status"] == "pass" and declined["stages"]["response"]["verdict"] == "as_expected_declined" and declined["stages"]["retrieved"]["retrieved_anything"] is True
    answered = FN.evaluate(result([entry("x", states=[S("retrieved", "document_channel")])]), neg, [])
    assert answered["stages"]["response"]["status"] == "needs_review" and "REVIEW" in answered["stages"]["response"]["verdict"]
    false_decline = FN.evaluate(result([], outcome="abstained", outcome_code="ABSTAINED_NO_SUPPORT"), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert false_decline["stages"]["response"]["status"] == "needs_review" and false_decline["stages"]["response"]["verdict"] == "abstained_without_the_gold_evidence_delivered_REVIEW", "the loss is at stage 1; the decline itself is a person's call"
    delivered = FN.evaluate(result([entry("d1", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow")])], outcome="abstained", outcome_code="ABSTAINED_NO_SUPPORT"), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert delivered["stages"]["response"]["verdict"] == "abstained_although_the_gold_evidence_reached_the_reader_REVIEW"
    lomo = FN.evaluate(result([], outcome="abstained", outcome_code="ABSTAINED_NO_SUPPORT"), CASE, [{"kind": "entry_id", "value": "d1"}], "leave_one_modality_out")
    assert lomo["stages"]["response"]["verdict"] == "declined_with_the_modality_withheld_as_designed" and lomo["stages"]["response"]["status"] == "pass"
    assert FN.evaluate({"error": {"type": "X"}}, CASE, [], "normal")["stages"]["response"]["status"] == "fail"


def test_lexical_and_citation_coincidences_are_hints_that_never_set_a_status():
    ents = [entry("d1", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow")])]
    rec = FN.evaluate(result(ents, answer_raw="The share was 28% [d1]."), CASE, [{"kind": "entry_id", "value": "d1"}])
    ev = rec["stages"]["evidence_used"]
    assert ev["hint_gold_alias_in_answer"] is True and ev["cites_gold"] is True and ev["status"] == "needs_review", "an alias in the answer and a valid citation id do not make the use correct"
    wrong = FN.evaluate(result(ents, answer_raw="It was 29% [d1]."), CASE, [{"kind": "entry_id", "value": "d1"}])
    assert wrong["stages"]["evidence_used"]["hint_gold_alias_in_answer"] is False and wrong["stages"]["evidence_used"]["status"] == "needs_review"


def test_a_persons_judgements_are_merged_stage_by_stage_and_the_first_known_loss_follows():
    ents = [entry("d1", states=[S("retrieved", "document_channel"), S("selected", "fusion"), S("delivered", "final_reader", form="text_shadow")])]
    rv = {"evidence_used": "no", "attribution": "yes", "answer_correct": "partial", "reviewer": "r", "date": "2026-11-05", "evidence_used_notes": "misread the table"}
    rec = FN.evaluate(result(ents), CASE, [{"kind": "entry_id", "value": "d1"}], "normal", rv)
    assert rec["stages"]["evidence_used"]["status"] == "fail" and rec["stages"]["evidence_used"]["human"]["notes"] == "misread the table" and rec["stages"]["attribution"]["status"] == "pass"
    assert rec["stages"]["response"]["status"] == "partial" and FN.first_loss(rec) == "evidence_used"
    assert "| c1 | normal |" in FN.table([rec]) and "first known loss" in FN.table([rec])


def test_unqualified_assertions_resting_on_observations_are_listed_for_the_reviewer():
    claim = {"sentence": "A dog barks.", "kept": True, "status": "model_observation", "can_assert_as_fact": True, "basis": [{"id": "obs:1", "evidence_level": "native_observation"}]}
    rec = FN.evaluate(result([], claim_status={"claims": [claim]}), dict(CASE, expected_abstain=False), [])
    assert rec["stages"]["attribution"]["asserted_as_fact_on_observation_or_metadata"] == ["A dog barks."]


# ================================================================================================================================================================================================
# C. the harness (rehearsed)
# ================================================================================================================================================================================================
@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    if not HAVE_DATA:
        pytest.skip("needs the local DEV-UNIFIED-v2 benchmark and the OCW lecture data")
    out = tmp_path_factory.mktemp("m6reh")
    return out, E.rehearse(out)


def test_the_rehearsal_runs_every_planned_request_within_the_upper_bounds_and_calls_no_forbidden_service(rehearsal, manifest):
    out, rec = rehearsal
    pl = E.plan(manifest)
    assert rec["stopped"] is None and len(rec["records"]) == pl["n_requests"] == 60, "66 planned minus the 6 requests of the two lecture cases that are not evaluable"
    assert rec["ledger"]["reranker"] == 0 and rec["ledger"]["shared_qdrant"] == 0
    assert rec["ledger"]["qwen"] <= pl["upper_bounds"]["qwen"] and rec["ledger"]["minicpmo"] <= pl["upper_bounds"]["minicpmo"]
    assert rec["query_embedding_cache_hits"] > 0, "later arms reuse the question vector"
    assert {r["arm"] for r in rec["records"]} == {"normal", "oracle", "closed_book", "leave_one_modality_out"}


def test_every_record_carries_the_eight_stage_funnel_the_raw_answer_and_the_evidence_trace(rehearsal):
    out, rec = rehearsal
    files = sorted((out / "records").glob("*.json"))
    assert len(files) == 60
    for f in files:
        r = json.loads(f.read_text())
        assert tuple(r["funnel"]["stages"]) == FN.STAGES and "result" in r and "refs" in r
        res = r["result"]
        if r["arm"] not in ("closed_book",) and not res.get("error"):
            assert res["manifest"]["schema"] == "omni.evidence_manifest/v1" and "answer_raw" in res
    cb = json.loads((out / "records" / "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0__closed_book.json").read_text())["result"]
    assert cb["manifest"]["entries"] == [] and cb["manifest"]["synthetic_direct_reader_path"] is True and cb["answer_raw"] and "no evidence by design" in cb["arm_note"]


def test_oracle_bypasses_retrieval_and_the_visual_oracle_sends_the_page_image(rehearsal):
    out, _ = rehearsal
    o = json.loads((out / "records" / "docvqa_483__oracle.json").read_text())
    assert o["funnel"]["stages"]["native_modality"]["status"] == "pass" and o["result"]["manifest"]["entries"][0]["states"][-1]["form"] == "native_image"
    n = json.loads((out / "records" / "docvqa_483__normal.json").read_text())
    pages = [e for e in n["result"]["manifest"]["entries"] if e["channel"] == "document" and e["origin"] == "original" and any(st["state"] == "delivered" and st["stage"] == "final_reader" for st in e["states"])]
    assert pages and all(any(st.get("form") == "native_image" for st in e["states"]) for e in pages), "M6: every page the normal runner delivers is delivered AS ITS IMAGE (the stand-in embedder decides which pages are retrieved)"
    assert n["result"]["reader_calls"][-1]["images"] == len(pages)
    t = json.loads((out / "records" / "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0__oracle.json").read_text())
    assert t["ledger_delta"].get("embedding", 0) == 0, "the oracle embeds nothing"
    assert t["funnel"]["stages"]["retrieved"]["status"] == "pass" and "bypassed" in t["funnel"]["arm_note"]


def test_negatives_are_built_by_changing_what_is_searchable(rehearsal):
    out, _ = rehearsal
    n3 = json.loads((out / "records" / "N3_leave_gold_out_text__normal.json").read_text())
    gold = "SciFact:11614737"
    assert gold not in json.dumps([e["entry_id"] for e in n3["result"]["manifest"]["entries"]]), "the gold abstract is absent from what can be retrieved"
    n1 = json.loads((out / "records" / "N1_cross_corpus_text__normal.json").read_text())
    assert all(e["entry_id"].startswith("SciFact:") for e in n1["result"]["manifest"]["entries"] if e["channel"] == "document" and e["origin"] == "original")
    n4 = json.loads((out / "records" / "N4_leave_gold_out_audio__normal.json").read_text())
    asset = json.loads((out / "m6_run.json").read_text())["build"]["audio"]["asset_map"]
    gold_asset = asset[next(c for c in json.loads((M6 / "manifest.json").read_text())["cases"] if c["id"] == "N4_leave_gold_out_audio")["gold"]["base_case_gold_corpus_ids"][0]]
    assert not [e for e in n4["result"]["manifest"]["entries"] if e["source_id"] == gold_asset and e["origin"] == "original"]


def test_leave_one_modality_out_withholds_the_observer_or_a_modality(rehearsal):
    out, _ = rehearsal
    f = next((out / "records").glob("clotho_clotho_aqa_train_012f9c*__leave_one_modality_out.json"))
    c = json.loads(f.read_text())
    assert c["ledger_delta"].get("minicpmo", 0) == 0 and c["funnel"]["stages"]["native_modality"]["status"] == "fail", "no observer: the recording is delivered as its neutral title only"
    variants = sorted(p.name for p in (out / "records").glob("L15_m4_reuse__leave_one_modality_out_*.json"))
    assert variants == ["L15_m4_reuse__leave_one_modality_out_audio.json", "L15_m4_reuse__leave_one_modality_out_video.json"]


def test_the_budget_is_the_plan_the_rehearsal_and_the_upper_bounds(manifest, rehearsal):
    pl = E.plan(manifest)
    assert pl["plan_sha256"] == E.plan(manifest)["plan_sha256"] and len(pl["plan_sha256"]) == 64 and pl["not_evaluable"] == ["L15_p04", "L15_p09"]
    _, rec = rehearsal
    ceil = E.authorised_ceilings()
    assert ceil == {"embedding": 200, "reranker": 0, "shared_qdrant": 0, "minicpmo": 21, "qwen": 66}, "the absolute ceilings the owner authorised"
    assert rec["ledger"]["embedding"] <= ceil["embedding"] and pl["upper_bounds"]["qwen"] <= ceil["qwen"] and pl["upper_bounds"]["minicpmo"] <= ceil["minicpmo"]
    assert set(pl["upper_bounds"]) == {"qwen", "minicpmo", "embedding_queries"}


def test_a_real_run_is_refused_without_its_confirmations(capsys):
    assert E.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64]) == 2
    with pytest.raises(SystemExit):
        E.run_real("x", "0" * 64, Path("/tmp/never"))


def test_the_review_sheet_hides_the_arm_and_the_key_is_separate(rehearsal, tmp_path):
    out, _ = rehearsal
    res = E.review_sheet(out, tmp_path / "sheet.md")
    text = (tmp_path / "sheet.md").read_text()
    assert res["cases"] >= 20 and "closed_book" not in text and "oracle" not in text and "leave_one_modality_out" not in text
    key = json.loads((tmp_path / "sheet.key.json").read_text())
    assert any("oracle" in v for k in key.values() for v in k.values()) and "answer_correct = ?" in text
    assert text.count("### finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0 / answer") == 3


def test_refunnel_reads_saved_records_and_merges_reviews(rehearsal):
    out, _ = rehearsal
    recs = E.refunnel(out, {"finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0": {"normal": {"answer_correct": "yes", "reviewer": "r"}}})
    r = next(x for x in recs if x["case"] == "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0" and x["arm"] == "normal")
    assert r["stages"]["response"]["status"] == "pass" and r["stages"]["response"]["human"]["judgement"] == "yes"


# ---- the local document store
class _CountingFake:
    def __init__(self):
        self.calls = 0

    def embed_text(self, texts, instruction=None):
        self.calls += 1
        rng = np.random.default_rng(abs(hash(texts[0])) % (2 ** 31))
        return SimpleNamespace(vectors=[rng.normal(size=8).tolist() for _ in texts])


def test_the_local_backend_searches_excludes_and_the_oracle_embeds_nothing():
    ids = ["a", "b", "c"]
    vecs = np.eye(3, 8)
    idx = E.LocalDocIndex("p", "text_retr", ids, {i: {"text": f"t{i}", "image_path": None, "role": "gold", "dataset": "X"} for i in ids}, vecs)
    prov = _CountingFake()
    be = E.LocalDocBackend({"p": idx}, prov)
    out = be("q", "p", 10.0, "r", {"max_evidence_segments": 2})
    assert len(out["evidence"]) == 2 and out["evidence"][0]["first_stage_rank"] == 1 and prov.calls == 1 and "reranker_score" not in out["evidence"][0]
    top = out["evidence"][0]["candidate_id"]
    ex = E.LocalDocBackend({"p": idx}, prov, exclude=[top])("q", "p", 10.0, "r", {"max_evidence_segments": 3})
    assert top not in [e["candidate_id"] for e in ex["evidence"]]
    before = prov.calls
    orc = E.LocalDocBackend({"p": idx}, prov, only=["c"])("q", "p", 10.0, "r", {})
    assert [e["candidate_id"] for e in orc["evidence"]] == ["c"] and prov.calls == before, "oracle: nothing is searched, no query is embedded"


def test_the_memo_provider_counts_only_real_calls():
    p = _CountingFake()
    m = E.MemoProvider(p)
    a = m.embed_text(["x"], instruction="i")
    b = m.embed_text(["x"], instruction="i")
    c = m.embed_text(["x"], instruction="other")
    assert p.calls == 2 and m.hits == 1 and a.vectors == b.vectors


# ================================================================================================================================================================================================
# D. relevance signals
# ================================================================================================================================================================================================
def test_signals_are_computed_inside_one_space_and_a_gate_is_never_enabled_by_the_comparison():
    from src.omni.multichannel import MultiConfig

    assert MultiConfig().support_gate is False
    peak = [0.9, 0.31, 0.3, 0.29, 0.28, 0.27]
    plateau = [0.31, 0.30, 0.30, 0.29, 0.29, 0.28]
    assert RL.margin_z(peak) > 3 > RL.margin_z(plateau) and RL.gap_ratio(peak) > RL.gap_ratio([0.5, 0.49, 0.3, 0.29, 0.28])
    assert RL.margin_z([0.9, 0.5]) is None, "too few assets in the list to have a null"
    items = [{"id": "p1", "label": "positive", "lists": {"dense": peak, "audio": [0.2] * 6}, "lexical_unsupported_clear": None},
             {"id": "n1", "label": "negative", "lists": {"dense": plateau, "audio": [0.2] * 6}, "lexical_unsupported_clear": False},
             {"id": "n2", "label": "negative", "lists": {"dense": plateau, "audio": [0.2] * 6}, "lexical_unsupported_clear": True}]
    res = RL.compare(items)
    row = next(t for t in res["table"] if t["signal"] == "margin_z" and t["threshold"] == 3.0)
    assert row["false_abstention"] == "0/1" and row["unsupported_pass"] == "0/2" and res["gate_default"].startswith("OFF")
    assert res["reference"]["unsupported_pass"] == "1/2"


def test_asset_lists_collapse_windows_of_one_asset():
    sl = {"s": [{"segment_id": "av:a@0-10", "rank": 1, "score": 0.9}, {"segment_id": "av:a@8-18", "rank": 2, "score": 0.8}, {"segment_id": "av:b@0-10", "rank": 3, "score": 0.7}]}
    assert RL.asset_lists(sl) == {"s": [0.9, 0.7]}


def test_the_recorded_smokes_yield_a_labelled_set_and_a_finding_not_a_default():
    if not (ROOT / "docs/sdd/omni/m5b/real/m5b_smoke.json").exists():
        pytest.skip("recorded smoke results absent")
    items = RL.from_recorded()
    res = RL.compare(items)
    assert res["n_positive"] >= 8 and res["n_negative"] >= 5 and all(t["unsupported_pass"] for t in res["table"])
    z1 = next(t for t in res["table"] if t["signal"] == "margin_z" and t["threshold"] == 1.0)
    assert int(z1["unsupported_pass"].split("/")[0]) > 0, "on the recorded requests the within-list margin does not reject the negatives: no new default is justified"


# ================================================================================================================================================================================================
# E. M6 corrections: page images in the integrated runner, eligibility, negative validity
# ================================================================================================================================================================================================
def _page_png(path, w=1700, h=2200, text="Chart: approval 83 %"):
    import cv2

    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, text, (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 6)
    cv2.imwrite(str(path), img)
    return path


class _Capture:
    """The final reader as a stand-in that keeps exactly what the real one would receive: the prompt and the image files, with their sizes at the moment of the call."""

    def __init__(self, reply="The value is 83 [PGID]."):
        self.calls, self.reply = [], reply

    def read(self, prompt, media=None):
        import cv2

        self.calls.append({"prompt": prompt, "media": list(media or []), "sizes": [cv2.imread(m).shape[:2] if Path(m).exists() else None for m in (media or [])], "exist": [Path(m).exists() for m in (media or [])]})
        pid = __import__("re").findall(r"^PAGE IMAGE \[([^\]]+)\]", prompt, __import__("re").M)
        return {"text": self.reply.replace("PGID", pid[0] if pid else "none"), "model": "capture", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}


def _runner(pages, tmp_path, reader, **cfg_kw):
    from src.omni.channels import DocumentChannel
    from src.omni.multichannel import MultiChannelRunner, MultiConfig

    def backend(query, scope, deadline_s, request_id, opts, attachments=None):
        ev = [dict(p, first_stage_rank=i, dense_score=1.0 - 0.1 * i) for i, p in enumerate(pages, 1)]
        return {"outcome": "ANSWERED_SUPPORTED", "evidence": ev, "telemetry": {"stage_ledger": [], "primary_failure_reason": "NONE"}}

    cfg = MultiConfig(media_roots=(str(tmp_path),), **cfg_kw)
    return MultiChannelRunner({"document": DocumentChannel(backend, ("pages",))}, None, reader, cfg)


def _page(cid, path, text="", n=1):
    return {"candidate_id": cid, "source_id": cid, "page_number": n, "modality": "IMAGE", "text": text, "image_path": str(path)}


def test_a_page_image_reaches_the_reader_as_an_image_with_its_provenance_and_in_the_reported_order(tmp_path):
    p = _page_png(tmp_path / "chart.png")
    rd = _Capture()
    r = _runner([_page("DocVQA:p1", p)], tmp_path, rd).run("What % approve?", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    call = rd.calls[0]
    assert len(call["media"]) == 1 and call["exist"] == [True], "the image file is part of the reader's input"
    h, w = call["sizes"][0]
    assert (w, h) != (1700, 2200) and w % 32 == 0 and h % 32 == 0 and abs(w / h - 1700 / 2200) < 0.05, "shrunk (never cropped) to what the context allows"
    assert "PAGE IMAGE [DocVQA:p1] - image 1 attached" in call["prompt"] and "\n15. PAGE IMAGE items" in call["prompt"] and "no text extraction" in call["prompt"]
    e = next(x for x in r["manifest"]["entries"] if x["entry_id"] == "DocVQA:p1")
    d = [s for s in e["states"] if s["state"] == "delivered" and s["stage"] == "final_reader"]
    assert e["origin"] == "original" and e["channel"] == "document" and e["acl_scope"] == "corpus:pages" and d[-1]["form"] == "native_image" and d[-1]["image_index"] == 1
    assert d[-1]["original_size"] == [1700, 2200] and d[-1]["image_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and d[-1]["sent_size"] == [w, h]
    assert r["reader_plan"]["final_reader"]["images"] == 1 and r["delivered_evidence"]["DocVQA:p1"]["forms"] == ["native_image"]


def test_a_value_read_off_a_page_picture_is_kept_as_an_unverified_visual_reading_not_withheld(tmp_path):
    p = _page_png(tmp_path / "chart.png")
    r = _runner([_page("ChartQA:c1", p)], tmp_path, _Capture("About 83 percent approve [PGID].")).run("What % approve?", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    c = r["claim_status"]["claims"][0]
    assert c["kept"] and c["status"] == "visual_unverified" and not c["can_assert_as_fact"] and c["basis"][0]["evidence_level"] == "source_frame"
    assert r["grounding"]["withheld"] == [] and r["outcome"] == "answered" and "83" in r["answer"]


def test_a_page_with_text_keeps_its_text_shadow_and_gets_its_image_too(tmp_path):
    p = _page_png(tmp_path / "a.png")
    rd = _Capture("It is 83 [DocVQA:p2].")
    r = _runner([_page("DocVQA:p2", p, text="The approval rating is 83 percent.")], tmp_path, rd).run("approval rating", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    assert "SOURCE TEXT [DocVQA:p2]" in rd.calls[0]["prompt"] and "PAGE IMAGE [DocVQA:p2] - image 1" in rd.calls[0]["prompt"] and "its text extraction is in the SOURCE TEXT item" in rd.calls[0]["prompt"]
    e = next(x for x in r["manifest"]["entries"] if x["entry_id"] == "DocVQA:p2")
    forms = [s.get("form") for s in e["states"] if s["state"] == "delivered"]
    assert forms == ["text_shadow", "native_image"] and e["states"][[s.get("form") for s in e["states"]].index("text_shadow")]["native_image_delivered"] is True


def test_the_requesters_own_pictures_come_first_and_the_page_is_numbered_after_them(tmp_path):
    from bench.omni_av_fakes import EchoReader  # noqa: F401
    import cv2
    from src.gateway.request_media import MediaSettings, RequestMedia
    from src.omni import query_plan as qp

    page = _page_png(tmp_path / "page.png")
    mine = tmp_path / "mine.png"
    cv2.imwrite(str(mine), np.full((480, 640, 3), 120, np.uint8))
    rd = _Capture()
    runner = _runner([_page("DocVQA:p3", page)], tmp_path, rd)
    runner.encoder = qp.QueryEncoder(SimpleNamespace(embed_image_query=lambda path: np.ones(4), embed_query=lambda t: np.ones(4), embed_audio_text=lambda t: None, calls={}), None)
    ms = MediaSettings(roots=[tmp_path], max_bytes={"image": 20 << 20, "audio": 1 << 20, "video": 1 << 20})
    with RequestMedia(ms) as m:
        inp = qp.QueryInputs.from_request("what is this?", str(mine), None, None, None, m)
        r = runner.run("what is this?", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0, inputs=inp)
    call = rd.calls[0]
    assert len(call["media"]) == 2 and "QUERY IMAGE [" in call["prompt"] and "PAGE IMAGE [DocVQA:p3] - image 2 attached" in call["prompt"]
    assert r["reader_plan"]["final_reader"]["query_images"] == 1 and r["reader_plan"]["final_reader"]["images"] == 2
    assert r["trace"]["payload"]["image_ids_in_order"][-1] == "DocVQA:p3" if "trace" in r else True


def test_at_most_max_page_images_are_sent_and_the_rest_say_why(tmp_path):
    pages = [_page(f"DocVQA:q{i}", _page_png(tmp_path / f"q{i}.png", 800, 1000)) for i in range(3)]
    rd = _Capture()
    r = _runner(pages, tmp_path, rd).run("anything", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    assert len(rd.calls[0]["media"]) == 2
    third = next(e for e in r["manifest"]["entries"] if e["entry_id"] == "DocVQA:q2")
    assert any("at most 2 page images" in str(s.get("reason")) for s in third["states"] if s["state"] == "omitted")


def test_page_images_are_shrunk_until_prompt_images_and_answer_fit_the_context(tmp_path):
    from src.lectures.packer import fit_size, image_tokens

    pages = [_page(f"DocVQA:big{i}", _page_png(tmp_path / f"big{i}.png", 1700, 2200)) for i in range(2)]
    rd = _Capture()
    r = _runner(pages, tmp_path, rd, context_tokens=8192).run("anything", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    rec = r["reader_plan"]
    tokens = sum(image_tokens(w, h) for h, w in rd.calls[0]["sizes"])
    assert len(rd.calls[0]["media"]) == 2 and tokens + len(rd.calls[0]["prompt"]) / 3.0 <= 8192 - 420 - 250 + 1
    assert rd.calls[0]["sizes"][0][1] < 1700, "two full-size pages (7,300 tokens) do not fit; they were shrunk, not dropped"


def test_an_image_outside_the_approved_roots_or_missing_is_not_sent_and_the_reason_is_recorded(tmp_path):
    outside = _page_png(tmp_path / "out" / "x.png") if (tmp_path / "out").mkdir() is None else None
    rd = _Capture()
    from src.omni.channels import DocumentChannel
    from src.omni.multichannel import MultiChannelRunner, MultiConfig

    def backend(q, scope, d, rid, opts, attachments=None):
        return {"outcome": "ANSWERED_SUPPORTED", "evidence": [dict(_page("D:out", outside, text="some text"), first_stage_rank=1), dict(_page("D:gone", tmp_path / "nope.png", text="other text"), first_stage_rank=2)], "telemetry": {}}

    runner = MultiChannelRunner({"document": DocumentChannel(backend, ("pages",))}, None, rd, MultiConfig(media_roots=(str(tmp_path / "elsewhere"),)))
    (tmp_path / "elsewhere").mkdir()
    r = runner.run("text", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    assert rd.calls[0]["media"] == [], "no image was sent"
    notes = {e["entry_id"]: [s.get("native_image_note") for s in e["states"] if s.get("native_image_note")] for e in r["manifest"]["entries"]}
    assert notes["D:out"] and "MEDIA_NOT_COVERED" in notes["D:out"][0] and notes["D:gone"] and "not sent" in notes["D:gone"][0]
    assert "SOURCE TEXT [D:out]" in rd.calls[0]["prompt"], "the text shadow was still delivered"
    off = _runner([_page("D:p", _page_png(tmp_path / "p.png"))], tmp_path, _Capture(), document_page_images=False).run("x", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    assert off["outcome"] == "abstained" or off["reader_plan"]["final_reader"]["images"] == 0, "with page images off an image-only page is omitted as before"


def test_the_funnel_sees_a_delivered_page_image(tmp_path):
    p = _page_png(tmp_path / "chart.png")
    r = _runner([_page("ChartQA:z", p)], tmp_path, _Capture()).run("q", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    case = {"id": "c", "stratum": "validation_new", "label_kind": "answer_labeled", "expected_abstain": False, "required_native_modality": "page_image", "gold": {"answer_aliases": ["83"]}}
    rec = FN.evaluate(r, case, [{"kind": "entry_id", "value": "ChartQA:z"}])
    assert rec["stages"]["native_modality"]["status"] == "pass" and "sent at" in rec["stages"]["native_modality"]["summary"]


# ---- eligibility and negative validity
def test_eligibility_is_recorded_apart_from_the_untouched_manifest(manifest):
    elig = json.loads((M6 / "eligibility.json").read_text())
    assert hashlib.sha256((M6 / "eligibility.json").read_bytes()).hexdigest() == (M6 / "ELIGIBILITY.sha256").read_text().split()[0] and elig["manifest_sha256"] == (M6 / "MANIFEST.sha256").read_text().split()[0]
    assert hashlib.sha256((M6 / "manifest.json").read_bytes()).hexdigest() == "eb8b8abef169c5c5c942c51771b33d2963535cac8e376050c48ccfaaa62c7608", "the frozen manifest is byte-identical"
    assert elig["not_evaluable"] == ["L15_p04", "L15_p09"] and len(manifest["cases"]) == 25 and set(elig["cases"]) == {c["id"] for c in manifest["cases"]}
    for cid in ("L15_p04", "L15_p09"):
        e = elig["cases"][cid]
        assert e["evaluable"] is False and e["arms_run"] == [] and e["gold_outside_approved_windows"] and "outside the human-approved" in e["reason"]
    for cid in ("L15_m4_reuse", "L15_p02", "L15_p10", "L15_p12"):
        assert elig["cases"][cid]["evaluable"] is True
    assert "reranker" in elig["reranker"] and "production" in elig["reranker"] and "same runner" in elig["parity"]


def test_a_non_evaluable_case_makes_no_request_and_no_model_call(manifest):
    pl = E.plan(manifest)
    assert not [r for r in pl["requests"] if r["case"] in ("L15_p04", "L15_p09")] and pl["n_requests"] == 60
    assert pl["upper_bounds"]["qwen"] == 60 and pl["upper_bounds"]["minicpmo"] == 17
    assert E.requests_of(manifest, {"cases": {c["id"]: {"evaluable": True} for c in manifest["cases"]}}).__len__() == 66, "with every case evaluable the plan is the original 66"


def test_the_approved_window_rule_is_computed_from_the_window_file_not_from_a_list_of_names(manifest):
    from research.experiments import omni_m6_eligibility as EL

    wins = EL.approved_windows()
    assert wins == [(875.0, 942.0), (946.0, 1000.0)]
    by = {c["id"]: c for c in manifest["cases"]}
    assert EL.lecture_decision(by["L15_m4_reuse"], wins)["evaluable"] is True
    inside_gold = dict(by["L15_p04"], gold=dict(by["L15_p04"]["gold"], speech_spans_s=[[950, 990]]))
    assert EL.lecture_decision(inside_gold, wins)["evaluable"] is True
    straddling = dict(by["L15_p04"], gold=dict(by["L15_p04"]["gold"], speech_spans_s=[[990, 1010]]))
    assert EL.lecture_decision(straddling, wins)["evaluable"] is False, "a span that leaves the window is outside it"
    assert EL.lecture_decision(by["L15_p02"], wins)["evaluable"] is True and EL.lecture_decision(by["L15_p10"], wins)["evaluable"] is True


def test_every_negative_carries_a_screen_for_independent_support_and_is_never_called_proven_absent(manifest):
    elig = json.loads((M6 / "eligibility.json").read_text())
    for cid in ("N1_cross_corpus_text", "N2_cross_modality", "N3_leave_gold_out_text", "N4_leave_gold_out_audio"):
        nv = elig["cases"][cid]["negative_validity"]
        assert nv["screen"]["method"].startswith("lexical") and nv["researcher_review"] and "NOT_a_proof_of_absence" in nv["status"] and "not proof" in nv["note"]
    assert elig["cases"]["N3_leave_gold_out_text"]["negative_validity"]["screen"]["documents_screened"] == 24, "the gold abstract itself is not in the screened set"
    assert "bus arriving" in elig["cases"]["N4_leave_gold_out_audio"]["negative_validity"]["researcher_review"]


@needs_data
def test_the_eligibility_recomputed_from_the_sources_equals_the_recorded_one():
    from research.experiments import omni_m6_eligibility as EL

    ok, msg = EL.check()
    assert ok, msg


def test_the_runner_result_keeps_every_documented_key(tmp_path):
    """A key added to the result must not swallow the keys after it (a trailing comment once did)."""
    p = _page_png(tmp_path / "k.png", 400, 500)
    r = _runner([_page("D:k", p, text="some text about approval")], tmp_path, _Capture("It is about approval [D:k].")).run("approval", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    need = {"schema", "outcome", "outcome_code", "abstention", "evidence_levels", "retrieval_disagreement", "delivered_evidence", "support_assessment", "mixed_query", "query_attachment_reading", "answer_notes", "temporal_windows",
            "question_term_coverage", "query", "reader_plan", "outcome_reasons", "answer", "answer_raw", "grounding", "claim_status", "missing_channels", "coverage", "fusion", "manifest", "reader_budget", "deadline", "reader_calls",
            "media_reading", "citations", "channels", "degraded"}
    assert need <= set(r), sorted(need - set(r))
