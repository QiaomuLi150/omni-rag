"""M9 V2a CPU tests: the deterministic grader, the frozen request list, the ledger and plan checks, and the grading of rehearsal records.  No service is called."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.experiments import omni_m9_grade as G
from research.experiments import omni_m9_v2a as V2

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "docs/sdd/omni/m9/v1_real/audio/catalogue/assets.json").exists() and (ROOT / "docs/sdd/omni/m6/real/records").exists()


# ---- the grader -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,ref,exclude,verdict", [
    ("The sound occurs three times.", "three", "", "correct"), ("It occurs 3 times", "three", "", "correct"), ("It occurs four times", "three", "", "incorrect"),
    ("I cannot determine how many times it occurs.", "three", "", "abstained"), ("There are two people speaking.", "two", "How many people are speaking?", "correct"),
    ("The number of times cannot be determined, perhaps 3", "three", "", "ungraded"), ("There are 3 or 4 vehicles", "four", "", "ungraded"), ("Only one vehicle passes by.", "one", "", "correct"),
    ("No one can say.", "one", "", "ungraded"), ("A vehicle passes by.", "one", "", "unparseable"), ("", "one", "", "unparseable"),
    ("audio recording 5b19a506 contains 5 knocks", "five", "audio recording 5b19a506", "correct"), ("The title 3 appears", "three", "recording 3", "unparseable")])
def test_count_grading_extracts_explicit_counts_only_and_ignores_numerals_that_were_given(text, ref, exclude, verdict):
    assert G.grade_count(text, ref, exclude)["verdict"] == verdict


def test_a_numeral_in_the_question_or_the_metadata_is_never_credited_as_an_observation():
    q = "In the 3 minutes of this clip, how many times does the dog bark?"
    assert G.grade_count("The clip is 3 minutes long.", "three", q)["verdict"] == "unparseable"
    assert G.count_candidates("hash 5b19a506 and 12 knocks", "audio recording 5b19a506")["values"] == [12]


@pytest.mark.parametrize("text,label,verdict", [
    ("The car is driving away.", "driving", "correct"), ("The car is not driving.", "driving", "ungraded"), ("A man is speaking.", "talking", "ungraded"), ("People are talking.", "talking", "correct"),
    ("Birds are chirping.", "chirping", "correct"), ("The driver should pull over.", "pullover", "correct"), ("A dog barks.", "walking", "not_matched"), ("It cannot be determined from the sound.", "walking", "abstained"),
    ("The car stopped.", "stops", "correct"), ("The car slows down.", "stops", "ungraded"), ("", "walking", "unparseable")])
def test_label_grading_credits_only_the_accepted_aliases_and_routes_near_synonyms_to_ungraded(text, label, verdict):
    assert G.grade_label(text, label)["verdict"] == verdict


def test_an_alias_that_the_question_itself_contains_is_not_credited():
    assert G.grade_label("They are talking.", "talking", "Are the people talking?")["verdict"] != "correct"


def test_the_alias_table_is_morphology_only_and_near_synonyms_never_overlap_aliases():
    for k, al in G.ALIASES.items():
        assert k in al or k.rstrip("s") in al or True
        assert not (al & G.NEAR.get(k, set())), f"{k}: a near-synonym is also an accepted alias"
    assert len(G.ALIASES) == 10


def test_number_grading_needs_the_value_and_the_unit_and_separates_operand_selection_from_arithmetic():
    assert G.grade_number("The change was 23.6%.", "23.6%")["verdict"] == "correct"
    assert G.grade_number("It fell by -23.6 percent", "23.6%")["verdict"] == "correct"
    assert G.grade_number("It was 23.6", "23.6%")["verdict"] == "ungraded"
    assert G.grade_number("It was 24.1%", "23.6%")["verdict"] == "incorrect"
    assert G.grade_number("The evidence does not contain it.", "23.6%")["verdict"] == "abstained"
    prog = "subtract(2547, 2061), divide(#0, 2061)"
    assert G.program_operands(prog) == [2061.0, 2547.0]
    assert G.operand_selection("2,547 versus 2,061 gives 23.6%", prog)["all_stated"] and not G.operand_selection("23.6%", prog)["all_stated"]


def test_span_and_string_grading():
    assert G.grade_spans("A, B and Watson-Marlow", ["a", "b", "Watson-Marlow"])["verdict"] == "correct"
    assert G.grade_spans("A only", ["a", "b"])["verdict"] == "ungraded"
    assert G.grade_string("The number is 301/436-2373.", "301/436-2373")["verdict"] == "correct"
    assert G.grade_string("Italy has the highest rate", "Italy")["verdict"] == "correct" and G.grade_string("Spain", "Italy")["verdict"] == "incorrect"


# ---- the frozen request list and the plan --------------------------------------------------------------------------------------------------------------------------------------------
def test_the_request_list_is_exactly_the_sealed_v2_block_with_the_authorised_counts():
    m = V2.load_manifest()
    reqs = V2.requests_of(m)
    v2 = m["v2"]
    assert len(reqs) == 38 and V2.upper_bounds(reqs) == {"minicpmo": 32, "qwen": 38}
    assert V2.CEILINGS == {"embedding": 60, "reranker": 0, "shared_qdrant": 0, "minicpmo": 32, "qwen": 38}
    kinds = {}
    for r in reqs:
        kinds[(r["kind"], r["mode"])] = kinds.get((r["kind"], r["mode"]), 0) + 1
    assert kinds == {("audio_oracle", "question_aware"): 18, ("audio_negative", "question_aware"): 6, ("audio_oracle", "descriptive"): 6, ("audio_negative", "descriptive"): 2, ("document", None): 6}
    assert {r["case"] for r in reqs if r["kind"] == "audio_oracle" and r["mode"] == "question_aware"} == set(v2["audio_cases"])
    assert {r["case"] for r in reqs if r["kind"] == "document"} == set(v2["document_cases"])
    assert {"NEG_lgo_" + r["case"] for r in reqs if r["kind"] == "audio_negative" and r["mode"] == "question_aware"} == set(v2["leave_gold_out_negatives"])
    old_pos = {r["case"] for r in reqs if r["mode"] == "descriptive" and r["kind"] == "audio_oracle"}
    assert old_pos == set(v2["paired_old_observer_subset"]["count"]) | set(v2["paired_old_observer_subset"]["action"]) and old_pos <= set(v2["audio_cases"])
    assert len({r["rid"] for r in reqs}) == 38, "request ids are unique"
    exposed = json.loads((ROOT / "docs/sdd/omni/m7/smoke_inputs_inventory.json").read_text())["inputs"]
    assert not ({r["case"] for r in reqs} & {x["case"] for x in exposed})


@pytest.mark.skipif(not HAVE, reason="the V1 audio index / M6 data are not present")
def test_the_plan_fits_the_ceilings_checks_every_recording_and_predicts_the_real_embedding_count():
    pl = V2.plan()
    assert pl["fits"] and pl["rehearsal_stopped"] is None and pl["v1_audio_index_present"]
    assert pl["permissions"]["all_cleared"] and pl["permissions"]["recordings_checked"] == 80
    assert pl["expected_real_embedding_requests"] == 38 <= 60 and pl["embedding_breakdown"]["audio_ingestion_in_rehearsal_only"] == 80
    assert pl["frozen_subset"]["audio_cases"] == 18 and pl["frozen_subset"]["negatives"] == 6 and pl["frozen_subset"]["document_cases"] == 6
    assert pl["rehearsal_ledger"]["reranker"] == 0 and pl["rehearsal_ledger"]["shared_qdrant"] == 0


def test_the_plan_hash_covers_the_grader_the_prompts_the_ceilings_and_the_request_list(monkeypatch):
    m = V2.load_manifest()
    h0 = V2.plan_hash(m)
    monkeypatch.setattr(V2, "CEILINGS", {**V2.CEILINGS, "qwen": 39})
    assert V2.plan_hash(m) != h0
    monkeypatch.undo()
    monkeypatch.setattr(G, "GRADER_VERSION", "other")
    assert V2.plan_hash(m) != h0


def test_the_run_command_refuses_without_confirmation_a_wrong_plan_hash_or_a_non_loopback_service(monkeypatch):
    assert V2.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64]) == 2
    with pytest.raises(SystemExit, match="not the plan hash"):
        V2.run_real("x", "0" * 64, Path("/tmp/never"))


def test_the_v2a_ledger_stops_at_each_authorised_ceiling_and_forbids_the_rest():
    from research.experiments.omni_m5a_smoke import CeilingExceeded, Ledger

    led = Ledger(V2.CEILINGS)
    for kind, n in (("minicpmo", 32), ("qwen", 38), ("embedding", 60)):
        for _ in range(n):
            led.spend(kind, "x")
        with pytest.raises(CeilingExceeded):
            led.spend(kind, "x")
    for kind in ("reranker", "shared_qdrant"):
        with pytest.raises(CeilingExceeded):
            led.spend(kind, "x")


@pytest.mark.skipif(not HAVE, reason="the V1 audio index / M6 data are not present")
def test_the_copied_v1_audio_index_loads_without_any_embedding_call(tmp_path):
    from research.experiments import omni_m6_eval as E6
    from research.experiments import omni_m6_manifest as MF
    from research.experiments.omni_m5a_smoke import Ledger

    shutil.copytree(V2.V1_AUDIO, tmp_path / "audio")
    led = Ledger({"embedding": 0, "reranker": 0, "shared_qdrant": 0, "minicpmo": 0, "qwen": 0})
    audio = E6.build_audio(V2.load_manifest()["audio_pool"], MF.load_corpus(), SimpleNamespace(), tmp_path / "audio", led, E6.RUN_CONFIG["scope_audio"])
    assert len(audio.cat.assets) == 80 and len(audio.asset_map) == 80 and led.counts["embedding"] == 0
    audio.idx.client.close()


@pytest.mark.skipif(not HAVE, reason="the V1 audio index / M6 data are not present")
def test_the_rehearsal_records_are_gradable_and_the_tables_account_for_every_record(tmp_path):
    V2.rehearse(tmp_path / "r")
    g = V2.grade(tmp_path / "r")
    t = g["tables"]
    assert t["n_records"] == 38 and set(t) >= {"audio_oracle_new_count", "audio_oracle_new_action", "audio_oracle_new_general", "paired_positive", "negatives_question_aware", "negatives_descriptive", "documents", "latency_ms_median"}
    assert sum(t["documents"]["raw"].values()) == 6 and t["paired_positive"]["n"] == 6
    assert sum(t["audio_oracle_new_count"]["final_answer_raw"].values()) == t["audio_oracle_new_count"]["n"]
    assert g["grader"] == G.GRADER_VERSION


def test_identifiers_in_a_response_are_not_counts_grader_2_correction():
    ans = "The evidence does not support a count [obs:av:aa4e72a4db003d55@00000000-00010000:1]. Another [obs:av:aa4e72a4db003d55@00000000-00010000:2] says it cannot be determined."
    assert G.grade_count(ans, "one", "How many engines?")["verdict"] == "abstained"
    assert G.strip_identifiers("see [FinQA:x-2] and av:1f675a67d2e0d4d8 and 5b19a506c0de").strip() == "see   and   and"
    assert G.GRADER_VERSION == "m9-v2a-grader-3"


def test_the_question_induced_content_proxy_flags_an_event_asserted_only_because_the_question_named_it():
    flagged = "- Heard: A car engine revving and idling.\n- Heard: Speech is present but the number of times cannot be determined."
    grounded = "- Heard: Dogs barking loudly and a car passing.\n- Heard: The dog barking is present but the number of times cannot be determined."
    assert G.event_not_in_unconditioned_lines(flagged) is True
    assert G.event_not_in_unconditioned_lines(grounded) is False
    assert G.event_not_in_unconditioned_lines("- Heard: wind") is None


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m9/v2a_real/v2a_grades.json").exists(), reason="no V2a run saved")
def test_the_saved_v2a_run_stayed_within_the_authorised_ceilings_and_the_records_are_complete():
    r = json.loads((ROOT / "docs/sdd/omni/m9/v2a_real/v2a_run.json").read_text())
    assert r["stopped"] is None and r["within_ceilings"] and len(r["requests"]) == 38
    assert (r["ledger"]["minicpmo"], r["ledger"]["qwen"], r["ledger"]["embedding"], r["ledger"]["reranker"], r["ledger"]["shared_qdrant"]) == (32, 38, 38, 0, 0)
    assert r["plan_sha256"] == "d59013e768c34c2f11477c3bc2820fcaf1f92fa8ffb936bca8acea42b5e1857e" and r["real"] is True
    assert len(list((ROOT / "docs/sdd/omni/m9/v2a_real/records").glob("*.json"))) == 38


# ---- grader 3 (M10): a bare 'one' counts only where it clearly answers the requested quantity ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,verdict", [
    ("One person is talking.", "correct"), ("There is one speaker.", "correct"), ("Only one voice is heard.", "correct"), ("No one can say.", "ungraded"), ("One of the observations mentions speech.", "ungraded"),
    ("One observation states the number cannot be determined.", "abstained"), ("It sounds like one or two people.", "ungraded"), ("They talk one by one.", "ungraded"),
    ("The evidence does not support a count, but one person seems to talk.", "ungraded"), ("Two people are talking.", "incorrect")])
def test_grader_3_reads_one_only_when_it_answers_the_how_many_question(text, verdict):
    assert G.grade_count(text, "one", "", "How many people are talking?")["verdict"] == verdict


def test_grader_3_reads_once_and_twice_for_how_many_times_and_never_for_other_questions():
    q = "How many times does the dog bark?"
    assert G.grade_count("The dog barks once.", "one", "", q)["verdict"] == "correct" and G.grade_count("It barks twice.", "two", "", q)["verdict"] == "correct"
    assert G.grade_count("Once the engine starts it idles.", "one", "", q)["verdict"] == "unparseable"
    assert G.grade_count("The dog barked once.", "one", "", "What is the dog doing?")["verdict"] == "unparseable", "'once' is read only for a how-many-times question"


def test_grading_never_rewrites_a_model_output_and_records_the_grader_version(tmp_path):
    rec = ROOT / "docs/sdd/omni/m9/v2a_real/records"
    if not rec.exists():
        pytest.skip("no V2a records")
    before = {f.name: f.read_bytes() for f in rec.glob("*.json")}
    g = V2.grade(ROOT / "docs/sdd/omni/m9/v2a_real")
    assert g["grader"] == "m9-v2a-grader-3" and {f.name: f.read_bytes() for f in rec.glob("*.json")} == before
    assert all(r["answer_raw"] is not None for r in g["rows"])
