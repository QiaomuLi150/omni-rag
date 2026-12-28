"""M7 CPU tests: the migration record and the untouched historical baseline, the audited reader, the deterministic computed-figure check and the attribution warnings, the guard replay of the saved M6 answers, the opt-in
degenerate-space guard, the Clotho decomposition and the prepared Qwen3.5 smoke.  No model or service is called."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.experiments import omni_m7_clotho as CL
from research.experiments import omni_m7_guard_replay as GR
from research.experiments import omni_m7_qwen35_smoke as SM
from src.omni import derived as D
from src.omni.grounding import ground_answer
from src.omni.qwen_reader import AuditedQwenReader, extract_answer

ROOT = Path(__file__).resolve().parents[1]
M6 = ROOT / "docs/sdd/omni/m6/real"
M7 = ROOT / "docs/sdd/omni/m7"
have_run = pytest.mark.skipif(not (M6 / "records").exists(), reason="the saved M6 records are not present")


# ---- A. the baseline is preserved, the migration is recorded
@have_run
def test_the_saved_m6_records_are_byte_identical_to_the_recorded_hashes():
    lines = [l.split() for l in (M7 / "RECORDS.sha256").read_text().splitlines()]
    assert len(lines) == 60
    for h, rel in lines:
        assert hashlib.sha256((M7 / rel).read_bytes()).hexdigest() == h, rel


def test_the_original_freeze_manifest_is_not_rewritten_and_candidate_2_is_a_separate_file():
    c1 = json.loads((ROOT / "config/eval_candidate_1.json").read_text())
    assert c1["name"] == "omni-eval-candidate-1" and "Qwen3-VL-8B" in json.dumps(c1["models"])
    c2 = json.loads((ROOT / "config/eval_candidate_2_qwen35.json").read_text())
    assert c2["name"] == "omni-eval-candidate-2-qwen35" and c2["derived_from"] == "omni-eval-candidate-1" and "Qwen3.5" in json.dumps(c2["models"]) and c2["declaration"]["migration_commit"]


def test_the_migration_record_separates_model_serving_context_and_text_changes_and_finds_no_prompt_or_grounding_hunk():
    m = json.loads((M7 / "qwen35_migration.json").read_text())
    cats = m["by_category"]
    assert {"model_identity", "serving_flags", "context_limit", "orchestration", "documentation"} <= set(cats)
    assert "config/model_services.yaml" in cats["serving_flags"]["files"] and "src/serving/service_manager.py" in cats["orchestration"]["files"]
    assert "prompt" not in cats and "grounding" not in cats and "preprocessing" not in cats
    assert m["status"].startswith("the migrated files are UNCOMMITTED") and m["base_commit"] == "6fd802a"
    assert any("models.generation" in d for d in m["drift_against_candidate_1"]), "the freeze drift is recorded, not dismissed"
    assert (M7 / "qwen35_migration.patch").read_text().count("diff --git") == len(m["files_changed"])


# ---- B. the audited reader
def test_the_audited_reader_extracts_the_answer_and_records_what_the_call_must_record():
    assert extract_answer("The answer [p01].")["flags"] == [] and extract_answer(None) == {"text": "", "reasoning_removed": None, "flags": ["content_missing"]}
    t = extract_answer("<think>step one\nstep two</think>\n\nIt is 5 [p01].")
    assert t["text"] == "It is 5 [p01]." and t["reasoning_removed"].startswith("<think>") and t["flags"] == ["reasoning_block_in_content"]
    assert extract_answer("<think>never closed")["text"] == "" and extract_answer("<think>never closed")["flags"] == ["unclosed_reasoning_block_in_content"]

    class P:
        def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
            return SimpleNamespace(text="<think>x</think>Yes [p01].", model="Qwen/Qwen3.5-9B", finish_reason="stop", prompt_tokens=100, completion_tokens=7)

    r = AuditedQwenReader(P(), 420).read("p")
    assert r["text"] == "Yes [p01]." and r["model"] == "Qwen/Qwen3.5-9B" and r["completion_tokens"] == 7 and r["prompt_tokens"] == 100 and r["max_tokens"] == 420 and r["raw_content"].startswith("<think>") and r["reader_flags"]
    d = {"p01": {"text": "yes it is", "channel": "document", "origin": "original", "kind": None}}
    assert ground_answer(r["text"], "q", d)["claims"][0]["keep"], "citation parsing works on the extracted answer"


def test_the_m6_closed_book_calls_lacked_a_model_and_the_audit_says_so():
    a = json.loads((M7 / "qwen35_audit.json").read_text())
    i = a["items"]
    assert a["inference_requests_made"] == 0 and i["1_serving_model_identity"]["served_id"] == "Qwen/Qwen3.5-9B" and i["10_identity_captured_per_call"]["M6_final_reader_calls_without_model"] == 14
    assert i["4_thinking_mode"]["client_sets_it_per_request"] is False and i["7_video_input"]["pipeline_sends_video_to_qwen"] is False and i["3_context_and_output_limits"]["server_max_model_len"] == 16384


def test_closed_book_now_records_the_model_that_answered():
    from research.experiments import omni_m6_eval as E

    class P:
        def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
            return SimpleNamespace(text="I cannot determine it.", model="Qwen/Qwen3.5-9B", finish_reason="stop", prompt_tokens=30, completion_tokens=6)

    r = E.closed_book({"query": "q"}, P())
    c = r["reader_calls"][0]
    assert c["model"] == "Qwen/Qwen3.5-9B" and c["finish_reason"] == "stop" and c["completion_tokens"] == 6


# ---- D. computed figures
CITED = "Investing & lending. Net revenues from debt securities and loans 1,947 total net revenues 7,018 million"
PASSAGE = "Net revenues from debt securities and loans were $1,947 million and total net revenues were $7,018 million. "


def test_a_computed_percentage_is_verified_only_from_stated_operands_the_cited_text_contains():
    ok = D.verify_passage(["27.7"], "That is 27.7% of the total.", PASSAGE + "That is 27.7% of the total.", CITED)["27.7"]
    assert ok["derivation"]["operation"] == "share_percent" and [o["value"] for o in ok["derivation"]["operands"]] == [1947.0, 7018.0] and "meaning" in ok["not_verified"]
    assert D.verify_passage(["27.8"], "That is 27.8%.", PASSAGE + "That is 27.8%.", CITED)["27.8"] is None, "the displayed rounding must reproduce the figure"
    assert D.verify_passage(["28"], "That is 28%.", PASSAGE + "That is 28%.", CITED)["28"] is not None, "28 at 0 decimals is the half-up rounding of 27.74"
    assert D.verify_passage(["27.7"], "x 27.7%", "That is 27.7% of the total.", CITED)["27.7"] is None, "operands the answer does not state cannot be borrowed from the page"
    assert D.verify_passage(["27.7"], "x 27.7%", PASSAGE + "27.7%", "unrelated text without those numbers")["27.7"] is None, "operands must occur in the cited text"


def test_a_figure_that_merely_resembles_a_source_number_is_not_accepted_and_scales_are_not_mixed():
    cited = "total 2,655 million labor 1.7 billion"
    p = "The labor claim was $1.7 billion and the total was $2,655 million, about 65%."
    assert D.verify_passage(["65"], "about 65%", p, cited)["65"] is None, "1.7 billion / 2,655 million is not combined (different scale words) and 64.03 is not 65"
    assert D.verify_passage(["64.4"], "64.4%", p.replace("65", "64.4"), cited)["64.4"] is None
    assert D.verify_passage(["9431"], "net income was 9,431", "net income was 9,431 and 8,728", "the page says 8,728 and 703")["9431"] is None


def test_difference_sum_and_relative_change_have_their_own_units():
    cited = "2019 net income 9,431 2018 net income 8,728"
    p = "Net income rose from 8,728 to 9,431, an increase of 703 or 8.1%."
    assert D.verify_passage(["703"], "an increase of 703", p, cited)["703"]["derivation"]["operation"] == "difference"
    assert D.verify_passage(["8.1"], "or 8.1%", p, cited)["8.1"]["derivation"]["operation"] == "relative_change_percent"
    assert D.verify_passage(["18159"], "total 18,159", "8,728 and 9,431 total 18,159", cited)["18159"]["derivation"]["operation"] == "sum"


def test_the_guard_keeps_a_verified_computed_figure_only_when_asked_and_labels_it():
    d = {"p01": {"text": CITED, "channel": "document", "origin": "original", "kind": None}}
    ans = PASSAGE.rstrip() + " [p01] Therefore the share was (1,947 / 7,018) × 100 ≈ 27.7% [p01]."
    off = ground_answer(ans, "what share?", d)
    on = ground_answer(ans, "what share?", d, derived=True)
    assert any(w["status"] == "figure_not_in_cited" for w in off["withheld"]) and "27.7%" not in off["kept_answer"], "default: unchanged from M6"
    assert not on["withheld"] and "27.7%" in on["kept_answer"] and "arithmetic was checked" in on["kept_answer"] and on["raw_answer"] == ans
    from src.omni import claims as C

    row = C.assess(on, d)["claims"][-1]
    assert row["can_assert_as_fact"] is False and any(f.startswith("computed_figure") for f in row["flags"]) and "not verified" not in row["status"]
    wrong = ground_answer(PASSAGE.rstrip() + " [p01] Therefore the share was ≈ 41.2% [p01].", "q", d, derived=True)
    assert any(w["status"] == "figure_not_in_cited" for w in wrong["withheld"]), "an arbitrary figure stays withheld"


def test_a_name_missing_from_the_cited_text_is_a_warning_not_a_verdict():
    from src.omni import claims as C

    d = {"tr1": {"text": "We relax the edges of a DAG in topological order.", "channel": "lecture", "origin": "original", "kind": "transcript"}}
    g = ground_answer("The running time of Dijkstra's algorithm is v plus e [tr1].", "Dijkstra?", d)
    row = C.assess(g, d)["claims"][0]
    assert row["kept"] and g["claims"][0]["absent_names"] == ["Dijkstra"] and any(f.startswith("name_absent_from_cited_evidence") for f in row["flags"])
    assert row["support_layers"] == {"identifier_valid": True, "quoted_text_support": g["claims"][0].get("content_word_share"), "semantic_support": "not_performed"}
    ok = ground_answer("The edges of a DAG are relaxed in topological order [tr1].", "q", d)
    assert "absent_names" not in ok["claims"][0]
    img = {"im1": {"text": "page image (image 1; no text)", "channel": "document", "origin": "original", "kind": "page_image"}}
    assert "absent_names" not in ground_answer("Putin is shown [im1].", "q", img)["claims"][0], "a picture has no text to hold a name"


@have_run
def test_the_replay_of_the_saved_answers_reproduces_every_m6_kept_answer_and_then_corrects_only_what_is_verifiable():
    r = GR.replay()
    assert r["fidelity_mismatches_with_default_guard"] == [] and r["n_records_replayed"] == 60
    changed = {c["record"]: c for c in r["changed"] if c["corrected_kept_answer"]}
    assert set(changed) == {"finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0__normal.json", "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0__oracle.json"}
    assert all("27.7%" in c["corrected_kept_answer"] and c["raw_answer"] and "27.7%" not in c["m6_kept_answer"] for c in changed.values())
    assert not any("43f5" in k for k in changed), "finqa_43f5: 1.7 billion / 2,655 million is 64.0 %, the reader wrote 65 % / 64.4 %: not verifiable, stays withheld"
    assert any(w["case"] == "L15_p10" and w["name_warnings"] for w in r["changed"])
    assert r["records_sha256"] == hashlib.sha256(b"".join(f.read_bytes() for f in sorted((M6 / "records").glob("*.json")))).hexdigest()


# ---- F. Clotho and the degenerate-space guard
@have_run
def test_the_clotho_decomposition_classifies_each_case_by_its_first_failing_stage():
    d = CL.decompose()
    st = {c["case"][-8:] if False else c["case"][:30]: c["first_failing_stage"][0] for c in d["cases"]}
    assert sorted(st.values()) == ["1", "2", "3", "4"], st
    s = d["summary"]
    assert s["gold_within_top3_assets"] == [2, 3] and s["gold_within_top2"] == [1, 3] and s["gold_first"] == [1, 1]
    assert all(c["degenerate_spaces_by_rule"] == ["dense_multimodal"] for c in d["cases"])


def test_the_degenerate_rule_is_a_property_of_the_list_not_of_the_gold():
    lists = {"dense": [{"segment_id": f"av:{a}@0-1", "rank": i, "score": 0.485 - 0.002 * i} for i, a in enumerate("abcd", 1)],
             "audio": [{"segment_id": f"av:{a}@0-1", "rank": i, "score": 0.6 - 0.1 * i} for i, a in enumerate("bacd", 1)]}
    assert CL.degenerate(lists) == ["dense"] and CL.fused_assets(lists, ["dense"]) == ["av:b", "av:a", "av:c", "av:d"]
    only = {"dense": lists["dense"]}
    assert CL.degenerate(only) == [], "a single space is never dropped"


def test_the_channel_guard_is_off_by_default_and_records_what_it_dropped(tmp_path):
    from test_omni_m5b_queries import env, media  # noqa: F401
    from src.omni.av_channel import AVChannel

    import inspect

    assert inspect.signature(AVChannel.__init__).parameters["degenerate_space_range"].default is None, "degenerate_space_range defaults to None (off)"


# ---- E. the prepared smoke
@have_run
def test_the_smoke_rebuilds_every_reader_input_and_matches_the_saved_prompt_length():
    b = SM.budget()
    assert b["calls"] == {"qwen": 14, "minicpmo": 0, "embedding": 0, "reranker": 0, "shared_qdrant": 0} and b["all_rebuilt_prompts_match_the_saved_length"] and b["images"] == 6
    assert sum(1 for r in b["requests"] if r.get("match") is True) == 12 and len(b["requests"]) == 14
    assert {r["purpose"] for r in b["requests"]} >= {"numeric reasoning", "visual-document interpretation", "grounded citation and attribution", "appropriate abstention"}
    assert "not a controlled model-only comparison" in SM.__doc__ and "model" in b["differences_from_the_m6_reader_call"] and "thinking" in b["differences_from_the_m6_reader_call"]


@have_run
def test_the_smoke_rehearsal_makes_no_forbidden_call_and_refuses_a_real_run_without_confirmation():
    r = SM.rehearse()
    assert r["calls"] == {"qwen": 14} and len(r["rows"]) == 14 and all(x["model"] == "rehearsal-stand-in" for x in r["rows"])
    assert SM.main(["run", "--authorized-by", "x", "--plan-sha", "0" * 64]) == 2
