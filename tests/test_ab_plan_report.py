"""bench.ab_plan (offline dry run) and bench.ab_report (validity and outcome), on invented rows and a fake reasoner."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import ab_plan, ab_report, payload_fingerprint as pf
from bench.reader_replay import Replayer
from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import CorpusRegistry

ROOT = Path(__file__).resolve().parents[1]
TABLE = ("| Year ended December 31, (in millions) | Year ended December 31, (in millions) | 2024 | 2023 |\n"
         "|  | Credit | 1,545 $ | 1,434 |\n|  | Equity | $ 13,476 | 10,229 |")
PAGES = {f"vidore_{i}": (TABLE if i in (2, 3) else f"Page {i}. Net income was {i * 1000} million in 2024. " * 3) for i in range(1, 8)}
RANKED = ["vidore_4", "vidore_2", "vidore_7", "vidore_1", "vidore_5", "vidore_3", "vidore_6"]


def _setup(pages=PAGES, images=None):
    scope = {"collection_name": "c", "collection_alias": None, "request_selectable": True, "modality": "visual_document_page",
             "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m"}
    ctrl = ProductionMultimodalController(model_gateway=ab_plan.RecordingReasoner(), minicpm_client=SimpleNamespace(base_url="x"))
    ctrl.corpus_registry = CorpusRegistry({"version": "t", "default_scope": "vidore_dev", "scopes": {"vidore_dev": scope}}, ROOT)
    ctrl.hierarchical_router = SimpleNamespace(route_request=lambda **k: (_ for _ in ()).throw(AssertionError("no router")))
    pool = [{"id": cid, "candidate_id": cid, "modality": "PDF_PAGE", "content": text, "score": 1.0 / (i + 1), "metadata": {},
             **({"image_path": str(images / f"{cid}.png")} if images else {})} for i, (cid, text) in enumerate(pages.items())]
    frozen = {"q1": {"case_id": "q1", "ranked": RANKED, "pool": pool}, "q2": {"case_id": "q2", "ranked": RANKED, "pool": [dict(p, content=f"Plain {p['id']} text.") for p in pool]}}
    return ctrl, frozen, {"q1": "What was credit?", "q2": "What was it?"}


def test_dry_run_finds_the_questions_b_changes_without_any_server(monkeypatch, tmp_path):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "0")
    for i in range(1, 8):
        (tmp_path / f"vidore_{i}.png").write_bytes(b"\x89PNG")
    ctrl, frozen, queries = _setup(images=tmp_path)
    rows = ab_plan.dry_run(["q1", "q2"], controller=ctrl, frozen=frozen, queries=queries)
    p = ab_plan.plan(rows)
    assert p["S_B"] == ["q1"] and p["identical_requests"] == ["q2"], "B changes the question whose pages hold a damaged table, and only that one"
    assert p["only_text_differs"] == p["of_usable"] == 2
    assert p["pages_changed_per_question"]["q1"] == ["vidore_2"]
    a, b = rows["A"]["q1"], rows["B"]["q1"]
    assert a["media_files"] == b["media_files"] == ["vidore_4.png"] and a["delivered"] == b["delivered"]
    assert a["attempts"][0]["posts"][0]["source"] == "reconstructed", "the stand-in has no provider to capture from; the body is rebuilt and said to be"


def test_repeat_subset_is_reproducible_and_a_subset():
    ids = [f"vidore_{i}" for i in range(40)]
    one, two = ab_plan.select_repeat_subset(ids, 12), ab_plan.select_repeat_subset(list(reversed(ids)), 12)
    assert one == two and len(one) == 12 and set(one) <= set(ids)
    assert ab_plan.select_repeat_subset(ids, 12, seed="other") != one


# -- report -------------------------------------------------------------------

def fp(text="t", images=("i",), max_tokens=128):
    return {"payload": pf.sha(text + "|".join(images) + str(max_tokens)), "text": pf.sha(text), "text_chars": len(text), "images": [{"sha256": pf.sha(i), "bytes": 1, "mime": "image/png"} for i in images],
            "params": pf.sha(str(max_tokens)), "param_values": {"max_tokens": max_tokens}, "salted": True, "parts": ["image", "text"]}


def ev(pages, texts=None, images=None):
    items = [{"id": p, "text": pf.sha((texts or {}).get(p, p)), "image": (images or {}).get(p, "img" if i == 0 else None)} for i, p in enumerate(pages)]
    return {"items": items, "sha256": pf.sha(str(items))}


def row(case, text="t", pages=("1", "2"), texts=None, answer="Net income 5,000", salted=True, cached=0, attributable=True, attempts=1, tokens=1000, images=("i",), finish="stop"):
    post = {"source": "captured", "status": 200, "fingerprint": fp(text, images)}
    att = {"max_tokens": 128, "posts": [post], "payload_sha256": post["fingerprint"]["payload"], "error": None, "finish_reason": finish,
           "vllm": {"attributable": attributable, "cached_tokens": cached, "prompt_tokens": tokens}}
    return {"case_id": case, "repeat": 0, "answer": answer, "status": "ANSWERED", "delivered": list(pages), "evidence": ev(pages, texts), "salted": salted, "error": None, "n_failed_attempts": 0,
            "attempts": [att] * attempts, "n_attempts": attempts, "final_payload_sha256": post["fingerprint"]["payload"], "prompt_tokens_final": tokens}


def arms(n=6, change=True):
    a = {f"q{i}": row(f"q{i}", text="a") for i in range(n)}
    b = {f"q{i}": row(f"q{i}", text="b" if change else "a", texts={"1": "rebuilt"}) for i in range(n)}
    return a, b


def test_integrity_passes_when_b_changes_only_page_text():
    a, b = arms()
    v = ab_report.validity(a, b)
    assert v["checks"]["V2_b_changes_only_page_text"]["pass"] and v["checks"]["all_pass_for_outcome"]
    assert v["integrity"]["only_text_differs"] == 6 and v["integrity"]["text_differs"] == 6


@pytest.mark.parametrize("mutate,check", [
    (lambda b: b["q0"].update(attempts=[dict(b["q0"]["attempts"][0], posts=[{"source": "captured", "status": 200, "fingerprint": fp("b", images=("OTHER",))}])]), "V2_b_changes_only_page_text"),
    (lambda b: b["q0"].update(evidence=ev(["2", "1"])), "V2_b_changes_only_page_text"),
    (lambda b: b["q0"].update(attempts=[dict(b["q0"]["attempts"][0], posts=[{"source": "captured", "status": 200, "fingerprint": fp("b", max_tokens=256)}])]), "V2_b_changes_only_page_text"),
])
def test_integrity_fails_when_b_also_changes_an_image_the_order_or_a_parameter(mutate, check):
    a, b = arms()
    mutate(b)
    v = ab_report.validity(a, b)
    assert not v["checks"][check]["pass"] and not v["checks"]["all_pass_for_outcome"]


def test_text_identical_requests_in_the_run_are_flagged_because_they_carry_no_information():
    a, b = arms(change=False)
    assert not ab_report.validity(a, b)["checks"]["V2_b_changes_only_page_text"]["pass"]


def test_cold_cache_and_attribution_are_checked_on_the_metrics_of_each_attempt():
    a, b = arms()
    b["q1"] = row("q1", text="b", cached=3000)                      # a salted request that was served a cached prefix
    v = ab_report.validity(a, b)
    assert v["checks"]["V4_cache_isolation"]["pass"] is False and v["attribution"]["cold_share"] < 0.95
    a, b = arms()
    for r in (a["q0"], b["q0"], a["q1"], b["q1"]):
        r["attempts"][0]["vllm"]["attributable"] = False
    v = ab_report.validity(a, b)
    assert v["checks"]["V5_metrics_attributable"]["pass"] is False and v["checks"]["all_pass_for_outcome"], "latency claims go, outcomes stay"


def test_a_longer_prompt_or_a_different_retry_path_is_reported_against_validity():
    a, b = arms()
    for r in b.values():
        r["prompt_tokens_final"] = 1300
    assert not ab_report.validity(a, b)["checks"]["V3_attempt_paths_and_length"]["pass"]
    a, b = arms(n=6)
    b["q0"] = dict(row("q0", text="b", texts={"1": "rebuilt"}, attempts=2))
    v = ab_report.validity(a, b)["checks"]["V3_attempt_paths_and_length"]
    assert v["attempt_path_differs"] == ["q0"]


def test_outcome_is_paired_by_question_with_wins_losses_and_exclusions():
    ids = [f"q{i}" for i in range(12)]
    ga = {c: i < 3 for i, c in enumerate(ids)}
    gb = {c: (i < 3 and i != 0) or i in (5, 6, 7, 8, 9) for i, c in enumerate(ids)}
    out = ab_report.outcome(ga, gb, clusters={c: c for c in ids}, subsets={"S_B": ids[:10]}, exclude={"retry": ["q5"]}, n_boot=200)
    assert out["all"]["wins"] == 5 and out["all"]["losses"] == 1 and out["all"]["wins_ids"] == ["q5", "q6", "q7", "q8", "q9"]
    assert out["all"]["ties_both_right"] == 2 and out["all"]["ties_both_wrong"] == 4 and "provisional" in out["all"]["grader"]
    assert out["S_B"]["n"] == 10 and out["excluding_retry"]["wins"] == 4


def test_decision_rule_is_fixed_and_never_confirmatory():
    a, b = arms()
    valid = ab_report.validity(a, b)
    d = lambda w, l, fw=0, fl=0: ab_report.decide(valid, {"wins": w, "losses": l, "p_exact": ab_report.mcnemar_exact(w, l)}, {"all_figures_wins": ["x"] * fw, "all_figures_losses": ["x"] * fl})
    assert d(8, 2)["verdict"] == "go to a fresh-sample study" and d(8, 2)["confirmatory"] is False
    assert d(8, 2)["criterion_kind"].startswith("screening") and "not a test of significance" in d(8, 2)["criterion_kind"] and "provisional" in d(8, 2)["grader"]
    assert d(5, 3)["verdict"] == "inconclusive" and d(4, 0)["verdict"] == "go to a fresh-sample study"
    assert d(6, 6)["verdict"] == "stop" and d(0, 0)["verdict"] == "stop"
    assert d(8, 2, fw=0, fl=4)["verdict"] == "stop", "the judge-free outcome vetoes a judge-only gain"
    assert d(7, 2, fw=1, fl=1)["verdict"] == "go to a fresh-sample study"
    bad_a, bad_b = arms(change=False)
    assert ab_report.decide(ab_report.validity(bad_a, bad_b), {"wins": 9, "losses": 0, "p_exact": 0.004}, {})["verdict"] == "not interpretable"


def test_reader_noise_on_identical_input_is_measured_on_the_repeated_subset():
    a = {f"q{i}": row(f"q{i}", answer="Net income was 5,000") for i in range(4)}
    a2 = {f"q{i}": row(f"q{i}", answer="Net income was 5,000" if i < 2 else ("Net income was 5.000" if i == 2 else "Net income was 9,000")) for i in range(4)}
    from bench.table_render import figures
    n = ab_report.noise_on_identical_input(a, a2, {c: True for c in a}, {"q0": True, "q1": True, "q2": True, "q3": False}, figures)
    assert n == {"questions": 4, "same_final_payload": 4, "answer_text_identical": 2, "figures_identical": 3, "grade_flips": 1, "flipped": ["q3"]}


def test_attribution_counts_only_requests_that_were_ours_alone():
    a, b = arms()
    a["q0"]["attempts"][0]["vllm"]["attributable"] = False
    att = ab_report.attribution(list(a.values()) + list(b.values()))
    assert att["attempts"] == 12 and att["attributable"] == 11 and att["cold_share"] == 1.0


# -- the run itself (fake reasoner; nothing is sent anywhere) ---------------------------------

def test_schedule_interleaves_a_and_b_balances_their_order_and_repeats_a_after_its_pair():
    ids = [f"q{i}" for i in range(10)]
    jobs = ab_plan.schedule(ids, ["q3", "q7"])
    assert [j for j in jobs if j[2] == "main"].__len__() == 20 and sum(j[2] == "repeat" for j in jobs) == 2
    firsts = [jobs[i][1] for i in range(len(jobs)) if jobs[i][2] == "main" and (i == 0 or jobs[i - 1][0] != jobs[i][0])]
    assert firsts.count("A") == firsts.count("B") == 5, "A goes first for half of the questions"
    for case in ("q3", "q7"):
        idx = [i for i, j in enumerate(jobs) if j[0] == case]
        assert [jobs[i][2] for i in idx] == ["main", "main", "repeat"] and jobs[idx[-1]][1] == "A"
    assert ab_plan.schedule(ids, ["q3"]) == ab_plan.schedule(list(reversed(ids)), ["q3"]), "reproducible from the seed"


def test_run_pilot_writes_the_three_result_folders_and_honours_the_guard(monkeypatch, tmp_path):
    from bench import reader_replay

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    monkeypatch.setattr(reader_replay, "RESULTS", tmp_path)
    monkeypatch.setattr(reader_replay, "reasoner_load", lambda: {"loadavg1": 10.0, "running": 0.0, "waiting": 0.0, "gpu_util": 0.0, "gpu_mem_used_mib": 0.0})
    ctrl, frozen, queries = _setup()
    rp = Replayer(ctrl, frozen, {c: {"query": q, "gold": []} for c, q in queries.items()})
    m = ab_plan.run_pilot(rp, ["q1", "q2"], ["q1"], "t", authorized_by="owner")
    assert m["sent"] == m["planned"] == 5 and m["stopped"] is None and m["authorized_by"] == "owner"
    for name, n in (("A", 2), ("B", 2), ("A2", 1)):
        lines = (tmp_path / f"t_{name}" / "replay.jsonl").read_text().splitlines()
        assert len(lines) == n
    # a guard stop ends the run at once and the manifest says why
    monkeypatch.setattr(reader_replay, "reasoner_load", lambda: {"loadavg1": 10.0, "running": 0.0, "waiting": 9.0, "gpu_util": 0.0, "gpu_mem_used_mib": 0.0})
    rp = Replayer(ctrl, frozen, {c: {"query": q, "gold": []} for c, q in queries.items()})
    m = ab_plan.run_pilot(rp, ["q1", "q2"], [], "u", authorized_by="owner")
    assert m["sent"] == 0 and "queue 9" in m["stopped"]


def test_grading_labels_every_row_as_provisional(monkeypatch, tmp_path):
    import json as _json

    monkeypatch.setattr(ab_report, "RESULTS", tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "replay.jsonl").write_text(_json.dumps(row("q1")) + "\n")
    import bench.page_qa as pq
    monkeypatch.setattr(pq, "questions", lambda: [{"case_id": "q1", "query": "?", "reference": "5,000"}])
    out = ab_report.grade(["x"], tmp_path / "g.jsonl", judge=lambda q, r, a: True)
    line = _json.loads(out.read_text().splitlines()[0])
    assert line["correct"] is True and "provisional" in line["grader"]


def test_reference_figures_outcome_counts_ties_and_names_what_it_measures():
    a = {"q1": {"answer": "Revenue was 5,000"}, "q2": {"answer": "no number"}, "q3": {"answer": "Revenue was 5,000"}}
    b = {"q1": {"answer": "Revenue was 5,000"}, "q2": {"answer": "Revenue was 5,000"}, "q3": {"answer": "x"}}
    f = ab_report.figure_outcome(a, b, {c: "Revenue was $5,000 million." for c in a})
    assert f["all_figures_wins"] == ["q2"] and f["all_figures_losses"] == ["q3"] and f["ties_both_all_stated"] == 1 and "no judge" in f["what"]


def test_structured_outcome_tells_a_right_number_in_the_wrong_period_from_a_right_answer():
    qs = {"q1": {"query": "What was Citigroup's net income in 2024 and in 2023?", "reference": "Citigroup's net income was $12,682 million in 2024, compared with $9,228 million in 2023."},
          "q2": {"query": "What was the CET1 ratio in 2024?", "reference": "The CET1 ratio was 13.6% in 2024."}}
    a = {"q1": {"answer": "Citigroup's net income was $12,682 million in 2023 and $9,228 million in 2024."}, "q2": {"answer": "The CET1 ratio was 13.6% in 2024."}}
    b = {"q1": {"answer": "Citigroup's net income was $12,682 million in 2024 and $9,228 million in 2023."}, "q2": {"answer": "The CET1 ratio was 12.0% in 2024."}}
    o = ab_report.structured_outcome(a, b, qs)
    assert o["wins"] == ["q1"] and o["losses"] == ["q2"] and o["ties_both_right"] == 0 and o["ties_both_wrong"] == 0
    assert o["failures_by_component"]["a"] == {"period": 2} and o["failures_by_component"]["b"] == {"value": 1}
    assert "provisional" in o["what"]


# -- the small plan, built from local files -----------------------------------------------------

def test_balanced_selection_takes_the_same_number_from_each_document_reproducibly():
    cand = {f"a{i}": "A" for i in range(9)} | {f"b{i}": "B" for i in range(3)} | {f"c{i}": "C" for i in range(6)}
    chosen = ab_plan.balanced_selection(cand, 4, "s")
    assert sorted(cand[c] for c in chosen) == ["A"] * 4 + ["B"] * 3 + ["C"] * 4, "a document with fewer questions gives all of them"
    assert chosen == ab_plan.balanced_selection(dict(reversed(list(cand.items()))), 4, "s") and chosen != ab_plan.balanced_selection(cand, 4, "t")


def test_the_mini_plan_is_drawn_from_questions_b_changes_that_fit_the_context_and_needs_no_embedding_or_search(monkeypatch):
    from pathlib import Path as _P
    if not _P("/mnt/example/user/.cache/huggingface/datasets/vidore___vidore_v3_finance_en").exists() or not ab_plan.reader_replay.FROZEN.exists():
        pytest.skip("local corpus not present")
    monkeypatch.setenv("MMR_MEDIA_ROOTS", "/mnt/example/user/My___Proj/Production_Project")
    out = ab_plan.prepare_mini(write_frozen=False)
    chosen = [c["case"] for c in out["chosen"]]
    assert len(chosen) == 12 and out["chosen_by_document"] == {"citigroup_2024": 4, "goldman_sachs_2024": 4, "jpmorgan_chase_2024": 4}
    assert set(out["repeat_subset"]) <= set(chosen) and len(out["repeat_subset"]) == 6
    assert all(c["exposure"] in ("clean", "dx") for c in out["chosen"]), "never a rules question: B was written on those"
    est = out["prompt_token_estimate"]["per_question"]
    assert all(max(est[c].values()) <= ab_plan.INPUT_LIMIT - ab_plan.CONTEXT_MARGIN for c in chosen), "no question near the context window"
    r = out["requests"]
    assert r["embedding"] == 0 and r["qdrant"] == 0 and r["reasoner_total"] == 30 and r["grader"] == 30 and r["planned_total"] == 60
    assert out["S_B_size"] == 48 and out["context_unsafe_S_B_left_out"] == 22


def test_the_mini_screening_rule_is_stricter_per_loss_and_names_itself():
    a, b = arms()
    valid = ab_report.validity(a, b)
    d = lambda w, l, rule: ab_report.decide(valid, {"wins": w, "losses": l, "p_exact": ab_report.mcnemar_exact(w, l)}, {"wins": [], "losses": []}, rule=rule)
    assert d(3, 0, "mini12")["verdict"] == "go to a fresh-sample study" and d(4, 1, "mini12")["verdict"] == "go to a fresh-sample study"
    assert d(3, 1, "mini12")["verdict"] == "inconclusive" and d(5, 2, "mini12")["verdict"] == "inconclusive", "five wins to two losses is not three to one"
    assert d(2, 2, "mini12")["verdict"] == "stop"
    assert d(5, 1, "pilot48")["verdict"] == "go to a fresh-sample study" and d(4, 1, "mini12")["rule"] == {"name": "mini12", "minimum_net_wins": 3, "minimum_wins_per_loss": 3.0}


def test_the_dry_run_does_not_leave_the_process_wide_logging_switch_on(monkeypatch, tmp_path):
    """Regression: ``dry_run`` used to call ``logging.disable(WARNING)`` and never undo it, silencing every later warning in the process (and failing an unrelated test that reads one)."""
    import logging

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "0")
    for i in range(1, 8):
        (tmp_path / f"vidore_{i}.png").write_bytes(b"\x89PNG")
    ctrl, frozen, queries = _setup(images=tmp_path)
    before = logging.root.manager.disable
    ab_plan.dry_run(["q1"], controller=ctrl, frozen=frozen, queries=queries)
    assert logging.root.manager.disable == before
    with pytest.raises(KeyError):                                         # also restored when the dry run fails
        ab_plan.dry_run(["nope"], controller=ctrl, frozen=frozen, queries=queries)
    assert logging.root.manager.disable == before
