"""bench.s0_forensics on small invented rows (the real rows are summarised in bench/results/s0_forensics)."""

from pathlib import Path

import pytest

from bench import s0_forensics as f
from bench.table_render import figures

SAMPLE = (Path(__file__).parent / "fixtures" / "vllm_metrics_sample.txt").read_text()


def row(case, repeat, secs, out=60, att=1, answer="a", delivered=("1", "2"), tokens=100):
    return {"case_id": case, "repeat": repeat, "reasoner_seconds": secs, "completion_tokens_final": out, "n_attempts": att,
            "answer": answer, "delivered": list(delivered), "prompt_tokens_final": tokens}


def test_first_send_against_repeat_is_paired_by_case():
    rows = [row("a", 0, 2.0, 60), row("a", 1, 1.0, 60), row("b", 0, 3.0, 80), row("b", 1, 1.5, 80), row("c", 0, 1.9, 40), row("c", 1, 0.9, 40)]
    r = f.first_send_vs_repeat(rows)
    assert r["cases"] == 3 and r["first_send_slower"] == 3 and r["sign_test_p"] == pytest.approx(0.25)
    assert r["median_difference_s"] == 1.0 and r["fit_first"]["intercept_s"] > r["fit_repeat"]["intercept_s"]


def test_two_runs_are_classified_by_what_changed_in_the_input():
    mk = lambda d, ans, fb=(), ranked=("1", "2", "3"): {"delivered": list(d), "answer": ans, "fallbacks": list(fb), "correct": 1.0, "ranked": list(ranked)}
    r1 = {"q1": mk("12", "Net income was 5,000"), "q2": mk("12", "same"), "q3": mk("12", "x"), "q4": mk("12", "y", fb=["EVIDENCE_SHORTENED_TO_FIT_CONTEXT"])}
    r2 = {"q1": mk("12", "Net income was 6,000"), "q2": mk("12", "same"), "q3": mk("21", "x2"), "q4": mk("12", "y2", fb=["EVIDENCE_SHORTENED_TO_FIT_CONTEXT"])}
    out = f.stability_of_two_runs(r1, r2, ["q1", "q2", "q3", "q4"], figures)["by_input_change"]
    same = out["same pages, same order, no context-shortening in either run"]
    assert same == {"questions": 2, "answer text differs": 1, "figures differ": 1, "grade differs": 0}
    assert out["same pages, new order"]["questions"] == 1
    assert out["same pages, same order, context shortened in a run"]["answer text differs"] == 1


def test_number_format_changes_are_not_figure_changes():
    assert f.figure_signature("Rose by $2,391 million [vidore_84].", figures) == f.figure_signature("Rose by $2.391 million [vidore_9].", figures)
    assert f.figure_signature("up 15,2 bn", figures) != f.figure_signature("up 3,7 bn", figures)


def test_cold_and_warm_sends_of_one_prompt_are_compared():
    attempt1 = [row("a", 0, 2, answer="x"), row("a", 1, 1, answer="y"), row("b", 0, 2, answer="z"), row("b", 1, 1, answer="z")]
    later = [row("a", 0, 1, answer="y"), row("a", 1, 1, answer="y"), row("b", 0, 1, answer="z"), row("b", 1, 1, answer="z")]
    out = f.repeats_of_one_prompt(attempt1, later, figures)
    assert out["first_vs_repeat_same_run"]["flipped"] == ["a"] and out["first_vs_repeat_same_run"]["answers_identical"] == 1
    assert out["repeat_vs_repeat_later_run"]["answers_identical"] == 2


def test_equal_token_counts_with_a_different_order_are_counted():
    replay = {"a": row("a", 0, 1, delivered=("1", "2"), tokens=500), "b": row("b", 0, 1, delivered=("1", "2"), tokens=500)}
    live = {"a": {"delivered": ["2", "1"], "input_tokens": 500}, "b": {"delivered": ["1", "2"], "input_tokens": 480}}
    out = f.token_equality_is_weak(replay, live)
    assert out == {"cases": 2, "equal_token_counts": 1, "of_those_with_a_different_page_order": 1, "of_those_with_a_different_first_page": 1}


def test_server_lifetime_context_is_computed_from_a_real_page():
    c = f.metrics_context(SAMPLE)
    assert 0 < c["share_of_prompt_tokens_from_prefix_cache"] < 1 and 0 < c["multimodal_cache_hit_rate"] < 1
    assert c["mean_e2e_s"] > c["mean_ttft_s"] > c["mean_queue_s"]
