"""Structured numerical correctness: a right number under the wrong period, metric, unit or entity is not a right answer."""

import pytest

from bench import structured_score as ss

Q = "What was Citigroup's net income in 2024 and in 2023?"
REF = "Citigroup's net income was $12,682 million in 2024, compared with $9,228 million in 2023."


def test_a_complete_right_answer_passes_every_component():
    r = ss.score(Q, REF, "Citigroup reported net income of $12,682 million in 2024 and $9,228 million in 2023.")
    assert r["structured_correct"] and r["n_claims"] == 2 and r["failures"] == []
    assert all(r["components_all_ok"].values())


def test_the_right_number_under_the_wrong_period_is_a_period_failure_not_a_correct_answer():
    r = ss.score(Q, REF, "Citigroup's net income was $12,682 million in 2023 and $9,228 million in 2024.")
    assert not r["structured_correct"] and r["failures"] == ["period", "period"]


def test_the_right_number_for_another_metric_is_a_metric_failure():
    r = ss.score("What were Citigroup's total revenues in 2024?", "Citigroup's total revenues were $81,139 million in 2024.", "Citigroup's operating expenses were $81,139 million in 2024.")
    assert r["failures"] == ["metric"]


def test_the_right_number_in_the_wrong_unit_or_scale_is_a_unit_failure():
    pct = ss.score("What was the CET1 ratio in 2024?", "The CET1 capital ratio was 13.6% in 2024.", "The CET1 capital ratio was 13.6 million in 2024.")
    assert pct["failures"] == ["unit"]
    wrong_scale = ss.score("What was the buyback in 2024?", "The buyback was $250 million in 2024.", "The buyback was $250 billion in 2024.")
    assert wrong_scale["failures"] == ["unit"]
    # "12,682 billion" is also read as 12.682 billion, a decimal comma: the same quantity as 12,682 million, so it is accepted
    assert ss.score("What was net income in 2024?", "Net income was $12,682 million in 2024.", "Net income was $12,682 billion in 2024.")["structured_correct"]


def test_the_same_quantity_in_another_stated_scale_is_correct():
    r = ss.score("What was net income in 2024?", "Net income was $12,682 million in 2024.", "Net income was about $12.7 billion in 2024.")
    assert r["structured_correct"], r["claims"]
    r = ss.score("What was net income in 2024?", "Net income was $12,682 million in 2024.", "Net income was $12.682 billion in 2024.")
    assert r["structured_correct"]


def test_another_entity_is_an_entity_failure():
    r = ss.score(Q, REF, "JPMorgan's net income was $12,682 million in 2024 and $9,228 million in 2023.")
    assert not r["structured_correct"] and set(r["failures"]) == {"entity"}


def test_a_wrong_number_is_a_value_failure_and_a_missing_answer_fails_everything():
    r = ss.score(Q, REF, "Citigroup's net income was $11,000 million in 2024 and $9,228 million in 2023.")
    assert r["failures"] == ["value"] and r["correct_claims"] == 1
    assert not ss.score(Q, REF, "")["structured_correct"]


def test_decimal_commas_and_points_are_read_either_way_and_other_languages_work():
    de_q = "Wie hoch war die CET1-Kapitalquote von Citigroup im Jahr 2024?"
    de_ref = "Die CET1-Kapitalquote von Citigroup betrug im Jahr 2024 13,6 %."
    assert ss.score(de_q, de_ref, "Citigroup meldete für 2024 eine CET1-Kapitalquote von 13,6 %.")["structured_correct"]
    assert ss.score(de_q, de_ref, "Die CET1-Kapitalquote von Citigroup lag 2024 bei 13.6%.")["structured_correct"], "a point for a comma"
    it_q = "Qual è l'importo del riacquisto di azioni di Citigroup nel 2024?"
    it_ref = "Citigroup ha riacquistato azioni per 2,4 miliardi di dollari nel 2024."
    assert ss.score(it_q, it_ref, "Nel 2024 Citigroup ha riacquistato azioni per $2.400 milioni.")["structured_correct"]
    assert not ss.score(it_q, it_ref, "Nel 2023 Citigroup ha riacquistato azioni per 2,4 miliardi di dollari.")["structured_correct"]


def test_a_reference_without_a_figure_is_not_scored_and_years_are_not_figures():
    assert ss.score("Did the firm merge segments?", "Yes, the firm merged two segments in 2024.", "Yes.") == {"scored": False}
    assert [f["token"] for f in ss.figures_of("In 2024 the ratio was 15.7%.")] == ["15.7"]


def test_a_period_stated_only_once_in_the_answer_covers_its_figures():
    r = ss.score("What were net income and revenue in 2024?", "In 2024 net income was $5,000 million and revenue was $9,000 million.", "In 2024, net income was $5,000 million and revenue $9,000 million.")
    assert r["structured_correct"], r["claims"]


def test_the_day_of_a_date_is_not_a_figure_in_any_of_the_three_languages():
    for text in ("KPMG gave consent on 21. Februar 2025.", "KPMG ha dato il consenso il 21 febbraio 2025.", "KPMG gave consent on February 21, 2025.", "As of 31 dicembre 2024."):
        assert ss.figures_of(text) == [], text


def test_an_entity_is_a_failure_only_when_the_answer_names_another_institution():
    q = "Welche Transformationskosten hatte Citigroup im Jahr 2024?"
    ref = "Citigroups Transformationskosten im Jahr 2024 betrugen ungefähr 2,9 Milliarden US-Dollar."
    assert ss.score(q, ref, "Im Jahr 2024 beliefen sich Citigroups Kosten auf 2,9 Milliarden US-Dollar.")["structured_correct"], "a genitive still names the entity"
    assert ss.score(q, ref, "Die Transformationskosten betrugen 2024 2,9 Milliarden US-Dollar.")["structured_correct"], "omitting the name is not a contradiction"
    assert ss.score(q, ref, "JPMorgan hatte 2024 Transformationskosten von 2,9 Milliarden US-Dollar.")["failures"] == ["entity"]


def test_the_metric_is_compared_across_languages_through_the_glossary():
    q = "Qual è il rapporto CET1 di Citigroup nel 2024?"
    ref = "Il rapporto CET1 di Citigroup nel 2024 era del 13,6%."
    assert ss.score(q, ref, "Citigroup's CET1 ratio in 2024 was 13.6%.")["structured_correct"], "an English answer to an Italian question"
    assert ss.score(q, ref, "Citigroup's dividend payout in 2024 was 13.6%.")["failures"] == ["metric"]


def test_claim_share_reports_partial_answers_next_to_the_strict_verdict():
    r = ss.score("What were revenues and expenses in 2024?", "Revenues were $9,000 million and expenses were $7,000 million in 2024.", "Revenues were $9,000 million in 2024.")
    assert not r["structured_correct"] and r["claim_share"] == 0.5
