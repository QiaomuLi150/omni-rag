"""Deterministic number / row / period scoring against oracle cells."""

import pytest

from bench import answer_score as sc
from bench import table_render as tr

TABLE = """| Year ended December 31, (in millions) | Year ended December 31, (in millions) | 2024 | 2023 | 2022 |
|  | Interest rate | 3,631 | 5,607 | 3,010 |
|  | Credit | 1,545 | 1,434 | 1,412 |
|  | Equity | 13,476 | 10,229 | 8,068 |"""
GRID = tr.render_page(TABLE)["grid"]
CELL = {"row": "Credit", "column": "2023", "printed": "1,434", "value": 1434.0, "unit": "USD millions"}


def test_exact_match_in_prose_and_in_another_scale():
    assert sc.match_value("Credit trading revenue was $1,434 million in 2023 [vidore_5].", 1434.0) == {"matched": True, "kind": "exact", "token": "1,434"}
    scaled = sc.match_value("About 1.434 billion dollars.", 1434.0)
    assert scaled["matched"] and scaled["token"] == "1.434"
    assert not sc.match_value("It was 1,543 million.", 1434.0)["matched"]


def test_citation_tokens_are_not_figures():
    assert sc.answer_figures("See [vidore_1434] for details.") == []


def test_rounding_to_the_answers_precision():
    assert sc.match_value("15.7 percent", 15.66)["matched"] and not sc.match_value("15.9 percent", 15.66)["matched"]


def test_wrong_period_wrong_row_and_missing_figure_are_told_apart():
    assert sc.classify_miss("Credit was 1,545 in 2024.", CELL, GRID) == "wrong-period"
    assert sc.classify_miss("The 2023 figure was 10,229.", CELL, GRID) == "wrong-row"
    assert sc.classify_miss("It was 4,321.", CELL, GRID) == "not-in-table"
    assert sc.classify_miss("I could not find it.", CELL, GRID) == "no-figure"
    assert sc.classify_miss("Credit was 1,545 in 2024.", {**CELL, "value": 9.0}, GRID) == "oracle-cell-not-in-table"


def test_score_answer_reports_every_cell_and_its_miss():
    ok = sc.score_answer("In 2023 credit revenue was 1,434 million.", [CELL], GRID)
    assert ok["scored"] and ok["numbers_correct"] and ok["numbers_exact"]
    assert ok["cells"][0]["row_named"] is True and ok["cells"][0]["period_named"] is True and "miss" not in ok["cells"][0]
    bad = sc.score_answer("Credit was 1,545.", [CELL], GRID)
    assert not bad["numbers_correct"] and bad["cells"][0]["miss"] == "wrong-period" and bad["cells"][0]["period_named"] is False


def test_no_oracle_cells_means_not_scored():
    assert sc.score_answer("anything", [{"scale": "in millions"}], GRID) == {"scored": False}
    assert sc.score_answer("anything", [], None) == {"scored": False}


# -- fidelity of the rebuilt table itself -------------------------------------------------

RENDERED = [
    {"row": "Net income", "column": "2024", "period": "2024", "printed": "14,300", "unit": "in millions"},
    {"row": "Net income", "column": "2023", "period": "2023", "printed": "12,100", "unit": "in millions"},
    {"row": "Return on equity", "column": "2024", "period": "2024", "printed": "15.7 %", "unit": "%"},
    {"row": "Revenues", "column": "2023", "period": "2023", "printed": "12,100", "unit": "in millions"},
]


def test_fidelity_calls_a_figure_under_its_row_and_period_aligned():
    out = sc.render_fidelity([{"row": "Net income", "column": "2024", "value": 14300.0}], RENDERED)
    assert out["aligned"] == 1 and out["misaligned"] == 0 and out["absent"] == 0


def test_fidelity_catches_the_right_figure_under_the_wrong_period_or_row():
    wrong_period = sc.render_fidelity([{"row": "Net income", "column": "2023", "value": 14300.0}], RENDERED)
    assert wrong_period["misaligned"] == 1 and wrong_period["cells"][0]["detail"]["period_found"] is False
    # 12,100 appears twice; only one of them is under the oracle's row
    ok = sc.render_fidelity([{"row": "Revenues", "column": "2023", "value": 12100.0}], RENDERED)
    assert ok["aligned"] == 1 and ok["cells"][0]["detail"]["candidates"] == 2
    wrong_row = sc.render_fidelity([{"row": "Operating expenses", "column": "2023", "value": 12100.0}], RENDERED)
    assert wrong_row["misaligned"] == 1 and wrong_row["cells"][0]["detail"]["row_found"] is False


def test_fidelity_reports_absent_figures_and_checks_percent_units():
    assert sc.render_fidelity([{"row": "Net income", "column": "2024", "value": 99.0}], RENDERED)["absent"] == 1
    pct = sc.render_fidelity([{"row": "Return on equity", "column": "2024", "value": 15.7, "printed": "15.7%"}], RENDERED)
    assert pct["aligned"] == 1 and pct["cells"][0]["detail"]["percent_unit"] is True
    assert sc.render_fidelity([{"scale": "in millions"}], RENDERED)["cells"] == [], "scale entries are not cells"


def test_reference_figures_checks_the_numbers_of_the_reference_without_a_judge():
    ref = "Total revenue was $81,139 million in 2024, up from $78,462 million in 2023 (a 3.4% increase)."
    full = sc.reference_figures("Revenue rose to 81.139 billion from 78,462 million, a 3.4% increase.", ref)
    assert full["scored"] and full["figures"] == 3 and full["all_stated"], "years are not figures; another scale still counts"
    part = sc.reference_figures("Revenue was $81,139 million.", ref)
    assert part["stated"] == 1 and part["share"] == pytest.approx(1 / 3, abs=1e-3) and not part["all_stated"]
    assert sc.reference_figures("anything", "The firm merged two segments.") == {"scored": False}
