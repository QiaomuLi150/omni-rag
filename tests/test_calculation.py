"""Calculations the reasoner writes as <calc>…</calc> are computed, not guessed."""

import pytest

from src.gateway.calculation import (
    CalculationError,
    apply_calculations,
    evaluate_expression,
    format_number,
)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("(9329 - 7418) / 7418 * 100", 25.7617),
        ("1733 / 2655 * 100", 65.2731),
        ("(107.2 + 179.1) / 2", 143.15),
        ("5,323,256 + 3,935,006", 9258262.0),
        ("(-974) - (-3,322)", 2348.0),
        ("$1,308 − $1,743", -435.0),
        ("36.8 / (36.8 + 143.1) × 100", 20.4558),
        ("(75305 - 81444) / 81444 * 100%", -7.5377),
        ("83.7 * 7.81% / 2", 3.2685),
        ("avg(107.2, 179.1)", 143.15),
        ("sum([1, 2, 3.5])", 6.5),
        ("max(2.50, 1.25) - min(2.50, 1.25)", 1.25),
        ("abs(180 - 192) / 192", 0.0625),
        ("2 ^ 10", 1024.0),
        ("007 + 1", 8.0),
        ("1.05 * 100", 105.0),
    ],
)
def test_arithmetic_is_computed(expression, expected):
    assert evaluate_expression(expression) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "(1).__class__",
        "[x for x in range(10)]",
        "lambda: 1",
        "revenue / costs",
        "1 if 2 else 3",
        "'a' * 3",
        "1 / 0",
        "9 ** 9 ** 9",
        "10 ** 400",
        "pow(2, 3)",
        "1 +",
        "(" * 300 + "1" + ")" * 300,
        "1 + " * 500 + "1",
        "1, 2",
        "True + 1",
        "1 << 80",
    ],
)
def test_anything_else_is_refused(expression):
    with pytest.raises(CalculationError):
        evaluate_expression(expression)


@pytest.mark.parametrize(
    "value, text",
    [
        (25.7617, "25.76"),
        (-7.5377, "-7.54"),
        (9258262.0, "9258262"),
        (143.15, "143.15"),
        (2.25, "2.25"),
        (0.2046, "0.2046"),
        (0.004512345, "0.004512"),
        (-0.0625, "-0.0625"),
        (100.0, "100"),
        (0.0, "0"),
        (-0.0000001, "-0.0000001"),
        (1234.5, "1234.5"),
    ],
)
def test_numbers_are_written_plainly(value, text, monkeypatch):
    monkeypatch.delenv("MMR_CALC_DIGIT_GROUPING", raising=False)
    assert format_number(value) == text


def test_digit_grouping_is_a_setting(monkeypatch):
    monkeypatch.setenv("MMR_CALC_DIGIT_GROUPING", "1")
    assert format_number(9258262.0) == "9,258,262"
    assert format_number(1234.5) == "1,234.5"
    assert format_number(0.2046) == "0.2046"
    assert format_number(9258262.0, grouping=False) == "9258262"


@pytest.mark.parametrize("quoted", ["2018", "3,077", "$49", "12.5%", "-435", "0"])
def test_a_quoted_figure_is_kept_as_written(quoted):
    outcome = apply_calculations(f"The value is <calc>{quoted}</calc> [d1].")
    assert outcome.answer == f"The value is {quoted} [d1]."
    assert not outcome.requested


def test_tag_is_replaced_by_the_value():
    outcome = apply_calculations(
        "The balance grew by <calc>(9329 - 7418) / 7418 * 100</calc>% between 2019 and 2020 [request_context_ab12]."
    )
    assert outcome.answer == "The balance grew by 25.76% between 2019 and 2020 [request_context_ab12]."
    assert outcome.requested and not outcome.failures
    assert outcome.calculations == [
        {"expression": "(9329 - 7418) / 7418 * 100", "value": pytest.approx(25.7617, abs=1e-3), "text": "25.76"}
    ]


def test_several_tags_and_mixed_case():
    outcome = apply_calculations("Total <CALC>1 + 2</CALC>, average <calc>\n (1 + 2) / 2 \n</calc> [d1].")
    assert outcome.answer == "Total 3, average 1.5 [d1]."
    assert [c["text"] for c in outcome.calculations] == ["3", "1.5"]


def test_a_failed_calculation_keeps_the_expression_and_is_reported():
    outcome = apply_calculations("The ratio is <calc>revenue / 2</calc> [d1].")
    assert outcome.answer == "The ratio is revenue / 2 [d1]."
    assert outcome.failures == [{"expression": "revenue / 2", "error": "only arithmetic is allowed"}]
    assert outcome.requested and not outcome.calculations


def test_stray_tags_never_reach_the_answer():
    assert apply_calculations("It is 5 </calc> [d1].").answer == "It is 5  [d1]."
    assert apply_calculations("It is <calc>2 + 3 [d1].").answer == "It is 2 + 3 [d1]."


def test_an_answer_without_tags_is_untouched():
    text = "Revenue was $1,200 million in 2019 [d1]."
    outcome = apply_calculations(text)
    assert outcome.answer == text and not outcome.requested
