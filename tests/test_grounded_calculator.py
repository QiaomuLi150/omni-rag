"""
tests/test_grounded_calculator.py
Unit tests for GroundedCalculator and NegativeAssertionVerifier in Milestone P19.
"""

import pytest
from src.agent.grounded_calculator import (
    GroundedCalculator,
    NegativeAssertionVerifier,
    CalculatorOperation,
    GroundedOperand,
    EvidenceSupportState,
)


def test_calculator_add():
    op1 = GroundedOperand(value=10500.0, raw_text="$10,500", source_evidence_id="ev_1", unit="$")
    op2 = GroundedOperand(value=4200.0, raw_text="$4,200", source_evidence_id="ev_2", unit="$")
    trace = GroundedCalculator.execute(CalculatorOperation.ADD, [op1, op2])
    assert trace.result == 14700.0
    assert trace.formatted_result == "$14,700"
    assert trace.all_evidence_ids == ["ev_1", "ev_2"]


def test_calculator_subtract():
    op1 = GroundedOperand(value=17801.0, raw_text="17,801", source_evidence_id="ev_A")
    op2 = GroundedOperand(value=15220.0, raw_text="15,220", source_evidence_id="ev_B")
    trace = GroundedCalculator.execute(CalculatorOperation.SUBTRACT, [op1, op2])
    assert trace.result == 2581.0
    assert trace.formatted_result == "2,581"
    assert "ev_A" in trace.all_evidence_ids and "ev_B" in trace.all_evidence_ids


def test_calculator_percent_change():
    op1 = GroundedOperand(value=50.0, raw_text="50", source_evidence_id="ev_old", period="2023")
    op2 = GroundedOperand(value=65.0, raw_text="65", source_evidence_id="ev_new", period="2024")
    trace = GroundedCalculator.execute(CalculatorOperation.PERCENT_CHANGE, [op1, op2])
    assert abs(trace.result - 30.0) < 1e-6
    assert trace.formatted_result == "30.00%"


def test_calculator_ratio_and_division():
    op1 = GroundedOperand(value=29.7, raw_text="29.7", source_evidence_id="ev_num", unit="trillion")
    op2 = GroundedOperand(value=47.7, raw_text="47.7", source_evidence_id="ev_den", unit="trillion")
    trace = GroundedCalculator.execute(CalculatorOperation.RATIO, [op1, op2])
    assert abs(trace.result - (29.7 / 47.7)) < 1e-4
    assert trace.output_unit == "ratio"


def test_calculator_min_max():
    op1 = GroundedOperand(value=12.5, raw_text="12.5%", source_evidence_id="ev_1", unit="%")
    op2 = GroundedOperand(value=15.8, raw_text="15.8%", source_evidence_id="ev_2", unit="%")
    op3 = GroundedOperand(value=9.4, raw_text="9.4%", source_evidence_id="ev_3", unit="%")
    
    trace_min = GroundedCalculator.execute(CalculatorOperation.MIN, [op1, op2, op3])
    assert trace_min.result == 9.4
    assert trace_min.formatted_result == "9.40%"
    
    trace_max = GroundedCalculator.execute(CalculatorOperation.MAX, [op1, op2, op3])
    assert trace_max.result == 15.8
    assert trace_max.formatted_result == "15.80%"


def test_calculator_provenance_enforcement():
    op_bad = GroundedOperand(value=100.0, raw_text="100", source_evidence_id="")
    with pytest.raises(ValueError, match="lacks required evidence provenance"):
        GroundedCalculator.execute(CalculatorOperation.ADD, [op_bad])


def test_negative_assertion_verifier():
    text_explicit_neg = "Trust XIV HITS do not have a stated maturity date and are perpetual unless redeemed."
    res = NegativeAssertionVerifier.check_negative_assertion(text_explicit_neg, "Does Trust XIV HITS have a fixed maturity date?")
    assert res is not None
    assert res["explicit_support"] is True
    assert "do not have a stated maturity" in res["matched_phrase"]

    text_no_mention = "The company reported strong earnings across all corporate divisions in the fourth quarter."
    res2 = NegativeAssertionVerifier.check_negative_assertion(text_no_mention, "Did the company repurchase any shares?")
    assert res2 is None  # Absence of evidence is NOT evidence of absence
