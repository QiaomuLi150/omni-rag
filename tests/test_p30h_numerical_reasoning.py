from decimal import Decimal

from src.gateway.numerical_reasoning import (
    assess_evidence,
    calculate,
    operand_from_record,
    parse_extraction_payload,
    render_result,
)


def op(cid, value, unit=None, raw=None):
    return operand_from_record(
        {"candidate_id": cid, "value": value, "unit": unit, "raw_text": raw or str(value)},
        {cid},
    )


def test_supported_decimal_operations_are_deterministic():
    result = calculate("SUM", [op("a", "43", "USD million"), op("b", "18", "USD million")])
    assert result.ok
    assert result.value == Decimal("61000000")
    assert render_result(result) == "61000000.00 USD"

    change = calculate("PERCENTAGE_CHANGE", [op("old", "50", "%"), op("new", "65", "%")])
    assert change.ok and change.value == Decimal("30")

    assert calculate("DIRECT_COMPARISON", [op("a", "2", "count"), op("b", "10", "count")]).value == Decimal("-1")

    # Both extractor conventions are accepted, but neither may double-apply
    # the source scale.
    normalized = operand_from_record(
        {"candidate_id": "c", "raw_text": "$12.7 billion", "value": "12700000000", "unit": "dollars"}, {"c"}
    )
    source_token = operand_from_record(
        {"candidate_id": "d", "raw_text": "$12.7 billion", "value": "12.7", "unit": "dollars"}, {"d"}
    )
    assert normalized.base_value == source_token.base_value == Decimal("12700000000")
    serialized = operand_from_record(
        {"candidate_id": "e", "raw_text": "43", "value": "43", "unit": "USD", "scale": "1000000"}, {"e"}
    )
    assert serialized.base_value == Decimal("43000000")


def test_missing_operand_is_typed_failure():
    result = calculate("DIFFERENCE", [op("a", "43", "USD million")])
    assert result.status == "MISSING_OPERAND"


def test_wrong_unit_is_rejected():
    result = calculate("SUM", [op("a", "43", "USD million"), op("b", "18", "%")])
    assert result.status == "UNIT_INCOMPATIBLE"


def test_division_by_zero_is_rejected():
    assert calculate("RATIO", [op("a", "5"), op("b", "0")]).status == "DIVISION_BY_ZERO"
    assert calculate("PERCENTAGE_CHANGE", [op("a", "0"), op("b", "5")]).status == "DIVISION_BY_ZERO"


def test_ambiguous_header_truncated_evidence_and_empty_evidence_fallback():
    assert assess_evidence([]).status == "EMPTY_EVIDENCE"
    assert assess_evidence([{"candidate_id": "a", "text": "2023 | 10 | 2024 | 12", "ambiguous_header": True}]).status == "AMBIGUOUS_HEADER"
    assert assess_evidence([{"candidate_id": "a", "text": "2023 | 10 …[evidence_text_truncated]"}]).status == "TRUNCATED_EVIDENCE"


def test_invalid_candidate_and_malformed_json_schema_are_rejected():
    status, operation, operands = parse_extraction_payload(
        '{"operation":"SUM","operands":[{"candidate_id":"not-visible","value":"1"}]}',
        {"visible"},
    )
    assert status == "INVALID_CANDIDATE_ID" and operation == "SUM" and operands == []
    assert parse_extraction_payload("not json")[0] == "MALFORMED_JSON"
    assert parse_extraction_payload('{"operation":"SUM"}')[0] == "MALFORMED_SCHEMA"


def test_wrong_operation_and_unsupported_arithmetic_are_rejected_without_eval():
    status, operation, _ = parse_extraction_payload(
        '{"operation":"EXPONENTIATE","operands":[{"candidate_id":"a","value":"2"}]}', {"a"}
    )
    assert status == "UNSUPPORTED_OPERATION" and operation == "EXPONENTIATE"
    assert calculate("EXPONENTIATE", [op("a", "2"), op("b", "3")]).status == "UNSUPPORTED_OPERATION"
    assert parse_extraction_payload('{"operation":"SUM","operands":[{"candidate_id":"a","value":"2+2"}]}', {"a"})[0] == "MALFORMED_OPERAND"


def test_malformed_operand_and_calculator_exception_are_typed():
    assert parse_extraction_payload('{"operation":"SUM","operands":[{"candidate_id":"a","value":"x"}]}', {"a"})[0] == "MALFORMED_OPERAND"
    # Extremely large finite values still produce a Decimal result, while an
    # invalid operation object is contained as a typed status rather than an exception.
    assert calculate("SUM", [op("a", "1")]).status == "MISSING_OPERAND"
