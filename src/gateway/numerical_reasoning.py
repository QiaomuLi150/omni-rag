"""Bounded, provenance-aware numerical reasoning primitives.

This module is intentionally independent from the production controller.  It
provides the P30H experiment with a small, auditable operation set and never
evaluates model-produced code or expressions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import re
from typing import Any, Iterable


SUPPORTED_OPERATIONS = {
    "SUM",
    "DIFFERENCE",
    "RATIO",
    "PERCENTAGE_CHANGE",
    "AVERAGE",
    "MAX",
    "MIN",
    "DIRECT_COMPARISON",
}

_NUMBER_RE = re.compile(r"[-+]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%|\s*[kKmMbB](?:illion)?|\s*(?:thousand|million|billion))?")
_SCALE_WORDS = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "m": Decimal("1000000"),
    "million": Decimal("1000000"),
    "b": Decimal("1000000000"),
    "billion": Decimal("1000000000"),
}


@dataclass(frozen=True)
class Operand:
    candidate_id: str
    raw_text: str
    value: Decimal
    unit: str | None = None
    label: str | None = None
    period: str | None = None
    scale: Decimal = Decimal("1")
    unit_family: str | None = None

    @property
    def base_value(self) -> Decimal:
        return self.value * self.scale


@dataclass(frozen=True)
class CalculationResult:
    status: str
    operation: str
    value: Decimal | None = None
    output_unit: str | None = None
    operand_ids: tuple[str, ...] = ()
    message: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "CALCULATED"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "operation": self.operation,
            "value": str(self.value) if self.value is not None else None,
            "output_unit": self.output_unit,
            "operand_ids": list(self.operand_ids),
            "message": self.message,
            "trace": self.trace,
        }


@dataclass(frozen=True)
class EvidenceAssessment:
    status: str
    usable_candidate_ids: tuple[str, ...] = ()
    message: str | None = None


def assess_evidence(evidence: list[dict[str, Any]] | None) -> EvidenceAssessment:
    """Apply conservative evidence checks before an extractor is invoked."""
    if not evidence:
        return EvidenceAssessment("EMPTY_EVIDENCE", message="no evidence blocks were supplied")
    usable: list[str] = []
    for item in evidence:
        if not isinstance(item, dict):
            return EvidenceAssessment("MALFORMED_EVIDENCE", message="evidence block is not an object")
        text = str(item.get("text") or "")
        if not text.strip():
            return EvidenceAssessment("EMPTY_EVIDENCE", message="an evidence block has no text")
        if item.get("truncated") or item.get("evidence_text_truncated") or "[evidence_text_truncated]" in text:
            return EvidenceAssessment("TRUNCATED_EVIDENCE", message="numeric context is visibly truncated")
        if item.get("ambiguous_header"):
            return EvidenceAssessment("AMBIGUOUS_HEADER", message="source header does not identify a unique row/column")
        candidate_id = str(item.get("candidate_id") or item.get("evidence_id") or "").strip()
        if not candidate_id:
            return EvidenceAssessment("INVALID_CANDIDATE_ID", message="evidence block has no canonical candidate ID")
        usable.append(candidate_id)
    return EvidenceAssessment("EVIDENCE_READY", tuple(usable))


def _scale_factor(text: str) -> Decimal:
    for word, factor in _SCALE_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text.lower()):
            return factor
    return Decimal("1")


def _normalise_unit(unit: Any, raw_text: str = "", include_raw_scale: bool = True) -> tuple[str | None, Decimal, str | None]:
    text = f"{unit or ''} {raw_text}".lower()
    if "%" in text or "percent" in text:
        return "%", Decimal("1"), "PERCENT"
    if "basis point" in text or re.search(r"\bbps\b", text):
        return "bps", Decimal("1"), "BPS"
    currency = bool(re.search(r"(?:\$|usd|dollar|dollars)", text))
    unit_text = str(unit or "").lower()
    scale = _scale_factor(unit_text)
    if scale == 1 and include_raw_scale:
        scale = _scale_factor(raw_text)
    if currency:
        return "USD", scale, "CURRENCY"
    if scale != 1:
        return "COUNT", scale, "COUNT"
    if unit:
        cleaned = str(unit).strip().lower()
        if cleaned in {"count", "number", "items", "subsidiaries", "people"}:
            return "COUNT", Decimal("1"), "COUNT"
        return cleaned, Decimal("1"), cleaned
    return None, Decimal("1"), None


def parse_decimal(raw: Any) -> Decimal:
    """Parse one finite decimal token; reject expressions and booleans."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError("value must be a finite decimal")
    text = str(raw).strip()
    if not text or any(token in text for token in ("+", "*", "/", "(", ")", "**")) and not re.fullmatch(r"[-+]?\s*\d+(?:\.\d+)?", text):
        raise ValueError("value is not a decimal token")
    text = text.replace(",", "")
    match = re.search(r"[-+]?\s*(?:\d+|\d*\.\d+)(?:\.\d+)?", text)
    if not match:
        raise ValueError("value is not a decimal token")
    try:
        value = Decimal(match.group(0).replace(" ", ""))
    except InvalidOperation as exc:
        raise ValueError("value is not a decimal token") from exc
    if not value.is_finite():
        raise ValueError("value must be finite")
    return value


def operand_from_record(record: dict[str, Any], allowed_candidate_ids: Iterable[str] | None = None) -> Operand:
    if not isinstance(record, dict):
        raise ValueError("operand must be an object")
    candidate_id = str(record.get("candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError("INVALID_CANDIDATE_ID")
    if allowed_candidate_ids is not None and candidate_id not in set(allowed_candidate_ids):
        raise ValueError("INVALID_CANDIDATE_ID")
    raw_text = str(record.get("raw_text") or record.get("value") or "").strip()
    if not raw_text:
        raise ValueError("MALFORMED_OPERAND")
    value = parse_decimal(record.get("value", raw_text))
    raw_numeric = parse_decimal(raw_text)
    unit_text = str(record.get("unit") or "")
    unit_scale = _scale_factor(unit_text)
    raw_scale = _scale_factor(raw_text)
    # Model extractors may return either the source token (12.7) or an
    # already-normalized value (12700000000) for "$12.7 billion".  Apply the
    # source scale only in the former case; never multiply a normalized value
    # twice.  A 1000x boundary keeps this conservative for ordinary decimals.
    raw_scale_applies = raw_scale != 1 and unit_scale == 1 and abs(value) <= abs(raw_numeric) * Decimal("1000")
    unit, scale, family = _normalise_unit(record.get("unit"), raw_text, include_raw_scale=raw_scale_applies)
    if scale == 1 and record.get("scale") is not None:
        try:
            explicit_scale = parse_decimal(record.get("scale"))
            if explicit_scale.is_finite() and explicit_scale > 0:
                scale = explicit_scale
        except ValueError:
            raise ValueError("MALFORMED_OPERAND")
    return Operand(
        candidate_id=candidate_id,
        raw_text=raw_text,
        value=value,
        unit=unit,
        label=str(record.get("label")) if record.get("label") is not None else None,
        period=str(record.get("period")) if record.get("period") is not None else None,
        scale=scale,
        unit_family=family,
    )


def parse_extraction_payload(payload: str | bytes | dict[str, Any], allowed_candidate_ids: Iterable[str] | None = None) -> tuple[str, str | None, list[Operand]]:
    """Validate a model extraction payload without trusting arbitrary fields."""
    if isinstance(payload, (str, bytes)):
        try:
            value = json.loads(payload)
        except (TypeError, ValueError):
            return "MALFORMED_JSON", None, []
    else:
        value = payload
    if not isinstance(value, dict):
        return "MALFORMED_SCHEMA", None, []
    operation = str(value.get("operation") or "").strip().upper()
    if operation not in SUPPORTED_OPERATIONS:
        return "UNSUPPORTED_OPERATION", operation or None, []
    records = value.get("operands")
    if not isinstance(records, list):
        return "MALFORMED_SCHEMA", operation, []
    operands: list[Operand] = []
    try:
        for record in records:
            operands.append(operand_from_record(record, allowed_candidate_ids))
    except ValueError as exc:
        code = str(exc)
        return code if code in {"INVALID_CANDIDATE_ID", "MALFORMED_OPERAND"} else "MALFORMED_OPERAND", operation, []
    return "PARSED", operation, operands


def _arity_error(operation: str, operands: list[Operand]) -> CalculationResult | None:
    counts = {"SUM": (2, None), "DIFFERENCE": (2, 2), "RATIO": (2, 2), "PERCENTAGE_CHANGE": (2, 2),
              "AVERAGE": (1, None), "MAX": (1, None), "MIN": (1, None), "DIRECT_COMPARISON": (2, 2)}
    minimum, maximum = counts[operation]
    if len(operands) < minimum or (maximum is not None and len(operands) != maximum):
        return CalculationResult("MISSING_OPERAND", operation, operand_ids=tuple(o.candidate_id for o in operands), message=f"expected {minimum} operands")
    return None


def _validate_units(operation: str, operands: list[Operand]) -> str | None:
    families = {o.unit_family for o in operands if o.unit_family is not None}
    if operation in {"SUM", "DIFFERENCE", "AVERAGE", "MAX", "MIN", "DIRECT_COMPARISON"}:
        if len(families) > 1 or (families and any(o.unit_family is None for o in operands)):
            return "UNIT_INCOMPATIBLE"
    if operation in {"RATIO", "PERCENTAGE_CHANGE"} and len(families) > 1:
        return "UNIT_INCOMPATIBLE"
    return None


def calculate(operation: str, operands: list[Operand]) -> CalculationResult:
    operation = str(operation or "").strip().upper()
    ids = tuple(o.candidate_id for o in operands)
    if operation not in SUPPORTED_OPERATIONS:
        return CalculationResult("UNSUPPORTED_OPERATION", operation, operand_ids=ids)
    arity = _arity_error(operation, operands)
    if arity:
        return arity
    unit_error = _validate_units(operation, operands)
    if unit_error:
        return CalculationResult(unit_error, operation, operand_ids=ids, message="source units are not compatible")
    values = [o.base_value for o in operands]
    try:
        if operation == "SUM":
            result, output = sum(values, Decimal("0")), operands[0].unit
        elif operation == "DIFFERENCE":
            result, output = values[0] - values[1], operands[0].unit
        elif operation == "RATIO":
            if values[1] == 0:
                return CalculationResult("DIVISION_BY_ZERO", operation, operand_ids=ids)
            result, output = values[0] / values[1], "ratio"
        elif operation == "PERCENTAGE_CHANGE":
            if values[0] == 0:
                return CalculationResult("DIVISION_BY_ZERO", operation, operand_ids=ids)
            result, output = ((values[1] - values[0]) / abs(values[0])) * Decimal("100"), "%"
        elif operation == "AVERAGE":
            result, output = sum(values, Decimal("0")) / Decimal(len(values)), operands[0].unit
        elif operation == "MAX":
            result, output = max(values), operands[0].unit
        elif operation == "MIN":
            result, output = min(values), operands[0].unit
        else:
            result = Decimal("-1") if values[0] < values[1] else Decimal("1") if values[0] > values[1] else Decimal("0")
            output = "comparison"
    except (ArithmeticError, InvalidOperation) as exc:
        return CalculationResult("CALCULATION_ERROR", operation, operand_ids=ids, message=str(exc))
    return CalculationResult(
        "CALCULATED", operation, result, output, ids,
        trace={"base_values": [str(v) for v in values], "formula": operation},
    )


def render_result(result: CalculationResult, places: int = 2) -> str:
    if not result.ok or result.value is None:
        return result.status
    quant = Decimal("1") if result.output_unit in {"ratio", "comparison"} else Decimal("1").scaleb(-places)
    value = result.value.quantize(quant, rounding=ROUND_HALF_UP)
    suffix = "" if result.output_unit in {None, "comparison"} else f" {result.output_unit}"
    return f"{value}{suffix}"
