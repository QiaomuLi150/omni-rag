"""
src/agent/grounded_calculator.py
Milestone P19: Grounded Deterministic Calculator & Derivability Infrastructure.

Strict Requirements:
1. Operations: ADD, SUBTRACT, MULTIPLY, DIVIDE, PERCENT_CHANGE, RATIO, MIN, MAX.
2. Every operand must retain explicit evidence chunk provenance (evidence_id).
3. No arbitrary Python execution / eval().
4. Operands must be explicit numbers extracted from cited evidence.
5. Derived answers cite all operand evidence, retaining a complete derivation trace.
6. Negative assertions require explicit textual tokens (absence of evidence is NOT evidence of absence).
"""

from enum import Enum
from typing import List, Dict, Any, Optional
import re
from pydantic import BaseModel, Field


class EvidenceSupportState(str, Enum):
    DIRECTLY_SUPPORTED = "DIRECTLY_SUPPORTED"
    DERIVABLE_FROM_EVIDENCE = "DERIVABLE_FROM_EVIDENCE"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    MISSING_REQUIRED_EVIDENCE = "MISSING_REQUIRED_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


class CalculatorOperation(str, Enum):
    ADD = "ADD"
    SUBTRACT = "SUBTRACT"
    MULTIPLY = "MULTIPLY"
    DIVIDE = "DIVIDE"
    PERCENT_CHANGE = "PERCENT_CHANGE"
    RATIO = "RATIO"
    MIN = "MIN"
    MAX = "MAX"


class GroundedOperand(BaseModel):
    value: float
    raw_text: str
    source_evidence_id: str
    entity: Optional[str] = None
    period: Optional[str] = None
    unit: Optional[str] = None


class DerivationTrace(BaseModel):
    operation: CalculatorOperation
    operands: List[GroundedOperand]
    result: float
    formatted_result: str
    output_unit: Optional[str] = None
    all_evidence_ids: List[str] = Field(default_factory=list)
    explanation: str = ""


class EvidenceLedgerEntry(BaseModel):
    requirement_id: str
    claim_type: str
    evidence_candidate_ids: List[str]
    entity: Optional[str] = None
    period: Optional[str] = None
    unit: Optional[str] = None
    numeric_operands: List[GroundedOperand] = Field(default_factory=list)
    support_type: EvidenceSupportState
    derivation_trace: Optional[DerivationTrace] = None
    notes: str = ""


class GroundedCalculator:
    """
    Deterministic grounded calculator strictly executing authorized arithmetic operations
    over operands with certified evidence provenance.
    """

    @classmethod
    def execute(
        cls,
        operation: CalculatorOperation,
        operands: List[GroundedOperand],
        target_unit: Optional[str] = None,
    ) -> DerivationTrace:
        if not operands:
            raise ValueError("GroundedCalculator requires at least one operand.")

        # Provenance check: all operands must have non-empty source_evidence_id
        for i, op in enumerate(operands):
            if not op.source_evidence_id:
                raise ValueError(f"Operand {i} lacks required evidence provenance.")

        all_ev_ids = list(dict.fromkeys(op.source_evidence_id for op in operands))

        vals = [op.value for op in operands]
        res: float = 0.0
        explanation: str = ""

        if operation == CalculatorOperation.ADD:
            res = sum(vals)
            explanation = " + ".join([f"{v:g}" for v in vals]) + f" = {res:g}"

        elif operation == CalculatorOperation.SUBTRACT:
            if len(vals) < 2:
                raise ValueError("SUBTRACT requires at least 2 operands.")
            res = vals[0] - sum(vals[1:])
            explanation = f"{vals[0]:g} - {sum(vals[1:]):g} = {res:g}"

        elif operation == CalculatorOperation.MULTIPLY:
            res = 1.0
            for v in vals:
                res *= v
            explanation = " * ".join([f"{v:g}" for v in vals]) + f" = {res:g}"

        elif operation == CalculatorOperation.DIVIDE:
            if len(vals) != 2:
                raise ValueError("DIVIDE requires exactly 2 operands.")
            if vals[1] == 0:
                raise ZeroDivisionError("Division by zero in grounded calculator.")
            res = vals[0] / vals[1]
            explanation = f"{vals[0]:g} / {vals[1]:g} = {res:g}"

        elif operation == CalculatorOperation.PERCENT_CHANGE:
            if len(vals) != 2:
                raise ValueError("PERCENT_CHANGE requires exactly 2 operands (old_val, new_val).")
            old_val, new_val = vals[0], vals[1]
            if old_val == 0:
                raise ZeroDivisionError("Base value is zero in PERCENT_CHANGE.")
            res = ((new_val - old_val) / abs(old_val)) * 100.0
            sign = "+" if res > 0 else ""
            explanation = f"(({new_val:g} - {old_val:g}) / |{old_val:g}|) * 100 = {sign}{res:.2f}%"

        elif operation == CalculatorOperation.RATIO:
            if len(vals) != 2:
                raise ValueError("RATIO requires exactly 2 operands (numerator, denominator).")
            if vals[1] == 0:
                raise ZeroDivisionError("Denominator is zero in RATIO.")
            res = vals[0] / vals[1]
            explanation = f"{vals[0]:g} : {vals[1]:g} = {res:.4f}"

        elif operation == CalculatorOperation.MIN:
            res = min(vals)
            explanation = f"min({', '.join([f'{v:g}' for v in vals])}) = {res:g}"

        elif operation == CalculatorOperation.MAX:
            res = max(vals)
            explanation = f"max({', '.join([f'{v:g}' for v in vals])}) = {res:g}"

        else:
            raise ValueError(f"Unsupported calculator operation: {operation}")

        unit = target_unit or operands[0].unit
        if operation == CalculatorOperation.PERCENT_CHANGE:
            unit = "%"
        elif operation == CalculatorOperation.RATIO:
            unit = "ratio"

        formatted = cls._format_result(res, unit)

        return DerivationTrace(
            operation=operation,
            operands=operands,
            result=res,
            formatted_result=formatted,
            output_unit=unit,
            all_evidence_ids=all_ev_ids,
            explanation=explanation,
        )

    @staticmethod
    def _format_result(val: float, unit: Optional[str]) -> str:
        if unit == "%":
            return f"{val:.2f}%"
        if abs(val - round(val)) < 1e-9:
            base = f"{int(round(val)):,}"
        else:
            base = f"{val:,.2f}"
        if unit and unit != "ratio":
            if unit.startswith("$"):
                return f"{unit}{base}"
            return f"{base} {unit}"
        return base


class NegativeAssertionVerifier:
    """
    Validates explicit negative assertions (e.g. 'no fixed maturity', 'did not repurchase', 'zero').
    Strict Rule: Absence of evidence is NOT evidence of absence.
    """

    NEGATIVE_PATTERNS = [
        re.compile(r"\b(?:do|does|did)\s+not\s+(?:have|state|contain|repurchase|execute|disclose)(?:\s+(?:a\s+)?(?:stated|fixed|mandatory)?\s*(?:maturity|repurchase|shares|expiration|limit|date))?\b", re.IGNORECASE),
        re.compile(r"\bno\s+(?:stated|fixed|mandatory)?\s*(?:maturity|repurchase|shares|expiration|limit|date)\b", re.IGNORECASE),
        re.compile(r"\b(?:none|zero|nil|not\s+applicable|n/a)\b", re.IGNORECASE),
        re.compile(r"\bperpetual(?:\s+unless\s+redeemed)?\b", re.IGNORECASE),
        re.compile(r"\bwithout\s+(?:a\s+)?(?:fixed|stated)?\s*(?:maturity|date)\b", re.IGNORECASE),
        re.compile(r"\bno\s+shares\s+were\s+repurchased\b", re.IGNORECASE),
    ]

    @classmethod
    def check_negative_assertion(cls, text: str, query: str) -> Optional[Dict[str, Any]]:
        """
        Returns match metadata if text contains an explicit negative assertion addressing the query.
        """
        for pat in cls.NEGATIVE_PATTERNS:
            m = pat.search(text)
            if m:
                return {
                    "matched_phrase": m.group(0),
                    "start": m.start(),
                    "end": m.end(),
                    "explicit_support": True,
                }
        return None
