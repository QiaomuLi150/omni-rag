"""Arithmetic the reasoner asks for instead of doing in its head.

Language models copy numbers out of a table reliably and then get the
arithmetic wrong.  The answer prompt therefore lets the reasoner write a
calculation as ``<calc>(9329 - 7418) / 7418 * 100</calc>``; the expression is
evaluated here and the tag is replaced by the result, so the number in the
answer is computed, not guessed.

Only plain arithmetic is accepted.  The expression is parsed, never executed:
numbers, ``+ - * / **``, parentheses and a few named functions.  Anything else
is reported as a failed calculation.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Tuple

CALC_TAG = re.compile(r"<calc>(.*?)</calc>", re.IGNORECASE | re.DOTALL)
_STRAY_TAG = re.compile(r"</?calc>", re.IGNORECASE)
MAX_EXPRESSION_CHARS = 400
MAX_NODES = 200

_BINARY: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _mean(*values: float) -> float:
    return sum(values) / len(values)


_FUNCTIONS: Dict[str, Callable[..., float]] = {
    "abs": lambda x: abs(x),
    "min": lambda *v: min(v),
    "max": lambda *v: max(v),
    "sum": lambda *v: sum(v),
    "avg": _mean,
    "average": _mean,
    "mean": _mean,
    "sqrt": lambda x: math.sqrt(x),
    "round": lambda x, digits=0: round(x, int(digits)),
}


class CalculationError(ValueError):
    """The expression is not plain arithmetic or has no finite value."""


def _normalise(expression: str) -> str:
    text = expression.strip()
    for old, new in (("×", "*"), ("·", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("—", "-"), ("^", "**")):
        text = text.replace(old, new)
    # "* 100%" is how people write "expressed as a percentage": it means * 100.
    text = re.sub(r"\*\s*100\s*%", "* 100", text)
    text = re.sub(r"[$£€¥]", "", text)
    # Thousands separators: 1,234,567 -> 1234567 (function arguments use ", " with a space).
    text = re.sub(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+)(?![\d,])", lambda m: m.group(1).replace(",", ""), text)
    # A percentage used as a number: 7% -> (7/100).
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    # Leading zeros (007) are not valid number syntax.
    text = re.sub(r"(?<![\d.])0+(?=\d)", "", text)
    return text


def _flatten(values: List[Any]) -> List[float]:
    flat: List[float] = []
    for value in values:
        if isinstance(value, list):
            flat.extend(_flatten(value))
        else:
            flat.append(value)
    return flat


def _evaluate(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError("only numbers are allowed")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 64 or abs(left) > 1e12:
                raise CalculationError("power is out of range")
            return float(left ** right)
        handler = _BINARY.get(type(node.op))
        if handler is None:
            raise CalculationError("operator is not allowed")
        return handler(left, right)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_evaluate(item) for item in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        function = _FUNCTIONS.get(node.func.id.lower())
        if function is None:
            raise CalculationError(f"function '{node.func.id}' is not allowed")
        arguments = [_evaluate(arg) for arg in node.args]
        if node.func.id.lower() != "round":
            arguments = _flatten(arguments)
        if not arguments:
            raise CalculationError("function needs at least one number")
        return function(*arguments)
    raise CalculationError("only arithmetic is allowed")


def evaluate_expression(expression: str) -> float:
    """Value of a plain arithmetic expression; raises CalculationError otherwise."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculationError("expression is too long")
    text = _normalise(expression)
    if not text:
        raise CalculationError("expression is empty")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise CalculationError(f"not an arithmetic expression: {exc.__class__.__name__}") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculationError("expression is too long")
    try:
        value = _evaluate(tree)
    except CalculationError:
        raise
    except (ZeroDivisionError, OverflowError, ValueError, TypeError, RecursionError) as exc:
        raise CalculationError(f"cannot be computed: {exc.__class__.__name__}") from exc
    if isinstance(value, list) or isinstance(value, complex) or not math.isfinite(value):
        raise CalculationError("no finite value")
    return float(value)


def format_number(value: float, grouping: Optional[bool] = None) -> str:
    """Write a computed value plainly: 25.76, 0.2046, 9258262.

    Digits are not grouped by default, so the figure reads the same in every
    locale and parses as a number; MMR_CALC_DIGIT_GROUPING=1 writes 9,258,262.
    """
    if value == 0:
        return "0"
    if grouping is None:
        grouping = os.environ.get("MMR_CALC_DIGIT_GROUPING", "0").strip().lower() in ("1", "true", "yes")
    magnitude = abs(value)
    if magnitude >= 1:
        text = f"{value:,.2f}" if grouping else f"{value:.2f}"
    else:
        # Keep four significant digits for small ratios such as 0.004512.
        decimals = min(10, 3 - int(math.floor(math.log10(magnitude))))
        text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


_PLAIN_NUMBER = re.compile(r"[-+]?[$£€¥]?\s*\d[\d,]*(?:\.\d+)?\s*%?")


@dataclass
class CalculationOutcome:
    answer: str
    calculations: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, str]] = field(default_factory=list)

    @property
    def requested(self) -> bool:
        return bool(self.calculations or self.failures)


def apply_calculations(answer: str) -> CalculationOutcome:
    """Replace every ``<calc>…</calc>`` in an answer with its computed value.

    An expression that cannot be computed is left in the text without its tags
    and listed under ``failures`` so the caller can decide what to do.
    """
    outcome = CalculationOutcome(answer=answer or "")
    if not answer or "calc>" not in answer.lower():
        return outcome

    def replace(match: "re.Match[str]") -> str:
        expression = " ".join(match.group(1).split())
        if _PLAIN_NUMBER.fullmatch(expression):
            # A figure quoted inside the tag is not a calculation: keep it as written.
            return expression
        try:
            value = evaluate_expression(expression)
        except CalculationError as exc:
            outcome.failures.append({"expression": expression, "error": str(exc)})
            return expression
        text = format_number(value)
        outcome.calculations.append({"expression": expression, "value": value, "text": text})
        return text

    replaced = CALC_TAG.sub(replace, answer)
    outcome.answer = _STRAY_TAG.sub("", replaced)
    return outcome


_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w.])"
)


def _decimal_tokens(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in _NUMBER_TOKEN.finditer(text or ""):
        token = match.group(0).replace(",", "").rstrip("%")
        try:
            values.add(Decimal(token))
        except InvalidOperation:
            continue
    return values


def _signed_numeric_literal(node: ast.AST) -> Optional[Decimal]:
    sign = Decimal(1)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if isinstance(node.op, ast.USub):
            sign = Decimal(-1)
        node = node.operand
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
        return None
    try:
        return sign * Decimal(str(node.value))
    except InvalidOperation:
        return None


def _simple_numeric_table(text: str) -> Optional[List[Tuple[str, Decimal]]]:
    """Read unambiguous row labels and values from a two-column pipe table.

    At least two data rows are supported. Each data row must have exactly one
    numeric cell and one nonnumeric label cell; wider or ambiguous tables are
    intentionally left to the existing safe-abstention path.
    """
    rows: List[List[str]] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if "|" not in stripped or stripped.startswith("Table (one row per line"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)

    if len(rows) < 3 or any(len(row) != 2 for row in rows):
        return None
    headers = [cell.casefold() for cell in rows[0]]
    if any(not cell for cell in headers) or len(set(headers)) != 2:
        return None

    numeric_column: Optional[int] = None
    records: List[Tuple[str, Decimal]] = []
    seen_labels = set()
    for row in rows[1:]:
        numeric_cells: List[Tuple[int, Decimal]] = []
        for column, cell in enumerate(row):
            matches = list(_NUMBER_TOKEN.finditer(cell))
            if not matches:
                continue
            if len(matches) != 1 or "%" in matches[0].group(0):
                return None
            try:
                value = Decimal(matches[0].group(0).replace(",", ""))
            except InvalidOperation:
                return None
            numeric_cells.append((column, value))

        if len(numeric_cells) != 1:
            return None
        column, value = numeric_cells[0]
        if numeric_column is None:
            numeric_column = column
        elif numeric_column != column:
            return None

        label = row[1 - column].strip()
        folded_label = " ".join(label.casefold().split())
        if not label or _NUMBER_TOKEN.search(label) or folded_label in seen_labels:
            return None
        seen_labels.add(folded_label)
        records.append((label, value))
    return records


def _row_label_mentions(text: str, records: List[Tuple[str, Decimal]]) -> List[Tuple[int, int, int]]:
    """Find nonoverlapping whole-label mentions, preferring longer row names."""
    candidates: List[Tuple[int, int, int]] = []
    for index, (label, _value) in enumerate(records):
        if len(label.strip()) < 2:
            continue
        pattern = re.compile(rf"(?<![\w]){re.escape(label.strip())}(?![\w])", re.IGNORECASE)
        candidates.extend((match.start(), match.end(), index) for match in pattern.finditer(text or ""))

    accepted: List[Tuple[int, int, int]] = []
    for candidate in sorted(candidates, key=lambda item: (-(item[1] - item[0]), item[0])):
        start, end, _index = candidate
        if any(start < old_end and old_start < end for old_start, old_end, _old_index in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted)


def validate_grounded_difference(
    raw_answer: str,
    released_answer: str,
    evidence_text: str,
    outcome: CalculationOutcome,
    question: str = "",
    allow_named_rows: bool = False,
) -> tuple[bool, str, Optional[float]]:
    """Check a supplied-evidence ``by how many`` answer uses grounded subtraction.

    The supported form is one subtraction of values from a two-column table.
    Two-row tables define the comparison directly. Larger tables are supported
    only when the opt-in is enabled and the question names exactly two row
    labels. The released answer must name the row that actually has the larger
    value; other reasoning and table shapes remain outside this check.
    """
    tags = CALC_TAG.findall(raw_answer or "")
    if len(tags) != 1 or len(outcome.calculations) != 1 or outcome.failures:
        return False, "ONE_COMPUTABLE_SUBTRACTION_REQUIRED", None

    try:
        tree = ast.parse(_normalise(tags[0]), mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False, "CALCULATION_EXPRESSION_INVALID", None
    expression = tree.body if isinstance(tree, ast.Expression) else None
    if not isinstance(expression, ast.BinOp) or not isinstance(expression.op, ast.Sub):
        return False, "SUBTRACTION_REQUIRED", None
    left = _signed_numeric_literal(expression.left)
    right = _signed_numeric_literal(expression.right)
    if left is None or right is None:
        return False, "TWO_NUMERIC_OPERANDS_REQUIRED", None

    records = _simple_numeric_table(evidence_text)
    if records is None:
        return False, "TABLE_SHAPE_UNSUPPORTED", None
    if len(records) == 2:
        comparison_indices = [0, 1]
    else:
        if not allow_named_rows:
            return False, "MULTIROW_COMPARISON_DISABLED", None
        named_rows = {index for _start, _end, index in _row_label_mentions(question, records)}
        if len(named_rows) != 2:
            return False, "MULTIROW_COMPARISON_NOT_EXPLICIT", None
        comparison_indices = sorted(named_rows)

    first_index, second_index = comparison_indices
    first_value = records[first_index][1]
    second_value = records[second_index][1]
    if not (
        (left == first_value and right == second_value)
        or (left == second_value and right == first_value)
    ):
        return False, "OPERAND_NOT_PRESENT_IN_SUPPLIED_EVIDENCE", None

    expected = abs(left - right)
    try:
        calculated = abs(float(outcome.calculations[0]["value"]))
        expected_float = float(expected)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "CALCULATION_RESULT_UNAVAILABLE", None
    if not math.isclose(calculated, expected_float, rel_tol=1e-9, abs_tol=1e-9):
        return False, "CALCULATION_RESULT_MISMATCH", calculated

    answer_text = released_answer or ""
    question_text = question or ""
    higher_terms = r"more|greater|higher|larger|exceeds?|outnumbers?"
    lower_terms = r"less|fewer|lower|smaller"
    question_higher = bool(re.search(rf"\b(?:{higher_terms})\b", question_text, re.IGNORECASE))
    question_lower = bool(re.search(rf"\b(?:{lower_terms})\b", question_text, re.IGNORECASE))
    if first_value == second_value:
        if not re.search(r"\b(?:neither|equal|same|tied?|no\s+difference)\b", answer_text, re.IGNORECASE):
            return False, "ANSWER_TIE_NOT_STATED", calculated
        tie_comparator = re.search(rf"\b(?:{higher_terms}|{lower_terms})\b", answer_text, re.IGNORECASE)
        if tie_comparator:
            tie_mentions = _row_label_mentions(answer_text, records)
            prior = [mention for mention in tie_mentions if mention[1] <= tie_comparator.start()]
            if prior:
                subject = max(prior, key=lambda mention: mention[1])
                if not re.search(
                    r"\b(?:not|never|no|neither|nor|less|fewer|lower|smaller)\b",
                    answer_text[subject[1]:tie_comparator.start()],
                    re.IGNORECASE,
                ):
                    return False, "ANSWER_TIE_CONTRADICTION", calculated
        winner_index = None
    else:
        if question_higher and question_lower:
            return False, "QUESTION_COMPARISON_DIRECTION_AMBIGUOUS", calculated
        question_direction = "higher" if question_higher else "lower" if question_lower else None
        answer_higher = re.search(rf"\b(?:{higher_terms})\b", answer_text, re.IGNORECASE)
        answer_lower = re.search(rf"\b(?:{lower_terms})\b", answer_text, re.IGNORECASE)
        if answer_higher and answer_lower:
            return False, "ANSWER_COMPARISON_DIRECTION_AMBIGUOUS", calculated
        answer_direction = "higher" if answer_higher else "lower" if answer_lower else None
        direction = question_direction or answer_direction
        if question_direction and answer_direction != question_direction:
            return False, "ANSWER_COMPARISON_DIRECTION_MISMATCH", calculated
        if direction:
            comparator = answer_higher if direction == "higher" else answer_lower
            if comparator is None:
                return False, "ANSWER_DIRECTION_UNVERIFIED", calculated
            direction_index = (
                first_index if (first_value > second_value) == (direction == "higher") else second_index
            )
            mentions = _row_label_mentions(answer_text, records)
            prior_mentions = [mention for mention in mentions if mention[1] <= comparator.start()]
            if not prior_mentions:
                return False, "ANSWER_DIRECTION_UNVERIFIED", calculated
            subject = max(prior_mentions, key=lambda mention: mention[1])
            if subject[2] != direction_index or re.search(
                r"\b(?:not|never|no|neither|nor|lack(?:s|ed)?|fail(?:s|ed)?|less|fewer|lower|smaller)\b",
                answer_text[subject[1]:comparator.start()],
                re.IGNORECASE,
            ):
                return False, "ANSWER_WINNER_MISMATCH", calculated

    answer_values = _decimal_tokens(released_answer)
    if not answer_values or not any(math.isclose(float(value), calculated, rel_tol=1e-9, abs_tol=1e-9) for value in answer_values):
        return False, "ANSWER_DOES_NOT_STATE_COMPUTED_DIFFERENCE", calculated
    allowed_values = {first_value, second_value, expected}
    if any(value not in allowed_values for value in answer_values):
        return False, "ANSWER_CONTAINS_UNGROUNDED_NUMBER", calculated
    return True, "GROUNDED_DIFFERENCE", calculated
