"""Answer extraction and scoring.

Final-answer convention (all harnesses should ask the model for it):

    Final answer: <answer>

`<answer>` is a number for GSM-Hard and an arithmetic expression for Game of
24 (for example `Final answer: (10 - 4) * (13 - 9)`). The text after the
*last* `Final answer:` marker, up to the end of that line, is used.
The marker is case-insensitive; `**Final answer:**` and `Final Answer -`
also match.

Fallbacks, in order, when there is no marker:
1. the content of the last `\\boxed{...}`;
2. GSM-Hard: the last number in the text; Game of 24: the last non-empty line.

GSM-Hard numbers: commas, `$`, `%`, spaces, unicode minus, scientific
notation and simple fractions `a/b` are accepted. If the answer span contains
`=`, the part after the last `=` is used (`5 * 3 = 15` gives 15); otherwise
the first number in the span. Correct if
`math.isclose(pred, gold, rel_tol=1e-8, abs_tol=1e-2)`, so `14053029.67`
matches `14053029.666...` and rounding to cents is fine.

Game of 24 is checked by a safe AST verifier (no `eval`): only integer
literals, `+ - * /` and parentheses; the literals must be exactly the puzzle
numbers as a multiset; the value, computed with exact fractions, must be 24.
A trailing `= 24` is allowed.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from fractions import Fraction

from .tasks import GAME24, GSM_HARD, Task

REL_TOL = 1e-8
ABS_TOL = 1e-2
MAX_EXPR_LEN = 200

_MARKER = re.compile(r"final\s+answer\s*\**\s*[:\-]\s*\**", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\s*\{")
_NUMBER = re.compile(
    r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?"
    r"|(?<![\w.])-?\.\d+"
)
_UNICODE = str.maketrans({"\u2212": "-", "\u2013": "-", "\u00d7": "*", "\u00f7": "/", "\u2009": "", "\u00a0": " "})


def _last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces balanced."""
    matches = list(_BOXED.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def extract_final_answer(text: str) -> str | None:
    """Return the answer span by the convention above, or None.

    Only the marker and \\boxed rules apply here; the dataset-specific last
    resort fallbacks are in `parse_number` / `score`.
    """
    text = text.translate(_UNICODE)
    markers = list(_MARKER.finditer(text))
    if markers:
        rest = text[markers[-1].end() :].strip()
        span = rest.splitlines()[0] if rest else ""
        boxed = _last_boxed(span)
        return (boxed if boxed is not None else span).strip()
    boxed = _last_boxed(text)
    return boxed.strip() if boxed is not None else None


def _to_float(token: str) -> float | None:
    token = token.replace(",", "").replace(" ", "")
    try:
        if "/" in token:
            num, den = token.split("/")
            return float(num) / float(den)
        return float(token)
    except (ValueError, ZeroDivisionError):
        return None


def _clean_numeric_span(span: str) -> str:
    span = re.sub(r"\\(?:frac|dfrac|tfrac)\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", span)
    span = span.replace("\\$", "").replace("$", "").replace("\\,", "").replace("\\!", "")
    span = span.replace("\\%", "").replace("%", "")
    span = re.sub(r"(?<=\d) (?=\d{3}\b)", "", span)  # 1 234 567
    if "=" in span:
        span = span.rsplit("=", 1)[1]
    return span


def parse_number(text: str) -> float | None:
    """Extract the numeric final answer from free text (GSM-Hard)."""
    text = text.translate(_UNICODE)
    span = extract_final_answer(text)
    if span is not None:
        numbers = _NUMBER.findall(_clean_numeric_span(span))
        return _to_float(numbers[0]) if numbers else None
    numbers = _NUMBER.findall(text.replace("$", "").replace("%", ""))
    return _to_float(numbers[-1]) if numbers else None


def numbers_match(pred: float, gold: float) -> bool:
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return False
    return math.isclose(pred, gold, rel_tol=REL_TOL, abs_tol=ABS_TOL)


# --- Game of 24 -------------------------------------------------------------

_ALLOWED_OPS = {ast.Add, ast.Sub, ast.Mult, ast.Div}


class _Invalid(Exception):
    pass


def _evaluate(node: ast.AST, used: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, used)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left = _evaluate(node.left, used)
        right = _evaluate(node.right, used)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise _Invalid("division by zero")
        return left / right
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used.append(node.value)
        return Fraction(node.value)
    raise _Invalid(f"disallowed syntax: {type(node).__name__}")


def check_24(expression: str, numbers: tuple[int, ...] | list[int], target: int = 24) -> bool:
    """True iff `expression` uses each of `numbers` exactly once and equals 24."""
    expr = expression.translate(_UNICODE).strip(" \t`$.")
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    expr = expr.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    expr = re.sub(r"(?<=[\d)\s])[xX](?=[\s(\d])", "*", expr)
    if "=" in expr:
        left, *rest = [part.strip() for part in expr.split("=")]
        if not all(_is_target(part, target) for part in rest):
            return False
        expr = left
    expr = expr.rstrip(".").strip()
    if not expr or len(expr) > MAX_EXPR_LEN:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        value = _evaluate(tree, used)
    except (SyntaxError, ValueError, _Invalid, RecursionError):
        return False
    return Counter(used) == Counter(numbers) and value == target


def _is_target(part: str, target: int) -> bool:
    return part.rstrip(".").strip() == str(target)


def _game24_expression(text: str) -> str | None:
    span = extract_final_answer(text)
    if span is not None:
        return span
    lines = [line.strip() for line in text.translate(_UNICODE).splitlines() if line.strip()]
    return lines[-1] if lines else None


# --- entry point --------------------------------------------------------------


def score(task: Task, answer_text: str | None) -> bool:
    """Is `answer_text` (raw harness output) a correct answer to `task`?"""
    if not answer_text:
        return False
    if task.dataset == GSM_HARD:
        pred = parse_number(answer_text)
        return pred is not None and numbers_match(pred, task.answer)
    if task.dataset == GAME24:
        expression = _game24_expression(answer_text)
        return expression is not None and check_24(expression, task.metadata["numbers"])
    raise ValueError(f"no scorer for dataset {task.dataset!r}")
