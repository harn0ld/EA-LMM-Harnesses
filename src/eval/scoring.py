"""Answer extraction and scoring.

Final-answer convention (all harnesses should ask the model for it):

    Final answer: <answer>

`<answer>` is a number for GSM-Hard and an arithmetic expression for Game of
24 (for example `Final answer: (10 - 4) * (13 - 9)`). The marker is
case-insensitive; `**Final answer:**` and `Final Answer -` also match.

`extract_final_answer` is the harness-facing reading of the convention (the
interpreter uses it to check that a draft has an answer and to vote): the text
after the *last* marker, up to the end of that line, or the last `\\boxed{...}`
when there is no marker. It is deliberately unchanged by the scoring rules
below, so harness behaviour does not depend on the scorer.

GSM-Hard scoring (`extract_numeric_answer`, `parse_number`) reads real model
output more carefully. Rules, in order:

1. Normalize: unicode minus/times/thin spaces; markdown (`**`, `__`, backticks,
   `<answer>` tags); LaTeX (`$`, `\\(`, `\\[`, `\\text{..}`, `\\frac{a}{b}` -> a/b,
   `\\left`, `\\,`); `%`; thousands separators (`1,234`, `1 234`).
2. Answer span (marker present): the rest of the last marker's line. If that
   line is empty after normalization (e.g. `**Final answer:**` then a new line,
   or `Final answer:` then a `$$ \\boxed{12} $$` display block), the first
   line with content among the next 3 non-blank lines, not crossing another
   marker. If that window is empty too (the output stops after the marker or
   only has a `<answer>` placeholder), the previous marker is used instead. A
   marker line with words but no number (`Final answer: the problem has no
   solution`) is final: no number, wrong.
3. Number in the span: the content of the last `\\boxed{}` if any; then, if
   there is an `=`, the part after the last `=` (`5 * 3 = 15` -> 15); then
   - one number: that number;
   - several numbers and the span starts with a number (answer first:
     `15 dollars (5 * 3)`): the first number;
   - several numbers in prose (`Allen's age 10 years from now is 109`,
     `The total is $409500. It is $9500 more than her budget`): the first
     number after the last copula (`is/are/was/were/equals/will be`, not in a
     `which is`/`that is` relative clause); without a copula, the first number.
4. No marker: the last `\\boxed{}`, else the last number in the text.

A span that is an unevaluated expression (`6314246 + 4 * 6314246`) is not
evaluated: its first number is taken, which is almost always wrong. That is on
purpose: the model did not state a final value.

Match (`numbers_match`): equal up to rel 1e-8, or `|pred - gold| <= 0.01`
(rounding to cents: `14053029.67` matches `14053029.666...`) *and* within half
a unit of the second significant digit of `pred`. The second condition only
binds for |pred| < 1: GSM-Hard has tiny golds (e.g. 1.44e-4 days) that a
bare 0.01 tolerance would let `0` or any small wrong number match.

Game of 24 is checked by a safe AST verifier (no `eval`) on the
`extract_final_answer` span (fallbacks: last `\\boxed{}`, else the last
non-empty line): only integer literals, `+ - * /` and parentheses; the
literals must be exactly the puzzle numbers as a multiset; the value, computed
with exact fractions, must be 24. A trailing `= 24` is allowed.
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
LOOKAHEAD_LINES = 3  # non-blank lines read after an empty marker line

_MARKER = re.compile(r"final\s+answer\s*\**\s*[:\-]\s*\**", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\s*\{")
_NUMBER = re.compile(
    r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?"
    r"|(?<![\w.])-?\.\d+"
)
_UNICODE = str.maketrans({"\u2212": "-", "\u2013": "-", "\u00d7": "*", "\u00f7": "/", "\u2009": "", "\u00a0": " "})
_LATEX_TEXT = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}")
_LATEX_FRAC = re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_LATEX_DROP = re.compile(r"\\(?:left|right|displaystyle|quad|qquad|[,!;:()\[\]])")
_COPULA = re.compile(r"(?<!\bwhich )(?<!\bthat )\b(?:is|are|was|were|equals|will be)\b", re.IGNORECASE)
_LEADING_NUMBER = re.compile(r"[\s(\[*`'\"]*[-+]?\.?\d")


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
    """Harness-facing answer span: the rest of the last marker's line (its
    \\boxed content if any), else the last \\boxed{...}, else None.

    Only the marker and \\boxed rules apply here; scoring uses
    `extract_numeric_answer` (GSM-Hard) and `_game24_expression` (Game of 24).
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


def _normalize(span: str) -> str:
    """Rule 1: drop markdown / LaTeX / tag wrapping and thousands separators."""
    span = re.sub(r"</?answer>", " ", span, flags=re.IGNORECASE)
    span = _LATEX_TEXT.sub(r" \1 ", span)
    span = _LATEX_FRAC.sub(r"\1/\2", span)
    span = _LATEX_DROP.sub(" ", span)
    span = span.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    span = span.replace("**", "").replace("__", "").replace("`", "")
    span = re.sub(r"(?<=\d) (?=\d{3}\b)", "", span)  # 1 234 567
    return span


def _has_content(line: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", re.sub(r"\\[A-Za-z]+", "", _normalize(line))))


def _marker_window(text: str, start: int, end: int) -> str | None:
    """Rule 2 for one marker: the answer span, or None if the window is empty."""
    lines = text[start:end].split("\n")
    if _has_content(lines[0]):
        return lines[0]
    nonblank = [line for line in lines[1:] if line.strip()][:LOOKAHEAD_LINES]
    return next((line for line in nonblank if _has_content(line)), None)


def extract_numeric_answer(text: str) -> str | None:
    """GSM-Hard answer span by rules 2 and 4 of the module docstring (raw, not normalized).

    None when there is neither a usable marker nor a \\boxed{}; the caller then
    falls back to the last number in the text only if there is no marker at all.
    """
    text = text.translate(_UNICODE)
    markers = list(_MARKER.finditer(text))
    for i in range(len(markers) - 1, -1, -1):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        span = _marker_window(text, markers[i].end(), end)
        if span is not None:
            return span.strip()
    if markers:
        return None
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


def _span_number(span: str) -> float | None:
    """Rule 3: the number a span states."""
    boxed = _last_boxed(span)
    if boxed is not None:
        span = boxed
    span = _normalize(span)
    if "=" in span:
        span = span.rsplit("=", 1)[1]
    numbers = list(_NUMBER.finditer(span))
    if not numbers:
        return None
    pick = numbers[0]
    if len(numbers) > 1 and not _LEADING_NUMBER.match(span):
        copulas = list(_COPULA.finditer(span))
        if copulas:
            after = next((n for n in numbers if n.start() >= copulas[-1].end()), None)
            if after is not None:
                pick = after
    return _to_float(pick.group())


def parse_number(text: str) -> float | None:
    """Extract the numeric final answer from free text (GSM-Hard)."""
    text = text.translate(_UNICODE)
    span = extract_numeric_answer(text)
    if span is not None:
        return _span_number(span)
    if _MARKER.search(text):
        return None
    numbers = _NUMBER.findall(text.replace("$", "").replace("%", ""))
    return _to_float(numbers[-1]) if numbers else None


def numbers_match(pred: float, gold: float) -> bool:
    """Equal up to rel 1e-8, or within ABS_TOL (cents) *and* within half a unit
    of the second significant digit of `pred` (so tiny golds need 2 significant
    digits: 0 or 1.7e-5 do not match 1.44e-4; 0.00014 does)."""
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return False
    if math.isclose(pred, gold, rel_tol=REL_TOL, abs_tol=0.0):
        return True
    diff = abs(pred - gold)
    if diff > ABS_TOL or pred == 0:
        return False
    half_unit = 0.5 * 10 ** (math.floor(math.log10(abs(pred))) - 1)
    return diff <= half_unit * (1 + 1e-9)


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
