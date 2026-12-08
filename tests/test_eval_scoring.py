"""Answer extraction and scoring edge cases."""

import json
from pathlib import Path

import pytest

from eval import check_24, extract_final_answer, extract_numeric_answer, parse_number, score
from eval.tasks import GAME24, GSM_HARD, Task


def gsm(answer):
    return Task(id="gsm_hard-x", dataset=GSM_HARD, question="q", answer=answer)


def g24(*numbers):
    return Task(
        id="game24-x", dataset=GAME24, question="q", answer=24, metadata={"numbers": numbers}
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Final answer: 42", 42),
        ("final answer: -9,867,630", -9867630),
        ("**Final Answer:** $1,234.50", 1234.5),
        ("Final answer - 3.5e6", 3_500_000),
        ("Final answer: 42/5", 8.4),
        ("Final answer: 12%", 12),
        ("Final answer: 5 * 3 = 15", 15),
        ("Final answer: 15 dollars (5 * 3)", 15),
        ("Final answer: −7", -7),
        ("Final answer: 1 234 567", 1234567),
        ("Final answer: \\boxed{\\frac{3}{4}}", 0.75),
        ("Final answer: 1\nFinal answer: 2\nsome trailing text 99", 2),
        ("So the result is \\boxed{1,000}.", 1000),
        ("The farmer has 12 cows and 7 pigs, so 19 animals.", 19),
        ("We need 5-3 = 2 more", 2),
        ("Final answer: .5", 0.5),
    ],
)
def test_parse_number(text, expected):
    assert parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "no digits here", "Final answer: unknown"])
def test_parse_number_none(text):
    assert parse_number(text) is None


def test_extract_final_answer():
    assert extract_final_answer("blah\nFinal answer: 7 apples\nmore") == "7 apples"
    assert extract_final_answer("\\boxed{a{b}c}") == "a{b}c"
    assert extract_final_answer("nothing") is None


@pytest.mark.parametrize(
    "gold, text, ok",
    [
        (-9867630.0, "Final answer: -9867630", True),
        (-9867630.0, "Final answer: 9867630", False),
        (14053029.666666666, "Final answer: 14053029.67", True),
        (388147.4117647059, "Final answer: 388147.41", True),
        (3244047.0999999996, "Final answer: 3244047.1", True),
        (6277334000.0, "Final answer: 6277334600", False),
        (125.0, "Final answer: 125.00", True),
        (125.0, "Final answer: 126", False),
        (0.5, "Final answer: 0.52", False),
        (0.5, "Final answer: 0.505", True),
        (0.8333333, "Final answer: 0.83", True),
        (0.8333333, "Final answer: 0.84", False),
        # tiny golds (GSM-Hard has several): need 2 significant digits, not just |diff| <= 0.01
        (0.0001439872, "Final answer: 0", False),
        (0.0001439872, "Final answer: 0.00", False),
        (0.0001439872, "Final answer: 0.0001724", False),
        (0.0001439872, "Final answer: 0.00144", False),
        (0.0001439872, "Final answer: 0.00014", True),
        (0.0001439872, "Final answer: 0.000144", True),
        (5.158e-07, "Final answer: 0.000000516", True),
        (5.158e-07, "Final answer: 2.6e-08", False),
        (0.0, "Final answer: 0", True),
        (0.0, "Final answer: 0.001", False),
        (1.0, "I think 3 apples... Final answer: 1", True),
        (1.0, "", False),
        (1.0, None, False),
    ],
)
def test_score_gsm_hard(gold, text, ok):
    assert score(gsm(gold), text) is ok


@pytest.mark.parametrize(
    "expr, numbers, ok",
    [
        ("(10 - 4) * (13 - 9)", (4, 9, 10, 13), True),
        ("(13 - 9) * (10 - 4) = 24", (4, 9, 10, 13), True),
        ("(10 − 4) × (13 − 9)", (4, 9, 10, 13), True),
        ("(10 - 4) x (13 - 9)", (4, 9, 10, 13), True),
        ("[10 - 4] * [13 - 9]", (4, 9, 10, 13), True),
        ("8 / (3 - 8 / 3)", (3, 3, 8, 8), True),  # needs exact fractions
        ("(1 + 1) * 4 * 6 / 2", (1, 1, 4, 6), False),  # extra number
        ("4 * 6", (1, 1, 4, 6), False),  # numbers unused
        ("(1 + 1 + 4) * 4", (1, 1, 4, 6), False),  # wrong multiset
        ("4 * 6 * 1 * 1 = 25", (1, 1, 4, 6), False),
        ("4 * 6 * 1 * 1", (1, 1, 4, 6), True),
        ("24", (1, 1, 4, 6), False),
        ("4 ** 2 + 6 + 1 + 1", (1, 1, 4, 6), False),  # power not allowed
        ("-(1 - 1) + 4 * 6", (1, 1, 4, 6), False),  # unary minus not allowed
        ("4.0 * 6 * 1 * 1", (1, 1, 4, 6), False),  # float literal
        ("__import__('os').system('true')", (1, 1, 4, 6), False),
        ("(1 - 1) / (4 - 4) + 24", (1, 1, 4, 4), False),  # division by zero
        ("1 1 4 6", (1, 1, 4, 6), False),
        ("(" * 300, (1, 1, 4, 6), False),
        ("", (1, 1, 4, 6), False),
    ],
)
def test_check_24(expr, numbers, ok):
    assert check_24(expr, numbers) is ok


@pytest.mark.parametrize(
    "text, ok",
    [
        ("Let me think.\nFinal answer: (10 - 4) * (13 - 9)", True),
        ("Final answer: `(10 - 4) * (13 - 9) = 24`.", True),
        ("Try (10-4)*(13-9)... \\boxed{(10-4)*(13-9)}", True),
        ("Steps...\n(10 - 4) * (13 - 9) = 24", True),  # last-line fallback
        ("Final answer: 24", False),
        ("Final answer: no solution", False),
    ],
)
def test_score_game24(text, ok):
    assert score(g24(4, 9, 10, 13), text) is ok


def test_score_unknown_dataset():
    with pytest.raises(ValueError):
        score(Task(id="x", dataset="other", question="q", answer=1.0), "Final answer: 1")


# --- regression fixture from the RQ1 log -------------------------------------------

_CASES = json.loads((Path(__file__).parent / "fixtures" / "scoring_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c["run"], marks=pytest.mark.xfail(strict=True, reason=c["why"])) if c.get("known_fn")
     else pytest.param(c, id=c["run"]) for c in _CASES],
)
def test_rq1_log_cases(case):
    """Hand label (is the model's intended final answer equal to gold?) == scorer."""
    assert score(gsm(case["gold"]), case["text"]) is case["correct"], case["why"]


def test_rq1_log_cases_cover_harnesses_and_both_labels():
    assert len(_CASES) >= 60
    assert sum(c["correct"] for c in _CASES) >= 20 and sum(not c["correct"] for c in _CASES) >= 40
    harnesses = {c["run"].split("/")[1] for c in _CASES}
    assert harnesses == {"zero_shot", "cot", "pot", "react_python", "reflexion", "plan_and_execute"}


@pytest.mark.parametrize(
    "text, expected",
    [
        # marker line empty: read the next non-blank lines
        ("5. **Final answer:**\n   Allen's age 10 years from now is **109**.", 109),
        ("Final answer:\n\n$$\n\\boxed{31}\n$$", 31),
        ("Final Answer:\n$$\n\\text{Kim has } \\boxed{-352886} \\text{ paintings}\n$$\n\nNote: 5", -352886),
        # several numbers in prose: the value after the last copula
        ("Final answer: The total price of the house is $409500.00. It is $9500.00 more than the budget.", 9500),
        ("Final answer: The total is 12, which is 3 more than Tom.", 12),  # relative clause skipped
        # answer first: the first number
        ("Final answer: 12 cookies, which is 3 more than Tom", 12),
        ("Final answer: 15 dollars (5 * 3)", 15),
        # expr = value
        ("Final answer: 10 * 6391777 * 12 = 80301776 feet.", 80301776),
        # wrapping
        ("Final answer: <answer> $1,204,550</answer>", 1204550),
        ("Final answer: } \\boxed{82085200}\n$$", 82085200),
        ("Final answer: 969704**.", 969704),
        ("Final answer: $\\frac{3}{4}$", 0.75),
        # empty last marker: the previous marker
        ("Final answer: 0.000000516\n\nYes, tiny.\n\nFinal answer:", 5.16e-7),
    ],
)
def test_parse_number_log_shapes(text, expected):
    assert parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "Final answer: a + b = c",
        "Final answer: <answer>",
        "Final answer: The problem has no solution.\n\n5 apples were mentioned.",  # words, no number: final
        "Final answer: approximately",
        "Final answer: John spent ${total_cost} on ties.",
        "Reasoning gives 42.\nFinal answer:",  # a marker with nothing after it: no last-number fallback
    ],
)
def test_parse_number_log_shapes_none(text):
    assert parse_number(text) is None


def test_lookahead_is_limited_to_three_nonblank_lines():
    # (the marker's trailing whitespace swallows the first newline, so line 1 is "$$")
    assert parse_number("Final answer:\n$$\n\n$$\n**\n```\nThe value is 42") is None
    assert parse_number("Final answer:\n$$\n\n$$\n**\nThe value is 42") == 42


def test_extract_numeric_answer_leaves_harness_span_unchanged():
    text = "**Final answer:**\n$$\n\\boxed{12}\n$$"
    assert extract_final_answer(text) == "$$"  # harness-facing span (voting, has-answer): old contract
    assert extract_numeric_answer(text) == "\\boxed{12}"
