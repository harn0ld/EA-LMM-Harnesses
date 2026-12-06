"""Answer extraction and scoring edge cases."""

import pytest

from eval import check_24, extract_final_answer, parse_number, score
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
