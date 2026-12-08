import math

import numpy as np
import pytest

from eval.metrics import (
    bootstrap_ci,
    cost_aggregates,
    paired_bootstrap_diff,
    pass_at_k,
    per_task_pass_at_k,
    summarize,
    task_counts,
)


def exact(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


@pytest.mark.parametrize("n,c,k,expected", [
    (16, 3, 4, 0.607143),
    (16, 5, 1, 0.3125),
    (200, 13, 100, 0.99991950),
    (16, 0, 4, 0.0),
    (4, 1, 4, 1.0),
    (4, 0, 1, 0.0),
    (4, 4, 1, 1.0),
])
def test_pass_at_k_known_values(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-6)


def test_pass_at_k_matches_exact_formula():
    for n in (1, 4, 16):
        for k in range(1, n + 1):
            for c in range(n + 1):
                assert pass_at_k(n, c, k) == pytest.approx(exact(n, c, k), abs=1e-12)


def test_pass_at_1_is_fraction_correct():
    assert pass_at_k(4, 3, 1) == pytest.approx(0.75)


def test_pass_at_k_rejects_bad_input():
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 5)
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 0)


def test_per_task_skips_tasks_with_too_few_samples():
    per = per_task_pass_at_k({"a": (4, 1), "b": (2, 2)}, 4)
    assert per == {"a": 1.0}


def test_pass_at_k_not_pooled():
    # Two tasks: one always solved, one never. Pooled 1-(1-p)^k would give 0.9375 for k=4.
    per = per_task_pass_at_k({"easy": (4, 4), "hard": (4, 0)}, 4)
    assert np.mean(list(per.values())) == 0.5


def test_bootstrap_ci_seeded_and_contains_mean():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, size=200).astype(float)
    m1, lo1, hi1 = bootstrap_ci(x, B=2000, seed=7)
    m2, lo2, hi2 = bootstrap_ci(x, B=2000, seed=7)
    assert (m1, lo1, hi1) == (m2, lo2, hi2)
    assert lo1 < m1 < hi1
    assert m1 == pytest.approx(x.mean())
    # half-width close to 1.96 * sd / sqrt(T)
    half = 1.96 * x.std() / math.sqrt(len(x))
    assert (hi1 - lo1) / 2 == pytest.approx(half, rel=0.15)


def test_bootstrap_ci_degenerate():
    assert bootstrap_ci([1.0, 1.0, 1.0], B=100) == (1.0, 1.0, 1.0)
    m, lo, hi = bootstrap_ci([], B=100)
    assert math.isnan(m) and math.isnan(lo) and math.isnan(hi)


def test_paired_diff_tighter_than_independent():
    rng = np.random.default_rng(0)
    base = rng.random(200)
    a = (base > 0.4).astype(float)
    b = (base > 0.5).astype(float)  # b solves a subset of a's tasks
    d, lo, hi = paired_bootstrap_diff(a, b, B=2000)
    assert d == pytest.approx(a.mean() - b.mean())
    assert lo > 0  # significant: CI excludes 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_cost_aggregates():
    runs = [
        {"calls": 1, "prompt_tokens": 100, "completion_tokens": 50, "time_s": 1.0, "sandbox_runs": 0},
        {"calls": 3, "prompt_tokens": 300, "completion_tokens": 150, "time_s": 3.0, "sandbox_runs": 2},
    ]
    c = cost_aggregates(runs)
    assert c["runs"] == 2
    assert c["mean_calls"] == 2.0
    assert c["mean_tokens"] == 300.0
    assert c["total_tokens"] == 600.0
    assert c["mean_time_s"] == 2.0
    assert c["mean_sandbox_runs"] == 1.0


def _run(model, harness, task, correct, calls=1):
    return {"model": model, "harness": harness, "task_id": task, "correct": correct,
            "calls": calls, "prompt_tokens": 10, "completion_tokens": 5, "time_s": 0.5}


def test_task_counts_and_summarize():
    runs = []
    # harness A: task t1 solved 1/4, t2 solved 4/4; harness B: never
    for s in range(4):
        runs.append(_run("m", "A", "t1", s == 0))
        runs.append(_run("m", "A", "t2", True))
        runs.append(_run("m", "B", "t1", False, calls=2))
        runs.append(_run("m", "B", "t2", False, calls=2))
    assert task_counts(r for r in runs if r["harness"] == "A") == {"t1": (4, 1), "t2": (4, 4)}
    rows = summarize(runs, ks=(1, 4), B=500)
    a, b = rows
    assert (a["model"], a["harness"]) == ("m", "A")
    assert a["pass@1"] == pytest.approx((0.25 + 1.0) / 2)
    assert a["pass@4"] == 1.0
    assert a["pass@4_tasks"] == 2
    assert a["pass@1_lo"] <= a["pass@1"] <= a["pass@1_hi"]
    assert b["pass@1"] == 0.0 and b["mean_calls"] == 2.0
    assert a["tasks"] == 2 and a["samples_min"] == a["samples_max"] == 4
