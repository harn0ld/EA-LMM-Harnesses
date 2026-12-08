"""Evaluation metrics: unbiased pass@k, bootstrap CIs over tasks, cost aggregates.

    from eval.metrics import pass_at_k, bootstrap_ci, summarize
    pass_at_k(n=4, c=1, k=4)                        # 1.0
    mean, lo, hi = bootstrap_ci(per_task_scores)    # percentile bootstrap, seeded
    rows = summarize(runs, ks=(1, 4))               # one row per (model, harness)

pass@k is the unbiased estimator of Chen et al. 2021 (arXiv:2107.03374, Sec. 2.1):
per task, with n samples of which c are correct, 1 - C(n-c, k) / C(n, k); the
reported value is the mean over tasks. Never use 1 - (1 - p)^k with a pooled p.

Confidence intervals resample *tasks* with replacement (not samples within a
task) and recompute the mean of the per-task scores (percentile bootstrap).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_B = 10_000
DEFAULT_ALPHA = 0.05


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one task: 1 - C(n-c, k) / C(n, k) (numerically stable form)."""
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got n={n}, c={c}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got n={n}, k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def per_task_pass_at_k(counts: Mapping[str, tuple[int, int]], k: int) -> dict[str, float]:
    """`counts` maps task id -> (n, c). Tasks with fewer than k samples are skipped."""
    return {t: pass_at_k(n, c, k) for t, (n, c) in counts.items() if n >= k}


def bootstrap_ci(
    per_task: Sequence[float] | np.ndarray,
    *,
    B: int = DEFAULT_B,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of per-task scores and its percentile bootstrap (1 - alpha) CI over tasks."""
    x = np.asarray(per_task, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(B, x.size))
    stats = x[idx].mean(axis=1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap_diff(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    B: int = DEFAULT_B,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of a - b over the same tasks with a paired bootstrap CI (same resampled tasks)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired scores must have the same shape (same tasks, same order)")
    return bootstrap_ci(a - b, B=B, alpha=alpha, seed=seed)


COST_FIELDS = ("calls", "prompt_tokens", "completion_tokens", "tokens", "sandbox_runs", "time_s")


def cost_aggregates(runs: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Cost of one harness run on one task (one sample), averaged over runs.

    Each run needs `calls`, `prompt_tokens`, `completion_tokens`, `time_s` (wall
    clock, sandbox included) and optionally `sandbox_runs`. Returns `mean_<field>`
    for each of COST_FIELDS (`tokens` = prompt + completion), totals as
    `total_<field>`, and `runs`.
    """
    rows = list(runs)
    out: dict[str, float] = {"runs": len(rows)}
    for f in COST_FIELDS:
        if f == "tokens":
            vals = [float(r.get("prompt_tokens", 0)) + float(r.get("completion_tokens", 0)) for r in rows]
        else:
            vals = [float(r.get(f, 0) or 0) for r in rows]
        out[f"total_{f}"] = float(sum(vals))
        out[f"mean_{f}"] = float(np.mean(vals)) if vals else float("nan")
    return out


def task_counts(runs: Iterable[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """task id -> (n samples, c correct)."""
    n: dict[str, int] = defaultdict(int)
    c: dict[str, int] = defaultdict(int)
    for r in runs:
        n[r["task_id"]] += 1
        c[r["task_id"]] += int(bool(r["correct"]))
    return {t: (n[t], c[t]) for t in n}


def summarize(
    runs: Iterable[Mapping[str, Any]],
    *,
    ks: Sequence[int] = (1, 4),
    group_by: Sequence[str] = ("model", "harness"),
    B: int = DEFAULT_B,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per group: pass@k (mean over tasks) with bootstrap CI, and cost aggregates.

    Each run is one (model, harness, task, sample) record with `task_id`, `correct`
    and the cost fields of `cost_aggregates`. Groups keep first-seen order.
    Row keys: the group keys, `tasks`, `samples_min`/`samples_max` (per task),
    `pass@k`, `pass@k_lo`, `pass@k_hi`, `pass@k_tasks` (tasks with >= k samples),
    and the `mean_*` / `total_*` cost fields.
    """
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for r in runs:
        groups.setdefault(tuple(r[g] for g in group_by), []).append(r)

    rows = []
    for key, grp in groups.items():
        counts = task_counts(grp)
        ns = [n for n, _ in counts.values()]
        row: dict[str, Any] = dict(zip(group_by, key))
        row["tasks"] = len(counts)
        row["samples_min"], row["samples_max"] = min(ns), max(ns)
        for k in ks:
            per = per_task_pass_at_k(counts, k)
            mean, lo, hi = bootstrap_ci(list(per.values()), B=B, alpha=alpha, seed=seed)
            row[f"pass@{k}"], row[f"pass@{k}_lo"], row[f"pass@{k}_hi"] = mean, lo, hi
            row[f"pass@{k}_tasks"] = len(per)
        row.update(cost_aggregates(grp))
        rows.append(row)
    return rows
