"""RQ1: the hand-made harnesses x 3 models on the GSM-Hard test split (issue #8).

    uv run python experiments/rq1.py experiments/rq1.yaml                 # run / resume
    uv run python experiments/rq1.py experiments/rq1.yaml --analyze       # summary + plot

Run mode makes real Ollama calls (an offline smoke test with a fake client lives in
tests/test_rq1.py). Models run one after another and
each is unloaded before the next (one model in memory). Inside a model the order is
task-major: task 1 x all harnesses x all samples, then task 2, ... Re-running the
same command resumes: (model, harness, task, sample) keys already in runs.jsonl are
skipped (failed runs are retried if `retry_errors`).

Writes to <out_dir>/ (default results/rq1/):
  config.yaml      the resolved config of the last invocation
  models.jsonl     one line per model start (Ollama digest, if available)
  runs.jsonl       one line per (model, harness, task, sample): correct, answer, cost, trace
  calls.jsonl      one line per model call (CallLogger)
Analyze mode reads runs.jsonl, re-scores every run from its stored answer text with
the current `eval.score` (the run-time `correct` field is ignored unless
`--stored-correct`), and writes:
  summary.csv, summary.md   pass@k with 95% bootstrap CIs over tasks, cost per run;
                            summary.md also lists how many runs re-scoring changed
  acc_vs_cost.png           pass@1 (CI) vs mean calls and mean tokens per run,
                            colour = model, marker = harness
Uses the test split only for evaluation: nothing here tunes or selects harnesses.

M2 reuses this runner (experiments/m2/*.yaml):
  harness_files    {name: path} genotypes loaded from YAML (evolved winners, best-of-N,
                   self-consistency) instead of experiments/harnesses/<name>.yaml
  reuse_runs       other runs.jsonl files made with the same protocol (e.g. results/rq1):
                   their (model, harness, task, sample) keys count as done and their runs
                   join the analysis, so the hand-made baselines are not run twice
  contrasts        [[a, b], ...] pass@1 differences a - b per model, paired bootstrap;
                   b = "best_handmade" is the best of the six hand-made harnesses on that model

Sampling caveat: every harness runs at T = `temperature` (0.7) for all n samples, so
pass@1 is the expected single-sample accuracy at T = 0.7, not the accuracy of each
harness at its own (T = 0) setting.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import yaml

from eval import Task, load_split, score
from eval.metrics import paired_bootstrap_diff, per_task_pass_at_k, summarize, task_counts
from harness import run_harness
from harness.baselines import NAMES, load
from harness.dsl import load_genotype
from harness import util
from harness.calllog import CallLogger
from harness.client import ModelClient
from harness.sandbox import run_python
from harness.util import utc_now

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: dict[str, Any] = {
    "name": "rq1",
    "dataset": "gsm_hard",
    "split": "test",
    "models": ["qwen3:0.6b", "qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M"],
    "harnesses": list(NAMES),
    "n_samples": 4,
    "temperature": 0.7,
    "seed_base": 0,
    "seed_stride": 1000,
    "ks": [1, 4],
    "bootstrap": {"B": 10_000, "alpha": 0.05, "seed": 0},
    "retry_errors": True,
    "max_consecutive_errors": 10,
    "out_dir": "results/rq1",
    "harness_files": {},
    "reuse_runs": [],
    "contrasts": [],
}

BEST_HANDMADE = "best_handmade"


TEMPERATURE_CAVEAT = (
    "Every harness is sampled at T = {t} for all n samples, so pass@1 is the expected "
    "single-sample accuracy at T = {t}, not each harness's accuracy at its own T = 0 setting."
)


def load_config(path: str | Path) -> dict[str, Any]:
    return util.load_config(path, DEFAULTS)


def sample_seed(cfg: dict[str, Any], sample: int) -> int:
    return int(cfg["seed_base"]) + sample * int(cfg["seed_stride"])


def sampled_genotype(name: str, temperature: float, files: dict[str, str] | None = None) -> dict[str, Any]:
    """Genotype with every call at `temperature` (replaces params.temperature).

    `name` is a hand-made baseline unless `files` maps it to a genotype YAML (relative
    paths resolve against the repo root).
    """
    if files and name in files:
        p = Path(files[name])
        g = load_genotype(p if p.is_absolute() else ROOT / p)
    else:
        g = copy.deepcopy(load(name))
    g.setdefault("params", {})["temperature"] = temperature
    return g


def run_key(r: dict[str, Any]) -> tuple[str, str, str, int]:
    return (r["model"], r["harness"], r["task_id"], int(r["sample"]))


def read_runs(path: Path) -> list[dict[str, Any]]:
    """All run records, deduplicated by (model, harness, task, sample): the last one wins."""
    if not path.exists():
        return []
    latest: dict[tuple, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by an interruption
                continue
            latest[run_key(r)] = r
    return list(latest.values())


def reused_runs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Runs from `reuse_runs` files for the configured models and harnesses."""
    models, harnesses = set(cfg["models"]), set(cfg["harnesses"])
    out = []
    for p in cfg.get("reuse_runs") or []:
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        out += [r for r in read_runs(path) if r["model"] in models and r["harness"] in harnesses]
    return out


def all_runs(cfg: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    """Reused runs plus this config's own runs; on a key clash the own run wins."""
    merged = {run_key(r): r for r in reused_runs(cfg)}
    merged.update({run_key(r): r for r in read_runs(out / "runs.jsonl")})
    return list(merged.values())


# --- model access ---------------------------------------------------------------------


class Backend:
    """Creates a client per model and releases the model afterwards."""

    def client(self, model: str, logger: CallLogger) -> ModelClient:  # pragma: no cover
        raise NotImplementedError

    def model_info(self, model: str) -> dict[str, Any]:
        return {}

    def release(self, model: str) -> None:
        pass


class OllamaBackend(Backend):
    def __init__(self) -> None:
        import ollama

        self.inner = ollama.Client()

    def client(self, model: str, logger: CallLogger) -> ModelClient:
        from harness.client import OllamaClient

        return OllamaClient(model, logger=logger, backend=self.inner)

    def model_info(self, model: str) -> dict[str, Any]:
        try:
            for m in self.inner.list().models:
                if m.model == model:
                    return {"digest": m.digest, "size": m.size}
        except Exception as e:  # informational only
            return {"info_error": str(e)[:200]}
        return {"info_error": "model not found in `ollama list`"}

    def release(self, model: str) -> None:
        try:
            self.inner.generate(model=model, prompt="", keep_alive=0)
        except Exception:
            pass


# --- run ------------------------------------------------------------------------------


class TooManyErrors(RuntimeError):
    pass


def run(
    cfg: dict[str, Any],
    tasks: list[Task],
    out: Path,
    backend: Backend,
    *,
    sandbox: Callable[..., Any] = run_python,
    log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True),
) -> dict[str, int]:
    """Run every missing (model, harness, task, sample). Returns counts: done, skipped, errors."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    runs_path = out / "runs.jsonl"
    done = {run_key(r) for r in read_runs(runs_path) if not (cfg["retry_errors"] and r.get("error"))}
    done |= {run_key(r) for r in reused_runs(cfg) if not r.get("error")}
    logger = CallLogger(out / "calls.jsonl")
    genotypes = {h: sampled_genotype(h, float(cfg["temperature"]), cfg["harness_files"]) for h in cfg["harnesses"]}
    n_samples = int(cfg["n_samples"])
    stats = {"done": 0, "skipped": 0, "errors": 0}
    consecutive_errors = 0

    with runs_path.open("a", encoding="utf-8") as runs_f:
        for model in cfg["models"]:
            todo = [(t, h, s) for t in tasks for h in cfg["harnesses"] for s in range(n_samples)
                    if (model, h, t.id, s) not in done]
            total = len(tasks) * len(cfg["harnesses"]) * n_samples
            stats["skipped"] += total - len(todo)
            if not todo:
                log(f"[{model}] complete ({total} runs), skipping")
                continue
            info = backend.model_info(model)
            with (out / "models.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"model": model, "started": utc_now(), "todo": len(todo), **info}) + "\n")
            log(f"[{model}] {len(todo)} of {total} runs to do {info}")
            client = backend.client(model, logger)
            t_model = time.perf_counter()
            try:
                for i, (task, harness, sample) in enumerate(todo, 1):
                    seed = sample_seed(cfg, sample)
                    ctx = {"run": cfg["name"], "model": model, "harness": harness,
                           "task_id": task.id, "sample": sample}
                    t0 = time.perf_counter()
                    error = None
                    try:
                        res = run_harness(genotypes[harness], task.problem(), client,
                                          sandbox=sandbox, seed=seed, context=ctx)
                        ok = score(task, res.answer)
                        cost = {"calls": res.calls, "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens,
                                "sandbox_runs": res.sandbox_runs,
                                "budget_exhausted": res.budget_exhausted}
                        answer, trace = res.answer, res.trace
                        consecutive_errors = 0
                    except Exception as e:  # a failed model call ends this run; it counts as wrong
                        ok, answer, trace = False, "", []
                        cost = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                "sandbox_runs": 0, "budget_exhausted": False}
                        error = f"{type(e).__name__}: {str(e)[:300]}"
                        stats["errors"] += 1
                        consecutive_errors += 1
                    rec = {"model": model, "harness": harness, "task_id": task.id, "sample": sample,
                           "seed": seed, "temperature": cfg["temperature"], "correct": bool(ok),
                           "answer": answer, **cost, "time_s": time.perf_counter() - t0,
                           "error": error, "timestamp": utc_now(), "trace": trace}
                    runs_f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    runs_f.flush()
                    stats["done"] += 1
                    if error:
                        log(f"[{model}] {harness} {task.id} s{sample}: {error}")
                    if consecutive_errors >= int(cfg["max_consecutive_errors"]):
                        raise TooManyErrors(f"{consecutive_errors} failed runs in a row; last: {error}")
                    if i % 50 == 0 or i == len(todo):
                        el = time.perf_counter() - t_model
                        eta = el / i * (len(todo) - i)
                        log(f"[{model}] {i}/{len(todo)} runs, {el / 3600:.2f} h, ETA {eta / 3600:.2f} h")
            finally:
                backend.release(model)
    return stats


# --- analyze --------------------------------------------------------------------------


def rescore(runs: list[dict[str, Any]], tasks: Iterable[Task]) -> list[dict[str, Any]]:
    """Re-score every run from its stored answer text with the current scorer, in place.

    The stored `correct` is what the scorer said when the run was made; a later scorer
    fix would otherwise not reach the analysis. Each run keeps it as `stored_correct`.
    Runs whose task is not in `tasks` keep their stored value. Returns one row per
    (model, harness): runs, stored and rescored correct counts, wrong->right,
    right->wrong, unscored.
    """
    by_id = {t.id: t for t in tasks}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for r in runs:
        row = rows.setdefault((r["model"], r["harness"]), {
            "model": r["model"], "harness": r["harness"], "runs": 0, "stored": 0, "rescored": 0,
            "to_correct": 0, "to_wrong": 0, "unscored": 0})
        stored = bool(r["correct"])
        r["stored_correct"] = stored
        task = by_id.get(r["task_id"])
        if task is None:
            row["unscored"] += 1
        else:
            r["correct"] = bool(score(task, r.get("answer") or ""))
        row["runs"] += 1
        row["stored"] += stored
        row["rescored"] += r["correct"]
        row["to_correct"] += r["correct"] and not stored
        row["to_wrong"] += stored and not r["correct"]
    return list(rows.values())


def analyze(cfg: dict[str, Any], out: Path, *, runs: list[dict[str, Any]] | None = None,
            tasks: Iterable[Task] | None = None, use_stored: bool = False) -> list[dict[str, Any]]:
    """Summary table (CSV + markdown) and the accuracy-vs-cost plot from runs.jsonl.

    Correctness is re-scored from each run's answer text with the current scorer
    (`rescore`; tasks default to the configured split) unless `use_stored`.
    """
    runs = all_runs(cfg, out) if runs is None else runs
    models, harnesses = list(cfg["models"]), list(cfg["harnesses"])
    runs = [r for r in runs if r["model"] in models and r["harness"] in harnesses]
    if not runs:
        raise SystemExit(f"no runs for the configured models/harnesses in {out / 'runs.jsonl'}")
    changes: list[dict[str, Any]] = []
    if not use_stored:
        if tasks is None:
            tasks = load_split(cfg["dataset"], cfg["split"])
        order_mh = {(m, h): (i, j) for i, m in enumerate(models) for j, h in enumerate(harnesses)}
        changes = sorted(rescore(runs, tasks), key=lambda c: order_mh[(c["model"], c["harness"])])
    for r in runs:
        r["tokens"] = r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
    bs = cfg["bootstrap"]
    ks = [int(k) for k in cfg["ks"]]
    rows = summarize(runs, ks=ks, B=int(bs["B"]), alpha=float(bs["alpha"]), seed=int(bs["seed"]))
    order = {(m, h): (i, j) for i, m in enumerate(models) for j, h in enumerate(harnesses)}
    rows.sort(key=lambda r: order[(r["model"], r["harness"])])
    errors: dict[tuple, int] = {}
    for r in runs:
        errors[(r["model"], r["harness"])] = errors.get((r["model"], r["harness"]), 0) + bool(r.get("error"))
    for row in rows:
        row["errors"] = errors.get((row["model"], row["harness"]), 0)

    write_csv(rows, ks, out / "summary.csv")
    effects = harness_effects(runs, rows, bs)
    diffs = contrasts(runs, rows, cfg)
    write_markdown(rows, ks, effects, cfg, out / "summary.md", changes=changes, use_stored=use_stored,
                   contrast_rows=diffs)
    plot_acc_vs_cost(rows, models, harnesses, out / "acc_vs_cost.png", title=cfg["name"])
    return rows


def harness_effects(runs: list[dict[str, Any]], rows: list[dict[str, Any]], bs: dict[str, Any]) -> list[dict[str, Any]]:
    """Per model: best minus worst harness in pass@1, paired bootstrap over common tasks."""
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mrows = [r for r in rows if r["model"] == model]
        if len(mrows) < 2:
            continue
        best = max(mrows, key=lambda r: r["pass@1"])
        worst = min(mrows, key=lambda r: r["pass@1"])
        per = {}
        for h in (best["harness"], worst["harness"]):
            per[h] = per_task_pass_at_k(task_counts(r for r in runs if r["model"] == model and r["harness"] == h), 1)
        common = sorted(set(per[best["harness"]]) & set(per[worst["harness"]]))
        a = [per[best["harness"]][t] for t in common]
        b = [per[worst["harness"]][t] for t in common]
        d, lo, hi = paired_bootstrap_diff(a, b, B=int(bs["B"]), alpha=float(bs["alpha"]), seed=int(bs["seed"]))
        out.append({"model": model, "best": best["harness"], "worst": worst["harness"],
                    "diff": d, "lo": lo, "hi": hi, "tasks": len(common)})
    return out


def contrasts(runs: list[dict[str, Any]], rows: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Per model and configured pair (a, b): pass@1 of a minus b, paired bootstrap over common tasks.

    b = "best_handmade" picks the hand-made baseline with the highest pass@1 on that model
    (chosen on test, so the contrast is conservative for a).
    """
    bs = cfg["bootstrap"]
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mrows = {r["harness"]: r for r in rows if r["model"] == model}
        for a, b in cfg.get("contrasts") or []:
            if b == BEST_HANDMADE:
                hand = [mrows[h] for h in NAMES if h in mrows]
                if not hand:
                    continue
                b = max(hand, key=lambda r: r["pass@1"])["harness"]
            if a not in mrows or b not in mrows or a == b:
                continue
            per = {h: per_task_pass_at_k(task_counts(r for r in runs if r["model"] == model and r["harness"] == h), 1)
                   for h in (a, b)}
            common = sorted(set(per[a]) & set(per[b]))
            d, lo, hi = paired_bootstrap_diff([per[a][t] for t in common], [per[b][t] for t in common],
                                              B=int(bs["B"]), alpha=float(bs["alpha"]), seed=int(bs["seed"]))
            out.append({"model": model, "a": a, "b": b, "diff": d, "lo": lo, "hi": hi, "tasks": len(common),
                        "calls_a": mrows[a]["mean_calls"], "calls_b": mrows[b]["mean_calls"]})
    return out


CSV_COST = ["mean_calls", "mean_prompt_tokens", "mean_completion_tokens", "mean_tokens",
            "mean_sandbox_runs", "mean_time_s", "total_time_s"]


def write_csv(rows: list[dict[str, Any]], ks: list[int], path: Path) -> None:
    cols = ["model", "harness", "tasks", "samples_min", "samples_max", "runs", "errors"]
    for k in ks:
        cols += [f"pass@{k}", f"pass@{k}_lo", f"pass@{k}_hi", f"pass@{k}_tasks"]
    cols += CSV_COST
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in cols])


def _fmt(v: Any) -> Any:
    return f"{v:.4f}" if isinstance(v, float) else v


def rescore_lines(changes: list[dict[str, Any]], use_stored: bool = False) -> list[str]:
    """Markdown section: stored vs re-scored correctness per (model, harness)."""
    if use_stored:
        return ["## Scoring", "", "Correctness as stored in runs.jsonl at run time (`--stored-correct`)."]
    lines = ["## Re-scoring", "",
             "Correctness is re-scored from each run's stored answer text with the current "
             "`eval.score`; the run-time value is ignored. Accuracy = mean over runs.", "",
             "| Model | Harness | Runs | Stored acc | Re-scored acc | Wrong→right | Right→wrong |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for c in changes:
        lines.append(f"| {c['model']} | {c['harness']} | {c['runs']} | {c['stored'] / c['runs']:.3f} | "
                     f"{c['rescored'] / c['runs']:.3f} | {c['to_correct']} | {c['to_wrong']} |")
    changed = sum(c["to_correct"] + c["to_wrong"] for c in changes)
    unscored = sum(c["unscored"] for c in changes)
    lines += ["", f"{changed} of {sum(c['runs'] for c in changes)} runs changed."
              + (f" {unscored} runs had no task in the split and kept their stored value." if unscored else "")]
    return lines


def write_markdown(rows, ks, effects, cfg, path: Path, *, changes=(), use_stored: bool = False,
                   contrast_rows=()) -> None:
    alpha = float(cfg["bootstrap"]["alpha"])
    ci = f"{round(100 * (1 - alpha))}% CI"
    lines = [
        f"# {cfg['name']}: harnesses on {cfg['dataset']}/{cfg['split']}",
        "",
        f"n = {cfg['n_samples']} samples per task at T = {cfg['temperature']} "
        f"(seed = {cfg['seed_base']} + sample x {cfg['seed_stride']}). pass@k: unbiased estimator, "
        f"mean over tasks; {ci}: percentile bootstrap over tasks (B = {cfg['bootstrap']['B']}). "
        "Cost: mean per run (one harness on one task, one sample); tokens = prompt + generated; "
        "time = wall clock, sandbox included.",
        "",
        "**Caveat:** " + TEMPERATURE_CAVEAT.format(t=cfg["temperature"]),
        "",
    ]
    head = "| Model | Harness | Tasks |" + "".join(f" pass@{k} [{ci}] |" for k in ks) + \
        " Calls | Tokens | Gen tok | Time (s) | Errors |"
    lines += [head, "|" + "---|" * 3 + "---:|" * (len(ks) + 5)]
    for r in rows:
        cells = [r["model"], r["harness"], str(r["tasks"])]
        cells += [f"{r[f'pass@{k}']:.3f} [{r[f'pass@{k}_lo']:.3f}, {r[f'pass@{k}_hi']:.3f}]" for k in ks]
        cells += [f"{r['mean_calls']:.2f}", f"{r['mean_tokens']:.0f}", f"{r['mean_completion_tokens']:.0f}",
                  f"{r['mean_time_s']:.1f}", str(r["errors"])]
        lines.append("| " + " | ".join(cells) + " |")
    incomplete = [r for r in rows if r["samples_min"] < int(cfg["n_samples"])]
    if incomplete:
        lines += ["", f"Incomplete: {len(incomplete)} rows have tasks with fewer than {cfg['n_samples']} samples "
                  "(pass@k uses only tasks with at least k samples)."]
    if effects:
        lines += ["", f"## Harness effect per model (pass@1, best minus worst, paired bootstrap {ci})", "",
                  "| Model | Best | Worst | Difference [CI] | Tasks |", "|---|---|---|---:|---:|"]
        for e in effects:
            lines.append(f"| {e['model']} | {e['best']} | {e['worst']} | "
                         f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] | {e['tasks']} |")
    if contrast_rows:
        lines += ["", f"## Contrasts (pass@1, a minus b, paired bootstrap {ci})", "",
                  "| Model | a | b | Difference [CI] | Calls a | Calls b | Tasks |", "|---|---|---|---:|---:|---:|---:|"]
        for c in contrast_rows:
            lines.append(f"| {c['model']} | {c['a']} | {c['b']} | {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] | "
                         f"{c['calls_a']:.2f} | {c['calls_b']:.2f} | {c['tasks']} |")
    if cfg.get("harness_files"):
        lines += ["", "## Harness files", ""] + [f"- {h}: `{p}`" for h, p in cfg["harness_files"].items()]
    if cfg.get("reuse_runs"):
        lines += ["", "Runs reused from: " + ", ".join(f"`{p}`" for p in cfg["reuse_runs"])]
    lines += [""] + rescore_lines(list(changes), use_stored)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def plot_acc_vs_cost(rows, models, harnesses, path: Path, title: str = "rq1") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = plt.get_cmap("tab10").colors
    cmap = {m: colours[i % 10] for i, m in enumerate(models)}
    mmap = {h: MARKERS[i % len(MARKERS)] for i, h in enumerate(harnesses)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (x_key, x_label, log) in zip(axes, [("mean_calls", "mean model calls per run", False),
                                               ("mean_tokens", "mean tokens per run (prompt + generated)", True)]):
        for r in rows:
            y, lo, hi = r["pass@1"], r["pass@1_lo"], r["pass@1_hi"]
            ax.errorbar(r[x_key], y, yerr=[[y - lo], [hi - y]], fmt=mmap[r["harness"]],
                        color=cmap[r["model"]], ms=7, capsize=3, alpha=0.9)
        ax.set_xlabel(x_label)
        if log:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    top = max([r["pass@1_hi"] for r in rows] + [0.0])
    axes[0].set_ylim(-0.02, min(1.02, top + 0.08))
    axes[0].set_ylabel("pass@1 (95% bootstrap CI over tasks)")
    handles = [Line2D([], [], color=cmap[m], marker="o", ls="", label=m) for m in models]
    handles += [Line2D([], [], color="0.3", marker=mmap[h], ls="", label=h) for h in harnesses]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle(f"{title}: accuracy vs cost per harness")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- CLI ------------------------------------------------------------------------------


def main(argv: list[str] | None = None, *, backend: Backend | None = None,
         tasks: Iterable[Task] | None = None, sandbox: Callable[..., Any] = run_python) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?", default=ROOT / "experiments" / "rq1.yaml")
    ap.add_argument("--analyze", action="store_true", help="only build the summary and plot from runs.jsonl")
    ap.add_argument("--stored-correct", action="store_true",
                    help="with --analyze: use the run-time `correct` field instead of re-scoring the answers")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N tasks of the split")
    ap.add_argument("--models", nargs="*", default=None, help="override the config's model list")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: config out_dir)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.models:
        cfg["models"] = args.models
    out = args.out or ROOT / cfg["out_dir"]

    if args.analyze:
        rows = analyze(cfg, out, tasks=tasks, use_stored=args.stored_correct)
        print((out / "summary.md").read_text(encoding="utf-8"))
        print("Caveat: " + TEMPERATURE_CAVEAT.format(t=cfg["temperature"]))
        print(f"wrote {out / 'summary.csv'}, {out / 'summary.md'}, {out / 'acc_vs_cost.png'} ({len(rows)} rows)")
        return 0

    task_list = list(tasks) if tasks is not None else load_split(cfg["dataset"], cfg["split"])
    if args.limit is not None:
        task_list = task_list[: args.limit]
    if backend is None:
        backend = OllamaBackend()
    stats = run(cfg, task_list, out, backend, sandbox=sandbox)
    print(f"done={stats['done']} skipped={stats['skipped']} errors={stats['errors']} logs={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
