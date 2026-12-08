"""Throughput of the executor models on a realistic workload (issue #7).

    uv run python experiments/throughput.py                         # all four models
    uv run python experiments/throughput.py --models qwen3:1.7b --budget-s 120

For each model:
  1. unload everything, then time a cold load (Ollama `load_duration`);
  2. run the six baseline harnesses on GSM-Hard *search* tasks, task-major
     (task 1 x all harnesses, task 2 x all harnesses, ...), until the
     per-model wall-clock budget runs out, so every harness gets the same tasks;
  3. record Ollama's own timings per call (prompt eval and generation durations).

Writes results/throughput/<timestamp>/:
  calls.jsonl     one line per model call (CallLogger, with Ollama timings)  [not in git]
  runs.jsonl      one line per (model, harness, task)                        [not in git]
  summary.json    per model: load time, calls/s, prompt tok/s, gen tok/s; per harness means
  summary.csv     the same per (model, harness) as a flat table
Uses the search split only.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from eval import load_split, score
from harness import run_harness
from harness.baselines import NAMES, load
from harness.calllog import CallLogger
from harness.client import OllamaClient

ROOT = Path(__file__).resolve().parents[1]
# 4B: the instruct-2507 build. The plain `qwen3:4b` tag is Qwen3-4B-Thinking-2507 (thinking-only,
# ignores think=False); see experiments/budget_m2.md, section 1.
DEFAULT_MODELS = ("qwen3:0.6b", "qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b")
NS = 1e9


class TimingBackend:
    """Wraps `ollama.Client` and keeps Ollama's per-call timings (nanoseconds)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.records: list[dict[str, float]] = []

    def chat(self, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            resp = self.inner.chat(**kwargs)
        except Exception as e:  # e.g. Ollama 500 "token repeat limit reached"; OllamaClient retries
            self.records.append({"prompt_tokens": 0, "gen_tokens": 0, "prompt_s": 0.0, "gen_s": 0.0,
                                 "load_s": 0.0, "total_s": time.perf_counter() - t0,
                                 "error": str(e)[:200]})
            raise
        g = (lambda k: getattr(resp, k, None) or 0)
        self.records.append({
            "prompt_tokens": g("prompt_eval_count"),
            "gen_tokens": g("eval_count"),
            "prompt_s": g("prompt_eval_duration") / NS,
            "gen_s": g("eval_duration") / NS,
            "load_s": g("load_duration") / NS,
            "total_s": g("total_duration") / NS,
        })
        return resp


def cold_load(inner: Any, model: str) -> float:
    """Unload `model`, then time a one-token request; returns Ollama load_duration in s."""
    try:
        inner.generate(model=model, prompt="", keep_alive=0)  # unload
    except Exception:
        pass
    time.sleep(1.0)
    t0 = time.perf_counter()
    resp = inner.chat(model=model, messages=[{"role": "user", "content": "Hi"}],
                      think=False, options={"num_predict": 1})
    wall = time.perf_counter() - t0
    load = (getattr(resp, "load_duration", None) or 0) / NS
    return load or wall


def unload(inner: Any, model: str) -> None:
    try:
        inner.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass


def measure(model: str, tasks, budget_s: float, out: Path, runs_f) -> dict[str, Any]:
    import ollama

    inner = ollama.Client()
    load_s = cold_load(inner, model)
    print(f"[{model}] cold load {load_s:.1f}s", file=sys.stderr)

    backend = TimingBackend(inner)
    client = OllamaClient(model, logger=CallLogger(out / "calls.jsonl"), backend=backend)
    genotypes = {name: load(name) for name in NAMES}
    per = {name: {"n": 0, "correct": 0, "calls": 0, "prompt_tokens": 0, "gen_tokens": 0,
                  "time_s": 0.0, "sandbox_runs": 0, "errors": 0} for name in NAMES}

    start = time.perf_counter()
    tasks_done = 0
    for task in tasks:
        if time.perf_counter() - start > budget_s:
            break
        for name, g in genotypes.items():
            i0, t0 = len(backend.records), time.perf_counter()
            # OllamaClient retries transient errors and, if they persist, returns an
            # empty reply with `error` set; the harness treats it as a failed attempt.
            res = run_harness(g, task.problem(), client, seed=0,
                              context={"run": "throughput", "model": model, "harness": name,
                                       "task_id": task.id})
            ok, sandbox_runs = score(task, res.answer), res.sandbox_runs
            error = next((e["error"] for e in res.trace if e.get("error")), None)
            dt = time.perf_counter() - t0
            rs = backend.records[i0:]
            s = per[name]
            s["n"] += 1
            s["correct"] += int(ok)
            s["calls"] += len(rs)
            s["prompt_tokens"] += sum(r["prompt_tokens"] for r in rs)
            s["gen_tokens"] += sum(r["gen_tokens"] for r in rs)
            s["time_s"] += dt
            s["sandbox_runs"] += sandbox_runs
            s["errors"] += error is not None
            runs_f.write(json.dumps({"model": model, "harness": name, "task_id": task.id,
                                     "correct": ok, "calls": len(rs),
                                     "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
                                     "gen_tokens": sum(r["gen_tokens"] for r in rs),
                                     "sandbox_runs": sandbox_runs, "time_s": dt,
                                     "error": error}) + "\n")
            runs_f.flush()
        tasks_done += 1
        print(f"[{model}] task {tasks_done} done, {time.perf_counter() - start:.0f}s", file=sys.stderr)
    wall = time.perf_counter() - start
    unload(inner, model)

    recs = backend.records
    n_calls = len(recs)
    p_tok = sum(r["prompt_tokens"] for r in recs)
    g_tok = sum(r["gen_tokens"] for r in recs)
    p_s = sum(r["prompt_s"] for r in recs)
    g_s = sum(r["gen_s"] for r in recs)
    harnesses = {}
    for name, s in per.items():
        n = max(s["n"], 1)
        harnesses[name] = {
            "tasks": s["n"],
            "accuracy": s["correct"] / n,
            "calls_per_task": s["calls"] / n,
            "prompt_tokens_per_task": s["prompt_tokens"] / n,
            "gen_tokens_per_task": s["gen_tokens"] / n,
            "tokens_per_task": (s["prompt_tokens"] + s["gen_tokens"]) / n,
            "sandbox_runs_per_task": s["sandbox_runs"] / n,
            "time_s_per_task": s["time_s"] / n,
            "errors": s["errors"],
        }
    return {
        "model": model,
        "cold_load_s": load_s,
        "tasks": tasks_done,
        "wall_s": wall,
        "calls": n_calls,
        "failed_calls": sum(1 for r in recs if "error" in r),
        "calls_per_s": n_calls / wall if wall else 0.0,
        "prompt_tokens": p_tok,
        "gen_tokens": g_tok,
        "prompt_tok_per_s": p_tok / p_s if p_s else 0.0,
        "gen_tok_per_s": g_tok / g_s if g_s else 0.0,
        "mean_call_s": statistics.mean(r["total_s"] for r in recs) if recs else 0.0,
        "mean_gen_tokens_per_call": g_tok / n_calls if n_calls else 0.0,
        "mean_prompt_tokens_per_call": p_tok / n_calls if n_calls else 0.0,
        # time spent outside Ollama (sandbox, Python, HTTP) as a share of wall time
        "overhead_share": max(0.0, 1 - sum(r["total_s"] for r in recs) / wall) if wall else 0.0,
        "harnesses": harnesses,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    ap.add_argument("--budget-s", type=float, nargs="*", default=[300, 420, 540, 600],
                    help="wall-clock budget per model (one value, or one per model)")
    ap.add_argument("--max-tasks", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    budgets = args.budget_s if len(args.budget_s) == len(args.models) else [args.budget_s[0]] * len(args.models)
    tasks = load_split("gsm_hard", "search")[: args.max_tasks]
    out = args.out or ROOT / "results" / "throughput" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    summary = {"split": "gsm_hard/search", "harnesses": list(NAMES), "models": []}
    with (out / "runs.jsonl").open("a", encoding="utf-8") as runs_f:
        for model, budget in zip(args.models, budgets):
            summary["models"].append(measure(model, tasks, budget, out, runs_f))
            (out / "summary.json").write_text(json.dumps(summary, indent=2))

    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "cold_load_s", "calls_per_s", "prompt_tok_per_s", "gen_tok_per_s",
                    "harness", "tasks", "accuracy", "calls_per_task", "prompt_tokens_per_task",
                    "gen_tokens_per_task", "time_s_per_task"])
        for m in summary["models"]:
            for h, r in m["harnesses"].items():
                w.writerow([m["model"], f"{m['cold_load_s']:.2f}", f"{m['calls_per_s']:.3f}",
                            f"{m['prompt_tok_per_s']:.0f}", f"{m['gen_tok_per_s']:.1f}", h, r["tasks"],
                            f"{r['accuracy']:.3f}", f"{r['calls_per_task']:.2f}",
                            f"{r['prompt_tokens_per_task']:.0f}", f"{r['gen_tokens_per_task']:.0f}",
                            f"{r['time_s_per_task']:.2f}"])

    print(f"\nlogs={out}")
    print(f"{'model':12s} {'load_s':>6s} {'calls/s':>7s} {'pp tok/s':>8s} {'gen tok/s':>9s} {'tasks':>5s}")
    for m in summary["models"]:
        print(f"{m['model']:12s} {m['cold_load_s']:6.1f} {m['calls_per_s']:7.2f} "
              f"{m['prompt_tok_per_s']:8.0f} {m['gen_tok_per_s']:9.1f} {m['tasks']:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
