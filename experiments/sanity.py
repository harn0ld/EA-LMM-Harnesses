"""Sanity check: run every baseline harness on a few GSM-Hard *search* tasks.

    uv run python experiments/sanity.py                       # qwen3:1.7b, 5 tasks
    uv run python experiments/sanity.py --model qwen3:0.6b --n 3 --only cot pot

Real Ollama calls. Writes to results/sanity/<timestamp>/:
  calls.jsonl  one line per model call (OllamaClient logger)
  runs.jsonl   one line per (harness, task): answer, correct, cost, trace
and prints a per-harness table (correct/n, mean calls, mean tokens, mean time).
Uses the search split only: never tune prompts on val or test.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from eval import load_split, score
from harness import run_harness
from harness.baselines import NAMES, load
from harness.calllog import CallLogger
from harness.client import OllamaClient

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--n", type=int, default=5, help="number of search tasks (first n)")
    ap.add_argument("--only", nargs="*", default=None, help="harness names (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    names = args.only or list(NAMES)
    tasks = load_split("gsm_hard", "search")[: args.n]
    out = args.out or ROOT / "results" / "sanity" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(args.model, logger=CallLogger(out / "calls.jsonl"))

    rows = []
    with (out / "runs.jsonl").open("a", encoding="utf-8") as runs:
        for name in names:
            g = load(name)
            stats = {"correct": 0, "calls": 0, "tokens": 0, "time": 0.0, "no_answer": 0}
            for task in tasks:
                res = run_harness(g, task.problem(), client, seed=args.seed,
                                  context={"run": "sanity", "model": args.model})
                ok = score(task, res.answer)
                stats["correct"] += ok
                stats["calls"] += res.calls
                stats["tokens"] += res.total_tokens
                stats["time"] += res.latency_s
                stats["no_answer"] += "final answer" not in res.answer.lower()
                runs.write(json.dumps({"harness": name, "model": args.model, "task_id": task.id,
                                       "correct": ok, **res.to_dict()}, ensure_ascii=False) + "\n")
                runs.flush()
                print(f"  {name:17s} {task.id:12s} ok={int(ok)} calls={res.calls} "
                      f"tok={res.total_tokens} {res.latency_s:.1f}s", file=sys.stderr)
            n = len(tasks)
            rows.append((name, stats["correct"], n, stats["calls"] / n, stats["tokens"] / n,
                         stats["time"] / n, stats["no_answer"]))

    print(f"\nmodel={args.model}  tasks=gsm_hard/search[:{len(tasks)}]  logs={out}")
    print(f"{'harness':17s} {'correct':>8s} {'calls':>6s} {'tokens':>7s} {'time_s':>7s} {'no_marker':>9s}")
    for name, c, n, calls, tok, t, miss in rows:
        print(f"{name:17s} {f'{c}/{n}':>8s} {calls:6.1f} {tok:7.0f} {t:7.1f} {miss:9d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
