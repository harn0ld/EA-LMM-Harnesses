"""Run NSGA-II harness evolution from a YAML config (see experiments/pilot_1.7b.yaml).

    uv run python experiments/evolve.py experiments/pilot_1.7b.yaml
    uv run python experiments/evolve.py experiments/pilot_1.7b.yaml --resume results/evolve/<run_id>
    uv run python experiments/evolve.py --plot results/evolve/<run_id>     # redraw the fitness curve

Real Ollama calls (executor) and, if LLM operators have a non-zero probability,
real Claude API calls (mutator). The Claude spend is capped per run
(`claude.run_cap_usd`, default $3) and globally ($30, `evo.budget`).

Writes to results/evolve/<run_id>/:
  config.yaml          the resolved config
  calls.jsonl          every executor (Ollama) call
  mutator_calls.jsonl  every Claude call (with cost)
  evaluations.jsonl    one line per (genotype, task) run
  generations.jsonl    one line per generation (population, objectives, ranks, operators, spend)
  final.json, best.yaml, fitness_curve.png, checkpoint.pkl
Uses the search split for evolution and the val split for the final choice; never test.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from eval import load_split
from evo.nsga2 import NSGA2, Evaluator, NSGA2Config, plot_fitness
from harness.baselines import load_all
from harness.calllog import CallLogger

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_CAP_USD = 3.0

DEFAULTS: dict[str, Any] = {
    "name": "evolve",
    "model": "qwen3:1.7b",
    "dataset": "gsm_hard",
    "out_dir": "results/evolve",
    "claude": {"model": None, "run_cap_usd": DEFAULT_RUN_CAP_USD, "max_tokens": 4096, "max_attempts": 3},
}


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    merged = {**DEFAULTS, **cfg}
    merged["claude"] = {**DEFAULTS["claude"], **(cfg.get("claude") or {})}
    return merged


def nsga2_config(cfg: dict[str, Any]) -> NSGA2Config:
    fields = NSGA2Config.__dataclass_fields__
    return NSGA2Config(**{k: v for k, v in cfg.items() if k in fields})


def uses_llm(ncfg: NSGA2Config) -> bool:
    return any(ncfg.operator_probs.get(k, 0) > 0 for k in ("llm_mutation", "llm_crossover"))


def build_llm_ops(cfg: dict[str, Any], run_id: str, out: Path, *, backend: Any = None):
    """Budget-guarded Claude client + LLM operators. Returns (llm_ops, spend_fn)."""
    import dotenv

    dotenv.load_dotenv()  # ANTHROPIC_API_KEY; must happen before ClaudeClient is built
    from evo.budget import BudgetGuard
    from evo.claude import DEFAULT_MODEL, ClaudeClient
    from evo.llm_operators import LLMOperators

    ccfg = cfg["claude"]
    cap = ccfg.get("run_cap_usd")
    guard = BudgetGuard(run_cap_usd=DEFAULT_RUN_CAP_USD if cap is None else float(cap), run_id=run_id)
    client = ClaudeClient(
        budget=guard,
        model=ccfg.get("model") or DEFAULT_MODEL,
        logger=CallLogger(out / "mutator_calls.jsonl"),
        backend=backend,
        max_tokens=int(ccfg.get("max_tokens") or 4096),
    )
    ops = LLMOperators(client, rng=random.Random(0), max_attempts=int(ccfg.get("max_attempts") or 3),
                       max_tokens=int(ccfg.get("max_tokens") or 4096))

    def spend() -> float:
        return guard.ledger.summary().by_run.get(run_id, 0.0)

    return ops, spend


def run(
    cfg: dict[str, Any],
    out: Path,
    *,
    executor: Any = None,
    claude_backend: Any = None,
    search_tasks: list | None = None,
    val_tasks: list | None = None,
    sandbox: Any = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Build every component from `cfg` and run. Tests inject fakes via the keyword args."""
    out.mkdir(parents=True, exist_ok=True)
    run_id = out.name
    ncfg = nsga2_config(cfg)
    if not resume:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if executor is None:
        from harness.client import OllamaClient

        executor = OllamaClient(cfg["model"], logger=CallLogger(out / "calls.jsonl"))
    if search_tasks is None:
        search_tasks = load_split(cfg["dataset"], "search")
    if val_tasks is None:
        val_tasks = load_split(cfg["dataset"], "val")
    llm_ops, spend = (None, None)
    if uses_llm(ncfg):
        llm_ops, spend = build_llm_ops(cfg, run_id, out, backend=claude_backend)
    ev_kw = {"sandbox": sandbox} if sandbox is not None else {}
    evaluator = Evaluator(executor, seed=ncfg.seed, log_path=out / "evaluations.jsonl", run_id=run_id, **ev_kw)
    algo = NSGA2(ncfg, evaluator, search_tasks, val_tasks=val_tasks, seeds=load_all(), llm_ops=llm_ops,
                 out_dir=out, spend=spend, run_id=run_id,
                 log=lambda s: print(s, file=sys.stderr, flush=True))
    if resume:
        algo.resume()
    result = algo.run()
    plot_fitness(algo.gen_log, out / "fitness_curve.png")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", type=Path, help="YAML config in experiments/")
    ap.add_argument("--resume", type=Path, default=None, help="run directory to continue from its checkpoint")
    ap.add_argument("--plot", type=Path, default=None, help="only redraw the fitness curve of a run directory")
    args = ap.parse_args(argv)

    if args.plot:
        print(plot_fitness(args.plot / "generations.jsonl", args.plot / "fitness_curve.png"))
        return 0
    if args.resume:
        out = args.resume
        cfg = load_config(out / "config.yaml")
    else:
        if args.config is None:
            ap.error("a config file is required")
        cfg = load_config(args.config)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = ROOT / cfg["out_dir"] / f"{cfg['name']}-s{cfg.get('seed', 0)}-{stamp}"
    result = run(cfg, out, resume=args.resume is not None)
    best = result["best"]
    print(f"run: {out}")
    print(f"best: {best['id']} ({best['operator']}) search acc {best['accuracy']:.3f}"
          + (f", val acc {best['val']['accuracy']:.3f}" if best.get("val") else ""))
    for b in result.get("baselines", []):
        print(f"baseline {b['name']}: val acc {b['val']['accuracy']:.3f}")
    if result.get("best_baseline"):
        verdict = "beats" if result["beats_best_baseline"] else "does not beat"
        print(f"selected harness {verdict} the best hand-made baseline ({result['best_baseline']}) on val")
    print(f"claude spend: ${result['claude_spend_usd']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
