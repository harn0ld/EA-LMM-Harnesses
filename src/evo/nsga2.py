"""NSGA-II over harness genotypes: accuracy (max) x cost (min).

Deb et al. 2002 (fast non-dominated sort, crowding distance, (mu + lambda)
elitist selection), adapted to tree genotypes (see `docs/plan.md`):

- Objectives, both minimized internally: f1 = -accuracy on the search
  minibatch, f2 = cost per task (`cost_metric`, a `CostMetric`: mean model
  calls or mean tokens per task; any other value raises).
- Initial population: the hand-made baselines (`init="baselines"`, filled
  up with classical mutants if `pop_size` is larger) or random genotypes
  (`init="random"`).
- Variation: one operator per offspring, drawn from `operator_probs`
  (classical_mutation, classical_crossover, llm_mutation, llm_crossover).
  The LLM operators get failed traces from the parent's latest evaluation.
  When the Claude budget runs out (`BudgetExceeded`) the LLM operators are
  switched off for the rest of the run and classical ones are used instead.
- Fixed minibatch per generation (drawn from the search split). At the start
  of each generation the survivors (elite) are re-evaluated on the new
  minibatch, so parents and offspring are compared on the same tasks. The
  re-evaluation resamples: a survivor is scored on `elite_rounds` evaluation
  rounds per task (round r uses seed `seed + r * ROUND_SEED_STRIDE`, cached
  per (hash, task, round)) and its fitness is the mean over rounds, so a lucky
  draw does not keep an elite alive. Deterministic genotypes (every
  temperature 0) get one round only: resampling them would repeat the same
  greedy output. Offspring, tracking and val use round 0 only. Minibatch
  accuracy is therefore not comparable across generations; with `track_size > 0`
  every population member is also scored on one fixed tracking subset of the
  search split (reporting only, never used for selection).
- Constraint-domination (Deb 2002): a harness with accuracy 0 on the minibatch
  is infeasible and ranks behind every feasible one, so a cheap useless harness
  never holds the cost end of the front.
- Phenotypic duplicates (same final answers and calls on every minibatch task,
  e.g. genotypes that differ only in an unused parameter) are removed before
  environmental selection; they only fill slots if too few distinct ones exist.
- Fitness is cached per (genotype hash, task id, round): duplicates and
  repeated evaluations of the same round cost nothing.
- Population diversity: mean pairwise Jaccard distance between genotype
  feature sets (block paths and types, every parameter value; see
  `genotype_distance`), logged per generation and plotted.
- Final selection: the Pareto front (rank 0) of the last population is
  evaluated on the val split (`val_size` / `val_max_candidates` = None: all
  val tasks, whole front); the best val accuracy wins (ties: lower cost).
  The hand-made seed harnesses are evaluated on the same val tasks and listed
  next to it (`val_baselines`).

Outputs in `out_dir`:
  generations.jsonl   one record per generation (population genotypes,
                      objectives, front ranks, crowding, operator, parents,
                      offspring, Claude spend so far)
  evaluations.jsonl   one record per (genotype, task, round) actually run: run id,
                      individual id (`ind`), full genotype hash (`genotype_hash`),
                      task, round, phase, score, cost (calls, tokens)
  final.json, best.yaml   val results of the front and the selected harness
  checkpoint.pkl      state after the last finished generation (resume)

Model calls are logged by the clients' `CallLogger`s (see experiments/evolve.py).
Each executor call's `context` holds the same run / ind / genotype_hash / task /
round / phase keys, so calls.jsonl joins evaluations.jsonl on
(run, genotype_hash, task, round); its `genotype` key is the genotype name (= ind id).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import random
import time
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

from eval.scoring import score
from eval.tasks import Task
from evo.budget import BudgetExceeded
from evo.operators import (
    add_block,
    classical_mutation,
    mutate_params,
    new_block,
    subtree_crossover,
)
from harness.client import ModelClient
from harness.dsl import BLOCK_SCHEMAS, Genotype, iter_blocks, to_yaml, validate, with_defaults
from harness.interpreter import RunResult, answer_key, run_harness
from harness.sandbox import run_python
from harness.util import mean

OPERATORS = ("classical_mutation", "classical_crossover", "llm_mutation", "llm_crossover")
LLM_OPERATORS = ("llm_mutation", "llm_crossover")
# Round r of an evaluation runs with seed `seed + r * ROUND_SEED_STRIDE`; the interpreter
# adds the call index, so the stride must exceed any genotype's max_calls.
ROUND_SEED_STRIDE = 1000


class CostMetric(StrEnum):
    """The cost objective: mean model calls or mean tokens per task."""

    CALLS = "calls"
    TOKENS = "tokens"

    @classmethod
    def parse(cls, value: Any) -> "CostMetric":
        """The metric for `value`; raises ValueError for anything else (no fallback)."""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"cost_metric must be one of {[m.value for m in cls]}, got {value!r}") from None

    @property
    def field(self) -> str:
        """Name of the `Fitness` attribute / `Fitness.to_dict()` key."""
        return f"mean_{self.value}"


COST_METRICS = tuple(m.value for m in CostMetric)

# --- pure NSGA-II ----------------------------------------------------------------------


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """`a` dominates `b` (minimization): no worse in all, better in at least one."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def constrained_dominates(a: Sequence[float], b: Sequence[float], va: float = 0.0, vb: float = 0.0) -> bool:
    """Deb's constraint-domination: a feasible point (violation 0) dominates every
    infeasible one; of two infeasible points the smaller violation wins; two
    feasible points compare by `dominates`."""
    if va > 0 or vb > 0:
        return va < vb
    return dominates(a, b)


def non_dominated_sort(
    objectives: Sequence[Sequence[float]], violations: Sequence[float] | None = None
) -> list[list[int]]:
    """Fast non-dominated sort (constraint-domination if `violations` is given).
    Returns fronts as lists of indices, best first."""
    n = len(objectives)
    v = list(violations) if violations is not None else [0.0] * n
    dominated_by: list[list[int]] = [[] for _ in range(n)]  # S[p]
    count = [0] * n  # n[p]
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if constrained_dominates(objectives[p], objectives[q], v[p], v[q]):
                dominated_by[p].append(q)
            elif constrained_dominates(objectives[q], objectives[p], v[q], v[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objectives: Sequence[Sequence[float]], front: Sequence[int]) -> dict[int, float]:
    """Crowding distance of each index in `front` (boundary points get inf)."""
    dist = {p: 0.0 for p in front}
    if len(front) <= 2:
        return {p: math.inf for p in front}
    for m in range(len(objectives[front[0]])):
        order = sorted(front, key=lambda p: objectives[p][m])
        lo, hi = objectives[order[0]][m], objectives[order[-1]][m]
        dist[order[0]] = dist[order[-1]] = math.inf
        if hi == lo:
            continue
        for j in range(1, len(order) - 1):
            dist[order[j]] += (objectives[order[j + 1]][m] - objectives[order[j - 1]][m]) / (hi - lo)
    return dist


def rank_and_crowding(
    objectives: Sequence[Sequence[float]], violations: Sequence[float] | None = None
) -> tuple[list[int], list[float]]:
    """Front rank and crowding distance for every index."""
    rank = [0] * len(objectives)
    crowd = [0.0] * len(objectives)
    for r, front in enumerate(non_dominated_sort(objectives, violations)):
        for p, d in crowding_distance(objectives, front).items():
            rank[p], crowd[p] = r, d
    return rank, crowd


def select_survivors(
    objectives: Sequence[Sequence[float]], n: int, violations: Sequence[float] | None = None
) -> list[int]:
    """Elitist NSGA-II environmental selection of `n` indices."""
    chosen: list[int] = []
    for front in non_dominated_sort(objectives, violations):
        if len(chosen) + len(front) <= n:
            chosen += front
        else:
            dist = crowding_distance(objectives, front)
            chosen += sorted(front, key=lambda p: -dist[p])[: n - len(chosen)]
            break
    return chosen


def crowded_better(rank_a: int, crowd_a: float, rank_b: int, crowd_b: float) -> bool | None:
    """Crowded-comparison operator: True if a < b, False if b < a, None if tied."""
    if rank_a != rank_b:
        return rank_a < rank_b
    if crowd_a != crowd_b:
        return crowd_a > crowd_b
    return None


# --- genotypes -------------------------------------------------------------------------


def genotype_hash(genotype: Genotype) -> str:
    """Hash of the canonical JSON of the genotype with defaults filled in.

    The `name` is ignored: it does not change behaviour.
    """
    g = with_defaults(genotype)
    g.pop("name", None)
    blob = json.dumps(g, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def random_genotype(rng: random.Random, *, max_attempts: int = 50) -> Genotype:
    """A random valid genotype: a seq of 1-3 random leaves, maybe wrapped, params mutated."""
    for _ in range(max_attempts):
        steps = [new_block(rng) for _ in range(rng.randint(1, 3))]
        # A harness must produce a draft: start with a model block that answers.
        if steps[0]["type"] not in ("cot", "run_python"):
            steps.insert(0, new_block(rng, rng.choice(("cot", "run_python"))))
        g: Genotype = {"name": "random", "body": steps[0] if len(steps) == 1 else {"type": "seq", "steps": steps}}
        if rng.random() < 0.5:
            g = add_block(g, rng)
        g = mutate_params(g, rng, n=rng.randint(1, 3))
        if not validate(g):
            return g
    raise RuntimeError("could not draw a valid random genotype")


def is_stochastic(genotype: Genotype) -> bool:
    """True if any model call can run at a temperature above 0 (global, block or sample_n)."""
    g = with_defaults(genotype)
    if (g["params"].get("temperature") or 0) > 0:
        return True
    return any((b.get("temperature") or 0) > 0 for _, b in iter_blocks(g))


def _feature_value(v: Any) -> str:
    blob = json.dumps(v, sort_keys=True, ensure_ascii=False)
    return blob if len(blob) <= 40 else "#" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def genotype_features(genotype: Genotype) -> frozenset[str]:
    """Structural features: every block path with its type and every parameter value
    (global and per block, defaults filled in; long values such as prompts hashed)."""
    g = with_defaults(genotype)
    feats = {f"params.{k}={_feature_value(v)}" for k, v in g["params"].items()}
    for path, block in iter_blocks(g):
        feats.add(f"{path}:{block['type']}")
        for k, spec in BLOCK_SCHEMAS[block["type"]].items():
            if spec.kind not in ("block", "blocks"):
                feats.add(f"{path}.{k}={_feature_value(block.get(k))}")
    return frozenset(feats)


def genotype_distance(a: Genotype, b: Genotype) -> float:
    """Jaccard distance in [0, 1] between the `genotype_features` of two genotypes
    (0 = same tree and parameters; the `name` is ignored)."""
    fa, fb = genotype_features(a), genotype_features(b)
    union = fa | fb
    return 1.0 - len(fa & fb) / len(union) if union else 0.0


def mean_pairwise_distance(genotypes: Sequence[Genotype]) -> float:
    """Population diversity: mean `genotype_distance` over all pairs (0.0 below two)."""
    return mean(genotype_distance(a, b) for a, b in combinations(genotypes, 2))


# --- fitness ---------------------------------------------------------------------------


@dataclass
class TaskEval:
    correct: bool
    calls: int
    tokens: int
    latency_s: float
    run: RunResult | None = None  # kept only for wrong answers (failure traces)
    answer_key: str = ""  # normalized final answer (phenotype); "" in pre-fix checkpoints


def phenotype_signature(task_ids: Sequence[str], evals: Sequence[TaskEval]) -> str:
    """Behaviour on a task list: normalized final answer, correctness and calls per task.

    Two genotypes with the same signature are indistinguishable to selection
    (same objectives, same tasks solved, same answers): a phenotypic duplicate,
    e.g. a mutation of a parameter the harness never uses or of a block that
    `max_calls` never lets run.
    """
    rows = [[t, e.answer_key or (e.run.answer[-200:] if e.run is not None else ""), e.correct, e.calls]
            for t, e in zip(task_ids, evals)]
    return hashlib.sha256(json.dumps(rows, default=str).encode("utf-8")).hexdigest()


@dataclass
class Fitness:
    accuracy: float
    mean_calls: float
    mean_tokens: float
    mean_latency_s: float
    n_tasks: int
    phenotype: str = ""  # `phenotype_signature` on the evaluated tasks, round 0 ("" = unknown)
    rounds: int = 1  # evaluation rounds per task averaged into the means

    def cost(self, metric: CostMetric | str) -> float:
        return getattr(self, CostMetric.parse(metric).field)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "mean_calls": self.mean_calls,
            "mean_tokens": self.mean_tokens,
            "mean_latency_s": self.mean_latency_s,
            "n_tasks": self.n_tasks,
            "rounds": getattr(self, "rounds", 1),
        }


class Evaluator:
    """Runs genotypes on tasks with the executor client; caches per (hash, task id, round).

    The interpreter only gets `task.problem()`; scoring happens here. Round 0 is
    cached under (hash, task id) (the pre-round key, so old checkpoints resume),
    round r > 0 under (hash, task id, r).
    """

    def __init__(
        self,
        client: ModelClient,
        *,
        seed: int = 0,
        sandbox: Callable[..., Any] = run_python,
        log_path: str | Path | None = None,
        run_id: str | None = None,
    ) -> None:
        self.client = client
        self.seed = seed
        self.sandbox = sandbox
        self.log_path = Path(log_path) if log_path else None
        self.run_id = run_id
        self.cache: dict[tuple[str, str], TaskEval] = {}
        self.runs = 0  # harness runs actually executed (not cached)

    def evaluate(
        self,
        genotype: Genotype,
        tasks: Sequence[Task],
        *,
        context: dict[str, Any] | None = None,
        rounds: int = 1,
    ) -> tuple[Fitness, list[RunResult]]:
        """Fitness of `genotype` on `tasks` and the runs it got wrong.

        With `rounds > 1` (stochastic genotypes only) every task is run once per
        round with a different seed and the fitness is the mean over all runs;
        the phenotype signature uses round 0, so it stays comparable.
        """
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        h = genotype_hash(genotype)
        if rounds > 1 and not is_stochastic(genotype):
            rounds = 1
        by_round: list[list[TaskEval]] = []
        for r in range(rounds):
            evals: list[TaskEval] = []
            for task in tasks:
                key = (h, task.id) if r == 0 else (h, task.id, r)
                if key not in self.cache:
                    ctx = {"run": self.run_id, "genotype_hash": h, "task": task.id, "round": r, **(context or {})}
                    res = run_harness(genotype, task.problem(), self.client, sandbox=self.sandbox,
                                      seed=self.seed + r * ROUND_SEED_STRIDE, context=ctx)
                    ok = bool(score(task, res.answer))
                    akey = answer_key(res.answer)
                    self.cache[key] = TaskEval(ok, res.calls, res.total_tokens, res.latency_s,
                                               None if ok else res, "" if akey is None else str(akey))
                    self.runs += 1
                    self._log(ctx, ok, res)
                evals.append(self.cache[key])
            by_round.append(evals)
        every = [e for evals in by_round for e in evals]
        fit = Fitness(
            accuracy=mean(e.correct for e in every),
            mean_calls=mean(e.calls for e in every),
            mean_tokens=mean(e.tokens for e in every),
            mean_latency_s=mean(e.latency_s for e in every),
            n_tasks=len(tasks),
            phenotype=phenotype_signature([t.id for t in tasks], by_round[0]) if tasks else "",
            rounds=rounds,
        )
        return fit, [e.run for e in every if e.run is not None]

    def _log(self, ctx: dict[str, Any], ok: bool, res: RunResult) -> None:
        """One evaluations.jsonl record: ids (run, ind, genotype hash, task, round, phase),
        score and cost. Joins calls.jsonl on the same context keys."""
        if self.log_path is None:
            return
        rec = {**ctx, "correct": ok, "score": 1.0 if ok else 0.0,
               "calls": res.calls, "tokens": res.total_tokens,
               "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
               "latency_s": res.latency_s, "sandbox_runs": res.sandbox_runs,
               "budget_exhausted": res.budget_exhausted, "answer": res.answer[-500:]}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


# --- the algorithm ---------------------------------------------------------------------


@dataclass
class NSGA2Config:
    pop_size: int = 8
    generations: int = 5
    minibatch_size: int = 15
    seed: int = 0
    cost_metric: CostMetric = CostMetric.CALLS  # a string is parsed in __post_init__
    init: str = "baselines"  # "baselines" | "random"
    operator_probs: dict[str, float] = field(
        default_factory=lambda: {
            "classical_mutation": 0.35,
            "classical_crossover": 0.15,
            "llm_mutation": 0.35,
            "llm_crossover": 0.15,
        }
    )
    novelty_attempts: int = 5  # tries to get an offspring not already in P or Q
    val_size: int | None = None  # first n val tasks for final selection (None = all)
    val_max_candidates: int | None = None  # front members evaluated on val (None = all)
    val_baselines: bool = True  # also evaluate the seed (hand-made) harnesses on val, for comparison
    # Fixed tracking subset of the search split, drawn once per seed. Every population
    # member is also scored on it (cached; not used for selection) so the fitness curve
    # is comparable across generations. 0 = off.
    track_size: int = 0
    # Evaluation rounds per task for re-evaluated survivors (elite): a survivor gets
    # min(1 + generations survived, elite_rounds) rounds, i.e. a fresh resample per
    # re-evaluation up to this cap. 1 = no resampling (old behaviour).
    elite_rounds: int = 2

    def __post_init__(self) -> None:
        self.cost_metric = CostMetric.parse(self.cost_metric)
        if self.elite_rounds < 1:
            raise ValueError("elite_rounds must be >= 1")
        if self.init not in ("baselines", "random"):
            raise ValueError("init must be 'baselines' or 'random'")
        unknown = set(self.operator_probs) - set(OPERATORS)
        if unknown:
            raise ValueError(f"unknown operators {sorted(unknown)}; known: {OPERATORS}")
        if any(p < 0 for p in self.operator_probs.values()) or sum(self.operator_probs.values()) <= 0:
            raise ValueError("operator_probs must be non-negative with a positive sum")
        if self.track_size < 0:
            raise ValueError("track_size must be >= 0")
        if self.pop_size < 2 or self.generations < 0 or self.minibatch_size < 1:
            raise ValueError("need pop_size >= 2, generations >= 0, minibatch_size >= 1")


@dataclass
class Individual:
    id: str
    genotype: Genotype
    hash: str
    born: int
    operator: str  # "seed:<name>", "random", or the variation operator used
    parents: list[str] = field(default_factory=list)
    fitness: Fitness | None = None
    failures: list[RunResult] = field(default_factory=list)
    rank: int = 0
    crowding: float = 0.0
    track: Fitness | None = None  # on the fixed tracking subset (reporting only)

    def objectives(self, metric: CostMetric) -> tuple[float, float]:
        assert self.fitness is not None
        return (-self.fitness.accuracy, self.fitness.cost(metric))

    def violation(self) -> float:
        """Constraint violation: a harness that solves no minibatch task is infeasible.

        Otherwise a cheap useless harness (e.g. one that gives up at once) would sit
        on the cost end of the Pareto front forever."""
        assert self.fitness is not None
        return 1.0 if self.fitness.accuracy <= 0.0 else 0.0

    def to_log(self, metric: CostMetric) -> dict[str, Any]:
        fit = self.fitness
        return {
            "id": self.id,
            "hash": self.hash,
            "born": self.born,
            "operator": self.operator,
            "parents": self.parents,
            "accuracy": fit.accuracy if fit else None,
            "cost": fit.cost(metric) if fit else None,
            "fitness": fit.to_dict() if fit else None,
            "rank": self.rank,
            "crowding": None if math.isinf(self.crowding) else self.crowding,
            "feasible": fit.accuracy > 0.0 if fit else None,
            "phenotype": fit.phenotype[:12] if fit and fit.phenotype else None,
            "track_accuracy": self.track.accuracy if self.track else None,
            "genotype": self.genotype,
        }


class NSGA2:
    """One NSGA-II run. `llm_ops` is an `evo.llm_operators.LLMOperators` (or None:
    LLM operators are then disabled). `spend` returns the Claude spend so far (USD)."""

    def __init__(
        self,
        config: NSGA2Config,
        evaluator: Evaluator,
        search_tasks: Sequence[Task],
        *,
        val_tasks: Sequence[Task] = (),
        seeds: dict[str, Genotype] | None = None,
        llm_ops: Any | None = None,
        out_dir: str | Path,
        spend: Callable[[], float] | None = None,
        run_id: str | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.cfg = config
        self.evaluator = evaluator
        self.search_tasks = list(search_tasks)
        self.val_tasks = list(val_tasks)
        self.seeds = dict(seeds or {})
        self.llm_ops = llm_ops
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.spend = spend or (lambda: 0.0)
        self.run_id = run_id
        self.say = log
        self.rng = random.Random(config.seed)
        if llm_ops is not None:
            llm_ops.rng = self.rng  # one RNG for the whole run (checkpointed)
        self.llm_enabled = llm_ops is not None
        self.population: list[Individual] = []
        self.gen = -1  # last finished generation
        self.next_id = 0
        self.t0 = time.monotonic()
        # Own RNG: the tracking subset does not shift the main random stream and is
        # recomputed identically on resume.
        k = config.track_size
        track_rng = random.Random(f"track-{config.seed}")
        self.track_tasks: list[Task] = (
            [] if k <= 0 else list(self.search_tasks) if k >= len(self.search_tasks)
            else track_rng.sample(self.search_tasks, k)
        )

    # -- paths
    @property
    def gen_log(self) -> Path:
        return self.out_dir / "generations.jsonl"

    @property
    def checkpoint_path(self) -> Path:
        return self.out_dir / "checkpoint.pkl"

    # -- helpers
    def _new_id(self, gen: int) -> str:
        self.next_id += 1
        return f"g{gen}-{self.next_id}"

    def _individual(self, g: Genotype, gen: int, operator: str, parents: list[str]) -> Individual:
        g = copy.deepcopy(g)
        iid = self._new_id(gen)
        g["name"] = iid
        return Individual(iid, g, genotype_hash(g), gen, operator, parents)

    def _minibatch(self) -> list[Task]:
        k = self.cfg.minibatch_size
        if k >= len(self.search_tasks):
            return list(self.search_tasks)
        return self.rng.sample(self.search_tasks, k)

    def _evaluate(self, inds: Sequence[Individual], tasks: Sequence[Task], gen: int, phase: str,
                  *, elite: bool = False) -> None:
        for ind in inds:
            rounds = min(1 + gen - ind.born, self.cfg.elite_rounds) if elite else 1
            ind.fitness, ind.failures = self.evaluator.evaluate(
                ind.genotype, tasks, context={"gen": gen, "ind": ind.id, "phase": phase}, rounds=rounds
            )

    def _rank(self, inds: Sequence[Individual]) -> None:
        objs = [i.objectives(self.cfg.cost_metric) for i in inds]
        rank, crowd = rank_and_crowding(objs, [i.violation() for i in inds])
        for ind, r, c in zip(inds, rank, crowd):
            ind.rank, ind.crowding = r, c

    def _select(self, pool: Sequence[Individual]) -> list[Individual]:
        """Environmental selection with phenotypic-duplicate removal.

        Hash dedup misses genotypes that differ only in parts that never matter
        (an unused parameter, a block `max_calls` never reaches). Such duplicates
        share objectives, so they all sit on one front and take population slots.
        The first individual of each phenotype (parents come first in `pool`)
        competes normally; the others only fill slots if too few distinct ones exist.
        """
        metric = self.cfg.cost_metric
        unique: list[Individual] = []
        dups: list[Individual] = []
        seen: set[str] = set()
        for ind in pool:
            ph = ind.fitness.phenotype if ind.fitness else ""
            if ph and ph in seen:
                dups.append(ind)
            else:
                seen.add(ph)
                unique.append(ind)
        chosen: list[Individual] = []
        for group in (unique, dups):
            need = self.cfg.pop_size - len(chosen)
            if need <= 0 or not group:
                continue
            objs = [i.objectives(metric) for i in group]
            chosen += [group[k] for k in select_survivors(objs, need, [i.violation() for i in group])]
        return chosen

    def _track(self, inds: Sequence[Individual], gen: int) -> None:
        if not self.track_tasks:
            return
        for ind in inds:
            ind.track, _ = self.evaluator.evaluate(
                ind.genotype, self.track_tasks, context={"gen": gen, "ind": ind.id, "phase": "track"}
            )

    def _tournament(self, pop: Sequence[Individual]) -> Individual:
        a, b = self.rng.sample(list(pop), 2) if len(pop) > 1 else (pop[0], pop[0])
        better = crowded_better(a.rank, a.crowding, b.rank, b.crowding)
        if better is None:
            return self.rng.choice((a, b))
        return a if better else b

    def _pick_operator(self) -> str:
        probs = {k: v for k, v in self.cfg.operator_probs.items() if v > 0}
        if not self.llm_enabled:
            probs = {k: v for k, v in probs.items() if k not in LLM_OPERATORS}
            if not probs:  # only LLM operators were configured
                probs = {"classical_mutation": 1.0}
        names = list(probs)
        return self.rng.choices(names, weights=[probs[n] for n in names])[0]

    def _vary(self, op: str, p1: Individual, p2: Individual, gen: int) -> tuple[Genotype, str]:
        """One offspring genotype and the operator label (with fallbacks)."""
        if op in LLM_OPERATORS and self.llm_enabled:
            ctx = {"run": self.run_id, "gen": gen, "parents": [p1.id, p2.id]}
            try:
                if op == "llm_mutation":
                    out = self.llm_ops.mutate(p1.genotype, failures=p1.failures, context=ctx)
                else:
                    out = self.llm_ops.crossover(p1.genotype, p2.genotype, p1.failures, p2.failures,
                                                 context=ctx)
            except BudgetExceeded as exc:
                self.llm_enabled = False
                self.say(f"[nsga2] Claude budget reached, LLM operators off: {exc}")
                op = "classical_mutation" if op == "llm_mutation" else "classical_crossover"
                return self._vary(op, p1, p2, gen)[0], f"{op}(budget)"
            return out.genotype, op if out.source == "llm" else f"{op}(fallback)"
        if op in LLM_OPERATORS:  # disabled
            op = "classical_mutation" if op == "llm_mutation" else "classical_crossover"
        if op == "classical_crossover":
            return subtree_crossover(p1.genotype, p2.genotype, self.rng), op
        return classical_mutation(p1.genotype, self.rng), op

    def _offspring(self, gen: int) -> list[Individual]:
        seen = {i.hash for i in self.population}
        out: list[Individual] = []
        while len(out) < self.cfg.pop_size:
            p1, p2 = self._tournament(self.population), self._tournament(self.population)
            op = self._pick_operator()
            child, label = self._vary(op, p1, p2, gen)
            parents = [p1.id] if "mutation" in label else [p1.id, p2.id]
            tries = 0
            # Duplicates waste evaluations: push them away with cheap classical mutations.
            while genotype_hash(child) in seen and tries < self.cfg.novelty_attempts:
                child = classical_mutation(child, self.rng)
                tries += 1
            if tries:
                label += f"+novelty{tries}"
            ind = self._individual(child, gen, label, parents)
            seen.add(ind.hash)
            out.append(ind)
        return out

    def _init_population(self) -> list[Individual]:
        pop: list[Individual] = []
        seen: set[str] = set()

        def add(g: Genotype, op: str, parents: list[str]) -> None:
            ind = self._individual(g, 0, op, parents)
            if ind.hash not in seen:
                seen.add(ind.hash)
                pop.append(ind)

        if self.cfg.init == "baselines":
            if not self.seeds:
                raise ValueError("init='baselines' needs seed genotypes")
            for name, g in list(self.seeds.items())[: self.cfg.pop_size]:
                add(g, f"seed:{name}", [])
            seeds = list(pop)
            tries = 0
            while len(pop) < self.cfg.pop_size and tries < 100 * self.cfg.pop_size:
                base = seeds[tries % len(seeds)]
                add(classical_mutation(base.genotype, self.rng), "init_mutation", [base.id])
                tries += 1
        else:
            tries = 0
            while len(pop) < self.cfg.pop_size and tries < 100 * self.cfg.pop_size:
                add(random_genotype(self.rng), "random", [])
                tries += 1
        return pop

    def _log_generation(self, gen: int, minibatch: Sequence[Task], offspring: Sequence[Individual]) -> None:
        metric = self.cfg.cost_metric
        accs = [i.fitness.accuracy for i in self.population]
        costs = [i.fitness.cost(metric) for i in self.population]
        rec = {
            "gen": gen,
            "run_id": self.run_id,
            "elapsed_s": round(time.monotonic() - self.t0, 1),
            "minibatch": [t.id for t in minibatch],
            "cost_metric": metric,
            "mean_accuracy": mean(accs),
            "best_accuracy": max(accs),
            "mean_cost": mean(costs),
            "min_cost": min(costs),
            "front_size": sum(1 for i in self.population if i.rank == 0),
            "infeasible": sum(1 for i in self.population if i.violation() > 0),
            "distinct_phenotypes": len({i.fitness.phenotype for i in self.population}),
            "diversity": mean_pairwise_distance([i.genotype for i in self.population]),
            "claude_spend_usd": self.spend(),
            "llm_enabled": self.llm_enabled,
            "harness_runs": self.evaluator.runs,
            "track_tasks": [t.id for t in self.track_tasks],
            **self._track_summary(),
            "population": [i.to_log(metric) for i in self.population],
            "offspring": [i.to_log(metric) for i in offspring],
        }
        with self.gen_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        track = (f", track best {rec['track_best_accuracy']:.3f} mean {rec['track_mean_accuracy']:.3f}"
                 if self.track_tasks else "")
        self.say(
            f"[nsga2] gen {gen}: best acc {rec['best_accuracy']:.3f}, mean acc {rec['mean_accuracy']:.3f}{track}, "
            f"mean {metric} {rec['mean_cost']:.2f}, front {rec['front_size']}, "
            f"diversity {rec['diversity']:.3f}, "
            f"claude ${rec['claude_spend_usd']:.4f}, {rec['elapsed_s']:.0f}s"
        )

    def _track_summary(self) -> dict[str, Any]:
        accs = [i.track.accuracy for i in self.population if i.track is not None]
        if not accs:
            return {}
        return {"track_best_accuracy": max(accs), "track_mean_accuracy": mean(accs)}

    def _checkpoint(self) -> None:
        state = {
            "gen": self.gen,
            "population": self.population,
            "next_id": self.next_id,
            "rng": self.rng.getstate(),
            "cache": self.evaluator.cache,
            "runs": self.evaluator.runs,
            "llm_enabled": self.llm_enabled,
        }
        tmp = self.checkpoint_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(state, f)
        tmp.replace(self.checkpoint_path)

    def resume(self) -> bool:
        """Load `checkpoint.pkl` from `out_dir` if present. Returns True if loaded."""
        if not self.checkpoint_path.exists():
            return False
        with self.checkpoint_path.open("rb") as f:
            state = pickle.load(f)
        self.gen = state["gen"]
        self.population = state["population"]
        self.next_id = state["next_id"]
        self.rng.setstate(state["rng"])
        self.evaluator.cache = state["cache"]
        self.evaluator.runs = state["runs"]
        self.llm_enabled = state["llm_enabled"] and self.llm_ops is not None
        self.say(f"[nsga2] resumed after generation {self.gen}")
        return True

    # -- main loop
    def step(self) -> None:
        """Run the next generation (generation 0 = initial population)."""
        gen = self.gen + 1
        minibatch = self._minibatch()
        if gen == 0:
            self.population = self._init_population()
            self._evaluate(self.population, minibatch, gen, "search")
            self._rank(self.population)
            offspring: list[Individual] = []
        else:
            # Elite re-evaluation on this generation's minibatch, with fresh samples.
            self._evaluate(self.population, minibatch, gen, "search", elite=True)
            self._rank(self.population)
            offspring = self._offspring(gen)
            self._evaluate(offspring, minibatch, gen, "search")
            pool: list[Individual] = []
            seen: set[str] = set()
            for ind in self.population + offspring:  # parents first: they win hash ties
                if ind.hash not in seen:
                    seen.add(ind.hash)
                    pool.append(ind)
            self.population = self._select(pool)
            self._rank(self.population)
        self._track(self.population, gen)
        self.gen = gen
        self._log_generation(gen, minibatch, offspring)
        self._checkpoint()

    def run(self) -> dict[str, Any]:
        """Run (or continue) all generations, then the final val selection."""
        while self.gen < self.cfg.generations:
            self.step()
        return self.select_final()

    def pareto_front(self) -> list[Individual]:
        return [i for i in self.population if i.rank == 0]

    def select_final(self) -> dict[str, Any]:
        """Evaluate the Pareto front on val; the best val accuracy (ties: lower cost) wins."""
        metric = self.cfg.cost_metric
        front = sorted(self.pareto_front(), key=lambda i: (-i.fitness.accuracy, i.fitness.cost(metric)))
        if self.cfg.val_max_candidates:
            front = front[: self.cfg.val_max_candidates]
        val = self.val_tasks[: self.cfg.val_size] if self.cfg.val_size else self.val_tasks
        rows = []
        for ind in front:
            vfit = None
            if val:
                vfit, _ = self.evaluator.evaluate(ind.genotype, val,
                                                  context={"gen": self.gen, "ind": ind.id, "phase": "val"})
            rows.append({"ind": ind, "val": vfit})
        key = (lambda r: (-r["val"].accuracy, r["val"].cost(metric))) if val else (
            lambda r: (-r["ind"].fitness.accuracy, r["ind"].fitness.cost(metric)))
        best = min(rows, key=key)
        baselines = []
        if val and self.cfg.val_baselines:
            for name, g in self.seeds.items():
                bfit, _ = self.evaluator.evaluate(g, val, context={"gen": self.gen, "ind": f"seed:{name}",
                                                                   "phase": "val_baseline"})
                baselines.append({"name": name, "hash": genotype_hash(g), "val": bfit.to_dict()})
        best_base = max(baselines, key=lambda b: (b["val"]["accuracy"], -b["val"][metric.field]),
                        default=None)
        result = {
            "run_id": self.run_id,
            "generations": self.gen,
            "cost_metric": metric,
            "val_tasks": [t.id for t in val],
            "claude_spend_usd": self.spend(),
            "harness_runs": self.evaluator.runs,
            "best": {**best["ind"].to_log(metric), "val": best["val"].to_dict() if best["val"] else None},
            "front": [
                {**r["ind"].to_log(metric), "val": r["val"].to_dict() if r["val"] else None} for r in rows
            ],
            # Hand-made harnesses on the same val tasks: did evolution beat them?
            "baselines": baselines,
            "best_baseline": best_base["name"] if best_base else None,
            "beats_best_baseline": (best["val"].accuracy > best_base["val"]["accuracy"])
            if best_base and best["val"] else None,
        }
        (self.out_dir / "final.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
        (self.out_dir / "best.yaml").write_text(to_yaml(best["ind"].genotype), encoding="utf-8")
        v = best["val"]
        self.say(
            f"[nsga2] selected {best['ind'].id} ({best['ind'].operator})"
            + (f": val acc {v.accuracy:.3f}, mean {metric} {v.cost(metric):.2f}" if v else "")
        )
        for b in baselines:
            self.say(f"[nsga2] baseline {b['name']}: val acc {b['val']['accuracy']:.3f}, "
                     f"mean {metric} {b['val'][metric.field]:.2f}")
        return result


def read_generations(path: str | Path) -> list[dict[str, Any]]:
    """Records of `generations.jsonl`. Every record must name a valid `cost_metric`
    (raises ValueError otherwise; there is no default)."""
    with Path(path).open(encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    for r in recs:
        if "cost_metric" not in r:
            raise ValueError(f"{path}: generation {r.get('gen')} has no cost_metric")
        r["cost_metric"] = CostMetric.parse(r["cost_metric"])
    return recs


def plot_fitness(log_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Fitness curve from `generations.jsonl`: mean and best accuracy, mean and min cost.

    The minibatch is resampled every generation, so minibatch accuracy is not
    comparable across generations (a 15-task minibatch has a standard error of
    about 0.13). Runs with `track_size > 0` also plot accuracy on the fixed
    tracking subset, which is comparable; older logs get only the caveat. A third
    panel shows population diversity (mean pairwise genotype distance) when logged."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = read_generations(log_path)
    if not recs:
        raise ValueError(f"no generations in {log_path}")
    out = Path(out_path) if out_path else Path(log_path).with_name("fitness_curve.png")
    gens = [r["gen"] for r in recs]
    metrics = {r["cost_metric"] for r in recs}
    if len(metrics) != 1:
        raise ValueError(f"{log_path}: mixed cost metrics {sorted(metrics)}")
    metric = metrics.pop()
    has_div = all("diversity" in r for r in recs)
    fig, axes = plt.subplots(1, 3 if has_div else 2, figsize=(15 if has_div else 10, 4))
    ax1, ax2 = axes[0], axes[1]
    tracked = all("track_best_accuracy" in r for r in recs)
    if tracked:
        n_track = len(recs[0].get("track_tasks") or [])
        ax1.plot(gens, [r["track_best_accuracy"] for r in recs], marker="o", color="C0",
                 label=f"best (fixed {n_track} tasks)")
        ax1.plot(gens, [r["track_mean_accuracy"] for r in recs], marker="o", color="C1",
                 label=f"mean (fixed {n_track} tasks)")
        mb_style = dict(marker=".", linestyle=":", alpha=0.5)
    else:
        mb_style = dict(marker="o")
    ax1.plot(gens, [r["best_accuracy"] for r in recs], color="C0", label="best (minibatch)", **mb_style)
    ax1.plot(gens, [r["mean_accuracy"] for r in recs], color="C1", label="mean (minibatch)", **mb_style)
    ax1.set(xlabel="generation", ylabel="accuracy", ylim=(0, 1), title="Accuracy")
    ax1.legend(fontsize=8)
    ax1.text(0.01, 0.01, "minibatch resampled every generation:\nminibatch values not comparable across generations",
             transform=ax1.transAxes, fontsize=7, va="bottom", alpha=0.8)
    ax2.plot(gens, [r["min_cost"] for r in recs], marker="o", label="min")
    ax2.plot(gens, [r["mean_cost"] for r in recs], marker="o", label="mean")
    ax2.set(xlabel="generation", ylabel=f"mean {metric} per task", title="Cost")
    ax2.legend()
    if has_div:
        ax3 = axes[2]
        ax3.plot(gens, [r["diversity"] for r in recs], marker="o", color="C2")
        ax3.set(xlabel="generation", ylabel="mean pairwise Jaccard distance", ylim=(0, 1),
                title="Population diversity (genotypes)")
    for ax in axes:
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.3)
    run = recs[0].get("run_id") or ""
    fig.suptitle(f"NSGA-II fitness {run}".strip())
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
