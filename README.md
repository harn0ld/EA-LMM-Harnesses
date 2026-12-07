# EA-LMM-Harnesses

Evolving harnesses for small language models. See `docs/plan.md` for the specification.

## Layout

```
src/harness/   DSL, interpreter, sandbox, model client
src/evo/       operators, NSGA-II, MAP-Elites
src/eval/      tasks, splits, metrics
experiments/   run configurations
results/       JSONL logs (*.jsonl is gitignored) and plots
tests/
```

The packages are importable as `harness`, `evo` and `eval`. The name `eval`
matches the spec layout. No stdlib module is called `eval`, so the only clash
is with the builtin `eval()` function, and only inside a module that does
`import eval`. Prefer `from eval import ...` or `import eval as ev` to keep the
builtin usable.

## Data and evaluation (`src/eval/`)

```python
from eval import load_split, score
tasks = load_split("gsm_hard", "search")   # search 50 / val 100 / test 200
tasks = load_split("game24", "test")       # test 100 (held-out transfer)
ok = score(task, harness_output_text)      # -> bool
```

- Raw files are downloaded on first use into `data/raw/` (gitignored) from
  pinned revisions and checked by SHA-256 (`eval.datasets.SOURCES`). Set
  `EA_LMM_RAW_DIR` to use another cache directory.
- The splits are committed in `data/splits/*.json` (task ids, seed, source
  hash). Regenerate with `uv run python -m eval.make_splits`; a test checks
  that the files match the saved seed.
- **Gold answers stay in `eval`.** A `Task` carries the gold answer; the
  harness interpreter only ever receives `task.problem()` (a `Problem` with
  `id`, `dataset`, `question`) or the question string. Scoring happens in
  `eval` after the harness returns its text. Never import `eval` from
  generated harness code or the sandbox.
- Answer convention: the model ends with `Final answer: <answer>` (a number
  for GSM-Hard, an expression such as `(10 - 4) * (13 - 9)` for Game of 24).
  Fallbacks and tolerances are documented in `eval/scoring.py`. Game of 24
  answers are checked with an AST verifier, never with `eval()`.

## Harness DSL (`src/harness/dsl.py`, `src/harness/interpreter.py`)

A genotype is a JSON/YAML dict: `name`, global `params` (temperature,
max_tokens, answer_format, system, max_calls) and a `body` block tree. Block
types: `seq`, `cot`, `run_python`, `retry`, `verify`, `reflect`,
`sample_n`, `vote`. Each type's parameters (kind, default, range or choices)
are declared in `BLOCK_SCHEMAS`; `validate(g)` returns a list of errors with
paths such as `body.steps[0].max_turns: 12 out of range [1, 8]`.

```yaml
name: reflexion
params: {temperature: 0.0, max_calls: 12}
body:
  type: retry
  max_retries: 2
  body:
    type: seq
    steps:
      - {type: run_python, max_turns: 3}
      - {type: verify, method: model}
```

```python
from harness import run_harness, load_genotype
result = run_harness(load_genotype("g.yaml"), task.problem(), client)
result.answer, result.calls, result.total_tokens, result.sandbox_runs, result.trace
```

Prompt templates use `{question}`, `{answer_format}`, `{draft}`,
`{feedback}`, `{result}`; `{{`/`}}` are literal braces. Block semantics are
documented at the top of `interpreter.py`.

## Baseline harnesses (`experiments/harnesses/`)

Six hand-made genotypes: `zero_shot`, `cot`, `pot` (one program, last printed
line is the answer), `react_python` (Thought / code / Observation loop, up to
5 calls), `reflexion` (CoT, self-evaluation that also writes a reflection, up
to 2 retries with the reflection as memory) and `plan_and_execute` (plan call,
then an execute call in the same conversation).

```python
from harness.baselines import load_all, load
harnesses = load_all()          # {name: genotype}, validated
```

`uv run python experiments/sanity.py` runs them on 5 GSM-Hard search tasks
with `qwen3:1.7b` and logs to `results/sanity/<timestamp>/` (`calls.jsonl`,
`runs.jsonl`).

## RQ1: baselines x models on test (`experiments/rq1.py`, `src/eval/metrics.py`)

The six baselines x `qwen3:0.6b`, `qwen3:1.7b`, `qwen3:4b-instruct-2507-q4_K_M`
on the 200 GSM-Hard test tasks, n = 4 samples per task at T = 0.7 (one seed per
sample), giving pass@1 and pass@4 (unbiased estimator) with 95% bootstrap CIs over
tasks. About 26 h; models run one after another and the run is resumable.
All harnesses are sampled at T = 0.7, so pass@1 is the expected single-sample
accuracy at T = 0.7, not each harness's accuracy at its own T = 0 setting (the
`--analyze` output repeats this caveat). `--analyze` re-scores every run from its
stored answer text with the current scorer (the run-time `correct` field is ignored
unless `--stored-correct`) and lists how many runs that changed.

```bash
uv run python experiments/rq1.py experiments/rq1.yaml              # run / resume
uv run python experiments/rq1.py experiments/rq1.yaml --analyze    # summary.csv/.md, acc_vs_cost.png
```

An offline smoke test with a fake executor lives in `tests/test_rq1.py`.

Logs go to `results/rq1/` (`runs.jsonl`, `calls.jsonl`, `models.jsonl`).

## NSGA-II evolution (`src/evo/nsga2.py`, `experiments/evolve.py`)

Objectives: accuracy on the search minibatch (max) and cost per task (min;
`cost_metric: calls | tokens`). The population is seeded with the baselines
(or `init: random`); each offspring comes from one operator drawn from
`operator_probs` (classical / LLM mutation and crossover; LLM operators get
the parent's failed traces). One minibatch per generation; survivors are
re-evaluated on it with a fresh sample per task (`elite_rounds`, averaged;
deterministic T = 0 genotypes are not resampled). Fitness is cached per
(genotype hash, task, round). The final harness is the best on the full val
split among the whole last Pareto front. Population diversity (mean pairwise
Jaccard distance between genotype features: block paths and types, parameter
values) is logged per generation and drawn in `fitness_curve.png`.

```bash
uv run python experiments/evolve.py experiments/pilot_1.7b.yaml          # new run
uv run python experiments/evolve.py --resume results/evolve/<run_id>     # continue
uv run python experiments/evolve.py --plot results/evolve/<run_id>       # redraw fitness_curve.png
```

The run directory holds `generations.jsonl` (population, objectives, ranks,
operators, Claude spend per generation), `evaluations.jsonl`, `calls.jsonl`
(executor), `mutator_calls.jsonl` (Claude), `final.json`, `best.yaml`,
`fitness_curve.png` and `checkpoint.pkl`. Claude spend is capped per run
(`claude.run_cap_usd`, default $3) and globally ($30). The global cap is tracked
in one fixed ledger, `~/.ea-lmm/api_spend.jsonl` (`uv run python -m evo.budget`
prints it); no config key, environment variable or flag selects another ledger.

Joining the logs: each `evaluations.jsonl` record is one harness run with `run`,
`ind` (individual id, also the genotype `name`), `genotype_hash` (full SHA-256),
`task`, `round`, `phase`, `gen`, `score`/`correct` and its cost (`calls`,
`tokens`, `prompt_tokens`, `completion_tokens`). Every executor call in
`calls.jsonl` carries the same keys in `context` (plus `block`; its `genotype` key
is the name), so `calls.context.(run, genotype_hash, task, round)` =
`evaluations.(run, genotype_hash, task, round)` gives the calls of a run and its
score. `generations.jsonl` maps `ind`/`hash` to genotypes and objectives.

## Deviations from the plan

- **Constraint-domination.** A harness with accuracy 0 on the minibatch is
  infeasible (Deb 2002) and ranks behind every feasible one, so a cheap useless
  harness never holds the cost end of the Pareto front.
- **Behavioural duplicate removal and novelty re-mutation.** Offspring whose
  genotype hash already exists are re-mutated (up to `novelty_attempts`);
  individuals with the same behaviour on the minibatch (same answers and calls)
  only fill population slots when too few distinct ones exist.
- **Tracking subset.** Minibatch accuracy is not comparable across generations,
  so every survivor is also scored on a fixed subset of the search split
  (`track_size`, reporting only) for the fitness curve.
- **Baselines on val.** The six hand-made seeds are scored on the same val tasks
  as the final front, to check whether evolution beat them.
- **Checkpoint/resume.** NSGA-II writes `checkpoint.pkl` after each generation
  and RQ1 resumes from `runs.jsonl`.
- **Ollama retry / empty-result policy.** Transient Ollama errors (e.g. HTTP 500
  "token repeat limit reached") are retried with another seed; if they persist,
  the call returns an empty reply marked with the error, and the harness run
  counts as wrong instead of crashing.
- **RQ1 sampling at T = 0.7 for all harnesses.** pass@1 is the expected
  single-sample accuracy at T = 0.7, not each harness's accuracy at its T = 0
  setting.
- **RQ1 uses n = 4 samples (pass@1, pass@4), no pass@16, in M1.**
- **4B model is `qwen3:4b-instruct-2507-q4_K_M`**, not `qwen3:4b` (that tag is the
  thinking-only build; see `experiments/budget_m2.md`).
- **Game of 24 split is a seeded random sample** of 100 puzzles from all 1362
  (same seed mechanism as GSM-Hard), not a fixed difficulty band.
- **Pilot uses 5 generations** (`experiments/pilot_1.7b.yaml`) instead of about 10,
  to fit the M1 time budget.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```sh
uv sync                      # create .venv and install deps (incl. dev)
ollama pull qwen3:0.6b
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct-2507-q4_K_M   # not qwen3:4b: that tag is thinking-only
uv run pytest
```

The mutator calls the Anthropic API. Put `ANTHROPIC_API_KEY=...` in a `.env`
file at the repo root (gitignored). It is loaded at runtime with
`python-dotenv`. Never commit keys.
