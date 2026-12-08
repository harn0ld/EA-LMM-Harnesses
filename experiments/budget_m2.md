# Throughput and M2 budget (issue #7)

> **Scope change (2026-12-08):** M2 was reduced to evolution on Qwen3 1.7B and 0.6B (3 seeds each,
> 2 operator ablations on 1.7B, pilot settings; test evaluation, equal-budget baselines, transfer),
> about 34 h of machine time. Sections 3 and 4 below are the estimate for the original, full M2
> (~212 h) and are kept for reference.

Measured on 2026-12-06, MacBook Air M4, 16 GB RAM, Ollama, one model loaded at a time,
one request at a time (no `OLLAMA_NUM_PARALLEL`). Workload: the six hand-made baseline
harnesses (`experiments/harnesses/`) on GSM-Hard **search** tasks, task-major (each task
runs through all six harnesses), with a wall-clock budget per model.

Reproduce:

    uv run python experiments/throughput.py --budget-s 240 360 540 660 --out results/throughput/m1

Summary files: `results/throughput/m1/summary.json` and `summary.csv` (the raw
`calls.jsonl` / `runs.jsonl` stay outside git). Total Ollama time: about 31 minutes.

## 1. Throughput

Token rates come from Ollama's own timings (`prompt_eval_duration`, `eval_duration`).
Calls/s is wall clock over the whole harness workload, sandbox included (sandbox and
Python overhead were below 1.5% of wall time for every model).

| Model | Cold load (s) | Calls/s | Prompt tok/s | Gen tok/s | Mean s/call | Tasks measured |
|---|---:|---:|---:|---:|---:|---:|
| qwen3:0.6b | 0.5 | 0.95 | 3134 | 146 | 1.0 | 26 |
| qwen3:1.7b | 1.3 | 0.27 | 678 | 63 | 3.8 | 12 |
| qwen3:4b (*) | 2.1 | 0.04 | 234 | 29 | 27.2 | 3 |
| qwen3:4b-instruct-2507-q4_K_M | 1.7 | 0.10 | 387 | 31 | 10.1 | 7 |
| qwen3:8b | 5.1 | 0.08 | 156 | 16 | 13.0 | 6 |

Prompt tok/s is low in absolute terms because prompts are short (100–900 tokens), so
fixed per-call overhead weighs in. That is the realistic regime for this project.
Model load time does not matter: models are loaded once per run and stay resident.

(*) **The local `qwen3:4b` tag is the wrong model.** It is Qwen3-4B-Thinking-2507
(context length 262144, thinking-only). It ignores `think=False` and writes its
reasoning as plain text, so almost every call runs until `max_tokens`
(cot: 1024 of 1024 tokens, pot and react: 768 of 768). The 0.6b, 1.7b and 8b tags are
the original hybrid Qwen3 (context length 40960) and respect `think=False`.
Before RQ1 (#8), replace the 4B tag with a non-thinking build (for example
`qwen3:4b-instruct-2507-q4_K_M`, or the original hybrid 4B if it is still published),
check with `ollama show` that it is not thinking-only, pin it by digest, and re-run
`experiments/throughput.py --models <tag> --budget-s 540`.

**Update (#8):** the 4B model for RQ1 and M2 is `qwen3:4b-instruct-2507-q4_K_M`.
It is now the default in `experiments/throughput.py` and the 4B entry in
`experiments/rq1.yaml`; the README pulls it instead of `qwen3:4b`. The `qwen3:4b`
row above is the thinking build, kept for the record.

**Update (2026-12-07):** 4B instruct re-measured (7 search tasks, 705 s, 0 failed calls):

    uv run python experiments/throughput.py --models qwen3:4b-instruct-2507-q4_K_M --budget-s 540 --out results/throughput/m1-4b-instruct

All 4B figures below are measured. The instruct model writes longer answers than the
earlier estimate assumed (cot: 547 generated tokens instead of ~380), so 4B is about
38% slower per task than estimated. The full RQ1 run agrees: 18.0 s per run at T = 0.7.

Ollama occasionally returns HTTP 500 "token repeat limit reached" (3 of 428 calls:
two on 0.6B react_python, one on 8B zero_shot). The harness run then fails. The
throughput script counted such a run as wrong. `OllamaClient` now handles this
itself: it retries with a different seed and, if the error persists, returns an empty
reply marked with the error, so the harness sees a failed attempt instead of a crash.

## 2. Cost per task, per harness

Mean over the measured search tasks. Accuracy is shown only as a sanity check (samples
are tiny); RQ1 measures it properly on test.

| Model | Harness | Calls | Prompt tok | Gen tok | Time (s) | Acc |
|---|---|---:|---:|---:|---:|---:|
| 0.6b | zero_shot | 1.00 | 101 | 25 | 0.2 | 0.00 |
| 0.6b | cot | 1.00 | 107 | 222 | 1.6 | 0.19 |
| 0.6b | pot | 1.00 | 110 | 101 | 0.8 | 0.27 |
| 0.6b | react_python | 1.96 | 718 | 243 | 2.1 | 0.15 |
| 0.6b | reflexion | 2.00 | 463 | 388 | 2.9 | 0.19 |
| 0.6b | plan_and_execute | 2.00 | 376 | 258 | 1.9 | 0.08 |
| 1.7b | zero_shot | 1.00 | 104 | 14 | 0.4 | 0.08 |
| 1.7b | cot | 1.00 | 110 | 418 | 6.8 | 0.33 |
| 1.7b | pot | 1.00 | 113 | 91 | 1.7 | 0.42 |
| 1.7b | react_python | 1.83 | 522 | 236 | 4.4 | 0.42 |
| 1.7b | reflexion | 2.00 | 664 | 761 | 13.3 | 0.33 |
| 1.7b | plan_and_execute | 2.00 | 423 | 387 | 6.7 | 0.33 |
| 4b | zero_shot | 1.00 | 95 | 12 | 1.0 | 0.14 |
| 4b | cot | 1.00 | 101 | 547 | 18.6 | 0.71 |
| 4b | pot | 1.00 | 104 | 129 | 5.1 | 0.71 |
| 4b | react_python | 2.57 | 981 | 311 | 11.2 | 0.71 |
| 4b | reflexion | 2.43 | 1264 | 1323 | 45.3 | 0.86 |
| 4b | plan_and_execute | 2.00 | 357 | 588 | 19.6 | 0.43 |
| 8b | zero_shot | 1.00 | 87 | 9 | 2.8 | 0.00 |
| 8b | cot | 1.00 | 108 | 347 | 23.1 | 0.67 |
| 8b | pot | 1.00 | 111 | 105 | 7.8 | 0.67 |
| 8b | react_python | 2.67 | 860 | 216 | 18.4 | 0.67 |
| 8b | reflexion | 2.33 | 782 | 721 | 52.2 | 0.67 |
| 8b | plan_and_execute | 2.00 | 342 | 360 | 25.6 | 0.50 |

Mean over the six harnesses ("baseline mix"), in seconds per task:
0.6B 1.6, 1.7B 5.6, 4B 16.8, 8B 21.6. Costliest harness (reflexion):
2.9 / 13.3 / 45.3 / 52.2 s. Time is driven by generated tokens, not by calls:
cot (1 call, ~400 tokens) costs more than react_python (~2 calls, ~230 tokens).

Uncertainty: 1.7B used 12 tasks, 4B 7 tasks and 8B 6 tasks, so per-harness times are rough
(about ±30%). The baselines run at temperature 0; sampled runs (T > 0, for pass@k)
may produce somewhat longer answers.

## 3. Estimates

Assumptions:

- A genotype evaluation = one harness on one task. Its time is the baseline-mix mean of
  the model; the costliest baseline (reflexion) gives the upper bound. The cost
  objective of NSGA-II pushes against expensive harnesses, so the mix is the central case.
- Executor time only. Claude mutator calls run while the executor idles but are few and
  short; the total API spend is about **$1–2 for all of M2** (Haiku 5.5, ~$0.0012 per
  mutation, ~1000 mutations), so money is not a constraint, time is.
- 24 machine-hours = one day of the laptop running non-stop.

### (a) One NSGA-II run

Evaluations per run = population 10 × (G + 1) × 50 search tasks
+ elite re-evaluation (2 genotypes × G × 50) + val (5 front members × 100).
For G = 10 this is 5500 + 1000 + 500 = 7000 evaluations.

| Model | G = 10 | G = 8 | G = 6 | G = 5 | G = 10, upper bound |
|---|---:|---:|---:|---:|---:|
| 0.6B | 3.1 h | 2.5 h | 2.0 h | 1.8 h | 5.5 h |
| 1.7B | 10.8 h | 8.9 h | 7.1 h | 6.2 h | 25.8 h |
| 4B | 32.7 h | 27.1 h | 21.5 h | 18.7 h | 88.1 h |
| 8B | 42.1 h | 34.9 h | 27.7 h | 24.0 h | 101.4 h |

(8B gets no evolution in the plan; it is listed for comparison only.)

### (b) The full M2 matrix

| Experiment (spec section 3, M2) | G = 10 | G = 8 | G = 6 |
|---|---:|---:|---:|
| Main NSGA-II, 0.6B/1.7B/4B × 3 seeds | 139.8 h | 115.5 h | 91.8 h |
| Operator ablation, 1.7B, classical + LLM, 1 seed ("both" reused from main) | 21.6 h | 17.9 h | 14.2 h |
| MAP-Elites, 1.7B, 1 seed | 10.8 h | 8.9 h | 7.1 h |
| Random start, 1.7B, 1 seed | 10.8 h | 8.9 h | 7.1 h |
| Meta-Harness proposer, 3 models, 1 seed (same evaluation count) | 46.6 h | 38.5 h | 30.6 h |
| Best-of-N + self-consistency at ~3 calls, test 200, 3 models | 9.2 h | 9.2 h | 9.2 h |
| Test evaluation of the winners on their own model | 6.8 h | 6.8 h | 6.8 h |
| Transfer: 3 winners × 4 models (incl. 8B) × (200 GSM-Hard + 100 Game of 24) | 11.3 h | 11.3 h | 11.3 h |
| **Total** | **257 h (10.7 days)** | **217 h (9.0 days)** | **178 h (7.4 days)** |

The last three rows were estimated with the old 4B figure; their 4B share is scaled by
the measured/estimated ratio (16.8 / 12.2). A second ablation seed adds 21.6 h at
G = 10. The 4B runs are 70% of the main experiment's time.

### (c) RQ1 for #8: 6 harnesses × 3 models × 200 test tasks

Time for **one sample per task** (6 × 200 = 1200 evaluations per model):
0.6B 0.5 h, 1.7B 1.9 h, 4B 5.6 h; all three 8.0 h.
Actual RQ1 (n = 4, T = 0.7, 4800 runs per model): 4B took about 24 h.

| Samples per task n | Gives | Time (0.6B + 1.7B + 4B) |
|---|---|---:|
| 1 (greedy, T = 0) | pass@1 | 6.4 h |
| 4 | pass@1, pass@4 | 25.7 h |
| 16 | pass@1, pass@4, pass@16 | 103 h |

n = 16 for everything (103 h, 4.3 days) is not worth it in M1.

## 4. Recommendations

**NSGA-II generations.** Keep 10 generations for 0.6B and 1.7B (3 h and 11 h per run).
Cut **4B to 6 generations** (21.5 h per run instead of 32.7 h). With this, the M2 matrix
is about **212 h (~8.8 days of machine time)**, close to a uniform G = 8, but the
working model (1.7B) and all ablations keep the full 10 generations. Do not cut seeds.
If the M2 calendar has less than about 9 machine-days, fall back to a **uniform G = 6
(178 h)**. The M1 pilot (1 run, 1.7B, population 8, G = 5) took 2.8 h of evolution
plus val selection (about 4 h in total).
Further levers if needed, in this order: lower `max_tokens` on long-reasoning blocks
(time follows generated tokens), cache evaluations of identical (genotype, task, seed)
triples, try `OLLAMA_NUM_PARALLEL` > 1 for 0.6B/1.7B (not measured here), MLX as in
the risk table.

**RQ1 samples.** Use **n = 4 at T > 0 for all 6 harnesses × 3 models × 200 test tasks**
(pass@1 and pass@4 with the unbiased estimator; ~26 h), plus **n = 16 on a fixed
50-task subset of test for 0.6B and 1.7B** (pass@16; ~9.5 h). Total about **35 h**.
pass@16 for 4B and on the full 200 tasks moves to M2 (RQ4) if time allows. Also keep the
greedy (T = 0) pass@1 from one run, since the harnesses are defined at T = 0; it is
included in the n = 4 budget only if one of the four samples is greedy, otherwise add
6.4 h.

(Done: the 4B tag is fixed and 4B is re-measured; RQ1 used n = 4 only, without the
n = 16 subset.)
