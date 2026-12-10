# m2_test_1.7b: harnesses on gsm_hard/test

n = 4 samples per task at T = 0.7 (seed = 0 + sample x 1000). pass@k: unbiased estimator, mean over tasks; 95% CI: percentile bootstrap over tasks (B = 10000). Cost: mean per run (one harness on one task, one sample); tokens = prompt + generated; time = wall clock, sandbox included.

**Caveat:** Every harness is sampled at T = 0.7 for all n samples, so pass@1 is the expected single-sample accuracy at T = 0.7, not each harness's accuracy at its own T = 0 setting.

| Model | Harness | Tasks | pass@1 [95% CI] | pass@4 [95% CI] | Calls | Tokens | Gen tok | Time (s) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3:1.7b | zero_shot | 200 | 0.044 [0.018, 0.072] | 0.050 [0.020, 0.080] | 1.00 | 120 | 15 | 0.3 | 0 |
| qwen3:1.7b | cot | 200 | 0.460 [0.399, 0.521] | 0.560 [0.490, 0.630] | 1.00 | 471 | 361 | 5.7 | 0 |
| qwen3:1.7b | pot | 200 | 0.422 [0.359, 0.484] | 0.515 [0.445, 0.585] | 1.00 | 205 | 91 | 1.5 | 0 |
| qwen3:1.7b | react_python | 200 | 0.341 [0.290, 0.395] | 0.545 [0.475, 0.615] | 1.59 | 678 | 219 | 3.8 | 0 |
| qwen3:1.7b | reflexion | 200 | 0.451 [0.390, 0.512] | 0.565 [0.495, 0.630] | 2.12 | 1438 | 742 | 13.0 | 0 |
| qwen3:1.7b | plan_and_execute | 200 | 0.440 [0.379, 0.501] | 0.550 [0.480, 0.620] | 2.00 | 793 | 379 | 6.4 | 0 |
| qwen3:1.7b | evo_1.7b_s0 | 200 | 0.546 [0.485, 0.606] | 0.670 [0.605, 0.735] | 2.00 | 1052 | 453 | 8.4 | 0 |
| qwen3:1.7b | evo_1.7b_s1 | 200 | 0.472 [0.409, 0.536] | 0.565 [0.495, 0.635] | 1.00 | 222 | 96 | 1.6 | 0 |
| qwen3:1.7b | evo_1.7b_llm | 200 | 0.519 [0.459, 0.579] | 0.660 [0.590, 0.725] | 1.89 | 853 | 314 | 5.7 | 0 |
| qwen3:1.7b | best_of_3 | 200 | 0.461 [0.400, 0.522] | 0.565 [0.495, 0.630] | 3.00 | 1409 | 1077 | 17.6 | 0 |
| qwen3:1.7b | self_consistency_3 | 200 | 0.470 [0.407, 0.532] | 0.570 [0.500, 0.635] | 3.00 | 1411 | 1080 | 17.3 | 0 |

## Harness effect per model (pass@1, best minus worst, paired bootstrap 95% CI)

| Model | Best | Worst | Difference [CI] | Tasks |
|---|---|---|---:|---:|
| qwen3:1.7b | evo_1.7b_s0 | zero_shot | +0.502 [+0.439, +0.566] | 200 |

## Contrasts (pass@1, a minus b, paired bootstrap 95% CI)

| Model | a | b | Difference [CI] | Calls a | Calls b | Tasks |
|---|---|---|---:|---:|---:|---:|
| qwen3:1.7b | evo_1.7b_s0 | cot | +0.086 [+0.054, +0.121] | 2.00 | 1.00 | 200 |
| qwen3:1.7b | evo_1.7b_s1 | cot | +0.013 [-0.048, +0.075] | 1.00 | 1.00 | 200 |
| qwen3:1.7b | evo_1.7b_llm | cot | +0.059 [+0.010, +0.107] | 1.89 | 1.00 | 200 |
| qwen3:1.7b | evo_1.7b_s0 | best_of_3 | +0.085 [+0.052, +0.120] | 2.00 | 3.00 | 200 |
| qwen3:1.7b | evo_1.7b_s0 | self_consistency_3 | +0.076 [+0.041, +0.114] | 2.00 | 3.00 | 200 |
| qwen3:1.7b | self_consistency_3 | cot | +0.010 [-0.001, +0.021] | 3.00 | 1.00 | 200 |
| qwen3:1.7b | best_of_3 | cot | +0.001 [-0.003, +0.006] | 3.00 | 1.00 | 200 |

## Harness files

- evo_1.7b_s0: `results/evolve/pilot_1.7b-s0-20261207-180805/best.yaml`
- evo_1.7b_s1: `results/evolve/m2_1.7b-s1-20261208-103446/best.yaml`
- evo_1.7b_llm: `results/evolve/m2_1.7b_llm-s0-20261208-185451/best.yaml`
- best_of_3: `experiments/m2/harnesses/best_of_3.yaml`
- self_consistency_3: `experiments/m2/harnesses/self_consistency_3.yaml`

Runs reused from: `results/rq1/runs.jsonl`

## Re-scoring

Correctness is re-scored from each run's stored answer text with the current `eval.score`; the run-time value is ignored. Accuracy = mean over runs.

| Model | Harness | Runs | Stored acc | Re-scored acc | Wrong→right | Right→wrong |
|---|---|---:|---:|---:|---:|---:|
| qwen3:1.7b | zero_shot | 800 | 0.046 | 0.044 | 0 | 2 |
| qwen3:1.7b | cot | 800 | 0.459 | 0.460 | 6 | 5 |
| qwen3:1.7b | pot | 800 | 0.441 | 0.422 | 0 | 15 |
| qwen3:1.7b | react_python | 800 | 0.357 | 0.341 | 0 | 13 |
| qwen3:1.7b | reflexion | 800 | 0.449 | 0.451 | 7 | 5 |
| qwen3:1.7b | plan_and_execute | 800 | 0.458 | 0.440 | 0 | 14 |
| qwen3:1.7b | evo_1.7b_s0 | 800 | 0.546 | 0.546 | 0 | 0 |
| qwen3:1.7b | evo_1.7b_s1 | 800 | 0.472 | 0.472 | 0 | 0 |
| qwen3:1.7b | evo_1.7b_llm | 800 | 0.519 | 0.519 | 0 | 0 |
| qwen3:1.7b | best_of_3 | 800 | 0.461 | 0.461 | 0 | 0 |
| qwen3:1.7b | self_consistency_3 | 800 | 0.470 | 0.470 | 0 | 0 |

67 of 8800 runs changed.
