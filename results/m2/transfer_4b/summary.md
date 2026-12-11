# m2_transfer_4b: harnesses on gsm_hard/test

n = 4 samples per task at T = 0.7 (seed = 0 + sample x 1000). pass@k: unbiased estimator, mean over tasks; 95% CI: percentile bootstrap over tasks (B = 10000). Cost: mean per run (one harness on one task, one sample); tokens = prompt + generated; time = wall clock, sandbox included.

**Caveat:** Every harness is sampled at T = 0.7 for all n samples, so pass@1 is the expected single-sample accuracy at T = 0.7, not each harness's accuracy at its own T = 0 setting.

| Model | Harness | Tasks | pass@1 [95% CI] | pass@4 [95% CI] | Calls | Tokens | Gen tok | Time (s) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3:4b-instruct-2507-q4_K_M | zero_shot | 200 | 0.122 [0.081, 0.169] | 0.155 [0.105, 0.205] | 1.00 | 112 | 16 | 0.6 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | cot | 200 | 0.526 [0.464, 0.590] | 0.615 [0.550, 0.680] | 1.00 | 741 | 639 | 20.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | pot | 200 | 0.599 [0.534, 0.662] | 0.655 [0.585, 0.720] | 1.00 | 283 | 178 | 5.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | react_python | 200 | 0.636 [0.574, 0.696] | 0.695 [0.630, 0.755] | 2.32 | 1047 | 278 | 9.6 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | reflexion | 200 | 0.573 [0.509, 0.636] | 0.640 [0.575, 0.705] | 2.55 | 2898 | 1481 | 53.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | plan_and_execute | 200 | 0.604 [0.540, 0.666] | 0.660 [0.595, 0.725] | 2.00 | 875 | 524 | 17.2 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | evo_1.7b_s0 | 200 | 0.609 [0.545, 0.671] | 0.670 [0.605, 0.735] | 2.00 | 1680 | 817 | 30.8 | 0 |

## Harness effect per model (pass@1, best minus worst, paired bootstrap 95% CI)

| Model | Best | Worst | Difference [CI] | Tasks |
|---|---|---|---:|---:|
| qwen3:4b-instruct-2507-q4_K_M | react_python | zero_shot | +0.514 [+0.448, +0.579] | 200 |

## Contrasts (pass@1, a minus b, paired bootstrap 95% CI)

| Model | a | b | Difference [CI] | Calls a | Calls b | Tasks |
|---|---|---|---:|---:|---:|---:|
| qwen3:4b-instruct-2507-q4_K_M | evo_1.7b_s0 | react_python | -0.028 [-0.062, +0.006] | 2.00 | 2.32 | 200 |
| qwen3:4b-instruct-2507-q4_K_M | evo_1.7b_s0 | cot | +0.083 [+0.050, +0.115] | 2.00 | 1.00 | 200 |

## Harness files

- evo_1.7b_s0: `results/evolve/pilot_1.7b-s0-20261207-180805/best.yaml`

Runs reused from: `results/rq1/runs.jsonl`

## Re-scoring

Correctness is re-scored from each run's stored answer text with the current `eval.score`; the run-time value is ignored. Accuracy = mean over runs.

| Model | Harness | Runs | Stored acc | Re-scored acc | Wrong→right | Right→wrong |
|---|---|---:|---:|---:|---:|---:|
| qwen3:4b-instruct-2507-q4_K_M | zero_shot | 800 | 0.133 | 0.122 | 0 | 8 |
| qwen3:4b-instruct-2507-q4_K_M | cot | 800 | 0.525 | 0.526 | 1 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | pot | 800 | 0.599 | 0.599 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | react_python | 800 | 0.636 | 0.636 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | reflexion | 800 | 0.573 | 0.573 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | plan_and_execute | 800 | 0.608 | 0.604 | 0 | 3 |
| qwen3:4b-instruct-2507-q4_K_M | evo_1.7b_s0 | 800 | 0.609 | 0.609 | 0 | 0 |

12 of 5600 runs changed.
