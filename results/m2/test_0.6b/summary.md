# m2_test_0.6b: harnesses on gsm_hard/test

n = 4 samples per task at T = 0.7 (seed = 0 + sample x 1000). pass@k: unbiased estimator, mean over tasks; 95% CI: percentile bootstrap over tasks (B = 10000). Cost: mean per run (one harness on one task, one sample); tokens = prompt + generated; time = wall clock, sandbox included.

**Caveat:** Every harness is sampled at T = 0.7 for all n samples, so pass@1 is the expected single-sample accuracy at T = 0.7, not each harness's accuracy at its own T = 0 setting.

| Model | Harness | Tasks | pass@1 [95% CI] | pass@4 [95% CI] | Calls | Tokens | Gen tok | Time (s) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3:0.6b | zero_shot | 200 | 0.019 [0.007, 0.031] | 0.055 [0.025, 0.090] | 1.00 | 125 | 21 | 0.3 | 0 |
| qwen3:0.6b | cot | 200 | 0.285 [0.237, 0.335] | 0.485 [0.415, 0.555] | 1.00 | 359 | 249 | 2.3 | 0 |
| qwen3:0.6b | pot | 200 | 0.296 [0.246, 0.349] | 0.510 [0.440, 0.580] | 1.00 | 230 | 117 | 1.1 | 0 |
| qwen3:0.6b | react_python | 200 | 0.195 [0.159, 0.233] | 0.440 [0.370, 0.510] | 1.99 | 891 | 227 | 2.4 | 0 |
| qwen3:0.6b | reflexion | 200 | 0.289 [0.240, 0.340] | 0.480 [0.410, 0.550] | 2.11 | 1011 | 457 | 4.5 | 0 |
| qwen3:0.6b | plan_and_execute | 200 | 0.147 [0.114, 0.184] | 0.320 [0.255, 0.385] | 2.00 | 664 | 276 | 2.7 | 0 |
| qwen3:0.6b | evo_0.6b_s2 | 200 | 0.285 [0.237, 0.335] | 0.485 [0.415, 0.555] | 1.00 | 359 | 249 | 1.8 | 0 |
| qwen3:0.6b | evo_1.7b_s0 | 200 | 0.388 [0.334, 0.441] | 0.580 [0.510, 0.650] | 2.00 | 842 | 355 | 2.8 | 0 |

## Harness effect per model (pass@1, best minus worst, paired bootstrap 95% CI)

| Model | Best | Worst | Difference [CI] | Tasks |
|---|---|---|---:|---:|
| qwen3:0.6b | evo_1.7b_s0 | zero_shot | +0.369 [+0.315, +0.422] | 200 |

## Contrasts (pass@1, a minus b, paired bootstrap 95% CI)

| Model | a | b | Difference [CI] | Calls a | Calls b | Tasks |
|---|---|---|---:|---:|---:|---:|
| qwen3:0.6b | evo_0.6b_s2 | pot | -0.011 [-0.064, +0.040] | 1.00 | 1.00 | 200 |
| qwen3:0.6b | evo_1.7b_s0 | pot | +0.091 [+0.049, +0.135] | 2.00 | 1.00 | 200 |

## Harness files

- evo_0.6b_s2: `results/evolve/m2_0.6b-s2-20261208-235029/best.yaml`
- evo_1.7b_s0: `results/evolve/pilot_1.7b-s0-20261207-180805/best.yaml`

Runs reused from: `results/rq1/runs.jsonl`

## Re-scoring

Correctness is re-scored from each run's stored answer text with the current `eval.score`; the run-time value is ignored. Accuracy = mean over runs.

| Model | Harness | Runs | Stored acc | Re-scored acc | Wrong→right | Right→wrong |
|---|---|---:|---:|---:|---:|---:|
| qwen3:0.6b | zero_shot | 800 | 0.019 | 0.019 | 0 | 0 |
| qwen3:0.6b | cot | 800 | 0.296 | 0.285 | 2 | 11 |
| qwen3:0.6b | pot | 800 | 0.301 | 0.296 | 3 | 7 |
| qwen3:0.6b | react_python | 800 | 0.200 | 0.195 | 0 | 4 |
| qwen3:0.6b | reflexion | 800 | 0.300 | 0.289 | 3 | 12 |
| qwen3:0.6b | plan_and_execute | 800 | 0.154 | 0.147 | 1 | 6 |
| qwen3:0.6b | evo_0.6b_s2 | 800 | 0.285 | 0.285 | 0 | 0 |
| qwen3:0.6b | evo_1.7b_s0 | 800 | 0.388 | 0.388 | 0 | 0 |

49 of 6400 runs changed.
