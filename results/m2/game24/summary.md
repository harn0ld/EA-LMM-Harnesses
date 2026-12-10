# m2_game24: harnesses on game24/test

n = 4 samples per task at T = 0.7 (seed = 0 + sample x 1000). pass@k: unbiased estimator, mean over tasks; 95% CI: percentile bootstrap over tasks (B = 10000). Cost: mean per run (one harness on one task, one sample); tokens = prompt + generated; time = wall clock, sandbox included.

**Caveat:** Every harness is sampled at T = 0.7 for all n samples, so pass@1 is the expected single-sample accuracy at T = 0.7, not each harness's accuracy at its own T = 0 setting.

| Model | Harness | Tasks | pass@1 [95% CI] | pass@4 [95% CI] | Calls | Tokens | Gen tok | Time (s) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3:1.7b | cot | 100 | 0.003 [0.000, 0.007] | 0.010 [0.000, 0.030] | 1.00 | 812 | 731 | 11.7 | 0 |
| qwen3:1.7b | evo_1.7b_s0 | 100 | 0.013 [0.003, 0.028] | 0.040 [0.010, 0.080] | 2.00 | 1805 | 898 | 16.1 | 0 |

## Harness effect per model (pass@1, best minus worst, paired bootstrap 95% CI)

| Model | Best | Worst | Difference [CI] | Tasks |
|---|---|---|---:|---:|
| qwen3:1.7b | evo_1.7b_s0 | cot | +0.010 [+0.003, +0.020] | 100 |

## Contrasts (pass@1, a minus b, paired bootstrap 95% CI)

| Model | a | b | Difference [CI] | Calls a | Calls b | Tasks |
|---|---|---|---:|---:|---:|---:|
| qwen3:1.7b | evo_1.7b_s0 | cot | +0.010 [+0.003, +0.020] | 2.00 | 1.00 | 100 |

## Harness files

- evo_1.7b_s0: `results/evolve/pilot_1.7b-s0-20261207-180805/best.yaml`

## Re-scoring

Correctness is re-scored from each run's stored answer text with the current `eval.score`; the run-time value is ignored. Accuracy = mean over runs.

| Model | Harness | Runs | Stored acc | Re-scored acc | Wrong→right | Right→wrong |
|---|---|---:|---:|---:|---:|---:|
| qwen3:1.7b | cot | 400 | 0.003 | 0.003 | 0 | 0 |
| qwen3:1.7b | evo_1.7b_s0 | 400 | 0.013 | 0.013 | 0 | 0 |

0 of 800 runs changed.
