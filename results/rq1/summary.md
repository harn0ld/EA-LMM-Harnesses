# RQ1: hand-made harnesses on gsm_hard/test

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
| qwen3:1.7b | zero_shot | 200 | 0.044 [0.018, 0.072] | 0.050 [0.020, 0.080] | 1.00 | 120 | 15 | 0.3 | 0 |
| qwen3:1.7b | cot | 200 | 0.460 [0.399, 0.521] | 0.560 [0.490, 0.630] | 1.00 | 471 | 361 | 5.7 | 0 |
| qwen3:1.7b | pot | 200 | 0.422 [0.359, 0.484] | 0.515 [0.445, 0.585] | 1.00 | 205 | 91 | 1.5 | 0 |
| qwen3:1.7b | react_python | 200 | 0.341 [0.290, 0.395] | 0.545 [0.475, 0.615] | 1.59 | 678 | 219 | 3.8 | 0 |
| qwen3:1.7b | reflexion | 200 | 0.451 [0.390, 0.512] | 0.565 [0.495, 0.630] | 2.12 | 1438 | 742 | 13.0 | 0 |
| qwen3:1.7b | plan_and_execute | 200 | 0.440 [0.379, 0.501] | 0.550 [0.480, 0.620] | 2.00 | 793 | 379 | 6.4 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | zero_shot | 200 | 0.122 [0.081, 0.169] | 0.155 [0.105, 0.205] | 1.00 | 112 | 16 | 0.6 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | cot | 200 | 0.526 [0.464, 0.590] | 0.615 [0.550, 0.680] | 1.00 | 741 | 639 | 20.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | pot | 200 | 0.599 [0.534, 0.662] | 0.655 [0.585, 0.720] | 1.00 | 283 | 178 | 5.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | react_python | 200 | 0.636 [0.574, 0.696] | 0.695 [0.630, 0.755] | 2.32 | 1047 | 278 | 9.6 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | reflexion | 200 | 0.573 [0.509, 0.636] | 0.640 [0.575, 0.705] | 2.55 | 2898 | 1481 | 53.8 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | plan_and_execute | 200 | 0.604 [0.540, 0.666] | 0.660 [0.595, 0.725] | 2.00 | 875 | 524 | 17.2 | 0 |

## Harness effect per model (pass@1, best minus worst, paired bootstrap 95% CI)

| Model | Best | Worst | Difference [CI] | Tasks |
|---|---|---|---:|---:|
| qwen3:0.6b | pot | zero_shot | +0.278 [+0.228, +0.329] | 200 |
| qwen3:1.7b | cot | zero_shot | +0.416 [+0.350, +0.482] | 200 |
| qwen3:4b-instruct-2507-q4_K_M | react_python | zero_shot | +0.514 [+0.448, +0.579] | 200 |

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
| qwen3:1.7b | zero_shot | 800 | 0.046 | 0.044 | 0 | 2 |
| qwen3:1.7b | cot | 800 | 0.459 | 0.460 | 6 | 5 |
| qwen3:1.7b | pot | 800 | 0.441 | 0.422 | 0 | 15 |
| qwen3:1.7b | react_python | 800 | 0.357 | 0.341 | 0 | 13 |
| qwen3:1.7b | reflexion | 800 | 0.449 | 0.451 | 7 | 5 |
| qwen3:1.7b | plan_and_execute | 800 | 0.458 | 0.440 | 0 | 14 |
| qwen3:4b-instruct-2507-q4_K_M | zero_shot | 800 | 0.133 | 0.122 | 0 | 8 |
| qwen3:4b-instruct-2507-q4_K_M | cot | 800 | 0.525 | 0.526 | 1 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | pot | 800 | 0.599 | 0.599 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | react_python | 800 | 0.636 | 0.636 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | reflexion | 800 | 0.573 | 0.573 | 0 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | plan_and_execute | 800 | 0.608 | 0.604 | 0 | 3 |

128 of 14400 runs changed.
