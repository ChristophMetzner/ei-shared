# Benchmark: intel-core-i5-1235u-10c-16gb

2026-12-14 · preset `full` · ei-shared 0.1.0 · 4.9 min

CPU: 12th Gen Intel(R) Core(TM) i5-1235U (10 cores / 12 threads) · RAM 15.7 GB · Windows 11 · neurolib 0.6.2 · numba 0.68.1

## Single runs (one core, 80 nodes)

| simulated s | dt ms | BOLD | wall s (median) | wall s per simulated min | document s | ratio to document |
|---|---|---|---|---|---|---|
| 10.00 | 0.10 | False | 1.15 | 6.90 | 3.30 | 0.35 |
| 10.00 | 0.20 | False | 0.55 | 3.31 | – | – |
| 10.00 | 0.50 | False | 0.24 | 1.46 | – | – |
| 60.00 | 0.10 | False | 6.61 | 6.61 | 19.50 | 0.34 |
| 60.00 | 0.10 | True | 8.79 | 8.79 | 27.00 | 0.33 |
| 60.00 | 0.20 | False | 3.16 | 3.16 | – | – |
| 60.00 | 0.50 | False | 1.40 | 1.40 | – | – |
| 120.00 | 0.10 | True | 19.72 | 9.86 | – | – |

10 min of BOLD, extrapolated from the longest BOLD run: **1.6 min** (document: 4.5 min).

First run in a new Python process (numba compilation): 2.2 s extra.

## Parallel runs

Each run simulates 20 s.

| runs at once | wall s per run | efficiency | throughput (× one core) |
|---|---|---|---|
| 1 | 2.26 | 1.00 | 1.00 |
| 4 | 4.04 | 0.56 | 2.24 |
| 10 | 9.27 | 0.24 | 2.44 |
| 12 | 8.01 | 0.28 | 3.39 |

Best throughput: 3.4× one core, with 12 runs at once. The document's core-hour estimates assume one core per run.

## Memory

60 s at dt = 0.1 ms: peak 2073 MB per process (1836 MB for the run itself).

## Accuracy (provisional features)

Shift of each variant's median from the reference (dt = 0.1 ms, 60 s), in units of the reference's SD across seeds. |shift| ≤ 1 means the variant changes the feature less than another noise seed would. Features are stand-ins until S3; the systematic study is part of B7.

**noise_driven**

| feature | 4x10s | dt_0.2ms | dt_0.5ms |
|---|---|---|---|
| fc_mean | -0.39 | -1.51 | -2.29 |
| fc_sd | 154.21 | 0.37 | -5.97 |
| peak_freq_hz | 6.28 | 3.14 | 10.20 |
| relpow_alpha | -2.61 | -5.02 | -19.87 |
| relpow_beta | -0.68 | -3.37 | -15.01 |
| relpow_gamma | -0.67 | 13.30 | 48.69 |
| relpow_theta | -0.21 | -1.99 | -11.92 |

**oscillatory**

| feature | 4x10s | dt_0.2ms | dt_0.5ms |
|---|---|---|---|
| fc_mean | 0.56 | -0.08 | -1.09 |
| fc_sd | 87.00 | 3.68 | 16.98 |
| peak_freq_hz | 0.56 | -4.47 | -15.65 |
| relpow_alpha | -0.91 | -3.81 | -12.22 |
| relpow_beta | 1.82 | -6.03 | -19.83 |
| relpow_gamma | -0.09 | 1.58 | 2.49 |
| relpow_theta | -1.10 | -4.57 | -12.80 |
