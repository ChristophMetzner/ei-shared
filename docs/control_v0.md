# Control working point `control_v0`

Step 3 of the control working point (prep item S2): the finalists of the alpha search
([control_criteria.md](control_criteria.md)) re-checked on long runs and fresh seeds, and the
working point chosen. The point is stored in
[`src/ei_shared/control/control_v0.yaml`](../src/ei_shared/control/control_v0.yaml) and loaded
with `ei_shared.control.working_point`:

```python
from ei_shared import network
from ei_shared.control import working_point as wp

params, node = wp.setup()  # the working point
params, node = wp.setup(
    perturb={"c_inhexc": 0.5},  # I→E halved in the 10 hubs
    nodes=wp.target_nodes(),
)
r = network.simulate(params, node, duration_ms=62_000, seed=1)  # drop the first 2 s
```

## The point

| | value |
|---|---|
| tau_exc, tau_inh | 23.61, 26.24 ms |
| c_excexc, c_excinh, c_inhexc, c_inhinh | 11.40, 31.07, 33.54, 1.31 |
| exc_ext, inh_ext | 1.932, 0.015 |
| a, mu (E and I) | 1.5, 3.0 (neurolib defaults) |
| K_gl | 0.471 |
| sigma_ou, tau_ou | 0.002, 5 ms |
| connectome, speed, dt | neurolib `hcp` (80 regions), 20 m/s, 0.1 ms |

Every node has the same parameters. The YAML spells out every value, so the point does not change
if neurolib's defaults do.

## Why the search results needed confirming

The search judged each candidate on 10 s runs with 1–3 seeds, and those same seeds chose the
winners. Step 3 re-ran the three best clear-alpha candidates from the search (1135, 63, 1919) on 20
fresh seeds (2000–2019), 60 s each after a 2 s transient. The rules were written into
[`studies/control_v0/confirm.py`](../studies/control_v0/confirm.py) before the runs:

- **C1 baseline.** Over 20 seeds × 60 s:
  - every seed is near-linear (max SD of E ≤ 0.01);
  - the median node's peak is in 8–13 Hz in ≥ 90 % of seeds;
  - ≥ 90 % of nodes have a clear peak.
- **C2 headroom.** Each full perturbation (c_inhexc × 0.5, c_excinh × 0.5, tau_inh × 1.5; on all
  nodes and on the 10 hubs) must:
  - be stable and responsive (noise-free check);
  - stay near-linear (max SD ≤ 0.02) in every seed.
- **C3 detectable.** Each half perturbation (× 0.75, × 0.75, × 1.25; all nodes) shifts a core
  feature of the median node by ≥ 2 baseline seed SDs.
- **C4 time step.** At dt 0.05 and 0.025 ms:
  - the noise-free checks still hold;
  - the median node's features agree with dt 0.1 to within 0.5 Hz (peak), 0.1 (exponent) and 0.03
    (relative alpha power).

  This used 5 seeds: 60 s at dt 0.05 and 30 s at dt 0.025, to bound memory.

Total: 3 × 13 conditions × 20 seeds plus the time-step runs, about an hour on the laptop.

The working point is the confirmed candidate with the best soft score (the search's ranking),
recomputed on the 20-seed baseline.

## Results

| | 1135 | 63 | 1919 |
|---|---|---|---|
| median peak (Hz), mean ± SD over seeds | 12.63 ± 0.11 | 11.28 ± 0.26 | 10.12 ± 0.35 |
| seeds with the peak in alpha | 20 / 20 | 20 / 20 | 20 / 20 |
| nodes with a clear peak | 1.00 | 1.00 | 0.93 |
| peak IQR over nodes (Hz) | 2.7 | 1.8 | 1.8 |
| aperiodic exponent | 2.496 ± 0.004 | 2.539 ± 0.003 | 2.474 ± 0.004 |
| relative alpha power | 0.340 ± 0.003 | 0.373 ± 0.003 | 0.351 ± 0.002 |
| max SD of E, baseline / worst full perturbation | 0.0015 / 0.0029 | 0.0016 / 0.0027 | 0.0017 / 0.0029 |
| C3 weakest half perturbation (best feature) | 22.4 SD | 14.7 SD | 18.0 SD |
| C4 peak shift at dt 0.05 / 0.025 (Hz) | +0.03 / −0.42 | −0.22 / **−0.53** | −0.05 / −0.25 |
| C1 C2 C3 C4 | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ |
| soft score (20 seeds) | **0.015** | (0.016) | 0.092 |

- **Two candidates confirmed: 1135 and 1919.** Candidate 63 failed only C4: its peak moves by
  0.53 Hz at dt 0.025, against a tolerance of 0.5.
- **Headroom is ample.** Under every full perturbation the largest fluctuation stays at about
  0.003, a seventh of the 0.02 limit.
- **Perturbations are easy to see.** With 20 seeds, each half perturbation on all nodes moves the
  median node's most sensitive feature by 22–25 seed SDs in 1135 (15–30 across the finalists; all
  p < 1e-34). Most often it shows in relative gamma or beta power, rarely in the peak frequency.
- **Hub perturbations stay local.** Perturbing only the 10 hubs shifts the median over all nodes
  by at most 1.8 SD. The median over the hubs moves by 18–37 SD in its most sensitive feature
  (1135):

  | full perturbation, hubs only | largest effects on the hub median (seed SDs) |
  |---|---|
  | c_inhexc × 0.5 | relative gamma 25, exponent 10.5, relative beta 10 |
  | c_excinh × 0.5 | relative gamma 37, exponent 19, relative beta 18 |
  | tau_inh × 1.5 | relative beta 18, relative gamma 8, relative alpha 7 |

- **The time step mostly matters at 0.025 ms.** All three peaks move down by 0.25–0.53 Hz there;
  exponents and powers barely change (≤ 0.014 and ≤ 0.003). Use dt 0.1 ms throughout, as in the
  searches. If a project needs a finer dt, it should report the shift.

## Choice: candidate 1135

By the rule fixed beforehand, candidate 1135 is the working point. Its soft score is 0.015
against 1919's 0.092; the difference is 1919's share of clear peaks (0.93 against 1.00).

Things to know about it:

- **The peak sits near the top of alpha.**
  - The median node is at 12.6 Hz.
  - Peaks vary more between nodes than in the other two finalists (IQR 2.7 Hz), so some nodes
    peak in low beta.
  - Relative beta power (0.24) is higher than in 63 or 1919 (0.16–0.18).
- **Candidate 1919 is the documented alternate.** It is a more classic 10 Hz alpha, at the cost
  of a few nodes without a clear peak. A project that needs a central alpha peak can start from it
  (`alpha_passing_candidates.csv`, cand 1919), and should say so.
- **The parameters are far from the published ones.**
  - Time constants (24 and 26 ms) and drive are well above the usual WC values.
  - In a·c terms, inhibition is 2–3 times stronger than in the published alpha set.
  - The reason is the headroom criterion. The published set reaches alpha with much weaker
    inhibition, but halving I→E makes it oscillate. The literature keeps such networks stable with
    inhibitory plasticity instead ([wc_literature.md](wc_literature.md),
    [control_isp.md](control_isp.md)).
  - Theses that compare with published WC fits should state this departure.
- **The target set is provisional:** the 10 nodes with the largest in-strength. Projects with a
  real target network (D3, D4) replace it and should re-check that the full perturbation on their
  target stays stable (`criteria.check_dynamics`).

## Reproducing

```
python studies/control_v0/confirm.py <out-folder>          # about 1 h, 3 workers
python -m pytest tests/test_working_point.py               # fast checks of the stored point
```

`confirm.py` caches each stage as a parquet file in the output folder and writes
`confirm_summary.parquet`. The tests check that:
- the YAML matches `criteria-v0`;
- the point is stable and responsive;
- a 10 s run peaks in alpha.
