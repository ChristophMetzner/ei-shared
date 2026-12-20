# control_v1 search: alpha, headroom and structured connectivity

**Result: within the current model, no working point has all three.** The model is neurolib's
Wilson–Cowan, with the HCP connectome and independent OU noise per node, in the near-linear
regime. `control_v0` stays the working point. The decision on what to change belongs to the
supervisor; the options are at the end.

## Why it was searched

The S2 connectivity check found that `control_v0` gives no structured connectivity:
- simulated BOLD FC correlates 0.00–0.03 with SC, for K_gl ×1–6;
- empirical HCP FC has a mean of 0.34 and correlates 0.46 with SC.

Raising K_gl far enough for FC moves the peak out of alpha and removes the headroom.

## Method

### Linear evaluator

`ei_shared.control.linear` linearises the network at its noise-free fixed point. It computes:
- the fixed point (Newton, from a low and a high start) and its stability;
- the sigmoid gains;
- the spectra of E and of the current proxy, with conduction delays;
- the SD of E;
- the zero-frequency correlation of E, which is the part of FC that BOLD passes.

Against a 60 s simulation of `control_v0` it agrees closely:
- E and proxy spectra agree within 0.98–1.03 at 2–80 Hz;
- SD of E: 0.00146 versus 0.00151;
- the fixed point agrees to 1e-6 (tested in `tests/test_linear.py`).

It takes about 0.5–1 s per candidate, compared with about a minute for criteria-v0.

### Draft criteria-v1

These are the linear forms of criteria-v0, plus a connectivity criterion. They are in
`studies/control_v1/screen.py`.

| Test | Rule |
|---|---|
| L1 stable | fixed point reached from both starts, the same, all eigenvalues < 0 |
| L2 responsive | sigmoid gain ≥ 0.05 in every node |
| L3 near-linear | SD of E ≤ 0.01 (sigma_ou 0.002) |
| L4 alpha | proxy spectrum has a local maximum in 8–13 Hz, ≥ 0.2 log10 above the minimum from 2 Hz, in ≥ 90 % of nodes |
| L5 headroom | L1 and L2 hold under every full perturbation of criteria-v0 (all nodes and hubs) |
| L6 connectivity | zero-frequency FC: mean in [0.1, 0.6], correlation with empirical HCP FC ≥ 0.3 |

### Search

1. **Screen.** A Sobol sample of 8,192 points over the nine parameters: tau_exc, tau_inh, the four
   couplings, both external inputs and K_gl (0.1–20, log scale). The script is
   `studies/control_v1/screen.py`.
2. **Optimise.** Differential evolution maximised the mean FC, with the other tests as
   penalties. It ran in two modes, about 8,000 evaluations each; the script is
   `studies/control_v1/optimise.py`.
   - "rhythm": L1–L4.
   - "all": L1–L5.
3. **Simulate.** Both optimiser results were checked with the full criteria-v0 simulations.

The summary is in `studies/control_v1/summary.json`.

## Results

### Screen

- 1,753 of 8,192 points are stable and responsive.
- 988 have headroom; 19 have an alpha rhythm; 3 have both. One point passes L6.
- None passes all six.

Largest mean FC found under each set of tests:

| Tests met | Max mean FC |
|---|---|
| stable and responsive | 0.28 (one point; the next best is 0.08) |
| plus headroom | 0.020 |
| plus alpha rhythm | 0.006 |
| plus headroom and alpha | 0.0003 |

### Optimiser

| Mode | Mean FC | r with empirical FC | Largest eigenvalue | Notes |
|---|---|---|---|---|
| rhythm (L1–L4) | 0.022 | 0.47 | −0.001 | fails headroom |
| all (L1–L5) | 0.0037 | 0.37 | −0.021 | passes all but L6 |

The rhythm point reaches its FC only by sitting at the edge of stability. Every inhibitory
perturbation then makes it unstable.

### Simulation of both points (criteria-v0)

- **"rhythm" point:**
  - alpha peak 11.7 Hz, clear in every node;
  - fails H4: unstable under 4 of the 6 full perturbations;
  - fails H5 (tau_inh).
- **"all" point:**
  - peak 13.3 Hz, just above alpha;
  - fails H4 on one perturbation (c_excinh ×0.5 on all nodes), which the linear estimate had
    at the edge;
  - passes H5.

### Reading

The FC pattern is there in every case: it correlates 0.35–0.47 with empirical FC. What is
missing is its size:
- with alpha and headroom, mean FC is at most 0.004 in the linear limit;
- even without headroom it is at most 0.02;
- empirical FC averages 0.34.

A large FC needs a slow, weakly damped network mode, which means a network near instability.
That is the same property that headroom (staying stable when inhibition is halved) rules out.
In this model the gap is about two orders of magnitude, so it is structural and not a matter of
search effort.

Five minutes of BOLD (150 samples) cannot show correlations of 0.004: their sampling SD alone is
about 0.08.

## Options

- **B: keep `control_v0` and scope FC down.**
  - FC projects use the FC pattern in long or analytic form, for example this linear estimate
    (r with empirical FC ≈ 0.35). They do not use simulated BOLD FC.
  - Empirical FC comparisons use the D-datasets.
  - Cheapest; changes no project data.
- **C1: change the noise model.** Add a shared or spatially correlated slow input (a global-signal
  component). Empirical FC contains one, and it raises FC without moving the network toward
  instability.
  - It is a modelling choice that FC projects would have to own.
  - The SC-structure of FC would still come only from the coupling.
- **C2: two agreed working points.** `control_v0` for the E/I and spectral projects, and a
  separate near-critical point for FC projects, which drops headroom for them.
  - This departs from the plan's "one working point".
- **C3: a different node model or connectome scaling.** For example, a model with a
  limit-cycle alpha rhythm, where FC arises through phase synchronisation. That means
  revisiting the near-linear criterion H3 and every result built on it.
