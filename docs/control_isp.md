# The published alpha set with inhibitory plasticity

Script: [`studies/control_isp/isp_alpha.py`](../studies/control_isp/isp_alpha.py). Criteria:
[criteria-v0](control_criteria.md). Background: [wc_literature.md](wc_literature.md).

## Set-up

- **Node model:** the Deco 2009 / Abeysuriya 2018 alpha set (tau_E 10 ms, tau_I 20 ms, E→E 3.5,
  E→I 3.75, I→I 0, sigmoid gain 4 and threshold 1, P 0.31). It runs on neurolib's WC equations,
  which add the refractory factor (1 − E), with sigma_ou 0.002.
- **Plasticity (ISP):** the rule of Vogels et al. 2011, as used by Abeysuriya 2018 and Hellyer 2016:
  tau_isp · dc_inhexc/dt = I · (E − ρ), per node.
- **Closed-form end state:** at a stable fixed point the rule ends where E = ρ in every node, and
  this end state has a closed form (`isp_weights`). Running the rule itself converges to it: from
  uniform weights of 2.5, or from the closed form × 1.3, the end E lies within 0.002–0.008 of ρ
  after 250 s (tau_isp 150 ms). On the way, the start from uniform weights passes through an
  oscillating phase.

## The learned (balanced) network

Learned weights rise with network input: at ρ 0.08 and K_gl 0.4 they run from 3.4 to 5.9, highest
in the hubs.

| ρ | K_gl stable (H1–H3) | median peak | clear peak |
|---|---|---|---|
| 0.02–0.04 | 0.1–1.6 | 15–22 Hz | 0.3–0.7 of nodes |
| 0.06 | 0.1–0.8 | 13–14 Hz | 0.6–0.9 |
| **0.08** | 0.1–0.8 | **11.1–11.3 Hz** | **0.98–0.99** |
| **0.10** | 0.1–0.4 | **10.1–11.0 Hz** | **1.00** |
| 0.12 | 0.1–0.2 | 10.1–10.5 Hz | 1.00 |
| ≥ 0.15 | – (oscillates) | | |

The clear-peak shares above come from one seed. With three pooled seeds they are lower at ρ 0.06
(0.15–0.76) but stay at 0.95–1.00 for ρ 0.08–0.12.

## Perturbations

Two ways of combining plasticity with the perturbation criteria H4 (headroom) and H5
(detectability), for the 14 points with clear peaks:

**Frozen weights** (learned once, then fixed, as in Hellyer 2016): **no point passes H4.**
- Halving I→E tips every point with a clear alpha peak into oscillation.
- Halving E→I does the same at ρ ≤ 0.08.

Balancing the nodes does not by itself create headroom: the clear peak still comes from sitting
close to the Hopf bifurcation.

**Re-learned after each perturbation** (plasticity active):
- **I→E is cancelled exactly.** A factor g on the plastic weight is learned away (w → w / g), so the
  steady state is identical to the unperturbed network. H4 passes trivially and H5 can never pass
  (effect 0).
- **E→I × 0.5 and tau_I × 1.5:** the network is re-balanced and stays stable for
  - ρ 0.06–0.08 with K_gl 0.1–0.4;
  - ρ 0.10 with K_gl 0.1–0.2.

  The half perturbations (× 0.75 / × 1.25) are detectable at every such point. The strongest
  effects are on relative alpha and beta power and on the exponent, at 14–68 seed SDs.
- **So at ρ 0.08 (K_gl 0.1–0.4) and ρ 0.10 (K_gl 0.1–0.2), everything except H5 for I→E passes,
  with a clear 10–11 Hz peak in every node.**

## What this means for the thesis designs

With plasticity, a manipulation of the plastic synapse itself is invisible once the weights have
re-adapted, because mean E is clamped to ρ. A thesis that wants a visible "reduced inhibition"
effect then has three options:

1. Perturb what plasticity does not undo: E→I, tau_I, or the inhibitory population's gain or
   threshold (a_inh, mu_inh).
2. Look at the transient, before the weights re-adapt (time scale tau_isp).
3. Perturb ρ itself, i.e. a changed homeostatic set point.

Without plasticity, the alpha search ([control_criteria.md](control_criteria.md)) offers points
that pass all of criteria-v0 as they stand, at the price of non-published parameter values.
