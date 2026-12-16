# Criteria for the control working point (`criteria-v0`)

Step 1 of the control working point (prep item S2). The working point is the default every
simulation project starts from (B4, B9–B12, D3, D4), so it has to be well behaved before it is
realistic. The criteria are checked by `ei_shared.control.criteria.evaluate`; thresholds are in
`THRESHOLDS` and named `criteria-v0`. Spectral features use `spectral-v1`
([docs/spectral_v1.md](spectral_v1.md)).

## What a candidate is

All 80 nodes of neurolib's connectome share one set of WC parameters (c_excinh, c_inhexc, tau_inh,
exc_ext; the rest at neurolib defaults), plus global coupling K_gl and noise sigma_ou. Conduction
speed 20 m/s, dt 0.1 ms. The simulations use `ei_shared.network`, which reproduces neurolib's WC
network bit for bit and also lets parameters differ between nodes (neurolib 0.6.2 allows that only
for the external input); node-level perturbations need it.

## Hard criteria

| | criterion | test | why |
|---|---|---|---|
| H1 | stable | without noise, from E = I = 0 and from E = I = 0.5, every node settles within 3 s (E varies by < 1e-4 over the last second) and both starts end in the same state (< 1e-3) | a noise-driven working point; no limit cycle, no second attractor |
| H2 | responsive | at that state, the sigmoid gain of E and I is ≥ 0.05 of its maximum in every node | no silent or saturated node (same rule as D1) |
| H3 | near-linear | with noise, the SD of E is ≤ 0.01 in every node (one seed, 10 s) | above that, spectral peaks stop showing the node's resonance ([spectral_v1](spectral_v1.md), caveat 1) |
| H4 | headroom | H1–H3 still hold (SD of E ≤ 0.02) with c_inhexc × 0.5, c_excinh × 0.5 or tau_inh × 1.5, applied to all nodes and to the target set | patients and scenarios must stay valid at the strongest planned perturbation (B10, B12, D3) |
| H5 | detectable | c_inhexc × 0.75, c_excinh × 0.75 and tau_inh × 1.25, applied to all nodes, each move at least one core feature (peak frequency, exponent, relative alpha, beta or gamma power) of the median node by ≥ 2 seed SDs (3 seeds) | a moderate perturbation must leave a trace, or B9–B12 have nothing to find |

The target set is provisional: the 10 nodes with the largest in-strength, the hubs that receive the
most network input and so tip over first. Once region labels exist (S7), H4 can use real networks.

## Soft targets (ranking of candidates that pass)

1. Peak frequency of the median node in alpha (8–13 Hz); if none passes, the closest in beta
   (13–30 Hz). Score: distance from the alpha band in Hz, or 10 + distance from the beta band.
2. Many nodes with a clear peak (peak power ≥ 1; below that a peak may be a bump of the proxy).
3. Small fluctuations (margin to H3).

Recorded but not used for ranking: aperiodic exponent (a slope across the proxy's knee, no
empirical target exists), relative band power, spread of peak frequency across nodes.

## Differences from the plan

- **Exponent range dropped as a target.** With `spectral-v1` the exponent is a model-internal slope
  (spectral_v1.md), so a "plausible" range from EEG would be meaningless.
- **H3 added.** It came out of step 0: without it the peak of a candidate says little about its
  dynamics.
- **Local perturbations** are tested on a provisional hub set, since region labels are not there yet.

## Cost

Screen (H1–H3): about 4 s per candidate on one core. Full check (H1–H5 and features with 3 seeds):
about 30 s.

## Pilot (384 candidates)

Grid: c_excinh 10/15/20, c_inhexc 16/20/24/28, tau_inh 8.5/14/23/30 ms, exc_ext 0.25–1.0, K_gl
0.3/0.6, sigma_ou 0.002.

| stage | result |
|---|---|
| H1–H3 (screen) | 210 pass. H1 fails mainly at exc_ext ≥ 0.75 (oscillation), H2 at exc_ext 0.25 with c_inhexc 28 (silent) |
| H4 headroom | 24 % of those pass. Binding: c_excinh × 0.5 (28–33 % pass), then c_inhexc × 0.5 (46–50 %); tau_inh × 1.5 always passes |
| H5 detectable | 66 % pass; c_inhexc moves the exponent, tau_inh the alpha/beta power |
| all hard criteria | 41 pass |

**The 41 that pass have no resonance.** They lie deep in the stable region (exc_ext 0.25–0.5); at
most 1 % of their nodes show a clear peak, so their "peak" at about 29 Hz is the bump of the proxy.
Candidates with clear peaks lie near the oscillation boundary and have less headroom. Of 61
candidates with a clear peak in at least half the nodes, none tolerates c_inhexc and c_excinh × 0.5;
14 tolerate × 0.7 for both. Their peaks lie at 26–33 Hz. No candidate in the pilot reaches alpha
with clear peaks: where peaks are clear, they follow tau_inh only weakly (33 Hz at 8.5 ms, 26 Hz at
30 ms).

Stability and headroom pull against resonance. Which to give up is a decision for the portfolio,
not a threshold to tune; it is open.

## Wider search (4,096 candidates)

Script: [`studies/control_v0/wide_search.py`](../studies/control_v0/wide_search.py) (scrambled Sobol
sample, seed 20261216; about 75 min on the laptop). It adds the parameters the pilot held at
neurolib defaults: tau_exc 2–10 ms, c_excexc 8–24, c_inhinh 0–10, inh_ext 0–2, and widens tau_inh
(5–60 ms), c_inhexc (8–35), exc_ext (0–1.5) and K_gl (0.1–1.2). sigma_ou 0.002.

| stage | candidates |
|---|---|
| sampled | 4,096 |
| H1–H3 | 1,119 |
| … with a clear peak in ≥ half the nodes (one seed) | 361 (14 of them in alpha) |
| … still stable and responsive with c_inhexc or c_excinh × 0.5 | 70 (none in alpha) |
| all hard criteria H1–H5 | 65 |
| … with a clear peak in ≥ half the nodes (3 seeds pooled) | **26**, peaks 13.9–30.3 Hz |

The 65 are in [`studies/control_v0/passing_candidates.csv`](../studies/control_v0/passing_candidates.csv).

**Resonance and full headroom do go together**, outside neurolib's defaults. What the 26 share: a
slower excitatory population (tau_exc 4–10 ms against neurolib's 2.5 ms; the slower, the lower the
peak, Spearman −0.54), weak recurrent excitation (c_excexc mostly 9–15 against 16) and strong
external drive (exc_ext 0.9–1.5). The lowest peak, 13.9 Hz at the alpha/beta border, has
tau_exc 9.9 ms and c_inhexc 34 – both at the upper edge of the sampled range, so alpha may lie just
beyond it.

**The screen's clear-peak share is optimistic.** From one seed it was 0.68 (median of the 65), from
three pooled seeds 0.34: single-seed spectra have random bumps that pass for peaks. Filters on clear
peaks should use pooled spectra.

## Focused search towards alpha (2,048 candidates)

Script: [`studies/control_v0/alpha_search.py`](../studies/control_v0/alpha_search.py) (Sobol, seed
20261217). It samples around the wide search's lowest-frequency candidates with the ranges extended:
tau_exc 5–25 ms, tau_inh 10–60 ms, c_inhexc 15–55, exc_ext 0.8–2.5. Clear peaks are judged on
three pooled seeds.

| stage | candidates |
|---|---|
| sampled | 2,048 |
| H1–H3 | 1,596 |
| … median peak ≤ 16 Hz (one seed) | 413 |
| … clear peak in ≥ half the nodes and median peak ≤ 14 Hz (3 seeds pooled) | 190 |
| … still stable and responsive with c_inhexc or c_excinh × 0.5 | 66 |
| all hard criteria H1–H5 | **66**, peaks 9.2–14.0 Hz |
| … median peak ≤ 13 Hz | 44 |
| … and a clear peak in ≥ 90 % of the nodes | **26** |

The 66 are listed in
[`studies/control_v0/alpha_passing_candidates.csv`](../studies/control_v0/alpha_passing_candidates.csv),
sorted by score.

**Alpha with full headroom exists.** All 26 clear-alpha candidates share the same signature:
- slow populations: tau_exc 12–25 ms (median 20) and tau_inh 21–57 ms;
- strong drive: exc_ext 1.5–2.4;
- strong inhibition onto E: c_inhexc 18–55, median 36;
- strong E→I: c_excinh median 23.

The best one by score, cand 1135, has tau_exc 23.6, tau_inh 26.2, c_excexc 11.4, c_excinh 31.1,
c_inhexc 33.5, c_inhinh 1.3, exc_ext 1.93, inh_ext 0.02 and K_gl 0.47. It peaks at 11.9 Hz (IQR
2.1) with a clear peak in every node; its exponent is 2.5 and its relative alpha power 0.34.

**Compared with the literature** ([wc_literature.md](wc_literature.md)), these points are slower
(tau_exc about 20 ms against the published alpha set's 10 ms). Their inhibition is also stronger:
in a·c terms, I→E is 54 against 10–18 and E→I is 35 against 15–30. Strong inhibition is what buys
the headroom.

**Step 3** re-checked the three best clear-alpha candidates (1135, 63, 1919) on 20 fresh seeds ×
60 s, under every perturbation and at finer time steps. 1135 and 1919 passed; 1135 is the working
point `control_v0`. See [control_v0.md](control_v0.md).
