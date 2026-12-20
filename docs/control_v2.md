# control_v2: first search against criteria-v1 (damped Wilson–Cowan, no plasticity)

Status: search paused for a decision (see "What it means"). Scripts: `studies/criteria_v1/`.
All scores against the MEG reference live outside the repository (the scripts refuse to write
inside it); this note gives model values, and comparisons with the public HCP BOLD data,
only.

## What was run

1. **Linear scorer** (`linear_score.py`): F1–F3 from the linearisation at the fixed point.
   - F1: correlation of E at zero frequency vs the HCP group FC.
   - F2: from the cross-spectra of the current proxy: raw AEC ≈ Σ|S_xy|² / √(ΣS_xx² ΣS_yy²);
     orthogonalised AEC keeps only (Im S_xy)². Exact for Gaussian signals up to the envelope
     filter.
   - F3: the proxy spectrum with the reference settings.
2. **Screen** (`screen_wc.py`): Sobol sample of 2¹³ over A2/A3 ranges plus coupling and input
   (tau_exc 2–12, tau_inh 2–25 ms, c_* , exc_ext, inh_ext, K_gl 0.1–20, speed 3–20 m/s),
   sigma_ou 0.002.
3. **Optimiser** (`optimise_wc.py`): differential evolution (60 generations × 100) on the
   shortfalls of F2b (in decades), F1a/F1b, F3a, and SD(E) ≤ 0.01.
4. **Simulation check** (`simulate_score.py`): 600 s per seed; spectra and AEC exactly as the
   reference features, BOLD at TR 0.72 s.

## The linear proxies hold, after two pipeline fixes

Simulation of the optimiser's best point vs its linear prediction:

| | linear | simulation |
|---|---|---|
| BOLD FC pattern r (F1a) | 0.65 | 0.66 |
| BOLD FC mean (F1b) | 0.38 | 0.41 |
| exponent (2–40 Hz) | 1.05 | 1.05 |
| posterior alpha (Hz) | 11.3 | 11.4 |
| raw AEC alpha, mean | 0.017 | 0.019 |
| orthogonalised AEC alpha / beta, mean | 0.0004 / 0.0003 | 0.004 / 0.011 |

The simulated orthogonalised AEC sits at the estimation floor of 238 s; the linear value is the
better estimate of the true one.

Two bugs found on the way, both fixed:

- **AEC of model signals** (`ei_shared.envelope_fc.band_aec`): `resample_poly` pads with zeros;
  the current proxy's mean is ~100× its SD, so both ends get the same step in every channel, the
  band-pass rings on it, and the raw AEC came out ~0.8 for every pair. Channels are now demeaned
  first (no change for zero-mean MEG source signals). Test added.
- **BOLD input**: neurolib's WC convention feeds the balloon model E × 50. At fixed points
  E ≈ 0.1–0.2 that drives resting flow to ~15× baseline, where BOLD barely responds (gain ~350×
  lower) and BOLD FC collapses (mean 0.04 instead of 0.25 for the same E). The balloon model
  expects activity relative to rest, so `simulate_score` now feeds 50 × (E − resting E).
  The S2 subject simulator (`ei_shared.sim`) has the same fix since `reference-v1`
  (2026-12-20).
  control_v0's S2 conclusion stands: its linear BOLD FC is ~0.0003 anyway.

And one numerical fix: the fixed-point solver (`ei_shared.control.linear`) used a damped Newton
search that could stall near a fold, so its verdict depended on the number of BLAS threads. It
now uses pseudo-transient continuation (implicit-Euler steps of the dynamics, growing into
Newton near the fixed point); verdicts no longer depend on threads. Checked against ODE
integration from both starts on 150 random screen points: 140 of 143 converged verdicts agree;
3 points (2 %) that the integration calls bistable are called single-state. Not yet resolved:
these may be slow ghosts the integration had not left after 5 s. The screen was rerun with the
new solver; all conclusions below hold for both runs.

## Results

- **F1 (BOLD FC) is reachable.** The optimiser's best point gives r 0.66 with the HCP group FC
  (log-SC baseline 0.46, LOO ceiling 0.82) and mean FC 0.41, in simulation.
- **Spectra** at the same point: posterior alpha 11.4 Hz, aperiodic exponent 1.05 (table
  above).
- **No alpha topography.** With homogeneous nodes the occipital/frontal ratio is 0.9–1.3 in
  the whole screen; the connectome alone does not make occipital alpha.
- **Envelope FC is tiny everywhere.** The best orthogonalised AEC over the screen and
  optimiser is ~0.002 (linear); raw AEC stays ≤ 0.06.
- **More noise does not help.** At 3× and 8× sigma_ou (SD(E) up to 0.02) every MEG FC value is
  unchanged: the network stays effectively linear, so no slow common amplitude modulation
  appears.

## What it means

In a damped network driven by noise, signals are close to Gaussian, and the envelope
correlation of two signals is then set by their coherence: AEC ≈ |coherency|², orthogonalised
AEC ≈ (Im coherency)². Substantial orthogonalised AEC would need substantial lagged coherence
between most pairs, which a damped, stable network far from a collective instability does not
produce. At the best point, 10 Hz coherence is high for a few pairs (|coherency|² up to 0.7) but
negligible for most (median < 0.001), and the strong pairs are close to in phase (|Im coherency|
≤ 0.18), which orthogonalisation removes. So orthogonalised envelope FC needs one of:

1. **A nonlinear regime**: close to a collective (network) Hopf bifurcation in the alpha/beta
   band, where transient synchronisation produces slow, shared amplitude fluctuations (Cabral
   2014/2022, Deco 2017). This is what the planned Stuart–Landau comparator would test; in
   its damped, linear range it shares the Gaussian limit above.
2. **A measurement model**: forward model plus source reconstruction, so the model's signals
   carry the same residual leakage as the data. Pairwise orthogonalisation does not remove
   multi-source ("ghost") leakage, so part of the empirical orthogonalised AEC may not be neural.
3. **A different target**: score F2 by pattern only (F2a), with the magnitude (F2b) reported.

Alpha topography (F3b) needs a decision too: regional heterogeneity (for example a gradient on one node parameter
along a T1w/T2w-like map) or dropping it to report-only.

## Follow-up: the nonlinear regime (decision 2026-12-17: try it before the alternatives)

Scripts: `studies/criteria_v1/instability.py`, `stuart_landau.py`, `scan_sl.py`.

### Wilson–Cowan: coupling leads to a fold, not to collective oscillation

- `instability.py` runs the delayed network without noise from its fixed point plus a small kick
  and measures whether the kick grows.
- Raising K_gl (×0.8–4) at the best point never destabilises it; mean E climbs from 0.19 to 0.48
  and the nodes saturate.
- Raising only the coupling gain (K_gl × f, with each node's exc_ext lowered so the fixed point
  stays put) loses the active state at f ≈ 1.2: the network drops to E ≈ 0.01. The best point
  sits near a fold (a slow real mode, which is what gives it BOLD FC), not near an oscillatory
  instability.

### Stuart–Landau comparator (Cabral et al. 2022 form)

dz_n/dt = z_n(a + iω − |z_n|²) + K Σ_p C_np (z_p(t − τ_np) − z_n) + β η_n, with C normalised to
mean 1, τ_np = MD·L_np/mean(L), a = −5 /s, ω = 2π·40 Hz. MEG proxy Re z; BOLD from |z|.

- **With diffusive coupling and a < 0, z = 0 is stable for any K and any delays.** For an
  eigenvector v with largest |v_n|, |λ − a − iω + K R_n| ≤ K Σ_p C_np |e^{−λτ_np}| ≤ K R_n when
  Re λ ≥ 0 (R_n the row sum), which forces Re λ ≤ a < 0, a contradiction. Collective modes form
  (the spectral peak moves from 40 Hz to 4–17 Hz as K grows) but stay damped, so at Cabral's noise
  level (β = 0.001) the network is linear and Gaussian (amplitude CV 0.523, the Rayleigh value) in
  all 56 points of the K (0.5–64) × MD (0–20 ms) grid.
- **Strong collective modes give much larger orthogonalised AEC, from one global mode.** At
  K = 32, MD = 3 ms the alpha orthogonalised AEC is ~0.08, and one global mode dominates (raw
  AEC 0.75). At K = 16, MD = 6–9 ms, alpha falls at 8–11 Hz with orthogonalised AEC ~0.03.
- **Noise up to β = 3 only scales the amplitude**; every FC value is unchanged.
- **Only very strong noise (β ≥ 100) reaches the nonlinear regime**, and there saturation
  decorrelates the nodes: orthogonalised AEC falls towards 0.
- Its spectra: the aperiodic exponent is −1 to +0.6 (2–40 Hz), with the 40 Hz node
  peak dominant at weak coupling.

### Conclusion

With damped nodes (A1), neither model reaches a regime with shared slow amplitude fluctuations:
the WC network meets a fold first, and the diffusively coupled SL network cannot lose stability
at all. Envelope FC then follows coherence, which gives either very little (WC) or one global
mode (SL). The remaining routes:

1. **Self-sustained nodes** (relax A1: SL with a ≥ 0 or Kuramoto-type phase oscillators with
   delays, Cabral 2014), where amplitude or synchrony fluctuates slowly through the network.
   This conflicts with the damped-node choice and with E/I perturbation of a damped node.
2. **Additive (not diffusive) coupling for SL**, which can destabilise collective modes with
   damped nodes; Cabral's MOMs as transients near that boundary.
3. The earlier alternatives: a measurement (leakage) model, or MEG FC by pattern only.

## Follow-up 2: Stuart–Landau with driven coupling (decision 2026-12-17: test route 2 first)

The "− z_n" term is dropped: dz_n/dt = z_n(a + iω − |z_n|²) + K Σ_p C_np z_p(t − τ_np) + β η_n
(`stuart_landau.simulate(..., coupling="driven")`). Nodes stay damped (a = −5 /s, A1);
β = 0.001. Scripts: `stuart_landau.growth_rate`, `stuart_landau.k_crit`, `scan_sl_driven.py`.

- **The network mode now loses stability.** Without delays the noise-free growth rate is exactly
  a + K λ_max(C) (λ_max = 105.8 after normalisation, so K_0 = |a|/λ_max = 0.047). Delays raise
  the threshold k_crit only slightly at f_node = 10 Hz (×1.00–1.09 for MD 0–15 ms) and more at
  40 Hz (×1.07–1.66). The unstable mode oscillates at the node frequency (9.7–10 Hz, 39.5–40 Hz),
  not at a slower collective frequency.
- **Scan:** f_node ∈ {10, 40} Hz × MD ∈ {0, 3, 6, 10, 15} ms × K/k_crit ∈ {0.8 … 3}
  (120 points, 238 s each, MEG features only).
- **Below threshold** (K ≤ 0.98 k_crit) the network is linear and Gaussian (amplitude CV 0.52):
  orthogonalised AEC ≤ 0.04, while raw AEC rises towards the threshold as the
  leading (global) mode slows down.
- **At and above threshold** the leading eigenmode of C takes over. Raw AEC is ≈ 1 everywhere
  (all envelopes are the same signal); with delays (MD ≥ 3 ms, 10 Hz nodes) orthogonalised alpha
  AEC jumps to 0.4–0.98, but it is the pattern of the one leading mode. Well above threshold (K ≥ 1.25 k_crit) the amplitude is constant
  (CV → 0): a deterministic collective limit cycle.
- **Right at threshold** (K = k_crit) the dynamics is intermittent (amplitude CV 0.3–0.94), the
  one place with large slow envelope fluctuations, but these are again global (raw AEC
  0.4–1.0).
- Spectra with 10 Hz nodes: alpha at 9.3–10 Hz, aperiodic exponent 1.15 below threshold and
  1.2–2.1 above, occipital/frontal alpha ratio 1.0 (homogeneous nodes).
  40 Hz nodes give no alpha peak.

**Conclusion.** Driven coupling does give damped nodes a network instability, but homogeneous
nodes then lock into the leading eigenmode of C: envelope FC becomes global rather than
structured. BOLD scoring was skipped for this scan. What could still break the single global
mode: regional heterogeneity (node frequency or damping, as Deco et al. 2017 do for a), which
is also what an alpha topography needs; otherwise route 1 (self-sustained nodes) or route 3 remain.

## Follow-up 3: driven coupling with regional differences (decision 2026-12-17)

Per node: a_n = −5 − da·(1 − g_n) /s and f_n = 10 Hz + σ_f·ξ_n, with g a data-free gradient in
[0, 1] (1 = least damped) and ξ a fixed random draw (centred, unit SD, seed `het_seed`).
Gradients (`stuart_landau.gradient`): `pa` posterior→anterior from the AAL2 centroids (y MNI);
`hier` the Yeo-7 networks in sensory→transmodal order (visual 1 … default 0), a stand-in for a
T1w/T2w-type hierarchy (r = 0.65 between the two). Scripts: `scan_sl_het.py`, `confirm_sl_het.py`.

- **Regional differences localise the unstable mode.** At 1.02 k_crit (MD 3 ms) its participation
  ratio falls from 0.70 (homogeneous) to 0.29–0.48, and it moves posterior (r with `pa` up to
  0.80). Frequency spread raises k_crit (×1.5–2.5 for σ_f = 1–2 Hz).
- **Scan** (150 points, 120 s): {none, pa, hier} × da {5, 15} × σ_f {0, 1, 2} Hz × MD {3, 10} ms
  × K/k_crit {0.98, 1.0, 1.1, 1.5, 2.5}. Above threshold every variant still locks into one mode
  (raw AEC 0.96–1.0, occipital/frontal ratio 1.0). Just below threshold, with da = 15 and
  σ_f = 1 Hz, the network no longer locks into one mode (confirmation below).
- **Confirmation** (600 s per point, MEG on the first 238 s, BOLD from the amplitude over all;
  five frequency draws; k_crit to 0.2 %; da 15, σ_f 1 Hz, MD 3 ms):

  | | `hier`, K = 0.98 k_crit | `pa`, K = 0.98 k_crit | `pa`, K = 0.95 k_crit |
  |---|---|---|---|
  | alpha orth AEC mean | 0.04–0.12 | 0.07–0.19 | 0.03–0.08 |
  | BOLD FC pattern r (F1a ≥ 0.40) | 0.40–0.56 | 0.53–0.63 | 0.42–0.55 |
  | BOLD FC mean (F1b 0.235–0.491) | 0.13–0.28 | 0.20–0.43 | 0.08–0.18 |
  | aperiodic exponent | 1.07–1.10 | 1.09–1.10 | 1.08–1.11 |
  | posterior alpha peak | 9.4–10.8 Hz | 9.5–10.5 Hz | 9.5–10.5 Hz |
  | occipital/frontal alpha | 1.8–2.0 | 1.8–2.0 | 1.8–2.0 |

  At K = k_crit the network bursts (amplitude CV 0.36–0.60; mean BOLD FC 0.5–0.97).
- **Mechanism: still linear.** The amplitude CV is the Gaussian 0.52 at every point in the table.
  The gradient splits the near-critical dynamics into several regional modes and the frequency
  spread gives them consistent phase lags; phase-lagged coherence is what orthogonalised AEC
  keeps ((Im coherency)² in the Gaussian limit). Raw AEC stays low (0.05–0.27), unlike the
  locked modes above threshold.

**What it means for the shared model.**
- Damped nodes can give regionally structured alpha envelope FC, BOLD FC and posterior alpha
  spectra at one point, provided the network sits a few per cent below an *oscillatory* collective
  instability and the nodes differ by region in damping and frequency. The WC best point of the
  first search sat near a fold instead, and its nodes were identical.
- Not covered: beta FC (single-frequency nodes have no beta rhythm) and the BOLD FC mean in the
  HCP range, which needs K close to 0.98 k_crit.
- Fine-tuning: the useful range is K ≈ 0.95–0.98 k_crit. A perturbation that lowers regional
  damping by a few per cent of |a| can cross the threshold, so the perturbation-stability check
  (A5 / H1) matters here, and the margin to threshold should be reported per perturbation.

## Follow-up 4: the same mechanism in Wilson–Cowan (decision 2026-12-18: port it)

Scripts: `wc_hopf.py` (held operating point, delayed roots, regional differences, scoring),
`screen_nodes.py`, `kcrit_nodes.py`, `search_wc_hopf.py`, `search_wc_light.py`;
`linear_score.features` now scores any (params, node, fixed point).

**Tools.**
- *Held operating point.* Each node's total excitatory input I_n is fixed and
  exc_ext_n = I_n − K (C E*)_n, so the isolated fixed point (E*, I*) stays the network fixed point
  for every K and K scales only the coupling gain (as in the SL model). Without this, raising K
  pushes the nodes up their sigmoid and the network meets a fold first (Follow-up 1).
- *Delayed stability.* The rightmost roots of the delayed linearisation from a Chebyshev
  discretisation of its generator (E history on [−τ_max, 0], I present value only; m = 8, equal
  to m = 12 and 20 to the printed digits). Checks: with near-zero delays it reproduces the
  Jacobian's eigenvalues; against noise-free simulation (two alpha-crossing points, 0.9 and
  1.05 k_crit) growth rates −4.9/−4.3, 2.4/3.0, −3.8/−3.3, 1.8/2.3 per s (roots/simulation),
  frequencies within 0.5 Hz. `ei_shared.control.linear` itself still checks the delay-free
  Jacobian only, which misses oscillatory instabilities of the delayed network.

**Which nodes give an alpha-first instability.** With the operating point held, K multiplies the
loop gain K·T(iω)·μ(ω), T the node's response of E to excitatory input, μ an eigenvalue of
C∘e^{−iωd} (|μ| at 10 Hz is 0.93–0.99 of λ_max for 6.5–20 m/s). The slow mode crosses at
1/(T(0)λ_max). A screen of 32,768 Sobol nodes (criteria-v1 ranges; 3,279 damped, single fixed
point, gain ≥ L2) finds alpha-band loop gain above T(0) in 1,164 (20 m/s), 466 (10 m/s) and
113 (6.5 m/s) of them; exact thresholds for 83 of these: 44 cross first at 7–14 Hz. These nodes
have slow inhibition (τ_inh ≈ 21 ms, which gives T a phase lead at alpha that offsets the
conduction delay), sit low on the sigmoid (E mostly 0.01–0.08, up to 0.25) and are heavily damped (−25 to −150 /s;
their own resonance mostly 11–25 Hz, pulled to alpha by the delays).

**Search** (23 alpha-crossing node sets × no/`pa`/`hier` gradient of I_n, dI 0.1/0.25/0.5 ×
τ_inh spread 0/0.1/0.2 (log SD) × K = 0.9/0.95/0.98 k_crit; 1,440 points, linear proxies):
- alpha orthogonalised AEC mean ≤ 0.023 everywhere; the network mode is global, as in SL above
  threshold;
- BOLD FC pattern r 0.45–0.60, mean only 0.02–0.07;
- spectra: posterior alpha with a gradient (occipital/frontal up to 2.7).

**Why it differs from SL: damping, and the BOLD readout.**
- The SL nodes that worked are lightly damped (a = −5 /s, line width ~1.6 Hz), so a 1 Hz spread
  of frequencies gives consistent phase lags and the gradient (up to 4× the damping) splits the
  near-critical dynamics into regional modes. The alpha-crossing WC nodes are damped 5–30×
  more; a frequency spread of ~1 Hz is far inside their line width.
- Within the agreed time constants (τ_exc ≤ 12, τ_inh ≤ 25 ms) no WC node is lightly damped at
  alpha: of the 58 valid nodes damped less than 25 /s, all resonate at ≥ 17.6 Hz (median 45 Hz).
  Light damping at ~10 Hz needs slower time constants (frequency scales as 1/√(τ_e τ_i)).
- Mechanism test with the 22 lightly damped nodes (> −10 /s, 16–28 Hz), 616 variants as above
  (354 with a threshold below K = 50): beta orthogonalised AEC appears (mean up to 0.30), but BOLD FC vanishes (mean ≤ 0.005). In the linearised WC network BOLD follows E
  itself, and an oscillatory mode leaves E's slow fluctuations almost untouched. The SL BOLD
  was computed from the amplitude envelope |z| instead, so part of the SL success came from that
  readout, not from the dynamics.

**Conclusion.** The SL result does not carry over within the agreed WC ranges. It would need
(a) nodes lightly damped at alpha, i.e. slower time constants than agreed, and (b) a BOLD
forward model driven by band-limited power (envelope) rather than by E, or the slow E
fluctuations of the fold-near regime in addition.

## Follow-up 5: SL reference-point search (decision 2026-12-19)

After beta became report-only (criteria-v1 F2d), the driven SL with regional differences was
searched for a reference point (`sl_reference_search.py`): K/k_crit 0.95–0.98 in steps of
0.01, both gradients (`hier`, `pa`), frequency draws 0–7, otherwise as follow-up 3; 64 points of
600 s (20 reused from `confirm_sl_het.py`).

- **BOLD FC strength and alpha peak width trade off.** Every point with mean BOLD FC ≥ 0.24
  (the lower end of the HCP subject range, F1b) has a fitted alpha width at specparam's floor
  of 1 Hz (peak narrower than the fit allows), and every point with a width above the floor
  has mean BOLD FC ≤ 0.19. Across points, log mean BOLD FC and alpha width correlate at
  r −0.59.
- **Medians by K/k_crit** (hierarchy; posterior–anterior):

  | K/k_crit | 0.95 | 0.96 | 0.97 | 0.98 |
  |---|---|---|---|---|
  | mean BOLD FC | 0.067; 0.083 | 0.085; 0.111 | 0.117; 0.152 | 0.170; 0.217 |
  | alpha width (Hz) | 2.44; 1.13 | 1.67; 1.00 | 1.00; 1.00 | 1.00; 1.00 |
  | mean alpha orthogonalised AEC | 0.022; 0.030 | 0.027; 0.038 | 0.035; 0.050 | 0.054; 0.074 |

  Both rise towards threshold as the network mode's damping falls: stronger and slower
  co-fluctuation (BOLD FC) comes with a narrower spectral line. The frequency draw shifts each
  point along this relation, not off it.
- **Points at the two ends of the trade-off**: hierarchy draw 5 at 0.98 and posterior–anterior
  draw 0 at 0.97–0.98 reach the HCP range of mean BOLD FC, with the width at the 1 Hz floor;
  hierarchy draw 2 at 0.98 has mean BOLD FC 0.19 with alpha width 2.8 Hz, and hierarchy
  draw 0 at 0.95 has 0.12 with 1.6 Hz.

