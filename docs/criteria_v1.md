# criteria-v1 (DRAFT): shared features every working point must reproduce

Status: **draft for agreement**. Nothing has been searched against it. Decisions still open are
marked **[decide]**. Thresholds that rest on literature values not yet checked in full text are
marked **[verify]**. Background is in `reports/Whole brain model dynamical regimes.md`, and the
control_v1 result is in `docs/control_v1.md`.

## What changes from criteria-v0

| criteria-v0 | criteria-v1 |
|---|---|
| H1 stable, H2 responsive | Kept, plus: every node is damped (no limit cycle) **in isolation and in the network** |
| H3 near-linear (SD of E ≤ 0.01) | Reported only. Near-critical networks fluctuate more, and the threshold was set for single-node resonance |
| H4 headroom (stable at −50 % inhibition): pass/fail | **Removed as a filter.** Replaced by a perturbation-tolerance assessment of the finalists (section 5) |
| H5 detectable | Reported, as part of section 5 |
| Alpha peak as the soft target | Three hard feature groups: BOLD FC (F1), M/EEG FC (F2) and spectra (F3), all at **one** parameter set |
| — | Admissible models: damped E/I nodes with physiological time constants and no inhibitory plasticity (section 1) |

## 1. Admissible models

These rules apply before any feature is computed.

- **A1 node type.**
  - Wilson–Cowan E/I nodes, damped: the noise-free single node has a stable fixed point at the
    working point's input.
  - No inhibitory plasticity and no homeostatic rule at run time. A per-node static calibration
    is allowed only if agreed later; it is not part of v1.
  - Comparator: Stuart–Landau nodes with a < 0 (damped), as in Cabral et al. 2022.
- **A2 time constants (agreed 2026-12-17).** tau_exc in 2–12 ms and tau_inh in 2–25 ms. This
  excludes control_v0's 24 ms excitatory constant. Alpha then has to come from loop kinetics,
  delays or the network.
- **A3 connectome and delays.**
  - neurolib "hcp" structural connectivity (80 AAL2 regions) with tract-length delays.
  - Conduction speed is free, in 3–20 m/s (agreed 2026-12-17).
- **A4 noise.** Independent OU noise per node, as now. Shared or correlated noise is not part of
  v1. It is a possible later variant, to be reported separately if used.
- **A5 network state.**
  - H1: the noise-free network has a stable fixed point, from a low and a high start.
  - H2: sigmoid gain ≥ 0.05 in every node.
  - Both are unchanged from v0.

## 2. F1: BOLD FC

**Empirical reference.** neurolib `Dataset("hcp")`: 7 subjects, 80 regions, 1200 volumes at
TR 0.72 s (14.4 min). The stored FC is Pearson correlation of the BOLD as provided, with no
further filtering and no global signal regression (checked: it is reproduced exactly).

Measured on this data:

| Quantity | Value |
|---|---|
| Mean FC (upper triangle), per subject | 0.340 ± 0.075 (range 0.235–0.491) |
| Negative edges in the group FC | 2.2 % |
| Subject vs leave-one-out group FC, r | 0.82 ± 0.03 (min 0.78): the **ceiling** |
| Split-half group FC, r | 0.88 |
| log SC vs group FC, r | 0.46 (per subject 0.40): the **trivial baseline** |
| Mean FC after global signal regression | −0.01 |

**Global signal: no GSR (agreed 2026-12-17)**, matching the stored data. Without GSR the mean FC
is a real target, and that is exactly what control_v0 failed. Part of the empirical global signal
may not be neural (breathing, motion); the tolerance on the mean below allows for this. GSR on
both model and data was rejected: only the pattern could then be scored, and the magnitude
problem would disappear from the criteria without being solved.

**Simulated BOLD.**
- Balloon–Windkessel on E (as in S2), sampled at TR 0.72 s, with the same processing as the data
  (Pearson, no filter).
- Length: 10 min after a 20 s discard for finalists, and 5 min for screening.
- Every value is averaged over 2 seeds.

| Test | Rule | Basis |
|---|---|---|
| F1a pattern | r(model FC, group FC) ≥ 0.40 | Published fits 0.30–0.56 (Demirtaş 2019, Wang 2019) |
| F1a′ pattern beyond SC (reported, soft) | r ≥ 0.46, i.e. above the SC baseline; also partial r given SC | — |
| F1b magnitude | mean FC within the empirical subject range, 0.24–0.49 | Explicit mean target as in Demirtaş 2019 |
| F1c structure (reported, soft) | within-network minus between-network FC (Yeo-7) has the empirical sign and ≥ 50 % of its size | Uses `ei_shared.sim.regions` |

Score: F1a relative to the ceiling (r / 0.82).

## 3. F2: M/EEG FC

**Empirical reference: local MEG features (kept out of git).**
- Summary features of healthy controls' resting MEG, in source space, in the same 80-region AAL2
  order as the model (AAL2 without its 14 subcortical regions, alternating left/right).
- The supervisor holds the features and their methods note. **They and every number derived from
  them stay out of this repository** (decided 2026-12-17).
- `studies/criteria_v1/empirical_targets.py <features-folder> <targets.json>` computes the targets
  into a local JSON file outside the repository; it refuses to write inside it. Below, `t.` names
  a key in that file.
- The script recomputes the stored spectral entries from the stored spectra and writes nothing
  unless they match, so the code that scores the model demonstrably reproduces the data's
  features.
  - Exponent, relative alpha power and the occipital/frontal ratio match exactly.
  - Alpha peaks match in all but one region (under 0.1 %), a specparam fitting edge case.

**Metric, as in the features' methods note.** Signals are resampled to 100 Hz (anti-aliased
polyphase). For each band (delta 1–4, theta 4–8, **alpha 8–12**, beta 13–30, low gamma 30–45 Hz):
1. Band-pass with mne's zero-phase FIR filter (default settings) and take the Hilbert analytic
   signal z, with no edge trimming.
2. **Orthogonalised AEC** (pairwise, Hipp et al. 2012):
   - take the envelope of Im(z_i · conj(z_j) / |z_j|);
   - low-pass it at 0.2 Hz (mne FIR) and correlate it (Pearson) with the low-passed envelope of j;
   - average both directions and set the diagonal to 0.
3. **Raw AEC:** the same without orthogonalisation.

This is implemented in `ei_shared.envelope_fc` (mne added as a dependency, 2026-12-17). It
replaces the provisional AEC of `studies/s2_reference/fc_check.py` (Butterworth, no envelope
low-pass). **[verify]** The note's "envelope of Im(...)" is read as its absolute value. One
comparison with the reference code (`orth_fc`) on a test signal would confirm this. There is no phase measure in the features, so phase FC is reported
only.

Two properties of the data shaped the tests:
- **Group band patterns are very similar** (`t.f2.alpha_beta_group_r`); within a subject they
  differ more. A hard band-specificity test would fail the data itself, so it is reported only
  (agreed 2026-12-17).
- **Orthogonalised FC resembles BOLD FC more than raw FC does**; raw FC follows SC more. Scoring
  uses the orthogonalised FC.

**Model signals.** The current proxy (signals v1.0) resampled to 100 Hz, with the same duration as
the data, 2 seeds. No forward model in v1.

| Test | Rule |
|---|---|
| F2a pattern | orthogonalised AEC: r(model, `t.f2.bands.alpha.orth.group_upper`) ≥ 0.40. The ceiling is `t.f2.bands.alpha.orth.loo_r.mean`; Abeysuriya 2018 reached 0.48 in alpha. Beta is reported only (decision 2026-12-19) |
| F2b magnitude | mean orthogonalised AEC within [`p05`, `p95`] of `t.f2.bands.alpha.orth.mean_fc`; this also catches over-synchronisation. Beta is reported only (decision 2026-12-19) |
| F2d beta (reported) | the F2a pattern and F2b magnitude tests applied to beta, reported next to alpha |
| F2c band specificity (reported; tie-break) | r(model alpha, model beta) |
| F2d theta and low gamma (reported) | pattern r and mean, as F2a/F2b; their ceilings are too low for hard tests |
| F2e dynamics (reported) | FCD (symmetric orthogonalisation, Colclough et al. 2015; 30 s windows, 2 s steps), Kuramoto synchrony and metastability, and metastable oscillatory modes, as in the methods note; useful for the Stuart–Landau comparison |

## 4. F3: M/EEG spectra

**Settings, as in the features' methods note.** These differ from spectral-v1; criteria-v1 scores
against the data with the data's settings. Since 2026-12-22 (v0.7.0) they are also the shared
feature set of the projects, `features-v0` ([features_v0.md](features_v0.md)).
- **Spectra:** the signal resampled to 200 Hz; Welch with 4 s Hann windows and 50 % overlap,
  over 1–90 Hz.
- **Relative band power:** trapezoidal band power divided by 1–90 Hz power. Bands: delta 1–4,
  theta 4–8, alpha 8–13, beta 13–30, low gamma 30–45, high gamma 55–90 Hz.
- **specparam (2.0.0rc7):** fixed aperiodic mode over 2–40 Hz, peak widths 1–8 Hz, at most 6
  peaks, minimum height 0.05.
- **Alpha peak:** the strongest peak centred in 7–14 Hz.
- **Occipital/frontal ratio:** mean relative alpha of the occipital regions (calcarine, cuneus,
  lingual, superior/middle/inferior occipital) over that of the frontal set of the features' code.
  That set leaves out the posterior orbitofrontal regions (a label mismatch in that code); this is
  kept so that model and data are scored identically.
- **"Posterior"** (for F3a): occipital and parietal lobes, a criteria-v1 definition applied
  identically to model and data.

The functions are in `studies/criteria_v1/empirical_targets.py` (`fit_region`, `relpow`,
`region_sets`). Since 2026-12-22 the same settings are the shared feature set `features-v0`
(`ei_shared.features`, [features_v0.md](features_v0.md)); a test checks that both give identical
results.

| Test | Rule (targets: subjects' 5th–95th percentile in the local file) |
|---|---|
| F3a alpha peak | posterior median alpha frequency in `t.f3.alpha_hz`; posterior median alpha peak power in `t.f3.alpha_power`; share of posterior nodes with an alpha peak ≥ `t.f3.alpha_share.p05` |
| F3b alpha topography | occipital/frontal ratio ≥ `t.f3.occ_front_alpha.p05`; r(model, `t.f3.alpha_map_group`) ≥ 0.6. The ceiling is `t.f3.alpha_map_loo_r.mean`; Raj 2020 reached 0.65–0.69 |
| F3c aperiodic exponent (soft: ranking only) | median over nodes, scored against `t.f3.exponent` (see section 6). Also reported with a standard white floor added at ×1 and ×3 the model's own power at 40 Hz |
| F3d not a limit cycle | posterior median alpha bandwidth ≥ `t.f3.alpha_bw.p05`; no harmonic at 2× alpha with ≥ 50 % of the alpha peak power |
| F3e relative band power (reported) | per band, against `t.f3.relpow_<band>` |

**Where control_v0 stands, scored with these settings** (linear spectrum, illustrative):
- **Aperiodic exponent:** about 1.66.
- **Alpha peak:**
  - about 13.2 Hz;
  - power about 0.86;
  - bandwidth about 4.5 Hz.
- **Occipital/frontal ratio:** 1.0. Homogeneous nodes give no topography at all.

An earlier draft compared control_v0 under spectral-v1 settings (2–100 Hz, widths 1–20). That
gave a steeper exponent and a sharper peak. Alpha topography (F3b) needs regional
heterogeneity or connectome-driven differences.

**No noise floor (agreed 2026-12-17).** Part of the empirical flatness may not be neural:
sensor noise floor and source-reconstruction leakage.
- Without empty-room recordings processed through the same pipeline, a floor's level would be a
  free parameter. Tuning it would make F3c test nothing.
- So the model's signal is scored as is, and spectra and FC come from the same unaltered signal.
- Because the data's exponent partly reflects the measurement, F3c is a soft target. It counts in
  the ranking but is not a hard filter.
- The floored variants (×1, ×3) are reported only, to show how much of a gap a plausible floor
  could explain. For control_v0 they give exponents of about 1.45 and 1.22.

## 5. Perturbation tolerance (assessed, not filtered)

This runs for finalists only and is reported as curves, not as pass/fail.

- **Factors:** c_inhexc, c_excinh and tau_inh, each at ×0.5, 0.6, …, 1.5.
- **Where:** applied to all nodes, the hubs, and each Yeo-7 network.
- **Recorded for every case:**
  - H1 and H2 status, and the largest eigenvalue;
  - change of F1–F3 metrics in units of seed-to-seed SD (the old H5);
  - the factor at which the network leaves the damped regime: oscillation onset, which frequency
    goes unstable, or saturation.
- **Used for:**
  - choosing among finalists (see 6);
  - telling projects the range in which their perturbations are interpretable.
- Losing stability is a result, not a failure. A project that needs larger perturbations then
  knows it studies a regime transition.

## 6. Selection rule (fixed before searching)

1. **Hard filter:** A1–A5, F1a, F1b, F2a, F2b, F3a, F3b and F3d.
2. **Rank** by the weakest feature, each scored against its empirical ceiling, i.e. the minimum of:
   - F1a / 0.82 (BOLD; the HCP ceiling, public data);
   - the alpha F2a value / its `loo_r` (MEG FC; beta dropped from the rank on 2026-12-19, as it
     is reported only);
   - the F3b topography r / `t.f3.alpha_map_loo_r.mean` (spectra);
   - F3c (aperiodic exponent):
     - 1 if the model's median exponent lies within [`p05`, `p95`] of `t.f3.exponent`;
     - otherwise max(0, 1 − d / `t.f3.exponent.median`), where d is the distance to the nearer
       bound. A model whose exponent is twice the empirical median scores 0.
3. **Ties within 0.05:** prefer the lower r between alpha and beta AEC patterns (F2c), then the
   wider perturbation tolerance, i.e. the larger range of c_inhexc factors that stays damped and
   responsive on all nodes.
4. **Comparator:** the best Stuart–Landau candidate is scored with the same rule and reported
   next to the winner. Section 5 does not apply, because it has no E/I parameters.

## 7. Cost and procedure (planned)

- **Screen** with `ei_shared.control.linear`: stability, alpha-band coherence, the zero-frequency
  mode and spectra. This takes about 1 s per candidate.
- **Simulate the survivors:**
  - proxy signal of the same duration as the MEG data, about 70 s per 4 min simulated;
  - 5 min of BOLD, about 70 s each.
- **Finalists:** 10 min BOLD × 2 seeds, about 10 min. The section 5 grid takes seconds with the
  linear evaluator for stability. Feature shifts are simulated only at ×0.5, 0.75, 1.25 and 1.5
  on all nodes and on the hubs (24 cases, about 30 min). That is roughly 1 h per finalist on the
  laptop.

## Decisions

Agreed 2026-12-17:
- no global signal regression;
- time constants and conduction speed as in A2 and A3;
- band specificity (F2c) is reported and used to break ties, not as a hard test;
- the MEG features and all numbers derived from them stay local;
- mne is a dependency of ei-shared;
- no noise floor; F3c is a soft target (ranking only), with floored variants reported.

Agreed 2026-12-19 (after the searches; changes section 6, which was fixed before searching):
- **beta envelope FC is reported only** (F2d): F2a and F2b test alpha, and the rank uses the
  alpha F2a value alone. Reason: no model tried (damped WC, driven SL, ALN) has a beta process.
  All are built around one alpha mode, so beta AEC has neither the pattern nor the strength,
  and a hard beta test would only restate that. A model that adds a beta process should be
  checked against F2d before claiming it.

Still open:
1. **Check the AEC against the reference `orth_fc`** on one test signal (see F2).
2. Optional: an EEG cross-check of the aperiodic exponent with the B4 open controls.
