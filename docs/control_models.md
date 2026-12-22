# Control models after criteria-v1: Stuart–Landau and ALN

Decision 2026-12-19: use **both** models, for different purposes. This replaces the search for a
single control that meets criteria-v1.

- **Driven Stuart–Landau (SL)** is the **reference fit**, chosen on the local comparison with
  the reference features.
- **ALN** expresses E/I balance directly and has physiological readouts. It is the
  **biophysical model** for projects that need explicit E/I.

The comparison with the reference features is kept locally, outside this repository. The
model-side record is in [`control_v2.md`](control_v2.md) (SL, follow-ups 2–4) and
[`aln_assessment.md`](aln_assessment.md) (ALN).

Status: released in ei-shared v0.4.0 (2026-12-20). `control_v0` (Wilson–Cowan, see the README)
stays available. The S2 subject simulator (`ei_shared.sim`) runs both models since `reference-v2`
(2026-12-22, released in v0.5.0; `aln_v1` by default, see [s2_reference.md](s2_reference.md)).

## Roles

| | SL: reference fit | ALN: E/I model |
|---|---|---|
| Use for | comparing with the healthy-control MEG/BOLD features; the target that methods and analyses are checked against | E/I questions: regional or global changes of J_ei (and the other couplings), effects on rates, currents, spectra and FC |
| Do not use for | E/I interpretation: SL has no E and I, so damping or frequency cannot be mapped onto E/I | claims that rest on the alpha envelope-FC pattern, the aperiodic exponent or BOLD FC strength (see "Limitations") |
| Readouts | MEG: Re z; BOLD: balloon model driven by \|z\| (abstract) | MEG: sum of absolute synaptic currents onto E; BOLD: balloon model driven by their 1–45 Hz envelope (readouts v1) |

## Configurations

**SL** (`ei_shared.sl`; point `control/sl_v1.yaml`, `models.sl_point`):
- Nodes: driven SL.
  - a = −5 /s at the least damped regions, damped up to 15 /s more along the regional gradient (`da` 15).
  - f_node 10 Hz with a random regional spread σ_f 1 Hz (`het_seed`).
- Coupling: driven, mean delay 3 ms; noise β 0.001.
- Working point: K = 0.95–0.98 × k_crit.
- **Reference point (decision 2026-12-19):** hierarchy gradient (`hier`), frequency draw
  `het_seed` 2, K = 0.98 × k_crit:

  | a | f_node | da | sigma_f | het_seed | md_ms | coupling | beta | k_crit | K |
  |---|---|---|---|---|---|---|---|---|---|
  | −5.0 | 10.0 | 15.0 | 1.0 | 2 | 3.0 | driven | 0.001 | 0.114518 | 0.112227 |

  Regional damping −5 to −20 /s; node frequencies 7.5–12.3 Hz; network mode 9.6 Hz.
- **Why this point:** it keeps a broad alpha peak (fitted width above the fit's 1 Hz floor), at
  the cost of BOLD FC strength. Closer to threshold the BOLD FC is stronger, but the peak narrows to the fit's
  1 Hz floor (control_v2 follow-up 5).
- **Noise seeds 1–4** (600 s each):
  - mean BOLD FC 0.17–0.19, below F1b's 0.24;
  - fitted alpha width 2.5–2.8 Hz for three seeds, and the 1 Hz floor for seed 2: the width
    sits near the fit's edge;
  - posterior alpha 9.7 Hz; occipital/frontal alpha 1.83–1.84;
  - mean alpha orthogonalised AEC 0.049–0.084; aperiodic exponent 1.07–1.08.

**ALN** (`ei_shared.aln_network`, integrator `ei_shared.aln`; point `control/aln_v1.yaml`,
`models.aln_point`):
- Node "2 Hz s3" (`ei_shared.aln_network.NODE`):
  - uncoupled rate_E 2.0 Hz, rate_I 3.1 Hz;
  - alpha mode 9.6 Hz at −8.8 /s.
- Regional gradient `pa_damped_wider`: J_ei × 0.92–1.04 along posterior–anterior.
  - Back regions: −5.5 /s at 10.1 Hz. Front regions: −29 /s at 5.6 Hz.
- Coupling: conduction 20 m/s.
- Each region is held at its own uncoupled E rate (`aln_network.hold`).
- Working point: c_gl = 0.95 × the noise-free threshold (0.230), OU noise σ_ou 0.01.
  - σ_ou 0.005 is the stronger-FC alternative, but its alpha peak is narrower.
- Runs with readouts v1: `models.aln_run`. Scoring against the reference features stays in
  `studies/criteria_v1/aln_score.py` (`score_aln_v1.py` for 600 s runs).

## Project defaults (decision 2026-12-19)

What a project gets for each model, as `control_v0.yaml` gives for Wilson–Cowan. All values are
model-side; they are in `control/sl_v1.yaml` and `control/aln_v1.yaml`.

- **Setup and runs:** `models.sl_point` / `models.sl_run` and `models.aln_point` /
  `models.aln_run`, with `perturb={parameter: factor}` and `nodes` (any selector of
  `ei_shared.sim.regions.resolve_nodes`: "hubs", "network:visual", indices, ...).
  - SL perturbs the damping `a` (a factor > 1 damps more) and the frequency `f_node`.
  - ALN perturbs any node parameter. The E input offset stays the **baseline hold**: it is an
    external input of the healthy point, so a perturbation shows its full effect on the rates.
    `rehold=True` recomputes it, which returns every region to its own uncoupled rate and
    removes the network part of the effect.
- **Features:** `models.summary_features(meg, bold)`: spectral-v1 features (median over all
  regions and over the hubs), mean alpha envelope FC (orthogonalised and raw), mean BOLD FC.
- **Baseline:** 20 seeds × 120 s, mean and SD over seeds.
- **Perturbation sets inside the damped range** (one parameter at a time; "half" on all regions,
  "full" on the hubs; reference effects from 10 seeds each, in baseline seed SDs):

  | | half (all regions) | full (hubs) |
  |---|---|---|
  | SL | a ×1.1, f_node ×1.1 | a ×0.85, f_node ×0.75 |
  | ALN | J_ei ×0.9, J_ie ×0.9, τ_si ×1.1 | J_ei ×0.75, J_ie ×0.75, τ_si ×0.75 |

  The directions follow `control_v0` (less I→E, less E→I, slower GABA; for SL: less damping,
  slower) except where that direction leaves the damped range:
  - SL on all regions: toward oscillation the network crosses threshold already at ×0.95, so
    "half" damps more and speeds up.
  - SL damping on the hubs stops at ×0.85 (×0.8 is marginal).
  - ALN τ_si on the hubs: lengthening crosses threshold at ×1.05, so "full" shortens it.
  - ALN J_ei ×0.75 on the hubs is marginal without noise (growth −0.0 /s). No other step there
    is damped. With the working-point noise there is no sign of an oscillation (hub alpha
    width 6.7 Hz, alpha share down from 0.75 to 0.49).
- **Tolerance** (noise-free, `studies/control_models/perturbation_scan.py`): both points are
  close to threshold by design (leading mode −0.2 /s for SL, −0.4 /s for ALN), so the damped
  range is narrow. The contiguous factor range around 1 is in each YAML file under
  `tolerance`, and the full scan (×0.5–1.5, all regions, hubs, each Yeo-7 network) is
  recorded in the run outputs. Outside it, a perturbation studies a regime transition
  (criteria-v1 section 5).

What the reference effects show:
- **SL damping on the hubs (×0.85) moves the network toward criticality:** mean BOLD FC 0.17 →
  0.48, mean alpha orthogonalised AEC 0.07 → 0.24, hub alpha width 2.5 → 1.0 Hz.
- **SL frequency changes act on the spectra** (peak frequency, theta and beta share) and weaken
  FC in both directions; the network mode needs the node frequencies near 9.6 Hz.
- **ALN J_ei ×0.9 on all regions is the largest change:** mean E rate 2.5 → 7.0 Hz, alpha share
  0.77 → 0.24, peak 10.5 → 12.3 Hz and twice as broad, and envelope and BOLD FC fall to near 0.
  Less inhibition onto E moves every region away from the low-rate alpha regime (at ×0.75 the
  rate is 17 Hz and the alpha peak is gone).
- **ALN J_ie and τ_si effects are moderate** (5–30 seed SDs on band shares, rates within 0.3 Hz);
  τ_si ×1.1 is the only ALN change that raises the alpha share.

## Limitations

**ALN:**
- **Alpha envelope-FC pattern differs from SL's.** The posterior regions carry a shared network mode and their own
  resonances near 11 Hz, which are independent and carry as much power. The shared part also
  locks at small lags. Conduction speed, noise level, coupling above threshold and the MEG proxy
  do not change this.
- **Aperiodic exponent.** 1.64 with the synaptic-current readout (SL: 1.07).
- **BOLD FC strength at σ_ou 0.01.** Mean BOLD FC 0.07–0.09, below the HCP subject range.
- **Noise dependence.** FC depends on the noise level: input fluctuations damp the shared mode.

**Both models:**
- **No beta process.** Both are built around one alpha mode, so beta envelope FC has no
  structure and almost no strength (reported only since 2026-12-19).
- **Alpha dominates the spectrum.** Nearly all power is in the alpha mode; there is no other
  broadband source.
- **Near-threshold tension.** FC strength needs a point close to threshold, where the alpha peak
  becomes narrow.

## Open items

1. ~~**Beta FC in criteria-v1.**~~ Decided 2026-12-19: beta envelope FC is reported only (F2d in
   [`criteria_v1.md`](criteria_v1.md)).
2. ~~**SL reference point.**~~ Fixed 2026-12-19: hierarchy, draw 2, 0.98 × k_crit (above). Its
   mean BOLD FC is below the HCP subject range (F1b) at every noise seed.
3. ~~**Code into ei-shared.**~~ Done 2026-12-19, released in v0.4.0 (2026-12-20):
   - `ei_shared.sl`, `ei_shared.aln_network`, `ei_shared.bold`, the gradients in
     `ei_shared.sim.regions`, and the points in `control/sl_v1.yaml` and `control/aln_v1.yaml`
     with `ei_shared.control.models`. The packaged code reproduces the study code bit for bit
     (SL signal, BOLD and growth rate; ALN hold, rates, synaptic input, BOLD and impulse
     response); the study modules now import it.
   - neurolib's MIT notice in network.py is on `main` too (via `s2-reference`, 2026-12-20).
4. ~~**Project defaults.**~~ Done 2026-12-19 (see "Project defaults" above).
5. ~~**S2 on the control models.**~~ Done 2026-12-22, released in v0.5.0: `virtual-subject-v1`, variation
   `threshold-v0` (coupling as a fraction of the threshold), ALN hold table
   ([s2_reference.md](s2_reference.md)).
6. ~~**Connectome variation in S2.**~~ Done 2026-12-22, released in v0.6.0: neurolib's 7 individual HCP connectomes
   (thresholds and ALN holds shipped) and log-normal jitter, each with its own threshold
   ([s2_reference.md](s2_reference.md#structure-individual-and-jittered-connectomes)).
