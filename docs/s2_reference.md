# S2: reference simulation (`reference-v3`)

The reference simulation script of the thesis plan (prep item S2): it simulates virtual subjects
from YAML on one of three working points:
- `aln_v1`, the E/I control model, and the default since `reference-v2` (2026-12-22, ei-shared
  v0.5.0);
- `sl_v1`, the Stuart–Landau reference fit;
- `control_v0`, the Wilson–Cowan working point, the only one of `virtual-subject-v0` files.

Since `reference-v3` (2026-12-22, ei-shared v0.7.0) every subject gets the shared feature set `features-v0`
(prep item S3, [features_v0.md](features_v0.md)) instead of `spectral-v1`. Epochs must be at least
4 s long, and the subject-level features are columns of the subjects table.

The two control models are described in [control_models.md](control_models.md); how S2 runs them
is in [Working points `sl_v1` and `aln_v1`](#working-points-sl_v1-and-aln_v1-virtual-subject-v1)
below. The rest of this note describes S2 on `control_v0`, where it started.
B4, B6 and B9–B12 use it until B7 delivers the shared package, and B7 starts from it. It is
deliberately small. The following are B7's thesis work:
- a calibrated prior;
- systematic dt and length studies;
- the reference cohorts.

Code: `ei_shared.sim`. Example: [`notebooks/s2_reference.ipynb`](../notebooks/s2_reference.ipynb).

## Use

```bash
# a subject or a cohort; results, the YAML of every subject and provenance go to --out
uv run python -m ei_shared.sim studies/s2_reference/demo_cohort_aln.yaml --out results/cohorts/s2-demo-aln --jobs 3
# the same through Hydra (logged to MLflow); the cohort spec is configs/sim/reference.yaml (aln_v1)
uv run python -m ei_shared.run task=cohort sim=reference sim.groups.0.n=20
# control_v0: demo_cohort.yaml, or sim=reference_v0; sl_v1: demo_cohort_sl.yaml
```

```python
from ei_shared import sim

s = sim.load_subject("subject.yaml")
r = sim.simulate_subject(s)  # r.features, r.ground_truth, r.record; r.epochs, r.bold if asked
sim.run_cohort("cohort.yaml", "results/cohorts/x", n_jobs=3)
```

## Working points `sl_v1` and `aln_v1` (`virtual-subject-v1`)

Decision 2026-12-22. A `virtual-subject-v1` file names its `working_point` (`aln_v1` if it names
none); the keys are those of `virtual-subject-v0` below. `virtual-subject-v0` files keep their
meaning and run on `control_v0` unchanged.

```yaml
schema: virtual-subject-v1
subject_id: pat-0007
group: patient
seed: 1007
working_point: aln_v1            # or sl_v1, control_v0
connectome: {individual: draw}   # optional: an individual HCP connectome, jitter (below)
variation: {coupling: [0.90, 0.98]}
perturbation:
  - {parameter: Jei_max, factor: 0.7, nodes: "network:default", label: mild}
```

**Variation `threshold-v0`.** Both points sit just below the noise-free threshold of a collective
alpha mode (leading mode −0.2 /s for SL, −0.4 /s for ALN). `jitter-v0`'s 5 % on coupling or J_ei
would push many subjects over it: ALN J_ei ×1.05 on all regions already oscillates. So:
- **Coupling** = u × the noise-free threshold, u drawn uniformly per subject from `coupling`
  (default SL 0.95–0.98, ALN 0.90–0.98). Every unperturbed subject stays below threshold, and
  subjects differ in how close they are to it, which sets FC strength.
- **Node jitter**: each of `params` times exp(`sd` · z), z ~ N(0, 1) truncated at ±2 (`sd` 1 %).
  SL: `a` and `f_node`. At u 0.98 the network stays damped with either factor at −2 SD
  (growth −0.07 /s or less), and with both at −2 SD up to u 0.97 (−0.09 /s or less). The corner
  u 0.98 with both at −2 SD is neutral: −0.005 /s on the average connectome, up to +0.003 /s on
  two individual ones (tests). The truncation puts about 2 % of draws at −2 SD for each factor,
  so about 1 subject in 10 000 lands there.
  ALN: none, because no ALN node parameter stays damped for a 1 % change in both directions
  near ×1 (J_ei rises steeply; J_ie and τ_si are not damped at ×1.05). `node_sd` adds one
  factor per node, as in `jitter-v0`.
- **Covariate effects** act on node parameters or on `coupling` (which scales u). They can move a
  subject over threshold; the record says where each subject is.

**ALN hold.** The ALN threshold is measured with every coupling held (each region at its own
uncoupled E rate), so a subject needs the hold at its own coupling. The package ships the holds
for u = 0.85–1.00 in steps of 0.01 (`control/aln_v1_holds.csv`,
`studies/control_models/aln_holds.py`); S2 interpolates linearly between them. Check: at four
off-grid values the interpolated offset matches a direct hold to 2e-6 and holds the rates to
≤ 0.005 Hz, as a direct hold does. Outside the table the hold is computed (about 14 s). Node
variation and perturbations act on top of the healthy hold, as in `models.aln_point`.

**Perturbations** change node parameters of the model:
- ALN: any node parameter (`Jei_max`, `Jie_max`, `tau_si`, ...).
- SL: `a` (damping; a factor > 1 damps more) and `f_node`. SL has no E and I.

On ALN, mild regional changes of J_ei cross the noise-free threshold. In the default network
J_ei ×0.8 and ×0.9 oscillate, and ×0.7 is the mildest damped factor; there the regions' E rate
rises to about 25 Hz and they lose their alpha peak. So a study of mild J_ei changes on ALN
studies a regime transition (criteria-v1 section 5). The ALN demo cohort uses ×0.7, 0.6 and 0.5.

**The run.** The model's own start-up always runs (SL 5 s, ALN 7.2 s); `transient_s` is dropped
after it, then the epochs. Signals are each model's readouts at 1 kHz:
- MEG proxy: SL Re z; ALN the sum of absolute synaptic currents onto E (readouts v1);
- BOLD at TR 0.72 s (`ei_shared.bold`): SL driven by |z|, ALN by the 1–45 Hz envelope of the MEG
  proxy, with the first `bold_discard_s` dropped. No 2 s grid is needed.

Noise: SL from `seed`; ALN from `network.chunk_seeds(seed, ...)`, one seed per 7.2 s chunk.

**Outputs** as for `control_v0`, with these differences:
- the activity columns of the features table are `mean_rate_e`, `sd_rate_e` (ALN, Hz) or
  `mean_amp`, `sd_amp` (SL, |z|), in place of `mean_e`, `sd_e`; spectral features are of the MEG
  proxy;
- the subjects table has `coupling_fraction` and `coupling`, and the structure: `connectome`
  ("average" or "hcp-<i>"), `connectome_jittered`, `threshold` (on the subject's connectome),
  `threshold_ratio` (to the point's) and `threshold_source`; SL adds `growth_rate`,
  `growth_freq_hz` and `damped` (the subject's noise-free leading mode, perturbation included);
  ALN adds `hold` ("table" or "direct");
- subject-level features (`features-v0`): e.g. `aec_orth_alpha_mean`, `aec_raw_alpha_mean`,
  `wpli_alpha_mean` and network means, and `bold_fc_mean` (with at least 20 volumes), see
  [features_v0.md](features_v0.md). Up to `reference-v2` these were `aec_alpha_orth`,
  `aec_alpha_raw` and `bold_fc_mean`;
- `near_linear` and `max_sd_e` (criteria-v0) are `control_v0` only.

**Runtime** (4 × 10 s after 2 s): about 15 s per subject on one core for either model. The demo
cohorts took 103 s (ALN, 18 subjects) and 80 s (SL, 12) on 6 cores. All SL demo subjects were
damped (growth −0.3 /s for controls to −1.6 /s at a ×1.5 in the visual network).

The whole run is held in memory, at its peak about 80 MB per simulated minute for either model,
which matters only for long BOLD runs.

### Structure: individual and jittered connectomes

Decision 2026-12-22, released in ei-shared v0.6.0. A subject's `connectome` is:
- the average connectome (the default);
- `individual: 0`–`6`, one of the 7 individual connectomes in neurolib's `hcp` dataset (public
  data; the average is their mean), or `individual: draw`, one of them drawn from the subject's
  seed. Each is scaled to the average's mean weight and mean length, so they differ from it in
  pattern only (raw means differ by up to 8 % and 4 %). Individual `i` is the i-th by HCP subject
  ID: 101309, 102311, 102816, 131217, 211619, 213522, 377451 (`connectomes.hcp_ids()`; neurolib
  lists them in file-system order, which differs between platforms);
- either of these with log-normal jitter of every weight (`weight_sd`) and length
  (`length_sd`), the same draws as on `control_v0`.

Code: `ei_shared.connectomes`. Random stream `(seed, 2)`: the drawn connectome, then the weight
jitter, then the length jitter.

**Each connectome has its own threshold.** The individual connectomes move the threshold by
−4.5 % to +2.4 % (SL) and −13.5 % to +11 % (ALN). Weight jitter with SD 0.25 moves SL's by a few
percent, and SD 0.5 lowers it by 10–20 %; length jitter with SD 0.1 hardly moves it. With one
coupling for everyone, most ALN subjects on 3 of the 7 connectomes would oscillate. So u is a
fraction of the subject's own threshold, and every unperturbed subject keeps its distance to it.
- Individual connectomes: thresholds and ALN hold tables ship with the package
  (`control/connectome_pool_v1.csv`, `control/aln_v1_holds_hcp-<i>.csv`;
  `studies/control_models/connectome_pool.py`, about 15 min on 8 cores). On the average
  connectome the same functions give SL's k_crit exactly and ALN's threshold to 0.08 %, and on
  every connectome interpolated holds match direct ones to 2e-6. At u 0.90 and 0.98, ALN
  controls on the two most extreme connectomes (hcp-3, hcp-5) are damped (−0.13 to −0.81 /s,
  mode 9.6 Hz), with rates held.
- Jittered connectomes: the threshold is computed per subject (`models.threshold`), SL about
  10 s, ALN about 5 min (held bisection to 0.0005), and the ALN hold directly (about 14 s).
  Fine for SL cohorts; for ALN, plan for it (100 subjects ≈ 1.5 h on 6 cores).

**How much the structure changes the outputs** (controls, 2 min, the same seed and so the same
noise; correlation of each run's pattern with that of the average connectome at u 0.94):

| | ALN | SL |
|---|---|---|
| alpha AEC (orth) pattern, individual connectomes | 0.80–0.91 | 0.96–0.99 |
| BOLD FC pattern, individual connectomes | 0.79–0.92 | 0.96–0.98 |
| alpha AEC pattern, u 0.90 or 0.98 instead | 0.97 | 0.86–0.94 |
| alpha AEC pattern, another noise seed | 0.42 | 0.53 |
| BOLD FC pattern, another noise seed | 0.16 | 0.29 |
| node alpha share, individual connectomes | ≥ 0.99 | ≥ 0.99 |

On ALN, structure changes FC patterns more than the coupling draw; on SL less. Mean FC across the
individual connectomes spans about the same range as across u 0.90–0.98. All of this is small next
to the sampling noise of a 2 min run, so it matters for long runs, or for studies of structure
itself. Spectra hardly change.

Demo: `studies/s2_reference/demo_cohort_pool.yaml` (aln_v1, drawn connectomes; 12 subjects in
83 s on 6 cores, every threshold and hold from the tables).

## The virtual subject (`virtual-subject-v0`)

This is a draft for the week-1 kick-off contract, where the students fix the schema. Unknown keys
are errors.

```yaml
schema: virtual-subject-v0
subject_id: pat-0007
group: patient                     # control | patient (a control has no perturbation)
seed: 1007
working_point: control_v0
connectome: {dataset: hcp, weight_sd: 0, length_sd: 0}   # optional log-normal jitter
variation: {sd: 0.05}              # jitter-v0 (below)
covariates: {age_like: 0.4}
covariate_effects:
  - {covariate: age_like, parameter: K_gl, slope: -0.2}  # K_gl x exp(-0.2 x 0.4)
perturbation:
  - {parameter: c_inhexc, factor: 0.75, nodes: "network:default", label: moderate}
signals: {epochs: 4, epoch_s: 10, transient_s: 2, bold_s: 0, bold_discard_s: 20, keep_raw: false}
```

**Parameters** are built in this order, each step multiplying the one before:
1. the working point;
2. the subject's variation;
3. covariate effects;
4. the perturbation, which is the ground truth.

So a factor of 0.75 means three quarters of *this subject's* value.

**Node selectors** for perturbations:
- `network:<name>`, for one of the Yeo-7 networks: `visual`, `somatomotor`, `dorsal_attention`,
  `salience_ventral_attention`, `limbic`, `frontoparietal`, `default`;
- `lobe:<name>`;
- `hubs`, the 10 nodes of `control_v0` with the largest in-strength;
- `all`;
- a list of node indices or region names.

**Random streams** all derive from the subject's `seed`:
- the noise from `seed` itself;
- the variation from `(seed, 1)`;
- the connectome jitter from `(seed, 2)`;
- the cohort draws (covariates, patient-specific nodes) from `(seed, 3)`;
- the initial state from `(seed, 4)`.

Changing one of them never changes the others. The same YAML gives the same numbers, bit for bit,
which a test checks.

### Variation `jitter-v0` (provisional)

Each subject multiplies K_gl, c_excexc, c_excinh, c_inhexc, c_inhinh, tau_exc, tau_inh and exc_ext
by its own factor exp(0.05 z), where z is a standard normal draw, the same in every node. The
optional `node_sd` adds a separate factor per node. It is off by default.

It is there so that controls differ by more than noise. It is not a calibrated prior; B7 replaces
it. Check (60 subjects; [`validate.py`](../studies/s2_reference/validate.py)):
- every subject is stable and responsive;
- under every full perturbation of `criteria-v0` (×0.5, ×0.5, ×1.5; all nodes and hubs), every
  subject stays stable and responsive;
- the lowest gain is 0.12, against the limit of 0.05.

### Regions and networks

[`regions.csv`](../src/ei_shared/sim/regions.csv) lists the 80 nodes in neurolib's order. It gives
each node's AAL2 name, hemisphere, lobe, MNI centroid and Yeo-7 network, plus the share of its
voxels in that network and the runner-up network.

It was derived once from the public AAL2 atlas (Rolls et al. 2015) and the 7-network parcellation
of Yeo et al. (2011), by majority vote over each region's voxels
([`derive_regions.py`](../studies/s2_regions/derive_regions.py); the atlas files are not in git).

| network | nodes |
|---|---|
| default | 19 |
| limbic | 15 |
| somatomotor | 14 |
| visual | 14 |
| frontoparietal | 7 |
| salience_ventral_attention | 7 |
| dorsal_attention | 4 |

Some assignments are close calls (network share < 0.5): Precuneus, Temporal_Inf, Frontal_Inf_Oper,
Frontal_Sup_2_R, Supp_Motor_Area_L, Cingulate_Mid_L, Parietal_Inf_L and OFCant_L. The table keeps the share, so
projects can require a minimum.

## The run

- **One continuous run in chunks.**
  - A 2 s transient, then chunks of `epoch_s`.
  - Activity history (for the conduction delays) and the noise state carry over between chunks.
  - Without noise, a chunked run equals one long run bit for bit (tested).
  - Memory stays bounded: 5 min of BOLD needs about 0.65 GB instead of about 4 GB.
- **The epochs** are the first `epochs` chunks after the transient.
- **Signal: the current proxy, version 1.0.**
  - It is the D1 definition, now fixed. E activity is filtered with an AMPA kernel (0.1/2 ms) and I
    activity with a GABA-A kernel (0.5/10 ms), and the two are summed. It is sampled at 1 kHz.
  - It serves as the LFP-like signal and as the MEG-like source signal; the MEG branch differs only
    by the field spread added later (S7, B10).
  - It is computed as a stream, with filter states carried over, so chunk boundaries leave no
    trace.
  - Compared with the zero-phase pipeline used for calibration, it lags by a constant 10 ms in
    every node and is otherwise identical (tested).
- **Features** (`features-v0`, [features_v0.md](features_v0.md)): the epochs are one contiguous
  recording, so their spectrum is one Welch estimate over all of them. Spectra, band power and the
  specparam fit per node; AEC raw and orthogonalised and wPLI in five bands, with node strengths
  and subject-level means within and between the Yeo-7 networks; BOLD static FC from 20 volumes
  on. Up to `reference-v2`: `spectral-v1`, a spectrum per epoch averaged over the epochs, and
  alpha AEC only.
- **BOLD (optional).** neurolib's Balloon–Windkessel model, driven by 50 × (E − E_rest), i.e.
  activity relative to rest. One sample per 2 s. The first `bold_discard_s` after the transient
  are dropped.
  - E_rest is each node's resting E from a noise-free run of the subject's own network
    (`sim.bold_rest`: criteria-v0's 3 s settling run, mean over the last 1 s). `subjects.parquet`
    records the source in `bold_rest`: "fixed_point" if E settled, "noise_free_mean" if the
    noise-free network oscillates or drifts.
  - `reference-v1` (2026-12-20) replaced neurolib's WC convention, 50 × E. At a fixed point E is
    far from 0, so that input drives resting blood flow to many times baseline, where the balloon
    model barely responds. For one control subject (5 min), the old input gave BOLD a constant
    offset (mean 0.055) with an SD of 0.00003 over time; the new one fluctuates around 0 with an
    SD 17× larger. Results made with `reference-v0` BOLD should not be used.

## Outputs

| file | rows | content |
|---|---|---|
| `subjects.parquet` | one per subject | group, seed, the subject's factors and covariates, perturbation summary, max SD of E and `near_linear`, share of clear peaks, the subject-level `features-v0` (medians, connectivity and BOLD FC means), run time, versions |
| `features.parquet` | one per subject and node | name, network, `perturbed`, mean and SD of E, the node-level `features-v0` (spectral features, connectivity strengths) |
| `ground_truth.parquet` | one per perturbed node | parameter, factor, label, selector, node, name, network |
| `subjects/<id>.yaml` | – | each subject in full, re-runnable on its own |
| `signals/<id>.npz` | – | only with `keep_raw`: `current_proxy` (epochs × nodes × samples, float32), `bold`, `fs`, `tr_s` |

- **Provenance.** The Parquet files carry provenance (cohort spec, git commit, package versions),
  as in every ei-shared result.
- **Resuming.** Finished subjects are kept in `parts/`, so an interrupted cohort resumes.
- **What is stored.** Following the plan's storage rule, only specs, seeds and features are kept
  by default, not raw signals.
- **Not here.** Amplitude-envelope correlation and static FC are S3's.

## Reference values (default layout: 4 × 10 s after 2 s)

| median node, mean ± SD over subjects | 20 controls without variation | 30 controls with `jitter-v0` |
|---|---|---|
| peak (Hz) | 12.44 ± 0.19 | 12.32 ± 0.60 (11.1–13.4) |
| median peak in alpha (8–13 Hz) | 20 / 20 | 27 / 30 |
| aperiodic exponent | 2.502 ± 0.006 | 2.501 ± 0.031 |
| relative alpha power | 0.340 ± 0.003 | 0.337 ± 0.014 |
| relative beta power | 0.242 ± 0.002 | 0.246 ± 0.031 |
| relative gamma power | 0.0200 ± 0.0001 | 0.0202 ± 0.0019 |
| nodes with a clear peak | 0.999 | 0.995 (lowest 0.91) |
| max SD of E | ≤ 0.0016 | ≤ 0.0017 |

- **The peak depends on the epoch layout.** With 4 × 10 s epochs, the peak of the unvaried point
  comes out 0.2–0.4 Hz lower than with one 60 s epoch. One 60 s epoch through S2 gives
  12.67 ± 0.06 Hz (3 seeds), matching the Step 3 value of 12.63 ± 0.11 Hz. The other features
  agree.
  - The peak is broad, and how the spectrum is estimated moves its maximum. Compare peaks only
    within one layout.
  - The other features do not depend on the layout.
- **The jitter spreads controls by several seed SDs.** Peak, exponent and band powers spread 3–19
  times more than across noise seeds alone. Three of 30 controls peak just above 13 Hz.

**Cost.** About 12 s per subject at 40 s on one core; 3 workers simulate about 15 subjects per
minute. With 5 min of BOLD, a subject takes about 70 s (322 s simulated) and peaks at 0.65 GB of
traced Python memory.

## Known limits

- **Connectivity has no measurable structure at `control_v0`, and raising K_gl does not fix it
  within the criteria.** See [Connectivity check](#connectivity-check) below.
- **The parameters are far from published WC values**, and the peak sits high in alpha (see
  [control_v0.md](control_v0.md)).
- **`jitter-v0`, `threshold-v0`, the Yeo-7 assignment and the schema are provisional**, to be fixed
  at the kick-off and by B7.

## Connectivity check

Scripts: [`fc_check.py`](../studies/s2_reference/fc_check.py) (simulations) and
[`linear_fc.py`](../studies/s2_reference/linear_fc.py) (linear estimate).

The simulations ran K_gl at control_v0's value × 1–16, with no variation, 2 seeds and 320 s per
run. Each run gave:
- BOLD FC over 5 min;
- the amplitude-envelope correlation (AEC) of the current proxy in alpha and beta, plain and
  pairwise orthogonalised;
- for both, the correlation over node pairs with log structural connectivity (SC) and with
  neurolib's empirical HCP FC.

The AEC here is provisional; S3 owns the definition.

| K_gl × | criteria (headroom) | median peak (Hz) | BOLD FC: mean, r with SC, r with empirical | plain AEC alpha / beta: r with SC | orthogonalised AEC: r with SC |
|---|---|---|---|---|---|
| 1 | pass | 12.9 | 0.00, 0.00, 0.02 | −0.01 / 0.01 | −0.02 / 0.01 |
| 2 | pass | 14.1 | 0.00, 0.01, 0.02 | −0.01 / 0.01 | −0.02 / 0.01 |
| 6 | pass | 14.5 | 0.00, 0.03, 0.03 | 0.02 / 0.02 | −0.02 / 0.00 |
| 12 | **fail** (min gain 0.04) | – | – | – | – |
| 16 | **fail** (gain 0) | 15.3 | 0.01, 0.08, 0.07 | 0.24 / 0.35 | −0.01 / 0.03 |

The BOLD columns were rerun with `reference-v1` (BOLD relative to rest, 2026-12-20; 2 seeds
for every factor); the envelope-FC columns are unchanged by that fix. For comparison, empirical HCP FC has a mean of 0.34 and correlates with SC at r = 0.46. The SD of
r over node pairs between seeds is about 0.02.

**Why.** Linearised at its fixed point, `control_v0`'s correlations do follow the connectome
(r = 0.59 with SC, 0.35 with empirical FC). But their size is tiny: the mean zero-lag correlation
of E is 0.0004, far below what minutes of data can resolve.

| K_gl × | mean correlation (linear) | slowest mode, decay rate (1/ms) | stable? |
|---|---|---|---|
| 1 | 0.0004 | 0.031 | yes |
| 4 | 0.002 | 0.027 | yes |
| 8 | 0.006 | 0.021 | yes |
| 16 | 0.03 | 0.008 | yes |
| 32 | – | – | no: it oscillates |

Each node's own loops are strong: c_excexc 11, c_inhexc 34, with fast decay. Against them, the
coupling (K_gl 0.47 × a median row sum of 1.8) is weak. Correlations of a realistic size need the
network close to its critical point. There:
- the headroom criterion fails, because halving inhibition tips the network over;
- the peak leaves alpha, at 14 Hz from 2 × K_gl on.

**Consequence.** `control_v0` suits the spectral, MEG-like projects, but not projects that need
BOLD FC or envelope FC with structure. That needs a decision on the working point, not a fix in
S2.
