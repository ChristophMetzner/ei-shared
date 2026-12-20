# S2: reference simulation (`reference-v1`)

The reference simulation script of the thesis plan (prep item S2): a neurolib Wilson–Cowan
wrapper that simulates virtual subjects from YAML at the calibrated working point `control_v0`.
B4, B6 and B9–B12 use it until B7 delivers the shared package, and B7 starts from it. It is
deliberately small. The following are B7's thesis work:
- a calibrated prior;
- systematic dt and length studies;
- the reference cohorts.

Code: `ei_shared.sim`. Example: [`notebooks/s2_reference.ipynb`](../notebooks/s2_reference.ipynb).

## Use

```bash
# a subject or a cohort; results, the YAML of every subject and provenance go to --out
uv run python -m ei_shared.sim studies/s2_reference/demo_cohort.yaml --out results/cohorts/s2-demo --jobs 3
# the same through Hydra (logged to MLflow); the cohort spec is configs/sim/reference.yaml
uv run python -m ei_shared.run task=cohort sim=reference sim.groups.0.n=20
```

```python
from ei_shared import sim

s = sim.load_subject("subject.yaml")
r = sim.simulate_subject(s)  # r.features, r.ground_truth, r.record; r.epochs, r.bold if asked
sim.run_cohort("cohort.yaml", "results/cohorts/x", n_jobs=3)
```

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
- **Spectral features** (`spectral-v1`): a Welch spectrum per epoch, averaged over the epochs, then
  one fit per node.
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
| `subjects.parquet` | one per subject | group, seed, the subject's factors and covariates, perturbation summary, max SD of E and `near_linear`, share of clear peaks, run time, versions |
| `features.parquet` | one per subject and node | name, network, `perturbed`, mean and SD of E, the `spectral-v1` features |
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
- **`jitter-v0`, the Yeo-7 assignment and the schema are provisional**, to be fixed at the kick-off
  and by B7.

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
