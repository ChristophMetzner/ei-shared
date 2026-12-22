# ei-shared

**Shared simulation and feature layer for the E/I thesis portfolio**

The code the thesis projects share:

- **Whole-brain models** on the HCP connectome:
  - `aln_v1`, the E/I control model (ALN, an AdEx mean-field model; the default);
  - `sl_v1`, a Stuart–Landau comparison model;
  - `control_v0`, the earlier Wilson–Cowan working point.

  All three have per-region parameters and perturbations and can jitter the connectome; `aln_v1` and `sl_v1` also run on individual HCP connectomes.
- **Virtual subjects** (S2): subjects and cohorts from YAML, with MEG/LFP-like and BOLD signals and ground-truth records of the perturbed regions.
- **The shared feature set** `features-v0` (S3): the same spectral and connectivity features for simulated and empirical M/EEG (arrays or MNE), and BOLD FC.
- **Tools:**
  - the single-node Wilson–Cowan regime atlas (D1);
  - the benchmark harness (S6);
  - the working-point criteria.

Projects install it at a release tag:

```toml
[tool.uv.sources]
ei-shared = { git = "https://github.com/ChristophMetzner/ei-shared", tag = "vX.Y.Z" }
```

Changes come in as pull requests (e.g. after the week-6 integration day) and are released as new tags. Never move an existing tag.

## Modules

| Module | Prep item | Content |
|---|---|---|
| `ei_shared.bench` | S6 | Timing and accuracy harness for neurolib Wilson–Cowan runs. `uv run python -m ei_shared.bench --help`; results are collected in [`benchmarks/`](benchmarks/README.md) |
| `ei_shared.atlas` | D1 | Single-node regime atlas: regimes, validity criteria, prior-range information and spectral features. See below |
| `ei_shared.features` | S3 | The shared feature set `features-v0`, the same code for simulated and empirical M/EEG: spectra (band power, specparam, alpha peak), AEC raw and orthogonalised and wPLI in five bands, BOLD static FC, network summaries; input from arrays or MNE. See below |
| `ei_shared.spectral` | D1 | Spectral features `spectral-v1` (the settings D1 and results before `features-v0` use): [`docs/spectral_v1.md`](docs/spectral_v1.md) |
| `ei_shared.signals` | S2 | Current proxy from E and I activity (Gao et al. 2017 kernels), version 1.0: the LFP-like signal and the MEG-like source signal; a streaming version for long runs |
| `ei_shared.sim` | S2 | Reference simulation: virtual subjects from YAML (`virtual-subject-v1`) on `aln_v1` (default), `sl_v1` or `control_v0`, node-level perturbations by network, individual or jittered connectomes, ground truth, optional BOLD, cohorts. See below |
| `ei_shared.envelope_fc` | criteria-v1 | Band-limited amplitude-envelope correlation, raw and pairwise-orthogonalised (Hipp et al. 2012), defined as in the MEG reference features (100 Hz, mne FIR, 0.2 Hz envelope low-pass) |
| `ei_shared.network` | S2 | Wilson–Cowan network with per-node parameters, bit-identical to neurolib 0.6.2 (which allows per-node values only for the external input) |
| `ei_shared.aln` | control | ALN (AdEx mean-field) network with per-region local parameters (inputs, couplings, synaptic time constants, local delays, adaptation), bit-identical to neurolib 0.6.2 for identical regions; optional recording of the synaptic input to E (`record_every`); adapted from neurolib's integrator (MIT, notice in the module) |
| `ei_shared.aln_network` | control | ALN network on the hcp connectome: node "2 Hz s3", regional J_ei gradient, held operating point, noise-free threshold, chunked noise runs, readouts v1 (synaptic-current MEG proxy, envelope-driven BOLD) |
| `ei_shared.sl` | control | Stuart–Landau network (driven or diffusive coupling, regional damping gradient and frequency draw), threshold `k_crit`, MEG (Re z) and BOLD (\|z\|) readouts |
| `ei_shared.bold` | control | BOLD from a neural drive (neurolib balloon model, linear regime, TR 0.72 s) and band envelopes |
| `ei_shared.control.models` | control | The two control models after criteria-v1 from `sl_v1.yaml` and `aln_v1.yaml`: `sl_point`, `sl_run`, `aln_point`, `aln_run` with regional perturbations, `summary_features`; each file holds perturbation sets, tolerance, baseline and reference effects. See below |
| `ei_shared.control` | S2 | Working-point criteria `criteria-v0` and the control working point `control_v0`. See below |

## S2: reference simulation

One YAML file per virtual subject, on the E/I control model `aln_v1` (default), the reference fit `sl_v1`, or `control_v0` (Wilson–Cowan; `virtual-subject-v0` files). Until B7 delivers its package, simulation projects use this.

```bash
uv run python -m ei_shared.sim studies/s2_reference/demo_cohort_aln.yaml --out results/cohorts/s2-demo-aln --jobs 3
uv run python -m ei_shared.run task=cohort sim=reference      # the same through Hydra and MLflow
```

```python
from ei_shared import sim

r = sim.simulate_subject(sim.load_subject("subject.yaml"))  # features, ground truth, record
```

- **Subject** (`virtual-subject-v1`, a draft for the kick-off contract): seed, group, working point, the subject's variation, covariates and their effects, perturbations (`parameter`, `factor`, `nodes`: `network:<yeo7>`, `lobe:<name>`, `hubs`, `all` or a list), signal settings.
- **Variation:** on `sl_v1`/`aln_v1` (`threshold-v0`) each subject's coupling is drawn as a fraction of the noise-free threshold (ALN 0.90–0.98, SL 0.95–0.98), so every unperturbed subject stays damped, plus 1 % node jitter on SL; on `control_v0` `jitter-v0` (5 %).
- **Structure:** the average connectome, one of neurolib's 7 individual HCP connectomes (`connectome: {individual: 0-6 | draw}`), and/or log-normal jitter of weights and lengths. On `sl_v1`/`aln_v1` the coupling is a fraction of the subject's own connectome's threshold: shipped for the individual connectomes, computed per subject with jitter (SL ~10 s, ALN ~5 min).
- **Run:** 2 s transient, then 4 × 10 s epochs as one continuous run (about 15 s per subject on `aln_v1`/`sl_v1`, 10 s on `control_v0`); optional BOLD (TR 0.72 s on the control models, 2 s on `control_v0`).
- **Outputs:** `subjects.parquet` (one row per subject, with the subject-level `features-v0`), `features.parquet` (one row per node: `features-v0` of the MEG proxy, mean and SD of the model's activity, perturbed or not), `ground_truth.parquet` (one row per perturbed node), the YAML of every subject, and raw signals on request.
- **Regions:** the 80 nodes with names, MNI centroids, lobe and Yeo-7 network ([`regions.csv`](src/ei_shared/sim/regions.csv), from the public AAL2 and Yeo et al. 2011 atlases).
- Details and checks: [`docs/s2_reference.md`](docs/s2_reference.md); example: [`notebooks/s2_reference.ipynb`](notebooks/s2_reference.ipynb).

## S3: shared feature set `features-v0`

The same features, with the same code and settings, for simulated and empirical M/EEG (`ei_shared.features`). The settings are those of the empirical MEG features' methods note, which criteria-v1 also scores with.

```python
from ei_shared import features

fs = features.compute(features.from_mne(raw))  # or features.from_array(x, fs, names)
fs.nodes  # one row per signal
fs.subject  # subject-level summaries
features.subject_row(fs)  # one flat row per subject
```

- **Spectra** (200 Hz, Welch 4 s, 1–90 Hz): relative and absolute power in six bands (gamma split at 45–55 Hz around line noise), specparam fixed-mode fit over 2–40 Hz, the strongest peak and the alpha peak (7–14 Hz).
- **Connectivity** (100 Hz; delta, theta, alpha 8–12, beta, low gamma): AEC raw and orthogonalised, wPLI. Per signal its strength; per subject the mean, within- and between-network means.
- **BOLD:** static FC (Pearson) with the same summaries.
- **Checks:** identical to criteria-v1's functions; known-answer tests for the exponent, the alpha peak, leakage (orthogonalised AEC and wPLI ignore zero-lag mixing) and phase lag; MNE Raw and Epochs.
- Definitions, outputs and caveats: [`docs/features_v0.md`](docs/features_v0.md). S2 computes `features-v0` for every subject since `reference-v3`.

## Control working point `control_v0`

The default every simulation project starts from: all 80 nodes of neurolib's `hcp` connectome with the same Wilson–Cowan parameters, a noise-driven fixed point with an alpha peak (median node 12.6 Hz), near-linear, and still stable when I→E or E→I coupling is halved or τ_I raised by half, on all nodes or on the 10 hubs.

```python
from ei_shared import network
from ei_shared.control import working_point as wp

params, node = wp.setup()  # or wp.setup(perturb={"c_inhexc": 0.5}, nodes=wp.target_nodes())
r = network.simulate(params, node, duration_ms=62_000, seed=1)  # drop the first 2 s
```

- Every value, the confirmed baseline (20 seeds × 60 s) and reference effect sizes are in [`control_v0.yaml`](src/ei_shared/control/control_v0.yaml).
- How it was found: [`docs/control_criteria.md`](docs/control_criteria.md) (criteria and searches), [`docs/control_v0.md`](docs/control_v0.md) (confirmation and choice). Context: [`docs/wc_literature.md`](docs/wc_literature.md), [`docs/control_isp.md`](docs/control_isp.md).
- **Successors (v0.4.0):** driven Stuart–Landau as the reference fit and ALN as the E/I model, see below. `control_v0` stays available; `ei_shared.sim` runs it for `virtual-subject-v0` files or when a subject names it.
- **Not the published WC values.** τ_E/τ_I 24/26 ms and strong inhibition buy the headroom; theses comparing with published fits should say so. Candidate 1919 (10 Hz) is the documented alternate.

## Control models after criteria-v1: `sl_v1` and `aln_v1`

Two controls for different purposes (decision 2026-12-19), both damped networks driven by noise a few per cent below a collective alpha instability, with regional differences along a posterior–anterior or sensory–transmodal gradient:

- **Driven Stuart–Landau (`sl_v1`), the reference fit:** the model that methods and analyses are checked against. It has no E and I populations, so its parameters (damping, frequency) are not E/I.
- **ALN (`aln_v1`), the E/I model:** AdEx mean-field populations with a regional J_ei gradient, for projects that change E/I explicitly (J_ei, J_ie, τ_si and the other node parameters), with physiological readouts (synaptic-current MEG proxy, envelope-driven BOLD).

```python
from ei_shared.control import models

out = models.sl_run(120.0, seed=1)  # {"meg", "bold", "z"}; 20 s transient dropped
out = models.sl_run(120.0, seed=1, perturb={"a": 0.85}, nodes="hubs")
out = models.aln_run(120.0, seed=1, perturb={"Jei_max": 0.9})  # {"meg", "bold", "rate_e"}
feats = models.summary_features(out["meg"], out["bold"])
```

- **Stored values:** [`sl_v1.yaml`](src/ei_shared/control/sl_v1.yaml) and [`aln_v1.yaml`](src/ei_shared/control/aln_v1.yaml) hold each point, a baseline (20 seeds × 120 s), perturbation sets inside the damped range, the tolerance range and reference effects.
- **Close to threshold by design:** the damped range is narrow (leading mode −0.2 /s for SL, −0.4 /s for ALN, noise-free). Larger perturbations study a regime transition.
- **How they were chosen:** [`docs/criteria_v1.md`](docs/criteria_v1.md) (criteria), [`docs/control_v2.md`](docs/control_v2.md) (SL), [`docs/aln_assessment.md`](docs/aln_assessment.md) (ALN), [`docs/control_models.md`](docs/control_models.md) (roles, defaults, limitations).

## D1: single-node regime atlas

Where one neurolib WC node is a responsive fixed point or oscillates, and where it is silent, saturated or bistable, over `c_excinh` (5–30), `c_inhexc` (4–30), `tau_inh` (2–40 ms) and `exc_ext` (0–5); 56,448 grid points, all other parameters at neurolib defaults. Valid points also carry spectral features of the LFP-like proxy (peak frequency, band powers, aperiodic exponent) at `sigma_ou` 0.005, 0.01 and 0.02. Results and figures: [`docs/d1_atlas/summary.md`](docs/d1_atlas/summary.md).

```python
from ei_shared import atlas

dyn, feats = atlas.load()  # downloads the release asset once
atlas.lookup({"c_inhexc": 10, "exc_ext": 1.2}, dyn)  # nearest grid point
atlas.classify({"c_inhexc": 10.3, "exc_ext": 1.17})  # exact, about 10 ms
atlas.valid_ranges()  # criteria and prior-range information
```

- **Valid** means a fixed point at which both populations respond (sigmoid gain at least 5 % of its maximum) or a limit cycle, with no second attractor. Regimes come from noise-free runs from a low and a high start, cross-checked against the fixed points and eigenvalues computed from the equations, both for the differential equation and for neurolib's Euler step.
- **Step artefacts.** At dt = 0.1 ms, neurolib's Euler step turns some fast, weakly damped foci (mostly tau_inh ≤ 5 ms, 75–250 Hz) into limit cycles that the model does not have; they vanish at a finer step. The atlas flags them (`dt_artifact`) and excludes them. Projects running near these points should use a smaller dt.
- **Prior ranges.** The valid region is not a box. `valid_ranges.yaml` gives, per parameter, the valid envelope and the valid fraction per level; choose a box and mask it with `lookup` or `classify`. Calibrating the control prior is B7's work.
- **Single node.** In the network each node also gets K_gl × connectome × E as input; check any working point there (S2).
- **Provisional settings.** LFP proxy, Welch and specparam settings are D1's own until S2/S3 fix them; they are stored in `valid_ranges.yaml` and in each file's provenance.
- **Regenerate:** `uv run python -m ei_shared.atlas` (full preset: 25 min on a 10-core laptop with 12 workers, resumable; `--preset quick` for a few minutes). Output goes to `data/d1_atlas/<preset>/`. `atlas.load()` looks in `$EI_SHARED_D1` or a user cache folder.
- Example: [`notebooks/d1_atlas.ipynb`](notebooks/d1_atlas.ipynb).

Unlike the thesis projects, the shared layer depends on neurolib and specparam directly (not through an extra), so every project that installs it can simulate.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and git. uv installs Python 3.11 itself.

```bash
uv sync --all-extras          # create .venv from uv.lock
uv run pre-commit install     # once per clone
uv run pytest                 # all tests should pass
uv run python -m ei_shared.run seed=1
```

The run writes `results/example/seed1.parquet` and logs to MLflow. To browse the runs:

```bash
uvx mlflow ui --backend-store-uri sqlite:///results/mlflow/mlflow.db
```

## Sweeps on the laptop

Hydra runs one job per combination of the values given with `--multirun`. Add `hydra/launcher=joblib` to run them in parallel on all cores:

```bash
uv run python -m ei_shared.run --multirun seed=0,1,2,3 hydra/launcher=joblib
uv run python -m ei_shared.run --multirun seed="range(0,40)" hydra/launcher=joblib hydra.launcher.n_jobs=6
```

Each job writes its own Parquet file and MLflow run. Use `n_jobs` to leave a core or two free; for long sweeps, check memory per job first.

## Layout

| Path | Content |
|---|---|
| `src/ei_shared/` | Code. `run.py` is the entry point; `io.py` writes Parquet files with provenance |
| `configs/` | Hydra configs. Override on the command line: `seed=3 task.n_subjects=50` |
| `tests/` | pytest |
| `notebooks/` | Notebooks (outputs are stripped on commit) |
| `reports/` | Small tables and figures that belong in git (hand-over results table) |
| `data/`, `results/` | Local data and outputs, **never committed** |

## Rules

- **Every result file carries its provenance.** Write tables with `io.write_parquet(df, path, collect_provenance(cfg))`: it stores the seed, the resolved config and its hash, the git commit and package versions in the file. `io.read_provenance(path)` reads them back.
- **Commit before you run** anything you want to keep: the provenance records whether the working tree had uncommitted changes (`git_dirty`).
- **No data in git.** Restricted data (SRPBS, Cam-CAN, OMEGA, NDA cohorts) and features derived from them stay on approved institutional storage. Point `DATA_ROOT` there. Do not upload them to Colab or similar services.
- **Dependencies** are added with `uv add <package>` (or `uv add --optional <extra> <package>`), which updates `uv.lock`. Commit both files.
- **Template-owned files** are updated with `uvx copier update`, not by hand: `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `.gitignore`, `.gitattributes`. Copy a file under a new name if a project needs its own version.

## Cluster

This project runs on a laptop. If it later needs the cluster, add the SLURM, Snakemake and Apptainer templates with

```bash
uvx copier update --data uses_cluster=true
uv lock
```

and set `paths=cluster` with `DATA_ROOT` and `RESULTS_DIR` pointing to the cluster storage.
