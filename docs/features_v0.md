# The shared feature set `features-v0` (prep item S3)

One set of features with fixed settings for every project, computed by the same code from
simulated and empirical M/EEG: `ei_shared.features`. It is needed by:
- B4 (sensor EEG);
- B6 (MEG fits);
- B7, which takes it over;
- B9–B12 (regional features of simulated subjects).

S2 computes it for every virtual subject since `reference-v3`.

Decisions 2026-12-22, released in ei-shared v0.7.0:
- **Settings:** those of the methods note of the empirical MEG features, which criteria-v1 also
  scores with. Simulated and empirical data are then treated identically.
- **Connectivity:** AEC, raw and orthogonalised, in all five bands, plus wPLI.
- **S2:** switches to these features.

`spectral-v1` (`ei_shared.spectral`, [spectral_v1.md](spectral_v1.md)) stays for D1 and older
results. Its settings were tuned on simulated proxy signals: its 1–100 Hz range and 2–100 Hz fit
take in line noise and EEG muscle activity.

## Use

```python
from ei_shared import features

rec = features.from_mne(raw)  # mne Raw or Epochs; or features.from_array(x, fs, names)
fs = features.compute(rec)  # add bold=<signals x volumes> for static FC
fs.nodes  # one row per signal (region or channel)
fs.subject  # subject-level summaries
features.subject_row(fs)  # summaries + every node feature as <feature>__<signal>
fs.matrices["aec_orth_alpha"]  # every connectivity matrix
```

**Input** (`Recording`):
- signals × samples, or epochs × signals × samples, with the sampling rate (at least 200 Hz) and a
  name per signal;
- optionally a network label per signal, used for network summaries;
- NaN or infinite values are refused.

**Contiguous epochs** (pieces of one recording, as in S2) are joined. **Separate epochs**
(`mne.Epochs`) are treated one by one:
- spectra are averaged;
- AEC matrices are averaged;
- wPLI sums are pooled.

**`from_mne`:**
- drops bad channels;
- takes the kind (MEG, EEG) from the channel types;
- refuses a Raw with bad-segment annotations: epoch it first (`mne.make_fixed_length_epochs` drops
  epochs that overlap bad segments).

## Settings (`ei_shared.features.settings`)

| item | setting |
|---|---|
| power spectrum | mean removed, resampled to 200 Hz, Welch with 4 s Hann windows and 50 % overlap (0.25 Hz resolution), 1–90 Hz |
| band power | trapezoidal; relative = band / power over 1–90 Hz. Bands: delta 1–4, theta 4–8, alpha 8–13, beta 13–30, low gamma 30–45, high gamma 55–90 Hz |
| aperiodic fit | specparam (2.0.0rc7), fixed mode, 2–40 Hz; peak widths 1–8 Hz, at most 6 peaks, minimum height 0.05 |
| alpha peak | the strongest specparam peak centred in 7–14 Hz |
| connectivity signals | mean removed, resampled to 100 Hz, band-passed with mne's zero-phase FIR filter (defaults), Hilbert transform |
| connectivity bands | delta 1–4, theta 4–8, alpha 8–12, beta 13–30, low gamma 30–45 Hz |
| AEC | Pearson correlation of the envelopes low-passed at 0.2 Hz; orthogonalised: pairwise (Hipp et al. 2012), mean of both directions |
| wPLI | \|Σ Im(z_i z_j\*)\| / Σ \|Im(z_i z_j\*)\| over time samples (Vinck et al. 2011) |
| BOLD | Pearson correlation of the time series |

**Two quirks of the methods note are kept on purpose,** so that model and data stay identical:
- alpha is 8–13 Hz for power but 8–12 Hz for connectivity;
- the 1–90 Hz total of relative power includes 45–55 Hz, which holds line noise in data.

## Outputs

**Node table** (`fs.nodes`, one row per signal):

| column | meaning |
|---|---|
| `signal`, `network` | name and (if given) network label |
| `ap_offset`, `ap_exponent` | specparam aperiodic fit (log10 power; exponent of 1/f^χ) |
| `fit_r2`, `fit_error` | quality of the specparam fit |
| `n_peaks` | number of specparam peaks |
| `peak_hz`, `peak_power`, `peak_bw_hz` | the strongest peak: centre, power above the aperiodic fit (log10), width |
| `alpha_hz`, `alpha_power`, `alpha_bw_hz` | the strongest peak centred in 7–14 Hz |
| `relpow_<band>`, `abspow_<band>` | relative and absolute band power (6 bands) |
| `<metric>_<band>_strength` | mean connectivity of the signal with all others (metric: `aec_orth`, `aec_raw`, `wpli`; 5 bands) |
| `bold_fc_strength` | the same for BOLD FC, if BOLD was given |

Absent peaks and failed fits are NaN.

**Subject summaries** (`fs.subject`):

| key | meaning |
|---|---|
| `features_version`, `kind`, `n_signals`, `n_epochs`, `duration_s` | the record |
| `median_<feature>` | median over signals of `ap_exponent`, `ap_offset`, `peak_hz`, `alpha_hz`, `alpha_power`, `relpow_<band>` |
| `alpha_share` | share of signals with an alpha peak |
| `<matrix>_mean` | mean over all pairs (matrix: `<metric>_<band>` or `bold_fc`) |
| `<matrix>_within`, `<matrix>_between` | mean over pairs within any network and between networks (with labels) |
| `<matrix>_net_<a>__<b>` | mean over pairs of networks a and b (a = b: within a) |

`subject_row(fs)` adds every node feature as `<feature>__<signal>`: one flat row per subject, the
plan's "one row per subject". The matrices are in `fs.matrices`, and their upper triangle comes
from `features.upper`.

**In S2** (`ei_shared.sim`, `reference-v3`):
- the node table is `features.parquet`, next to the model's activity and the ground truth;
- the subject summaries are columns of `subjects.parquet`;
- `clear_peak_share` (the share of nodes with `peak_power` ≥ 1) is kept from `reference-v2`;
- epochs must be at least 4 s long (one Welch window), and BOLD needs at least 20 volumes for
  static FC.

## Checks (`tests/test_features.py`)

- **Identity with criteria-v1:** spectra, relative power and specparam results equal those of
  criteria-v1's functions (`studies/criteria_v1/empirical_targets.py`; relative tolerance 1e-12 for
  spectra and power, 1e-9 for the fits), and the settings are the same. AEC equals
  `envelope_fc.band_aec`.
- **Known spectrum:** 1/f^1.5 noise plus a 10 Hz rhythm gives an exponent within 0.2 of 1.5 and
  an alpha peak within 0.5 Hz of 10 Hz.
- **Leakage:** with zero-lag mixing of two independent alpha sources (each leaking at 0.5 into the
  other), raw AEC is above 0.8. Orthogonalised AEC stays within ±0.15, and wPLI below 0.15. In
  the test the values are 0.95 (raw), 0.07 (orthogonalised) and 0.06 (wPLI).
- **Lag:** a consistent quarter-cycle lag gives a wPLI above 0.9, also pooled over separate
  epochs.
- **Summaries:** network means and node strengths agree with values worked out by hand, and
  BOLD FC with `np.corrcoef`.
- **MNE:** a synthetic `RawArray` and `Epochs` keep the right channels, kind, contiguity and
  shapes, and a Raw with bad-segment annotations is refused.

## Runtime

80 signals for 60 s at 1 kHz take about 14 s on one core: 80 specparam fits, and 15 connectivity
matrices from 5 bands with 3 metrics. Most of it is the orthogonalised AEC. In S2 this adds about
10 s per subject, so a control-model subject now takes about 25 s (4 × 10 s).

## Caveats

- **Orthogonalised AEC:** the envelope of Im(z_i conj(z_j)/|z_j|) is taken as its absolute value.
  This is our reading of the reference code (`orth_fc`); checking it against that code is pending.
- **AEC needs long data:** the 0.2 Hz envelope low-pass is unreliable under about 20 s per epoch,
  and a warning says so. Separate epochs should be long, or use wPLI.
- **The aperiodic exponent of model proxies** is a broadband slope; compare it within a model
  ([spectral_v1.md](spectral_v1.md)).
- **Sensor EEG/MEG:** field spread inflates raw AEC between neighbouring channels.
  Orthogonalised AEC and wPLI are the leakage-insensitive measures.
- **EEG gamma:** gamma power in EEG carries muscle activity, so preprocessing (ICA, B4) matters
  more than the settings here.
