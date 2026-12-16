# D1 single-node regime atlas

ei-shared 0.2.0, preset `full`, grid hash `cb68780fc519`, created 2026-12-15. 56,448 grid points; computed in 27.0 min wall time on 12 workers (4 invocation(s), resumed runs skip finished blocks).

Single neurolib WC node; all parameters not on the grid at neurolib defaults (see `valid_ranges.yaml` for the criteria). Regimes come from noise-free runs from a low and a high start; features from noisy runs of the LFP-like proxy.

## Grid

| parameter | range | levels | valid envelope |
|---|---|---|---|
| c_excinh | 5–30 | 16 | 5–30 |
| c_inhexc | 4–30 | 14 | 6–30 |
| tau_inh | 2–40 | 12 | 2–40 |
| exc_ext | 0–5 | 21 | 0–5 |

Noise levels (feature pass): 0.005, 0.01, 0.02; 2 seeds × 10 s each.

## Regimes

| regime | points | share |
|---|---|---|
| oscillation | 20,408 | 36.2 % |
| saturated | 17,902 | 31.7 % |
| fixed_point | 13,874 | 24.6 % |
| silent | 3,139 | 5.6 % |
| bistable | 1,125 | 2.0 % |

**Valid: 58.1 %** of the grid (32,792 points: fixed point or oscillation, no second attractor, not an artefact of the step). Excluded on top of the regimes above: 728 points with hidden bistability (a second attractor found by the stability check only) and 1,355 oscillations that exist only because of neurolib's Euler step at dt = 0.1 ms (the differential equation has a stable focus there; the oscillation vanishes at a finer step). Not yet settled after 5 s: 83 points.

Limit-cycle frequency of valid oscillations (noise-free): 33.0 [13.9–96.7] Hz (median [10–90 %]); 5.4 % of valid points oscillate faster than 100 Hz, above the feature range. They count as valid by the criteria; filter on `osc_freq_hz` if a prior should exclude them.

## Cross-check: simulation against linear stability

| regime | multistable | stable | unstable |
|---|---|---|---|
| bistable | 1122 | 3 | 0 |
| fixed_point | 100 | 13765 | 9 |
| oscillation | 0 | 35 | 20373 |
| saturated | 274 | 17628 | 0 |
| silent | 319 | 2820 | 0 |

Rows: simulated regime; columns: stability of neurolib's Euler map at dt = 0.1 ms. Agreement: 98.7 %. Expected pairs: oscillation – unstable, bistable – multistable, every fixed-point regime – stable. A fixed-point regime with multistable means a second stable state neither start reached; an oscillation with stable means a limit cycle coexists with a stable fixed point. Both are counted as hidden bistability.

Differential equation (rows) against the Euler map (columns); off-diagonal cells are points where the step changes the dynamics:

| lin_regime | multistable | stable | unstable |
|---|---|---|---|
| multistable | 1815 | 97 | 0 |
| stable | 0 | 34154 | 1364 |
| unstable | 0 | 0 | 19018 |

## Valid fraction by parameter level

- **c_excinh**: 5: 10%, 6.66667: 38%, 8.33333: 56%, 10: 66%, 11.6667: 70%, 13.3333: 70%, 15: 65%, 16.6667: 62%, 18.3333: 62%, 20: 62%, 21.6667: 62%, 23.3333: 62%, 25: 61%, 26.6667: 61%, 28.3333: 61%, 30: 61%
- **c_inhexc**: 4: 0%, 6: 1%, 8: 15%, 10: 31%, 12: 47%, 14: 63%, 16: 77%, 18: 81%, 20: 83%, 22: 83%, 24: 83%, 26: 83%, 28: 83%, 30: 83%
- **tau_inh**: 2: 52%, 2.75: 53%, 3.75: 54%, 5: 57%, 6.5: 59%, 8.5: 60%, 11: 60%, 14: 60%, 18: 60%, 23: 60%, 30: 60%, 40: 60%
- **exc_ext**: 0: 0%, 0.25: 51%, 0.5: 80%, 0.75: 82%, 1: 77%, 1.25: 76%, 1.5: 73%, 1.75: 72%, 2: 67%, 2.25: 65%, 2.5: 63%, 2.75: 62%, 3: 57%, 3.25: 56%, 3.5: 55%, 3.75: 54%, 4: 49%, 4.25: 48%, 4.5: 47%, 4.75: 46%, 5: 41%

## Features (valid points)

| sigma_ou | points | noisy peak Hz, median [10–90 %] | aperiodic exponent | fit R² ≥ 0.9 | noisy gain E < 0.05 |
|---|---|---|---|---|---|
| 0.005 | 32,792 | 30.5 [16.0–72.0] | 0.85 [0.13–1.60] | 85.5 % | 0.0 % |
| 0.01 | 32,792 | 29.0 [15.5–69.5] | 0.93 [0.23–1.62] | 88.5 % | 0.1 % |
| 0.02 | 32,792 | 27.5 [14.5–62.0] | 1.05 [0.42–1.69] | 87.6 % | 0.4 % |

Aperiodic fit: specparam, fixed mode, 2–100 Hz. The proxy spectrum is flat below ~40 Hz and falls steeply above (synaptic kernels, 5 ms noise time constant), so a single exponent is a compromise across a knee: compare exponents within the atlas, not with EEG values. S3 should settle range and mode.

### Dominant frequency by tau_inh

Oscillations: noise-free limit-cycle frequency. Fixed points: resonance frequency of the focus from the eigenvalues. Median [10–90 %] over valid points; band shares of all valid points at that tau_inh with a frequency.

| tau_inh (ms) | oscillation Hz | fixed point (resonance) Hz | alpha (8–13 Hz) | beta (13–30 Hz) | gamma (30–80 Hz) | above 80 Hz |
|---|---|---|---|---|---|---|
| 2 | 168.5 [96.1–226.3] | 137.1 [31.8–264.8] | 0.8 % | 6.5 % | 18.5 % | 69.2 % |
| 2.75 | 134.6 [75.4–175.2] | 91.4 [24.4–204.6] | 1.2 % | 8.8 % | 24.6 % | 64.5 % |
| 3.75 | 101.9 [57.3–133.9] | 62.1 [21.0–143.5] | 0.9 % | 11.4 % | 32.6 % | 54.5 % |
| 5 | 78.0 [45.8–105.2] | 47.6 [17.7–106.5] | 1.1 % | 13.5 % | 46.8 % | 36.6 % |
| 6.5 | 62.1 [38.0–85.2] | 38.8 [14.8–85.1] | 2.1 % | 14.0 % | 66.4 % | 13.8 % |
| 8.5 | 49.5 [31.1–66.5] | 32.4 [11.5–68.0] | 2.8 % | 15.5 % | 72.0 % | 3.5 % |
| 11 | 40.0 [25.5–52.8] | 28.7 [10.4–58.2] | 2.3 % | 22.5 % | 65.8 % | 0.2 % |
| 14 | 32.8 [21.0–42.9] | 26.4 [10.5–51.2] | 3.6 % | 34.1 % | 51.4 % | 0.0 % |
| 18 | 26.8 [16.9–35.0] | 23.9 [8.9–44.6] | 5.0 % | 52.4 % | 29.2 % | 0.0 % |
| 23 | 21.9 [13.7–28.8] | 21.4 [8.8–39.0] | 8.6 % | 67.4 % | 8.9 % | 0.0 % |
| 30 | 17.6 [11.0–23.3] | 18.8 [7.8–34.1] | 15.6 % | 61.8 % | 4.5 % | 0.0 % |
| 40 | 13.7 [8.5–18.4] | 16.7 [6.7–28.9] | 27.0 % | 47.0 % | 1.6 % | 0.0 % |

### Is the noisy peak a resonance?

Fixed points, sigma_ou = 0.01, by quarter of the decay rate of the focus. The proxy peak follows the resonance only for weakly damped foci. The main reason is the noise level: at this sigma_ou the noise drives many nodes out of their linear range, and the spectrum no longer shows the resonance (with the settings of `spectral-v1`, 24 % of sharp resonances are found at sigma_ou 0.01 against 93 % at 0.002; see docs/spectral_v1.md). Where no resonance shows, the peak is mostly the broad bump at the knee of the proxy spectrum (about 25–35 Hz), not a rhythm. For fixed points, use the resonance from the eigenvalues, or rerun at low noise (SD of E at most 0.01), before trusting `peak_hz`.

| decay rate (1/s) | points | resonance Hz | noisy peak Hz | Spearman |
|---|---|---|---|---|
| 1–87 | 2,823 | 42.2 | 34.5 | 0.51 |
| 87–159 | 2,822 | 42.5 | 28.5 | -0.22 |
| 159–257 | 2,822 | 45.6 | 25.0 | -0.42 |
| 257–932 | 2,823 | 45.1 | 24.5 | -0.32 |

## Reference points

| point | regime | mean E | gain E | limit-cycle Hz | resonance Hz | noisy peak Hz | exponent |
|---|---|---|---|---|---|---|---|
| neurolib default (exc_ext 0) | silent | 0.011 | 0.045 | – | 12.5 | – | – |
| benchmark noise-driven (exc_ext 0.5) | fixed_point | 0.034 | 0.136 | – | 22.0 | 27.0 | 1.65 |
| benchmark oscillatory (exc_ext 1.0) | oscillation | 0.110 | 0.338 | 52.9 | – | 53.5 | 0.77 |

## Caveats

- Single node. In the 80-node network each node also receives K_gl × connectome × E, which shifts its effective input; check any working point in the network (S2).
- Regimes are judged at dt = 0.1 ms (Euler, as in neurolib). The grid is coarse: near a boundary use `ei_shared.atlas.classify` instead of `lookup`.
- Silence and saturation are defined by sigmoid gain (< 0.05 of its maximum), not by rate.
- LFP proxy and feature settings are provisional (S2/S3 own them); they are recorded in `valid_ranges.yaml` and in the Parquet provenance.

## Figures

Rows: tau_inh; columns: c_excinh; each panel c_inhexc against exc_ext.

![Regimes](figures/regimes.png)

![Dominant frequency against tau_inh](figures/peak_vs_tau_inh.png)

![Dominant frequency](figures/dominant_frequency.png)

![Aperiodic exponent](figures/aperiodic_exponent.png)
