# Spectral settings v1 (`ei_shared.spectral`)

Step 0 of the control working point and the first spectral part of prep item S3. The working
point is calibrated on peak frequency and aperiodic exponent, so their definitions had to be fixed
first. Since 2026-12-22 the shared feature set of the projects is `features-v0`
([features_v0.md](features_v0.md)), with the settings of the empirical MEG features; spectral-v1
stays for D1 and the results computed with it.

## Settings

| item | setting |
|---|---|
| power spectrum | Welch, 2 s Hann windows, 50 % overlap (0.5 Hz resolution) |
| relative band power | theta 4–8, alpha 8–13, beta 13–30, gamma 30–80 Hz, each over the power in 1–100 Hz |
| aperiodic fit | specparam, fixed mode (offset, exponent), 2–100 Hz; peak width 1–20 Hz, at most 6 peaks, minimum height 0.1 |
| peak | the specparam peak with the largest power above the aperiodic fit: `peak_hz`, `peak_power`, `peak_bw_hz` |
| seeds/epochs | average spectra first, then fit once (`features_from_psd`) |

The settings are named `spectral-v1` (`ei_shared.spectral.SPECTRAL_VERSION`); record the name with
every feature table.

## How they were chosen

Five candidates: specparam in fixed or knee mode, fitted over 2–100, 2–45 or 30–45 Hz (30–45 Hz as
in Gao et al. 2017, below the 50 Hz line). Test spectra: 720 valid single-node points from the D1
atlas (30 per regime and tau_inh level), LFP proxy, 3 seeds × 10 s, at sigma_ou 0.002 and 0.01.
The known frequency is the noise-free limit-cycle frequency for oscillations and the eigenvalue
resonance for fixed points (sharpness Q = π f / decay rate). Scripts: [`studies/spectral_v1`](../studies/spectral_v1/README.md).

### Peak frequency: share within max(1 Hz, 10 %) of the known frequency

| fit | limit cycle | sharp resonance (Q > 4) | broad resonance (Q 1–4) |
|---|---|---|---|
| **fixed 2–100 Hz** | **0.96** (n = 284) | **0.93** (29) | **0.61** (56) |
| fixed 2–45 Hz | 0.99 (183) | 0.79 (14) | 0.54 (35) |
| fixed 30–45 Hz | 1.00 (43) | 0.89 (9) | 0.82 (11) |
| knee 2–100 Hz | 0.93 (284) | 0.83 (29) | 0.54 (56) |
| knee 2–45 Hz | 0.99 (183) | 0.79 (14) | 0.63 (35) |

sigma_ou 0.002; n counts points whose known frequency lies inside the fit range. 30–45 Hz scores
well only because it can see few rhythms. Below 2 Hz from the range edge and above 100 Hz no
setting can find a peak (5.4 % of valid D1 points oscillate faster than 100 Hz).

### Aperiodic fit

| fit | R² median | R² < 0.9 | exponent median [10–90 %] | seed ICC | c_inhexc × 0.8: change / seed SD |
|---|---|---|---|---|---|
| **fixed 2–100 Hz** | 0.963 | 15 % | 0.89 [0.16, 1.60] | **0.98** | **2.45** |
| fixed 2–45 Hz | 0.932 | 25 % | 0.47 [−0.44, 0.80] | 0.91 | 0.62 |
| fixed 30–45 Hz | 0.893 | 53 % | 1.99 [−2.06, 5.11] | 0.90 | 0.50 |
| knee 2–100 Hz | 0.976 | 14 % | 2.89 [0.00, 7.57] | 0.89 | 1.23 |
| knee 2–45 Hz | 0.960 | 16 % | 1.96 [−0.29, 4.06] | 0.78 | 0.34 |

sigma_ou 0.002; the 0.01 set gives the same ranking. Seed ICC: share of exponent variance between
points rather than between seeds. The last column is the median size of the exponent change when
c_inhexc drops by 20 %, in units of the seed-to-seed SD.

On synthetic signals with a known exponent, fixed mode recovers a pure power law (bias < 0.1) but
underestimates the exponent by 0.6–1.4 when the spectrum has a knee at 10–30 Hz; knee mode 2–100 Hz
recovers it within about 0.2. The proxy spectrum has such a knee (flat below about 30 Hz, from the 5 ms
noise time constant and the synaptic kernels), and in knee mode its exponent comes out at 3–8:
the steep tail of the filter chain, not a property of the network.

**Choice:** fixed mode 2–100 Hz. It is the most reliable across seeds and the most sensitive to the
E/I parameters, and its peak is the most accurate. What its exponent means: a broadband slope
across the knee of the proxy spectrum. Compare it within the model, never with EEG exponents.

## Caveats that travel with every result

1. **Noise level decides whether the peak is a resonance.** At sigma_ou 0.01 the same method finds
   only 24 % of sharp resonances (93 % at 0.002): the noise drives the node out of its linear range
   and the spectrum no longer shows the resonance. For resonances below 22 Hz (slow inhibition),
   accuracy is 57 % when the SD of E is at most 0.005 and 0–16 % when it exceeds 0.02. The
   working point therefore needs a fluctuation criterion (SD of E), not just a regime.
2. **A peak is not proof of a rhythm.** The proxy shows a bump even where the node has no
   resonance (peak power median 0.67, 90 % below 0.9). Peaks with `peak_power` below about 1 are
   ambiguous.
3. **Broad resonances (Q < 4) are found in about 60 % of cases** by every method: their spectral
   maximum is not at the eigenfrequency.
4. **The direction of the exponent change depends on the point.** Lowering c_inhexc makes the
   exponent steeper at 74 % of points and flatter at 26 %; lowering c_excinh splits 57/43. Predicted
   directions (B4) hold for a working point, not for the model in general.
5. **The D1 atlas (v0.2.0) used provisional settings and noise levels 0.005–0.02.** Its fixed-point
   peaks are affected mainly by caveat 1. Its summary first blamed the aperiodic fit; it now names
   the noise level.

## Empirical EEG/MEG

The same functions apply to recorded data. For EEG with 50 Hz line noise and muscle activity the
fit range would have to end below 45 Hz, which changes the exponent (see the table). This is left
to S3/B4: compare directions of change within each data type, not values across them.
