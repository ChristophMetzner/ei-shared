"""features-v0: the fixed settings of the shared feature set (prep item S3).

The settings follow the methods note of the empirical MEG features (kept with the data) and are
the ones criteria-v1 scores with, so simulated and empirical recordings get identical features
(decision 2026-12-22). ``ei_shared.spectral`` (spectral-v1) stays for D1 and older results.
"""

from __future__ import annotations

from typing import Any

FEATURES_VERSION = "features-v0"

# spectra: resample to 200 Hz, Welch with 4 s Hann windows and 50 % overlap, keep 1-90 Hz
SPECTRUM = {
    "fs_hz": 200.0,
    "window": "hann",
    "window_s": 4.0,
    "overlap": 0.5,
    "range_hz": (1.0, 90.0),
}
# band power: trapezoidal; relative = band / power over SPECTRUM["range_hz"]. The total includes
# 45-55 Hz (line noise in data), as in the methods note.
POWER_BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
    "high_gamma": (55.0, 90.0),
}
SPECPARAM = {
    "aperiodic_mode": "fixed",
    "peak_width_limits": (1.0, 8.0),
    "max_n_peaks": 6,
    "min_peak_height": 0.05,
}
FIT_RANGE_HZ = (2.0, 40.0)
ALPHA_SEARCH_HZ = (7.0, 14.0)  # alpha peak: the strongest specparam peak centred here

# connectivity: resample to 100 Hz, band-pass (mne zero-phase FIR, defaults), Hilbert;
# AEC raw and orthogonalised (envelopes low-passed at 0.2 Hz); wPLI from the same analytic signals
CONNECTIVITY_FS_HZ = 100.0
CONNECTIVITY_BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),  # 8-12 Hz here, 8-13 Hz for power: as in the methods note
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
}
ENVELOPE_LOWPASS_HZ = 0.2
CONNECTIVITY_METRICS = ("aec_orth", "aec_raw", "wpli")


def settings_record() -> dict[str, Any]:
    """All settings as one JSON-friendly record (stored with every feature table)."""

    def lists(d):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    return {
        "version": FEATURES_VERSION,
        "spectrum": lists(SPECTRUM),
        "power_bands_hz": lists(POWER_BANDS_HZ),
        "specparam": lists(SPECPARAM),
        "fit_range_hz": list(FIT_RANGE_HZ),
        "alpha_search_hz": list(ALPHA_SEARCH_HZ),
        "connectivity_fs_hz": CONNECTIVITY_FS_HZ,
        "connectivity_bands_hz": lists(CONNECTIVITY_BANDS_HZ),
        "envelope_lowpass_hz": ENVELOPE_LOWPASS_HZ,
        "connectivity_metrics": list(CONNECTIVITY_METRICS),
    }
