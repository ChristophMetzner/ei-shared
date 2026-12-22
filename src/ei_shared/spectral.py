"""Spectral features with fixed settings spectral-v1 (D1 and results before features-v0).

The shared feature set of the projects is features-v0 (:mod:`ei_shared.features`, prep item S3,
2026-12-22). spectral-v1, :data:`SETTINGS`, named by :data:`SPECTRAL_VERSION`:

- Welch power spectrum: 2 s Hann windows, 50 % overlap;
- relative band power (theta, alpha, beta, gamma) of the power in 1–100 Hz;
- aperiodic fit: specparam, fixed mode (offset and exponent), 2–100 Hz;
- peak: the specparam peak with the largest power above the aperiodic fit.

How the settings were chosen is in ``docs/spectral_v1.md``. In short: on
simulated Wilson–Cowan spectra with known resonance frequencies, this peak was
right (within 10 % or 1 Hz) for 97 % of limit cycles and 93 % of sharp
resonances, and the fixed-mode exponent was the most reliable across seeds and
the most sensitive to c_inhexc. Two caveats travel with every result:

- the exponent is a broadband slope across the knee of the proxy spectrum, not
  the exponent of a power law; compare it within the model only;
- the LFP proxy has a bump even where the node has no resonance, so a reported
  peak is not proof of a rhythm (``peak_power`` below ~1 is ambiguous).

Everything works on the last axis, so a (nodes, samples) array gives one row
per node.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import welch

SPECTRAL_VERSION = "spectral-v1"

WELCH = {"window": "hann", "window_s": 2.0, "overlap": 0.5}
TOTAL_RANGE_HZ = (1.0, 100.0)
BANDS_HZ = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 80.0)}
FIT_RANGE_HZ = (2.0, 100.0)
SPECPARAM = {
    "aperiodic_mode": "fixed",
    "peak_width_limits": (1.0, 20.0),
    "max_n_peaks": 6,
    "min_peak_height": 0.1,
}

SETTINGS: dict[str, Any] = {
    "version": SPECTRAL_VERSION,
    "welch": dict(WELCH),
    "total_range_hz": list(TOTAL_RANGE_HZ),
    "bands_hz": {k: list(v) for k, v in BANDS_HZ.items()},
    "fit_range_hz": list(FIT_RANGE_HZ),
    "specparam": {k: (list(v) if isinstance(v, tuple) else v) for k, v in SPECPARAM.items()},
    "peak": "largest specparam peak by power above the aperiodic fit",
}

FEATURES = (
    "ap_offset",
    "ap_exponent",
    "fit_r2",
    "fit_error",
    "peak_hz",
    "peak_power",
    "peak_bw_hz",
    "n_peaks",
    *(f"relpow_{b}" for b in BANDS_HZ),
)

NAN = float("nan")


def psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectrum along the last axis with the fixed settings."""
    x = np.asarray(x, dtype=float)
    nperseg = int(round(WELCH["window_s"] * fs))
    if x.shape[-1] < nperseg:
        raise ValueError(f"signal shorter than one Welch window ({WELCH['window_s']} s)")
    return welch(
        x,
        fs=fs,
        window=WELCH["window"],
        nperseg=nperseg,
        noverlap=int(round(WELCH["overlap"] * nperseg)),
        axis=-1,
    )


def band_powers(f: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Power in each band relative to the power in :data:`TOTAL_RANGE_HZ`."""
    total_sel = (f >= TOTAL_RANGE_HZ[0]) & (f <= TOTAL_RANGE_HZ[1])
    total = p[..., total_sel].sum(axis=-1)
    out = {}
    for name, (lo, hi) in BANDS_HZ.items():
        sel = (f >= lo) & (f < hi)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"relpow_{name}"] = p[..., sel].sum(axis=-1) / total
    return out


def fit_spectrum(f: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Aperiodic fit and largest peak of one spectrum; NaN where the fit fails."""
    from specparam import SpectralModel

    out: dict[str, float] = dict.fromkeys(FEATURES[:7], NAN)
    out["n_peaks"] = 0
    if not np.all(np.isfinite(p)) or np.any(
        p[(f >= FIT_RANGE_HZ[0]) & (f <= FIT_RANGE_HZ[1])] <= 0
    ):
        return out
    model = SpectralModel(**SPECPARAM, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(f, p, list(FIT_RANGE_HZ))
            ap = np.asarray(model.get_params("aperiodic"), dtype=float).ravel()
            peaks = np.atleast_2d(np.asarray(model.get_params("peak"), dtype=float))
            r2, err = float(model.get_metrics("gof")), float(model.get_metrics("error"))
        except Exception:  # noqa: BLE001 - a failed fit is recorded as NaN, not raised
            return out
    if ap.size != 2 or not np.all(np.isfinite(ap)):
        return out
    out["ap_offset"], out["ap_exponent"] = float(ap[0]), float(ap[1])
    out["fit_r2"], out["fit_error"] = r2, err
    peaks = peaks[np.all(np.isfinite(peaks), axis=1)] if peaks.size else peaks
    if peaks.size:
        k = int(np.argmax(peaks[:, 1]))
        out["peak_hz"], out["peak_power"], out["peak_bw_hz"] = (float(v) for v in peaks[k])
        out["n_peaks"] = len(peaks)
    return out


def features_from_psd(f: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Spectral features for each spectrum in ``p`` (last axis is frequency)."""
    p2 = np.atleast_2d(np.asarray(p, dtype=float))
    rows = [fit_spectrum(f, row) for row in p2.reshape(-1, p2.shape[-1])]
    df = pd.DataFrame(rows, columns=list(FEATURES[:8]))
    for name, v in band_powers(f, p2.reshape(-1, p2.shape[-1])).items():
        df[name] = v
    df["n_peaks"] = df["n_peaks"].astype(int)
    return df[list(FEATURES)]


def spectral_features(x: np.ndarray, fs: float) -> pd.DataFrame:
    """Spectral features of a signal, one row per channel/node (last axis is time).

    For several seeds or epochs of the same condition, average their spectra
    (:func:`psd`) and call :func:`features_from_psd` instead: one fit of the
    mean spectrum is steadier than the mean of single-seed fits.
    """
    f, p = psd(x, fs)
    return features_from_psd(f, p)
