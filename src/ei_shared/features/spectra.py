"""Spectral features of features-v0: power spectrum, band power, specparam, peaks.

Per signal (region or channel): the spectrum is the Welch estimate after removing the mean and
resampling to 200 Hz (4 s Hann windows, 50 % overlap), over 1-90 Hz. Contiguous epochs are
joined first; separate epochs (e.g. ``mne.Epochs``) are averaged spectrum by spectrum.
From it:
- ``abspow_<band>`` and ``relpow_<band>``: trapezoidal band power, absolute and relative to the
  power over 1-90 Hz;
- specparam (fixed aperiodic mode, 2-40 Hz, peak widths 1-8 Hz, at most 6 peaks, minimum height
  0.05): ``ap_offset``, ``ap_exponent``, ``fit_r2``, ``fit_error``, ``n_peaks``;
- ``peak_hz``, ``peak_power``, ``peak_bw_hz``: the strongest specparam peak (power above the
  aperiodic fit, log10 units);
- ``alpha_hz``, ``alpha_power``, ``alpha_bw_hz``: the strongest peak centred in 7-14 Hz.

Absent peaks and failed fits are NaN. These are the functions criteria-v1 scores with.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import welch

from .. import envelope_fc
from .recording import Recording
from .settings import ALPHA_SEARCH_HZ, FIT_RANGE_HZ, POWER_BANDS_HZ, SPECPARAM, SPECTRUM

NAN = float("nan")
FIT_KEYS = (
    "ap_offset", "ap_exponent", "fit_r2", "fit_error", "n_peaks",
    "peak_hz", "peak_power", "peak_bw_hz", "alpha_hz", "alpha_power", "alpha_bw_hz",
)  # fmt: skip
COLUMNS = (
    *FIT_KEYS,
    *(f"relpow_{b}" for b in POWER_BANDS_HZ),
    *(f"abspow_{b}" for b in POWER_BANDS_HZ),
)


def spectrum_of(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch spectrum (1-90 Hz) of signals x samples, or its mean over epochs (3-d input)."""
    x = np.asarray(x, dtype=float)
    fs_out = SPECTRUM["fs_hz"]
    if fs < fs_out:
        raise ValueError(f"sampling rate {fs:g} Hz is below the {fs_out:g} Hz the spectra use")
    nper = int(round(SPECTRUM["window_s"] * fs_out))
    y = envelope_fc.resample(x - x.mean(axis=-1, keepdims=True), fs, fs_out)
    if y.shape[-1] < nper:
        raise ValueError(f"epochs shorter than one Welch window ({SPECTRUM['window_s']:g} s)")
    f, p = welch(
        y, fs=fs_out, window=SPECTRUM["window"], nperseg=nper,
        noverlap=int(round(SPECTRUM["overlap"] * nper)), axis=-1,
    )  # fmt: skip
    if p.ndim == 3:
        p = p.mean(axis=0)
    lo, hi = SPECTRUM["range_hz"]
    sel = (f >= lo) & (f <= hi)
    return f[sel], p[..., sel]


def spectrum(rec: Recording) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and power (signals x frequencies) of a recording."""
    e = rec.epochs
    if rec.contiguous:
        return spectrum_of(np.concatenate(list(e), axis=-1), rec.fs)
    return spectrum_of(e, rec.fs)


def band_power(f: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """``abspow_<band>`` and ``relpow_<band>`` per row of ``p`` (trapezoidal rule)."""
    p = np.atleast_2d(p)
    lo, hi = SPECTRUM["range_hz"]
    sel = (f >= lo) & (f <= hi)
    total = np.trapezoid(p[:, sel], f[sel], axis=1)
    out = {}
    for b, (a, c) in POWER_BANDS_HZ.items():
        s = (f >= a) & (f <= c)
        out[f"abspow_{b}"] = np.trapezoid(p[:, s], f[s], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"relpow_{b}"] = out[f"abspow_{b}"] / total
    return out


def fit(f: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """specparam fit of one spectrum: aperiodic fit, its quality, strongest and alpha peak."""
    from specparam import SpectralModel

    out = dict.fromkeys(FIT_KEYS, NAN)
    out["n_peaks"] = 0
    in_fit = (f >= FIT_RANGE_HZ[0]) & (f <= FIT_RANGE_HZ[1])
    if not np.all(np.isfinite(p)) or np.any(p[in_fit] <= 0):
        return out
    model = SpectralModel(**SPECPARAM, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(f, p, list(FIT_RANGE_HZ))
            ap = np.asarray(model.get_params("aperiodic"), dtype=float).ravel()
            pk = np.atleast_2d(np.asarray(model.get_params("peak"), dtype=float))
            r2, err = float(model.get_metrics("gof")), float(model.get_metrics("error"))
        except Exception:  # noqa: BLE001 - a failed fit is recorded as NaN, not raised
            return out
    if ap.size != 2 or not np.all(np.isfinite(ap)):
        return out
    out.update(ap_offset=float(ap[0]), ap_exponent=float(ap[1]), fit_r2=r2, fit_error=err)
    pk = pk[np.all(np.isfinite(pk), axis=1)] if pk.size else np.empty((0, 3))
    out["n_peaks"] = len(pk)
    if len(pk):
        out["peak_hz"], out["peak_power"], out["peak_bw_hz"] = (
            float(v) for v in pk[np.argmax(pk[:, 1])]
        )
        a = pk[(pk[:, 0] >= ALPHA_SEARCH_HZ[0]) & (pk[:, 0] <= ALPHA_SEARCH_HZ[1])]
        if len(a):
            out["alpha_hz"], out["alpha_power"], out["alpha_bw_hz"] = (
                float(v) for v in a[np.argmax(a[:, 1])]
            )
    return out


def table_from_spectrum(f: np.ndarray, p: np.ndarray, names=None) -> pd.DataFrame:
    """Spectral features, one row per spectrum (row of ``p``)."""
    p = np.atleast_2d(np.asarray(p, dtype=float))
    df = pd.DataFrame([fit(f, row) for row in p], columns=list(FIT_KEYS))
    for k, v in band_power(f, p).items():
        df[k] = v
    df["n_peaks"] = df["n_peaks"].astype(int)
    df = df[list(COLUMNS)]
    if names is not None:
        df.insert(0, "signal", list(names))
    return df


def spectral_table(rec: Recording) -> pd.DataFrame:
    """Spectral features of a recording, one row per signal."""
    f, p = spectrum(rec)
    return table_from_spectrum(f, p, rec.names)
