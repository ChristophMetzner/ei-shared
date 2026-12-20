"""Band-limited amplitude-envelope correlation (AEC), as in the MEG reference features.

Follows the methods note of the empirical MEG features used by criteria-v1 (section 4), so that
model and data are scored with the same definition:

1. resample to 100 Hz (anti-aliased polyphase);
2. per band, band-pass with mne's zero-phase FIR filter (mne defaults, as neurolib's
   ``Signal.filter``) and take the Hilbert analytic signal z, without edge trimming;
3. raw AEC: Pearson correlation of the envelopes |z| after a 0.2 Hz low-pass (mne FIR);
4. orthogonalised AEC (pairwise, Hipp et al. 2012): for regions i, j the envelope
   |Im(z_i conj(z_j) / |z_j|)| (signal i with its zero-lag component along j removed), low-passed
   at 0.2 Hz, correlated with the low-passed envelope of j; the matrix is the mean of both
   directions; diagonals are 0.

The interpretation "envelope of Im(...)" = its absolute value is ours; checking it against the
reference code (``orth_fc``) once is pending.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import hilbert, resample_poly

FS_HZ = 100.0
BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
}
ENVELOPE_LOWPASS_HZ = 0.2


def resample(x: np.ndarray, fs_in: float, fs_out: float = FS_HZ) -> np.ndarray:
    """Anti-aliased polyphase resampling along the last axis."""
    r = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(np.asarray(x, dtype=float), r.numerator, r.denominator, axis=-1)


def _filter(x: np.ndarray, fs: float, lo: float | None, hi: float | None) -> np.ndarray:
    from mne.filter import filter_data

    return filter_data(np.asarray(x, dtype=np.float64), fs, lo, hi, verbose=False)


def analytic(x: np.ndarray, fs: float, band_hz: tuple[float, float]) -> np.ndarray:
    """Band-passed analytic signal (regions x time)."""
    return hilbert(_filter(x, fs, *band_hz), axis=-1)


def _zscore(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    sd = np.sqrt((x**2).mean(axis=-1, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        return x / sd


def aec(z: np.ndarray, fs: float = FS_HZ, orth: bool = True) -> np.ndarray:
    """AEC matrix (regions x regions) from analytic signals ``z`` (regions x time)."""
    env = _filter(np.abs(z), fs, None, ENVELOPE_LOWPASS_HZ)
    ez = _zscore(env)
    n, t = z.shape
    if not orth:
        c = ez @ ez.T / t
    else:
        c = np.zeros((n, n))
        mag = np.abs(z)
        for j in range(n):
            with np.errstate(invalid="ignore", divide="ignore"):
                o = np.imag(z * np.conj(z[j]) / mag[j])  # every i orthogonalised to j
            o[j] = 0.0
            oz = _zscore(_filter(np.abs(o), fs, None, ENVELOPE_LOWPASS_HZ))
            c[:, j] = oz @ ez[j] / t
        c = (c + c.T) / 2
    c[np.eye(n, dtype=bool)] = 0.0
    return np.nan_to_num(c)


def band_aec(
    x: np.ndarray, fs_in: float, bands: dict[str, tuple[float, float]] | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Raw and orthogonalised AEC per band: ``{band: {"orth": C, "raw": C}}``.

    ``x`` is regions x time at ``fs_in``; each channel's mean is removed and it is resampled to
    100 Hz first. Removing the mean matters for model signals: resample_poly pads with zeros, so
    a large offset (the current proxy's mean is ~100x its SD) becomes a step at both ends that is
    the same in every channel and, after band-pass ringing, dominates the envelope correlations.
    For near zero-mean data such as MEG source signals it changes nothing.
    """
    x = np.asarray(x, dtype=float)
    y = resample(x - x.mean(axis=-1, keepdims=True), fs_in, FS_HZ)
    out = {}
    for b, band in (bands or BANDS_HZ).items():
        z = analytic(y, FS_HZ, band)
        out[b] = {"orth": aec(z, FS_HZ, orth=True), "raw": aec(z, FS_HZ, orth=False)}
    return out
