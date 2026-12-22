"""Connectivity features of features-v0: AEC (raw and orthogonalised), wPLI and static FC.

M/EEG-like signals, per band (delta 1-4, theta 4-8, alpha 8-12, beta 13-30, low gamma 30-45 Hz):
the mean is removed, the signals are resampled to 100 Hz, band-passed (mne zero-phase FIR,
defaults) and Hilbert-transformed (:mod:`ei_shared.envelope_fc`). From the analytic signals z:
- ``aec_raw``: Pearson correlation of the envelopes |z|, low-passed at 0.2 Hz;
- ``aec_orth``: pairwise orthogonalised AEC (Hipp et al. 2012), mean of both directions;
- ``wpli``: weighted phase-lag index (Vinck et al. 2011) over time samples,
  |sum Im(z_i z_j*)| / sum |Im(z_i z_j*)|, insensitive to zero-lag mixing.

Contiguous epochs (one recording cut into pieces, as in S2) are joined first. Separate epochs
(``mne.Epochs``) are analysed one by one: the AEC matrices are averaged and the wPLI sums are
pooled over epochs. The envelope low-pass needs long data: under about 20 s per epoch the AEC
is unreliable, and a warning says so.

BOLD-like signals: ``static_fc`` (Pearson correlation of the time series).

Every matrix has a zero diagonal. :func:`summarise` reduces one to its mean over pairs, each
node's strength (mean over its pairs) and, given network labels, the mean within each network
and between each pair of networks.
"""

from __future__ import annotations

import warnings
from itertools import combinations_with_replacement

import numpy as np

from .. import envelope_fc
from .recording import Recording
from .settings import CONNECTIVITY_BANDS_HZ, CONNECTIVITY_FS_HZ, CONNECTIVITY_METRICS

MIN_AEC_EPOCH_S = 20.0


def analytic_bands(x: np.ndarray, fs: float, bands=None) -> dict[str, np.ndarray]:
    """Band-passed analytic signals at 100 Hz, per band (signals x samples)."""
    x = np.asarray(x, dtype=float)
    y = envelope_fc.resample(x - x.mean(axis=-1, keepdims=True), fs, CONNECTIVITY_FS_HZ)
    return {
        b: envelope_fc.analytic(y, CONNECTIVITY_FS_HZ, band)
        for b, band in (bands or CONNECTIVITY_BANDS_HZ).items()
    }


def _wpli_sums(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(z)
    num, den = np.zeros((n, n)), np.zeros((n, n))
    for j in range(n):
        im = np.imag(z * np.conj(z[j]))
        num[:, j] = im.sum(axis=1)
        den[:, j] = np.abs(im).sum(axis=1)
    return num, den


def _wpli(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.abs(num) / den
    w = np.nan_to_num(w)
    np.fill_diagonal(w, 0.0)
    return w


def wpli(z: np.ndarray) -> np.ndarray:
    """wPLI matrix from analytic signals (signals x samples)."""
    return _wpli(*_wpli_sums(z))


def band_connectivity(
    x: np.ndarray, fs: float, contiguous: bool = True, bands=None, metrics=CONNECTIVITY_METRICS
) -> dict[str, dict[str, np.ndarray]]:
    """``{metric: {band: matrix}}`` for signals x samples or epochs x signals x samples."""
    bad = set(metrics) - set(CONNECTIVITY_METRICS)
    if bad:
        raise ValueError(f"unknown metrics {sorted(bad)}; use {CONNECTIVITY_METRICS}")
    x = np.asarray(x, dtype=float)
    ep = x[None] if x.ndim == 2 else x
    if contiguous and len(ep) > 1:
        ep = np.concatenate(list(ep), axis=-1)[None]
    if ep.shape[-1] / fs < MIN_AEC_EPOCH_S and any(m.startswith("aec") for m in metrics):
        warnings.warn(
            f"AEC from epochs of {ep.shape[-1] / fs:g} s: the 0.2 Hz envelope low-pass needs "
            f"about {MIN_AEC_EPOCH_S:g} s or more",
            stacklevel=2,
        )
    bands = bands or CONNECTIVITY_BANDS_HZ
    out = {m: {} for m in metrics}
    acc: dict = {}
    for e in ep:
        for b, z in analytic_bands(e, fs, bands).items():
            if "aec_orth" in metrics:
                acc.setdefault(("aec_orth", b), []).append(
                    envelope_fc.aec(z, CONNECTIVITY_FS_HZ, orth=True)
                )
            if "aec_raw" in metrics:
                acc.setdefault(("aec_raw", b), []).append(
                    envelope_fc.aec(z, CONNECTIVITY_FS_HZ, orth=False)
                )
            if "wpli" in metrics:
                num, den = _wpli_sums(z)
                s = acc.setdefault(("wpli", b), [0.0, 0.0])
                s[0], s[1] = s[0] + num, s[1] + den
    for (m, b), v in acc.items():
        out[m][b] = _wpli(*v) if m == "wpli" else np.mean(v, axis=0)
    return out


def connectivity(rec: Recording, bands=None, metrics=CONNECTIVITY_METRICS):
    """:func:`band_connectivity` of a recording."""
    return band_connectivity(rec.data, rec.fs, rec.contiguous, bands, metrics)


def static_fc(x: np.ndarray) -> np.ndarray:
    """Pearson correlation of signals x samples (e.g. BOLD), zero diagonal."""
    c = np.corrcoef(np.asarray(x, dtype=float))
    c = np.nan_to_num(c)
    np.fill_diagonal(c, 0.0)
    return c


def upper(c: np.ndarray) -> np.ndarray:
    """Upper triangle (above the diagonal), row by row."""
    return np.asarray(c)[np.triu_indices(len(c), 1)]


def summarise(c: np.ndarray, networks=None) -> tuple[dict[str, float], np.ndarray]:
    """Summary of a connectivity matrix and each node's strength.

    Returns ``({"mean": ..., "within": ..., "between": ..., "<a>__<b>": ...}, strength)``:
    the mean over all pairs; with ``networks`` (one label per node) also the mean over pairs
    within any network, between networks, and for each pair of networks a, b (a == b: within a).
    """
    c = np.asarray(c, dtype=float)
    n = len(c)
    off = ~np.eye(n, dtype=bool)
    strength = np.where(off, c, 0.0).sum(axis=1) / (n - 1)
    out = {"mean": float(upper(c).mean())}
    if networks is None:
        return out, strength
    lab = np.asarray(networks)
    same = lab[:, None] == lab[None, :]
    iu = np.triu(np.ones((n, n), dtype=bool), 1)
    out["within"] = float(c[iu & same].mean()) if (iu & same).any() else float("nan")
    out["between"] = float(c[iu & ~same].mean()) if (iu & ~same).any() else float("nan")
    for a, b in combinations_with_replacement(sorted(set(lab.tolist())), 2):
        sel = (lab[:, None] == a) & (lab[None, :] == b)
        sel = (sel | sel.T) & iu
        out[f"{a}__{b}"] = float(c[sel].mean()) if sel.any() else float("nan")
    return out, strength
