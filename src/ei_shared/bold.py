"""BOLD from a neural drive: neurolib's balloon model in its linear regime.

The drive (regions x samples at ``fs`` Hz) is centred per region and scaled to SD 0.1 over all
regions, small enough for the balloon model to respond linearly; BOLD is then sampled at the
HCP repetition time. Used by both control models (``ei_shared.sl``: amplitude ``|z|``;
``ei_shared.aln_network``: the 1-45 Hz envelope of the synaptic-current MEG proxy).
"""

from __future__ import annotations

import numpy as np

TR_S = 0.72
FS = 1000.0
DRIVE_SD = 0.1


def from_drive(
    x: np.ndarray, fs: float = FS, tr_s: float = TR_S, discard_s: float = 20.0
) -> np.ndarray:
    """BOLD (regions x volumes) from a drive sampled at ``fs``; the first ``discard_s`` dropped."""
    from neurolib.models.bold.timeIntegration import simulateBOLD

    x = np.asarray(x, dtype=float)
    zin = DRIVE_SD * (x - x.mean(axis=1, keepdims=True)) / (x.std() + 1e-12)
    n = len(x)
    one = np.ones(n)
    b, *_ = simulateBOLD(
        zin, 1.0 / fs, 1e4 * one, X=np.zeros(n), F=one.copy(), Q=one.copy(), V=one.copy()
    )
    step = int(round(tr_s * fs))
    return b[:, int(discard_s * fs) :: step]


def band_envelope(x: np.ndarray, band: tuple[float, float], fs: float = FS) -> np.ndarray:
    """Hilbert amplitude of each region's signal band-passed to ``band`` (float32).

    4th-order Butterworth, zero phase; each region's mean is removed first.
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    env = np.empty(np.shape(x), dtype=np.float32)
    for j in range(len(x)):
        r = np.asarray(x[j], dtype=float)
        env[j] = np.abs(hilbert(sosfiltfilt(sos, r - r.mean())))
    return env
