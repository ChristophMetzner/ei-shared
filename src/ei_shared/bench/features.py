"""Provisional features for the accuracy check.

These are stand-ins until the shared feature module (S3) exists. They are
computed from the excitatory rate, not from the LFP proxy that S2/S3 define, so
they say how much a feature *moves* with dt or run length, not what it means.
Any function with the same signature can be used instead, see
:func:`resolve_feature_fn`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import numpy as np
from scipy.signal import welch

FeatureFn = Callable[[np.ndarray, float], dict[str, float]]

BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 80.0)}
FMIN, FMAX = 1.0, 100.0
WELCH_WINDOW_S = 2.0


def provisional_features(x: np.ndarray, fs: float) -> dict[str, float]:
    """Global summaries of a (nodes, samples) signal.

    Per node: peak frequency and relative band power (1–100 Hz, Welch, 2 s
    windows), summarised by the median across nodes. Static FC: mean and SD of
    the Pearson correlations between nodes.
    """
    nperseg = min(x.shape[1], int(WELCH_WINDOW_S * fs))
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    keep = (f >= FMIN) & (f <= FMAX)
    f, p = f[keep], p[:, keep]
    total = p.sum(axis=1)
    out = {"peak_freq_hz": float(np.median(f[np.argmax(p, axis=1)]))}
    for name, (lo, hi) in BANDS.items():
        band = (f >= lo) & (f < hi)
        out[f"relpow_{name}"] = float(np.median(p[:, band].sum(axis=1) / total))
    corr = np.corrcoef(x)
    upper = corr[np.triu_indices_from(corr, k=1)]
    out["fc_mean"] = float(np.nanmean(upper))
    out["fc_sd"] = float(np.nanstd(upper))
    return out


def resolve_feature_fn(path: str) -> FeatureFn:
    """Load a feature function from 'package.module:function'."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)
