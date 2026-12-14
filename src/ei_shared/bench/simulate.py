"""Wilson–Cowan simulations on neurolib's 80-region connectome, as used by the harness."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

#: Sampling rate (Hz) that all signals are reduced to before computing features.
FEATURE_FS = 1000.0


@lru_cache(maxsize=1)
def connectome() -> tuple[np.ndarray, np.ndarray]:
    """Structural connectivity and fibre lengths of neurolib's 'hcp' dataset (80 regions)."""
    from neurolib.utils.loadData import Dataset

    ds = Dataset("hcp")
    return ds.Cmat, ds.Dmat


@dataclass
class SimResult:
    exc: np.ndarray | None  # (nodes, samples) at ``fs``, transient removed
    fs: float
    wall_s: float  # wall-clock time of model.run() only
    bold: np.ndarray | None


def simulate(
    params: dict[str, Any],
    duration_s: float,
    dt_ms: float = 0.1,
    seed: int | None = 0,
    bold: bool = False,
    transient_s: float = 0.0,
    keep_signal: bool = True,
) -> SimResult:
    """Run one simulation and time ``model.run()``.

    ``duration_s`` is the simulated time after the transient. The excitatory
    activity is subsampled to :data:`FEATURE_FS` so that features from runs with
    different ``dt_ms`` are computed on the same grid.
    """
    from neurolib.models.wc import WCModel

    cmat, dmat = connectome()
    model = WCModel(Cmat=cmat, Dmat=dmat)
    model.params.update(params)
    model.params.update(dt=float(dt_ms), duration=(duration_s + transient_s) * 1000.0, seed=seed)

    start = time.perf_counter()
    model.run(bold=bold)
    wall = time.perf_counter() - start

    exc = None
    fs = 1000.0 / dt_ms
    if keep_signal:
        step = max(1, round(1000.0 / (FEATURE_FS * dt_ms)))
        n_transient = round(transient_s * 1000.0 / dt_ms)
        exc = np.asarray(model.exc[:, n_transient::step], dtype=np.float64)
        fs = 1000.0 / (dt_ms * step)
    bold_signal = None
    if bold and keep_signal and "BOLD" in model.outputs:
        bold_signal = np.asarray(model.outputs["BOLD"]["BOLD"])
    return SimResult(exc=exc, fs=fs, wall_s=wall, bold=bold_signal)


def warm_up() -> float:
    """Compile neurolib's numba kernels in this process; returns the time it took."""
    start = time.perf_counter()
    simulate({}, duration_s=0.2, dt_ms=0.1, keep_signal=False)
    return time.perf_counter() - start
