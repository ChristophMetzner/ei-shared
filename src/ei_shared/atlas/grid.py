"""The parameter grid of the regime atlas and its presets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

#: Grid axes, in this order. All other parameters keep neurolib's WC defaults.
AXES = ("c_excinh", "c_inhexc", "tau_inh", "exc_ext")

#: Roughly log-spaced and containing neurolib's default 3.75 ms.
TAU_INH_FULL = [2.0, 2.75, 3.75, 5.0, 6.5, 8.5, 11.0, 14.0, 18.0, 23.0, 30.0, 40.0]


def _lin(lo: float, hi: float, n: int) -> list[float]:
    return [round(float(v), 6) for v in np.linspace(lo, hi, n)]


@dataclass
class Grid:
    preset: str
    axes: dict[str, list[float]]
    #: noise levels of the feature pass (the dynamics pass is noise-free)
    sigma_ou: list[float]
    seeds: int = 2
    dt_ms: float = 0.1
    #: dynamics pass: simulated time, of which the last ``dyn_window_s`` is analysed
    dyn_duration_s: float = 5.0
    dyn_window_s: float = 2.0
    #: feature pass: analysed time per seed, after a discarded transient
    feat_duration_s: float = 10.0
    feat_transient_s: float = 1.0
    base_seed: int = 20261215
    chunk_size: int = 400
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        text = json.dumps(self.as_dict(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    @property
    def n_points(self) -> int:
        return int(np.prod([len(v) for v in self.axes.values()]))

    def points(self) -> pd.DataFrame:
        """One row per grid point, with a stable integer ``point_id``."""
        rows = list(product(*(self.axes[a] for a in AXES)))
        df = pd.DataFrame(rows, columns=list(AXES))
        df.insert(0, "point_id", np.arange(len(df), dtype=np.int64))
        return df

    def seed(self, point_id: int, sigma_index: int, rep: int) -> int:
        """Noise seed of one feature run; independent of worker and chunk order."""
        seq = np.random.SeedSequence([self.base_seed, int(point_id), sigma_index, rep])
        return int(seq.generate_state(1)[0])


def full() -> Grid:
    """56,448 points; 25 min on a 10-core laptop (i5-1235U, 12 workers)."""
    return Grid(
        preset="full",
        axes={
            "c_excinh": _lin(5, 30, 16),
            "c_inhexc": _lin(4, 30, 14),
            "tau_inh": list(TAU_INH_FULL),
            "exc_ext": _lin(0, 5, 21),
        },
        sigma_ou=[0.005, 0.01, 0.02],
    )


def quick() -> Grid:
    """1,980 points on the same ranges; a few minutes. For trying things out."""
    return Grid(
        preset="quick",
        axes={
            "c_excinh": _lin(5, 30, 6),
            "c_inhexc": _lin(4, 30, 6),
            "tau_inh": [2.0, 3.75, 8.5, 18.0, 40.0],
            "exc_ext": _lin(0, 5, 11),
        },
        sigma_ou=[0.01],
    )


def smoke() -> Grid:
    """16 points with short runs; seconds. For tests only."""
    return Grid(
        preset="smoke",
        axes={
            "c_excinh": [15.0],
            "c_inhexc": [4.0, 12.0],
            "tau_inh": [3.75, 15.0],
            "exc_ext": [0.0, 0.5, 1.5, 4.0],
        },
        sigma_ou=[0.01],
        dyn_duration_s=2.0,
        dyn_window_s=1.0,
        feat_duration_s=3.0,
        feat_transient_s=0.5,
        chunk_size=5,
    )


PRESETS = {"full": full, "quick": quick, "smoke": smoke}
