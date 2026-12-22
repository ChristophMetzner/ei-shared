"""Structural connectomes of the 80-region 'hcp' dataset that ships with neurolib (public data).

A connectome is a pair (weights, lengths): coupling weights with a zero diagonal and fibre
lengths in mm, in the scale of neurolib's average connectome (``Dataset("hcp").Cmat``/``Dmat``).

- :func:`average`: the group-average connectome every model uses by default.
- :func:`hcp_individual`: one of the :data:`N_HCP` individual connectomes the dataset also ships
  (the average is their mean), scaled to the average's mean weight and mean length, so that they
  differ from it in pattern only. Individual ``i`` is the i-th by HCP subject ID
  (:func:`hcp_ids`); neurolib lists them in file-system order, which differs between platforms.
- :func:`jitter`: log-normal jitter of every weight and length (as on control_v0).
- :func:`label` names a connectome in records: "average" or "hcp-<i>".
"""

from __future__ import annotations

from functools import cache

import numpy as np

N_HCP = 7
Connectome = tuple[np.ndarray, np.ndarray]


@cache
def _dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    from neurolib.utils.loadData import Dataset

    ds = Dataset("hcp")
    ids = list(ds.data["subjects"])  # the order of Cmats and Dmats (glob order)
    order = sorted(range(len(ids)), key=lambda k: ids[k])
    return (
        np.asarray(ds.Cmat, dtype=float),
        np.asarray(ds.Dmat, dtype=float),
        np.asarray(ds.Cmats, dtype=float)[order],
        np.asarray(ds.Dmats, dtype=float)[order],
        tuple(ids[k] for k in order),
    )


def hcp_ids() -> tuple[str, ...]:
    """HCP subject IDs of the individual connectomes, in the order of ``hcp_individual``."""
    return _dataset()[4]


def average() -> Connectome:
    """neurolib's group-average connectome (weights, lengths in mm)."""
    c, d, *_ = _dataset()
    return c.copy(), d.copy()


def hcp_individual(i: int) -> Connectome:
    """Individual connectome ``i`` (0 to N_HCP - 1), scaled to the average's mean weight, length."""
    if not 0 <= i < N_HCP:
        raise ValueError(f"individual connectome {i} does not exist; use 0 to {N_HCP - 1}")
    c0, d0, cs, ds, _ = _dataset()
    off = ~np.eye(len(c0), dtype=bool)
    c, d = cs[i].copy(), ds[i].copy()
    return c * (c0[off].mean() / c[off].mean()), d * (d0[off].mean() / d[off].mean())


def get(individual: int | None) -> Connectome:
    """The average connectome (None) or individual ``individual``."""
    return average() if individual is None else hcp_individual(individual)


def label(individual: int | None) -> str:
    return "average" if individual is None else f"hcp-{individual}"


def jitter_matrix(m: np.ndarray, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Log-normal jitter of every entry, m * exp(sd * z); symmetric matrices stay symmetric."""
    z = rng.standard_normal(m.shape)
    if np.allclose(m, m.T):
        z = (z + z.T) / np.sqrt(2)
    return m * np.exp(sd * z) if sd > 0 else m.copy()


def jitter(
    conn: Connectome, weight_sd: float, length_sd: float, rng: np.random.Generator
) -> Connectome:
    """Jitter weights, then lengths, from ``rng`` (the same draws as control_v0's jitter)."""
    c, d = conn
    return jitter_matrix(c, weight_sd, rng), jitter_matrix(d, length_sd, rng)
