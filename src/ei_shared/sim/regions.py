"""Regions of neurolib's 80-node connectome: names, MNI centroids, lobe and Yeo-7 network.

The table ``regions.csv`` ships with the package; ``studies/s2_regions/derive_regions.py`` made
it from the public AAL2 and Yeo et al. (2011) atlases. Node order is neurolib's (AAL2 cortex).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from importlib import resources

import numpy as np
import pandas as pd

from ..control import working_point

NETWORKS = (
    "visual",
    "somatomotor",
    "dorsal_attention",
    "salience_ventral_attention",
    "limbic",
    "frontoparietal",
    "default",
)
LOBES = ("frontal", "temporal", "parietal", "occipital", "cingulate", "insula")
#: Sensory-to-association order of the Yeo-7 networks (Margulies et al. 2016 principal gradient),
#: a data-free stand-in for a T1w/T2w-type hierarchy: 1 = sensory, 0 = transmodal.
HIERARCHY = {
    "visual": 1.0,
    "somatomotor": 0.8,
    "dorsal_attention": 0.6,
    "salience_ventral_attention": 0.5,
    "limbic": 0.3,
    "frontoparietal": 0.2,
    "default": 0.0,
}
GRADIENTS = ("pa", "hier")

#: A node selector: "all", "hubs", "network:<name>", "lobe:<name>", or a list of indices/names.
Selector = str | Sequence[int | str]


@cache
def _table() -> pd.DataFrame:
    with resources.files(__package__).joinpath("regions.csv").open(encoding="utf-8") as f:
        return pd.read_csv(f, keep_default_na=False)


def regions() -> pd.DataFrame:
    """One row per node: node, name, hemisphere, lobe, network, MNI centroid and more."""
    return _table().copy()


def gradient(kind: str) -> np.ndarray:
    """Regional gradient in [0, 1] per node (1 = sensory or posterior end).

    ``"pa"``: posterior to anterior, from the MNI y coordinate of each centroid.
    ``"hier"``: the Yeo-7 network order of :data:`HIERARCHY`.
    """
    reg = _table()
    if kind == "pa":
        y = reg["y_mni"].to_numpy(dtype=float)
        return (y.max() - y) / (y.max() - y.min())
    if kind == "hier":
        return reg["network"].map(HIERARCHY).to_numpy(dtype=float)
    raise ValueError(f"unknown gradient {kind!r}; use one of {GRADIENTS}")


def names() -> list[str]:
    return _table()["name"].tolist()


def resolve_nodes(
    selector: Selector, working_point_name: str = working_point.DEFAULT
) -> np.ndarray:
    """Sorted node indices for a selector (see :data:`Selector`)."""
    t = _table()
    n = len(t)
    if isinstance(selector, str):
        if selector == "all":
            return np.arange(n)
        if selector == "hubs":
            return np.sort(working_point.target_nodes(working_point_name))
        kind, _, value = selector.partition(":")
        if kind == "network":
            if value not in NETWORKS:
                raise ValueError(f"unknown network {value!r}; choose from {NETWORKS}")
            return t.index[t["network"] == value].to_numpy()
        if kind == "lobe":
            if value not in LOBES:
                raise ValueError(f"unknown lobe {value!r}; choose from {LOBES}")
            return t.index[t["lobe"] == value].to_numpy()
        raise ValueError(f"unknown selector {selector!r}")
    lookup = {name: i for i, name in enumerate(t["name"])}
    out = []
    for item in selector:
        if isinstance(item, str):
            if item not in lookup:
                raise ValueError(f"unknown region {item!r}")
            out.append(lookup[item])
        else:
            i = int(item)
            if not 0 <= i < n:
                raise ValueError(f"node {i} out of range 0..{n - 1}")
            out.append(i)
    if len(set(out)) != len(out):
        raise ValueError("a node is listed twice")
    return np.sort(np.asarray(out, dtype=int))
