"""The calibrated control working point, as stored in ``control_v0.yaml``.

>>> from ei_shared.control import working_point as wp
>>> params, node = wp.setup()  # ready for ei_shared.network.simulate
>>> params, node = wp.setup(perturb={"c_inhexc": 0.5}, nodes=wp.target_nodes())
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Any

import numpy as np
import yaml

from .. import network

DEFAULT = "control_v0"
NETWORK_KEYS = ("K_gl", "signalV", "sigma_ou", "tau_ou", "exc_ou_mean", "inh_ou_mean", "dt")


@cache
def _read(name: str) -> str:
    return resources.files(__package__).joinpath(f"{name}.yaml").read_text(encoding="utf-8")


def load(name: str = DEFAULT) -> dict[str, Any]:
    """The working point's full record (a fresh copy each call)."""
    return yaml.safe_load(_read(name))


def candidate(name: str = DEFAULT) -> dict[str, float]:
    """Node parameters plus K_gl and sigma_ou: the form :func:`criteria.evaluate` takes."""
    wp = load(name)
    return {**wp["node"], "K_gl": wp["network"]["K_gl"], "sigma_ou": wp["network"]["sigma_ou"]}


def target_nodes(name: str = DEFAULT) -> np.ndarray:
    return np.asarray(load(name)["target_nodes"], dtype=int)


def setup(
    name: str = DEFAULT,
    perturb: dict[str, float] | None = None,
    nodes: np.ndarray | list[int] | None = None,
) -> tuple[dict, dict]:
    """``(params, node)`` for :func:`ei_shared.network.simulate`.

    ``perturb`` maps node parameters to factors, applied to ``nodes`` (None = all nodes).
    """
    wp = load(name)
    params = network.default_params()
    if len(params["Cmat"]) != wp["connectome"]["n_nodes"]:
        raise ValueError("connectome size differs from the working point's")
    params.update({k: float(wp["network"][k]) for k in NETWORK_KEYS})
    node: dict[str, Any] = {k: float(v) for k, v in wp["node"].items()}
    if perturb:
        unknown = set(perturb) - set(network.NODE_PARAMS)
        if unknown:
            raise KeyError(f"not node parameters: {sorted(unknown)}")
        node = network.node_arrays(params, node, len(params["Cmat"]))
        sel = slice(None) if nodes is None else np.asarray(nodes, dtype=int)
        for key, factor in perturb.items():
            node[key][sel] = node[key][sel] * factor
    return params, node
