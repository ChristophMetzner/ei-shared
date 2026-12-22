"""The two control models after criteria-v1 (decision 2026-12-19), as stored in their YAML files.

- ``sl_v1``: Stuart-Landau reference fit (:mod:`ei_shared.sl`).
- ``aln_v1``: ALN E/I model (:mod:`ei_shared.aln_network`).

>>> from ei_shared.control import models
>>> p = models.sl_point()                   # per-region a, f_node; k, md_ms, beta, coupling
>>> out = models.sl_run(60.0, seed=1)       # {"meg", "bold", "z"}
>>> w = models.aln_point()                  # node, c_gl, signal_v, offset, sigma_ou (~10 s)
>>> out = models.aln_run(60.0, seed=1)      # {"meg", "bold", "rate_e"}

Released in ei-shared v0.4.0. ``working_point`` (control_v0, Wilson-Cowan) stays available.
:mod:`ei_shared.sim` runs both models (``virtual-subject-v1``) and control_v0.
See docs/control_models.md for roles, limitations and how each point was chosen.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from . import working_point

SL_DEFAULT = "sl_v1"
ALN_DEFAULT = "aln_v1"


def load(name: str) -> dict[str, Any]:
    """A model's full record (a fresh copy each call)."""
    return working_point.load(name)


SL_PERTURBABLE = ("a", "f_node")


def _selected(nodes) -> np.ndarray | slice:
    """None = all nodes; otherwise an ei_shared.sim.regions selector ("hubs", "network:visual",
    "lobe:occipital", or indices/names)."""
    if nodes is None:
        return slice(None)
    from ..sim.regions import resolve_nodes

    return resolve_nodes(nodes)


def sl_point(
    name: str = SL_DEFAULT,
    perturb: dict[str, float] | None = None,
    nodes=None,
) -> dict[str, Any]:
    """Arguments for :func:`ei_shared.sl.simulate`: a, f_node (per region), k, md_ms, beta,
    coupling.

    ``perturb`` maps "a" (damping, 1/s; a factor > 1 damps more) and "f_node" (Hz) to factors,
    applied in ``nodes`` (None = all; or a selector of :func:`ei_shared.sim.regions.resolve_nodes`).
    """
    from .. import sl

    rec = load(name)
    a, f_node = sl.node_arrays(rec["node"])
    arrays = {"a": a, "f_node": f_node}
    if perturb:
        unknown = set(perturb) - set(SL_PERTURBABLE)
        if unknown:
            raise KeyError(f"SL perturbs only {SL_PERTURBABLE}, not {sorted(unknown)}")
        sel = _selected(nodes)
        for key, factor in perturb.items():
            arrays[key][sel] = arrays[key][sel] * float(factor)
    net = rec["network"]
    return {
        **arrays,
        "k": float(net["k"]),
        "md_ms": float(net["md_ms"]),
        "beta": float(net["beta"]),
        "coupling": net["coupling"],
    }


def sl_run(
    duration_s: float,
    seed: int,
    name: str = SL_DEFAULT,
    discard_s: float = 20.0,
    perturb: dict[str, float] | None = None,
    nodes=None,
) -> dict[str, np.ndarray]:
    """One run of the SL point: "z" (complex, 1 kHz), "meg" (Re z) and "bold" (TR 0.72 s).

    ``perturb`` and ``nodes`` as in :func:`sl_point`. BOLD needs ``duration_s`` > ``discard_s``;
    otherwise it is empty.
    """
    from .. import sl

    p = sl_point(name, perturb, nodes)
    transient = float(load(name)["analysis"]["transient_s"])
    z = sl.simulate(
        p["a"], p["f_node"], p["k"], p["md_ms"], p["beta"], duration_s, seed,
        transient_s=transient, coupling=p["coupling"],
    )  # fmt: skip
    return {"z": z, "meg": sl.meg(z), "bold": sl.bold(z, discard_s=discard_s)}


def aln_node(name: str = ALN_DEFAULT) -> dict[str, Any]:
    """Node parameters with the regional J_ei gradient applied (Jei_max per region)."""
    from .. import aln_network

    rec = load(name)
    g = rec["gradient"]
    if g["parameter"] != "Jei_max":
        raise ValueError(f"only a Jei_max gradient is supported, not {g['parameter']!r}")
    node = {k: float(v) for k, v in rec["node"].items()}
    return aln_network.jei_gradient(g["kind"], float(g["lo"]), float(g["hi"]), node)


@cache
def _held(name: str) -> tuple[tuple[float, ...], tuple]:
    from .. import aln_network

    w = load(name)["network"]
    c_gl = float(w["c_gl_factor"]) * float(w["c_gl_crit"])
    offset, info = aln_network.hold(c_gl, float(w["signalV"]), aln_node(name))
    return tuple(offset.tolist()), tuple(info.items())


@cache
def _hold_table(name: str) -> tuple[np.ndarray, np.ndarray] | None:
    from importlib.resources import files

    path = files("ei_shared.control") / f"{name}_holds.csv"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        table = np.loadtxt(fh, delimiter=",", skiprows=1, ndmin=2)
    return table[:, 0], table[:, 2:]


@cache
def _direct_hold(name: str, fraction: float) -> tuple[float, ...]:
    from .. import aln_network

    w = load(name)["network"]
    offset, _ = aln_network.hold(
        fraction * float(w["c_gl_crit"]), float(w["signalV"]), aln_node(name)
    )
    return tuple(offset.tolist())


def aln_hold(fraction: float, name: str = ALN_DEFAULT) -> tuple[np.ndarray, str]:
    """E input offset holding the (unperturbed) ALN point at ``fraction`` x its threshold.

    From the hold table shipped with the package (``<name>_holds.csv``, fractions 0.85-1.00 in
    steps of 0.01, studies/control_models/aln_holds.py), linearly interpolated between grid
    points: the interpolated offset matches a direct hold to ~2e-6 and holds the rates as well.
    Outside the table the hold is computed (about 14 s, cached per process). Returns the offset
    and its source: "table" or "direct".
    """
    table = _hold_table(name)
    if table is not None:
        fr, off = table
        if fr[0] - 1e-9 <= fraction <= fr[-1] + 1e-9:
            return np.array(
                [np.interp(fraction, fr, off[:, i]) for i in range(off.shape[1])]
            ), "table"
    return np.asarray(_direct_hold(name, round(float(fraction), 6))), "direct"


def aln_point(
    name: str = ALN_DEFAULT,
    perturb: dict[str, float] | None = None,
    nodes=None,
    rehold: bool = False,
) -> dict[str, Any]:
    """Arguments for :func:`ei_shared.aln_network.simulate` and ``readouts``.

    node (with the J_ei gradient), c_gl, signal_v, offset, sigma_ou, and the hold's convergence
    ``hold_info``. The baseline hold is computed noise-free on first use (about 10 s) and cached
    per process.

    ``perturb`` maps node parameters (keys of ``node``, e.g. "Jei_max", "Jie_max", "tau_si") to
    factors, applied in ``nodes`` (None = all; or a selector of
    :func:`ei_shared.sim.regions.resolve_nodes`). The offset stays the **baseline** hold: it is an
    external input of the healthy point, so a perturbation shows its full effect on rates.
    ``rehold=True`` recomputes the hold for the perturbed node instead, which returns every
    region to its own (perturbed) uncoupled rate and removes the network part of the effect.
    """
    from .. import aln_network

    w = load(name)["network"]
    c_gl = float(w["c_gl_factor"]) * float(w["c_gl_crit"])
    node = aln_node(name)
    if perturb:
        unknown = set(perturb) - set(node)
        if unknown:
            raise KeyError(f"not ALN node parameters: {sorted(unknown)}")
        sel = _selected(nodes)
        for key, factor in perturb.items():
            arr = np.broadcast_to(np.asarray(node[key], dtype=float), (80,)).copy()
            arr[sel] = arr[sel] * float(factor)
            node[key] = arr
    offset, info = None, {}
    if w["hold"]:
        if rehold and perturb:
            offset, info = aln_network.hold(c_gl, float(w["signalV"]), node)
        else:
            held, items = _held(name)
            offset, info = np.asarray(held), dict(items)
    return {
        "node": node,
        "c_gl": c_gl,
        "signal_v": float(w["signalV"]),
        "offset": offset,
        "sigma_ou": float(w["sigma_ou"]),
        "hold_info": info,
    }


def aln_run(
    duration_s: float,
    seed: int,
    name: str = ALN_DEFAULT,
    discard_s: float = 20.0,
    perturb: dict[str, float] | None = None,
    nodes=None,
    rehold: bool = False,
) -> dict[str, np.ndarray]:
    """One run of the ALN point with readouts v1: "meg", "bold", "rate_e".

    ``perturb``, ``nodes`` and ``rehold`` as in :func:`aln_point`.
    """
    from .. import aln_network

    p = aln_point(name, perturb, nodes, rehold)
    return aln_network.readouts(
        p["node"], p["c_gl"], p["signal_v"], p["offset"], p["sigma_ou"], seed, duration_s,
        discard_s=discard_s,
    )  # fmt: skip


#: Spectral features summarised by :func:`summary_features` (spectral-v1, per region).
SPECTRAL_KEYS = ("peak_hz", "peak_bw_hz", "ap_exponent", "relpow_theta", "relpow_alpha",
                 "relpow_beta")  # fmt: skip


def summary_features(
    meg: np.ndarray, bold: np.ndarray | None = None, fs: float = 1000.0
) -> dict[str, float]:
    """Model-side summary features of one run, as in the baseline and reference effects.

    - Spectra (:mod:`ei_shared.spectral`, spectral-v1) of each region's MEG signal: the median
      over all regions (``median_<key>``) and over the hubs (``hubs_<key>``) of
      :data:`SPECTRAL_KEYS`.
    - Envelope FC (:mod:`ei_shared.envelope_fc`, alpha 8-12 Hz): mean orthogonalised and raw AEC
      over region pairs (``aec_alpha_orth``, ``aec_alpha_raw``).
    - BOLD FC: mean correlation over region pairs (``bold_fc_mean``), if ``bold`` is given and
      has at least 20 volumes.
    """
    from .. import envelope_fc, spectral

    meg = np.asarray(meg, dtype=float)
    df = spectral.spectral_features(meg, fs)
    hubs = working_point.target_nodes()
    out = {}
    for key in SPECTRAL_KEYS:
        out[f"median_{key}"] = float(df[key].median())
        out[f"hubs_{key}"] = float(df[key].iloc[hubs].median())
    iu = np.triu_indices(len(meg), 1)
    aec = envelope_fc.band_aec(meg, fs, {"alpha": envelope_fc.BANDS_HZ["alpha"]})["alpha"]
    out["aec_alpha_orth"] = float(np.nanmean(aec["orth"][iu]))
    out["aec_alpha_raw"] = float(np.nanmean(aec["raw"][iu]))
    if bold is not None and np.shape(bold)[1] >= 20:
        out["bold_fc_mean"] = float(np.nanmean(np.corrcoef(bold)[iu]))
    return out
