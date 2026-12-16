"""Criteria for the control working point, and the function that checks them.

A candidate is a set of WC parameters shared by all 80 nodes plus the global
K_gl and sigma_ou. It passes when every hard criterion holds; passing
candidates are ranked by the soft targets. Thresholds live in
:data:`THRESHOLDS` and are named by :data:`CRITERIA_VERSION`; the reasons are
in ``docs/control_criteria.md``.

Hard criteria
    H1 stable: without noise, every node settles from a low and a high start,
       and both starts end in the same state (no limit cycle, no bistability).
    H2 responsive: at that state the sigmoid gain of E and I is at least
       ``gain_min`` in every node (no silent or saturated node).
    H3 near-linear: with noise, the SD of E is at most ``sd_e_max`` in every
       node (above that, spectral peaks stop showing the resonance).
    H4 headroom: H1–H3 still hold, with ``sd_e_max_perturbed``, under each full
       perturbation, applied to all nodes and to the target set.
    H5 detectable: each half perturbation, applied to all nodes, moves at least
       one core feature of the median node by ``effect_min`` seed SDs.

Soft targets (ranking)
    peak frequency of the median node in alpha (8–13 Hz), else beta;
    share of nodes with a clear peak (peak_power >= ``clear_peak_power``);
    margin to H3 (smaller SD of E is better).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import network
from ..signals import downsample, lfp_proxy
from ..spectral import SPECTRAL_VERSION, features_from_psd, psd

CRITERIA_VERSION = "criteria-v0"

THRESHOLDS: dict[str, Any] = {
    "settle_s": 3.0,  # noise-free run length
    "settle_window_s": 1.0,  # last part of it that must be flat
    "settle_ptp": 1e-4,  # max peak-to-peak of E in that window
    "same_state_tol": 1e-3,  # low and high start must agree to this
    "init_low": (0.0, 0.0),
    "init_high": (0.5, 0.5),
    "gain_min": 0.05,
    "sd_e_max": 0.01,
    "sd_e_max_perturbed": 0.02,
    "noisy_s": 10.0,  # analysed noisy run length
    "transient_s": 2.0,
    "n_seeds": 3,
    "effect_min": 2.0,  # in seed SDs
    "clear_peak_power": 1.0,
    "target_size": 10,  # nodes with the largest in-strength
    "full": {"c_inhexc": 0.5, "c_excinh": 0.5, "tau_inh": 1.5},
    "half": {"c_inhexc": 0.75, "c_excinh": 0.75, "tau_inh": 1.25},
    "core_features": ["peak_hz", "ap_exponent", "relpow_alpha", "relpow_beta", "relpow_gamma"],
    "alpha_hz": (8.0, 13.0),
    "beta_hz": (13.0, 30.0),
}

#: Keys of a candidate besides the node parameters.
GLOBAL_KEYS = ("K_gl", "sigma_ou")


def target_nodes(n: int | None = None) -> np.ndarray:
    """Indices of the nodes with the largest in-strength (a provisional target set)."""
    cmat, _ = network.connectome()
    n = THRESHOLDS["target_size"] if n is None else n
    return np.sort(np.argsort(cmat.sum(axis=1))[::-1][:n])


def _split(candidate: dict[str, float]) -> tuple[dict, dict]:
    params = network.default_params()
    params.update({k: float(candidate[k]) for k in GLOBAL_KEYS if k in candidate})
    params["dt"] = 0.1
    # node parameters may be scalars or per-node arrays (e.g. learned inhibitory weights)
    node = {
        k: float(v) if np.ndim(v) == 0 else np.asarray(v, dtype=float)
        for k, v in candidate.items()
        if k in network.NODE_PARAMS
    }
    return params, node


def perturbed(node: dict, params: dict, factors: dict[str, float], key: str, nodes) -> dict:
    """Node parameters with ``key`` scaled by ``factors[key]`` in ``nodes`` (None = all)."""
    n = len(params["Cmat"])
    arrays = network.node_arrays(params, node, n)
    sel = slice(None) if nodes is None else np.asarray(nodes)
    arrays[key][sel] = arrays[key][sel] * factors[key]
    return arrays


def _gains(e: np.ndarray, i: np.ndarray, params: dict, node: dict) -> tuple[np.ndarray, np.ndarray]:
    """Sigmoid gain (0–1 of its maximum) of E and I at the given state, per node."""
    cmat = np.asarray(params["Cmat"])
    arr = network.node_arrays(params, node, len(cmat))
    # network input at a fixed point: delays do not matter
    x_e = arr["c_excexc"] * e - arr["c_inhexc"] * i + params["K_gl"] * cmat @ e + arr["exc_ext"]
    x_i = arr["c_excinh"] * e - arr["c_inhinh"] * i + arr["inh_ext"]
    s_e = 1.0 / (1.0 + np.exp(-arr["a_exc"] * (x_e - arr["mu_exc"])))
    s_i = 1.0 / (1.0 + np.exp(-arr["a_inh"] * (x_i - arr["mu_inh"])))
    return 4 * s_e * (1 - s_e), 4 * s_i * (1 - s_i)


def check_dynamics(params: dict, node: dict) -> dict[str, Any]:
    """H1 and H2 for one parameter set (noise-free runs from a low and a high start)."""
    t = THRESHOLDS
    p = dict(params, sigma_ou=0.0)
    n_win = int(round(t["settle_window_s"] * 1000 / p["dt"]))
    ends = []
    settled = True
    for init in (t["init_low"], t["init_high"]):
        r = network.simulate(p, node, duration_ms=t["settle_s"] * 1000, seed=0, init=init)
        tail_e = r.exc[:, -n_win:]
        settled &= bool(np.all(tail_e.max(axis=1) - tail_e.min(axis=1) < t["settle_ptp"]))
        ends.append((r.exc[:, -1], r.inh[:, -1]))
    same = bool(np.max(np.abs(ends[0][0] - ends[1][0])) < t["same_state_tol"])
    g_e, g_i = _gains(ends[0][0], ends[0][1], p, node)
    return {
        "stable": settled and same,
        "settled": settled,
        "same_state": same,
        "min_gain": float(min(g_e.min(), g_i.min())),
        "responsive": bool(min(g_e.min(), g_i.min()) >= t["gain_min"]),
        "mean_e": float(ends[0][0].mean()),
        "max_e": float(ends[0][0].max()),
    }


def noisy_runs(params: dict, node: dict, seeds: list[int]) -> dict[str, Any]:
    """Per-node SD of E and spectral features (spectral-v1) of the LFP proxy."""
    t = THRESHOLDS
    dur = (t["noisy_s"] + t["transient_s"]) * 1000
    skip = int(round(t["transient_s"] * 1000 / params["dt"]))
    spectra, sds = [], []
    f = None
    for seed in seeds:
        r = network.simulate(params, node, duration_ms=dur, seed=seed)
        e, i = r.exc[:, skip:], r.inh[:, skip:]
        sds.append(e.std(axis=1))
        x, fs = downsample(lfp_proxy(e, i, r.dt_ms), r.dt_ms, 1000.0)
        f, p = psd(x, fs)
        spectra.append(p)
    spectra = np.array(spectra)  # (seeds, nodes, freqs)
    pooled = features_from_psd(f, spectra.mean(axis=0))
    per_seed = [features_from_psd(f, s) for s in spectra]
    return {"sd_e": np.mean(sds, axis=0), "features": pooled, "per_seed": per_seed}


def _effect(base: dict, other: dict) -> dict[str, float]:
    """|change of the median node| / seed SD of the median node, per core feature."""
    out = {}
    for col in THRESHOLDS["core_features"]:
        b = base["features"][col].median()
        o = other["features"][col].median()
        seed_vals = np.array([s[col].median() for s in base["per_seed"]])
        sd = np.nanstd(seed_vals, ddof=1)
        out[col] = float(abs(o - b) / sd) if sd > 0 else float("inf") if o != b else 0.0
    return out


def evaluate(candidate: dict[str, float], stage: str = "full", seed0: int = 1000) -> dict[str, Any]:
    """Check one candidate.

    ``stage="screen"`` runs H1–H3 only (seconds); ``"full"`` adds H4 and H5 and
    the soft targets (about a minute on one core). Returns flat metrics plus
    ``passed`` (all hard criteria of the stage) and the versions used.
    """
    t = THRESHOLDS
    params, node = _split(candidate)
    seeds = [seed0 + k for k in range(t["n_seeds"])]
    out: dict[str, Any] = {
        "criteria_version": CRITERIA_VERSION,
        "spectral_version": SPECTRAL_VERSION,
    }

    dyn = check_dynamics(params, node)
    h1_keys = ("stable", "settled", "same_state")
    out.update({(f"h1_{k}" if k in h1_keys else k): v for k, v in dyn.items()})
    out["H1"], out["H2"] = dyn["stable"], dyn["responsive"]
    if not (out["H1"] and out["H2"]):
        out["passed"] = False
        return out
    base = noisy_runs(params, node, seeds if stage == "full" else seeds[:1])
    out["max_sd_e"] = float(base["sd_e"].max())
    out["H3"] = out["max_sd_e"] <= t["sd_e_max"]
    feats = base["features"]
    out["peak_hz_median"] = float(feats["peak_hz"].median())
    out["peak_hz_iqr"] = float(feats["peak_hz"].quantile(0.75) - feats["peak_hz"].quantile(0.25))
    out["clear_peak_share"] = float((feats["peak_power"] >= t["clear_peak_power"]).mean())
    out["ap_exponent_median"] = float(feats["ap_exponent"].median())
    for b in ("theta", "alpha", "beta", "gamma"):
        out[f"relpow_{b}_median"] = float(feats[f"relpow_{b}"].median())
    if stage != "full" or not out["H3"]:
        out["passed"] = bool(out["H3"])
        return out

    targets = target_nodes()
    h4 = True
    for key in t["full"]:
        for where, nodes in (("all", None), ("target", targets)):
            pn = perturbed(node, params, t["full"], key, nodes)
            d = check_dynamics(params, pn)
            ok = d["stable"] and d["responsive"]
            sd = float("nan")
            if ok:
                sd = float(noisy_runs(params, pn, seeds[:1])["sd_e"].max())
                ok = sd <= t["sd_e_max_perturbed"]
            out[f"h4_{key}_{where}"] = bool(ok)
            out[f"h4_{key}_{where}_max_sd_e"] = sd
            h4 &= ok
    out["H4"] = bool(h4)

    h5 = True
    for key in t["half"]:
        pn = perturbed(node, params, t["half"], key, None)
        if not all(check_dynamics(params, pn)[k] for k in ("stable", "responsive")):
            out[f"h5_{key}"] = False
            h5 = False
            continue
        eff = _effect(base, noisy_runs(params, pn, seeds))
        best = max(eff, key=eff.get)
        out[f"h5_{key}"] = eff[best] >= t["effect_min"]
        out[f"h5_{key}_best"] = f"{best} {eff[best]:.1f}"
        h5 &= out[f"h5_{key}"]
    out["H5"] = bool(h5)
    out["passed"] = bool(out["H3"] and out["H4"] and out["H5"])
    out["score"] = soft_score(out)
    return out


def soft_score(m: dict[str, Any]) -> float:
    """Lower is better: distance (Hz) of the median peak from alpha, from beta at a penalty of 10.

    Ties are broken by a small preference for clear peaks and small fluctuations.
    """
    f = m.get("peak_hz_median", float("nan"))
    if not np.isfinite(f):
        return float("inf")
    lo, hi = THRESHOLDS["alpha_hz"]
    d_alpha = max(lo - f, 0.0, f - hi)
    lo_b, hi_b = THRESHOLDS["beta_hz"]
    d_beta = max(lo_b - f, 0.0, f - hi_b)
    band = d_alpha if d_alpha == 0 else min(d_alpha, 10.0 + d_beta)
    return float(band + (1 - m.get("clear_peak_share", 0.0)) + 10 * m.get("max_sd_e", 0.0))
