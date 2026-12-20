"""Damped Wilson–Cowan network near an oscillatory collective instability (port of the driven SL).

Three pieces:

- **Held operating point.** Each node's total excitatory input I_n is fixed; its isolated fixed
  point (E*_n, I*_n) is computed once, and exc_ext_n = I_n - K (C E*)_n, so (E*, I*) is a
  network fixed point for every K. K then scales only the coupling gain, as in the SL model,
  instead of also pushing the nodes along their sigmoid (which leads to a fold first).
- **Delayed stability.** ei_shared.control.linear checks the delay-free Jacobian only. Here the
  rightmost characteristic roots of the delayed linearisation come from a Chebyshev
  discretisation of its infinitesimal generator (Breda, Maset & Vermiglio 2005): E keeps a
  history on [-tau_max, 0] (delays act on E only), I only its present value.
- **Regional differences.** I_n = I0 + dI (g_n - 1) along a data-free gradient g (1 = posterior or
  sensory, as stuart_landau.gradient), and tau_inh,n = tau_inh exp(s_tau xi_n) with a fixed random
  draw xi (centred, unit SD) for a spread of node frequencies.

A point is a dict with the eight node keys of linear_score.NODE_KEYS except exc_ext (replaced by
I0), plus signalV, gradient, dI, s_tau, het_seed and K (or k_factor with k_crit).
"""

from __future__ import annotations

import linear_score as ls
import numpy as np
import stuart_landau as sl

from ei_shared import network
from ei_shared.control import linear

BASE_KEYS = ("tau_exc", "tau_inh", "c_excexc", "c_excinh", "c_inhexc", "c_inhinh", "inh_ext")


def node_set(p: dict) -> dict:
    """Per-node arrays of the node parameters, with exc_ext = I_n (the isolated nodes' input)."""
    n = 80
    g = sl.gradient(p["gradient"]) if p.get("dI", 0.0) else np.ones(n)
    xi = np.random.default_rng(p.get("het_seed", 0)).standard_normal(n)
    xi = (xi - xi.mean()) / xi.std()
    node = {k: np.full(n, float(p[k])) for k in BASE_KEYS}
    node["tau_inh"] = node["tau_inh"] * np.exp(p.get("s_tau", 0.0) * xi)
    node["exc_ext"] = p["I0"] + p.get("dI", 0.0) * (g - 1.0)
    return node


def build(p: dict, k: float) -> tuple[dict, dict, linear.FixedPoint]:
    """(params, node, fixed point) at coupling K with the operating point held."""
    params = network.default_params()
    params.update({"K_gl": 0.0, "signalV": float(p["signalV"]), "sigma_ou": ls.SIGMA, "dt": 0.1})
    node = node_set(p)
    fp0 = linear.fixed_point(params, node)  # K = 0: the isolated nodes
    cmat = np.asarray(params["Cmat"], dtype=float)
    params["K_gl"] = float(k)
    node = dict(node, exc_ext=node["exc_ext"] - k * cmat @ fp0.exc)
    fp = linear.FixedPoint(
        exc=fp0.exc,
        inh=fp0.inh,
        converged=fp0.converged,
        same_state=fp0.same_state,
        max_real_eig=float("nan"),
        min_gain=fp0.min_gain,
    )
    return params, node, fp


def _cheb(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev points on [-1, 1] (x_0 = 1) and the differentiation matrix (Trefethen 2000)."""
    x = np.cos(np.pi * np.arange(m + 1) / m)
    c = np.r_[2.0, np.ones(m - 1), 2.0] * (-1.0) ** np.arange(m + 1)
    dx = x[:, None] - x[None, :]
    d = np.outer(c, 1 / c) / (dx + np.eye(m + 1))
    return x, d - np.diag(d.sum(axis=1))


def _lagrange(nodes: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Lagrange basis values at t (any shape) on the given nodes: shape t.shape + (len(nodes),)."""
    w = 1.0 / np.prod(nodes[:, None] - nodes[None, :] + np.eye(len(nodes)), axis=1)
    dt = t[..., None] - nodes
    exact = np.isclose(dt, 0.0, atol=1e-12)
    dt = np.where(exact, 1.0, dt)
    terms = w / dt
    out = terms / terms.sum(axis=-1, keepdims=True)
    hit = exact.any(axis=-1)
    return np.where(hit[..., None], exact.astype(float), out)


def dde_roots(params: dict, node: dict, fp: linear.FixedPoint, m: int = 8, k: int = 8):
    """The k rightmost characteristic roots (1/ms) of the delayed linearisation."""
    a, g = linear.jacobian(params, node, fp.exc, fp.inh)
    n = len(fp.exc)
    d = linear._delay_matrix(params)
    tau = float(d.max())
    x, dm = _cheb(m)
    theta = tau / 2 * (x - 1.0)  # theta_0 = 0, theta_m = -tau
    dm = dm * 2 / tau
    size = n * (m + 2)
    big = np.zeros((size, size))
    e_idx = lambda q: slice(q * n, (q + 1) * n)  # noqa: E731 - E history at theta_l
    i_idx = slice(n * (m + 1), size)
    # history rows: d/dt u(theta_l) = du/dtheta at theta_l
    for row in range(1, m + 1):
        for j in range(m + 1):
            big[e_idx(row), e_idx(j)] += dm[row, j] * np.eye(n)
    # present rows: the DDE right-hand side
    big[e_idx(0), e_idx(0)] += a[:n, :n]
    big[e_idx(0), i_idx] = a[:n, n:]
    big[i_idx, e_idx(0)] = a[n:, :n]
    big[i_idx, i_idx] = a[n:, n:]
    wts = _lagrange(theta, -d)  # (n, n, m + 1): E_j(-d_ij) from the history of j
    for j in range(m + 1):
        big[e_idx(0), e_idx(j)] += g * wts[:, :, j]
    lam = np.linalg.eigvals(big)
    return lam[np.argsort(-lam.real)][:k]


def leading(p: dict, k: float, m: int = 8) -> tuple[float, float]:
    """Growth rate (1/s) and frequency (Hz) of the leading root at coupling K."""
    params, node, fp = build(p, k)
    lam = dde_roots(params, node, fp, m=m, k=1)[0]
    return float(lam.real * 1000), float(abs(lam.imag) * 1000 / (2 * np.pi))


def k_crit(p: dict, k_hi: float = 2.0, tol: float = 0.002, k_max: float = 50.0):
    """Smallest K at which the leading root crosses into the right half-plane (bisection).

    Returns (K_c, frequency of the crossing root in Hz); (nan, nan) if none below k_max or the
    isolated nodes are already unstable.
    """
    if leading(p, 0.0)[0] >= 0:
        return float("nan"), float("nan")
    lo, hi = 0.0, k_hi
    while leading(p, hi)[0] < 0:
        lo, hi = hi, 2 * hi
        if hi > k_max:
            return float("nan"), float("nan")
    while hi - lo > tol * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if leading(p, mid)[0] < 0 else (lo, mid)
    return 0.5 * (lo + hi), leading(p, hi)[1]


def evaluate(p: dict, k: float, t: dict) -> dict:
    """Linear criteria-v1 features at coupling K, with the delayed stability of the point."""
    params, node, fp = build(p, k)
    n = len(fp.exc)
    a, _ = linear.jacobian(params, node, fp.exc, fp.inh)
    rate, hz = (float(x) for x in leading(p, k))
    # does the full network have another state? one capped solve from a high start
    arr = network.node_arrays(params, node, n)
    cm = np.asarray(params["Cmat"], dtype=float)
    e_hi, _, ok_hi = linear._newton(np.full(n, 0.5), np.full(n, 0.5), arr, k, cm, max_iter=300)
    same_hi = bool(ok_hi and np.max(np.abs(e_hi - fp.exc)) < 1e-4)
    out = {
        "A1": ls.node_damped(a, n),
        "L2": bool(fp.min_gain >= ls.THRESHOLDS["gain_min"]),
        "node_fp_ok": bool(fp.converged and fp.same_state),
        "net_high_state": "same" if same_hi else ("other" if ok_hi else "unsettled"),
        "lead_rate": rate,
        "lead_hz": hz,
        "mean_e": float(fp.exc.mean()),
        "min_exc_ext": float(node["exc_ext"].min()),
    }
    if not (out["A1"] and out["node_fp_ok"] and rate < 0):
        return out | {"hard_pass": False, "score": 0.0}
    return out | ls.features(params, node, fp, t)
