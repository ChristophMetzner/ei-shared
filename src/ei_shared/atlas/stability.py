"""Linear stability of the noise-free WC node, computed from the equations.

This cross-checks the simulated labels and adds what simulations from two
starts can miss (a second stable state that neither start reaches), plus the
resonance frequency of a stable focus, which sets where a noise-driven node has
its spectral peak.

neurolib's node:

    tau_e dE/dt = -E + (1 - E) S_e(c_ee E - c_ie I + P)
    tau_i dI/dt = -I + (1 - I) S_i(c_ei E - c_ii I + Q)

At a fixed point E = (1 - E) S_e(x), so x = S_e^-1(E / (1 - E)); solving the E
equation for I gives I(E) along the E nullcline, and fixed points are where the
I equation holds there. The residual is taken in input space,
h = (input to I) - S_i^-1(I / (1 - I)), which stays well conditioned next to the
ceiling (E, I -> 0.5) where saturated nodes sit, and runs to -inf / +inf as I
leaves (0, 0.5), so every sign change brackets a real root. The same is done
along the I nullcline, and the roots of both scans are merged.

Stability is reported twice: for the differential equation and for neurolib's
forward-Euler map at step dt (eigenvalues 1 + dt·lambda inside the unit
circle). Near a fast, weakly damped focus the two differ: Euler at dt = 0.1 ms
turns it into a limit cycle that disappears with a finer step.

A limit cycle that coexists with a stable fixed point (subcritical Hopf) cannot
be seen here; the simulations catch it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: samples per scan, spaced logistically so they are dense near 0 and near 0.5
N_SCAN = 4000
U_MAX = 20.0
BISECTION_STEPS = 80
#: two roots closer than this in logit coordinates are the same fixed point
SAME_ROOT_LOGIT = 1e-4

COLUMNS = ["row", "e", "i", "trace", "det", "stable", "stable_dt", "resonance_hz", "decay_per_s"]


def _grid(n: int = N_SCAN) -> np.ndarray:
    u = np.linspace(-U_MAX, U_MAX, n)
    return 0.5 / (1.0 + np.exp(-u))


def _input_for_rate(r: np.ndarray, a: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Input x with S(x) = r / (1 - r): the input that holds rate r at a fixed point.

    -inf for r <= 0 and +inf for r >= 0.5 (no input can hold those rates).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        x = mu - np.log((1.0 - 2.0 * r) / r) / a
    return np.where(r <= 0, -np.inf, np.where(r >= 0.5, np.inf, x))


def _along_e(e: np.ndarray, p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """I on the E nullcline at ``e`` and the input-space residual of the I equation."""
    with np.errstate(invalid="ignore", over="ignore"):
        x = _input_for_rate(e, p["a_exc"], p["mu_exc"])
        inh = (p["c_excexc"] * e + p["exc_ext"] - x) / p["c_inhexc"]
        y = p["c_excinh"] * e - p["c_inhinh"] * inh + p["inh_ext"]
        h = y - _input_for_rate(inh, p["a_inh"], p["mu_inh"])
    return inh, np.where(np.isnan(h), np.where(inh >= 0.5, -np.inf, np.inf), h)


def _along_i(i: np.ndarray, p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """E on the I nullcline at ``i`` and the input-space residual of the E equation."""
    with np.errstate(invalid="ignore", over="ignore"):
        y = _input_for_rate(i, p["a_inh"], p["mu_inh"])
        exc = (y + p["c_inhinh"] * i - p["inh_ext"]) / p["c_excinh"]
        x = p["c_excexc"] * exc - p["c_inhexc"] * i + p["exc_ext"]
        h = x - _input_for_rate(exc, p["a_exc"], p["mu_exc"])
    return exc, np.where(np.isnan(h), np.where(exc >= 0.5, -np.inf, np.inf), h)


def _roots(along, p: dict[str, np.ndarray], cols: dict[str, np.ndarray]):
    """Sign changes of the residual on the scan grid, refined by bisection.

    Returns (rows, scanned rate, other rate) for every root.
    """
    grid = _grid()
    _, h = along(grid[None, :], p)
    s = np.sign(h)
    rows, k = np.nonzero((s[:, :-1] * s[:, 1:]) < 0)
    lo, hi = grid[k], grid[k + 1]
    q = {name: v[rows] for name, v in cols.items()}
    s_lo = np.sign(along(lo, q)[1])
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        same = np.sign(along(mid, q)[1]) == s_lo
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    other_lo, other_hi = along(lo, q)[0], along(hi, q)[0]
    use_lo = (other_lo > 0) & (other_lo < 0.5)
    root = np.where(use_lo, lo, hi)
    other = np.where(use_lo, other_lo, other_hi)
    ok = (other > 0) & (other < 0.5)
    return rows[ok], root[ok], other[ok]


def _jacobian(e, i, p):
    x = p["c_excexc"] * e - p["c_inhexc"] * i + p["exc_ext"]
    y = p["c_excinh"] * e - p["c_inhinh"] * i + p["inh_ext"]
    s_e = 1.0 / (1.0 + np.exp(-p["a_exc"] * (x - p["mu_exc"])))
    s_i = 1.0 / (1.0 + np.exp(-p["a_inh"] * (y - p["mu_inh"])))
    ds_e = p["a_exc"] * s_e * (1 - s_e)
    ds_i = p["a_inh"] * s_i * (1 - s_i)
    j11 = (-1 - s_e + (1 - e) * ds_e * p["c_excexc"]) / p["tau_exc"]
    j12 = (-(1 - e) * ds_e * p["c_inhexc"]) / p["tau_exc"]
    j21 = ((1 - i) * ds_i * p["c_excinh"]) / p["tau_inh"]
    j22 = (-1 - s_i - (1 - i) * ds_i * p["c_inhinh"]) / p["tau_inh"]
    return j11, j12, j21, j22


def _logit(r: np.ndarray) -> np.ndarray:
    return np.log(r / (0.5 - r))


def fixed_points(
    params: pd.DataFrame, defaults: dict[str, float], dt_ms: float = 0.1
) -> pd.DataFrame:
    """All fixed points of each parameter set (rows of ``params``), with stability.

    One row per fixed point: ``row`` (index into ``params``), ``e``, ``i``,
    ``trace`` and ``det`` of the Jacobian (1/ms), ``stable`` (differential
    equation), ``stable_dt`` (neurolib's Euler map at ``dt_ms``),
    ``resonance_hz`` (0 for real eigenvalues) and ``decay_per_s``
    (-max Re lambda, in 1/s).
    """
    n = len(params)
    cols = {k: np.full(n, v, dtype=float) for k, v in defaults.items()}
    for k in params.columns:
        if k in cols:
            v = params[k].to_numpy(dtype=float)
            cols[k] = np.where(np.isnan(v), defaults[k], v)
    p = {k: v[:, None] for k, v in cols.items()}
    rows_e, e_a, i_a = _roots(_along_e, p, cols)
    rows_i, i_b, e_b = _roots(_along_i, p, cols)
    rows = np.concatenate([rows_e, rows_i])
    if rows.size == 0:
        return pd.DataFrame(columns=COLUMNS)
    e_fp, i_fp = np.concatenate([e_a, e_b]), np.concatenate([i_a, i_b])
    q = {name: v[rows] for name, v in cols.items()}
    j11, j12, j21, j22 = _jacobian(e_fp, i_fp, q)
    tr, det = j11 + j22, j11 * j22 - j12 * j21
    disc = tr**2 / 4 - det
    root = np.sqrt(np.abs(disc))
    # Eigenvalues of I + dt*J are 1 + dt*lambda; stable if both lie in the unit circle.
    complex_ok = (1 + dt_ms * tr / 2) ** 2 + (dt_ms * root) ** 2 < 1
    l1, l2 = tr / 2 + root, tr / 2 - root
    real_ok = (np.abs(1 + dt_ms * l1) < 1) & (np.abs(1 + dt_ms * l2) < 1)
    out = pd.DataFrame(
        {
            "row": rows,
            "e": e_fp,
            "i": i_fp,
            "trace": tr,
            "det": det,
            "stable": (tr < 0) & (det > 0),
            "stable_dt": np.where(disc < 0, complex_ok, real_ok),
            "resonance_hz": np.where(disc < 0, root / (2 * np.pi) * 1000, 0.0),
            "decay_per_s": -np.where(disc < 0, tr / 2, l1) * 1000,
        }
    )
    # Both scans find most roots; drop the second copy of each.
    ue, ui = _logit(out["e"].to_numpy()), _logit(out["i"].to_numpy())
    order = np.lexsort((ue, out["row"].to_numpy()))
    out, ue, ui = out.iloc[order].reset_index(drop=True), ue[order], ui[order]
    dup = np.zeros(len(out), dtype=bool)
    dup[1:] = (
        (out["row"].to_numpy()[1:] == out["row"].to_numpy()[:-1])
        & (np.abs(np.diff(ue)) < SAME_ROOT_LOGIT)
        & (np.abs(np.diff(ui)) < SAME_ROOT_LOGIT)
    )
    return out[~dup].reset_index(drop=True)


def _regime(n_stable: np.ndarray) -> np.ndarray:
    return np.select([n_stable == 1, n_stable == 0], ["stable", "unstable"], "multistable")


def summarise(
    params: pd.DataFrame, defaults: dict[str, float], dt_ms: float = 0.1, block: int = 2000
) -> pd.DataFrame:
    """Per parameter set: fixed points, how many are stable, and the regime they imply.

    ``lin_regime`` (differential equation) and ``lin_regime_dt`` (neurolib's
    Euler map at ``dt_ms``) are ``stable`` (one stable fixed point),
    ``unstable`` (none: a limit cycle is expected) or ``multistable``.
    ``lin_e``, ``lin_i``, ``lin_resonance_hz`` and ``lin_decay_per_s`` describe
    the stable fixed point with the lowest E (differential equation).
    """
    parts = []
    for start in range(0, len(params), block):
        chunk = params.iloc[start : start + block].reset_index(drop=True)
        fp = fixed_points(chunk, defaults, dt_ms)
        m = len(chunk)
        rows = fp["row"].to_numpy(int)
        n_fp = np.bincount(rows, minlength=m)
        n_st = np.bincount(rows[fp["stable"].to_numpy(bool)], minlength=m)
        n_st_dt = np.bincount(rows[fp["stable_dt"].to_numpy(bool)], minlength=m)
        first = fp[fp["stable"].to_numpy(bool)].groupby("row").first().reindex(range(m))
        parts.append(
            pd.DataFrame(
                {
                    "lin_n_fp": n_fp,
                    "lin_n_stable": n_st,
                    "lin_regime": _regime(n_st),
                    "lin_regime_dt": _regime(n_st_dt),
                    "lin_e": first["e"].to_numpy(float),
                    "lin_i": first["i"].to_numpy(float),
                    "lin_resonance_hz": first["resonance_hz"].to_numpy(float),
                    "lin_decay_per_s": first["decay_per_s"].to_numpy(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
