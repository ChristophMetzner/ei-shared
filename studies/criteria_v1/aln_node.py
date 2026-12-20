"""Single ALN node (neurolib 0.6.2): steady state, damping and frequency of its slowest oscillation.

The ALN model (Cakan & Obermayer 2020) has no closed-form Jacobian (transfer functions come
from lookup tables, with local delays de/di), so the linear response is measured:

1. two noise-free runs from the same start, one with a 1 ms input pulse to E at ``KICK_MS``;
2. their difference (which cancels any slow residual settling) is the impulse response of E's
   rate, fitted after the pulse with the matrix-pencil method (sum of damped exponentials);
3. the reported mode is the least damped oscillatory pole (2-60 Hz) that carries a visible
   share of the response.

States: "limit_cycle" if the unkicked rate still oscillates at the end, "bistable" if a high
start ends elsewhere than the default start, else "fixed_point".
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

SETTLE_MS = 3000.0
KICK_MS = 3000.0
RESP_MS = 1500.0
KICK_AMP = 0.02  # mV/ms for 1 ms: small enough for a linear response
FS_FIT = 1000.0  # Hz, sampling of the fitted response


@lru_cache(maxsize=1)
def _defaults() -> dict:
    from neurolib.models.aln import ALNModel

    return dict(ALNModel(seed=0).params)


def _run(p: dict, duration: float, ext: np.ndarray | float = 0.0, high: bool = False):
    from neurolib.models.aln import timeIntegration as ti

    q = dict(_defaults())
    q.update(p)
    q["duration"] = duration
    q["sigma_ou"] = 0.0
    q["mue_ou"] = np.full(1, q["mue_ext_mean"])
    q["mui_ou"] = np.full(1, q["mui_ext_mean"])
    if high:  # start from a high-activity state instead of neurolib's random low one
        q["mufe_init"] = np.full(1, 4.0)
        q["mufi_init"] = np.full(1, 4.0)
        q["rates_exc_init"] = np.full((1, 1), 30.0)
        q["rates_inh_init"] = np.full((1, 1), 30.0)
        q["seem_init"] = np.full(1, 0.5)
        q["siem_init"] = np.full(1, 0.5)
    q["ext_exc_current"] = ext
    out = ti.timeIntegration(q)
    return out[1][0], out[2][0], q  # rates_exc, rates_inh (Hz, with the initial history)


def matrix_pencil(y: np.ndarray, dt: float, max_order: int = 12, rel_tol: float = 1e-4):
    """Poles (1/s, complex) and amplitudes of y(t) = sum_k c_k exp(s_k t)."""
    n = len(y)
    lp = n // 3
    hank = np.lib.stride_tricks.sliding_window_view(y, lp + 1)
    _, sv, vh = np.linalg.svd(hank, full_matrices=False)
    m = int(min(max_order, np.sum(sv > rel_tol * sv[0])))
    if m == 0:
        return np.array([]), np.array([])
    v = vh[:m].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    s = np.log(z.astype(complex)) / dt
    vander = z[None, :] ** np.arange(n)[:, None]
    c = np.linalg.lstsq(vander, y.astype(complex), rcond=None)[0]
    return s, c


def measure(p: dict) -> dict:
    """State, steady rates and the slowest oscillatory mode of one node (params override)."""
    total = KICK_MS + RESP_MS
    base, base_i, q = _run(p, total)
    dt = float(q["dt"])
    start = len(base) - int(round(total / dt))  # samples of initial history
    ext = np.zeros((1, len(base)))
    k0 = start + int(round(KICK_MS / dt))
    ext[0, k0 : k0 + int(round(1.0 / dt))] = KICK_AMP
    kicked, _, _ = _run(p, total, ext)
    high, _, _ = _run(p, SETTLE_MS, high=True)
    pre = base[k0 - int(round(1000 / dt)) : k0]
    out = {
        "rate_e": float(pre.mean()),
        "rate_i": float(base_i[k0 - int(round(1000 / dt)) : k0].mean()),
        "osc_sd": float(pre[-int(round(500 / dt)) :].std()),
        "rate_e_high": float(high[-int(round(500 / dt)) :].mean()),
    }
    if not np.all(np.isfinite(base)) or not np.all(np.isfinite(kicked)):
        return out | {"state": "nan"}
    if out["osc_sd"] > 1e-3 * max(out["rate_e"], 1e-3) + 1e-6:
        out["state"] = "limit_cycle"
    elif abs(out["rate_e_high"] - out["rate_e"]) > 0.05 * max(out["rate_e"], 0.1):
        out["state"] = "bistable"
    else:
        out["state"] = "fixed_point"
    step = int(round(1000 / (FS_FIT * dt)))
    y = (kicked - base)[k0 + int(round(2.0 / dt)) :: step]  # from 1 ms after the pulse ends
    out["resp_peak"] = float(np.abs(y).max())
    if out["state"] != "fixed_point" or out["resp_peak"] == 0:
        return out
    s, c = matrix_pencil(y, 1 / FS_FIT)
    hz = np.abs(s.imag) / (2 * np.pi)
    share = np.abs(c) / np.abs(c).sum()
    osc = (hz >= 2) & (hz <= 60) & (share > 0.02)
    if osc.any():
        j = np.flatnonzero(osc)[np.argmax(s.real[osc])]
        out |= {"damp": float(s.real[j]), "freq": float(hz[j]), "share": float(share[j])}
    real = (hz < 0.5) & (share > 0.02)
    if real.any():
        out["slow_damp"] = float(s.real[real].max())
    return out
