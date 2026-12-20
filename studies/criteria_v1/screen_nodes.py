"""Screen single damped WC nodes for an alpha network mode that destabilises before the slow one.

With the operating point held (wc_hopf), K scales the loop gain K T(iw) mu(w), where T is the
node's response of E to excitatory input and mu an eigenvalue of C exp(-i w d). The slow (0 Hz)
mode crosses at K = 1 / (T(0) lambda_max). An alpha mode can cross first only where the node's
alpha-band gain, rotated by the conduction delay, exceeds T(0):

    Q = max over 7-14 Hz of Re[T(iw) exp(-i w d_mean)] / T(0)  (> 1 needed, roughly)

Nodes are sampled with Sobol (no network data involved), 80 per call to the K = 0 fixed-point
solver (decoupled nodes). Kept per node: A1 (damped), a unique fixed point, sigmoid gain (L2),
the node's own resonance, T(0), Q per conduction speed.

usage: python studies/criteria_v1/screen_nodes.py <out.parquet>
"""

import sys
from pathlib import Path

import linear_score as ls
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

from ei_shared import network
from ei_shared.control import THRESHOLDS, linear

SEED = 20261218
N_LOG2 = 15
SPACE = {  # name: (low, high, log)
    "tau_exc": (2.0, 12.0, True),
    "tau_inh": (2.0, 25.0, True),
    "c_excexc": (1.0, 20.0, False),
    "c_excinh": (5.0, 40.0, False),
    "c_inhexc": (5.0, 60.0, False),
    "c_inhinh": (0.0, 15.0, False),
    "I0": (0.0, 4.0, False),
    "inh_ext": (0.0, 2.0, False),
}
SPEEDS = (20.0, 10.0, 6.5)
FREQS = np.arange(0.0, 40.01, 0.25)
ALPHA = (FREQS >= 7) & (FREQS <= 14)


def samples() -> pd.DataFrame:
    u = qmc.Sobol(len(SPACE), seed=SEED).random_base2(N_LOG2)
    cols = {}
    for j, (name, (lo, hi, log)) in enumerate(SPACE.items()):
        cols[name] = (
            np.exp(np.log(lo) + u[:, j] * np.log(hi / lo)) if log else lo + u[:, j] * (hi - lo)
        )
    return pd.DataFrame(cols)


def mean_delays() -> dict[float, float]:
    params = network.default_params()
    params["dt"] = 0.1
    off = ~np.eye(80, dtype=bool)
    out = {}
    for v in SPEEDS:
        params["signalV"] = v
        out[v] = float(linear._delay_matrix(params)[off].mean())
    return out


def batch(rows: pd.DataFrame, delays: dict[float, float]) -> pd.DataFrame:
    n = len(rows)
    params = network.default_params(np.zeros((n, n)), np.zeros((n, n)))
    params.update({"K_gl": 0.0, "dt": 0.1, "sigma_ou": ls.SIGMA})
    node = {k: rows[k].to_numpy(dtype=float) for k in wc_keys()}
    node["exc_ext"] = rows["I0"].to_numpy(dtype=float)
    fp = linear.fixed_point(params, node)
    # per node: unique fixed point (both starts agree for that node)
    arr = network.node_arrays(params, node, n)
    ends = [
        linear._newton(np.full(n, v), np.full(n, v), arr, 0.0, params["Cmat"]) for v in (1e-3, 0.5)
    ]
    same = np.abs(ends[0][0] - ends[1][0]) < 1e-3
    a, _ = linear.jacobian(params, node, fp.exc, fp.inh)
    xe, _ = linear._inputs(fp.exc, fp.inh, arr, 0.0, params["Cmat"])
    s, ds = linear._sig(xe, arr["a_exc"], arr["mu_exc"])
    ge = (1 - fp.exc) * ds / arr["tau_exc"]  # 1/ms per unit network input
    xi_ = linear._inputs(fp.exc, fp.inh, arr, 0.0, params["Cmat"])[1]
    si = linear._sig(xi_, arr["a_inh"], arr["mu_inh"])[0]
    gain = np.minimum(4 * s * (1 - s), 4 * si * (1 - si))
    idx = np.arange(n)
    aee, aei = a[idx, idx], a[idx, n + idx]
    aie, aii = a[n + idx, idx], a[n + idx, n + idx]
    tr, det = aee + aii, aee * aii - aei * aie
    disc = tr**2 - 4 * det + 0j
    eig_re = np.real((tr + np.sqrt(disc)) / 2)
    eig_im = np.abs(np.imag((tr + np.sqrt(disc)) / 2))
    w = 2 * np.pi * FREQS[:, None] / 1000.0
    s_ = 1j * w
    t = ge * (s_ - aii) / ((s_ - aee) * (s_ - aii) - aei * aie)  # (F, n)
    out = rows.copy()
    out["E"] = fp.exc
    out["I"] = fp.inh
    out["unique"] = same & bool(fp.converged)
    out["gain"] = gain
    out["L2"] = gain >= THRESHOLDS["gain_min"]
    out["A1"] = eig_re < 0
    out["node_rate"] = eig_re * 1000
    out["node_hz"] = eig_im * 1000 / (2 * np.pi)
    out["t0"] = np.real(t[0])
    out["res_hz"] = FREQS[np.argmax(np.abs(t), axis=0)]
    out["res_ratio"] = np.abs(t).max(axis=0) / np.abs(t[0])
    for v, d in delays.items():
        rot = np.real(t[ALPHA] * np.exp(-1j * w[ALPHA] * d))
        out[f"q_v{v:g}"] = rot.max(axis=0) / np.real(t[0])
        out[f"q_hz_v{v:g}"] = FREQS[ALPHA][np.argmax(rot, axis=0)]
    return out


def wc_keys():
    return ("tau_exc", "tau_inh", "c_excexc", "c_excinh", "c_inhexc", "c_inhinh", "inh_ext")


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    df = samples()
    delays = mean_delays()
    parts = Parallel(n_jobs=10)(
        delayed(batch)(df.iloc[i : i + 80].reset_index(drop=True), delays)
        for i in range(0, len(df), 80)
    )
    res = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out)
    ok = res["A1"] & res["unique"] & res["L2"]
    print(f"{len(res)} nodes, {ok.sum()} valid")
    for v in SPEEDS:
        q = res.loc[ok, f"q_v{v:g}"]
        print(f"v {v:g}: Q > 1 in {(q > 1).sum()}, Q > 1.5 in {(q > 1.5).sum()}, max {q.max():.2f}")
