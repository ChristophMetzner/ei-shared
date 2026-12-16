"""Linear estimate of zero-lag E correlations at the noise-free fixed point, versus K_gl.

Linearises the network (delays ignored) and solves the Lyapunov equation with white noise into E
and I. Gives the size of the correlations and how far their pattern follows structure (log SC)
and neurolib's empirical HCP FC. Results in docs/s2_reference.md.

usage: python studies/s2_reference/linear_fc.py
"""

import sys

import numpy as np
import pandas as pd
from neurolib.utils.loadData import Dataset
from scipy.linalg import solve_continuous_lyapunov

from ei_shared import network
from ei_shared.control import working_point as wp

sys.stdout.reconfigure(encoding="utf-8")
params, node = wp.setup()
cmat, _ = network.connectome()
iu = np.triu_indices(80, 1)
sc = np.log10((cmat + cmat.T)[iu] + 1e-6)
emp = np.mean(Dataset("hcp").FCs, axis=0)[iu]
rs = cmat.sum(1)
print(f"Cmat row sums: median {np.median(rs):.3f} max {rs.max():.3f}")
n = 80
arr = network.node_arrays(params, node, n)
rows = []
for fac in [1, 2, 4, 8, 16, 32, 64, 128]:
    p = dict(params, K_gl=params["K_gl"] * fac, sigma_ou=0.0)
    r = network.simulate(p, node, duration_ms=3000, seed=0, init=(0.05, 0.05))
    e, i = r.exc[:, -1], r.inh[:, -1]
    settled = np.ptp(r.exc[:, -5000:], axis=1).max() < 1e-4
    K = p["K_gl"]
    xe = arr["c_excexc"] * e - arr["c_inhexc"] * i + K * cmat @ e + arr["exc_ext"]
    xi = arr["c_excinh"] * e - arr["c_inhinh"] * i + arr["inh_ext"]
    se = 1 / (1 + np.exp(-arr["a_exc"] * (xe - arr["mu_exc"])))
    si = 1 / (1 + np.exp(-arr["a_inh"] * (xi - arr["mu_inh"])))
    dse = arr["a_exc"] * se * (1 - se)
    dsi = arr["a_inh"] * si * (1 - si)
    te, ti = arr["tau_exc"], arr["tau_inh"]
    J = np.zeros((2 * n, 2 * n))
    # dE/dt = (-E + (1-E) S_e(x_e) + noise)/tau_e
    J[:n, :n] = (
        np.diag((-1 - se + (1 - e) * dse * arr["c_excexc"]) / te)
        + ((1 - e) * dse / te)[:, None] * K * cmat
    )
    J[:n, n:] = np.diag(-(1 - e) * dse * arr["c_inhexc"] / te)
    J[n:, :n] = np.diag((1 - i) * dsi * arr["c_excinh"] / ti)
    J[n:, n:] = np.diag((-1 - si - (1 - i) * dsi * arr["c_inhinh"]) / ti)
    lam = np.linalg.eigvals(J)
    mre = lam.real.max()
    # OU noise: approximate as white noise into E and I with variance ~ sigma^2 (structure only)
    Q = np.diag(np.r_[1 / te**2, 1 / ti**2])
    C = solve_continuous_lyapunov(J, -Q) if mre < 0 else np.full((2 * n, 2 * n), np.nan)
    ce = C[:n, :n]
    d = np.sqrt(np.diag(ce))
    corr = ce / np.outer(d, d)
    rows.append(
        {
            "factor": fac,
            "K_gl": round(K, 2),
            "settled": settled,
            "mean_e": e.mean(),
            "max_real_eig": mre,
            "corr_mean": np.nanmean(corr[iu]),
            "r_sc": np.corrcoef(corr[iu], sc)[0, 1] if mre < 0 else np.nan,
            "r_emp": np.corrcoef(corr[iu], emp)[0, 1] if mre < 0 else np.nan,
        }
    )
print(pd.DataFrame(rows).round(4).to_string())
