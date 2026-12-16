"""Test spectra for choosing the spectral settings (step 0).

Single node: valid D1 points, stratified by regime and tau_inh, 3 seeds x 10 s at
sigma_ou 0.01, with ground truth (limit-cycle frequency, or eigenvalues of the focus).
Perturbations: the same point with c_inhexc x0.8 and c_excinh x0.8 (kept if still valid).
All spectra: Welch, 2 s Hann windows, 50 % overlap, of the LFP proxy at 1 kHz.
"""

import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch

OUT = sys.argv[1]  # e.g. out/low.npz; metadata goes next to it as low_meta.parquet
SEEDS = [11, 12, 13]

SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01


def psds(params, sigma=None, dur=10.0, trans=1.0):
    from ei_shared.atlas.dynamics import simulate_node
    from ei_shared.signals import downsample, lfp_proxy

    sigma = SIGMA if sigma is None else sigma
    out = []
    for s in SEEDS:
        e, i = simulate_node(params, dur + trans, 0.1, seed=s, sigma_ou=sigma)
        x, fs = downsample(lfp_proxy(e, i, 0.1)[int(trans * 1e4) :], 0.1, 1000.0)
        f, p = welch(x, fs=fs, nperseg=2000)
        out.append(p)
    return f, np.array(out)


def job(row):
    from ei_shared.atlas import classify

    base = {k: float(row[k]) for k in ["c_excinh", "c_inhexc", "tau_inh", "exc_ext"]}
    f, p0 = psds(base)
    res = {"base": p0}
    for name, key in [("cie08", "c_inhexc"), ("cei08", "c_excinh")]:
        q = dict(base)
        q[key] *= 0.8
        c = classify(q)
        if c["regime"] in ("fixed_point", "oscillation") and c["regime"] == row["regime"]:
            res[name] = psds(q)[1]
    return int(row["point_id"]), f, res


from ei_shared import atlas  # noqa: E402

d, _ = atlas.load()
v = d[d.valid].copy()
rng = np.random.default_rng(7)
pick = pd.concat(
    [
        g.sample(min(len(g), 30), random_state=int(rng.integers(1e9)))
        for _, g in v.groupby(["regime", "tau_inh"])
    ]
)
res = Parallel(n_jobs=12)(delayed(job)(r) for _, r in pick.iterrows())
f = res[0][1]
ids = [r[0] for r in res]
np.savez_compressed(
    OUT,
    f=f,
    ids=np.array(ids),
    base=np.array([r[2]["base"] for r in res]),
    cie=np.array([r[2].get("cie08", np.full((3, f.size), np.nan)) for r in res]),
    cei=np.array([r[2].get("cei08", np.full((3, f.size), np.nan)) for r in res]),
)
pick.set_index("point_id").loc[ids].to_parquet(OUT.replace(".npz", "_meta.parquet"))
print(len(ids), "points;", pick.regime.value_counts().to_dict())
