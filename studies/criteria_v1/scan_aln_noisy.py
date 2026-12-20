"""Threshold under noise for the x0.92-1.04 posterior-anterior variant at 20 m/s (2026-12-19).

The noise-check showed that input fluctuations damp the collective mode, so the noise-free
threshold is not the threshold under noise. This scan runs the held network with OU noise at
c_gl = factor x noise-free threshold, factors 0.95-1.3, sigma_ou 0.01 and 0.02, 120 s each, and
reports model-side indicators of a sustained oscillation (no targets used):
- env_cv_post: CV of the 8-12 Hz Hilbert envelope, mean over posterior regions (g >= 0.75); about
  0.52 for a noise-driven linear resonance, lower once an oscillation is sustained;
- fwhm_post: width of the posterior mean spectrum's 8-13 Hz peak (20 s Welch windows);
- alpha_sd_post: SD of the 8-12 Hz band-passed rate, posterior mean (Hz);
- env_corr_mean: mean pairwise correlation of the raw 8-12 Hz envelopes, all regions;
- the noise-free response (state, growth) at the same coupling, for reference.

usage: python studies/criteria_v1/scan_aln_noisy.py <kcrit_20.json> <out.parquet>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARIANT, SPEED, BAND = "pa_damped_wider", 20.0, (8.0, 12.0)
FACTORS = (0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3)
SIGMAS = (0.01, 0.02)
SECONDS = 120.0


def one(factor: float, sigma: float, kc: float) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import scan_aln_gradient as sg
    import stuart_landau as sl
    from scipy.signal import butter, sosfiltfilt, welch

    node, c = sg.node_for(VARIANT), factor * kc
    offset, info = an.hold(c, SPEED, node)
    nf = an.response(c, SPEED, node=node, held=True)
    e = asc.simulate(node, c, SPEED, offset, sigma, 1, SECONDS).astype(float)
    rate_mean = float(e.mean())
    e -= e.mean(axis=1, keepdims=True)
    post = sl.gradient("pa") >= 0.75
    env = asc.alpha_envelope(e, BAND).astype(float)
    sos = butter(4, BAND, btype="bandpass", fs=asc.FS_OUT, output="sos")
    xa = sosfiltfilt(sos, e, axis=1)
    f, p = welch(e[post], fs=asc.FS_OUT, nperseg=20000, axis=1)
    pm = p.mean(0)
    band = (f >= 8) & (f <= 13)
    k = int(np.flatnonzero(band)[np.argmax(pm[band])])
    above = pm >= pm[k] / 2
    lo, hi = k, k
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(f) - 1 and above[hi + 1]:
        hi += 1
    cc = np.corrcoef(env)
    iu = np.triu_indices(len(env), 1)
    return {
        "factor": factor,
        "sigma_ou": sigma,
        "c_gl": c,
        "hold_err": info["hold_err"],
        "nf_state": nf["state"],
        "nf_growth": nf.get("growth", np.nan),
        "nf_freq": nf.get("freq", np.nan),
        "rate_e_mean": rate_mean,
        "rate_sd": float(e.std(axis=1).mean()),
        "alpha_sd_post": float(xa[post].std(axis=1).mean()),
        "env_cv_post": float((env[post].std(axis=1) / env[post].mean(axis=1)).mean()),
        "peak_hz_post": float(f[k]),
        "fwhm_post": float(f[hi] - f[lo]),
        "env_corr_mean": float(cc[iu].mean()),
    }


if __name__ == "__main__":
    kcrit, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository")
    kc = json.loads(Path(kcrit).read_text())[VARIANT]
    jobs = [(f, s, kc) for s in SIGMAS for f in FACTORS]
    rows = Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs)
    pd.DataFrame(rows).to_parquet(out)
    print(f"{len(rows)} points")
