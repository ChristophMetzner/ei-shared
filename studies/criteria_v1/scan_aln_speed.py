"""Conduction speed for the x0.92-1.04 posterior-anterior ALN variant (decision 2026-12-19).

pattern_gap.py: the network mode (9.6 Hz at 20 m/s) and the posterior regions' own resonances
(about 11 Hz) do not coincide, so the 8-12 Hz envelope mixes a shared and an independent
component. This scan moves the mode with the conduction speed. Per speed: the noise-free
threshold (aln_network.threshold, to 0.001) and the mode just below it, then a held noisy run at
0.95 x threshold (sigma_ou 0.01, 238 s, syn_abs proxy) with model-side measures only:
posterior coherence in 1 Hz bins and across 8-12 Hz, the share of posterior 8-12 Hz power in
coherent bins, and pattern_gap's posterior synchrony (orthogonalised and raw AEC among
posterior pairs, phase locking, lag). Also each speed's threshold, saved for scoring.

usage: python studies/criteria_v1/scan_aln_speed.py <out.parquet> <kcrit_speed.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARIANT = "pa_damped_wider"
SPEEDS = (10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0)
SIGMA_OU, FACTOR, SECONDS = 0.01, 0.95, 238.0


def one(speed: float) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import pattern_gap as pg
    import scan_aln_gradient as sg
    import stuart_landau as sl
    from scipy.signal import csd, welch

    node = sg.node_for(VARIANT)
    kc, below = an.threshold(speed, node, lo=0.04, hi=0.5, tol=0.001)
    c = FACTOR * kc
    offset, info = an.hold(c, speed, node)
    _, s = asc.simulate(node, c, speed, offset, SIGMA_OU, 1, SECONDS, syn_s=SECONDS)
    x = s[0].astype(float) - s[1].astype(float)
    x -= x.mean(axis=1, keepdims=True)
    out = {
        "speed": speed,
        "k_crit": kc,
        "c_gl": c,
        "hold_err": info["hold_err"],
        "mode_hz": below["freq"],
        "mode_growth": below["growth"],
        "mode_pr": below["participation"],
    }
    out |= pg._posterior_sync(x)
    post = np.flatnonzero(sl.gradient("pa") >= 0.75)
    f, p = welch(x, fs=1000.0, nperseg=8000, axis=1)
    pairs = [(i, j) for k, i in enumerate(post) for j in post[k + 1 :]][::3]
    coh = np.mean(
        [
            np.abs(csd(x[i], x[j], fs=1000.0, nperseg=8000)[1]) / np.sqrt(p[i] * p[j])
            for i, j in pairs
        ],
        axis=0,
    )
    pp = p[post].mean(axis=0)
    band = (f >= 8) & (f <= 12)
    out["coh_8_12"] = float((coh[band] * pp[band]).sum() / pp[band].sum())  # power-weighted
    out["post_peak_hz"] = float(f[band][np.argmax(pp[band])])
    for lo in range(8, 13):
        b = (f >= lo) & (f < lo + 1)
        out[f"coh_{lo}_{lo + 1}Hz"] = float(coh[b].mean())
        out[f"pow_{lo}_{lo + 1}Hz"] = float(pp[b].sum() / pp[(f >= 8) & (f < 13)].sum())
    return out


if __name__ == "__main__":
    out, kfile = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    repo = Path(__file__).resolve().parents[2]
    if repo in out.parents or repo in kfile.parents:
        raise SystemExit("write results outside the repository")
    rows = Parallel(n_jobs=8)(delayed(one)(v) for v in SPEEDS)
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    kfile.write_text(json.dumps({f"{VARIANT}@{r['speed']:g}": r["k_crit"] for r in rows}, indent=1))
    print(f"{len(rows)} speeds")
