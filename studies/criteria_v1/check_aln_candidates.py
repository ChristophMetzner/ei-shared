"""Robustness of lightly damped alpha ALN nodes (candidates of search_aln_alpha.py).

Per candidate:
- one-at-a-time changes of each parameter by -10 % / +10 % (state, mode frequency, damping);
- the I->E coupling J_ei scaled by 0.5-1.5 (the range the perturbation projects need);
- a noise-driven run (sigma_ou 0.01 mV/ms/sqrt(ms), 60 s): spectral peak and E-rate SD.

usage: python studies/criteria_v1/check_aln_candidates.py <candidates.parquet> <out.parquet>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PARAMS = (
    "mue_ext_mean", "mui_ext_mean", "tau_se", "tau_si", "de", "di",
    "Jee_max", "Jie_max", "Jei_max", "Jii_max", "sigmae_ext", "sigmai_ext",
)  # fmt: skip
JEI_SCALE = (0.5, 0.75, 0.9, 1.1, 1.25, 1.5)
SIGMA_OU = 0.01


def noisy(p: dict, seed: int = 1, duration_ms: float = 65000.0) -> dict:
    import aln_node as an
    from neurolib.models.aln import timeIntegration as ti
    from scipy.signal import welch

    q = dict(an._defaults())
    q.update(p)
    q.update({"duration": duration_ms, "sigma_ou": SIGMA_OU, "seed": seed})
    q["mue_ou"] = np.full(1, q["mue_ext_mean"])
    q["mui_ou"] = np.full(1, q["mui_ext_mean"])
    r = ti.timeIntegration(q)[1][0][-int(60000 / q["dt"]) :]
    x = r[:: int(round(1 / q["dt"]))]  # 1 kHz
    f, s = welch(x - x.mean(), fs=1000.0, nperseg=4000)
    band = (f >= 2) & (f <= 60)
    j = np.argmax(np.where(band, s, 0))
    half = s[j] / 2
    lo, hi = j, j
    while lo > 0 and s[lo] > half:
        lo -= 1
    while hi < len(s) - 1 and s[hi] > half:
        hi += 1
    return {"noise_peak_hz": float(f[j]), "noise_fwhm_hz": float(f[hi] - f[lo]),
            "noise_rate_sd": float(x.std()), "noise_rate_mean": float(x.mean())}  # fmt: skip


def check(cid: int, p: dict) -> list[dict]:
    import aln_node as an

    rows = [{"cand": cid, "change": "base"} | an.measure(p) | noisy(p)]
    for k in PARAMS:
        for fac in (0.9, 1.1):
            m = an.measure(dict(p, **{k: p[k] * fac}))
            rows.append({"cand": cid, "change": f"{k} x{fac}"} | m)
    for fac in JEI_SCALE:
        m = an.measure(dict(p, Jei_max=p["Jei_max"] * fac))
        rows.append({"cand": cid, "change": f"Jei_max x{fac}"} | m)
    return rows


if __name__ == "__main__":
    cands = pd.read_parquet(sys.argv[1])
    out = Path(sys.argv[2]).resolve()
    jobs = [(i, {k: float(r[k]) for k in PARAMS}) for i, r in cands.iterrows()]
    res = Parallel(n_jobs=10)(delayed(check)(i, p) for i, p in jobs)
    pd.DataFrame([row for rows in res for row in rows]).to_parquet(out)
    print(f"{len(jobs)} candidates checked")
