"""Fit each candidate setting to the test spectra; one row per (point, spectrum, setting)."""

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SETTINGS = {
    "fixed_2_100": ("fixed", (2, 100)),
    "knee_2_100": ("knee", (2, 100)),
    "fixed_2_45": ("fixed", (2, 45)),
    "knee_2_45": ("knee", (2, 45)),
    "fixed_30_45": ("fixed", (30, 45)),
}


def fit(f, p, mode, rng):
    from specparam import SpectralModel

    out = dict(
        offset=np.nan,
        knee=np.nan,
        exponent=np.nan,
        r2=np.nan,
        error=np.nan,
        sp_cf=np.nan,
        sp_pw=np.nan,
        n_peaks=0,
        flat_hz=np.nan,
        flat_h=np.nan,
    )
    m = SpectralModel(
        peak_width_limits=(1.0, 20.0),
        max_n_peaks=6,
        min_peak_height=0.1,
        aperiodic_mode=mode,
        verbose=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m.fit(f, p, list(rng))
        except Exception:
            return out
    try:
        ap = np.asarray(m.get_params("aperiodic"), float).ravel()
        pk = np.atleast_2d(np.asarray(m.get_params("peak"), float))
        r2, err = float(m.get_metrics("gof")), float(m.get_metrics("error"))
    except Exception:
        return out
    if not np.all(np.isfinite(ap)):
        return out
    if mode == "fixed":
        out["offset"], out["exponent"] = ap
        knee = 0.0
    else:
        out["offset"], out["knee"], out["exponent"] = ap
        knee = ap[1]
    out["r2"], out["error"] = r2, err
    pk = pk[np.all(np.isfinite(pk), axis=1)] if pk.size else pk
    if pk.size:
        out["n_peaks"] = len(pk)
        j = int(np.argmax(pk[:, 1]))
        out["sp_cf"], out["sp_pw"] = pk[j, 0], pk[j, 1]
    keep = (f >= rng[0]) & (f <= rng[1])
    ff = f[keep]
    ape = out["offset"] - np.log10(knee + ff ** out["exponent"])
    flat = np.convolve(np.log10(p[keep]) - ape, np.ones(5) / 5, mode="same")
    k = int(np.argmax(flat[2:-2])) + 2
    out["flat_hz"], out["flat_h"] = ff[k], flat[k]
    return out


def job(i, pid, f, spectra):
    rows = []
    for label, p in spectra:
        if not np.all(np.isfinite(p)):
            continue
        for name, (mode, rng) in SETTINGS.items():
            rows.append(dict(point_id=pid, spectrum=label, setting=name, **fit(f, p, mode, rng)))
    return rows


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    z = np.load(src)
    f = z["f"]
    tasks = []
    for k, pid in enumerate(z["ids"]):
        sp = [("mean", z["base"][k].mean(0))] + [(f"seed{s}", z["base"][k][s]) for s in range(3)]
        sp += [("cie_mean", z["cie"][k].mean(0)), ("cei_mean", z["cei"][k].mean(0))]
        tasks.append((k, int(pid), f, sp))
    res = Parallel(n_jobs=12, batch_size=4)(delayed(job)(*t) for t in tasks)
    pd.DataFrame([r for rs in res for r in rs]).to_parquet(out)
    print("rows", sum(len(r) for r in res))
