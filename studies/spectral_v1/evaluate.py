"""Score the candidate settings: peak frequency against known frequencies, aperiodic fit quality,
reliability across seeds and sensitivity to c_inhexc / c_excinh.

usage: python evaluate.py <folder> <tag>   (reads <tag>.npz, <tag>_meta.parquet, fits_<tag>.parquet)
"""

import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
S, tag = sys.argv[1], sys.argv[2]
fits = pd.read_parquet(f"{S}/fits_{tag}.parquet")
z = np.load(f"{S}/{tag}.npz")
meta = (
    pd.read_parquet(f"{S}/{tag}_meta.parquet")
    .reset_index()
    .set_index("point_id")
    .loc[z["ids"]]
    .reset_index()
)
meta["Q"] = np.pi * meta.lin_resonance_hz / meta.lin_decay_per_s
meta["truth"] = np.where(
    meta.regime == "oscillation",
    meta.osc_freq_hz,
    np.where(meta.Q >= 1, meta.lin_resonance_hz, np.nan),
)
meta["cls"] = np.select(
    [
        meta.regime == "oscillation",
        meta.Q > 4,
        meta.Q >= 1,
        (meta.lin_resonance_hz <= 0) | (meta.Q < 0.5),
    ],
    ["limit cycle", "focus Q>4", "focus Q 1-4", "no resonance"],
    "focus Q 0.5-1",
)
RANGE = {
    "fixed_2_100": (2, 100),
    "knee_2_100": (2, 100),
    "fixed_2_45": (2, 45),
    "knee_2_45": (2, 45),
    "fixed_30_45": (30, 45),
}
mean = fits[fits.spectrum == "mean"].merge(meta[["point_id", "cls", "truth"]], on="point_id")

print(f"[{tag}] {len(meta)} points:", meta.cls.value_counts().to_dict())
print("\nPeak (largest specparam peak) within max(1 Hz, 10 %) of the known frequency:")
rows = []
for s, g in mean.groupby("setting"):
    lo, hi = RANGE[s]
    r = {"setting": s}
    for c in ["limit cycle", "focus Q>4", "focus Q 1-4"]:
        t = g[(g.cls == c) & g.truth.between(lo + 2, hi - 2)]
        r[c] = (
            f"{((t.sp_cf - t.truth).abs() <= np.maximum(1, 0.1 * t.truth)).mean():.2f} (n={len(t)})"
        )
    r["peak power, no resonance: median"] = round(g[g.cls == "no resonance"].sp_pw.median(), 2)
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

print("\nAperiodic fit:")
seeds = fits[fits.spectrum.str.startswith("seed")]
rows = []
for s, g in fits.groupby("setting"):
    mm = g[g.spectrum == "mean"].set_index("point_id")
    sd = seeds[seeds.setting == s].pivot(index="point_id", columns="spectrum", values="exponent")
    within, between = sd.var(axis=1).mean(), sd.mean(axis=1).var()
    d_cie = (g[g.spectrum == "cie_mean"].set_index("point_id").exponent - mm.exponent).dropna()
    d_cei = (g[g.spectrum == "cei_mean"].set_index("point_id").exponent - mm.exponent).dropna()
    seed_sd = np.sqrt(sd.var(axis=1)).reindex(d_cie.index)
    rows.append(
        {
            "setting": s,
            "failed": round(mm.exponent.isna().mean(), 3),
            "R2 median": round(mm.r2.median(), 3),
            "R2<0.9": round((mm.r2 < 0.9).mean(), 3),
            "exponent median [10-90]": (
                f"{mm.exponent.median():.2f} "
                f"[{mm.exponent.quantile(0.1):.2f}, {mm.exponent.quantile(0.9):.2f}]"
            ),
            "seed ICC": round(between / (between + within), 3),
            "c_inhexc x0.8: steeper": round((d_cie > 0).mean(), 2),
            "|change| / seed SD": round((d_cie.abs() / seed_sd).median(), 2),
            "c_excinh x0.8: steeper": round((d_cei > 0).mean(), 2),
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
