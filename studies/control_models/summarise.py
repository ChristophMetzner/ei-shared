"""Summaries of baseline_effects.py for the model YAML files: baseline and reference effects.

Baseline: mean and SD over the 20 baseline seeds of each feature. Effects: (mean over the
perturbed seeds - baseline mean) / baseline SD, for the "half" set (all regions) on the median
over all regions and the "full" set (hubs) on the hub median, plus the network features
(alpha envelope FC, BOLD FC) in both cases; the three largest per perturbation go to the
YAML, and for ALN the mean E rate before and after (Hz).

usage: python summarise.py <out_dir>   (prints YAML; writes effects.parquet next to the runs)
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

NETWORK = ("aec_alpha_orth", "aec_alpha_raw", "bold_fc_mean", "rate_e_mean")


def summarise(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    feats = [c for c in d.columns if c.startswith(("median_", "hubs_")) or c in NETWORK]
    out, rows = {}, []
    for model, x in d.groupby("model"):
        base = x[x.set == "baseline"]
        mean, sd = base[feats].mean(), base[feats].std(ddof=1)
        rec = {"baseline": {f: [round(float(mean[f]), 4), round(float(sd[f]), 4)]
                            for f in feats if pd.notna(mean[f])}}  # fmt: skip
        for (set_name, where, param), y in x[x.set != "baseline"].groupby(
            ["set", "where", "param"]
        ):
            scope = "median_" if where == "all" else "hubs_"
            use = [f for f in feats if f.startswith(scope) or f in NETWORK]
            eff = ((y[use].mean() - mean[use]) / sd[use]).dropna()
            cond = {"model": model, "set": set_name, "where": where, "param": param}
            cond["factor"] = float(y.factor.iloc[0])
            rows += [cond | {"feature": f, "effect_sd": v} for f, v in eff.items()]
            # the mean E rate varies so little over seeds that its SD units dwarf everything
            # else: ranked without it, reported in Hz
            top = eff.drop("rate_e_mean", errors="ignore").abs().sort_values(ascending=False)
            entry = {f: round(float(eff[f]), 1) for f in top.index[:3]}
            if "rate_e_mean" in eff:
                entry["rate_e_hz"] = [round(float(mean["rate_e_mean"]), 2),
                                      round(float(y["rate_e_mean"].mean()), 2)]  # fmt: skip
            key = f"{set_name}_{where}"
            rec.setdefault("reference_effects", {}).setdefault(key, {})[param] = entry
        out[model] = rec
    return out, pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    d = pd.read_parquet(out / "baseline_effects.parquet")
    rec, eff = summarise(d)
    eff.to_parquet(out / "effects.parquet")
    print(yaml.safe_dump(rec, sort_keys=False, width=100))
