"""Step 3: confirm working-point candidates with long runs, fresh seeds and finer time steps.

The search (alpha_search.py) judged candidates on 10 s runs and 1-3 seeds that also served for
selection. This script re-checks the finalists on fresh seeds (2000-2019), 60 s each, with
criteria-v0's thresholds. The confirmation rules are fixed before running:

  C1 baseline   over 20 seeds x 60 s: every seed near-linear (max SD of E <= 0.01); median node
                peak in alpha (8-13 Hz) in >= 90 % of seeds; clear peak in >= 90 % of nodes
                (median over seeds).
  C2 headroom   every full perturbation (x0.5 c_inhexc, x0.5 c_excinh, x1.5 tau_inh; all nodes and
                the 10 hubs) is stable and responsive (noise-free), and near-linear at the perturbed
                limit (max SD <= 0.02) in every seed.
  C3 detectable every half perturbation (all nodes) shifts at least one core feature of the median
                node by >= 2 baseline seed SDs (20 seeds each).
  C4 time step  at dt 0.05 and 0.025 ms the noise-free checks still hold, and the median node's peak
                (within 0.5 Hz), exponent (0.1) and relative alpha power (0.03) agree with dt 0.1
                (5 seeds; 60 s at 0.05, 30 s at 0.025, to bound memory).

usage: python studies/control_v0/confirm.py <out-folder> [cand ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from ei_shared import network
from ei_shared.control import criteria as cr
from ei_shared.signals import downsample, lfp_proxy
from ei_shared.spectral import features_from_psd, psd

HERE = Path(__file__).parent
FINALISTS = (1135, 63, 1919)
SEEDS = list(range(2000, 2020))
DURATION_S = 60.0
CORE = cr.THRESHOLDS["core_features"]
DT_CHECK = {0.05: 60.0, 0.025: 30.0}  # dt (ms) -> run length (s)
TOL = {"peak_hz": 0.5, "ap_exponent": 0.1, "relpow_alpha": 0.03}
PARAMS = [*network.NODE_PARAMS, *cr.GLOBAL_KEYS]


def candidate(cand: int) -> dict:
    row = pd.read_csv(HERE / "alpha_passing_candidates.csv").set_index("cand").loc[cand]
    return {k: float(row[k]) for k in PARAMS if k in row.index}


def conditions() -> dict[str, tuple[str | None, float, str]]:
    """name -> (parameter, factor, where)."""
    out = {"base": (None, 1.0, "all")}
    for key, f in cr.THRESHOLDS["half"].items():
        out[f"half_{key}_all"] = (key, f, "all")
    for key, f in cr.THRESHOLDS["full"].items():
        for where in ("all", "target"):
            out[f"full_{key}_{where}"] = (key, f, where)
    return out


def node_for(cand: int, cond: str, dt: float = 0.1) -> tuple[dict, dict]:
    params, node = cr._split(candidate(cand))
    params["dt"] = dt
    key, f, where = conditions()[cond]
    if key is not None:
        nodes = None if where == "all" else cr.target_nodes()
        node = cr.perturbed(node, params, {key: f}, key, nodes)
    return params, node


def dynamics(cand: int, cond: str, dt: float = 0.1) -> dict:
    params, node = node_for(cand, cond, dt)
    d = cr.check_dynamics(params, node)
    return {"cand": cand, "cond": cond, "dt": dt, **d}


def run(cand: int, cond: str, seed: int, dt: float = 0.1, duration_s: float = DURATION_S) -> dict:
    params, node = node_for(cand, cond, dt)
    t = cr.THRESHOLDS
    r = network.simulate(
        params, node, duration_ms=(duration_s + t["transient_s"]) * 1000, seed=seed
    )
    skip = int(round(t["transient_s"] * 1000 / dt))
    e, i = r.exc[:, skip:], r.inh[:, skip:]
    sd = e.std(axis=1)
    x, fs = downsample(lfp_proxy(e, i, dt), dt, 1000.0)
    del r, e, i
    f, p = psd(x, fs)
    feats = features_from_psd(f, p)
    targets = cr.target_nodes()
    out = {"cand": cand, "cond": cond, "seed": seed, "dt": dt, "duration_s": duration_s}
    out["max_sd_e"] = float(sd.max())
    out["clear_peak_share"] = float((feats["peak_power"] >= t["clear_peak_power"]).mean())
    for col in CORE:
        out[col] = float(feats[col].median())
        out[f"{col}_hubs"] = float(feats[col].iloc[targets].median())
    out["peak_hz_iqr"] = float(feats["peak_hz"].quantile(0.75) - feats["peak_hz"].quantile(0.25))
    return out


def cached(path: Path, jobs: list, n_jobs: int) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    res = pd.DataFrame(Parallel(n_jobs=n_jobs, batch_size=1)(jobs))
    res.to_parquet(path)
    return res


def effects(runs: pd.DataFrame, cond: str) -> dict:
    """Change of the median node per core feature, in baseline seed SDs, with a Welch t-test."""
    b, o = runs[runs["cond"] == "base"], runs[runs["cond"] == cond]
    out = {}
    for col in CORE:
        sd = b[col].std(ddof=1)
        out[col] = float(abs(o[col].mean() - b[col].mean()) / sd) if sd > 0 else np.inf
        out[f"{col}_p"] = float(stats.ttest_ind(o[col], b[col], equal_var=False).pvalue)
    return out


def confirm(cand: int, out: Path) -> dict:
    conds = list(conditions())
    dyn = cached(out / f"dyn_{cand}.parquet", [delayed(dynamics)(cand, c) for c in conds], 3)
    ok_dyn = {r.cond: bool(r.stable and r.responsive) for r in dyn.itertuples()}
    jobs = [delayed(run)(cand, c, s) for c in conds if ok_dyn[c] for s in SEEDS]
    runs = cached(out / f"runs_{cand}.parquet", jobs, 3)

    res: dict = {"cand": cand}
    b = runs[runs["cond"] == "base"]
    in_alpha = b["peak_hz"].between(*cr.THRESHOLDS["alpha_hz"])
    res["C1_max_sd_e"] = float(b["max_sd_e"].max())
    res["C1_share_seeds_alpha"] = float(in_alpha.mean())
    res["C1_clear_peak_share"] = float(b["clear_peak_share"].median())
    res["C1"] = bool(
        res["C1_max_sd_e"] <= cr.THRESHOLDS["sd_e_max"]
        and res["C1_share_seeds_alpha"] >= 0.9
        and res["C1_clear_peak_share"] >= 0.9
    )
    for col in [*CORE, "clear_peak_share", "peak_hz_iqr"]:
        res[f"base_{col}_mean"] = float(b[col].mean())
        res[f"base_{col}_sd"] = float(b[col].std(ddof=1))

    c2 = True
    for c in (c for c in conds if c.startswith("full_")):
        r = runs[runs["cond"] == c]
        sd = float(r["max_sd_e"].max()) if len(r) else np.nan
        ok = ok_dyn[c] and sd <= cr.THRESHOLDS["sd_e_max_perturbed"]
        res[f"C2_{c}"] = bool(ok)
        res[f"C2_{c}_max_sd_e"] = sd
        c2 &= ok
    res["C2"] = bool(c2)

    c3 = True
    for c in (c for c in conds if c.startswith("half_")):
        if not ok_dyn[c]:
            res[f"C3_{c}"] = False
            c3 = False
            continue
        eff = effects(runs, c)
        best = max(CORE, key=eff.get)
        res[f"C3_{c}"] = bool(eff[best] >= cr.THRESHOLDS["effect_min"])
        res[f"C3_{c}_best"] = f"{best} {eff[best]:.1f} SD (p {eff[best + '_p']:.1e})"
        for col in CORE:
            res[f"eff_{c}_{col}"] = eff[col]
        c3 &= res[f"C3_{c}"]
    for c in (c for c in conds if c.startswith("full_") and ok_dyn[c]):
        eff = effects(runs, c)
        for col in CORE:
            res[f"eff_{c}_{col}"] = eff[col]
    res["C3"] = bool(c3)

    dt_dyn = cached(
        out / f"dtdyn_{cand}.parquet", [delayed(dynamics)(cand, "base", dt) for dt in DT_CHECK], 2
    )
    dt_runs = cached(
        out / f"dtruns_{cand}.parquet",
        [delayed(run)(cand, "base", s, dt, d) for dt, d in DT_CHECK.items() for s in SEEDS[:5]],
        1,
    )
    ref = b[b["seed"].isin(SEEDS[:5])]
    c4 = bool(dt_dyn["stable"].all() and dt_dyn["responsive"].all())
    for dt in DT_CHECK:
        r = dt_runs[dt_runs["dt"] == dt]
        c4 &= bool(r["max_sd_e"].max() <= cr.THRESHOLDS["sd_e_max"])
        for col, tol in TOL.items():
            diff = float(r[col].mean() - ref[col].mean())
            res[f"C4_dt{dt}_{col}_diff"] = diff
            c4 &= abs(diff) <= tol
        res[f"C4_dt{dt}_clear_peak_share"] = float(r["clear_peak_share"].median())
    res["C4"] = c4
    res["confirmed"] = bool(res["C1"] and res["C2"] and res["C3"] and res["C4"])
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cands = [int(c) for c in sys.argv[2:]] or list(FINALISTS)
    rows = []
    for cand in cands:
        r = confirm(cand, out)
        rows.append(r)
        print(
            f"cand {cand}: C1 {r['C1']} C2 {r['C2']} C3 {r['C3']} C4 {r['C4']} -> "
            f"confirmed {r['confirmed']}",
            flush=True,
        )
    pd.DataFrame(rows).to_parquet(out / "confirm_summary.parquet")
    print("done", flush=True)
