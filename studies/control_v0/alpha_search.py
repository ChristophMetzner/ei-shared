"""Focused search towards alpha (8-13 Hz) with full headroom (criteria-v0).

The wide search (wide_search.py) found clear peaks with full headroom down to 13.9 Hz, at the
upper edge of its tau_exc and c_inhexc ranges. This search samples around that frontier with
those ranges extended, and judges peaks on three pooled seeds (one seed overstates clear peaks).

Stages (each saved, so a rerun skips finished work):
  A  screen: H1-H3 (one seed) for a scrambled Sobol sample;
  P  pooled: features from 3 seeds for screen passes whose one-seed median peak is <= 16 Hz;
  B  quick headroom (noise-free, c_inhexc and c_excinh x0.5, all nodes and target set) for pooled
     candidates with a clear peak in >= half the nodes and a median peak <= 14 Hz;
  C  full check (H1-H5) for stage-B passes.

usage: python studies/control_v0/alpha_search.py <out-folder> [n_samples=2048]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

SPACE = {  # name: (low, high, log scale)
    "tau_exc": (5.0, 25.0, True),
    "tau_inh": (10.0, 60.0, True),
    "c_excexc": (6.0, 16.0, False),
    "c_excinh": (10.0, 32.0, False),
    "c_inhexc": (15.0, 55.0, False),
    "c_inhinh": (0.0, 10.0, False),
    "exc_ext": (0.8, 2.5, False),
    "inh_ext": (0.0, 1.0, False),
    "K_gl": (0.1, 1.2, False),
}
SIGMA_OU = 0.002
SEED = 20261217
SCREEN_PEAK_MAX = 16.0
PEAK_MAX = 14.0
CLEAR_SHARE = 0.5


def sample(n: int) -> pd.DataFrame:
    u = qmc.Sobol(d=len(SPACE), scramble=True, seed=SEED).random(n)
    cols = {}
    for k, (name, (lo, hi, log)) in enumerate(SPACE.items()):
        x = u[:, k]
        cols[name] = np.exp(np.log(lo) + x * np.log(hi / lo)) if log else lo + x * (hi - lo)
    df = pd.DataFrame(cols)
    df["sigma_ou"] = SIGMA_OU
    df.insert(0, "cand", np.arange(n))
    return df


def _cand(row) -> dict:
    return {k: float(row[k]) for k in [*SPACE, "sigma_ou"]}


def _flat(row, result: dict) -> dict:
    keep = {k: v for k, v in result.items() if not isinstance(v, (list, dict))}
    return {"cand": int(row["cand"]), **keep}


def screen(row) -> dict:
    from ei_shared.control import evaluate

    return _flat(row, evaluate(_cand(row), stage="screen"))


def pooled(row) -> dict:
    from ei_shared.control import criteria as cr

    params, node = cr._split(_cand(row))
    seeds = [1000 + k for k in range(cr.THRESHOLDS["n_seeds"])]
    f = cr.noisy_runs(params, node, seeds)["features"]
    clear = f["peak_power"] >= cr.THRESHOLDS["clear_peak_power"]
    return {
        "cand": int(row["cand"]),
        "pooled_peak_hz_median": float(f["peak_hz"].median()),
        "pooled_clear_share": float(clear.mean()),
        "pooled_clear_peak_hz_median": float(f.loc[clear, "peak_hz"].median())
        if clear.any()
        else np.nan,
    }


def quick_headroom(row) -> dict:
    from ei_shared.control import criteria as cr

    params, node = cr._split(_cand(row))
    out = {"cand": int(row["cand"])}
    ok_all = True
    for key in ("c_inhexc", "c_excinh"):
        for where, nodes in (("all", None), ("target", cr.target_nodes())):
            pn = cr.perturbed(node, params, cr.THRESHOLDS["full"], key, nodes)
            d = cr.check_dynamics(params, pn)
            ok = bool(d["stable"] and d["responsive"])
            why = "ok" if ok else ("unstable" if not d["stable"] else "unresponsive")
            out[f"q_{key}_{where}"] = ok
            out[f"q_{key}_{where}_why"] = why
            ok_all &= ok
    out["quick_headroom"] = ok_all
    return out


def full(row) -> dict:
    from ei_shared.control import evaluate

    return _flat(row, evaluate(_cand(row), stage="full"))


def stage(name: str, fn, rows: pd.DataFrame, out: Path) -> pd.DataFrame:
    path = out / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if rows.empty:
        return pd.DataFrame()
    jobs = (delayed(fn)(r) for _, r in rows.iterrows())
    res = pd.DataFrame(Parallel(n_jobs=-1, batch_size=4)(jobs))
    res.to_parquet(path)
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    cands = sample(n)
    cands.to_parquet(out / "candidates.parquet")
    a = stage("A_screen", screen, cands, out).merge(cands, on="cand")
    low = a[a["passed"] & (a["peak_hz_median"] <= SCREEN_PEAK_MAX)]
    print(
        f"A: {len(a)} screened, {int(a['passed'].sum())} pass H1-H3, {len(low)} peak <= 16 Hz",
        flush=True,
    )
    p = stage("P_pooled", pooled, low, out)
    if p.empty:
        sys.exit("no candidates for the pooled stage")
    p = p.merge(cands, on="cand")
    alpha = p[(p["pooled_clear_share"] >= CLEAR_SHARE) & (p["pooled_peak_hz_median"] <= PEAK_MAX)]
    print(f"P: {len(alpha)} with clear peaks (pooled) and median peak <= 14 Hz", flush=True)
    b = stage("B_quick_headroom", quick_headroom, alpha, out)
    good = b[b["quick_headroom"]].merge(cands, on="cand") if len(b) else b
    print(f"B: {len(good)} keep H1/H2 at c_inhexc and c_excinh x0.5", flush=True)
    c = stage("C_full", full, good, out)
    if len(c):
        print(f"C: {int(c['passed'].sum())} pass all hard criteria", flush=True)
    print("done", flush=True)
