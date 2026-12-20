"""control_v1, step 2: targeted search for connectivity with an alpha rhythm (linear evaluator).

Differential evolution over the screen's ranges maximises the mean zero-frequency FC subject to
the screen's tests, as penalties (evaluated as in the screen, on a 1 Hz grid for speed):
  mode "rhythm":   L1 stable, L2 responsive, L3 near-linear, L4 alpha rhythm
  mode "all":      the same plus L5 headroom (criteria-v0's full perturbations)
The objective is -log10(fc_mean) + 5 x (each failed test, graded where possible), so lower is
better and 1.0 means fc_mean = 0.1 with every test passed. Seeded from the screen's best.

usage: python studies/control_v1/optimise.py <screen.parquet> <out-folder> <mode> [maxiter]
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

# one BLAS thread per worker (set before workers start; numpy here is already loaded)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("screen", HERE / "screen.py")
scr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scr)
KEYS = list(scr.RANGES)


def to_row(x: np.ndarray) -> dict:
    row = {"cand": -1}
    for v, (k, (_lo, _hi, log)) in zip(x, scr.RANGES.items(), strict=True):
        row[k] = float(np.exp(v)) if log else float(v)
    return row


def bounds():
    return [(np.log(lo), np.log(hi)) if log else (lo, hi) for lo, hi, log in scr.RANGES.values()]


def to_x(row: dict) -> np.ndarray:
    return np.array([np.log(row[k]) if log else row[k] for k, (_, _, log) in scr.RANGES.items()])


RHYTHM_FREQS = np.arange(2.0, 30.01, 1.0)


def light(row: dict, mode: str) -> dict:
    """The screen's tests, cheaper: 1 Hz grid for the rhythm, headroom only when worth it."""
    from ei_shared.control import THRESHOLDS, criteria, linear

    params, node = scr.setup(row)
    fp = linear.fixed_point(params, node)
    out = {"L1": scr.ok_fp(fp), "L2": fp.min_gain >= THRESHOLDS["gain_min"]}
    if not (out["L1"] and out["L2"]):
        return out
    fc = linear.zero_freq_fc(params, node, fp)[scr.IU]
    out["fc_mean"] = float(fc.mean())
    sp = linear.spectra(params, node, fp, freqs_hz=RHYTHM_FREQS)
    lp = np.log10(sp.proxy)
    share = 0
    for j in range(lp.shape[1]):
        x, best, f_best = lp[:, j], 0.0, np.nan
        for k in range(1, len(RHYTHM_FREQS) - 1):
            if x[k] > x[k - 1] and x[k] >= x[k + 1] and x[k] - x[: k + 1].min() > best:
                best, f_best = x[k] - x[: k + 1].min(), RHYTHM_FREQS[k]
        band = scr.RHYTHM["band"]
        share += band[0] <= f_best <= band[1] and best >= scr.RHYTHM["prominence_min"]
    out["rhythm_share"] = share / lp.shape[1]
    out["L4"] = out["rhythm_share"] >= scr.RHYTHM["share_min"]
    out["L3"] = float(linear.sd_e(params, node, fp).max()) <= THRESHOLDS["sd_e_max"]
    if mode == "all" and out["rhythm_share"] >= 0.5:
        ok = True
        for key, f in THRESHOLDS["full"].items():
            for where in ("all", "target"):
                nodes = None if where == "all" else criteria.target_nodes()
                pfp = linear.fixed_point(
                    params, criteria.perturbed(node, params, {key: f}, key, nodes)
                )
                ok &= scr.ok_fp(pfp) and pfp.min_gain >= THRESHOLDS["gain_min"]
                if not ok:
                    break
            if not ok:
                break
        out["L5"] = bool(ok)
    else:
        out["L5"] = False
    return out


def objective(x: np.ndarray, mode: str) -> float:
    try:
        r = light(to_row(x), mode)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 50.0
    if not (r["L1"] and r["L2"]):
        return 30.0
    fc = max(r["fc_mean"], 1e-6)
    pen = 5 * (scr.RHYTHM["share_min"] - r["rhythm_share"]) if not r["L4"] else 0.0
    pen += 5.0 * (not r["L3"])
    if mode == "all":
        pen += 5.0 * (not r["L5"])
    return float(-np.log10(fc) + pen)


if __name__ == "__main__":
    screen = pd.read_parquet(sys.argv[1])
    out = Path(sys.argv[2])
    mode = sys.argv[3]
    maxiter = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    out.mkdir(parents=True, exist_ok=True)
    ok = screen[screen["L1"].fillna(False).astype(bool) & screen["L2"].fillna(False).astype(bool)]
    seeds = pd.concat(
        [
            ok[ok["L4"].fillna(False).astype(bool)],
            ok.sort_values("fc_mean", ascending=False).head(20),
            ok.sample(min(len(ok), 60), random_state=0),
        ]
    ).drop_duplicates("cand")
    init = np.array([to_x(r) for r in seeds.to_dict("records")])
    res = differential_evolution(
        objective,
        bounds(),
        args=(mode,),
        init=init,
        maxiter=maxiter,
        seed=20261218,
        workers=5,
        updating="deferred",
        polish=False,
        tol=0,
    )
    best = to_row(res.x)
    from neurolib.utils.loadData import Dataset

    final = scr.evaluate(best, np.mean(Dataset("hcp").FCs, axis=0)[scr.IU])
    pd.DataFrame([{**best, **final, "objective": res.fun, "nfev": res.nfev}]).to_parquet(
        out / f"best_{mode}.parquet"
    )
    print(mode, "objective", round(res.fun, 3), "nfev", res.nfev)
    print(pd.Series({**best, **final}).to_string())
