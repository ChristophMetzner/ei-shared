"""criteria-v1 search, step 2: differential evolution on the linear scores of damped WC networks.

The objective (minimised) adds the shortfalls that the screen found binding:
- F2b: decades by which the mean orthogonalised AEC (alpha and beta) lies below the data's p05;
- F1: shortfall of the BOLD pattern r below 0.40 and of the mean FC below the HCP range;
- F3a: distance of the posterior alpha frequency from the data's range (per Hz), missing peaks;
- validity: L1/L2/A1 must hold, and SD(E) <= 0.01 (H3) keeps the network in its linear regime.
F3b (alpha topography) is left out: homogeneous nodes cannot produce it (see docs/control_v2.md).

usage: python studies/criteria_v1/optimise_wc.py <targets.json> <out-folder outside the repo>
       [maxiter] [seed]
"""

import json
import os
import sys
import time
from pathlib import Path

import linear_score as ls
import numpy as np
from scipy.optimize import differential_evolution
from screen_wc import RANGES

_T: dict = {}
NAMES = list(RANGES)


def to_row(x: np.ndarray) -> dict:
    row = {}
    for k, v in zip(NAMES, x, strict=True):
        row[k] = float(np.exp(v)) if RANGES[k][2] else float(v)
    return row


def bounds() -> list[tuple[float, float]]:
    return [(np.log(lo), np.log(hi)) if log else (lo, hi) for lo, hi, log in RANGES.values()]


def objective_parts(m: dict, t: dict) -> dict:
    if not (m.get("L1") and m.get("L2") and m.get("A1")):
        return {"total": 100.0 + 100.0 * max(0.0, m.get("max_real_eig", 1.0))}
    f2 = t["f2"]["bands"]
    f3 = t["f3"]
    d_f2 = float(
        np.mean(
            [
                max(
                    0.0,
                    np.log10(f2[b]["orth"]["mean_fc"]["p05"])
                    - np.log10(max(m[f"f2_{b}_mean"], 1e-9)),
                )
                for b in ls.F2_BANDS
            ]
        )
    )
    d_f1 = (
        max(0.0, 0.40 - m["f1_r"]) / 0.40
        + max(0.0, 0.235 - m["f1_mean"], m["f1_mean"] - 0.491) / 0.235
    )
    a = m["alpha_hz"]
    lo, hi = f3["alpha_hz"]["p05"], f3["alpha_hz"]["p95"]
    d_f3 = (max(0.0, lo - a, a - hi) if np.isfinite(a) else 3.0) + (1.0 - m["alpha_share"])
    d_sd = max(0.0, m["max_sd_e"] - 0.01) / 0.01
    return {
        "total": d_f2 + d_f1 + d_f3 + d_sd,
        "d_f2": d_f2,
        "d_f1": d_f1,
        "d_f3": d_f3,
        "d_sd": d_sd,
    }


def f(x: np.ndarray, targets: str) -> float:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if "t" not in _T:
        _T["t"] = ls.load_targets(targets)
    try:
        m = ls.evaluate(to_row(x), _T["t"])
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, KeyError):
        return 200.0
    return objective_parts(m, _T["t"])["total"]


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    log = []

    def cb(intermediate_result):
        r = intermediate_result
        log.append(
            {
                "gen": len(log) + 1,
                "best": float(r.fun),
                "x": to_row(r.x),
                "s": time.perf_counter() - t0,
            }
        )
        print(f"gen {len(log):3d}  best {r.fun:.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
        (out / "optimise_wc_log.json").write_text(json.dumps(log, indent=1))

    res = differential_evolution(
        f,
        bounds(),
        args=(targets,),
        popsize=10,
        maxiter=maxiter,
        init="sobol",
        seed=seed,
        polish=False,
        updating="deferred",
        workers=10,
        tol=0,
        callback=cb,
    )
    t = ls.load_targets(targets)
    best = to_row(res.x)
    m = ls.evaluate(best, t)
    summary = {
        "params": best,
        "objective": objective_parts(m, t),
        "metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating, bool, np.bool_)) else None)
            for k, v in m.items()
        },
    }
    (out / "optimise_wc_best.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["objective"], indent=1))
