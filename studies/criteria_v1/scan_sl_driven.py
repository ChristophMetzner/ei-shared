"""Stuart-Landau comparator with driven coupling: scan K around the instability threshold.

For each node frequency and mean delay, k_crit (bisection on the noise-free growth rate) sets the
scale; K runs over multiples of it, a = -5 (damped nodes, A1) and beta = 0.001 as Cabral 2022.

usage: python studies/criteria_v1/scan_sl_driven.py <targets.json> <out.parquet outside the repo>
       [total_s] [beta]
"""

import itertools
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

A = -5.0
F_NODE = [10.0, 40.0]
MD_MS = [0, 3, 6, 10, 15]
K_FACTOR = [0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0]


def crit(f_node: float, md: float) -> tuple[float, float, float]:
    import stuart_landau as sl

    return (f_node, md, *sl.k_crit(A, f_node, md))


def one(p: dict, targets: str, total_s: float) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import linear_score as ls
    import stuart_landau as sl

    t = ls.load_targets(targets)
    try:
        return p | sl.score(p, t, total_s=total_s, meg_s=min(238.0, total_s))
    except Exception as err:  # noqa: BLE001 - keep the scan going, record the failure
        return p | {"error": repr(err)}


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    total_s = float(sys.argv[3]) if len(sys.argv) > 3 else 238.0
    beta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001
    pairs = list(itertools.product(F_NODE, MD_MS))
    kc = Parallel(n_jobs=10)(delayed(crit)(f, md) for f, md in pairs)
    grid = [
        {
            "a": A,
            "f_node": f,
            "md_ms": md,
            "coupling": "driven",
            "k_crit": k_c,
            "mode_hz": mode_hz,
            "k_factor": fac,
            "k": fac * k_c,
            "beta": beta,
        }
        for f, md, k_c, mode_hz in kc
        for fac in K_FACTOR
    ]
    res = Parallel(n_jobs=10, batch_size=1)(delayed(one)(p, targets, total_s) for p in grid)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points written")
