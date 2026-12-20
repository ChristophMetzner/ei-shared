"""Driven-coupling Stuart-Landau with regional differences: scan around the threshold.

Per node: a_n = -5 - da (1 - g_n) with g a data-free gradient (posterior->anterior or Yeo-7
sensory->transmodal, stuart_landau.gradient), f_n = 10 Hz + sigma_f xi_n (fixed random draw).
K runs over multiples of k_crit for each node set and mean delay. MEG features only; the
screen uses 120 s per point (confirm finalists at 238 s with BOLD).

usage: python studies/criteria_v1/scan_sl_het.py <targets.json> <out.parquet outside the repo>
       [meg_s]
"""

import itertools
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

HET = [("none", 0.0), ("pa", 5.0), ("pa", 15.0), ("hier", 5.0), ("hier", 15.0)]
SIGMA_F = [0.0, 1.0, 2.0]
MD_MS = [3.0, 10.0]
K_FACTOR = [0.98, 1.0, 1.1, 1.5, 2.5]


def base(grad: str, da: float, sf: float, md: float) -> dict:
    return {
        "a": -5.0,
        "f_node": 10.0,
        "gradient": grad,
        "da": da,
        "sigma_f": sf,
        "het_seed": 0,
        "md_ms": md,
        "coupling": "driven",
        "beta": 0.001,
    }


def crit(p: dict) -> dict:
    import stuart_landau as sl

    a, f = sl.node_arrays(p)
    k_c, mode_hz = sl.k_crit(a, f, p["md_ms"])
    return p | {"k_crit": k_c, "mode_hz": mode_hz}


def one(p: dict, targets: str, meg_s: float) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import linear_score as ls
    import stuart_landau as sl

    t = ls.load_targets(targets)
    try:
        return p | sl.score(p, t, total_s=meg_s, meg_s=meg_s)
    except Exception as err:  # noqa: BLE001 - keep the scan going, record the failure
        return p | {"error": repr(err)}


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    meg_s = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
    bases = [base(g, d, sf, md) for (g, d), sf, md in itertools.product(HET, SIGMA_F, MD_MS)]
    bases = Parallel(n_jobs=10)(delayed(crit)(p) for p in bases)
    print("thresholds done", flush=True)
    grid = [p | {"k_factor": fac, "k": fac * p["k_crit"]} for p in bases for fac in K_FACTOR]
    res = Parallel(n_jobs=10, batch_size=1, verbose=5)(
        delayed(one)(p, targets, meg_s) for p in grid
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points written")
