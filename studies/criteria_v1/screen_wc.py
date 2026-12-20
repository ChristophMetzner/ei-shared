"""criteria-v1 search, step 1: linear screen of damped Wilson-Cowan networks (Sobol sample).

usage: python studies/criteria_v1/screen_wc.py <targets.json> <out-folder outside the repo> [n_log2]
"""

import sys
import time
from pathlib import Path

import linear_score as ls
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

SEED = 20261218
RANGES = {  # name: (low, high, log scale); A2/A3 of criteria-v1
    "tau_exc": (2.0, 12.0, True),
    "tau_inh": (2.0, 25.0, True),
    "c_excexc": (1.0, 20.0, False),
    "c_excinh": (5.0, 40.0, False),
    "c_inhexc": (5.0, 60.0, False),
    "c_inhinh": (0.0, 15.0, False),
    "exc_ext": (0.0, 3.0, False),
    "inh_ext": (0.0, 2.0, False),
    "K_gl": (0.1, 20.0, True),
    "signalV": (3.0, 20.0, True),
}


def sample(n_log2: int, seed: int = SEED) -> pd.DataFrame:
    u = qmc.Sobol(len(RANGES), scramble=True, seed=seed).random_base2(n_log2)
    cols = {}
    for j, (k, (lo, hi, log)) in enumerate(RANGES.items()):
        cols[k] = (
            np.exp(np.log(lo) + u[:, j] * np.log(hi / lo)) if log else lo + u[:, j] * (hi - lo)
        )
    df = pd.DataFrame(cols)
    df.insert(0, "cand", np.arange(len(df)))
    return df


def run(rows: list[dict], targets_path: str) -> list[dict]:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t = ls.load_targets(targets_path)
    out = []
    for r in rows:
        t0 = time.perf_counter()
        try:
            m = ls.evaluate(r, t)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as err:
            m = {"error": type(err).__name__, "score": 0.0, "hard_pass": False}
        out.append({"cand": r["cand"], **m, "seconds": time.perf_counter() - t0})
    return out


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write screen results outside the repository (they hold target scores)")
    n_log2 = int(sys.argv[3]) if len(sys.argv) > 3 else 13
    out.mkdir(parents=True, exist_ok=True)
    cands = sample(n_log2)
    rows = cands.to_dict("records")
    batches = [rows[i : i + 32] for i in range(0, len(rows), 32)]
    t0 = time.perf_counter()
    res = Parallel(n_jobs=10, batch_size=1)(delayed(run)(b, targets) for b in batches)
    df = cands.merge(pd.DataFrame([r for b in res for r in b]), on="cand")
    df.to_parquet(out / "screen_wc.parquet")
    print(f"{len(df)} candidates in {time.perf_counter() - t0:.0f} s")
    for k in (
        "L1",
        "L2",
        "A1",
        "F1a",
        "F1b",
        "F2a_alpha",
        "F2a_beta",
        "F2b_alpha",
        "F2b_beta",
        "F3a",
        "F3b",
        "F3d",
        "hard_pass",
    ):
        if k in df:
            print(k, int(df[k].fillna(False).astype(bool).sum()))
