"""Grid scan of the Stuart-Landau comparator (coupling K x mean delay), scored by simulation.

usage: python studies/criteria_v1/scan_sl.py <targets.json> <out.parquet outside the repo>
       [a] [f_node] [total_s]
"""

import itertools
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

K = [0.5, 1, 2, 4, 8, 16, 32, 64]
MD_MS = [0, 3, 6, 9, 12, 15, 20]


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
    a = float(sys.argv[3]) if len(sys.argv) > 3 else -5.0
    f_node = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
    total_s = float(sys.argv[5]) if len(sys.argv) > 5 else 238.0
    grid = [
        {"a": a, "f_node": f_node, "k": k, "md_ms": md, "beta": 0.001}
        for k, md in itertools.product(K, MD_MS)
    ]
    res = Parallel(n_jobs=10, batch_size=1)(delayed(one)(p, targets, total_s) for p in grid)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points written")
