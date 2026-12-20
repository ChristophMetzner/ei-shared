"""Collective alpha mode of the ALN network (chosen node) vs global coupling and conduction speed.

usage: python studies/criteria_v1/scan_aln_network.py <out.parquet>
"""

import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

C_GL = (0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3)
SPEEDS = (5.0, 10.0, 20.0)  # m/s; mean fibre length 130 mm -> mean delays 26, 13, 6.5 ms


def one(c: float, v: float, held: bool) -> dict:
    import aln_network as an

    return an.response(c, v, held=held)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(c, v, h) for h in (True, False) for v in SPEEDS for c in C_GL]
    res = Parallel(n_jobs=10)(delayed(one)(*j) for j in jobs)
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points")
