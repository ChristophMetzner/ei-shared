"""Exact delayed thresholds (wc_hopf.k_crit) for the alpha-first candidates of screen_nodes.py.

usage: python studies/criteria_v1/kcrit_nodes.py <nodes.parquet> <out.parquet>
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

Q_MIN = 1.2
HZ = (8.0, 12.5)


def one(row: dict, v: float) -> dict:
    import wc_hopf as wh

    p = dict(row, signalV=v, gradient="pa", dI=0.0, s_tau=0.0)
    k_c, hz = wh.k_crit(p)
    return dict(row, signalV=v, k_crit=k_c, mode_hz=hz)


if __name__ == "__main__":
    nodes = pd.read_parquet(sys.argv[1])
    ok = nodes[nodes.A1 & nodes.unique & nodes.L2]
    jobs = []
    for v in (20.0, 10.0):
        q, hz = ok[f"q_v{v:g}"], ok[f"q_hz_v{v:g}"]
        sel = ok[(q > Q_MIN) & hz.between(*HZ)]
        jobs += [(r, v) for r in sel.to_dict("records")]
    res = Parallel(n_jobs=10, batch_size=1)(delayed(one)(r, v) for r, v in jobs)
    out = Path(sys.argv[2]).resolve()
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} thresholds written")
