"""Damped WC near the oscillatory threshold with regional differences: linear search.

Node sets: the alpha-crossing candidates of kcrit_nodes.py (crossing at 8.5-12.5 Hz). For each,
regional differences (wc_hopf.node_set: input gradient dI along `pa` or `hier`, spread s_tau of
tau_inh), the delayed threshold k_crit of that network, and the linear criteria-v1 features at
K = 0.9, 0.95, 0.98 k_crit. One JSON file per node set and variant (resumable).

usage: python studies/criteria_v1/search_wc_hopf.py <targets.json> <kcrit.parquet> <out.parquet>
"""

import itertools
import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

HZ = (8.5, 12.5)
HET = [("none", 0.0)] + [(g, d) for g in ("pa", "hier") for d in (0.1, 0.25, 0.5)]
S_TAU = [0.0, 0.1, 0.2]
K_FACTOR = [0.9, 0.95, 0.98]
NODE = ("tau_exc", "tau_inh", "c_excexc", "c_excinh", "c_inhexc", "c_inhinh", "I0", "inh_ext")


def one(p: dict, targets: str, part: Path) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import linear_score as ls
    import numpy as np
    import wc_hopf as wh

    t = ls.load_targets(targets)
    rows = []
    try:
        k_c, mode_hz = wh.k_crit(p)
        for fac in K_FACTOR:
            base = p | {"k_crit": k_c, "mode_hz": mode_hz, "k_factor": fac}
            if not np.isfinite(k_c):
                rows.append(base)
                continue
            rows.append(base | wh.evaluate(p, fac * k_c, t))
    except Exception as err:  # noqa: BLE001 - keep the search going, record the failure
        rows.append(p | {"error": repr(err)})
    part.write_text(json.dumps(rows))


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    kc = pd.read_parquet(sys.argv[2])
    sel = kc[kc.mode_hz.between(*HZ)].reset_index(drop=True)
    jobs = []
    for i, row in sel.iterrows():
        for (g, d), s in itertools.product(HET, S_TAU):
            p = {k: float(row[k]) for k in NODE} | {
                "node_id": int(i),
                "signalV": float(row["signalV"]),
                "gradient": g,
                "dI": d,
                "s_tau": s,
                "het_seed": 0,
            }
            jobs.append(p)
    parts = out.parent / (out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    path = lambda p: parts / f"n{p['node_id']}_{p['gradient']}_{p['dI']}_{p['s_tau']}.json"  # noqa: E731
    todo = [p for p in jobs if not path(p).exists()]
    print(f"{len(sel)} node sets, {len(jobs)} variants, {len(jobs) - len(todo)} done", flush=True)
    Parallel(n_jobs=10, batch_size=1, verbose=5)(delayed(one)(p, targets, path(p)) for p in todo)
    res = [r for p in jobs for r in json.loads(path(p).read_text())]
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} rows written")
