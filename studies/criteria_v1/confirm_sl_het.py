"""Confirm the best heterogeneous driven-SL points: other frequency draws, full length, BOLD.

For the node sets that scored best in scan_sl_het.py, repeat with several frequency draws
(het_seed) and K/k_crit just below threshold (k_crit to 0.2 %), 600 s per point: MEG features on
the first 238 s (as the reference recordings), BOLD FC from the amplitude over all of it.

usage: python studies/criteria_v1/confirm_sl_het.py <targets.json> <out.parquet outside the repo>
"""

import itertools
import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

SETS = [("hier", 15.0, 1.0, 3.0), ("pa", 15.0, 1.0, 3.0)]
HET_SEEDS = [0, 1, 2, 3, 4]
K_FACTOR = {"hier": [0.9, 0.95, 0.98, 1.0], "pa": [0.95, 0.98]}


def crit(p: dict) -> dict:
    import stuart_landau as sl

    a, f = sl.node_arrays(p)
    k_c, mode_hz = sl.k_crit(a, f, p["md_ms"], tol=0.002)
    return p | {"k_crit": k_c, "mode_hz": mode_hz}


def one(p: dict, targets: str, part: Path) -> None:
    """Score one point and write it to its own JSON file (a crash loses only running points)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import linear_score as ls
    import stuart_landau as sl

    t = ls.load_targets(targets)
    try:
        res = p | sl.score(p, t, total_s=600.0, meg_s=238.0)
    except Exception as err:  # noqa: BLE001 - keep the run going, record the failure
        res = p | {"error": repr(err)}
    part.write_text(json.dumps(res))


def part_path(parts: Path, p: dict) -> Path:
    return parts / f"{p['gradient']}_h{p['het_seed']}_k{p['k_factor']:.3f}.json"


if __name__ == "__main__":
    targets, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    bases = [
        {
            "a": -5.0,
            "f_node": 10.0,
            "gradient": g,
            "da": da,
            "sigma_f": sf,
            "het_seed": hs,
            "md_ms": md,
            "coupling": "driven",
            "beta": 0.001,
        }
        for (g, da, sf, md), hs in itertools.product(SETS, HET_SEEDS)
    ]
    bases = Parallel(n_jobs=10)(delayed(crit)(p) for p in bases)
    print("thresholds done", flush=True)
    grid = [
        p | {"k_factor": fac, "k": fac * p["k_crit"]}
        for p in bases
        for fac in K_FACTOR[p["gradient"]]
    ]
    parts = out.parent / (out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    todo = [p for p in grid if not part_path(parts, p).exists()]  # resume after a crash
    print(f"{len(grid) - len(todo)} points already done", flush=True)
    # 600 s at 1 kHz is ~0.8 GB of complex signal per worker: 6 workers fit in 16 GB
    Parallel(n_jobs=6, batch_size=1, verbose=5)(
        delayed(one)(p, targets, part_path(parts, p)) for p in todo
    )
    res = [json.loads(part_path(parts, p).read_text()) for p in grid]
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points written")
