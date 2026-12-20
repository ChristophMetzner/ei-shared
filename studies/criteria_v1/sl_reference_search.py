"""Finer search for the SL reference point (decision 2026-12-19).

After beta became report-only, the best driven-SL points (confirm_sl_het.py) trade BOLD FC
strength (F1b) against alpha peak width (F3d): closer to threshold the BOLD FC is stronger and
the peak narrower.
This fills K/k_crit 0.95-0.98 in steps of 0.01 for both gradients and frequency draws
(het_seed) 0-7, with the same node sets, thresholds and scoring as confirm_sl_het.py; points
already in its output are reused, not rerun.

usage: python studies/criteria_v1/sl_reference_search.py <targets.json> <het_confirm.parquet>
       <out.parquet outside the repo>
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from confirm_sl_het import crit, one, part_path
from joblib import Parallel, delayed

SETS = {"hier": (15.0, 1.0, 3.0), "pa": (15.0, 1.0, 3.0)}  # da, sigma_f, md_ms
HET_SEEDS = range(8)
K_FACTORS = (0.95, 0.96, 0.97, 0.98)

if __name__ == "__main__":
    targets, done, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    old = pd.read_parquet(done)
    have = {(r.gradient, int(r.het_seed), round(float(r.k_factor), 3)) for r in old.itertuples()}
    bases = [
        {"a": -5.0, "f_node": 10.0, "gradient": g, "da": da, "sigma_f": sf, "het_seed": hs}
        | {"md_ms": md, "coupling": "driven", "beta": 0.001}
        for (g, (da, sf, md)), hs in itertools.product(SETS.items(), HET_SEEDS)
    ]
    bases = Parallel(n_jobs=10)(delayed(crit)(p) for p in bases)
    print("thresholds done", flush=True)
    grid = [
        p | {"k_factor": f, "k": f * p["k_crit"]}
        for p in bases
        for f in K_FACTORS
        if (p["gradient"], p["het_seed"], f) not in have
    ]
    parts = out.parent / (out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    todo = [p for p in grid if not part_path(parts, p).exists()]
    print(f"{len(grid)} new points, {len(grid) - len(todo)} already done", flush=True)
    # 600 s at 1 kHz is ~0.8 GB of complex signal per worker: 6 workers fit in 16 GB
    Parallel(n_jobs=6, batch_size=1, verbose=5)(
        delayed(one)(p, targets, part_path(parts, p)) for p in todo
    )
    new = pd.DataFrame([json.loads(part_path(parts, p).read_text()) for p in grid])
    pd.concat([old.assign(source="het_confirm"), new.assign(source="reference_search")]).to_parquet(
        out
    )
    print(f"{len(new)} new points, {len(old) + len(new)} in total")
