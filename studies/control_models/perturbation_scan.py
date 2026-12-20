"""Perturbation tolerance of the two control models (criteria-v1 section 5), noise-free.

Factors 0.5-1.5 (step 0.1) on each perturbable parameter, applied to all regions, the hubs and
each Yeo-7 network, at the model's point (ei_shared.control.models):
- ALN: Jei_max (I->E), Jie_max (E->I), tau_si (GABA decay), the analogues of control_v0's
  c_inhexc, c_excinh and tau_inh. The baseline hold is kept. Recorded: aln_network.response
  (state, slowest mode's growth rate and frequency, E rates).
- SL: a (damping) and f_node (frequency). Recorded: sl.growth_rate of the leading network mode.

With "fine": factors 0.75-1.25 (step 0.05) on all regions and the hubs only, to place the
perturbation sets inside the damped range.

Model-side only (no reference features). usage: python perturbation_scan.py <out_dir> [fine]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FACTORS = tuple(np.round(np.arange(0.5, 1.51, 0.1), 1))
WHERE = ("all", "hubs") + tuple(
    f"network:{n}"
    for n in ("visual", "somatomotor", "dorsal_attention", "salience_ventral_attention",
              "limbic", "frontoparietal", "default")
)  # fmt: skip
ALN_PARAMS = ("Jei_max", "Jie_max", "tau_si")
SL_PARAMS = ("a", "f_node")


def aln_one(param: str, factor: float, where: str) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    from ei_shared import aln_network as an
    from ei_shared.control import models

    nodes = None if where == "all" else where
    p = models.aln_point(perturb={param: factor}, nodes=nodes)
    r = an.response(p["c_gl"], p["signal_v"], node=p["node"], offset=p["offset"])
    r.pop("pattern", None)
    return {"model": "aln", "param": param, "factor": factor, "where": where} | r


def sl_one(param: str, factor: float, where: str) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    from ei_shared import sl
    from ei_shared.control import models

    nodes = None if where == "all" else where
    p = models.sl_point(perturb={param: factor}, nodes=nodes)
    g, hz = sl.growth_rate(p["a"], p["f_node"], p["k"], p["md_ms"], p["coupling"])
    return {"model": "sl", "param": param, "factor": factor, "where": where, "growth": g,
            "freq": hz}  # fmt: skip


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fine = sys.argv[2:] == ["fine"]
    factors = tuple(np.round(np.arange(0.75, 1.251, 0.05), 2)) if fine else FACTORS
    where = ("all", "hubs") if fine else WHERE
    jobs = [(sl_one, p, f, w) for p in SL_PARAMS for f in factors for w in where]
    jobs += [(aln_one, p, f, w) for p in ALN_PARAMS for f in factors for w in where]
    n_jobs = int(os.environ.get("SCAN_JOBS", "10"))
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(fn)(p, f, w) for fn, p, f, w in jobs)
    name = "perturbation_fine" if fine else "perturbation_scan"
    pd.DataFrame(res).to_parquet(out / f"{name}.parquet")
    print(f"{len(res)} points")
