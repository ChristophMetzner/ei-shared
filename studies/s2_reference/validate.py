"""Checks of the S2 reference simulation (results in docs/s2_reference.md).

1. jitter-v0 keeps subjects valid: noise-free stable and responsive, and still so under every
   full perturbation (criteria-v0 headroom), for 60 subjects drawn with sd 0.05.
2. Reference values of the default layout (4 x 10 s after a 2 s transient): 20 unvaried controls
   (sd 0) and 30 jittered controls.
3. Cost: one subject with 5 min of BOLD (time and peak memory).

usage: python studies/s2_reference/validate.py <out-folder>
"""

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ei_shared.control import THRESHOLDS, criteria
from ei_shared.sim import build, load_subject, run_cohort, simulate_subject


def jitter_check(i: int) -> dict:
    s = load_subject({"subject_id": f"j{i}", "group": "control", "seed": 5000 + i})
    b = build(s)
    out = {"i": i, **{f"factor_{k}": v for k, v in b.factors.items()}}
    d = criteria.check_dynamics(b.params, b.node)
    out["base_ok"] = bool(d["stable"] and d["responsive"])
    out["base_min_gain"] = d["min_gain"]
    worst = np.inf
    ok = True
    for key, f in THRESHOLDS["full"].items():
        for where in ("all", "target"):
            nodes = None if where == "all" else criteria.target_nodes()
            node = criteria.perturbed(b.node, b.params, {key: f}, key, nodes)
            dd = criteria.check_dynamics(b.params, node)
            ok &= bool(dd["stable"] and dd["responsive"])
            worst = min(worst, dd["min_gain"])
    out["full_ok"] = ok
    out["full_min_gain"] = worst
    return out


def bold_cost(out: Path) -> dict:
    s = load_subject(
        {
            "subject_id": "bold",
            "group": "control",
            "seed": 77,
            "signals": {"epochs": 4, "epoch_s": 10, "bold_s": 300, "bold_discard_s": 20},
        }
    )
    tracemalloc.start()
    t0 = time.perf_counter()
    r = simulate_subject(s)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    fc = np.corrcoef(r.bold)
    iu = np.triu_indices_from(fc, 1)
    return {
        "simulated_s": r.record["simulated_s"],
        "wall_s": round(dt, 1),
        "peak_python_memory_mb": round(peak / 2**20),
        "bold_samples": r.bold.shape[1],
        "bold_fc_mean": round(float(fc[iu].mean()), 3),
        "bold_fc_sd": round(float(fc[iu].std()), 3),
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    jit = pd.DataFrame(
        Parallel(n_jobs=3, batch_size=1)(delayed(jitter_check)(i) for i in range(60))
    )
    jit.to_parquet(out / "jitter_check.parquet")
    print(
        "jitter: base ok",
        jit.base_ok.mean(),
        "full ok",
        jit.full_ok.mean(),
        "min gain",
        round(jit.full_min_gain.min(), 3),
    )
    base = {
        "cohort": "s2-baseline",
        "seed": 31,
        "common": {"variation": {"sd": 0.0}},
        "groups": [{"name": "fixed", "group": "control", "n": 20}],
    }
    run_cohort(base, out / "baseline_fixed", n_jobs=3)
    jitter = {
        "cohort": "s2-jitter",
        "seed": 32,
        "groups": [{"name": "jitter", "group": "control", "n": 30}],
    }
    run_cohort(jitter, out / "baseline_jitter", n_jobs=3)
    cost = bold_cost(out)
    pd.Series(cost).to_json(out / "bold_cost.json")
    print(cost)
