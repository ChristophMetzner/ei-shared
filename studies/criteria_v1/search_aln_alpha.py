"""Second ALN node search: lightly damped alpha, local delays up to 12 ms (decision 2026-12-18).

Two stages, same parameters as search_aln_nodes.py except de, di in 0.5/1-12 ms:

- ``sobol``: 2^14 nodes, to map how many and which settings give a lightly damped alpha mode;
- ``de``: differential evolution towards the target node (several seeds for diverse solutions):
  fixed point, rate_E 1-10 Hz, rate_I 1-60 Hz, slowest oscillatory mode at 9-11 Hz damped
  3-8 /s (margin to the limit cycle, but light enough for regional modes as in the SL model).

usage: python studies/criteria_v1/search_aln_alpha.py sobol <out.parquet>
       python studies/criteria_v1/search_aln_alpha.py de <out.parquet> [seeds]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import search_aln_nodes as sn
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution

SPACE = dict(sn.SPACE, de=(1.0, 12.0, True), di=(0.5, 12.0, True))
TARGET = {"freq": (9.0, 11.0), "damp": (-8.0, -3.0), "rate_e": (1.0, 10.0), "rate_i": (1.0, 60.0)}
NAMES = list(SPACE)


def _dist(x: float, lo: float, hi: float) -> float:
    return max(lo - x, 0.0, x - hi)


def objective_from(m: dict) -> float:
    """0 inside the target box; grows with the distance outside it (unitless)."""
    if m.get("state") != "fixed_point":
        return 20.0 + (0.0 if m.get("state") == "limit_cycle" else 5.0)
    if not np.isfinite(m.get("damp", np.nan)):
        return 15.0
    t = TARGET
    d = _dist(m["freq"], *t["freq"]) / 2.0
    d += _dist(m["damp"], *t["damp"]) / 5.0
    d += _dist(np.log10(max(m["rate_e"], 1e-6)), *np.log10(t["rate_e"])) * 3.0
    d += _dist(np.log10(max(m["rate_i"], 1e-6)), *np.log10(t["rate_i"])) * 3.0
    return float(d)


def to_params(x: np.ndarray) -> dict:
    p = {}
    for v, (name, (_, _, log)) in zip(x, SPACE.items(), strict=True):
        p[name] = float(np.exp(v)) if log else float(v)
    return p


def bounds() -> list[tuple[float, float]]:
    return [(np.log(lo), np.log(hi)) if log else (lo, hi) for lo, hi, log in SPACE.values()]


def f(x: np.ndarray) -> float:
    import aln_node as an

    try:
        return objective_from(an.measure(to_params(x)))
    except Exception:  # noqa: BLE001 - an invalid point is a bad point
        return 30.0


def run_sobol(out: Path, log2: int = 14) -> None:
    sn.SPACE = SPACE  # samples() reads the module's SPACE
    df = sn.samples(log2)
    res = pd.DataFrame(
        Parallel(n_jobs=10, batch_size=16)(delayed(sn.one)(r) for r in df.to_dict("records"))
    )
    res["objective"] = [objective_from(r) for r in res.to_dict("records")]
    res.to_parquet(out)
    print(res["state"].value_counts().to_string())
    n_box = int((res.objective == 0).sum())
    print(f"hits (pilot definition): {sn.hits(res).sum()}; in target box: {n_box}")


def run_de(out: Path, seeds: list[int]) -> None:
    # scipy's worker pool does not limit BLAS threads (joblib does): 10 workers each running a
    # multithreaded SVD oversubscribe the cores (> 10x slower). Spawned workers inherit these.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    rows = []
    for seed in seeds:
        r = differential_evolution(
            f,
            bounds(),
            popsize=12,
            maxiter=60,
            tol=0,
            seed=seed,
            init="sobol",
            workers=10,
            updating="deferred",
            polish=False,
        )
        import aln_node as an

        p = to_params(r.x)
        m = an.measure(p)
        rows.append(p | m | {"objective": float(r.fun), "seed": seed, "nfev": int(r.nfev)})
        print(
            f"seed {seed}: objective {r.fun:.3f}, {m.get('freq')} Hz, {m.get('damp')} /s",
            flush=True,
        )
    pd.DataFrame(rows).to_parquet(out)


if __name__ == "__main__":
    stage, out = sys.argv[1], Path(sys.argv[2]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if stage == "sobol":
        run_sobol(out)
    else:
        run_de(out, [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "1,2,3").split(",")])
