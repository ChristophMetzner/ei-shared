"""Score the J_ei-graded ALN network near threshold with provisional readouts (2026-12-18).

Variants of scan_aln_gradient.py at c_gl = factor x threshold (aln_network.threshold, 10 m/s),
each region held at its own uncoupled rate, OU noise sigma_ou = 0.01 (linear regime: alpha
envelope CV ~0.5, rate SD ~0.24 Hz at rate_E ~1.8 Hz). 600 s per point: MEG features on the
first 238 s, BOLD FC over all of it (aln_score.py).

usage: python studies/criteria_v1/score_aln_gradient.py <targets.json> <kcrit.json> <out.parquet>
       [variant,...] [factor,...] [speed_m_s]
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

VARIANTS = ("pa_wide", "pa_narrow", "hier_wide", "hier_narrow")
FACTORS = (0.9, 0.95, 0.98, 0.995)
SIGMA_OU = 0.01
SPEED = 10.0
READOUT = "provisional"  # its recorded results; aln_score.score defaults to readouts v1


def one(
    variant: str,
    factor: float,
    kc: float,
    targets: str,
    part: Path,
    speed: float = SPEED,
    seed: int = 1,
    sigma_ou: float = SIGMA_OU,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import linear_score as ls
    import scan_aln_gradient as sg

    p = {"variant": variant, "factor": factor, "speed": speed, "seed": seed, "sigma_ou": sigma_ou}
    p |= {"k_crit": kc, "c_gl": factor * kc}
    try:
        node = sg.node_for(variant)
        offset, info = an.hold(p["c_gl"], speed, node)
        t = ls.load_targets(targets)
        res = (
            p
            | info
            | asc.score(node, p["c_gl"], speed, offset, sigma_ou, t, seed=seed, readout=READOUT)
        )
    except Exception as err:  # noqa: BLE001 - keep the run going, record the failure
        res = p | {"error": repr(err)}
    part.write_text(json.dumps(res))


if __name__ == "__main__":
    targets, kcrit, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    kc = json.loads(Path(kcrit).read_text())
    parts = out.with_suffix("").with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else VARIANTS
    factors = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else FACTORS
    speed = float(sys.argv[6]) if len(sys.argv) > 6 else SPEED
    jobs = []
    for v in variants:
        for f in factors:
            part = parts / f"{v}_{f:.3f}.json"
            if not part.exists():
                jobs.append((v, f, kc[v], targets, part, speed))
    Parallel(n_jobs=6)(delayed(one)(*j) for j in jobs)
    rows = [json.loads(q.read_text()) for q in sorted(parts.glob("*.json"))]
    pd.DataFrame(rows).to_parquet(out)
    print(f"{len(rows)} points")
