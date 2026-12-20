"""Best ALN working points rescored with the synaptic-current MEG proxy (decision 2026-12-19).

pa_damped_wider (J_ei x0.92-1.04 posterior-anterior), 20 m/s, held; each run scored with the MEG
proxies of aln_score.score_proxies ('rate', 'syn_abs', 'syn_net'); 600 s per run.

usage: python studies/criteria_v1/score_aln_proxy.py <targets.json> <kcrit_20.json> <out.parquet>
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

VARIANT, SPEED = "pa_damped_wider", 20.0
RUNS = ((0.95, 1, 0.01), (0.95, 2, 0.01), (0.98, 1, 0.01), (0.95, 1, 0.005))  # factor, seed, sigma


def one(factor: float, seed: int, sigma: float, kc: float, targets: str, part: Path) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import linear_score as ls
    import scan_aln_gradient as sg

    p = {"variant": VARIANT, "speed": SPEED, "factor": factor, "seed": seed, "sigma_ou": sigma}
    p |= {"k_crit": kc, "c_gl": factor * kc}
    try:
        node = sg.node_for(VARIANT)
        offset, info = an.hold(p["c_gl"], SPEED, node)
        t = ls.load_targets(targets)
        rows = [
            p | info | r for r in asc.score_proxies(node, p["c_gl"], SPEED, offset, sigma, t, seed)
        ]
    except Exception as err:  # noqa: BLE001 - keep the run going, record the failure
        rows = [p | {"error": repr(err)}]
    part.write_text(json.dumps(rows))


if __name__ == "__main__":
    targets, kcrit, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    kc = json.loads(Path(kcrit).read_text())[VARIANT]
    parts = out.with_suffix("").with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f, seed, sig in RUNS:
        part = parts / f"f{f:.3f}_seed{seed}_sigma{sig:.3f}.json"
        if not part.exists():
            jobs.append((f, seed, sig, kc, targets, part))
    Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs)
    rows = [r for q in sorted(parts.glob("*.json")) for r in json.loads(q.read_text())]
    pd.DataFrame(rows).to_parquet(out)
    print(f"{len(rows)} rows")
