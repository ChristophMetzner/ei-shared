"""Seed and noise checks of the best ALN configuration so far (decisions 2026-12-19).

pa_damped_wider (J_ei x0.92-1.04 posterior-anterior), 20 m/s, 0.95 x threshold: noise seeds 2-4 at
sigma_ou 0.01 (seed 1 is in the gradient scores), and sigma_ou 0.02 with seeds 1 and 2.
Noise check: sigma_ou 0.02 at 0.98 and 0.995 x threshold, sigma_ou 0.005 at 0.95 (seeds 1, 2).
Above: sigma_ou 0.02 at 1.1, 1.2, 1.3 x and sigma_ou 0.01 at 1.05, 1.1 x the noise-free threshold.

usage: python studies/criteria_v1/check_aln_seeds.py <targets.json> <kcrit_20.json> <out.parquet>
       [seeds|noise|above]
"""

import json
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from score_aln_gradient import one

VARIANT, SPEED = "pa_damped_wider", 20.0
RUNS = {  # (factor, seed, sigma_ou)
    "seeds": ((0.95, 2, 0.01), (0.95, 3, 0.01), (0.95, 4, 0.01), (0.95, 1, 0.02), (0.95, 2, 0.02)),
    "noise": tuple((f, s, 0.02) for f in (0.98, 0.995) for s in (1, 2))
    + ((0.95, 1, 0.005), (0.95, 2, 0.005)),
    # above the noise-free threshold (scan_aln_noisy.py: no sharp threshold under noise)
    "above": tuple((f, 1, 0.02) for f in (1.1, 1.2, 1.3))
    + tuple((f, 1, 0.01) for f in (1.05, 1.1)),
}

if __name__ == "__main__":
    targets, kcrit, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    kc = json.loads(Path(kcrit).read_text())[VARIANT]
    parts = out.with_suffix("").with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for factor, seed, sig in RUNS[sys.argv[4] if len(sys.argv) > 4 else "seeds"]:
        part = parts / f"f{factor:.3f}_seed{seed}_sigma{sig:.3f}.json"
        if not part.exists():
            jobs.append((VARIANT, factor, kc, targets, part, SPEED, seed, sig))
    Parallel(n_jobs=6)(delayed(one)(*j) for j in jobs)
    rows = [json.loads(q.read_text()) for q in sorted(parts.glob("*.json"))]
    pd.DataFrame(rows).to_parquet(out)
    print(f"{len(rows)} points")
