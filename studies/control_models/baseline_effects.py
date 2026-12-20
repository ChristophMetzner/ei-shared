"""Baseline and reference effects of the two control models (project defaults, 2026-12-19).

As control_v0's Step 3: the baseline is 20 seeds (2000-2019) x 120 s at the model's point; each
perturbation of the model's ``perturbations`` sets (YAML) is run one parameter at a time, the
"half" set on all regions and the "full" set on the hubs, with seeds 2000-2009. Features:
ei_shared.control.models.summary_features (spectra, alpha envelope FC, BOLD FC; model-side
only). Effects in baseline seed SDs are summarised by summarise.py.

usage: python baseline_effects.py <out_dir> [sl|aln ...]
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

DURATION_S = 120.0
BASE_SEEDS = range(2000, 2020)
PERT_SEEDS = range(2000, 2010)


def conditions(model: str) -> list[dict]:
    from ei_shared.control import models

    rec = models.load(models.SL_DEFAULT if model == "sl" else models.ALN_DEFAULT)
    out = [{"model": model, "set": "baseline", "where": "all", "param": "", "factor": 1.0,
            "seed": s} for s in BASE_SEEDS]  # fmt: skip
    for set_name, where in (("half", "all"), ("full", "hubs")):
        for param, factor in rec.get("perturbations", {}).get(set_name, {}).items():
            out += [{"model": model, "set": set_name, "where": where, "param": param,
                     "factor": float(factor), "seed": s} for s in PERT_SEEDS]  # fmt: skip
    return out


def part_path(parts: Path, c: dict) -> Path:
    return parts / f"{c['model']}_{c['set']}_{c['param'] or 'none'}_{c['where']}_{c['seed']}.json"


def one(c: dict, part: Path) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    from ei_shared.control import models

    pert = {c["param"]: c["factor"]} if c["param"] else None
    nodes = None if c["where"] == "all" else c["where"]
    run = models.sl_run if c["model"] == "sl" else models.aln_run
    r = run(DURATION_S, c["seed"], perturb=pert, nodes=nodes)
    feats = models.summary_features(r["meg"], r["bold"])
    if "rate_e" in r:
        feats["rate_e_mean"] = float(r["rate_e"].mean())
    part.write_text(json.dumps(c | feats))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    which = sys.argv[2:] or ["sl", "aln"]
    parts = out / "baseline_effects_parts"
    parts.mkdir(parents=True, exist_ok=True)
    conds = [c for m in which for c in conditions(m)]
    todo = [c for c in conds if not part_path(parts, c).exists()]
    print(f"{len(conds)} runs, {len(conds) - len(todo)} already done", flush=True)
    Parallel(n_jobs=8, batch_size=1, verbose=5)(delayed(one)(c, part_path(parts, c)) for c in todo)
    rows = [json.loads(part_path(parts, c).read_text()) for c in conds]
    pd.DataFrame(rows).to_parquet(out / "baseline_effects.parquet")
    print(f"{len(rows)} runs written")
