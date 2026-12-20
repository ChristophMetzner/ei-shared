"""Mechanism test for wc_hopf: lightly damped WC nodes (node rate > -10 /s, 16-28 Hz).

Same variants as search_wc_hopf.py (no alpha filter), node sets from screen_nodes.py.

usage: python studies/criteria_v1/search_wc_light.py <targets.json> <nodes.parquet> <out.parquet>
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import search_wc_hopf as sw
from joblib import Parallel, delayed

targets, nodes_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
if Path(__file__).resolve().parents[2] in out.parents:
    raise SystemExit("write results outside the repository (they hold target scores)")
nodes = pd.read_parquet(nodes_path)
ok = nodes[nodes.A1 & nodes.unique & nodes.L2 & (nodes.node_rate > -10)]
HET = [("none", 0.0)] + [(g, d) for g in ("pa", "hier") for d in (0.05, 0.1, 0.25)]
jobs = []
for nid, row in ok.iterrows():
    for v, (g, d), s in itertools.product((20.0, 10.0), HET, (0.05, 0.1)):
        jobs.append(
            {k: float(row[k]) for k in sw.NODE}
            | {"node_id": int(nid), "signalV": v, "gradient": g, "dI": d, "s_tau": s, "het_seed": 0}
        )
parts = out.parent / (out.stem + "_parts")
parts.mkdir(parents=True, exist_ok=True)
path = lambda p: (  # noqa: E731
    parts / f"n{p['node_id']}_v{p['signalV']:g}_{p['gradient']}_{p['dI']}_{p['s_tau']}.json"
)
todo = [p for p in jobs if not path(p).exists()]
print(len(ok), "nodes", len(jobs), "variants", flush=True)
Parallel(n_jobs=10, batch_size=1, verbose=5)(delayed(sw.one)(p, targets, path(p)) for p in todo)
pd.DataFrame([r for p in jobs for r in json.loads(path(p).read_text())]).to_parquet(out)
print("done")
