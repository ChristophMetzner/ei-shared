"""Wider search for a working point with clear peaks and full headroom (criteria-v0).

The pilot (docs/control_criteria.md) varied c_excinh, c_inhexc, tau_inh, exc_ext and K_gl and
found that candidates with clear peaks tolerate only about -30 % of c_inhexc and c_excinh. This
search adds the parameters the pilot held at neurolib defaults: recurrent excitation (c_excexc),
recurrent inhibition (c_inhinh), the excitatory time constant (tau_exc) and a tonic drive to the
inhibitory population (inh_ext), and widens tau_inh to 60 ms.

Stages (each saved, so a rerun skips finished work):
  A  screen: H1-H3 for a scrambled Sobol sample of the space;
  B  quick headroom: noise-free H1/H2 with c_inhexc x0.5 and c_excinh x0.5, on all nodes and on the
     target set, for screen passes with a clear peak in at least half the nodes;
  C  full check (H1-H5) for stage-B passes.

usage: python studies/control_v0/wide_search.py <out-folder> [n_samples=4096]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

SPACE = {  # name: (low, high, log scale)
    "c_excinh": (5.0, 30.0, False),
    "c_inhexc": (8.0, 35.0, False),
    "tau_inh": (5.0, 60.0, True),
    "exc_ext": (0.0, 1.5, False),
    "inh_ext": (0.0, 2.0, False),
    "c_excexc": (8.0, 24.0, False),
    "c_inhinh": (0.0, 10.0, False),
    "tau_exc": (2.0, 10.0, True),
    "K_gl": (0.1, 1.2, False),
}
SIGMA_OU = 0.002
SEED = 20261216
CLEAR_SHARE = 0.5


def sample(n: int) -> pd.DataFrame:
    u = qmc.Sobol(d=len(SPACE), scramble=True, seed=SEED).random(n)
    cols = {}
    for k, (name, (lo, hi, log)) in enumerate(SPACE.items()):
        cols[name] = (
            np.exp(np.log(lo) + u[:, k] * np.log(hi / lo)) if log else lo + u[:, k] * (hi - lo)
        )
    df = pd.DataFrame(cols)
    df["sigma_ou"] = SIGMA_OU
    df.insert(0, "cand", np.arange(n))
    return df


def _cand(row) -> dict:
    return {k: float(row[k]) for k in [*SPACE, "sigma_ou"]}


def screen(row) -> dict:
    from ei_shared.control import evaluate

    r = evaluate(_cand(row), stage="screen")
    return {
        "cand": int(row["cand"]),
        **{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
    }


def quick_headroom(row) -> dict:
    from ei_shared.control import criteria as cr

    params, node = cr._split(_cand(row))
    out = {"cand": int(row["cand"])}
    ok_all = True
    for key in ("c_inhexc", "c_excinh"):
        for where, nodes in (("all", None), ("target", cr.target_nodes())):
            pn = cr.perturbed(node, params, cr.THRESHOLDS["full"], key, nodes)
            d = cr.check_dynamics(params, pn)
            ok = bool(d["stable"] and d["responsive"])
            out[f"q_{key}_{where}"] = ok
            out[f"q_{key}_{where}_why"] = (
                "ok" if ok else ("unstable" if not d["stable"] else "unresponsive")
            )
            ok_all &= ok
    out["quick_headroom"] = ok_all
    return out


def full(row) -> dict:
    from ei_shared.control import evaluate

    r = evaluate(_cand(row), stage="full")
    return {
        "cand": int(row["cand"]),
        **{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
    }


def stage(name: str, fn, rows: pd.DataFrame, out: Path) -> pd.DataFrame:
    path = out / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    res = pd.DataFrame(
        Parallel(n_jobs=-1, batch_size=4)(delayed(fn)(r) for _, r in rows.iterrows())
    )
    res.to_parquet(path)
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    cands = sample(n)
    cands.to_parquet(out / "candidates.parquet")
    a = stage("A_screen", screen, cands, out).merge(cands, on="cand")
    clear = a[a["passed"] & (a["clear_peak_share"] >= CLEAR_SHARE)]
    print(
        f"A: {len(a)} screened, {int(a['passed'].sum())} pass H1-H3, {len(clear)} with clear peaks",
        flush=True,
    )
    b = stage("B_quick_headroom", quick_headroom, clear, out).merge(cands, on="cand")
    good = b[b["quick_headroom"]]
    print(f"B: {len(good)} keep H1/H2 at c_inhexc and c_excinh x0.5", flush=True)
    c = stage("C_full", full, good, out) if len(good) else pd.DataFrame()
    if len(c):
        print(f"C: {int(c['passed'].sum())} pass all hard criteria", flush=True)
