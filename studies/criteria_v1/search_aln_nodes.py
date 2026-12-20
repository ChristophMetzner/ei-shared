"""First search for lightly damped single ALN nodes (draft, 2026-12-18).

Goal: nodes at a stable fixed point whose slowest oscillatory mode is in the alpha band and
lightly damped (the SL comparator worked with a = -5 /s, i.e. a ~1.6 Hz wide resonance), at
plausible rates. Sobol sample over the parameters neurolib's ALN exposes without recomputing its
lookup tables (neuron parameters C, gL, ... stay at the defaults); no adaptation yet (a = b = 0).
Each node: aln_node.measure (noise-free impulse response, ~0.5 s).

usage: python studies/criteria_v1/search_aln_nodes.py <out.parquet> [log2 samples]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

SEED = 20261218
SPACE = {  # name: (low, high, log); defaults of neurolib in comments
    "mue_ext_mean": (0.0, 4.0, False),  # 0.4 mV/ms, Cakan & Obermayer 2020 state space 0-4
    "mui_ext_mean": (0.0, 4.0, False),  # 0.3
    "tau_se": (1.5, 5.0, True),  # 2 ms, AMPA
    "tau_si": (3.0, 25.0, True),  # 5 ms, GABA_A (fast to slow)
    "de": (1.0, 8.0, True),  # 4 ms, local E delay
    "di": (0.5, 8.0, True),  # 2 ms, local I delay
    "Jee_max": (1.0, 4.0, False),  # 2.43 mV/ms
    "Jie_max": (1.0, 4.0, False),  # 2.60
    "Jei_max": (-6.0, -1.0, False),  # -3.3
    "Jii_max": (-3.0, -0.5, False),  # -1.64
    "sigmae_ext": (1.0, 3.0, False),  # 1.5 mV/sqrt(ms)
    "sigmai_ext": (1.0, 3.0, False),  # 1.5
}
# what counts as a hit (reported, not used to sample)
LIGHT = {"damp_min": -15.0, "freq": (7.0, 14.0), "rate_e": (0.5, 20.0)}


def samples(log2: int) -> pd.DataFrame:
    u = qmc.Sobol(len(SPACE), seed=SEED).random_base2(log2)
    cols = {}
    for j, (name, (lo, hi, log)) in enumerate(SPACE.items()):
        x = u[:, j]
        cols[name] = np.exp(np.log(lo) + x * np.log(hi / lo)) if log else lo + x * (hi - lo)
    return pd.DataFrame(cols)


def one(p: dict) -> dict:
    import aln_node as an

    try:
        return p | an.measure(p)
    except Exception as err:  # noqa: BLE001 - keep the search going, record the failure
        return p | {"state": "error", "error": repr(err)}


def hits(df: pd.DataFrame) -> pd.Series:
    return (
        (df["state"] == "fixed_point")
        & (df["damp"] > LIGHT["damp_min"])
        & df["freq"].between(*LIGHT["freq"])
        & df["rate_e"].between(*LIGHT["rate_e"])
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    log2 = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    df = samples(log2)
    res = pd.DataFrame(
        Parallel(n_jobs=10, batch_size=16, verbose=2)(
            delayed(one)(r) for r in df.to_dict("records")
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out)
    print(res["state"].value_counts().to_string())
    fp = res[(res["state"] == "fixed_point") & res["rate_e"].between(*LIGHT["rate_e"])]
    n_osc = fp["damp"].notna().sum()
    print(f"fixed points at 0.5-20 Hz: {len(fp)}; with an oscillatory mode: {n_osc}")
    print(f"lightly damped alpha nodes: {hits(res).sum()}")
