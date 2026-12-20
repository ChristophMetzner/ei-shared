"""ALN network with a regional gradient in J_ei (decision 2026-12-18): threshold and mode structure.

J_ei,n = J_ei * (s_lo + (s_hi - s_lo) * g_n), g_n in [0, 1] from stuart_landau.gradient ('pa':
posterior -> anterior, 'hier': Yeo-7 hierarchy; g = 1 least damped). For the chosen node the alpha
mode's damping falls from -14.6 /s (x0.96, 8.4 Hz) through -8.8 /s (x1.0, 9.6 Hz) to -2.6 /s
(x1.12, 10.6 Hz); below x0.92 the alpha mode is lost, above x1.12 the damping no longer falls.
Each region is held at its own uncoupled rate (aln_network.hold). Noise-free impulse response at
each coupling c_gl, conduction speed 10 m/s.

usage: python studies/criteria_v1/scan_aln_gradient.py <out.parquet> [variant,...]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARIANTS = {  # name: (gradient, s_lo, s_hi); None = identical regions at s_hi
    "uniform_x1.12": (None, 1.12, 1.12),
    "pa_wide": ("pa", 0.96, 1.12),
    "pa_narrow": ("pa", 1.0, 1.12),
    "hier_wide": ("hier", 0.96, 1.12),
    "hier_narrow": ("hier", 1.0, 1.12),
    # damped top (decision 2026-12-18): most resonant regions at x1.04, -5.5 /s, as SL's -5 /s
    "pa_damped_wide": ("pa", 0.96, 1.04),
    "pa_damped_narrow": ("pa", 1.0, 1.04),
    "hier_damped_wide": ("hier", 0.96, 1.04),
    "hier_damped_narrow": ("hier", 1.0, 1.04),
    # wider posterior-anterior span (decision 2026-12-19): down to x0.92, the edge of the alpha mode
    "pa_damped_wider": ("pa", 0.92, 1.04),
}
C_GL = tuple(np.round(np.arange(0.02, 0.32, 0.02), 2))
SPEED = 10.0


def node_for(variant: str) -> dict:
    import aln_network as an
    import stuart_landau as sl

    kind, lo, hi = VARIANTS[variant]
    g = np.ones(80) if kind is None else sl.gradient(kind)
    return dict(an.NODE, Jei_max=an.NODE["Jei_max"] * (lo + (hi - lo) * g))


def one(variant: str, c: float) -> dict:
    import aln_network as an

    return {"variant": variant} | an.response(c, SPEED, node=node_for(variant), held=True)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    jobs = [(v, c) for v in names for c in C_GL]
    res = Parallel(n_jobs=10)(delayed(one)(*j) for j in jobs)
    pd.DataFrame(res).to_parquet(out)
    print(f"{len(res)} points")
