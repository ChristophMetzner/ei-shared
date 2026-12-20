"""Third ALN node search: lightly damped alpha nodes that stay so under small changes (2026-12-18).

The second search (search_aln_alpha.py) found 9-11 Hz nodes damped ~5 /s, but within 10 % of the
E-I Hopf boundary. Here the objective adds a robustness term:

    objective = base + W_ROB * rob

- base: distance to the target box of search_aln_alpha (fixed point, 9-11 Hz, -8...-3 /s,
  rate_E 1-10 Hz, rate_I 1-60 Hz);
- rob: mean over 12 variants (inputs mue/mui and couplings Jee, Jie, Jei, Jii each moved down and
  up) of a penalty in [0, 1]: 1 if the variant is not a fixed point, else the distance to a wider
  box (8-12.5 Hz, -15...-1 /s, rate_E 0.5-20 Hz), capped at 1.
  Couplings move by +-5 %; inputs by +-5 % but at least +-0.05 mV/ms (a relative change of a
  near-zero input would test nothing).

The variants are measured only when base < BASE_GATE (otherwise rob is taken as 1), so far points
cost one node measurement. The initial population mixes earlier candidates (second search) with
Sobol points.

The lower limit of rate_E in the target box is ALN_RATE_E_MIN (Hz, default 1; environment
variable, so that the spawned workers see it too). With ALN_RATE_I_GE_E=1 the base distance also
grows with 3 * log10(rate_E / rate_I) when rate_I < rate_E (interneurons not slower than E).

usage: python studies/criteria_v1/search_aln_robust.py <out.parquet> <known.parquet[,more]>
       <alpha_sobol.parquet> [seeds]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import search_aln_alpha as sa
from scipy.optimize import differential_evolution
from scipy.stats import qmc

RATE_E_MIN = float(os.environ.get("ALN_RATE_E_MIN", "1.0"))
sa.TARGET = dict(sa.TARGET, rate_e=(RATE_E_MIN, sa.TARGET["rate_e"][1]))
RATE_I_GE_E = os.environ.get("ALN_RATE_I_GE_E", "0") == "1"
ROBUST_KEYS = ("mue_ext_mean", "mui_ext_mean", "Jee_max", "Jie_max", "Jei_max", "Jii_max")
REL, ABS_INPUT = 0.05, 0.05
WIDE = {"freq": (8.0, 12.5), "damp": (-15.0, -1.0), "rate_e": (0.5, 20.0)}
W_ROB, BASE_GATE = 3.0, 1.0
POP, MAXITER, N_KNOWN = 64, 60, 20


def variants(p: dict) -> list[tuple[str, dict]]:
    out = []
    for k in ROBUST_KEYS:
        step = abs(p[k]) * REL
        if k.endswith("_ext_mean"):
            step = max(step, ABS_INPUT)
        for sign, tag in ((-1, "-"), (1, "+")):
            out.append((f"{k}{tag}", dict(p, **{k: p[k] + sign * step})))
    return out


def variant_penalty(m: dict) -> float:
    if m.get("state") != "fixed_point" or not np.isfinite(m.get("damp", np.nan)):
        return 1.0
    d = sa._dist(m["freq"], *WIDE["freq"]) / 2.0
    d += sa._dist(m["damp"], *WIDE["damp"]) / 5.0
    d += sa._dist(np.log10(max(m["rate_e"], 1e-6)), *np.log10(WIDE["rate_e"])) * 3.0
    return float(min(d, 1.0))


def evaluate(p: dict, gate: bool = True) -> dict:
    """Base measurement, robustness term and objective of one node."""
    import aln_node as an

    m = an.measure(p)
    base = sa.objective_from(m)
    if RATE_I_GE_E and m.get("state") == "fixed_point":
        base += 3.0 * max(np.log10(max(m["rate_e"], 1e-6) / max(m["rate_i"], 1e-6)), 0.0)
    out = {"base": base, **{f"m_{k}": v for k, v in m.items()}}
    if gate and base >= BASE_GATE:
        return out | {"rob": 1.0, "objective": base + W_ROB}
    pens, damps, freqs = [], [], []
    for tag, q in variants(p):
        mv = an.measure(q)
        pens.append(variant_penalty(mv))
        damps.append(mv.get("damp", np.nan) if mv.get("state") == "fixed_point" else np.nan)
        freqs.append(mv.get("freq", np.nan) if mv.get("state") == "fixed_point" else np.nan)
        out[f"v_{tag}"] = mv.get("state")
    rob = float(np.mean(pens))
    out |= {
        "rob": rob,
        "n_fixed": int(np.isfinite(damps).sum()),
        "v_damp_min": float(np.nanmin(damps)) if np.isfinite(damps).any() else np.nan,
        "v_damp_max": float(np.nanmax(damps)) if np.isfinite(damps).any() else np.nan,
        "v_freq_min": float(np.nanmin(freqs)) if np.isfinite(freqs).any() else np.nan,
        "v_freq_max": float(np.nanmax(freqs)) if np.isfinite(freqs).any() else np.nan,
    }
    return out | {"objective": base + W_ROB * rob}


def f(x: np.ndarray) -> float:
    try:
        return evaluate(sa.to_params(x))["objective"]
    except Exception:  # noqa: BLE001 - an invalid point is a bad point
        return 40.0


def to_x(p: dict) -> np.ndarray:
    x = [np.log(p[k]) if log else p[k] for k, (_, _, log) in sa.SPACE.items()]
    lo, hi = np.array(sa.bounds()).T
    return np.clip(np.array(x, dtype=float), lo, hi)


def initial_population(known: pd.DataFrame, seed: int) -> np.ndarray:
    lo, hi = np.array(sa.bounds()).T
    u = qmc.Sobol(len(lo), seed=seed).random(POP - len(known))
    rand = lo + u * (hi - lo)
    kn = np.array([to_x(r) for r in known.to_dict("records")])
    return np.vstack([kn, rand])


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    de_prev = pd.concat([pd.read_parquet(f) for f in sys.argv[2].split(",")], ignore_index=True)
    sobol = pd.read_parquet(sys.argv[3])
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "1,2,3").split(",")]
    names = list(sa.SPACE)
    known = pd.concat([de_prev[names], sobol.nsmallest(N_KNOWN - len(de_prev), "objective")[names]])
    # scipy's worker pool does not limit BLAS threads; spawned workers inherit these
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    rows = []
    for seed in seeds:
        r = differential_evolution(
            f, sa.bounds(), maxiter=MAXITER, tol=0, seed=seed,
            init=initial_population(known, seed), workers=10, updating="deferred", polish=False,
        )  # fmt: skip
        p = sa.to_params(r.x)
        ev = evaluate(p, gate=False)
        rows.append(p | ev | {"seed": seed, "nfev": int(r.nfev), "de_fun": float(r.fun)})
        print(
            f"seed {seed}: objective {ev['objective']:.3f} (base {ev['base']:.3f}, rob "
            f"{ev['rob']:.3f}), {ev.get('m_freq')} Hz, {ev.get('m_damp')} /s, "
            f"{ev.get('n_fixed')}/12 variants fixed",
            flush=True,
        )
        pd.DataFrame(rows).to_parquet(out)  # after each seed
