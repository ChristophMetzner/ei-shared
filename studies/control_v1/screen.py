"""control_v1, step 1: linear screen of a wide Sobol sample (draft criteria-v1).

Every candidate is evaluated with ei_shared.control.linear (no simulation):
  L1 stable       fixed point reached from a low and a high start, the same, and stable
  L2 responsive   sigmoid gain >= 0.05 in every node
  L6 connectivity zero-frequency FC of E (BOLD-relevant): mean in [0.1, 0.6] and correlation with
                  neurolib's empirical HCP FC >= 0.3
  L5 headroom     L1 and L2 still hold under every full perturbation of criteria-v0
  L4 rhythm       the current proxy's spectrum has a local maximum in 8-13 Hz that rises >= 0.2
                  log10 above the lowest power between 2 Hz and the peak, in >= 90 % of nodes
  L3 near-linear  SD of E <= 0.01 in every node (sigma_ou 0.002)
Cheap tests run first; every metric computed is kept, so the trade-offs can be studied even
where nothing passes.

usage: python studies/control_v1/screen.py <out-folder> [n_log2]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import qmc

from ei_shared import network
from ei_shared.control import THRESHOLDS, criteria, linear

SEED = 20261217
SIGMA = 0.002
RANGES = {  # name: (low, high, log scale)
    "tau_exc": (2.0, 30.0, True),
    "tau_inh": (2.0, 60.0, True),
    "c_excexc": (1.0, 20.0, False),
    "c_excinh": (5.0, 40.0, False),
    "c_inhexc": (5.0, 60.0, False),
    "c_inhinh": (0.0, 15.0, False),
    "exc_ext": (0.0, 3.0, False),
    "inh_ext": (0.0, 2.0, False),
    "K_gl": (0.1, 20.0, True),
}
FREQS = np.arange(1.0, 40.01, 0.5)
FC = {"mean": (0.1, 0.6), "r_emp_min": 0.3}
RHYTHM = {"band": (8.0, 13.0), "prominence_min": 0.2, "share_min": 0.9}

IU = np.triu_indices(80, 1)


def sample(n_log2: int) -> pd.DataFrame:
    u = qmc.Sobol(len(RANGES), scramble=True, seed=SEED).random_base2(n_log2)
    cols = {}
    for j, (k, (lo, hi, log)) in enumerate(RANGES.items()):
        cols[k] = (
            np.exp(np.log(lo) + u[:, j] * np.log(hi / lo)) if log else lo + u[:, j] * (hi - lo)
        )
    df = pd.DataFrame(cols)
    df.insert(0, "cand", np.arange(len(df)))
    return df


def setup(row: dict) -> tuple[dict, dict]:
    params = network.default_params()
    params.update({"K_gl": float(row["K_gl"]), "sigma_ou": SIGMA, "dt": 0.1})
    node = {k: float(row[k]) for k in RANGES if k in network.NODE_PARAMS}
    return params, node


def rhythm(proxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequency and prominence (log10) of the most prominent local maximum (2-40 Hz) per node."""
    lp = np.log10(proxy)
    n = lp.shape[1]
    f_out = np.full(n, np.nan)
    p_out = np.zeros(n)
    lo = np.searchsorted(FREQS, 2.0)
    for j in range(n):
        x = lp[:, j]
        for k in range(lo + 1, len(FREQS) - 1):
            if x[k] > x[k - 1] and x[k] >= x[k + 1]:
                prom = x[k] - x[lo : k + 1].min()
                if prom > p_out[j]:
                    p_out[j], f_out[j] = prom, FREQS[k]
    return f_out, p_out


def ok_fp(fp: linear.FixedPoint) -> bool:
    return fp.converged and fp.same_state and fp.max_real_eig < 0


def evaluate(row: dict, emp: np.ndarray) -> dict:
    t0 = time.perf_counter()
    params, node = setup(row)
    out = {"cand": int(row["cand"])}
    fp = linear.fixed_point(params, node)
    out |= {
        "converged": fp.converged,
        "same_state": fp.same_state,
        "max_real_eig": fp.max_real_eig,
        "min_gain": fp.min_gain,
        "mean_e": float(fp.exc.mean()),
    }
    out["L1"] = ok_fp(fp)
    out["L2"] = fp.min_gain >= THRESHOLDS["gain_min"]
    if not (out["L1"] and out["L2"]):
        return out | {"seconds": time.perf_counter() - t0}
    fc = linear.zero_freq_fc(params, node, fp)[IU]
    out["fc_mean"] = float(fc.mean())
    out["fc_r_emp"] = float(np.corrcoef(fc, emp)[0, 1])
    out["L6"] = (
        FC["mean"][0] <= out["fc_mean"] <= FC["mean"][1] and out["fc_r_emp"] >= FC["r_emp_min"]
    )

    sp = linear.spectra(params, node, fp, freqs_hz=FREQS)
    f_pk, prom = rhythm(sp.proxy)
    in_band = (f_pk >= RHYTHM["band"][0]) & (f_pk <= RHYTHM["band"][1])
    good = in_band & (prom >= RHYTHM["prominence_min"])
    out |= {
        "rhythm_hz_median": float(np.nanmedian(f_pk)) if np.isfinite(f_pk).any() else np.nan,
        "prominence_median": float(np.median(prom)),
        "rhythm_share": float(good.mean()),
    }
    out["L4"] = out["rhythm_share"] >= RHYTHM["share_min"]
    sd = linear.sd_e(params, node, fp)
    out["max_sd_e"] = float(sd.max())
    out["L3"] = out["max_sd_e"] <= THRESHOLDS["sd_e_max"]

    worst, ok = np.inf, True
    for key, f in THRESHOLDS["full"].items():
        for where in ("all", "target"):
            nodes = None if where == "all" else criteria.target_nodes()
            pn = criteria.perturbed(node, params, {key: f}, key, nodes)
            pfp = linear.fixed_point(params, pn)
            ok &= ok_fp(pfp) and pfp.min_gain >= THRESHOLDS["gain_min"]
            worst = min(worst, pfp.min_gain if ok_fp(pfp) else 0.0)
            out[f"eig_{key}_{where}"] = pfp.max_real_eig
    out["L5"] = bool(ok)
    out["headroom_min_gain"] = float(worst)
    out["passed"] = all(out[k] for k in ("L1", "L2", "L3", "L4", "L5", "L6"))
    return out | {"seconds": time.perf_counter() - t0}


def run(rows: list[dict]) -> list[dict]:
    from neurolib.utils.loadData import Dataset

    emp = np.mean(Dataset("hcp").FCs, axis=0)[IU]
    return [evaluate(r, emp) for r in rows]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n_log2 = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    cands = sample(n_log2)
    rows = cands.to_dict("records")
    batches = [rows[i : i + 64] for i in range(0, len(rows), 64)]
    t0 = time.perf_counter()
    res = Parallel(n_jobs=3, batch_size=1)(delayed(run)(b) for b in batches)
    df = cands.merge(pd.DataFrame([r for b in res for r in b]), on="cand")
    df.to_parquet(out / "screen.parquet")
    print(f"{len(df)} candidates in {time.perf_counter() - t0:.0f} s")
    for k in ("L1", "L2", "L6", "L4", "L3", "L5", "passed"):
        if k in df:
            print(k, int(df[k].fillna(False).astype(bool).sum()))
