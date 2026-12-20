"""Does connectivity carry structure at control_v0, and does stronger coupling bring it in?

For global coupling K_gl = control_v0's value x factor (all else at control_v0, no variation),
one S2 run of 2 s + 320 s per seed gives
- BOLD FC (5 min after 20 s discarded): Pearson correlation of the BOLD signals;
- envelope FC of the current proxy (16 epochs of 20 s) in alpha and beta: amplitude-envelope
  correlation, plain and pairwise orthogonalised (Hipp et al. 2012), averaged over epochs;
- spectral features (as in S2).
Structure is measured as the correlation over node pairs with log structural connectivity and,
for BOLD, with neurolib's empirical HCP FC. Each factor is also checked against criteria-v0's
noise-free conditions: stable and responsive, also under every full perturbation (headroom).

The AEC here is a provisional implementation for this check; S3 owns the feature definitions.

usage: python studies/s2_reference/fc_check.py <out-folder> [factor,factor,...]
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, hilbert, sosfiltfilt

from ei_shared import network
from ei_shared.control import THRESHOLDS, criteria
from ei_shared.sim import build, load_subject, simulate_subject

FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SEEDS = (101, 102)
BANDS = {"alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
IU = np.triu_indices(80, 1)


def subject(factor: float, seed: int, bold: bool = True):
    signals = {"epochs": 16, "epoch_s": 20, "transient_s": 2, "keep_raw": True}
    if bold:
        signals |= {"bold_s": 300, "bold_discard_s": 20}
    return load_subject(
        {
            "subject_id": f"k{factor:g}-s{seed}",
            "group": "control",
            "seed": seed,
            "variation": {"sd": 0.0},
            # K_gl x factor, through the schema's covariate mechanism
            "covariates": {"k_factor": 1.0},
            "covariate_effects": [
                {"covariate": "k_factor", "parameter": "K_gl", "slope": math.log(factor)}
            ],
            "signals": signals,
        }
    )


def orth_aec(x: np.ndarray) -> np.ndarray:
    """Pairwise orthogonalised AEC (Hipp et al. 2012), symmetrised; x: analytic signals."""
    n = len(x)
    amp = np.abs(x)
    out = np.eye(n)
    for i in range(n):
        # part of every other signal orthogonal to signal i
        yo = np.imag(x * np.conj(x[i]) / np.abs(x[i]))
        env = np.abs(yo)
        a = amp[i] - amp[i].mean()
        e = env - env.mean(axis=1, keepdims=True)
        out[i] = (e @ a) / (np.sqrt((e**2).sum(axis=1)) * np.sqrt((a**2).sum()))
    out[np.arange(n), np.arange(n)] = 1.0
    return (out + out.T) / 2


def envelope_fc(epochs: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    out = {}
    trim = int(fs)  # drop 1 s at both ends of each epoch (filter edges)
    for band, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        plain, orth = [], []
        for ep in epochs:
            z = hilbert(sosfiltfilt(sos, ep.astype(float), axis=-1), axis=-1)[:, trim:-trim]
            plain.append(np.corrcoef(np.abs(z)))
            orth.append(orth_aec(z))
        out[f"aec_{band}"] = np.mean(plain, axis=0)
        out[f"aec_orth_{band}"] = np.mean(orth, axis=0)
    return out


def headroom(factor: float) -> dict:
    b = build(subject(factor, 0, bold=False))
    d = criteria.check_dynamics(b.params, b.node)
    ok, worst = True, np.inf
    for key, f in THRESHOLDS["full"].items():
        for where in ("all", "target"):
            nodes = None if where == "all" else criteria.target_nodes()
            node = criteria.perturbed(b.node, b.params, {key: f}, key, nodes)
            dd = criteria.check_dynamics(b.params, node)
            ok &= bool(dd["stable"] and dd["responsive"])
            worst = min(worst, dd["min_gain"])
    return {
        "factor": factor,
        "K_gl": b.params["K_gl"],
        "stable_responsive": bool(d["stable"] and d["responsive"]),
        "min_gain": d["min_gain"],
        "mean_e": d["mean_e"],
        "headroom_ok": ok,
        "headroom_min_gain": worst,
    }


def run(factor: float, seed: int, out: Path) -> dict:
    r = simulate_subject(subject(factor, seed))
    cmat, _ = network.connectome()
    sc = np.log10((cmat + cmat.T)[IU] + 1e-6)
    from neurolib.utils.loadData import Dataset

    emp = np.mean(Dataset("hcp").FCs, axis=0)[IU]
    mats = {"bold_fc": np.corrcoef(r.bold), **envelope_fc(r.epochs, r.fs)}
    np.savez(out / f"fc_k{factor:g}_s{seed}.npz", **mats)
    row = {"factor": factor, "seed": seed, **{k: r.record[k] for k in ("max_sd_e", "near_linear")}}
    row |= {
        "clear_peak_share": r.record["clear_peak_share"],
        "median_peak_hz": r.record["median_peak_hz"],
        "ap_exponent": float(r.features["ap_exponent"].median()),
        "relpow_alpha": float(r.features["relpow_alpha"].median()),
    }
    for name, m in mats.items():
        v = m[IU]
        row[f"{name}_mean"] = float(v.mean())
        row[f"{name}_r_sc"] = float(np.corrcoef(v, sc)[0, 1])
        row[f"{name}_r_emp"] = float(np.corrcoef(v, emp)[0, 1])
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    factors = tuple(float(f) for f in sys.argv[2].split(",")) if len(sys.argv) > 2 else FACTORS
    head = pd.DataFrame(Parallel(n_jobs=3)(delayed(headroom)(f) for f in factors))
    head.to_parquet(out / "headroom.parquet")
    print(head.round(4).to_string())
    rows = Parallel(n_jobs=3, batch_size=1)(delayed(run)(f, s, out) for f in factors for s in SEEDS)
    res = pd.DataFrame(rows)
    res.to_parquet(out / "fc.parquet")
    print(res.round(3).to_string())
