"""Candidate BOLD readouts for the ALN control, from the same runs (decision 2026-12-19).

Drives of neurolib's balloon model (same path as stuart_landau.bold_from_amplitude: each
region's drive mean-removed, scaled by 0.1 / its global SD, so the model stays linear; TR
0.72 s, first 20 s discarded; BOLD FC without GSR):
- env_rate_alpha: 8-12 Hz Hilbert envelope of the E rate (the provisional readout);
- rate: the E rate itself;
- syn_abs: |Jee seem| + |Jei seim|, the sum of absolute synaptic currents onto E (the MEG proxy);
- syn_exc: Jee seem, the excitatory (glutamatergic) input alone;
- env_syn_broad: 1-45 Hz Hilbert envelope of syn_abs (broadband band-limited power);
- env_syn_alpha: 8-12 Hz Hilbert envelope of syn_abs.
Working points: x0.92-1.04 posterior-anterior J_ei, 20 m/s, 0.95 x noise-free threshold, held;
sigma_ou 0.01 (seeds 1, 2) and 0.005 (seed 1); 600 s each.

usage: python studies/criteria_v1/score_aln_bold.py <targets.json> <kcrit_20.json> <out.parquet>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARIANT, SPEED, FACTOR, TOTAL_S = "pa_damped_wider", 20.0, 0.95, 600.0
RUNS = ((1, 0.01), (2, 0.01), (1, 0.005))  # seed, sigma_ou
DRIVES = ("env_rate_alpha", "rate", "syn_abs", "syn_exc", "env_syn_broad", "env_syn_alpha")


def _envelope(x: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    from scipy.signal import butter, hilbert, sosfiltfilt

    sos = butter(4, band, btype="bandpass", fs=1000.0, output="sos")
    out = np.empty_like(x)
    for j in range(len(x)):
        out[j] = np.abs(hilbert(sosfiltfilt(sos, x[j] - x[j].mean())))
    return out


def drive(name: str, e: np.ndarray, s: np.ndarray, alpha: tuple[float, float]) -> np.ndarray:
    if name == "env_rate_alpha":
        return _envelope(e.astype(float), alpha)
    if name == "rate":
        return e.astype(float)
    syn = s[0].astype(float) - s[1].astype(float)
    if name == "syn_abs":
        return syn
    if name == "syn_exc":
        return s[0].astype(float)
    if name == "env_syn_broad":
        return _envelope(syn, (1.0, 45.0))
    return _envelope(syn, alpha)


def one(seed: int, sigma: float, kc: float, targets: str, part: Path) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import linear_score as ls
    import scan_aln_gradient as sg
    from scipy.signal import welch

    t = ls.load_targets(targets)
    alpha = tuple(t["f2"]["bands_hz"]["alpha"])
    node, c = sg.node_for(VARIANT), FACTOR * kc
    offset, info = an.hold(c, SPEED, node)
    e, s = asc.simulate(node, c, SPEED, offset, sigma, seed, TOTAL_S, syn_s=TOTAL_S)
    rows = []
    for name in DRIVES:
        x = drive(name, e, s, alpha)
        f, p = welch(x - x.mean(axis=1, keepdims=True), fs=1000.0, nperseg=200000, axis=1)
        slow = float(p[:, (f > 0.008) & (f < 0.1)].sum() / p[:, f > 0.008].sum())
        fc = np.corrcoef(asc.bold_from_drive(x))[ls.IU]
        rows.append(
            {
                "seed": seed,
                "sigma_ou": sigma,
                "c_gl": c,
                "hold_err": info["hold_err"],
                "drive": name,
            }
            | {"f1_r": ls._r(fc, t["_hcp_fc"]), "f1_mean": float(np.nanmean(fc))}
            | {"f1_sd": float(np.nanstd(fc)), "slow_share": slow}
        )
        del x
    part.write_text(json.dumps(rows))


if __name__ == "__main__":
    targets, kcrit, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit("write results outside the repository (they hold target scores)")
    kc = json.loads(Path(kcrit).read_text())[VARIANT]
    parts = out.with_suffix("").with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed, sig in RUNS:
        part = parts / f"seed{seed}_sigma{sig:.3f}.json"
        if not part.exists():
            jobs.append((seed, sig, kc, targets, part))
    Parallel(n_jobs=3)(delayed(one)(*j) for j in jobs)
    rows = [r for q in sorted(parts.glob("*.json")) for r in json.loads(q.read_text())]
    pd.DataFrame(rows).to_parquet(out)
    print(f"{len(rows)} rows")
