"""Stuart-Landau comparator (criteria-v1 A1), as in Cabral et al. 2022 (Commun Phys 5:184).

The model now lives in ei_shared.sl; this module keeps the scoring and re-exports the rest.

dz_n/dt = z_n (a + i w - |z_n|^2) + K sum_p C_np (z_p(t - tau_np) - z_n) + beta eta_n

(diffusive coupling). With coupling="driven" the "- z_n" term is dropped: each node is driven by
its delayed neighbours, K sum_p C_np z_p(t - tau_np), so with damped nodes (a < 0) a network mode
can still become unstable once K exceeds k_crit (it then saturates through the cubic term).

- C: the HCP structural matrix of ei_shared.network, normalised to mean 1 (off-diagonal);
  tau_np = MD * L_np / mean(L) with the same length matrix (MD: mean delay).
- a < 0 (each node damped, A1), w = 2 pi f_node; complex white noise of SD beta per sqrt(s).
- Time in seconds. The linear part is integrated exactly per step (plain Euler inflates a fast
  rotation), coupling, saturation and noise by Euler-Maruyama.
- Signals: MEG proxy = Re z at 1 kHz; BOLD from the amplitude |z| relative to its mean
  (balloon model at TR 0.72 s, as simulate_score), since BOLD follows band-limited power.
"""

from __future__ import annotations

import time

import linear_score as ls
import numpy as np

from ei_shared import envelope_fc
from ei_shared import sl as _sl
from ei_shared.sim.regions import HIERARCHY, gradient  # noqa: F401 - used by other studies
from ei_shared.sl import (  # noqa: F401 - the model moved into the package (2026-12-19)
    DT_S,
    FS_OUT,
    _run,
    connectome,
    growth_rate,
    k_crit,
    node_arrays,
)

TR_S = 0.72


def simulate(*args, coupling: str = "diffusive", **kwargs) -> np.ndarray:
    """ei_shared.sl.simulate with this study's original default, diffusive coupling."""
    return _sl.simulate(*args, coupling=coupling, **kwargs)


def bold_from_amplitude(z: np.ndarray, discard_s: float = 20.0) -> np.ndarray:
    return _sl.bold(z, discard_s=discard_s)


def score(
    params: dict, t: dict, seed: int = 1, total_s: float = 600.0, meg_s: float = 238.0
) -> dict:
    """F1-F3 as simulate_score.score, for one SL point (keys: a, f_node, k, md_ms, beta)."""
    t0 = time.perf_counter()
    a, f_node = node_arrays(params)
    z = simulate(
        a,
        f_node,
        params["k"],
        params["md_ms"],
        params["beta"],
        total_s,
        seed,
        coupling=params.get("coupling", "diffusive"),
    )
    meg = np.real(z)[:, : int(meg_s * FS_OUT)]
    out = features(meg, np.abs(z), t, bold=total_s > meg_s)
    out["seconds"] = time.perf_counter() - t0
    return out


def features(meg: np.ndarray, amp: np.ndarray, t: dict, bold: bool = True) -> dict:
    """F1-F3 from a MEG-like signal (regions x samples at FS_OUT) and an amplitude signal.

    The amplitude (|z| for SL; for ALN the alpha envelope of the E rate) gives amp_mean, amp_cv
    and, with ``bold``, the BOLD FC (bold_from_amplitude). Shared by the SL and ALN studies.
    """
    import simulate_score as ss

    sets, f3, f2 = t["_sets"], t["f3"], t["f2"]["bands"]
    post = sets["posterior"]
    f, p = ss.meg_spectra(meg)
    fits = [ls.et.fit_region(f, p[j]) for j in range(len(p))]
    col = {kk: np.array([q[kk] for q in fits]) for kk in fits[0]}
    rp = ls.et.relpow(f, p)
    out = {
        "exponent": float(np.nanmedian(col["exponent"])),
        "alpha_hz": float(np.nanmedian(col["alpha_cf"][post])),
        "alpha_power": float(np.nanmedian(col["alpha_pw"][post])),
        "alpha_bw": float(np.nanmedian(col["alpha_bw"][post])),
        "alpha_share": float(np.mean(np.isfinite(col["alpha_cf"][post]))),
        "occ_front": float(
            rp["alpha"][sets["occipital"]].mean() / rp["alpha"][sets["frontal"]].mean()
        ),
        "alpha_map_r": ls._r(rp["alpha"], np.array(f3["alpha_map_group"])),
        "peak_hz_global": float(f[np.argmax(p.mean(0))]),
        "relpow_alpha": float(np.mean(rp["alpha"])),
        "relpow_beta": float(np.mean(rp["beta"])),
        "amp_mean": float(np.abs(amp).mean()),
        "amp_cv": float(np.abs(amp).std(axis=1).mean() / np.abs(amp).mean()),
    }
    bands = {b: tuple(t["f2"]["bands_hz"][b]) for b in ls.F2_BANDS}
    fc = envelope_fc.band_aec(meg, FS_OUT, bands)
    for b in ls.F2_BANDS:
        o = fc[b]["orth"][ls.IU]
        out[f"f2_{b}_r"] = ls._r(o, np.array(f2[b]["orth"]["group_upper"]))
        out[f"f2_{b}_mean"] = float(o.mean())
        out[f"f2_{b}_raw_mean"] = float(fc[b]["raw"][ls.IU].mean())
    out["f2c_r"] = ls._r(fc["alpha"]["orth"][ls.IU], fc["beta"]["orth"][ls.IU])
    if bold:
        bfc = np.corrcoef(bold_from_amplitude(amp))[ls.IU]
        out["f1_r"] = ls._r(bfc, t["_hcp_fc"])
        out["f1_mean"] = float(np.nanmean(bfc))
    return out
