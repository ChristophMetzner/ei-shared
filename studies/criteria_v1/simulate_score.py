"""criteria-v1 search: score a candidate by simulation (the real F1-F3, not the linear proxies).

One noisy run per seed, in 7.2 s chunks (multiples of the HCP TR of 0.72 s):
- MEG-like: the current proxy at 1 kHz; spectra after resampling to 200 Hz with the reference
  settings (Welch 4 s Hann, 50 %, 1-90 Hz; fit_region, relpow); orthogonalised and raw AEC
  with ei_shared.envelope_fc over the first ``meg_s`` seconds after the transient.
- BOLD: neurolib's Balloon-Windkessel on 50 x (E - mean E over the transient's second half), i.e.
  activity relative to rest as the balloon model assumes, sampled at TR 0.72 s. Feeding E x 50
  itself (neurolib's WC default) saturates the balloon for fixed points E ~ 0.1 (resting flow
  ~15x) and destroys BOLD FC. The first 20 s after the transient are discarded; Pearson FC
  without filtering or GSR, as the HCP reference.
"""

from __future__ import annotations

import time

import linear_score as ls
import numpy as np
from scipy.signal import resample_poly, welch

from ei_shared import envelope_fc, network, signals

TR_MS = 720.0
CHUNK_MS = 7200.0
TRANSIENT_MS = 7200.0
BOLD_DISCARD_S = 20.0
BOLD_INPUT_SCALE = 50.0


def simulate(row: dict, seed: int, total_s: float, meg_s: float, bold: bool = True) -> dict:
    from neurolib.models.bold import BOLDModel

    params, node = ls.setup(row)
    dt = float(params["dt"])
    n = len(params["Cmat"])
    n_chunks = int(np.ceil(total_s * 1000 / CHUNK_MS))
    chunks = [TRANSIENT_MS / 2, TRANSIENT_MS / 2] + [CHUNK_MS] * n_chunks
    stream = signals.CurrentProxyStream(n, dt, 1000.0)
    bm = None
    if bold:
        bm = BOLDModel(n, dt)
        bm.samplingRate_NDt = int(round(TR_MS / dt))
    proxy, sd_acc = [], []
    meg_chunks = int(np.ceil(meg_s * 1000 / CHUNK_MS))
    for k, r in enumerate(network.simulate_chunked(params, node, chunks_ms=chunks, seed=seed)):
        y = stream.push(r.exc, r.inh)
        if k == 1:  # resting level from the transient's second half
            e_rest = r.exc.mean(axis=1, keepdims=True)
        if bm is not None and k >= 1:
            bm.run((r.exc - e_rest) * BOLD_INPUT_SCALE, append=True)
        if k <= 1:
            continue
        sd_acc.append(r.exc.std(axis=1))
        if k - 1 <= meg_chunks:
            proxy.append(y)
    out = {"proxy": np.concatenate(proxy, axis=1), "max_sd_e": float(np.max(np.mean(sd_acc, 0)))}
    if bm is not None:
        t_s = np.asarray(bm.t_BOLD, dtype=float).ravel() / 1000.0
        keep = t_s > TRANSIENT_MS / 2000 + BOLD_DISCARD_S  # BOLD starts at the second half
        out["bold"] = np.asarray(bm.BOLD)[:, keep]
    return out


def meg_spectra(proxy: np.ndarray, fs: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    y = resample_poly(proxy - proxy.mean(axis=1, keepdims=True), 1, int(fs // 200), axis=1)
    f, p = welch(y, fs=200.0, window="hann", nperseg=800, noverlap=400, axis=1)
    sel = (f >= 1.0) & (f <= 90.0)
    return f[sel], p[:, sel]


def score(row: dict, t: dict, seeds=(1, 2), total_s: float = 600.0, meg_s: float = 238.0) -> dict:
    t0 = time.perf_counter()
    sets, f3, f2 = t["_sets"], t["f3"], t["f2"]["bands"]
    post = sets["posterior"]
    acc: dict[str, list] = {}

    def add(k, v):
        acc.setdefault(k, []).append(v)

    for seed in seeds:
        sim = simulate(row, seed, total_s, meg_s, bold=total_s > meg_s)
        f, p = meg_spectra(sim["proxy"])
        fits = [ls.et.fit_region(f, p[j]) for j in range(len(p))]
        col = {k: np.array([x[k] for x in fits]) for k in fits[0]}
        rp = ls.et.relpow(f, p)
        add("exponent", float(np.nanmedian(col["exponent"])))
        add("alpha_hz", float(np.nanmedian(col["alpha_cf"][post])))
        add("alpha_power", float(np.nanmedian(col["alpha_pw"][post])))
        add("alpha_bw", float(np.nanmedian(col["alpha_bw"][post])))
        add("alpha_share", float(np.mean(np.isfinite(col["alpha_cf"][post]))))
        add(
            "occ_front",
            float(rp["alpha"][sets["occipital"]].mean() / rp["alpha"][sets["frontal"]].mean()),
        )
        add("alpha_map_r", ls._r(rp["alpha"], np.array(f3["alpha_map_group"])))
        bands = {b: tuple(t["f2"]["bands_hz"][b]) for b in ls.F2_BANDS}
        fc = envelope_fc.band_aec(sim["proxy"], 1000.0, bands)
        for b in ls.F2_BANDS:
            o = fc[b]["orth"][ls.IU]
            add(f"f2_{b}_r", ls._r(o, np.array(f2[b]["orth"]["group_upper"])))
            add(f"f2_{b}_mean", float(o.mean()))
            add(f"f2_{b}_raw_mean", float(fc[b]["raw"][ls.IU].mean()))
        add("f2c_r", ls._r(fc["alpha"]["orth"][ls.IU], fc["beta"]["orth"][ls.IU]))
        if "bold" in sim:
            bfc = np.corrcoef(sim["bold"])[ls.IU]
            add("f1_r", ls._r(bfc, t["_hcp_fc"]))
            add("f1_mean", float(np.nanmean(bfc)))
            add("bold_samples", sim["bold"].shape[1])
        add("max_sd_e", sim["max_sd_e"])
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["seconds"] = time.perf_counter() - t0
    return out
