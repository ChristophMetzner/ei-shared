"""Noise-driven ALN network runs scored with the criteria-v1 features.

Readouts v1 (decisions 2026-12-19; `score`, default readout="v1"):
- MEG: syn_abs, the sum of absolute synaptic currents onto each E population (below);
- BOLD: neurolib's balloon model (linear regime, TR 0.72 s, no GSR) driven by the 1-45 Hz
  Hilbert envelope of syn_abs, i.e. the broadband band-limited power of the MEG proxy (BOLD
  tracks the power of synaptic/field activity, Logothetis et al. 2001; alpha power alone
  relates negatively to BOLD, so no alpha-only drive). Chosen from six drives in
  score_aln_bold.py.


Provisional readouts (decision 2026-12-18; readout="provisional", used by score_aln_gradient.py
and check_aln_seeds.py, whose recorded results were scored with them):
- MEG-like signal: each region's E rate (Hz), averaged to 1 kHz, mean removed;
- BOLD: neurolib's balloon model driven by the alpha-band amplitude envelope of the E rate
  (zero-phase Butterworth band-pass on the target's alpha band, Hilbert amplitude), through
  stuart_landau.bold_from_amplitude, as SL's BOLD was driven by |z|.
Features: stuart_landau.features (the same code as for SL). Noise: neurolib's OU input noise
sigma_ou on mue/mui of every region. Each region is held at its own uncoupled rate
(aln_network.hold, computed noise-free).

Long runs are integrated in 7.2 s chunks with ei_shared.aln, each continuing from the full state
of the previous one (rate and adaptation history, synaptic means and variances, filtered inputs,
OU state); chunk k uses seed 100000 * seed + k.

MEG proxy (decision 2026-12-19, `score_proxies`): the synaptic input to each E population,
recorded by ei_shared.aln at 1 kHz (block means): excitatory part Jee_max * seem (local and
long-range) and inhibitory part Jei_max * seim. Primary proxy 'syn_abs' = the sum of their
magnitudes, |Jee seem| + |Jei seim| (the sum of absolute synaptic currents onto pyramidal
cells, a standard LFP/MEG proxy for point-neuron networks, Mazzoni et al. 2008; excitatory
input on apical dendrites and perisomatic inhibition give dipoles of the same orientation);
'syn_net' = Jee seem + Jei seim (the net mean input) for comparison; 'rate' = the provisional
E-rate readout. In `score_proxies` BOLD stays driven by the alpha envelope of the E rate.
"""

from __future__ import annotations

import time

import numpy as np

from ei_shared.aln_network import (  # noqa: F401 - moved into the package (2026-12-19)
    BOLD_BAND,
    CHUNK_MS,
    FS_OUT,
    STATE_KEYS,
    TRANSIENT_MS,
    simulate,
)
from ei_shared.bold import band_envelope as _band_envelope
from ei_shared.bold import from_drive as bold_from_drive  # noqa: F401


def alpha_envelope(e: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Hilbert envelope of each region's signal band-passed to `band` (float32)."""
    return _band_envelope(e, band, FS_OUT)


def bold_fc(drive: np.ndarray, t: dict) -> dict:
    """F1: BOLD FC pattern r with the HCP group FC and mean BOLD FC, from a drive."""
    import linear_score as ls

    fc = np.corrcoef(bold_from_drive(np.asarray(drive, dtype=float)))[ls.IU]
    return {"f1_r": ls._r(fc, t["_hcp_fc"]), "f1_mean": float(np.nanmean(fc))}


def score(
    node: dict,
    c_gl: float,
    signal_v: float,
    offset: np.ndarray | None,
    sigma_ou: float,
    t: dict,
    seed: int = 1,
    total_s: float = 600.0,
    meg_s: float = 238.0,
    readout: str = "v1",
) -> dict:
    import stuart_landau as sl

    t0 = time.perf_counter()
    if readout == "v1":
        out = _score_v1(node, c_gl, signal_v, offset, sigma_ou, t, seed, total_s, meg_s)
        return out | {"readout": "v1", "seconds": time.perf_counter() - t0}
    if readout != "provisional":
        raise ValueError(f"unknown readout {readout!r}")
    e = simulate(node, c_gl, signal_v, offset, sigma_ou, seed, total_s)
    meg = e[:, : int(meg_s * FS_OUT)].astype(float)
    meg -= meg.mean(axis=1, keepdims=True)
    env = alpha_envelope(e, tuple(t["f2"]["bands_hz"]["alpha"]))
    out = sl.features(meg, env, t, bold=total_s > meg_s)
    out |= {
        "rate_e_mean": float(e.mean()),
        "rate_e_sd": float(e.std(axis=1).mean()),
        "rate_e_min": float(e.min()),
        "readout": "provisional",
        "seconds": time.perf_counter() - t0,
    }
    return out


def _score_v1(node, c_gl, signal_v, offset, sigma_ou, t, seed, total_s, meg_s) -> dict:
    import stuart_landau as sl

    e, s = simulate(node, c_gl, signal_v, offset, sigma_ou, seed, total_s, syn_s=total_s)
    syn = s[0] - s[1]  # float32, |Jee seem| + |Jei seim|
    del s
    n_meg = int(meg_s * FS_OUT)
    meg = syn[:, :n_meg].astype(float)
    meg -= meg.mean(axis=1, keepdims=True)
    alpha = tuple(t["f2"]["bands_hz"]["alpha"])
    out = sl.features(meg, alpha_envelope(meg, alpha), t, bold=False)
    if total_s > meg_s:
        out |= bold_fc(alpha_envelope(syn, BOLD_BAND), t)
    return out | {
        "syn_abs_mean": float(syn.mean()),
        "meg_sd": float(meg.std(axis=1).mean()),
        "rate_e_mean": float(e.mean()),
        "rate_e_sd": float(e.std(axis=1).mean()),
        "rate_e_min": float(e.min()),
    }


def score_proxies(
    node: dict,
    c_gl: float,
    signal_v: float,
    offset: np.ndarray | None,
    sigma_ou: float,
    t: dict,
    seed: int = 1,
    total_s: float = 600.0,
    meg_s: float = 238.0,
) -> list[dict]:
    """Features with each MEG proxy ('rate', 'syn_abs', 'syn_net') from one run; BOLD once."""
    import stuart_landau as sl

    t0 = time.perf_counter()
    e, s = simulate(node, c_gl, signal_v, offset, sigma_ou, seed, total_s, syn_s=meg_s)
    n_meg = int(meg_s * FS_OUT)
    env = alpha_envelope(e, tuple(t["f2"]["bands_hz"]["alpha"]))
    signals = {
        "rate": e[:, :n_meg].astype(float),
        "syn_abs": s[0].astype(float) - s[1].astype(float),
        "syn_net": s[0].astype(float) + s[1].astype(float),
    }
    common = {
        "rate_e_mean": float(e.mean()),
        "rate_e_sd": float(e.std(axis=1).mean()),
        "syn_exc_mean": float(s[0].mean()),
        "syn_inh_mean": float(s[1].mean()),
    }
    rows, bold = [], {}
    for name, x in signals.items():
        x -= x.mean(axis=1, keepdims=True)
        r = sl.features(x, env, t, bold=name == "rate" and total_s > meg_s)
        if name == "rate":
            bold = {k: v for k, v in r.items() if k.startswith("f1")}
        rows.append({"meg": name, "meg_sd": float(x.std(axis=1).mean())} | r | bold | common)
    for r in rows:
        r["seconds"] = time.perf_counter() - t0
    return rows
