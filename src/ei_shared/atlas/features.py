"""Feature pass: spectra of a single WC node with noise, from the LFP-like proxy.

Provisional settings until the shared feature module (S3) fixes them. They are
recorded in :data:`SETTINGS` and in every result file, so D1 can be recomputed
with S3's settings later without guessing what was used here.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.signal import welch

from ..signals import LFP_PROXY_VERSION, downsample, lfp_proxy
from .dynamics import gains, simulate_node, wc_defaults

FS = 1000.0
WELCH_WINDOW_S = 2.0
FREQ_RANGE = (1.0, 100.0)
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 80.0)}
SPECPARAM = {
    "peak_width_limits": (1.0, 20.0),
    "max_n_peaks": 6,
    "min_peak_height": 0.1,
    "aperiodic_mode": "fixed",
}
SPECPARAM_RANGE = (2.0, 100.0)

SETTINGS = {
    "fs_hz": FS,
    "welch_window_s": WELCH_WINDOW_S,
    "freq_range_hz": list(FREQ_RANGE),
    "bands_hz": {k: list(v) for k, v in BANDS.items()},
    "specparam": {k: (list(v) if isinstance(v, tuple) else v) for k, v in SPECPARAM.items()},
    "specparam_range_hz": list(SPECPARAM_RANGE),
    "peak_smooth_bins": 9,
    "lfp_proxy_version": LFP_PROXY_VERSION,
}

NAN = float("nan")


#: the peak is the maximum of the flattened spectrum smoothed over this many bins (4 Hz)
PEAK_SMOOTH_BINS = 9


def _specparam(f: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Aperiodic fit of the pooled spectrum (fixed mode: offset and exponent)."""
    from specparam import SpectralModel

    out = dict.fromkeys(("ap_offset", "ap_exponent", "sp_r2", "sp_error"), NAN)
    out["sp_n_peaks"] = 0
    model = SpectralModel(**SPECPARAM, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(f, p, list(SPECPARAM_RANGE))
        except Exception:  # noqa: BLE001 - a failed fit is recorded as NaN, not raised
            return out
    ap = np.asarray(model.get_params("aperiodic"), dtype=float).ravel()
    if ap.size != 2 or not np.all(np.isfinite(ap)):
        return out
    out["ap_offset"], out["ap_exponent"] = float(ap[0]), float(ap[1])
    out["sp_r2"] = float(model.get_metrics("gof"))
    out["sp_error"] = float(model.get_metrics("error"))
    peaks = np.atleast_2d(np.asarray(model.get_params("peak"), dtype=float))
    out["sp_n_peaks"] = int(np.all(np.isfinite(peaks), axis=1).sum()) if peaks.size else 0
    return out


def flattened_peak(f: np.ndarray, p: np.ndarray, offset: float, exponent: float):
    """Frequency and height (log10 power above the aperiodic fit) of the largest bump.

    specparam often splits one broad resonance into several small Gaussians, so
    its largest peak jumps around; the maximum of the smoothed flattened
    spectrum is a steadier estimate of where the node resonates.
    """
    keep = (f >= SPECPARAM_RANGE[0]) & (f <= SPECPARAM_RANGE[1])
    if not np.isfinite(offset + exponent):
        return NAN, NAN
    flat = np.log10(p[keep]) - (offset - exponent * np.log10(f[keep]))
    kernel = np.ones(PEAK_SMOOTH_BINS) / PEAK_SMOOTH_BINS
    smooth = np.convolve(flat, kernel, mode="same")
    k = int(np.argmax(smooth))
    return float(f[keep][k]), float(smooth[k])


def node_features(
    params: dict[str, float],
    sigma_ou: float,
    seeds: list[int],
    duration_s: float = 10.0,
    transient_s: float = 1.0,
    dt_ms: float = 0.1,
) -> dict[str, Any]:
    """Features of one parameter set at one noise level, pooled over ``seeds``.

    Welch spectra of the LFP proxy are averaged across seeds before the band
    powers, the aperiodic fit and the peak; the spread of the per-seed peak
    frequency is kept as a reliability hint.
    """
    p = wc_defaults()
    p.update(params)
    n_skip = round(transient_s * 1000.0 / dt_ms)
    spectra, means, sds, g_e, g_i = [], [], [], [], []
    f = None
    for seed in seeds:
        exc, inh = simulate_node(
            params, duration_s + transient_s, dt_ms, seed=seed, sigma_ou=sigma_ou
        )
        lfp = lfp_proxy(exc, inh, dt_ms)[n_skip:]
        exc, inh = exc[n_skip:], inh[n_skip:]
        x, fs = downsample(lfp, dt_ms, FS)
        f, pxx = welch(x, fs=fs, nperseg=int(WELCH_WINDOW_S * fs))
        spectra.append(pxx)
        means.append(exc.mean())
        sds.append(exc.std())
        ge, gi = gains(exc, inh, p)
        g_e.append(ge)
        g_i.append(gi)
    pxx = np.mean(spectra, axis=0)
    keep = (f >= FREQ_RANGE[0]) & (f <= FREQ_RANGE[1])
    total = pxx[keep].sum()
    fit = _specparam(f, pxx)
    peak_hz, peak_height = flattened_peak(f, pxx, fit["ap_offset"], fit["ap_exponent"])
    seed_peaks = [flattened_peak(f, sp, fit["ap_offset"], fit["ap_exponent"])[0] for sp in spectra]
    out: dict[str, Any] = {
        "noisy_mean_e": float(np.mean(means)),
        "noisy_sd_e": float(np.mean(sds)),
        "noisy_gain_e": float(np.mean(g_e)),
        "noisy_gain_i": float(np.mean(g_i)),
        "peak_hz": peak_hz,
        "peak_height": peak_height,
        "peak_hz_seed_sd": float(np.std(seed_peaks)),
    }
    for name, (lo, hi) in BANDS.items():
        band = (f >= lo) & (f < hi)
        out[f"relpow_{name}"] = float(pxx[band].sum() / total) if total > 0 else NAN
    out.update(fit)
    return out
