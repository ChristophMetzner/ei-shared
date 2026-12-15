"""Signals derived from Wilson–Cowan activity.

Provisional (D1). The reference simulation script (S2) owns the definitions; it
should reuse these functions or replace them, and bump the version so results
made with different definitions can be told apart.

LFP-like proxy (Gao et al. 2017): excitatory activity drives an AMPA-like
current and inhibitory activity a GABA-A-like current. Each current is the rate
convolved with a unit-area difference-of-exponentials kernel; the proxy is their
weighted sum. A raw WC rate has no meaningful 1/f slope; the kernels give the
proxy one, which is why aperiodic features are computed from it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import decimate, lfilter

LFP_PROXY_VERSION = "0.1"

#: (rise, decay) time constants in ms
AMPA_MS = (0.1, 2.0)
GABA_A_MS = (0.5, 10.0)
#: weights of the excitatory (AMPA) and inhibitory (GABA-A) currents
W_EXC = 1.0
W_INH = 1.0


def _exp_filter(x: np.ndarray, dt_ms: float, tau_ms: float) -> np.ndarray:
    """Convolve with exp(-t/tau)/tau (unit area) along the last axis."""
    a = np.exp(-dt_ms / tau_ms)
    return lfilter([1.0 - a], [1.0, -a], x, axis=-1)


def synaptic_filter(x: np.ndarray, dt_ms: float, rise_ms: float, decay_ms: float) -> np.ndarray:
    """Convolve ``x`` with a unit-area kernel (exp(-t/decay) - exp(-t/rise)) / (decay - rise)."""
    if not decay_ms > rise_ms > 0:
        raise ValueError("need decay_ms > rise_ms > 0")
    slow = _exp_filter(x, dt_ms, decay_ms)
    fast = _exp_filter(x, dt_ms, rise_ms)
    return (decay_ms * slow - rise_ms * fast) / (decay_ms - rise_ms)


def lfp_proxy(
    exc: np.ndarray,
    inh: np.ndarray,
    dt_ms: float,
    w_exc: float = W_EXC,
    w_inh: float = W_INH,
    ampa_ms: tuple[float, float] = AMPA_MS,
    gaba_ms: tuple[float, float] = GABA_A_MS,
) -> np.ndarray:
    """LFP-like proxy from E and I activity sampled every ``dt_ms`` (last axis is time)."""
    return w_exc * synaptic_filter(exc, dt_ms, *ampa_ms) + w_inh * synaptic_filter(
        inh, dt_ms, *gaba_ms
    )


def downsample(x: np.ndarray, dt_ms: float, fs_out: float) -> tuple[np.ndarray, float]:
    """Anti-aliased downsampling to (about) ``fs_out`` Hz along the last axis."""
    q = max(1, round(1000.0 / (dt_ms * fs_out)))
    if q == 1:
        return x, 1000.0 / dt_ms
    return decimate(x, q, ftype="fir", zero_phase=True, axis=-1), 1000.0 / (dt_ms * q)
