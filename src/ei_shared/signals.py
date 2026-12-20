"""Signals derived from Wilson–Cowan activity.

Version 1.0 (S2) fixes the definition D1 used provisionally (0.1); the numbers are
unchanged. The same signal serves as LFP-like signal and as MEG-like source signal (an
E–I weighted synaptic current); the MEG branch differs only by field spread added
later (S7, B10). Change the definition only with a new version, so results made with
different definitions can be told apart.

LFP-like proxy (Gao et al. 2017): excitatory activity drives an AMPA-like
current and inhibitory activity a GABA-A-like current. Each current is the rate
convolved with a unit-area difference-of-exponentials kernel; the proxy is their
weighted sum. A raw WC rate has no meaningful 1/f slope; the kernels give the
proxy one, which is why aperiodic features are computed from it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import decimate, firwin, lfilter, lfilter_zi

LFP_PROXY_VERSION = "1.0"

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


class CurrentProxyStream:
    """:func:`lfp_proxy` plus downsampling, fed chunk by chunk (S2's long runs).

    Filter states carry over between chunks, so the output equals one pass over the whole
    run; there are no edge effects at chunk boundaries. Downsampling uses the anti-aliasing
    filter of :func:`downsample` (same magnitude response) applied causally, which delays the
    output by a constant ``delay_ms`` for every node: irrelevant for spectra and envelopes.
    """

    def __init__(self, n: int, dt_ms: float, fs_out: float = 1000.0) -> None:
        self.dt_ms = dt_ms
        self.q = max(1, round(1000.0 / (dt_ms * fs_out)))
        self.fs = 1000.0 / (dt_ms * self.q)
        # same FIR as scipy.signal.decimate(ftype="fir"): order 20 q, Hamming window
        self.fir = firwin(20 * self.q + 1, 1.0 / self.q, window="hamming") if self.q > 1 else None
        self.delay_ms = 10 * self.q * dt_ms if self.q > 1 else 0.0
        self._exp = {}
        for name, tau in (
            ("ampa_slow", AMPA_MS[1]),
            ("ampa_fast", AMPA_MS[0]),
            ("gaba_slow", GABA_A_MS[1]),
            ("gaba_fast", GABA_A_MS[0]),
        ):
            a = np.exp(-dt_ms / tau)
            self._exp[name] = ([1.0 - a], [1.0, -a], np.zeros((n, 1)))
        self._fir_state = np.zeros((n, len(self.fir) - 1)) if self.fir is not None else None
        self._phase = 0  # samples to skip before the next kept one
        self._started = False

    def _filt(self, name: str, x: np.ndarray) -> np.ndarray:
        b, a, zi = self._exp[name]
        if not self._started:
            zi = lfilter_zi(b, a)[None, :] * x[:, :1]  # start in steady state
        y, zf = lfilter(b, a, x, axis=-1, zi=zi)
        self._exp[name] = (b, a, zf)
        return y

    def push(self, exc: np.ndarray, inh: np.ndarray) -> np.ndarray:
        """The proxy for the next chunk of E and I (nodes x samples), downsampled."""

        def syn(x, rise, decay, key):
            slow = self._filt(f"{key}_slow", x)
            fast = self._filt(f"{key}_fast", x)
            return (decay * slow - rise * fast) / (decay - rise)

        y = W_EXC * syn(exc, *AMPA_MS, "ampa") + W_INH * syn(inh, *GABA_A_MS, "gaba")
        if self.fir is None:
            self._started = True
            return y
        if not self._started:
            self._fir_state = lfilter_zi(self.fir, [1.0])[None, :] * y[:, :1]
        self._started = True
        y, self._fir_state = lfilter(self.fir, [1.0], y, axis=-1, zi=self._fir_state)
        out = y[:, self._phase :: self.q]
        self._phase = (self._phase - y.shape[1]) % self.q
        return out
