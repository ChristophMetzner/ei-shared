"""Linear evaluation of a Wilson–Cowan network at its noise-free fixed point (control_v1 search).

In the near-linear regime that criterion H3 demands, the noise-driven network is well described
by its linearisation. That gives in milliseconds what simulations give in seconds:

- the fixed point (damped Newton from a low and a high start) and its stability;
- the sigmoid gains (H2);
- the power spectra of E, I and the current proxy, with conduction delays, and from them the
  spectral features (``spectral-v1``) and the SD of E (H3);
- connectivity: correlations of E at zero frequency (the BOLD-relevant part, since haemodynamics
  pass only < 0.2 Hz) and band coherence (envelope FC of Gaussian signals is about |coherency|^2).

Model (neurolib 0.6.2):
    tau_e dE/dt = -E + (1 - E) S_e(c_ee E - c_ie I + K sum_j C_ij E_j(t - d_ij) + P_e) + ou_e
    tau_i dI/dt = -I + (1 - I) S_i(c_ei E - c_ii I + P_i) + ou_i
    d ou = -ou / tau_ou dt + sigma dW   (W per ms)
Every function takes ``(params, node)`` as :func:`ei_shared.network.simulate` does. Validated
against simulations in docs/control_v1.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from .. import network
from ..signals import AMPA_MS, GABA_A_MS, W_EXC, W_INH

#: frequencies of the Welch spectra of spectral-v1 (2 s windows at 1 kHz), Hz
FREQS_HZ = np.arange(0.5, 100.01, 0.5)


@dataclass
class FixedPoint:
    exc: np.ndarray
    inh: np.ndarray
    converged: bool
    same_state: bool  # low and high starts reach the same point
    max_real_eig: float  # of the delay-free Jacobian (1/ms); < 0 is stable
    min_gain: float  # sigmoid gain (0-1 of its maximum), as criteria-v0's H2


def _arrays(params: dict, node: dict | None) -> dict[str, np.ndarray]:
    n = len(params["Cmat"])
    return network.node_arrays(params, node, n)


def _sig(x, a, mu):
    s = 1.0 / (1.0 + np.exp(-a * (x - mu)))
    return s, a * s * (1.0 - s)


def _inputs(e, i, arr, k, cmat):
    xe = arr["c_excexc"] * e - arr["c_inhexc"] * i + k * cmat @ e + arr["exc_ext"]
    xi = arr["c_excinh"] * e - arr["c_inhinh"] * i + arr["inh_ext"]
    return xe, xi


def _residual(e, i, arr, k, cmat):
    """f = tau * d(E, I)/dt of the noise-free, delay-free network, and its Jacobian."""
    n = len(e)
    xe, xi = _inputs(e, i, arr, k, cmat)
    se, dse = _sig(xe, arr["a_exc"], arr["mu_exc"])
    si, dsi = _sig(xi, arr["a_inh"], arr["mu_inh"])
    f = np.r_[-e + (1 - e) * se, -i + (1 - i) * si]
    jac = np.zeros((2 * n, 2 * n))
    ge = (1 - e) * dse
    gi = (1 - i) * dsi
    jac[:n, :n] = np.diag(-1 - se + ge * arr["c_excexc"]) + ge[:, None] * k * cmat
    jac[:n, n:] = np.diag(-ge * arr["c_inhexc"])
    jac[n:, :n] = np.diag(gi * arr["c_excinh"])
    jac[n:, n:] = np.diag(-1 - si - gi * arr["c_inhinh"])
    return f, jac


H_TRACK_MS = 2.0  # largest step while far from a fixed point


def _newton(e, i, arr, k, cmat, tol=1e-12, max_iter=3000):
    """Stable fixed point reached from (e, i): pseudo-transient continuation.

    Implicit-Euler steps of tau dx/dt = f(x) with a step h that grows as |f| falls (switched
    evolution relaxation), so the iteration follows the dynamics into the basin of the start and
    becomes Newton's method near the fixed point. A plain damped Newton search can stall near a
    fold (a 'ghost' of a vanished fixed point), and whether it escapes then depends on rounding,
    e.g. on the number of BLAS threads.
    """
    n = len(e)
    tau = np.r_[arr["tau_exc"], arr["tau_inh"]]
    f, jac = _residual(e, i, arr, k, cmat)
    h = 1.0  # ms
    for _ in range(max_iter):
        norm = np.max(np.abs(f))
        if norm < tol:
            return e, i, True
        while True:
            step = np.linalg.solve(np.diag(tau / h) - jac, f)
            e2, i2 = e + step[:n], i + step[n:]
            if np.all((e2 > 0) & (e2 < 1) & (i2 > 0) & (i2 < 1)):
                break
            h /= 4
            if h < 1e-9:
                return e, i, False
        f2, jac2 = _residual(e2, i2, arr, k, cmat)
        norm2 = np.max(np.abs(f2))
        # small steps follow the trajectory (and so stay in the start's basin) until close to
        # the fixed point; only then may the step grow into Newton's method
        h = min(h * norm / max(norm2, 1e-300), H_TRACK_MS if norm2 > 1e-6 else 1e12)
        e, i, f, jac = e2, i2, f2, jac2
    return e, i, False


def jacobian(params: dict, node: dict | None, e: np.ndarray, i: np.ndarray):
    """Local part ``A`` (2N x 2N, delay-free, 1/ms) and coupling gains ``G`` (N x N, 1/ms).

    The full linearisation is dx/dt = A x + [G * E(t - d)] in the E rows.
    """
    arr = _arrays(params, node)
    cmat = np.asarray(params["Cmat"], dtype=float)
    k = float(params["K_gl"])
    n = len(e)
    xe, xi = _inputs(e, i, arr, k, cmat)
    se, dse = _sig(xe, arr["a_exc"], arr["mu_exc"])
    si, dsi = _sig(xi, arr["a_inh"], arr["mu_inh"])
    ge = (1 - e) * dse / arr["tau_exc"]
    gi = (1 - i) * dsi / arr["tau_inh"]
    a = np.zeros((2 * n, 2 * n))
    a[:n, :n] = np.diag((-1 - se) / arr["tau_exc"] + ge * arr["c_excexc"])
    a[:n, n:] = np.diag(-ge * arr["c_inhexc"])
    a[n:, :n] = np.diag(gi * arr["c_excinh"])
    a[n:, n:] = np.diag((-1 - si) / arr["tau_inh"] - gi * arr["c_inhinh"])
    g = ge[:, None] * k * cmat
    return a, g


def fixed_point(params: dict, node: dict | None = None) -> FixedPoint:
    arr = _arrays(params, node)
    cmat = np.asarray(params["Cmat"], dtype=float)
    k = float(params["K_gl"])
    n = len(cmat)
    ends = [_newton(np.full(n, v), np.full(n, v), arr, k, cmat) for v in (1e-3, 0.5)]
    (e, i, ok_lo), (e_hi, _, ok_hi) = ends
    a, g = jacobian(params, node, e, i)
    full = a.copy()
    full[:n, :n] += g
    lam = np.linalg.eigvals(full).real.max()
    xe, xi = _inputs(e, i, arr, k, cmat)
    se = _sig(xe, arr["a_exc"], arr["mu_exc"])[0]
    si = _sig(xi, arr["a_inh"], arr["mu_inh"])[0]
    gain = min((4 * se * (1 - se)).min(), (4 * si * (1 - si)).min())
    return FixedPoint(
        exc=e,
        inh=i,
        converged=bool(ok_lo and ok_hi),
        same_state=bool(ok_lo and ok_hi and np.max(np.abs(e - e_hi)) < 1e-3),
        max_real_eig=float(lam),
        min_gain=float(gain),
    )


@lru_cache(maxsize=8)  # conduction speed varies in searches; keep the cache small
def _delays_ms(signal_v: float) -> np.ndarray:
    from neurolib.models.wc import loadDefaultParams as dp

    _, lengths = network.connectome()
    d = dp.computeDelayMatrix(lengths, signal_v)
    d[np.eye(len(d)) == 1] = 0.0
    return d


def _delay_matrix(params: dict) -> np.ndarray:
    dt = float(params["dt"])
    if params.get("lengthMat") is not None and not np.array_equal(
        np.asarray(params["lengthMat"]), network.connectome()[1]
    ):
        from neurolib.models.wc import loadDefaultParams as dp

        d = dp.computeDelayMatrix(params["lengthMat"], params["signalV"])
        d[np.eye(len(d)) == 1] = 0.0
    else:
        d = _delays_ms(float(params["signalV"]))
    # the integrator rounds delays to steps and reads E one step further back
    return (np.around(d / dt) + 1) * dt


@dataclass
class Spectra:
    freqs_hz: np.ndarray
    see: np.ndarray  # (F, N) power of E
    proxy: np.ndarray  # (F, N) power of the current proxy (signals v1.0)
    cross_e: np.ndarray | None  # (F, N, N) cross-spectra of E, if asked
    cross_proxy: np.ndarray | None = None  # (F, N, N) cross-spectra of the proxy, if asked


def spectra(
    params: dict,
    node: dict | None,
    fp: FixedPoint,
    freqs_hz: np.ndarray = FREQS_HZ,
    cross: bool = False,
    cross_proxy: bool = False,
) -> Spectra:
    """One-sided spectral densities per Hz (as Welch) of the linearised network."""
    a, g = jacobian(params, node, fp.exc, fp.inh)
    arr = _arrays(params, node)
    n = len(fp.exc)
    d = _delay_matrix(params)
    sigma, tau_ou = float(params["sigma_ou"]), float(params["tau_ou"])
    inv_tau = np.r_[1 / arr["tau_exc"], 1 / arr["tau_inh"]]
    see = np.empty((len(freqs_hz), n))
    sii = np.empty_like(see)
    sei = np.empty((len(freqs_hz), n), dtype=complex)
    cross_e = np.empty((len(freqs_hz), n, n), dtype=complex) if cross else None
    cross_p = np.empty((len(freqs_hz), n, n), dtype=complex) if cross_proxy else None
    eye = np.eye(2 * n)
    for f_idx, f in enumerate(freqs_hz):
        w = 2 * np.pi * f / 1000.0  # rad/ms
        m = 1j * w * eye - a
        m[:n, :n] -= g * np.exp(-1j * w * d)
        h = np.linalg.inv(m) * inv_tau[None, :]  # response to ou in each equation
        s_ou = sigma**2 / (w**2 + 1 / tau_ou**2)  # per ms, two-sided, per rad/ms
        hh = h @ h.conj().T * s_ou
        see[f_idx] = hh[np.arange(n), np.arange(n)].real
        sii[f_idx] = hh[n + np.arange(n), n + np.arange(n)].real
        sei[f_idx] = hh[np.arange(n), n + np.arange(n)]
        if cross:
            cross_e[f_idx] = hh[:n, :n]
        if cross_proxy:
            ka_f = W_EXC / ((1 + 1j * w * AMPA_MS[1]) * (1 + 1j * w * AMPA_MS[0]))
            kg_f = W_INH / ((1 + 1j * w * GABA_A_MS[1]) * (1 + 1j * w * GABA_A_MS[0]))
            cross_p[f_idx] = (
                abs(ka_f) ** 2 * hh[:n, :n]
                + ka_f * np.conj(kg_f) * hh[:n, n:]
                + kg_f * np.conj(ka_f) * hh[n:, :n]
                + abs(kg_f) ** 2 * hh[n:, n:]
            )
    # proxy = W_EXC * k_ampa * E + W_INH * k_gaba * I (unit-area difference of exponentials)
    w = 2 * np.pi * freqs_hz[:, None] / 1000.0
    ka = W_EXC / ((1 + 1j * w * AMPA_MS[1]) * (1 + 1j * w * AMPA_MS[0]))
    kg = W_INH / ((1 + 1j * w * GABA_A_MS[1]) * (1 + 1j * w * GABA_A_MS[0]))
    proxy = np.abs(ka) ** 2 * see + np.abs(kg) ** 2 * sii + 2 * np.real(ka * np.conj(kg) * sei)
    scale = 2.0 / 1000.0  # two-sided per rad/ms -> one-sided per Hz, as scipy's welch
    return Spectra(
        freqs_hz=freqs_hz,
        see=see * scale,
        proxy=proxy * scale,
        cross_e=None if cross_e is None else cross_e * scale,
        cross_proxy=None if cross_p is None else cross_p * scale,
    )


def sd_e(params: dict, node: dict | None, fp: FixedPoint) -> np.ndarray:
    """SD of E per node from the delay-free linearisation with OU noise (Lyapunov equation)."""
    a, g = jacobian(params, node, fp.exc, fp.inh)
    arr = _arrays(params, node)
    n = len(fp.exc)
    full = np.zeros((4 * n, 4 * n))
    full[: 2 * n, : 2 * n] = a
    full[:n, :n] += g
    full[: 2 * n, 2 * n :] = np.diag(np.r_[1 / arr["tau_exc"], 1 / arr["tau_inh"]])
    full[2 * n :, 2 * n :] = -np.eye(2 * n) / float(params["tau_ou"])
    q = np.zeros((4 * n, 4 * n))
    q[2 * n :, 2 * n :] = np.eye(2 * n) * float(params["sigma_ou"]) ** 2
    cov = solve_continuous_lyapunov(full, -q)
    return np.sqrt(np.clip(np.diag(cov)[:n], 0, None))


def zero_freq_fc(params: dict, node: dict | None, fp: FixedPoint) -> np.ndarray:
    """Correlation of E at zero frequency: the BOLD-relevant FC of the linearised network."""
    a, g = jacobian(params, node, fp.exc, fp.inh)
    arr = _arrays(params, node)
    n = len(fp.exc)
    m = -a
    m[:n, :n] -= g  # delays do not matter at zero frequency
    h = np.linalg.inv(m) * np.r_[1 / arr["tau_exc"], 1 / arr["tau_inh"]][None, :]
    c = (h @ h.T)[:n, :n]
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s)


def band_coherence(sp: Spectra, band_hz: tuple[float, float]) -> np.ndarray:
    """|coherency|^2 of E averaged over a band (about the envelope correlation, if Gaussian)."""
    if sp.cross_e is None:
        raise ValueError("compute spectra with cross=True")
    sel = (sp.freqs_hz >= band_hz[0]) & (sp.freqs_hz <= band_hz[1])
    c = sp.cross_e[sel].mean(axis=0)
    p = np.sqrt(np.real(np.diag(c)))
    return np.abs(c / np.outer(p, p)) ** 2
