"""ALN (adaptive exponential integrate-and-fire mean field) network with region-level parameters.

neurolib 0.6.2 integrates its ALN model with one value per network for every local parameter
(couplings, synaptic time constants, local delays, inputs, adaptation); only external currents
and rates can differ between regions. Regional gradients and region-level E/I perturbations need
more, so this module runs neurolib's own Euler scheme with every local parameter as an array of
length N (a scalar is broadcast).

``time_integration(params)`` is a drop-in replacement for
``neurolib.models.aln.timeIntegration.timeIntegration``: same parameter dictionary, same
outputs. With identical regions the result equals neurolib's bit for bit (same setup, same
random numbers, same order of floating-point operations; see tests/test_aln.py).

Not per region: the neuron parameters (C, gL, EL, DeltaT, VT, Vr, Vs, Tref), because the
transfer-function lookup tables are computed for one neuron; the OU time constant tau_ou; the
network-level c_gl and Ke_gl. neurolib rescales c_gl by tau_se / Jee_max; here the receiving
region's values are used. neurolib's ``filter_sigma`` and ``distr_delay`` options keep a single
state shared by all regions and are not supported (both are off by default).

The integration loop and the lookup helpers are adapted from neurolib
(https://github.com/neurolib-dev/neurolib, models/aln/timeIntegration.py), licensed as follows:

    MIT License

    Copyright (c) 2020 neurolib-dev

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np

#: ALN parameters that may differ between regions (scalar or length-N array).
NODE_PARAMS = (
    "mue_ext_mean",
    "mui_ext_mean",
    "sigmae_ext",
    "sigmai_ext",
    "sigma_ou",
    "Ke",
    "Ki",
    "de",
    "di",
    "tau_se",
    "tau_si",
    "cee",
    "cie",
    "cei",
    "cii",
    "Jee_max",
    "Jei_max",
    "Jie_max",
    "Jii_max",
    "a",
    "b",
    "EA",
    "tauA",
)


def node_arrays(params: dict[str, Any], n: int) -> dict[str, np.ndarray]:
    """Every NODE_PARAMS entry as a float array of length n (scalars broadcast)."""
    out = {}
    for k in NODE_PARAMS:
        v = np.asarray(params[k], dtype=float)
        if v.ndim == 0:
            v = np.full(n, float(v))
        if v.shape != (n,):
            raise ValueError(f"{k}: expected a scalar or shape ({n},), got {v.shape}")
        out[k] = v.copy()
    return out


def _adjust(original: Any, target: np.ndarray) -> np.ndarray:
    from neurolib.utils import model_utils as mu

    return mu.adjustArrayShape(original, target)


def time_integration(params: dict[str, Any], record_every: int = 0) -> tuple:
    """neurolib's ALN ``timeIntegration`` with region-level local parameters.

    Returns (t, rates_exc, rates_inh, mufe, mufi, IA, seem, seim, siem, siim, seev, seiv, siev,
    siiv, mue_ou, mui_ou) exactly as neurolib does (rates in Hz, with the initial history).

    With ``record_every`` = k > 0 a 17th output is appended: the mean synaptic input to each E
    population, shape (2, N, len(t) // k), averaged over blocks of k steps (mV/ms): [0] the
    excitatory part Jee_max * seem (local and long-range), [1] the inhibitory part
    Jei_max * seim (negative), as they enter mue at each step. Recording does not change the
    integration.
    """
    if params["filter_sigma"] or params["distr_delay"]:
        raise ValueError(
            "filter_sigma and distr_delay are not supported (shared state in neurolib)"
        )
    from neurolib.models.aln import loadDefaultParams as dp

    dt = params["dt"]
    duration = params["duration"]
    rng_seed = params["seed"]
    cmat = params["Cmat"]
    n = len(cmat)
    p = node_arrays(params, n)

    if n == 1:
        dmat = np.ones((n, n)) * p["de"][0]
    else:
        dmat = dp.computeDelayMatrix(params["lengthMat"], params["signalV"])
        dmat[np.eye(len(dmat)) == 1] = p["de"]  # local E delay of the receiving region
    dmat_ndt = np.around(dmat / dt).astype(int)

    tau_se, tau_si = p["tau_se"], p["tau_si"]
    jee, jei, jie, jii = p["Jee_max"], p["Jei_max"], p["Jie_max"], p["Jii_max"]
    # neurolib's rescaling of the PSP sizes, per region
    cee = p["cee"] * tau_se / jee
    cie = p["cie"] * tau_se / jie
    cei = p["cei"] * tau_si / np.abs(jei)
    cii = p["cii"] * tau_si / np.abs(jii)
    c_gl = params["c_gl"] * tau_se / jee

    c = params["C"]
    taum = c / params["gL"]

    t = np.arange(1, round(duration, 6) / dt + 1) * dt
    sqrt_dt = np.sqrt(dt)
    ndt_de = np.around(p["de"] / dt).astype(np.int64)
    ndt_di = np.around(p["di"] / dt).astype(np.int64)

    rd_exc = np.zeros((n, n))
    rd_inh = np.zeros(n)
    max_global_delay = max(np.max(dmat_ndt), np.max(ndt_de), np.max(ndt_di))
    startind = int(max_global_delay + 1)

    rates_exc = np.zeros((n, startind + len(t)))
    rates_inh = np.zeros((n, startind + len(t)))
    ia = np.zeros((n, startind + len(t)))

    mufe = params["mufe_init"].copy()
    mufi = params["mufi_init"].copy()
    seem = params["seem_init"].copy()
    seim = params["seim_init"].copy()
    seev = params["seev_init"].copy()
    seiv = params["seiv_init"].copy()
    siim = params["siim_init"].copy()
    siem = params["siem_init"].copy()
    siiv = params["siiv_init"].copy()
    siev = params["siev_init"].copy()
    mue_ou = params["mue_ou"].copy()
    mui_ou = params["mui_ou"].copy()

    if np.shape(params["rates_exc_init"])[1] == 1:
        rates_exc_init = np.dot(params["rates_exc_init"], np.ones((1, startind)))
        rates_inh_init = np.dot(params["rates_inh_init"], np.ones((1, startind)))
        ia_init = np.dot(params["IA_init"], np.ones((1, startind)))
    else:
        rates_exc_init = params["rates_exc_init"][:, -startind:]
        rates_inh_init = params["rates_inh_init"][:, -startind:]
        ia_init = params["IA_init"][:, -startind:]

    np.random.seed(rng_seed)  # noqa: NPY002 - neurolib's random numbers, bit for bit
    rates_exc[:, startind:] = np.random.standard_normal((n, len(t)))  # noqa: NPY002
    rates_inh[:, startind:] = np.random.standard_normal((n, len(t)))  # noqa: NPY002
    rates_exc[:, :startind] = rates_exc_init
    rates_inh[:, :startind] = rates_inh_init
    ia[:, :startind] = ia_init

    ext_exc_current = _adjust(params["ext_exc_current"], rates_exc)
    ext_inh_current = _adjust(params["ext_inh_current"], rates_exc)
    ext_exc_rate = _adjust(params["ext_exc_rate"], rates_exc)
    ext_inh_rate = _adjust(params["ext_inh_rate"], rates_exc)

    every = int(record_every)
    if every < 0:
        raise ValueError("record_every must be >= 0")
    rec = np.zeros((2, n, len(t) // every if every else 0))
    out = _integrate(
        dt, cmat, c_gl, params["Ke_gl"], params["tau_ou"], p["sigma_ou"],
        p["mue_ext_mean"], p["mui_ext_mean"], p["sigmae_ext"], p["sigmai_ext"],
        p["Ke"], p["Ki"], tau_se, tau_si, cee, cie, cii, cei, jee, jei, jie, jii,
        p["a"], p["b"], p["EA"], p["tauA"], c, taum,
        mufe, mufi, ia, seem, seim, seev, seiv, siim, siem, siiv, siev,
        params["precalc_r"], params["precalc_V"], params["precalc_tau_mu"],
        params["dI"], params["ds"], params["sigmarange"], params["Irange"],
        n, dmat_ndt, t, rates_exc, rates_inh, rd_exc, rd_inh, sqrt_dt, startind, ndt_di,
        mue_ou, mui_ou, ext_exc_rate, ext_inh_rate, ext_exc_current, ext_inh_current,
        rec, max(every, 1),
    )  # fmt: skip
    if not every:
        return out
    return (*out, rec / every)


@numba.njit(cache=True)
def _integrate(
    dt, cmat, c_gl, ke_gl, tau_ou, sigma_ou,
    mue_ext_mean, mui_ext_mean, sigmae_ext, sigmai_ext,
    ke, ki, tau_se, tau_si, cee, cie, cii, cei, jee, jei, jie, jii,
    a, b, ea, tau_a, c, taum,
    mufe, mufi, ia, seem, seim, seev, seiv, siim, siem, siiv, siev,
    precalc_r, precalc_v, precalc_tau_mu,
    d_i, d_s, sigmarange, irange,
    n, dmat_ndt, t, rates_exc, rates_inh, rd_exc, rd_inh, sqrt_dt, startind, ndt_di,
    mue_ou, mui_ou, ext_exc_rate, ext_inh_rate, ext_exc_current, ext_inh_current,
    rec, every,
):  # fmt: skip
    # Same operations, in the same order, as neurolib's timeIntegration_njit_elementwise with
    # filter_sigma = distr_delay = False; local parameters are indexed by region.
    noise_exc = np.zeros(n)
    noise_inh = np.zeros(n)
    n_rec = rec.shape[2]
    for i in range(startind, startind + len(t)):
        k_rec = (i - startind) // every
        for no in range(n):
            for lo in range(n):
                rd_exc[lo, no] = rates_exc[no, i - dmat_ndt[lo, no] - 1] * 1e-3
            rd_inh[no] = rates_inh[no, i - ndt_di[no] - 1] * 1e-3

        for no in range(n):
            noise_exc[no] = rates_exc[no, i]
            noise_inh[no] = rates_inh[no, i]

            sq_jee = jee[no] ** 2
            sq_jei = jei[no] ** 2
            sq_jie = jie[no] ** 2
            sq_jii = jii[no] ** 2

            mue = jee[no] * seem[no] + jei[no] * seim[no] + mue_ou[no] + ext_exc_current[no, i]
            mui = jie[no] * siem[no] + jii[no] * siim[no] + mui_ou[no] + ext_inh_current[no, i]
            if k_rec < n_rec:
                rec[0, no, k_rec] += jee[no] * seem[no]
                rec[1, no, k_rec] += jei[no] * seim[no]

            rowsum = 0
            rowsumsq = 0
            for col in range(n):
                rowsum = rowsum + cmat[no, col] * rd_exc[no, col]
                rowsumsq = rowsumsq + cmat[no, col] ** 2 * rd_exc[no, col]

            z1ee = (
                cee[no] * ke[no] * rd_exc[no, no]
                + c_gl[no] * ke_gl * rowsum
                + c_gl[no] * ke_gl * ext_exc_rate[no, i]
            )
            z1ei = cei[no] * ki[no] * rd_inh[no]
            z1ie = cie[no] * ke[no] * rd_exc[no, no] + c_gl[no] * ke_gl * ext_inh_rate[no, i]
            z1ii = cii[no] * ki[no] * rd_inh[no]
            z2ee = (
                cee[no] ** 2 * ke[no] * rd_exc[no, no]
                + c_gl[no] ** 2 * ke_gl * rowsumsq
                + c_gl[no] ** 2 * ke_gl * ext_exc_rate[no, i]
            )
            z2ei = cei[no] ** 2 * ki[no] * rd_inh[no]
            z2ie = (
                cie[no] ** 2 * ke[no] * rd_exc[no, no] + c_gl[no] ** 2 * ke_gl * ext_inh_rate[no, i]
            )
            z2ii = cii[no] ** 2 * ki[no] * rd_inh[no]

            sigmae = np.sqrt(
                2 * sq_jee * seev[no] * tau_se[no] * taum / ((1 + z1ee) * taum + tau_se[no])
                + 2 * sq_jei * seiv[no] * tau_si[no] * taum / ((1 + z1ei) * taum + tau_si[no])
                + sigmae_ext[no] ** 2
            )
            sigmai = np.sqrt(
                2 * sq_jie * siev[no] * tau_se[no] * taum / ((1 + z1ie) * taum + tau_se[no])
                + 2 * sq_jii * siiv[no] * tau_si[no] * taum / ((1 + z1ii) * taum + tau_si[no])
                + sigmai_ext[no] ** 2
            )

            xid1, yid1, dxid, dyid = _fast_interp2_opt(
                sigmarange, d_s, sigmae, irange, d_i, mufe[no] - ia[no, i - 1] / c
            )
            xid1, yid1 = int(xid1), int(yid1)
            rates_exc[no, i] = _interpolate(precalc_r, xid1, yid1, dxid, dyid) * 1e3
            vmean_exc = _interpolate(precalc_v, xid1, yid1, dxid, dyid)
            tau_exc = _interpolate(precalc_tau_mu, xid1, yid1, dxid, dyid)

            xid1, yid1, dxid, dyid = _fast_interp2_opt(
                sigmarange, d_s, sigmai, irange, d_i, mufi[no]
            )
            xid1, yid1 = int(xid1), int(yid1)
            rates_inh[no, i] = _interpolate(precalc_r, xid1, yid1, dxid, dyid) * 1e3
            tau_inh = _interpolate(precalc_tau_mu, xid1, yid1, dxid, dyid)

            mufe_rhs = (mue - mufe[no]) / tau_exc
            mufi_rhs = (mui - mufi[no]) / tau_inh
            ia_rhs = (
                a[no] * (vmean_exc - ea[no])
                - ia[no, i - 1]
                + tau_a[no] * b[no] * rates_exc[no, i] * 1e-3
            ) / tau_a[no]

            ts, ti = tau_se[no], tau_si[no]
            seem_rhs = ((1 - seem[no]) * z1ee - seem[no]) / ts
            seim_rhs = ((1 - seim[no]) * z1ei - seim[no]) / ti
            siem_rhs = ((1 - siem[no]) * z1ie - siem[no]) / ts
            siim_rhs = ((1 - siim[no]) * z1ii - siim[no]) / ti
            seev_rhs = (
                (1 - seem[no]) ** 2 * z2ee + (z2ee - 2 * ts * (z1ee + 1)) * seev[no]
            ) / ts**2
            seiv_rhs = (
                (1 - seim[no]) ** 2 * z2ei + (z2ei - 2 * ti * (z1ei + 1)) * seiv[no]
            ) / ti**2
            siev_rhs = (
                (1 - siem[no]) ** 2 * z2ie + (z2ie - 2 * ts * (z1ie + 1)) * siev[no]
            ) / ts**2
            siiv_rhs = (
                (1 - siim[no]) ** 2 * z2ii + (z2ii - 2 * ti * (z1ii + 1)) * siiv[no]
            ) / ti**2

            mufe[no] = mufe[no] + dt * mufe_rhs
            mufi[no] = mufi[no] + dt * mufi_rhs
            ia[no, i] = ia[no, i - 1] + dt * ia_rhs

            seem[no] = seem[no] + dt * seem_rhs
            seim[no] = seim[no] + dt * seim_rhs
            siem[no] = siem[no] + dt * siem_rhs
            siim[no] = siim[no] + dt * siim_rhs
            seev[no] = seev[no] + dt * seev_rhs
            seiv[no] = seiv[no] + dt * seiv_rhs
            siev[no] = siev[no] + dt * siev_rhs
            siiv[no] = siiv[no] + dt * siiv_rhs

            if seev[no] < 0:
                seev[no] = 0.0
            if siev[no] < 0:
                siev[no] = 0.0
            if seiv[no] < 0:
                seiv[no] = 0.0
            if siiv[no] < 0:
                siiv[no] = 0.0

            mue_ou[no] = (
                mue_ou[no]
                + (mue_ext_mean[no] - mue_ou[no]) * dt / tau_ou
                + sigma_ou[no] * sqrt_dt * noise_exc[no]
            )
            mui_ou[no] = (
                mui_ou[no]
                + (mui_ext_mean[no] - mui_ou[no]) * dt / tau_ou
                + sigma_ou[no] * sqrt_dt * noise_inh[no]
            )

    return (
        t, rates_exc, rates_inh, mufe, mufi, ia, seem, seim, siem, siim,
        seev, seiv, siev, siiv, mue_ou, mui_ou,
    )  # fmt: skip


@numba.njit(cache=True)
def _interpolate(table, xid1, yid1, dxid, dyid):
    return (
        table[yid1, xid1] * (1 - dxid) * (1 - dyid)
        + table[yid1, xid1 + 1] * dxid * (1 - dyid)
        + table[yid1 + 1, xid1] * (1 - dxid) * dyid
        + table[yid1 + 1, xid1 + 1] * dxid * dyid
    )


@numba.njit(
    cache=True,
    locals={"xid1": numba.int64, "yid1": numba.int64, "dxid": numba.float64, "dyid": numba.float64},
)
def _fast_interp2_opt(x, dx, xi, y, dy, yi):
    # bilinear inside the table, linear along an edge, corner value outside two edges
    if xi >= x[0] and xi < x[-1] and yi >= y[0] and yi < y[-1]:
        xid = (xi - x[0]) / dx
        xid1 = np.floor(xid)
        dxid = xid - xid1
        yid = (yi - y[0]) / dy
        yid1 = np.floor(yid)
        dyid = yid - yid1
        return xid1, yid1, dxid, dyid
    if yi < y[0]:
        yid1 = 0
        dyid = 0.0
        if xi >= x[0] and xi < x[-1]:
            xid = (xi - x[0]) / dx
            xid1 = np.floor(xid)
            dxid = xid - xid1
        elif xi < x[0]:
            xid1 = 0
            dxid = 0.0
        else:
            xid1 = -1
            dxid = 0.0
        return xid1, yid1, dxid, dyid
    if yi >= y[-1]:
        yid1 = -1
        dyid = 0.0
        if xi >= x[0] and xi < x[-1]:
            xid = (xi - x[0]) / dx
            xid1 = np.floor(xid)
            dxid = xid - xid1
        elif xi < x[0]:
            xid1 = 0
            dxid = 0.0
        else:
            xid1 = -1
            dxid = 0.0
        return xid1, yid1, dxid, dyid
    if xi < x[0]:
        xid1 = 0
        dxid = 0.0
        yid = (yi - y[0]) / dy
        yid1 = np.floor(yid)
        dyid = yid - yid1
        return xid1, yid1, dxid, dyid
    xid1 = -1
    dxid = 0.0
    yid = (yi - y[0]) / dy
    yid1 = np.floor(yid)
    dyid = yid - yid1
    return xid1, yid1, dxid, dyid
