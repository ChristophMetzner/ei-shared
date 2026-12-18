"""Wilson–Cowan network with node-level parameters (a piece of prep item S2).

neurolib 0.6.2 takes one value per network for the couplings, time constants
and sigmoid parameters of the WC model; only the external inputs can differ
between nodes. Node-level E/I perturbations (c_inhexc in a target network,
say) need more, so this module runs neurolib's own Euler scheme with every
node parameter as an array of length N.

With identical nodes the result equals ``WCModel.run()`` bit for bit (same
setup, same random numbers, same order of operations; see the tests), so
everything validated for neurolib holds here too.

The integration loop is adapted from neurolib
(https://github.com/neurolib-dev/neurolib, models/wc/timeIntegration.py), licensed as follows:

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

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numba
import numpy as np

#: WC parameters that may differ between nodes.
NODE_PARAMS = (
    "tau_exc",
    "tau_inh",
    "c_excexc",
    "c_excinh",
    "c_inhexc",
    "c_inhinh",
    "a_exc",
    "a_inh",
    "mu_exc",
    "mu_inh",
    "exc_ext",
    "inh_ext",
)


@lru_cache(maxsize=1)
def connectome() -> tuple[np.ndarray, np.ndarray]:
    """Structural connectivity and fibre lengths (mm) of neurolib's 'hcp' dataset (80 regions)."""
    from neurolib.utils.loadData import Dataset

    ds = Dataset("hcp")
    return ds.Cmat, ds.Dmat


@dataclass
class Result:
    exc: np.ndarray  # (nodes, samples), without the initial history
    inh: np.ndarray
    dt_ms: float
    exc_ou: np.ndarray | None = None  # OU noise state at the end, to continue a run
    inh_ou: np.ndarray | None = None


def default_params(cmat: np.ndarray | None = None, lengths: np.ndarray | None = None) -> dict:
    """neurolib's WC parameters for the given (default: 80-region) connectome."""
    from neurolib.models.wc import WCModel

    if cmat is None:
        cmat, lengths = connectome()
    return dict(WCModel(Cmat=cmat, Dmat=lengths).params)


def node_arrays(params: dict, node: dict[str, Any] | None, n: int) -> dict[str, np.ndarray]:
    """Every entry of :data:`NODE_PARAMS` as a float array of length ``n``.

    ``node`` overrides ``params`` and may hold scalars or arrays of length ``n``.
    """
    out = {}
    node = node or {}
    for key in NODE_PARAMS:
        value = node.get(key, params[key])
        arr = np.array(value, dtype=float)  # a copy: callers may change it in place
        if arr.ndim == 0:
            arr = np.full(n, float(arr))
        if arr.shape != (n,):
            raise ValueError(f"{key}: expected a scalar or shape ({n},), got {arr.shape}")
        out[key] = arr
    return out


def simulate(
    params: dict | None = None,
    node: dict[str, Any] | None = None,
    *,
    duration_ms: float,
    seed: int,
    init: tuple[float, float] | None = None,
) -> Result:
    """Run the network.

    ``params`` are neurolib WC parameters (start from :func:`default_params`);
    keys of :data:`NODE_PARAMS` in ``node`` override them per node. ``init``
    sets every node's E and I to the same starting value (default: neurolib's
    random start held in ``params``).
    """
    from neurolib.models.wc import loadDefaultParams as dp

    p = default_params() if params is None else dict(params)
    dt = float(p["dt"])
    cmat = np.asarray(p["Cmat"], dtype=float)
    n = len(cmat)
    arrays = node_arrays(p, node, n)

    if n == 1:
        dmat = np.zeros((1, 1))
    else:
        dmat = dp.computeDelayMatrix(p["lengthMat"], p["signalV"])
        dmat[np.eye(n) == 1] = 0.0
    dmat_ndt = np.around(dmat / dt).astype(int)
    t = np.arange(1, round(duration_ms, 6) / dt + 1) * dt
    startind = int(np.max(dmat_ndt) + 1)

    excs = np.zeros((n, startind + len(t)))
    inhs = np.zeros((n, startind + len(t)))
    if init is None:
        exc_init = np.asarray(p["exc_init"], dtype=float)
        inh_init = np.asarray(p["inh_init"], dtype=float)
    else:
        exc_init = np.full((n, 1), float(init[0]))
        inh_init = np.full((n, 1), float(init[1]))
    # neurolib's legacy global RNG, kept so that the noise is identical to neurolib's
    np.random.seed(seed)  # noqa: NPY002
    excs[:, startind:] = np.random.standard_normal((n, len(t)))  # noqa: NPY002
    inhs[:, startind:] = np.random.standard_normal((n, len(t)))  # noqa: NPY002
    excs[:, :startind] = exc_init[:, -1:] if exc_init.shape[1] == 1 else exc_init[:, -startind:]
    inhs[:, :startind] = inh_init[:, -1:] if inh_init.shape[1] == 1 else inh_init[:, -startind:]

    exc_ou = np.array(p["exc_ou"], dtype=float).ravel().copy()
    inh_ou = np.array(p["inh_ou"], dtype=float).ravel().copy()
    _integrate(
        startind,
        len(t),
        dt,
        np.sqrt(dt),
        n,
        cmat,
        float(p["K_gl"]),
        dmat_ndt,
        excs,
        inhs,
        *(arrays[k] for k in NODE_PARAMS),
        exc_ou,
        inh_ou,
        float(p["exc_ou_mean"]),
        float(p["inh_ou_mean"]),
        float(p["tau_ou"]),
        float(p["sigma_ou"]),
    )
    return Result(
        exc=excs[:, startind:], inh=inhs[:, startind:], dt_ms=dt, exc_ou=exc_ou, inh_ou=inh_ou
    )


def chunk_seeds(seed: int, n: int) -> list[int]:
    """Independent 32-bit seeds for the chunks of one run, derived from ``seed``."""
    return [int(s) for s in np.random.SeedSequence(seed).generate_state(n)]


def simulate_chunked(
    params: dict | None,
    node: dict[str, Any] | None,
    *,
    chunks_ms: list[float],
    seed: int,
    init: tuple[float, float] | None = None,
) -> Iterator[Result]:
    """Run the network in consecutive chunks, yielding each chunk's result.

    Each chunk continues the previous one: activity history (for the delays) and the OU noise
    state carry over, so the chunks form one continuous run with bounded memory. Chunk ``k``
    draws its noise from ``chunk_seeds(seed, ...)[k]``; without noise the result equals one
    :func:`simulate` call over the whole duration.
    """
    p = default_params() if params is None else dict(params)
    seeds = chunk_seeds(seed, len(chunks_ms))
    if min(chunks_ms) < 100:
        raise ValueError("chunks must be at least 100 ms (longer than the largest delay)")
    for k, (dur, s) in enumerate(zip(chunks_ms, seeds, strict=True)):
        r = simulate(p, node, duration_ms=dur, seed=s, init=init if k == 0 else None)
        p = dict(p, exc_init=r.exc, inh_init=r.inh, exc_ou=r.exc_ou, inh_ou=r.inh_ou)
        yield r


@numba.njit(cache=True)
def _integrate(
    startind,
    n_steps,
    dt,
    sqrt_dt,
    n,
    cmat,
    k_gl,
    dmat_ndt,
    excs,
    inhs,
    tau_exc,
    tau_inh,
    c_excexc,
    c_excinh,
    c_inhexc,
    c_inhinh,
    a_exc,
    a_inh,
    mu_exc,
    mu_inh,
    exc_ext,
    inh_ext,
    exc_ou,
    inh_ou,
    exc_ou_mean,
    inh_ou_mean,
    tau_ou,
    sigma_ou,
):
    # Same arithmetic, in the same order, as neurolib 0.6.2 wc/timeIntegration.py.
    noise_exc = np.zeros(n)
    noise_inh = np.zeros(n)
    for i in range(startind, startind + n_steps):
        for no in range(n):
            noise_exc[no] = excs[no, i]
            noise_inh[no] = inhs[no, i]
            exc_input_d = 0.0
            for l in range(n):  # noqa: E741 - neurolib's name
                exc_input_d += k_gl * cmat[no, l] * (excs[l, i - dmat_ndt[no, l] - 1])
            x_e = (
                c_excexc[no] * excs[no, i - 1]
                - c_inhexc[no] * inhs[no, i - 1]
                + exc_input_d
                + exc_ext[no]
            )
            x_i = c_excinh[no] * excs[no, i - 1] - c_inhinh[no] * inhs[no, i - 1] + inh_ext[no]
            s_e = 1.0 / (1.0 + np.exp(-a_exc[no] * (x_e - mu_exc[no])))
            s_i = 1.0 / (1.0 + np.exp(-a_inh[no] * (x_i - mu_inh[no])))
            e_prev, i_prev = excs[no, i - 1], inhs[no, i - 1]
            exc_rhs = 1 / tau_exc[no] * (-e_prev + (1 - e_prev) * s_e + exc_ou[no])
            inh_rhs = 1 / tau_inh[no] * (-i_prev + (1 - i_prev) * s_i + inh_ou[no])
            excs[no, i] = excs[no, i - 1] + dt * exc_rhs
            inhs[no, i] = inhs[no, i - 1] + dt * inh_rhs
            exc_ou[no] = (
                exc_ou[no]
                + (exc_ou_mean - exc_ou[no]) * dt / tau_ou
                + sigma_ou * sqrt_dt * noise_exc[no]
            )
            inh_ou[no] = (
                inh_ou[no]
                + (inh_ou_mean - inh_ou[no]) * dt / tau_ou
                + sigma_ou * sqrt_dt * noise_inh[no]
            )
