"""Stuart-Landau (SL) whole-brain network: the reference-fit control model (decision 2026-12-19).

Each region is a complex Hopf normal form below its bifurcation,

    dz_n = [(a_n + i w_n) z_n - |z_n|^2 z_n + K sum_m C_nm z_m(t - tau_nm)] dt + beta dW_n,

on neurolib's 80-region 'hcp' connectome. C has a zero diagonal and off-diagonal mean 1; the
delays tau_nm = md_ms * L_nm / mean(L) give a mean delay of ``md_ms``. "Driven" coupling adds
the delayed input as above (diffusive coupling, as in Cabral et al. 2022, also subtracts
K * sum_m C_nm * z_n). Integration: exact linear step, Euler for the cubic and coupling terms,
dt 0.1 ms, output at 1 kHz.

Regions differ (:func:`node_arrays`): damping grows along a regional gradient and node
frequencies are drawn once around ``f_node``. The working point is set relative to the
coupling ``k_crit`` at which the leading network mode turns unstable (:func:`k_crit`).

Readouts: MEG-like signal Re z; BOLD from the amplitude |z| (:func:`bold`).
How the reference point was chosen: docs/control_v2.md and docs/control_models.md.
"""

from __future__ import annotations

from functools import cache

import numba
import numpy as np

from . import bold as _bold
from . import network

DT_S = 1e-4
FS_OUT = 1000.0
COUPLINGS = ("driven", "diffusive")


def normalise(cmat: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SL's connectome form: zero diagonal, off-diagonal mean weight 1, lengths / their mean."""
    c = np.asarray(cmat, dtype=float).copy()
    np.fill_diagonal(c, 0.0)
    off = ~np.eye(len(c), dtype=bool)
    c = c / c[off].mean()
    length = np.asarray(lengths, dtype=float)
    return c, length / length[off].mean()


@cache
def _connectome() -> tuple[np.ndarray, np.ndarray]:
    p = network.default_params()
    return normalise(p["Cmat"], p["lengthMat"])


def connectome() -> tuple[np.ndarray, np.ndarray]:
    """Coupling matrix (zero diagonal, off-diagonal mean 1) and fibre lengths / their mean."""
    c, length = _connectome()
    return c.copy(), length.copy()


def _conn(conn: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    return _connectome() if conn is None else normalise(*conn)


@numba.njit(cache=True)
def _run(z0, hist, c, dsteps, a, w, k, beta, dt, n_steps, every, seed, diffusive):
    np.random.seed(seed)  # noqa: NPY002 - numba supports only the legacy RNG
    n = len(z0)
    lag_max = hist.shape[1]
    buf = hist.copy()  # ring buffer of past z, column (pos % lag_max)
    pos = lag_max - 1
    z = z0.copy()
    lin = np.exp((a + 1j * w) * dt)
    rowsum = c.sum(axis=1) if diffusive else np.zeros(len(c))
    out = np.empty((n, n_steps // every), dtype=np.complex128)
    sq = beta * np.sqrt(dt)
    for s in range(n_steps):
        znew = np.empty(n, dtype=np.complex128)
        for i in range(n):
            acc = 0.0 + 0.0j
            for j in range(n):
                if c[i, j] != 0.0:
                    acc += c[i, j] * buf[j, (pos - dsteps[i, j]) % lag_max]
            drift = -(abs(z[i]) ** 2) * z[i] + k * (acc - rowsum[i] * z[i])
            noise = sq * (np.random.standard_normal() + 1j * np.random.standard_normal())  # noqa: NPY002
            znew[i] = z[i] * lin[i] + dt * drift + noise
        z = znew
        pos += 1
        for i in range(n):
            buf[i, pos % lag_max] = z[i]
        if (s + 1) % every == 0:
            out[:, (s + 1) // every - 1] = z
    return out, z, buf, pos


def simulate(
    a: float | np.ndarray,
    f_node: float | np.ndarray,
    k: float,
    md_ms: float,
    beta: float,
    duration_s: float,
    seed: int,
    transient_s: float = 5.0,
    coupling: str = "driven",
    z0_scale: float = 0.01,
    conn: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Complex z at 1 kHz after a transient, shape (80, samples).

    ``a`` (1/s) and ``f_node`` (Hz) are scalars or per region; ``k`` the global coupling,
    ``md_ms`` the mean delay, ``beta`` the noise amplitude. ``conn`` is a connectome (weights,
    lengths; :mod:`ei_shared.connectomes`), normalised by :func:`normalise`; None is the average.
    The same seed gives the same run.
    """
    if coupling not in COUPLINGS:
        raise ValueError(f"unknown coupling {coupling!r}; use one of {COUPLINGS}")
    c, lnorm = _conn(conn)
    n = len(c)
    dsteps = np.rint(md_ms / 1000.0 * lnorm / DT_S).astype(np.int64)
    np.fill_diagonal(dsteps, 0)
    lag_max = int(dsteps.max()) + 2
    rng = np.random.default_rng(seed)
    z0 = z0_scale * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    hist = np.repeat(z0[:, None], lag_max, axis=1)
    every = int(round(1 / (FS_OUT * DT_S)))
    a = np.broadcast_to(np.asarray(a, dtype=float), (n,)).copy()
    w = 2 * np.pi * np.broadcast_to(np.asarray(f_node, dtype=float), (n,))
    total = int(round((transient_s + duration_s) / DT_S))
    total -= total % every
    diff = coupling == "diffusive"
    out, *_ = _run(z0, hist, c, dsteps, a, w, k, beta, DT_S, total, every, seed, diff)
    return out[:, int(transient_s * FS_OUT) :]


def growth_rate(
    a: float | np.ndarray,
    f_node: float | np.ndarray,
    k: float,
    md_ms: float,
    coupling: str = "driven",
    duration_s: float = 4.0,
    conn: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Linear growth rate (1/s) and frequency (Hz) of the leading network mode.

    Noise-free run from a tiny random state (the cubic term is negligible at that size); the rate
    is the slope of log ||z|| over the second half, the frequency the mean phase advance there.
    """
    z = simulate(
        a, f_node, k, md_ms, 0.0, duration_s, seed=0, transient_s=0.0, coupling=coupling,
        z0_scale=1e-8, conn=conn,
    )  # fmt: skip
    t = np.arange(z.shape[1]) / FS_OUT
    h = z.shape[1] // 2
    rate = float(np.polyfit(t[h:], np.log(np.linalg.norm(z[:, h:], axis=0)), 1)[0])
    lead = np.argmax(np.abs(z[:, -1]))
    ph = np.unwrap(np.angle(z[lead, h:]))
    return rate, float(np.polyfit(t[h:], ph, 1)[0] / (2 * np.pi))


def k_crit(
    a: float | np.ndarray,
    f_node: float | np.ndarray,
    md_ms: float,
    coupling: str = "driven",
    tol: float = 0.01,
    conn: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Coupling at which the leading network mode turns unstable, and that mode's frequency (Hz).

    Bisection on :func:`growth_rate` to a relative bracket width ``tol``.
    """
    c, _ = _conn(conn)

    def rate(k: float) -> tuple[float, float]:
        return growth_rate(a, f_node, k, md_ms, coupling, conn=conn)

    lo, hi = 0.0, 2 * abs(float(np.max(a))) / np.linalg.eigvalsh(c).max()
    while rate(hi)[0] < 0:
        lo, hi = hi, 2 * hi
    while hi - lo > tol * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rate(mid)[0] < 0 else (lo, mid)
    return 0.5 * (lo + hi), rate(hi)[1]


def node_arrays(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-region damping a_n (1/s) and frequency f_n (Hz) from a point's keys.

    a_n = a - da * (1 - g_n), with g the regional gradient ``params["gradient"]`` ("pa" or
    "hier", see :func:`ei_shared.sim.regions.gradient`): ``a`` is the damping of the least damped
    regions (g = 1), the others are damped by up to ``da`` more. f_n = f_node + sigma_f * xi_n,
    xi_n standard normal from seed ``het_seed``, centred and scaled to unit SD.
    """
    from .sim.regions import gradient

    n = len(_connectome()[0])
    g = gradient(params["gradient"]) if params.get("da", 0.0) else np.ones(n)
    a = params["a"] - params.get("da", 0.0) * (1.0 - g)
    xi = np.random.default_rng(params.get("het_seed", 0)).standard_normal(n)
    xi = (xi - xi.mean()) / xi.std()
    return a, params["f_node"] + params.get("sigma_f", 0.0) * xi


def meg(z: np.ndarray) -> np.ndarray:
    """MEG-like source signal: Re z."""
    return np.real(z)


def bold(z: np.ndarray, discard_s: float = 20.0) -> np.ndarray:
    """BOLD at TR 0.72 s from the amplitude |z| (:func:`ei_shared.bold.from_drive`)."""
    return _bold.from_drive(np.abs(z), FS_OUT, discard_s=discard_s)
