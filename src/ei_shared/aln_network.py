"""ALN whole-brain network: the E/I control model (decision 2026-12-19).

neurolib's AdEx mean-field model (ALN) on its 80-region 'hcp' connectome, integrated with
:mod:`ei_shared.aln` (neurolib's scheme with per-region parameters). Long-range input
c_gl * Ke_gl * sum_j C_ij r_E,j(t - L_ij / v) drives E.

- Node "2 Hz s3" (:data:`NODE`): uncoupled rate_E 2.0 Hz, rate_I 3.1 Hz, slowest oscillatory
  mode 9.6 Hz damped at -8.8 /s; a fixed point under all one-at-a-time +-10 % parameter changes.
- Regional differences: J_ei scaled along a gradient (:func:`jei_gradient`).
- Each region is held at its own uncoupled E rate by a constant E input offset (:func:`hold`),
  so coupling changes the dynamics around the operating point, not the operating point.
- :func:`threshold`: coupling at which the slowest network mode stops decaying (noise-free).
- :func:`simulate`: noise-driven runs of any length, integrated in 7.2 s chunks that continue
  the full state (bit-identical to one run of the same length and seeds).
- Readouts v1 (:func:`readouts`): MEG = sum of absolute synaptic currents onto E
  (|Jee seem| + |Jei seim|); BOLD = balloon model driven by its 1-45 Hz envelope.

How the node, gradient and readouts were chosen: docs/aln_assessment.md, docs/control_models.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from . import bold as _bold

NODE = {  # "2 Hz s3": robust search with rate_E floor 2 Hz, seed 3 (docs/aln_assessment.md)
    "mue_ext_mean": 0.6992377216990533,
    "mui_ext_mean": 0.6538292147715299,
    "tau_se": 1.740000463817424,
    "tau_si": 19.771345350113545,
    "de": 10.86298524410098,
    "di": 8.541483598580406,
    "Jee_max": 1.5280766031413833,
    "Jie_max": 2.4733887622622803,
    "Jei_max": -1.771009190390206,
    "Jii_max": -1.549858899261268,
    "sigmae_ext": 2.892187246783741,
    "sigmai_ext": 2.6759543596993263,
}
SETTLE_MS = 3000.0
RESP_MS = 3000.0
KICK_AMP = 0.02  # mV/ms for 1 ms
FIT_FROM_MS, WIN_MS = 500.0, 100.0
CHUNK_MS = 7200.0
TRANSIENT_MS = 7200.0
FS_OUT = 1000.0
BOLD_BAND = (1.0, 45.0)
STATE_KEYS = (  # outputs 3-15 of aln.time_integration -> initial values of the next chunk
    "mufe_init", "mufi_init", None, "seem_init", "seim_init", "siem_init", "siim_init",
    "seev_init", "seiv_init", "siev_init", "siiv_init", "mue_ou", "mui_ou",
)  # fmt: skip


def jei_gradient(kind: str | None, lo: float, hi: float, node: dict | None = None) -> dict:
    """Node parameters with J_ei,n = J_ei * (lo + (hi - lo) * g_n).

    g is the regional gradient ``kind`` ("pa" or "hier", :func:`ei_shared.sim.regions.gradient`;
    g = 1 at the posterior or sensory end); None gives identical regions at ``hi``.
    """
    from .sim.regions import gradient

    base = NODE if node is None else node
    g = np.ones(80) if kind is None else gradient(kind)
    return dict(base, Jei_max=base["Jei_max"] * (lo + (hi - lo) * g))


@lru_cache(maxsize=1)
def _base_params() -> dict:
    from neurolib.models.aln import ALNModel
    from neurolib.utils.loadData import Dataset

    ds = Dataset("hcp")
    return dict(ALNModel(Cmat=ds.Cmat, Dmat=ds.Dmat, seed=0).params)


Connectome = tuple[np.ndarray, np.ndarray]


def params(
    c_gl: float, signal_v: float, node: dict | None = None, conn: Connectome | None = None, **extra
) -> dict:
    """Full neurolib parameter dict: network, node parameters, no noise unless in ``extra``.

    ``conn`` (weights, lengths in mm; :mod:`ei_shared.connectomes`) replaces the average
    connectome.
    """
    q = dict(_base_params())
    if conn is not None:
        q["Cmat"], q["lengthMat"] = (np.asarray(m, dtype=float) for m in conn)
    q.update(NODE if node is None else node)
    q.update({"c_gl": float(c_gl), "signalV": float(signal_v), "sigma_ou": 0.0})
    q.update(extra)
    n = q["N"]
    q["mue_ou"] = np.asarray(q["mue_ext_mean"], dtype=float) * np.ones(n)
    q["mui_ou"] = np.asarray(q["mui_ext_mean"], dtype=float) * np.ones(n)
    return q


def run(q: dict, duration_ms: float, ext: np.ndarray | float = 0.0):
    """rates_exc, rates_inh (Hz, regions x samples incl. the initial history) and dt (ms)."""
    from . import aln

    q = dict(q, duration=duration_ms, ext_exc_current=ext)
    out = aln.time_integration(q)
    return out[1], out[2], float(q["dt"])


def _ext(q: dict, offset: np.ndarray | None, n_samp: int) -> np.ndarray | float:
    if offset is None:
        return 0.0
    return np.repeat(np.asarray(offset, dtype=float)[:, None], n_samp, axis=1)


def isolated(signal_v: float, node: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each region's uncoupled E rate (Hz) and gain d rate_E / d mue_ext (Hz per mV/ms)."""
    q = params(0.0, signal_v, node)
    mue = np.asarray(q["mue_ext_mean"], dtype=float) * np.ones(q["N"])
    rates = []
    for d in (0.0, -0.01, 0.01):
        re, _, dt = run(params(0.0, signal_v, dict(node or NODE, mue_ext_mean=mue + d)), SETTLE_MS)
        rates.append(re[:, -int(round(500 / dt)) :].mean(1))
    return rates[0], (rates[2] - rates[1]) / 0.02


def hold(
    c_gl: float,
    signal_v: float,
    node: dict | None = None,
    tol_hz: float = 0.005,
    max_iter: int = 30,
    conn: Connectome | None = None,
) -> tuple[np.ndarray, dict]:
    """Per-region E input offset (mV/ms) that keeps every region at its own uncoupled E rate.

    The network input passes through the synaptic gating (mean and variance), so it cannot be
    cancelled exactly; instead the E rate is held, noise-free, by damped Newton steps with each
    region's uncoupled gain. Takes about 10 s.
    """
    r_star, gain = isolated(signal_v, node)
    q = params(c_gl, signal_v, node, conn)
    offset = np.zeros(q["N"])
    for it in range(max_iter):  # noqa: B007 - reported after the loop
        re, _, dt = run(q, SETTLE_MS, _ext(q, offset, 1))
        err = re[:, -int(round(500 / dt)) :].mean(1) - r_star
        if np.abs(err).max() < tol_hz:
            break
        offset -= 0.8 * err / gain
    return offset, {
        "r_star_mean": float(r_star.mean()),
        "hold_iter": it,
        "hold_err": float(np.abs(err).max()),
    }


def response(
    c_gl: float,
    signal_v: float,
    seed: int = 0,
    node: dict | None = None,
    held: bool = False,
    offset: np.ndarray | None = None,
    conn: Connectome | None = None,
) -> dict:
    """Steady state and slowest mode (growth rate 1/s, frequency Hz) at one coupling, noise-free.

    Two runs from the same settled start, one with a 1 ms pulse to E along a random spatial
    pattern; the RMS of their difference in 100 ms windows decays at the slowest mode's rate.
    ``state`` is "fixed_point", "limit_cycle" or "nan". ``held`` computes the hold for this
    point; a given ``offset`` is used as it is (e.g. a baseline hold kept under a perturbation).
    """
    q = params(c_gl, signal_v, node, conn)
    info = {}
    if held and offset is None:
        offset, info = hold(c_gl, signal_v, node, conn=conn)
    total = SETTLE_MS + RESP_MS
    re, ri, dt = run(q, total, _ext(q, offset, 1))
    n_samp = re.shape[1]
    k0 = n_samp - int(round(RESP_MS / dt))
    pre = re[:, k0 - int(round(500 / dt)) : k0]
    out = {
        **info,
        "held": held or offset is not None,
        "offset_min": float(offset.min()) if offset is not None else 0.0,
        "offset_max": float(offset.max()) if offset is not None else 0.0,
        "c_gl": c_gl,
        "signal_v": signal_v,
        "rate_e_mean": float(pre.mean()),
        "rate_e_min": float(pre.mean(1).min()),
        "rate_e_max": float(pre.mean(1).max()),
        "rate_i_mean": float(ri[:, k0 - int(round(500 / dt)) : k0].mean()),
        "osc_sd": float(pre.std(1).max()),
        "osc_sd_early": float(
            re[:, k0 - int(round(1500 / dt)) : k0 - int(round(1000 / dt))].std(1).max()
        ),
    }
    if not np.isfinite(re).all():
        return out | {"state": "nan"}
    # self-sustained if still oscillating at the end and not decaying over the last 1.5 s
    big = out["osc_sd"] > 1e-3 * max(out["rate_e_mean"], 1e-3) + 1e-6
    if big and out["osc_sd"] >= 0.9 * out["osc_sd_early"]:
        return out | {"state": "limit_cycle"}
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(q["N"])
    w /= np.linalg.norm(w)
    ext = np.zeros_like(re) if offset is None else _ext(q, offset, re.shape[1])
    ext[:, k0 : k0 + int(round(1.0 / dt))] += KICK_AMP * w[:, None] * np.sqrt(q["N"])
    re_k, _, _ = run(q, total, ext)
    dev = (re_k - re)[:, k0:]
    win = int(round(WIN_MS / dt))
    nwin = dev.shape[1] // win
    rms = np.sqrt((dev[:, : nwin * win] ** 2).reshape(dev.shape[0], nwin, win).mean(axis=(0, 2)))
    t = (np.arange(nwin) + 0.5) * WIN_MS / 1000
    use = (t * 1000 >= FIT_FROM_MS) & (rms > 0)
    growth = float(np.polyfit(t[use], np.log(rms[use]), 1)[0]) if use.sum() > 3 else np.nan
    late = dev[:, int(round(FIT_FROM_MS / dt)) :: int(round(1 / dt))]  # 1 kHz
    spec = (np.abs(np.fft.rfft(late - late.mean(1, keepdims=True), axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(late.shape[1], 1e-3)
    band = (f >= 1) & (f <= 60)
    pattern = np.sqrt((late**2).mean(1))
    pr = float(pattern.sum() ** 2 / (len(pattern) * (pattern**2).sum()))
    return out | {
        "state": "fixed_point",
        "growth": growth,
        "freq": float(f[band][np.argmax(spec[band])]),
        "participation": pr,
        "pattern": (pattern / pattern.max()).tolist(),
        "rms_first": float(rms[0]),
        "rms_last": float(rms[-1]),
    }


def threshold(
    signal_v: float,
    node: dict | None = None,
    lo: float = 0.0,
    hi: float = 0.3,
    tol: float = 0.002,
    conn: Connectome | None = None,
) -> tuple[float, dict]:
    """Coupling c_gl at which the held network's slowest mode stops decaying (bisection).

    A point counts as above threshold if it oscillates by itself or its growth rate is >= 0.
    Returns the upper end of the final bracket and the response just below it.
    """
    below = response(lo, signal_v, node=node, held=True, conn=conn)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = response(mid, signal_v, node=node, held=True, conn=conn)
        if r["state"] == "fixed_point" and r["growth"] < 0:
            lo, below = mid, r
        else:
            hi = mid
    return hi, below


def n_chunks_of(total_s: float) -> int:
    """Chunks of one :func:`simulate` run, the transient included (seeds it needs)."""
    return int(np.ceil(total_s * 1000.0 / CHUNK_MS)) + 1


def simulate(
    node: dict,
    c_gl: float,
    signal_v: float,
    offset: np.ndarray | None,
    sigma_ou: float,
    seed: int,
    total_s: float,
    syn_s: float = 0.0,
    chunk_seeds: Sequence[int] | None = None,
    conn: Connectome | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """E rates (Hz) at 1 kHz after a 7.2 s transient, float32, shape (regions, samples).

    Noise: OU input sigma_ou on mue and mui of every region; chunk k (0 = transient) uses seed
    100000 * seed + k, or ``chunk_seeds[k]`` if given (at least :func:`n_chunks_of` 32-bit
    seeds, e.g. from :func:`ei_shared.network.chunk_seeds`; then ``seed`` is not used). With
    syn_s > 0 also returns the synaptic input to E over the first syn_s seconds, float32, shape
    (2, regions, samples): [0] Jee_max * seem, [1] Jei_max * seim (mV/ms). ``conn`` as in
    :func:`params`.
    """
    from . import aln

    q = params(c_gl, signal_v, node, conn, sigma_ou=sigma_ou)
    q["ext_exc_current"] = 0.0 if offset is None else np.asarray(offset, dtype=float)[:, None]
    dt = float(q["dt"])
    every = int(round(1000.0 / (FS_OUT * dt)))
    n_chunks = n_chunks_of(total_s) - 1
    if chunk_seeds is not None and len(chunk_seeds) < n_chunks + 1:
        raise ValueError(f"need {n_chunks + 1} chunk seeds, got {len(chunk_seeds)}")
    out, syn = [], []
    n_syn = int(round(syn_s * FS_OUT))
    for k in range(n_chunks + 1):
        q["duration"] = TRANSIENT_MS if k == 0 else CHUNK_MS
        q["seed"] = 100000 * seed + k if chunk_seeds is None else int(chunk_seeds[k])
        rec = k > 0 and sum(x.shape[2] for x in syn) < n_syn
        res = aln.time_integration(q, record_every=every if rec else 0)
        if rec:
            syn.append(res[16].astype(np.float32))
        re, ri, ia = res[1], res[2], res[5]
        n_steps = len(res[0])
        hist = re.shape[1] - n_steps
        if k > 0:
            new = re[:, hist:]
            out.append(new.reshape(len(new), -1, every).mean(axis=2).astype(np.float32))
        q["rates_exc_init"] = re[:, -hist:].copy()
        q["rates_inh_init"] = ri[:, -hist:].copy()
        q["IA_init"] = ia[:, -hist:].copy()
        for key, val in zip(STATE_KEYS, res[3:16], strict=True):
            if key is not None:
                q[key] = np.asarray(val).copy()
    e = np.concatenate(out, axis=1)[:, : int(round(total_s * FS_OUT))]
    if n_syn == 0:
        return e
    return e, np.concatenate(syn, axis=2)[:, :, :n_syn]


def syn_abs(syn: np.ndarray) -> np.ndarray:
    """MEG proxy v1 from :func:`simulate`'s synaptic input: |Jee seem| + |Jei seim| (float32).

    Jee seem >= 0 and Jei seim <= 0, so this is their difference.
    """
    return syn[0] - syn[1]


def readouts(
    node: dict,
    c_gl: float,
    signal_v: float,
    offset: np.ndarray | None,
    sigma_ou: float,
    seed: int,
    total_s: float,
    discard_s: float = 20.0,
    chunk_seeds: Sequence[int] | None = None,
    conn: Connectome | None = None,
) -> dict[str, np.ndarray]:
    """Readouts v1 of one run: "meg" (syn_abs, 1 kHz, float32), "bold" (TR 0.72 s), "rate_e".

    BOLD is driven by the 1-45 Hz Hilbert envelope of syn_abs (broadband band-limited power).
    ``chunk_seeds`` and ``conn`` as in :func:`simulate`.
    """
    e, s = simulate(
        node, c_gl, signal_v, offset, sigma_ou, seed, total_s, syn_s=total_s,
        chunk_seeds=chunk_seeds, conn=conn,
    )  # fmt: skip
    meg = syn_abs(s)
    del s
    drive = _bold.band_envelope(meg, BOLD_BAND, FS_OUT)
    return {"meg": meg, "bold": _bold.from_drive(drive, FS_OUT, discard_s=discard_s), "rate_e": e}
