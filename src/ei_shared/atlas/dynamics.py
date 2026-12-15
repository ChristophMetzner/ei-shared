"""Dynamics pass: which regime a single WC node is in, without noise.

Each parameter set is simulated twice, from a low and a high initial state.
The last ``window_s`` seconds of each run are classified:

* ``oscillation``: E still swings by more than :data:`OSC_PTP_MIN` and the swing
  is not shrinking (a limit cycle);
* otherwise a fixed point, labelled by the sigmoid gain of both populations at
  that state. Gain is the slope of the sigmoid relative to its maximum, 4·S·(1−S):

  - ``fixed_point``: both gains at least :data:`GAIN_MIN` (the node responds to input);
  - ``saturated``: a population's gain is below the limit and its input is above
    the sigmoid threshold (it sits at the ceiling);
  - ``silent``: a gain is below the limit and the input is below threshold.

The node is ``bistable`` if the two starts end in different states. A rate
threshold is not used on purpose: the noise-driven benchmark point (exc_ext 0.5)
has a mean E of only 0.02 but responds and has a proper spectrum.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: smallest sigmoid gain (fraction of its maximum slope) that counts as responsive
GAIN_MIN = 0.05
#: E must swing by more than this (peak to peak) to count as oscillating
OSC_PTP_MIN = 1e-4
#: an oscillation whose swing shrinks below this ratio between the two halves
#: of the analysis window is a decaying spiral towards a fixed point
DECAY_RATIO = 0.95
#: two fixed points closer than this (in E and I) are the same state
SAME_STATE_TOL = 1e-3

IC_LOW = (0.0, 0.0)
IC_HIGH = (0.5, 0.5)

REGIMES = ("fixed_point", "oscillation", "silent", "saturated", "bistable")
VALID_REGIMES = ("fixed_point", "oscillation")


def wc_defaults() -> dict[str, float]:
    """neurolib's WC node parameters (scalars only)."""
    from neurolib.models.wc.loadDefaultParams import loadDefaultParams

    p = loadDefaultParams()
    keys = ("tau_exc", "tau_inh", "c_excexc", "c_excinh", "c_inhexc", "c_inhinh")
    keys += ("a_exc", "a_inh", "mu_exc", "mu_inh", "exc_ext", "inh_ext")
    return {k: float(p[k]) for k in keys}


def simulate_node(
    params: dict[str, Any],
    duration_s: float,
    dt_ms: float = 0.1,
    seed: int | None = None,
    sigma_ou: float = 0.0,
    init: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One neurolib WC node; returns E and I at full resolution (1-D arrays)."""
    from neurolib.models.wc import WCModel

    model = WCModel(seed=seed)
    # Floats throughout: numba compiles neurolib's integrator once per argument type,
    # and neurolib's default inputs are ints (0), so mixing them costs a recompile.
    model.params.update(exc_ext=0.0, inh_ext=0.0)
    model.params.update({k: float(v) for k, v in params.items()})
    model.params.update(dt=float(dt_ms), duration=duration_s * 1000.0, sigma_ou=sigma_ou)
    model.params.seed = seed
    if init is not None:
        model.params.exc_init = np.array([[init[0]]])
        model.params.inh_init = np.array([[init[1]]])
    model.run()
    return np.asarray(model.exc[0], dtype=np.float64), np.asarray(model.inh[0], dtype=np.float64)


def sigmoid(x: np.ndarray | float, a: float, mu: float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-a * (x - mu)))


def node_inputs(
    exc: np.ndarray, inh: np.ndarray, p: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Total input to the E and I sigmoids (noise excluded; neurolib adds it outside)."""
    x_e = p["c_excexc"] * exc - p["c_inhexc"] * inh + p["exc_ext"]
    x_i = p["c_excinh"] * exc - p["c_inhinh"] * inh + p["inh_ext"]
    return x_e, x_i


def gains(exc: np.ndarray, inh: np.ndarray, p: dict[str, float]) -> tuple[float, float]:
    """Mean relative sigmoid gain 4·S·(1−S) of E and I over the samples given."""
    x_e, x_i = node_inputs(exc, inh, p)
    s_e = sigmoid(x_e, p["a_exc"], p["mu_exc"])
    s_i = sigmoid(x_i, p["a_inh"], p["mu_inh"])
    return float(np.mean(4 * s_e * (1 - s_e))), float(np.mean(4 * s_i * (1 - s_i)))


def oscillation_frequency(x: np.ndarray, fs: float) -> float:
    """Frequency (Hz) from interpolated upward mean crossings; NaN if fewer than 3."""
    y = x - x.mean()
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if idx.size < 3:
        return float("nan")
    t = (idx + y[idx] / (y[idx] - y[idx + 1])) / fs
    return float((t.size - 1) / (t[-1] - t[0]))


def describe(exc: np.ndarray, inh: np.ndarray, p: dict[str, float], fs: float) -> dict[str, Any]:
    """Classify one noise-free run (only the analysis window is passed in)."""
    half = exc.size // 2
    ptp = float(np.ptp(exc))
    ptp_first, ptp_second = float(np.ptp(exc[:half])), float(np.ptp(exc[half:]))
    decaying = ptp_second < DECAY_RATIO * ptp_first
    g_e, g_i = gains(exc, inh, p)
    out = {
        "mean_e": float(exc.mean()),
        "mean_i": float(inh.mean()),
        "amp_e": ptp,
        "gain_e": g_e,
        "gain_i": g_i,
        "settled": bool(ptp <= OSC_PTP_MIN or not decaying),
        "osc_freq_hz": float("nan"),
    }
    if ptp > OSC_PTP_MIN and not decaying:
        out["regime"] = "oscillation"
        out["osc_freq_hz"] = oscillation_frequency(exc, fs)
        return out
    # Fixed point (possibly still spiralling in): judge the state it is heading to.
    e_end, i_end = exc[-1:], inh[-1:]
    g_e, g_i = gains(e_end, i_end, p)
    x_e, x_i = node_inputs(e_end, i_end, p)
    out["gain_e"], out["gain_i"] = g_e, g_i
    if g_e >= GAIN_MIN and g_i >= GAIN_MIN:
        out["regime"] = "fixed_point"
    elif (g_e < GAIN_MIN and x_e[0] > p["mu_exc"]) or (g_i < GAIN_MIN and x_i[0] > p["mu_inh"]):
        out["regime"] = "saturated"
    else:
        out["regime"] = "silent"
    return out


def _same_state(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["regime"] != b["regime"]:
        return False
    if a["regime"] == "oscillation":
        return True
    return (
        abs(a["mean_e"] - b["mean_e"]) < SAME_STATE_TOL
        and abs(a["mean_i"] - b["mean_i"]) < SAME_STATE_TOL
    )


def classify(
    params: dict[str, Any],
    duration_s: float = 5.0,
    window_s: float = 2.0,
    dt_ms: float = 0.1,
) -> dict[str, Any]:
    """Regime of one WC node with ``params`` (others at neurolib defaults), noise-free.

    Returns ``regime`` plus the description of the run from the low start
    (``mean_e``, ``amp_e``, ``osc_freq_hz``, gains, ...) and the regime and mean E
    reached from the high start. About 10 ms with the default durations.
    """
    p = wc_defaults()
    p.update({k: float(v) for k, v in params.items()})
    n_window = round(window_s * 1000.0 / dt_ms)
    fs = 1000.0 / dt_ms
    runs = []
    for init in (IC_LOW, IC_HIGH):
        exc, inh = simulate_node(params, duration_s, dt_ms, seed=0, init=init)
        runs.append(describe(exc[-n_window:], inh[-n_window:], p, fs))
    low, high = runs
    out = dict(low)
    out["regime_low"] = low["regime"]
    out["regime_high"] = high["regime"]
    out["mean_e_high"] = high["mean_e"]
    out["settled"] = bool(low["settled"] and high["settled"])
    if not _same_state(low, high):
        out["regime"] = "bistable"
    return out
