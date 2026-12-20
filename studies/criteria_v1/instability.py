"""Where does the delayed network start to oscillate? Noise-free growth of a small perturbation.

The linear stability measure in ei_shared.control.linear ignores conduction delays. Here the
full model runs without noise from its fixed point plus a 1e-4 random kick; the growth rate of
E's spread over time (1/s; > 0: the fixed point is unstable) and the dominant frequency of the
surviving activity are measured, per global-coupling factor.
"""

import linear_score as ls
import numpy as np

from ei_shared import network
from ei_shared.control import linear

WINDOW_MS = 250.0


def held(row: dict, k_factor: float) -> tuple[dict, dict]:
    """Scale global coupling by ``k_factor`` but keep the fixed point: each node's exc_ext is
    lowered by the extra mean network input it receives there, so only the coupling gain (the
    Jacobian's network part) grows. Makes exc_ext region-specific."""
    params, node = ls.setup(row)
    fp0 = linear.fixed_point(params, node)
    cmat = np.asarray(params["Cmat"], dtype=float)
    extra = (k_factor - 1.0) * float(row["K_gl"]) * cmat @ fp0.exc
    params["K_gl"] = float(row["K_gl"]) * k_factor
    node = dict(node, exc_ext=float(row["exc_ext"]) - extra)
    return params, node


def growth(
    row: dict, k_factor: float, duration_ms: float = 4000.0, seed: int = 0, hold: bool = False
) -> dict:
    if hold:
        params, node = held(row, k_factor)
    else:
        params, node = ls.setup(dict(row, K_gl=float(row["K_gl"]) * k_factor))
    params["sigma_ou"] = 0.0
    fp = linear.fixed_point(params, node)
    rng = np.random.default_rng(seed)
    n = len(fp.exc)
    params["exc_init"] = (fp.exc + 1e-4 * rng.standard_normal(n))[:, None]
    params["inh_init"] = fp.inh[:, None]
    r = network.simulate(params, node, duration_ms=duration_ms, seed=seed)
    e = r.exc - r.exc.mean(axis=1, keepdims=True)
    step = int(WINDOW_MS / float(params["dt"]))
    nw = e.shape[1] // step
    sd = np.array([e[:, k * step : (k + 1) * step].std() for k in range(nw)])
    t_s = (np.arange(nw) + 0.5) * WINDOW_MS / 1000
    late = t_s > duration_ms / 2000
    rate = float(np.polyfit(t_s[late], np.log(sd[late] + 1e-300), 1)[0])
    x = e[:, -int(2000 / float(params["dt"])) :]
    spec = (np.abs(np.fft.rfft(x, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(x.shape[1], float(params["dt"]) / 1000)
    spec[f < 1] = 0
    return {
        "k_factor": k_factor,
        "K_gl": float(params["K_gl"]),
        "fp_converged": fp.converged,
        "fp_single": fp.same_state,
        "rate_per_s": rate,
        "kick_ratio": float(sd[-1] / sd[0]),
        "lin_eig": fp.max_real_eig,
        "final_sd": float(sd[-1]),
        "peak_hz": float(f[np.argmax(spec)]),
        "mean_e": float(r.exc.mean()),
    }
