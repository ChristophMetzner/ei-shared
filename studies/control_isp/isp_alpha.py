"""The published alpha WC set with inhibitory plasticity (ISP), checked with criteria-v0.

Parameter set: Deco et al. 2009 as used by Abeysuriya et al. 2018 (tau_E 10 ms, tau_I 20 ms,
c_EE 3.5, c_IE 2.5, c_EI 3.75, c_II 0, sigmoid gain 4 and threshold 1, P 0.31), mapped onto
neurolib's WC equations, which add the refractory factor (1 - E). See docs/wc_literature.md.

ISP (Vogels et al. 2011; Abeysuriya 2018): tau_isp dc_inhexc/dt = I (E - rho) per node. With
plasticity slow against the node dynamics, its end state at a stable fixed point is E = rho in
every node. That end state has a closed form (``isp_weights``); ``learn`` runs the rule itself
to show that it gets there.

Two ways to combine ISP with the perturbation criteria:
  frozen    learn the weights once, freeze them (as Hellyer 2016 did), then apply criteria-v0
            unchanged: does a balanced network have more headroom?
  readapt   after a perturbation, let ISP re-learn before the perturbed checks (H4, H5).

usage: python studies/control_isp/isp_alpha.py <out-folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq

from ei_shared import network
from ei_shared.control import criteria as cr

ALPHA_SET = dict(
    tau_exc=10.0, tau_inh=20.0, c_excexc=3.5, c_excinh=3.75, c_inhinh=0.0,
    a_exc=4.0, a_inh=4.0, mu_exc=1.0, mu_inh=1.0, exc_ext=0.31, inh_ext=0.0,
)  # fmt: skip
SIGMA_OU = 0.002
RHOS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
K_GLS = (0.1, 0.2, 0.4, 0.8, 1.6)


def isp_weights(params: dict, node: dict, rho: float) -> np.ndarray:
    """Per-node c_inhexc at which every node's fixed point has E = rho (the ISP end state).

    NaN where no non-negative weight reaches rho (the node is driven too hard or too little).
    """
    cmat = np.asarray(params["Cmat"])
    n = len(cmat)
    a = network.node_arrays(params, node, n)
    # E-equation at E = rho: rho = (1 - rho) S_E(x_E)  =>  x_E = mu + logit(rho / (1 - rho)) / a
    s = rho / (1 - rho)
    x_e = a["mu_exc"] + np.log(s / (1 - s)) / a["a_exc"]
    # I-equation at E = rho: I = (1 - I) S_I(c_EI rho - c_II I + inh_ext), solved per node
    inh = np.empty(n)
    for k in range(n):

        def f(i, k=k):
            x = a["c_excinh"][k] * rho - a["c_inhinh"][k] * i + a["inh_ext"][k]
            return (1 - i) / (1 + np.exp(-a["a_inh"][k] * (x - a["mu_inh"][k]))) - i

        inh[k] = brentq(f, 0.0, 1.0)
    drive = a["c_excexc"] * rho + params["K_gl"] * cmat.sum(axis=1) * rho + a["exc_ext"]
    w = (drive - x_e) / inh
    return np.where(w >= 0, w, np.nan)


def learn(params, node, rho, w0, *, tau_isp_ms=150.0, chunk_ms=50.0, n_chunks=5000, tol=1e-4):
    """Run the ISP rule (noise-free) from ``w0``; returns weights, trace of max abs(E - rho)."""
    p = dict(params, sigma_ou=0.0)
    w = np.array(w0, dtype=float)
    trace = []
    init = None
    for _ in range(n_chunks):
        q = dict(p)
        if init is not None:
            q["exc_init"], q["inh_init"] = init
        r = network.simulate(q, {**node, "c_inhexc": w}, duration_ms=chunk_ms, seed=0,
                             init=(0.05, 0.05) if init is None else None)  # fmt: skip
        hist = int(
            np.max(np.around(network.default_params()["lengthMat"] / p["signalV"] / p["dt"]))
        )
        init = (r.exc[:, -hist - 1 :], r.inh[:, -hist - 1 :])
        dw = (r.inh * (r.exc - rho)).mean(axis=1) * chunk_ms / tau_isp_ms
        w = np.maximum(w + dw, 0.0)
        err = float(np.abs(r.exc[:, -1] - rho).max())
        trace.append(err)
        if err < tol and np.abs(dw).max() < tol:
            break
    return w, np.array(trace)


def candidate(rho: float, k_gl: float, extra: dict | None = None) -> dict | None:
    node = {**ALPHA_SET, **(extra or {})}
    params, _ = cr._split({"K_gl": k_gl, "sigma_ou": SIGMA_OU})
    w = isp_weights(params, node, rho)
    if np.isnan(w).any():
        return None
    return {**node, "c_inhexc": w, "K_gl": k_gl, "sigma_ou": SIGMA_OU}


def _flat(d: dict) -> dict:
    return {k: v for k, v in d.items() if not isinstance(v, (list, dict, np.ndarray))}


def screen_point(rho: float, k_gl: float) -> dict:
    c = candidate(rho, k_gl)
    row = {"rho": rho, "K_gl": k_gl}
    if c is None:
        return {**row, "reachable": False}
    w = c["c_inhexc"]
    row.update(
        reachable=True, w_min=float(w.min()), w_median=float(np.median(w)), w_max=float(w.max())
    )
    return {**row, **_flat(cr.evaluate(c, stage="screen"))}


def full_frozen(rho: float, k_gl: float) -> dict:
    return {"rho": rho, "K_gl": k_gl, **_flat(cr.evaluate(candidate(rho, k_gl), stage="full"))}


def readapt_checks(rho: float, k_gl: float) -> dict:
    """H4/H5 when ISP re-learns after each perturbation (c_inhexc acts as an efficacy factor g
    on the plastic weight, so the learned weight compensates it: w -> w / g)."""
    t = cr.THRESHOLDS
    base_c = candidate(rho, k_gl)
    params, node = cr._split(base_c)
    seeds = [1000 + k for k in range(t["n_seeds"])]
    base = cr.noisy_runs(params, node, seeds)
    out = {"rho": rho, "K_gl": k_gl}
    targets = cr.target_nodes()
    for level, factors in (("h4", t["full"]), ("h5", t["half"])):
        for key in factors:
            for where, nodes in (("all", None), ("target", targets)):
                if level == "h5" and where == "target":
                    continue
                pn = cr.perturbed(node, params, factors, key, nodes)
                if key == "c_inhexc":
                    # efficacy g times the plastic weight: ISP learns w / g, so g * w and with
                    # it the whole steady state return exactly to the unperturbed network
                    pn["c_inhexc"] = node["c_inhexc"]
                    out[f"{level}_{key}_{where}_fully_compensated"] = "yes"
                else:
                    pn["c_inhexc"] = isp_weights(params, pn, rho)
                    if np.isnan(pn["c_inhexc"]).any():
                        out[f"{level}_{key}_{where}"] = False
                        continue
                d = cr.check_dynamics(params, pn)
                ok = d["stable"] and d["responsive"]
                if level == "h4":
                    sd = cr.noisy_runs(params, pn, seeds[:1])["sd_e"].max() if ok else np.nan
                    out[f"h4_{key}_{where}"] = bool(ok and sd <= t["sd_e_max_perturbed"])
                    out[f"h4_{key}_{where}_max_sd_e"] = float(sd)
                else:
                    if not ok:
                        out[f"h5_{key}"] = False
                        continue
                    eff = cr._effect(base, cr.noisy_runs(params, pn, seeds))
                    best = max(eff, key=eff.get)
                    out[f"h5_{key}"] = bool(eff[best] >= t["effect_min"])
                    out[f"h5_{key}_best"] = f"{best} {eff[best]:.1f}"
    out["H4"] = all(v for k, v in out.items() if k.startswith("h4_") and isinstance(v, bool))
    out["H5"] = all(v for k, v in out.items() if k.startswith("h5_") and isinstance(v, bool)
                    )  # fmt: skip
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    # 1. does the rule itself reach the closed-form end state? (one point, from uniform 2.5)
    params, _ = cr._split({"K_gl": 0.4, "sigma_ou": 0.0})
    w_star = isp_weights(params, ALPHA_SET, 0.08)
    w_learned, trace = learn(params, ALPHA_SET, 0.08, np.full(80, 2.5))
    print(
        f"ISP rule: {len(trace)} chunks, final max|E-rho| {trace[-1]:.2e}, "
        f"max|w - closed form| {np.nanmax(np.abs(w_learned - w_star)):.2e}",
        flush=True,
    )

    # 2. screen over target rate and coupling with the learned (frozen) weights
    grid = [(r, k) for r in RHOS for k in K_GLS]
    path = out / "isp_screen.parquet"
    if path.exists():
        s = pd.read_parquet(path)
    else:
        s = pd.DataFrame(Parallel(n_jobs=4)(delayed(screen_point)(r, k) for r, k in grid))
        s.to_parquet(path)
    cols = ["rho", "K_gl", "w_min", "w_median", "w_max", "H1", "H2", "H3", "peak_hz_median",
            "clear_peak_share", "max_sd_e"]  # fmt: skip
    print(s[[c for c in cols if c in s]].round(3).to_string(index=False), flush=True)

    # 3. full criteria for passing points with clear peaks: frozen weights, and with re-learning
    good = s[s.get("passed", False).fillna(False).astype(bool) & (s["clear_peak_share"] >= 0.5)]
    print(f"{len(good)} screen passes with clear peaks", flush=True)
    pts = list(zip(good["rho"], good["K_gl"], strict=True))
    fz = pd.DataFrame(Parallel(n_jobs=4)(delayed(full_frozen)(r, k) for r, k in pts))
    ra = pd.DataFrame(Parallel(n_jobs=4)(delayed(readapt_checks)(r, k) for r, k in pts))
    if len(pts):
        fz.to_parquet(out / "isp_full_frozen.parquet")
        ra.to_parquet(out / "isp_full_readapt.parquet")
        print(
            "frozen:\n",
            fz.filter(
                regex=r"^(rho|K_gl|H\d|h4_.*(all|target)$|h5_[a-z_]+$|peak_hz_median|clear_peak_share|passed)"
            ).to_string(index=False),
        )
        print(
            "readapt:\n",
            ra.filter(regex=r"^(rho|K_gl|H\d|h4_.*(all|target)$|h5_[a-z_]+$)").to_string(
                index=False
            ),
        )
    print("done", flush=True)
