"""criteria-v1, search step 1: score a Wilson-Cowan candidate against F1-F3 with the linear model.

Everything comes from the linearisation at the noise-free fixed point (ei_shared.control.linear),
so a candidate takes seconds instead of minutes. The proxies (checked against simulation before
use; see docs/control_v2.md):

- F1 (BOLD FC): correlation of E at zero frequency; pattern r with the HCP group FC and mean.
- F2 (MEG AEC): from the cross-spectra of the current proxy in the band. For Gaussian signals the
  correlation of slow envelope fluctuations is sum_f |S_xy|^2 / sqrt(sum_f S_xx^2 sum_f S_yy^2)
  (raw). For the orthogonalised AEC only the lagged (imaginary) part is kept:
  sum_f (Im S_xy)^2 / ... . Both are approximations.
- F3 (spectra): the proxy spectrum, fitted with the MEG reference settings (fit_region, relpow).

Targets come from the local targets file (restricted, never in the repository); outputs that
contain scores must also be written outside the repository.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from ei_shared import network
from ei_shared.control import THRESHOLDS, linear

_spec = importlib.util.spec_from_file_location(
    "empirical_targets", Path(__file__).with_name("empirical_targets.py")
)
et = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(et)

SIGMA = 0.002
FREQS_HZ = np.arange(1.0, 90.01, 0.5)
IU = np.triu_indices(80, 1)
NODE_KEYS = (
    "tau_exc",
    "tau_inh",
    "c_excexc",
    "c_excinh",
    "c_inhexc",
    "c_inhinh",
    "exc_ext",
    "inh_ext",
)
F2_BANDS = ("alpha", "beta")
F2_HARD = ("alpha",)  # beta is reported only (decision 2026-12-19, docs/criteria_v1.md)
HARD_TESTS = ("F1a", "F1b", "F2a_alpha", "F2b_alpha", "F3a", "F3b", "F3d")


def load_targets(path: str | Path) -> dict:
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    from neurolib.utils.loadData import Dataset

    t["_hcp_fc"] = np.mean(Dataset("hcp").FCs, axis=0)[IU]
    t["_sets"] = et.region_sets()
    return t


def setup(row: dict) -> tuple[dict, dict]:
    params = network.default_params()
    params.update(
        {"K_gl": float(row["K_gl"]), "signalV": float(row["signalV"]), "sigma_ou": SIGMA, "dt": 0.1}
    )
    return params, {k: float(row[k]) for k in NODE_KEYS}


def _in(x: float, rng: dict) -> bool:
    return bool(rng["p05"] <= x <= rng["p95"])


def _r(a: np.ndarray, b: np.ndarray) -> float:
    if not (np.all(np.isfinite(a)) and np.std(a) > 0):
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def node_damped(a: np.ndarray, n: int) -> bool:
    """A1: every node's own 2x2 block (no coupling) has eigenvalues with negative real part."""
    for k in range(n):
        idx = [k, n + k]
        if np.linalg.eigvals(a[np.ix_(idx, idx)]).real.max() >= 0:
            return False
    return True


def band_aec_proxy(sp: linear.Spectra, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """(raw, orth) envelope-correlation proxies of the proxy signal in a band."""
    sel = (sp.freqs_hz >= band[0]) & (sp.freqs_hz <= band[1])
    s = sp.cross_proxy[sel]  # (F, N, N)
    pw = np.real(np.einsum("fii->fi", s))
    norm = np.sqrt(np.outer((pw**2).sum(0), (pw**2).sum(0)))
    raw = (np.abs(s) ** 2).sum(0) / norm
    orth = (np.imag(s) ** 2).sum(0) / norm
    return raw, orth


def evaluate(row: dict, t: dict) -> dict:
    params, node = setup(row)
    out: dict = {}
    fp = linear.fixed_point(params, node)
    n = len(fp.exc)
    a, _ = linear.jacobian(params, node, fp.exc, fp.inh)
    out["L1"] = bool(fp.converged and fp.same_state and fp.max_real_eig < 0)
    out["L2"] = bool(fp.min_gain >= THRESHOLDS["gain_min"])
    out["A1"] = node_damped(a, n)
    out["max_real_eig"] = fp.max_real_eig
    out["mean_e"] = float(fp.exc.mean())
    if not (out["L1"] and out["L2"] and out["A1"]):
        return out | {"hard_pass": False, "score": 0.0}
    return out | features(params, node, fp, t)


def features(params: dict, node: dict, fp: linear.FixedPoint, t: dict) -> dict:
    """F1-F3 from the linearisation at a (stable) fixed point, with the hard checks and score."""
    out: dict = {}
    n = len(fp.exc)

    # F1
    fc0 = linear.zero_freq_fc(params, node, fp)[IU]
    out["f1_r"] = _r(fc0, t["_hcp_fc"])
    out["f1_mean"] = float(fc0.mean())
    out["F1a"] = out["f1_r"] >= 0.40
    out["F1b"] = 0.235 <= out["f1_mean"] <= 0.491  # HCP subject range (public data)

    # spectra and cross-spectra of the proxy
    sp = linear.spectra(params, node, fp, freqs_hz=FREQS_HZ, cross_proxy=True)
    fits = [et.fit_region(FREQS_HZ, sp.proxy[:, j]) for j in range(n)]
    col = {k: np.array([x[k] for x in fits]) for k in fits[0]}
    rp = et.relpow(FREQS_HZ, sp.proxy.T)
    sets = t["_sets"]
    post = sets["posterior"]
    f3 = t["f3"]
    out["exponent"] = float(np.nanmedian(col["exponent"]))
    out["alpha_hz"] = float(np.nanmedian(col["alpha_cf"][post]))
    out["alpha_power"] = float(np.nanmedian(col["alpha_pw"][post]))
    out["alpha_bw"] = float(np.nanmedian(col["alpha_bw"][post]))
    out["alpha_share"] = float(np.mean(np.isfinite(col["alpha_cf"][post])))
    out["occ_front"] = float(
        rp["alpha"][sets["occipital"]].mean() / rp["alpha"][sets["frontal"]].mean()
    )
    out["alpha_map_r"] = _r(rp["alpha"], np.array(f3["alpha_map_group"]))
    out["F3a"] = (
        _in(out["alpha_hz"], f3["alpha_hz"])
        and _in(out["alpha_power"], f3["alpha_power"])
        and out["alpha_share"] >= f3["alpha_share"]["p05"]
    )
    out["F3b"] = out["occ_front"] >= f3["occ_front_alpha"]["p05"] and out["alpha_map_r"] >= 0.6
    out["F3d"] = out["alpha_bw"] >= f3["alpha_bw"]["p05"]
    lo, hi, med = f3["exponent"]["p05"], f3["exponent"]["p95"], f3["exponent"]["median"]
    d = max(lo - out["exponent"], 0.0, out["exponent"] - hi)
    out["s_f3c"] = 1.0 if d == 0 else max(0.0, 1 - d / med)

    # F2
    f2 = t["f2"]["bands"]
    r2 = []
    for b in F2_BANDS:
        raw, orth = band_aec_proxy(sp, tuple(t["f2"]["bands_hz"][b]))
        out[f"f2_{b}_r"] = _r(orth[IU], np.array(f2[b]["orth"]["group_upper"]))
        out[f"f2_{b}_mean"] = float(orth[IU].mean())
        out[f"f2_{b}_raw_mean"] = float(raw[IU].mean())
        out[f"F2a_{b}"] = out[f"f2_{b}_r"] >= 0.40
        out[f"F2b_{b}"] = _in(out[f"f2_{b}_mean"], f2[b]["orth"]["mean_fc"])
        if b in F2_HARD:
            r2.append(out[f"f2_{b}_r"] / f2[b]["orth"]["loo_r"]["mean"])
    out["f2c_r"] = _r(*(band_aec_proxy(sp, tuple(t["f2"]["bands_hz"][b]))[1][IU] for b in F2_BANDS))

    out["max_sd_e"] = float(linear.sd_e(params, node, fp).max())
    hard = HARD_TESTS
    out["n_hard_failed"] = int(sum(not out[k] for k in hard))
    out["hard_pass"] = out["n_hard_failed"] == 0
    terms = {
        "s_f1": out["f1_r"] / 0.82,
        "s_f2": float(np.mean(r2)),
        "s_f3": out["alpha_map_r"] / f3["alpha_map_loo_r"]["mean"],
        "s_f3c": out["s_f3c"],
    }
    out |= {k: float(np.nan_to_num(v)) for k, v in terms.items()}
    out["score"] = float(min(out[k] for k in terms))
    return out
