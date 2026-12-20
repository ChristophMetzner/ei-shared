"""criteria-v1: compute the empirical MEG targets (F2, F3) from a folder of per-subject features.

The features are restricted, derived data: neither they nor the targets computed here may be
committed. Write the output OUTSIDE the repository; the selection script reads it from there.

The settings below follow the methods note of the features (kept with the data): spectra by
Welch (4 s Hann, 50 % overlap) at 200 Hz over 1-90 Hz; specparam fixed mode over 2-40 Hz, peak
widths 1-8 Hz, at most 6 peaks, minimum height 0.05; alpha peak = strongest peak centred in
7-14 Hz; relative power over 1-90 Hz; envelope FC bands delta 1-4, theta 4-8, alpha 8-12,
beta 13-30, low gamma 30-45 Hz. The model is scored with the same functions. Before writing,
the script recomputes the stored spectral entries from the stored spectra and stops if they
do not match (alpha peaks: at most 0.1 % of regions may differ, a specparam fitting edge
case), so the targets and the model's features come from code that reproduces the data.

Input: one ``<subject>.npz`` per subject with fc_orth_<band>, fc_raw_<band>, spec_freqs,
spec_log_power, spec_relpow_<band>, spec_exponent, spec_alpha_* and
spec_alpha_occipital_frontal_ratio, in the 80-region AAL2 order of ``ei_shared.sim.regions``.
Pickled arrays in the files are never loaded.

usage: python studies/criteria_v1/empirical_targets.py <features-folder> <targets.json>
"""

import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np

from ei_shared.sim import regions

TARGETS_VERSION = "criteria-v1-targets-1"
FC_BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
}
WELCH = {"fs_hz": 200.0, "window": "hann", "window_s": 4.0, "overlap": 0.5, "range_hz": (1.0, 90.0)}
RELPOW_BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
    "high_gamma": (55.0, 90.0),
}
SPECPARAM = {
    "aperiodic_mode": "fixed",
    "peak_width_limits": (1.0, 8.0),
    "max_n_peaks": 6,
    "min_peak_height": 0.05,
}
FIT_RANGE_HZ = (2.0, 40.0)
ALPHA_SEARCH_HZ = (7.0, 14.0)
# region sets of the occipital/frontal alpha ratio, as in the features' code. The posterior
# orbitofrontal regions are NOT in the frontal set (a label mismatch in that code); kept so
# that model and data are scored identically.
OCCIPITAL = ("Calcarine", "Cuneus", "Lingual", "Occipital_Sup", "Occipital_Mid", "Occipital_Inf")
FRONTAL = (
    "Frontal_Sup_2",
    "Frontal_Mid_2",
    "Frontal_Inf_Oper",
    "Frontal_Inf_Tri",
    "Frontal_Inf_Orb_2",
    "Frontal_Sup_Medial",
    "Frontal_Med_Orb",
    "OFCmed",
    "OFCant",
    "OFClat",
    "Rectus",
)
POSTERIOR_LOBES = ("occipital", "parietal")  # for F3a, defined here (not in the features)
IU = np.triu_indices(80, 1)


def region_sets() -> dict[str, np.ndarray]:
    reg = regions()
    base = reg["name"].str.replace(r"_[LR]$", "", regex=True)
    return {
        "occipital": base.isin(OCCIPITAL).to_numpy(),
        "frontal": base.isin(FRONTAL).to_numpy(),
        "posterior": reg["lobe"].isin(POSTERIOR_LOBES).to_numpy(),
    }


def fit_region(f: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Aperiodic exponent/offset, R^2 and the alpha peak of one spectrum (NaN where absent)."""
    from specparam import SpectralModel

    nan = float("nan")
    out = dict.fromkeys(("offset", "exponent", "r2", "alpha_cf", "alpha_pw", "alpha_bw"), nan)
    model = SpectralModel(**SPECPARAM, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(f, p, list(FIT_RANGE_HZ))
            ap = np.asarray(model.get_params("aperiodic"), dtype=float).ravel()
            pk = np.atleast_2d(np.asarray(model.get_params("peak"), dtype=float))
            r2 = float(model.get_metrics("gof"))
        except Exception:  # noqa: BLE001 - a failed fit is recorded as NaN
            return out
    out["offset"], out["exponent"], out["r2"] = float(ap[0]), float(ap[1]), r2
    if pk.size:
        pk = pk[np.all(np.isfinite(pk), axis=1)]
        pk = pk[(pk[:, 0] >= ALPHA_SEARCH_HZ[0]) & (pk[:, 0] <= ALPHA_SEARCH_HZ[1])]
        if len(pk):
            out["alpha_cf"], out["alpha_pw"], out["alpha_bw"] = (
                float(v) for v in pk[np.argmax(pk[:, 1])]
            )
    return out


def relpow(f: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Band power / power over WELCH range (trapezoidal rule), per row of ``p``."""
    lo, hi = WELCH["range_hz"]
    sel = (f >= lo) & (f <= hi)
    total = np.trapezoid(p[:, sel], f[sel], axis=1)
    out = {}
    for b, (a, c) in RELPOW_BANDS_HZ.items():
        s = (f >= a) & (f <= c)
        out[b] = np.trapezoid(p[:, s], f[s], axis=1) / total
    return out


def _load(path: Path) -> dict[str, np.ndarray]:
    """All non-object arrays of one file (object arrays would need unpickling)."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            try:
                out[name[:-4]] = np.load(zf.open(name), allow_pickle=False)
            except ValueError:
                continue
    return out


def _pct(x) -> dict[str, float]:
    p5, p50, p95 = np.nanpercentile(np.asarray(x, dtype=float), [5, 50, 95])
    return {"p05": float(p5), "median": float(p50), "p95": float(p95)}


def _loo_r(x: np.ndarray) -> dict[str, float]:
    r = [np.corrcoef(x[s], np.delete(x, s, 0).mean(0))[0, 1] for s in range(len(x))]
    return {"mean": float(np.mean(r)), "sd": float(np.std(r))}


def _max_diff(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    m = np.isfinite(a)
    return float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0


def compute(folder: Path) -> tuple[dict, dict]:
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files in {folder}")
    subs = [_load(f) for f in files]
    sets = region_sets()

    f2: dict = {"bands_hz": FC_BANDS_HZ, "bands": {}}
    for b in FC_BANDS_HZ:
        for kind in ("orth", "raw"):
            x = np.array([s[f"fc_{kind}_{b}"][IU] for s in subs])
            f2["bands"].setdefault(b, {})[kind] = {
                "group_upper": x.mean(0).tolist(),
                "mean_fc": _pct(x.mean(1)),
                "loo_r": _loo_r(x),
            }
    ga = np.array(f2["bands"]["alpha"]["orth"]["group_upper"])
    gb = np.array(f2["bands"]["beta"]["orth"]["group_upper"])
    f2["alpha_beta_group_r"] = float(np.corrcoef(ga, gb)[0, 1])
    f2["alpha_beta_subject_r"] = _pct(
        [np.corrcoef(s["fc_orth_alpha"][IU], s["fc_orth_beta"][IU])[0, 1] for s in subs]
    )

    check = {k: 0.0 for k in ("exponent", "relpow_alpha", "ratio")}
    n_alpha_diff = n_regions = 0
    rows, maps = [], []
    for s in subs:
        f, p = s["spec_freqs"], 10.0 ** s["spec_log_power"]
        fits = [fit_region(f, p[j]) for j in range(len(p))]
        col = {k: np.array([x[k] for x in fits]) for k in fits[0]}
        rp = relpow(f, p)
        ratio = rp["alpha"][sets["occipital"]].mean() / rp["alpha"][sets["frontal"]].mean()
        check["exponent"] = max(check["exponent"], _max_diff(col["exponent"], s["spec_exponent"]))
        # a rare fit can settle on a different peak set; count regions whose alpha peak differs
        same_nan = np.isnan(col["alpha_cf"]) == np.isnan(s["spec_alpha_cf"])
        both = np.isfinite(col["alpha_cf"]) & np.isfinite(s["spec_alpha_cf"])
        close = np.abs(col["alpha_cf"] - s["spec_alpha_cf"]) <= 1e-2
        n_alpha_diff += int(np.sum(~same_nan) + np.sum(both & ~close))
        n_regions += len(col["alpha_cf"])
        check["relpow_alpha"] = max(
            check["relpow_alpha"], _max_diff(rp["alpha"], s["spec_relpow_alpha"])
        )
        check["ratio"] = max(
            check["ratio"], _max_diff(ratio, s["spec_alpha_occipital_frontal_ratio"])
        )
        post = sets["posterior"]
        rows.append(
            {
                "exponent": float(np.nanmedian(col["exponent"])),
                "alpha_hz": float(np.nanmedian(col["alpha_cf"][post])),
                "alpha_power": float(np.nanmedian(col["alpha_pw"][post])),
                "alpha_bw": float(np.nanmedian(col["alpha_bw"][post])),
                "alpha_share": float(np.mean(np.isfinite(col["alpha_cf"][post]))),
                "occ_front_alpha": float(ratio),
                **{f"relpow_{b}": float(v.mean()) for b, v in rp.items()},
            }
        )
        maps.append(rp["alpha"])
    maps = np.array(maps)
    f3 = {k: _pct([r[k] for r in rows]) for k in rows[0]}
    f3["alpha_map_group"] = maps.mean(0).tolist()
    f3["alpha_map_loo_r"] = _loo_r(maps)
    settings = {
        "welch": WELCH,
        "relpow_bands_hz": RELPOW_BANDS_HZ,
        "specparam": {**SPECPARAM, "fit_range_hz": FIT_RANGE_HZ},
        "alpha_search_hz": ALPHA_SEARCH_HZ,
        "occipital": OCCIPITAL,
        "frontal": FRONTAL,
        "posterior_lobes": POSTERIOR_LOBES,
    }
    check["alpha_peak_share_differing"] = n_alpha_diff / n_regions
    out = {
        "version": TARGETS_VERSION,
        "settings": settings,
        "n_subjects": len(subs),
        "f2": f2,
        "f3": f3,
        "reproduction_max_abs_diff": check,
    }
    return out, check


TOLERANCE = {
    "exponent": 1e-3,
    "relpow_alpha": 1e-3,
    "ratio": 1e-3,
    "alpha_peak_share_differing": 1e-3,
}

if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    repo = Path(__file__).resolve().parents[2]
    if repo in out.parents:
        raise SystemExit("refusing to write restricted targets inside the repository")
    targets, check = compute(folder)
    print("reproduction of stored entries, max |diff|:", {k: f"{v:.2g}" for k, v in check.items()})
    bad = [k for k, v in check.items() if not v <= TOLERANCE[k]]
    if bad:
        raise SystemExit(f"stored entries not reproduced ({', '.join(bad)}); targets not written")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(targets, indent=1), encoding="utf-8")
    print(f"targets for {targets['n_subjects']} subjects written")
