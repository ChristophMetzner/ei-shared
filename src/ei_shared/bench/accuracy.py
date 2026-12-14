"""How much do features move when dt is coarser or runs are shorter?

Each variant is compared with the reference (dt = 0.1 ms, one 60 s run) at the
level of distributions over noise seeds: noise realisations differ between
variants, so trajectories cannot be compared directly.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from .features import resolve_feature_fn
from .simulate import simulate

DEFAULT_FEATURE_FN = "ei_shared.bench.features:provisional_features"

#: Parameter points. Until D1 fixes the control working point, one point
#: without an intrinsic rhythm and one oscillating in the gamma range.
POINTS: dict[str, dict[str, Any]] = {
    "noise_driven": {"exc_ext": 0.5, "sigma_ou": 0.01},
    "oscillatory": {"exc_ext": 1.0, "sigma_ou": 0.01},
}

#: Variants: dt (ms), length of one run (s) and number of runs averaged.
VARIANTS: dict[str, dict[str, float]] = {
    "reference": {"dt_ms": 0.1, "duration_s": 60.0, "segments": 1},
    "dt_0.2ms": {"dt_ms": 0.2, "duration_s": 60.0, "segments": 1},
    "dt_0.5ms": {"dt_ms": 0.5, "duration_s": 60.0, "segments": 1},
    "4x10s": {"dt_ms": 0.1, "duration_s": 10.0, "segments": 4},
}

TRANSIENT_S = 1.0
REFERENCE = "reference"


def _features_for(
    params: dict[str, Any], variant: dict[str, float], seed: int, feature_fn: str
) -> dict[str, float]:
    fn = resolve_feature_fn(feature_fn)
    values = []
    for segment in range(int(variant["segments"])):
        result = simulate(
            params,
            variant["duration_s"],
            dt_ms=variant["dt_ms"],
            seed=1000 * seed + segment,
            transient_s=TRANSIENT_S,
        )
        values.append(fn(result.exc, result.fs))
    return pd.DataFrame(values).mean().to_dict()


def run_accuracy(
    points: dict[str, dict[str, Any]] = POINTS,
    variants: dict[str, dict[str, float]] = VARIANTS,
    seeds: int = 5,
    n_jobs: int = 1,
    feature_fn: str = DEFAULT_FEATURE_FN,
) -> pd.DataFrame:
    """Feature values in long format: point, variant, seed, feature, value."""
    jobs = [(point, name, seed) for point in points for name in variants for seed in range(seeds)]
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_features_for)(points[p], variants[v], s, feature_fn) for p, v, s in jobs
    )
    rows = [
        {"point": p, "variant": v, "seed": s, "feature": k, "value": value}
        for (p, v, s), feats in zip(jobs, results, strict=True)
        for k, value in feats.items()
    ]
    return pd.DataFrame(rows)


def compare(values: pd.DataFrame) -> pd.DataFrame:
    """Shift of each variant's median from the reference, in units of the reference SD.

    ``within_seed_spread`` is True when the shift is at most one SD of the
    reference across seeds, i.e. the variant changes the feature less than
    another noise seed would.
    """
    stats = (
        values.groupby(["point", "variant", "feature"])["value"]
        .agg(median="median", sd="std")
        .reset_index()
    )
    ref = stats[stats.variant == REFERENCE].drop(columns="variant")
    ref = ref.rename(columns={"median": "ref_median", "sd": "ref_sd"})
    out = stats[stats.variant != REFERENCE].merge(ref, on=["point", "feature"])
    out["rel_diff"] = (out["median"] - out["ref_median"]) / out["ref_median"].abs()
    sd = out["ref_sd"].where(out["ref_sd"] > 0)
    out["shift_in_sd"] = (out["median"] - out["ref_median"]) / sd
    within = (out["shift_in_sd"].abs() <= 1.0).astype("boolean")
    out["within_seed_spread"] = within.mask(sd.isna())  # undefined if the reference SD is 0
    return out[
        [
            "point",
            "variant",
            "feature",
            "ref_median",
            "ref_sd",
            "median",
            "rel_diff",
            "shift_in_sd",
            "within_seed_spread",
        ]
    ]
