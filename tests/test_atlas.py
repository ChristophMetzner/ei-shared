"""D1 regime atlas: known points, cross-check, reproducibility and a smoke run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from ei_shared import atlas
from ei_shared.atlas.__main__ import run
from ei_shared.atlas.dynamics import wc_defaults
from ei_shared.atlas.grid import smoke
from ei_shared.io import read_provenance
from ei_shared.signals import lfp_proxy, synaptic_filter

# (parameters, regime) far enough from boundaries to be stable against small changes
KNOWN = [
    ({"exc_ext": 0.5}, "fixed_point"),  # the S6 noise-driven benchmark point
    ({"exc_ext": 1.5}, "oscillation"),
    ({"exc_ext": 4.0}, "saturated"),
    ({"c_inhexc": 24.0, "exc_ext": 0.0}, "silent"),
    ({"c_inhexc": 4.0, "exc_ext": 0.0}, "bistable"),
    ({"c_excinh": 25.0, "c_inhexc": 8.0, "exc_ext": 1.0}, "bistable"),
]


@pytest.mark.parametrize(("params", "regime"), KNOWN)
def test_known_regimes(params, regime):
    assert atlas.classify(params)["regime"] == regime


def test_oscillation_frequency_follows_tau_inh():
    fast = atlas.classify({"exc_ext": 1.5})["osc_freq_hz"]
    slow = atlas.classify({"exc_ext": 1.5, "tau_inh": 15.0})["osc_freq_hz"]
    assert 55 < fast < 70
    assert 18 < slow < 24


def test_linear_stability_agrees_on_known_points():
    expected = {
        "fixed_point": "stable",
        "silent": "stable",
        "saturated": "stable",
        "oscillation": "unstable",
        "bistable": "multistable",
    }
    lin = atlas.summarise(pd.DataFrame([p for p, _ in KNOWN]), wc_defaults())
    assert list(lin["lin_regime"]) == [expected[r] for _, r in KNOWN]


def test_fixed_points_are_fixed():
    fp = atlas.fixed_points(pd.DataFrame([{"c_inhexc": 4.0, "exc_ext": 0.0}]), wc_defaults())
    p = wc_defaults() | {"c_inhexc": 4.0}
    s = lambda x, a, mu: 1 / (1 + np.exp(-a * (x - mu)))  # noqa: E731
    e, i = fp["e"].to_numpy(), fp["i"].to_numpy()
    de = -e + (1 - e) * s(p["c_excexc"] * e - p["c_inhexc"] * i, p["a_exc"], p["mu_exc"])
    di = -i + (1 - i) * s(p["c_excinh"] * e - p["c_inhinh"] * i, p["a_inh"], p["mu_inh"])
    assert len(fp) == 3
    assert np.abs(de).max() < 1e-8 and np.abs(di).max() < 1e-8


def test_synaptic_kernel_has_unit_area():
    x = np.zeros(20000)
    x[0] = 1.0 / 0.1  # unit impulse at dt = 0.1 ms
    y = synaptic_filter(x, 0.1, 0.5, 10.0)
    assert abs(y.sum() * 0.1 - 1.0) < 1e-3
    const = lfp_proxy(np.full(5000, 0.2), np.full(5000, 0.1), 0.1)
    assert abs(const[-1] - 0.3) < 1e-6


def test_seeds_do_not_depend_on_order():
    g = smoke()
    assert g.seed(3, 0, 1) == smoke().seed(3, 0, 1)
    assert len({g.seed(p, 0, r) for p in range(10) for r in range(2)}) == 20


def test_features_are_reproducible():
    a = atlas.node_features({"exc_ext": 1.5}, 0.01, [5, 6], duration_s=2.0, transient_s=0.5)
    b = atlas.node_features({"exc_ext": 1.5}, 0.01, [5, 6], duration_s=2.0, transient_s=0.5)
    assert a == b
    assert 50 < a["peak_hz"] < 70


def test_smoke_run_and_resume(tmp_path):
    out = tmp_path / "atlas"
    run(smoke(), out, n_jobs=2, fresh=False)
    for name in (
        "dynamics.parquet",
        "features.parquet",
        "valid_ranges.yaml",
        "summary.md",
        "d1_atlas_smoke.zip",
        "figures/regimes.png",
        "figures/peak_vs_tau_inh.png",
    ):
        assert (out / name).exists(), name
    dyn, feats = atlas.load(out, download=False)
    assert len(dyn) == smoke().n_points
    assert dyn["lin_agrees"].all()
    assert set(feats["point_id"]) == set(dyn.loc[dyn["valid"], "point_id"])
    assert read_provenance(out / "features.parquet")["config"]["grid"]["preset"] == "smoke"
    ranges = yaml.safe_load((out / "valid_ranges.yaml").read_text(encoding="utf-8"))
    assert ranges["axes"]["exc_ext"]["valid_envelope"] == [0.5, 1.5]

    # A rerun reuses every chunk instead of simulating again.
    chunk = sorted((out / "chunks").glob("dynamics_*.parquet"))[0]
    before = chunk.stat().st_mtime_ns
    run(smoke(), out, n_jobs=1, fresh=False)
    assert chunk.stat().st_mtime_ns == before

    # Lookup finds the grid point nearest to off-grid values.
    row = atlas.lookup({"c_excinh": 15.2, "c_inhexc": 11.0, "tau_inh": 3.5, "exc_ext": 1.4}, dyn)
    assert row["regime"].iloc[0] == "oscillation"


def test_other_grid_in_same_folder_is_refused(tmp_path):
    out = tmp_path / "atlas"
    run(smoke(), out, n_jobs=1, fresh=False)
    other = smoke()
    other.sigma_ou = [0.02]
    with pytest.raises(RuntimeError, match="different grid"):
        run(other, out, n_jobs=1, fresh=False)


def test_euler_step_oscillation_is_flagged():
    from ei_shared.atlas.runner import label

    p = {"c_excinh": 18.333333, "c_inhexc": 16.0, "tau_inh": 2.0, "exc_ext": 3.75}
    assert atlas.classify(p)["regime"] == "oscillation"
    fine = atlas.classify(p, dt_ms=0.02)
    assert fine["regime"] == "fixed_point"
    lin = atlas.summarise(pd.DataFrame([p]), wc_defaults(), dt_ms=0.1)
    assert lin.loc[0, "lin_regime"] == "stable"
    assert lin.loc[0, "lin_regime_dt"] == "unstable"
    row = label(pd.concat([pd.DataFrame([{**p, "regime": "oscillation"}]), lin], axis=1))
    assert row.loc[0, "dt_artifact"] and not row.loc[0, "valid"]


def test_saturated_fixed_point_next_to_the_ceiling_is_found():
    # E and I sit within 1e-4 of 0.5; a scan with NaN outside (0, 0.5) missed it.
    p = {"c_excinh": 23.333333, "c_inhexc": 6.0, "tau_inh": 23.0, "exc_ext": 3.25}
    fp = atlas.fixed_points(pd.DataFrame([p]), wc_defaults())
    assert len(fp) == 1 and bool(fp.loc[0, "stable"])
    assert abs(fp.loc[0, "e"] - 0.499905) < 1e-5


def test_feature_blocks_follow_the_valid_set(tmp_path):
    from ei_shared.atlas.runner import run_features

    out = tmp_path / "atlas"
    run(smoke(), out, n_jobs=1, fresh=False)
    dyn, feats = atlas.load(out, download=False)
    dropped = int(dyn.loc[dyn["valid"], "point_id"].iloc[0])
    fewer = dyn.assign(valid=dyn["valid"] & (dyn["point_id"] != dropped))
    f2 = run_features(smoke(), fewer, out, 1, lambda _: None)
    assert dropped not in set(f2["point_id"])
    f3 = run_features(smoke(), dyn, out, 1, lambda _: None)
    pd.testing.assert_frame_equal(f3, feats, check_dtype=False)


def test_packaged_valid_ranges_describe_the_full_grid():
    r = atlas.valid_ranges()
    assert r["preset"] == "full"
    assert r["grid_hash"] == atlas.PRESETS["full"]().hash()
    assert set(r["axes"]) == {"c_excinh", "c_inhexc", "tau_inh", "exc_ext"}
    assert 0 < r["valid_fraction"] < 1
