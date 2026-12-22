"""S2 on the control models after criteria-v1 (sl_v1, aln_v1; virtual-subject-v1)."""

import math
from importlib.resources import files

import numpy as np
import pytest
from pydantic import ValidationError

from ei_shared import sl
from ei_shared.control import models
from ei_shared.sim import build_model, load_subject, resolve_nodes, run_cohort, simulate_subject

SHORT = {"epochs": 1, "epoch_s": 4, "transient_s": 0.2}
PERT = {
    "aln_v1": {"parameter": "Jei_max", "factor": 0.7, "nodes": "network:default"},
    "sl_v1": {"parameter": "a", "factor": 1.1, "nodes": "network:visual"},
}


def subject(wp="aln_v1", **kw):
    data = {"subject_id": "s", "group": "control", "seed": 3, "working_point": wp}
    data["signals"] = SHORT
    data.update(kw)
    return load_subject(data)


def patient(wp="aln_v1", **kw):
    return subject(wp, group="patient", perturbation=[PERT[wp]], **kw)


# schema ----------------------------------------------------------------------------------


def test_v1_defaults_follow_the_working_point():
    s = load_subject({"subject_id": "s", "group": "control", "seed": 1})
    assert (s.schema_, s.working_point, s.family) == ("virtual-subject-v1", "aln_v1", "aln")
    v = s.variation
    assert (v.version, v.coupling, v.params) == ("threshold-v0", (0.90, 0.98), ())
    v = subject("sl_v1").variation
    assert (v.coupling, v.sd, v.params) == ((0.95, 0.98), 0.01, ("a", "f_node"))
    old = load_subject({"schema": "virtual-subject-v0", "subject_id": "s", "group": "control",
                        "seed": 1})  # fmt: skip
    assert (old.working_point, old.variation.version) == ("control_v0", "jitter-v0")


def test_v1_yaml_round_trip():
    s = patient("sl_v1", covariates={"age_like": 0.5},
                covariate_effects=[{"covariate": "age_like", "parameter": "coupling",
                                    "slope": -0.02}])  # fmt: skip
    assert load_subject(s.to_yaml()) == s


def test_schema_rejects_what_the_model_cannot_do():
    base = {"subject_id": "x", "seed": 1, "group": "control"}
    bad = [
        {"schema": "virtual-subject-v0", "working_point": "aln_v1"},
        {"working_point": "control_v9"},
        {"group": "patient", "perturbation": [{**PERT["aln_v1"], "parameter": "c_inhexc"}]},
        {"working_point": "sl_v1", "group": "patient", "perturbation": [PERT["aln_v1"]]},
        {"variation": {"coupling": [0.95, 1.0]}},
        {"variation": {"version": "jitter-v0"}},
        {"variation": {"params": ["a"]}},
        {"connectome": {"individual": 7}},
        {"connectome": {"individual": "all"}},
        {"connectome": {"weight_sd": -0.1}},
        {"schema": "virtual-subject-v0", "connectome": {"individual": 0}},
        {
            "covariates": {"c": 1.0},
            "covariate_effects": [{"covariate": "c", "parameter": "K_gl", "slope": 1.0}],
        },  # fmt: skip
    ]
    for kw in bad:
        with pytest.raises(ValidationError):
            load_subject({**base, **kw})


# build -----------------------------------------------------------------------------------


def test_build_draws_coupling_inside_the_range_and_is_deterministic():
    for wp, (lo, hi) in (("aln_v1", (0.90, 0.98)), ("sl_v1", (0.95, 0.98))):
        fr = [build_model(subject(wp, seed=s)).fraction for s in range(200)]
        assert lo <= min(fr) and max(fr) <= hi and np.std(fr) > 0.15 * (hi - lo)
        assert build_model(subject(wp)).fraction == build_model(subject(wp)).fraction
    b = [build_model(subject("sl_v1", seed=s)) for s in range(200)]
    f = np.array([[x.factors["a"], x.factors["f_node"]] for x in b])
    assert np.all(np.abs(np.log(f)) <= 0.02 + 1e-12)  # 1 % SD truncated at 2 SD


def test_build_applies_perturbation_covariates_and_hold():
    base = models.aln_node()
    b = build_model(patient("aln_v1", seed=11))
    idx = resolve_nodes("network:default")
    ratio = np.asarray(b.arrays["Jei_max"]) / np.broadcast_to(base["Jei_max"], (80,))
    np.testing.assert_allclose(ratio[idx], 0.7)
    assert np.allclose(np.delete(ratio, idx), 1.0)
    offset, source = models.aln_hold(b.fraction)
    assert source == "table" and b.hold_source == "table"
    np.testing.assert_array_equal(b.offset, offset)
    assert math.isclose(b.coupling, b.fraction * models.load("aln_v1")["network"]["c_gl_crit"])

    eff = [{"covariate": "c", "parameter": "coupling", "slope": -0.1}]
    plain = build_model(subject(seed=4))
    moved = build_model(subject(seed=4, covariates={"c": 0.5}, covariate_effects=eff))
    assert math.isclose(moved.fraction, plain.fraction * math.exp(-0.05))


def test_hold_table_interpolates_between_grid_points():
    with (files("ei_shared.control") / "aln_v1_holds.csv").open("r", encoding="utf-8") as fh:
        table = np.loadtxt(fh, delimiter=",", skiprows=1)
    fr, off = table[:, 0], table[:, 2:]
    assert fr[0] == pytest.approx(0.85) and fr[-1] == pytest.approx(1.0) and off.shape == (16, 80)
    np.testing.assert_array_equal(models.aln_hold(float(fr[5]))[0], off[5])
    mid = models.aln_hold(0.5 * (fr[5] + fr[6]))[0]
    np.testing.assert_allclose(mid, 0.5 * (off[5] + off[6]))


@pytest.mark.slow
def test_hold_table_matches_the_baseline_hold():
    """The table's 0.95 row is the hold models.aln_point uses (about 14 s)."""
    np.testing.assert_allclose(models.aln_hold(0.95)[0], models.aln_point()["offset"], atol=1e-12)


def test_sl_variation_keeps_the_network_damped():
    """Worst case of threshold-v0: largest coupling, both node factors at -2 SD."""
    rec = models.load("sl_v1")
    a, f_node = sl.node_arrays(rec["node"])
    k = 0.98 * rec["network"]["k_crit"]
    worst = math.exp(-0.02)
    rate, _ = sl.growth_rate(a * worst, f_node * worst, k, rec["network"]["md_ms"])
    assert rate < 0


# simulate --------------------------------------------------------------------------------


@pytest.mark.parametrize("wp", ["aln_v1", "sl_v1"])
def test_simulate_subject_tables_and_record(wp):
    s = patient(wp, seed=4_000_000_000)  # ALN chunk seeds must not overflow
    r = simulate_subject(s, keep_raw=True)
    key = "rate_e" if wp == "aln_v1" else "amp"
    assert r.features.shape[0] == 80 and {f"mean_{key}", f"sd_{key}"} <= set(r.features.columns)
    nodes = resolve_nodes(PERT[wp]["nodes"])
    assert r.features["perturbed"].sum() == len(nodes) == len(r.ground_truth)
    assert r.epochs.shape == (1, 80, 4000) and r.epochs.dtype == np.float32
    rec = r.record
    assert rec["working_point"] == wp and rec["variation"] == "threshold-v0"
    assert rec["schema"] == "virtual-subject-v1" and rec["sim_version"] == "reference-v3"
    assert rec["features_version"] == "features-v0" and "aec_orth_alpha_mean" in rec
    assert {"alpha_hz", "relpow_high_gamma", "wpli_alpha_strength"} <= set(r.features.columns)
    assert np.isfinite(r.features["peak_hz"]).any()
    again = simulate_subject(s)
    np.testing.assert_array_equal(again.features[f"mean_{key}"], r.features[f"mean_{key}"])


def test_sl_control_is_damped_and_bold_has_the_tr_grid():
    r = simulate_subject(subject("sl_v1", signals={**SHORT, "bold_s": 21.6, "bold_discard_s": 2}))
    assert r.record["damped"] and r.record["growth_rate"] < 0
    assert r.bold.shape == (80, 30) and r.tr_s == 0.72


def test_aln_noise_follows_the_subject_seed():
    a = simulate_subject(subject(seed=1)).features["mean_rate_e"]
    b = simulate_subject(subject(seed=2)).features["mean_rate_e"]
    assert not np.allclose(a, b)


def test_cohort_on_aln(tmp_path):
    cohort = {
        "cohort": "t",
        "seed": 5,
        "common": {"signals": SHORT},
        "groups": [
            {"name": "c", "group": "control", "n": 1},
            {"name": "p", "group": "patient", "n": 1, "perturbation": [PERT["aln_v1"]]},
        ],
    }
    paths = run_cohort(cohort, tmp_path, n_jobs=1)
    import pandas as pd

    subj = pd.read_parquet(paths["subjects"])
    assert subj["working_point"].tolist() == ["aln_v1", "aln_v1"]
    assert "mean_rate_e" in pd.read_parquet(paths["features"]).columns
