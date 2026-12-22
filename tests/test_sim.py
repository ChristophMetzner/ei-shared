import numpy as np
import pandas as pd
import pytest
from neurolib.utils.atlases import AutomatedAnatomicalParcellation2
from pydantic import ValidationError

from ei_shared import network, signals
from ei_shared.control import working_point as wp
from ei_shared.io import read_provenance
from ei_shared.sim import (
    NETWORKS,
    bold_rest,
    build,
    expand,
    load_subject,
    regions,
    resolve_nodes,
    run_cohort,
    simulate_subject,
)

SHORT = {"epochs": 1, "epoch_s": 2, "transient_s": 0.2}


def subject(**kw):
    """A control_v0 subject (virtual-subject-v0); sl_v1/aln_v1: tests/test_sim_controls.py."""
    data = {"schema": "virtual-subject-v0", "subject_id": "s", "group": "control", "seed": 3}
    data["signals"] = SHORT
    data.update(kw)
    return load_subject(data)


def patient(**kw):
    pert = [{"parameter": "c_inhexc", "factor": 0.5, "nodes": "network:default"}]
    return subject(group="patient", perturbation=pert, **kw)


# regions ---------------------------------------------------------------------------------


def test_regions_follow_neurolib_node_order():
    reg = regions()
    assert len(reg) == 80
    assert reg["name"].tolist() == list(AutomatedAnatomicalParcellation2().names())
    assert set(reg["network"]) <= set(NETWORKS)
    assert (reg["x_mni"] < 0).groupby(reg["hemisphere"]).mean().to_dict() == {"L": 1.0, "R": 0.0}


def test_selectors():
    np.testing.assert_array_equal(resolve_nodes("hubs"), np.sort(wp.target_nodes()))
    dmn = resolve_nodes("network:default")
    assert (regions().loc[dmn, "network"] == "default").all()
    assert resolve_nodes(["Precuneus_L", 0]).tolist() == [0, 64]
    for bad in ("network:dmn", "everything", [80], [1, 1]):
        with pytest.raises(ValueError):
            resolve_nodes(bad)


# schema ----------------------------------------------------------------------------------


def test_schema_rejects_inconsistent_subjects():
    bad = [
        {
            "group": "control",
            "perturbation": [{"parameter": "c_inhexc", "factor": 0.5, "nodes": "hubs"}],
        },
        {"group": "patient"},
        {"group": "control", "signal": {}},
        {
            "group": "patient",
            "perturbation": [{"parameter": "K_gl", "factor": 0.5, "nodes": "hubs"}],
        },
        {
            "group": "control",
            "covariate_effects": [{"covariate": "age", "parameter": "K_gl", "slope": 1}],
        },
        {"group": "control", "signals": {"bold_s": 300, "epoch_s": 5}},
    ]
    for kw in bad:
        with pytest.raises(ValidationError):
            load_subject({"schema": "virtual-subject-v0", "subject_id": "x", "seed": 1, **kw})


def test_yaml_round_trip():
    s = patient(covariates={"age_like": 0.5})
    assert load_subject(s.to_yaml()) == s


# building parameters ---------------------------------------------------------------------


def test_unvaried_control_is_the_working_point():
    b = build(subject(variation={"sd": 0}))
    params, node = wp.setup()
    assert b.params["K_gl"] == params["K_gl"]
    for k, v in node.items():
        assert np.all(b.node[k] == v)


def test_perturbation_hits_only_its_nodes():
    base = build(patient(variation={"sd": 0}))
    idx = resolve_nodes("network:default")
    ref = wp.load()["node"]["c_inhexc"]
    assert np.allclose(base.node["c_inhexc"][idx], ref * 0.5)
    assert np.allclose(np.delete(base.node["c_inhexc"], idx), ref)
    assert base.perturbed == {0: idx.tolist()}


def test_variation_and_covariates_are_reproducible():
    a = build(subject(seed=9))
    assert a.factors == build(subject(seed=9)).factors
    assert a.factors != build(subject(seed=10)).factors
    cov = build(
        subject(
            seed=9,
            covariates={"age_like": 1.0},
            covariate_effects=[{"covariate": "age_like", "parameter": "K_gl", "slope": -0.2}],
        )
    )
    assert cov.factors["K_gl"] == pytest.approx(a.factors["K_gl"] * np.exp(-0.2))
    # variation does not depend on the perturbation (separate random streams)
    p = build(patient(seed=9))
    assert p.factors == a.factors


# simulation ------------------------------------------------------------------------------


def test_chunked_run_without_noise_equals_one_run():
    params, node = wp.setup()
    params = dict(params, sigma_ou=0.0)
    one = network.simulate(params, node, duration_ms=600, seed=1)
    parts = list(network.simulate_chunked(params, node, chunks_ms=[200, 100, 300], seed=1))
    assert np.array_equal(one.exc, np.concatenate([r.exc for r in parts], axis=1))


def test_streaming_proxy_matches_one_pass_and_calibration():
    params, node = wp.setup()
    parts = list(network.simulate_chunked(params, node, chunks_ms=[1000, 2000, 1500], seed=2))
    e = np.concatenate([r.exc for r in parts], axis=1)
    i = np.concatenate([r.inh for r in parts], axis=1)
    st = signals.CurrentProxyStream(80, 0.1)
    chunked = np.concatenate([st.push(r.exc, r.inh) for r in parts], axis=1)
    whole = signals.CurrentProxyStream(80, 0.1).push(e, i)
    np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-12)
    # same as the zero-phase pipeline used for calibration, shifted by the constant delay
    ref, _ = signals.downsample(signals.lfp_proxy(e, i, 0.1), 0.1, 1000.0)
    lag = int(st.delay_ms)
    np.testing.assert_allclose(chunked[:, 1000 + lag :], ref[:, 1000:-lag], rtol=1e-9, atol=1e-12)


def test_subject_is_reproducible_and_ground_truth_matches():
    s = patient(signals={**SHORT, "keep_raw": True})
    a, b = simulate_subject(s), simulate_subject(s)
    pd.testing.assert_frame_equal(a.features, b.features)
    assert np.array_equal(a.epochs, b.epochs)
    assert a.epochs.shape == (1, 80, 2000)
    idx = resolve_nodes("network:default")
    assert a.features["perturbed"].to_numpy().nonzero()[0].tolist() == idx.tolist()
    assert a.ground_truth["node"].tolist() == idx.tolist()
    assert a.record["n_perturbed_nodes"] == len(idx)
    other = simulate_subject(patient(seed=4))
    assert not a.features["peak_hz"].equals(other.features["peak_hz"])


def test_bold_is_returned_per_tr():
    s = subject(
        signals={"epochs": 1, "epoch_s": 2, "transient_s": 2, "bold_s": 4, "bold_discard_s": 2}
    )
    r = simulate_subject(s)
    assert r.bold.shape == (80, 2)
    assert np.all(np.isfinite(r.bold))
    assert r.record["bold_rest"] == "fixed_point"


def test_bold_input_is_activity_relative_to_rest():
    s = subject(
        signals={"epochs": 2, "epoch_s": 2, "transient_s": 2, "bold_s": 4, "bold_discard_s": 2}
    )
    b = build(s)
    e_rest, source = bold_rest(b.params, b.node)
    assert source == "fixed_point" and e_rest.shape == (80, 1)
    # with weak noise the noisy run fluctuates around the noise-free fixed point
    mean_e = simulate_subject(s).features["mean_e"].to_numpy()
    np.testing.assert_allclose(mean_e, e_rest[:, 0], rtol=0.02)
    # without noise the input to the balloon model vanishes once settled
    quiet = network.simulate(dict(b.params, sigma_ou=0.0), b.node, duration_ms=3000, seed=0)
    assert np.abs(quiet.exc[:, -1000:] - e_rest).max() < 1e-4


# cohorts ---------------------------------------------------------------------------------

COHORT = {
    "cohort": "t",
    "seed": 5,
    "common": {"schema": "virtual-subject-v0", "signals": SHORT},
    "groups": [
        {"name": "c", "group": "control", "n": 2},
        {
            "name": "p",
            "group": "patient",
            "n": 3,
            "perturbation": [
                {
                    "parameter": "tau_inh",
                    "factor": [1.2, 1.4],
                    "label": ["mild", "severe"],
                    "nodes": {"from": "network:default", "fraction": 0.5},
                }
            ],
        },
    ],
    "covariates": {"site": {"choice": [0, 1]}},
}


def test_cohort_expansion_is_deterministic():
    a, b = expand(COHORT), expand(COHORT)
    assert a == b
    assert [s.subject_id for s in a] == ["c-0000", "c-0001", "p-0000", "p-0001", "p-0002"]
    pats = a[2:]
    assert [p.perturbation[0].factor for p in pats] == [1.2, 1.4, 1.2]
    assert [p.perturbation[0].label for p in pats] == ["mild", "severe", "mild"]
    pool = set(resolve_nodes("network:default").tolist())
    for p in pats:
        nodes = p.perturbation[0].nodes
        assert set(nodes) <= pool and len(nodes) == round(len(pool) / 2)
    assert len({tuple(p.perturbation[0].nodes) for p in pats}) > 1


def test_run_cohort_writes_tables_with_provenance(tmp_path):
    paths = run_cohort(COHORT, tmp_path, n_jobs=1)
    subj = pd.read_parquet(paths["subjects"])
    feats = pd.read_parquet(paths["features"])
    gt = pd.read_parquet(paths["ground_truth"])
    assert len(subj) == 5 and len(feats) == 5 * 80
    assert set(gt["subject_id"]) == {"p-0000", "p-0001", "p-0002"}
    assert read_provenance(paths["features"])["cohort"] == "t"
    assert load_subject(tmp_path / "subjects" / "p-0001.yaml") == expand(COHORT)[3]
    # resumable: a second call reuses the finished subjects
    before = (tmp_path / "parts" / "c-0000" / "features.parquet").stat().st_mtime_ns
    run_cohort(COHORT, tmp_path, n_jobs=1)
    assert (tmp_path / "parts" / "c-0000" / "features.parquet").stat().st_mtime_ns == before
