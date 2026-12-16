import numpy as np
import pytest

from ei_shared import network
from ei_shared.control import criteria, working_point
from ei_shared.signals import downsample, lfp_proxy
from ei_shared.spectral import features_from_psd, psd


def test_record_matches_the_criteria_it_was_confirmed_with():
    wp = working_point.load()
    assert wp["criteria_version"] == criteria.CRITERIA_VERSION
    assert set(wp["node"]) == set(network.NODE_PARAMS)
    assert wp["perturbations"]["full"] == criteria.THRESHOLDS["full"]
    assert wp["perturbations"]["half"] == criteria.THRESHOLDS["half"]
    np.testing.assert_array_equal(working_point.target_nodes(), criteria.target_nodes())


def test_setup_perturbs_only_the_chosen_nodes():
    params, base = working_point.setup()
    _, node = working_point.setup(perturb={"c_inhexc": 0.5}, nodes=[2, 3])
    assert params["K_gl"] == working_point.load()["network"]["K_gl"]
    assert node["c_inhexc"][2] == base["c_inhexc"] * 0.5
    assert node["c_inhexc"][0] == base["c_inhexc"]
    with pytest.raises(KeyError):
        working_point.setup(perturb={"K_gl": 2.0})


def test_working_point_is_stable_and_responsive():
    params, node = working_point.setup()
    d = criteria.check_dynamics(params, node)
    assert d["stable"] and d["responsive"]
    assert d["mean_e"] == pytest.approx(
        working_point.load()["baseline"]["noise_free_mean_e"], abs=1e-3
    )


def test_short_run_peaks_in_alpha():
    # 10 s, one seed: a coarse check of the stored 60 s baseline
    params, node = working_point.setup()
    r = network.simulate(params, node, duration_ms=12_000, seed=7)
    skip = int(2000 / params["dt"])
    x, fs = downsample(
        lfp_proxy(r.exc[:, skip:], r.inh[:, skip:], params["dt"]), params["dt"], 1000.0
    )
    feats = features_from_psd(*psd(x, fs))
    assert 8 <= feats["peak_hz"].median() <= 13.5
    assert r.exc[:, skip:].std(axis=1).max() <= criteria.THRESHOLDS["sd_e_max"]
