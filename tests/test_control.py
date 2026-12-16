import numpy as np

from ei_shared import network
from ei_shared.control import criteria


def test_target_nodes_are_the_strongest_hubs():
    cmat, _ = network.connectome()
    t = criteria.target_nodes()
    strength = cmat.sum(axis=1)
    assert len(t) == criteria.THRESHOLDS["target_size"]
    assert strength[t].min() >= np.delete(strength, t).max()


def test_perturbation_scales_only_the_chosen_nodes():
    params = network.default_params()
    arr = criteria.perturbed({}, params, {"c_inhexc": 0.5}, "c_inhexc", [1, 2])
    assert arr["c_inhexc"][1] == params["c_inhexc"] * 0.5
    assert arr["c_inhexc"][0] == params["c_inhexc"]


def test_screen_of_the_benchmark_point():
    # neurolib defaults with exc_ext 0.5: stable, responsive, near-linear at low noise
    r = criteria.evaluate({"exc_ext": 0.5, "K_gl": 0.6, "sigma_ou": 0.002}, stage="screen")
    assert r["H1"] and r["H2"] and r["H3"] and r["passed"]
    loud = criteria.evaluate({"exc_ext": 0.5, "K_gl": 0.6, "sigma_ou": 0.01}, stage="screen")
    assert not loud["H3"]


def test_oscillating_network_fails_h1():
    r = criteria.evaluate({"exc_ext": 1.0, "K_gl": 0.6, "sigma_ou": 0.002}, stage="screen")
    assert not r["H1"] and not r["passed"]


def test_soft_score_prefers_alpha_then_beta():
    base = {"clear_peak_share": 1.0, "max_sd_e": 0.0}
    s = {f: criteria.soft_score({**base, "peak_hz_median": f}) for f in (10.0, 15.0, 25.0, 50.0)}
    assert s[10.0] == 0 and s[10.0] < s[15.0] < s[25.0] < s[50.0]


def test_candidate_may_hold_per_node_arrays():
    w = np.linspace(10.0, 14.0, 80)
    _, node = criteria._split({"c_inhexc": w, "tau_exc": 3.0, "K_gl": 0.5})
    assert np.array_equal(node["c_inhexc"], w) and node["tau_exc"] == 3.0


def test_perturbation_leaves_per_node_arrays_unchanged():
    params = network.default_params()
    w = np.full(80, 12.0)
    criteria.perturbed({"c_inhexc": w}, params, {"c_inhexc": 0.5}, "c_inhexc", None)
    assert np.all(w == 12.0)
