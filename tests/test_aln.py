import copy

import numpy as np
import pytest

from ei_shared import aln, network


def _neurolib_params(**extra) -> dict:
    from neurolib.models.aln import ALNModel

    cmat, lengths = network.connectome()
    params = copy.deepcopy(dict(ALNModel(Cmat=cmat, Dmat=lengths, seed=3).params))
    params.update(duration=200.0, seed=3)
    params.update(extra)
    return params


@pytest.mark.parametrize(
    "extra",
    [
        {},  # neurolib's defaults: noise, coupling
        {"a": 15.0, "b": 40.0, "c_gl": 0.5, "sigma_ou": 0.05, "mue_ext_mean": 1.5, "de": 6.0},
        {"ext_exc_current": 0.3, "ext_inh_rate": 0.002, "tau_si": 12.0, "di": 4.5},
    ],
)
def test_identical_regions_reproduce_neurolib_bit_for_bit(extra):
    from neurolib.models.aln import timeIntegration as ti

    params = _neurolib_params(**extra)
    ref = ti.timeIntegration(copy.deepcopy(params))
    out = aln.time_integration(copy.deepcopy(params))
    assert len(ref) == len(out)
    for r, o in zip(ref, out, strict=True):
        assert np.array_equal(r, o)


def test_region_parameters_match_single_region_runs():
    """Uncoupled regions with their own parameters each equal a one-region neurolib run."""
    from neurolib.models.aln import timeIntegration as ti

    params = _neurolib_params(c_gl=0.0, sigma_ou=0.0, duration=300.0)
    n = len(params["Cmat"])
    rng = np.random.default_rng(0)
    node = {
        "mue_ext_mean": rng.uniform(0.5, 2.5, n),
        "tau_si": rng.uniform(4.0, 15.0, n),
        "de": rng.uniform(2.0, 10.0, n),
        "di": rng.uniform(1.0, 6.0, n),
        "Jei_max": rng.uniform(-4.0, -2.0, n),
        "b": rng.uniform(0.0, 30.0, n),
    }
    out = aln.time_integration(copy.deepcopy(params | node))
    n_t = len(out[0])
    for j in (0, 17, 63):
        single = copy.deepcopy(params)
        single.update({k: float(v[j]) for k, v in node.items()})
        single.update(Cmat=np.zeros((1, 1)), lengthMat=np.zeros((1, 1)))
        for k, v in params.items():
            if k.endswith("_init") or k in ("mue_ou", "mui_ou"):
                single[k] = v[j : j + 1].copy()
        ref = ti.timeIntegration(single)
        assert np.array_equal(ref[1][0, -n_t:], out[1][j, -n_t:])  # rates_exc
        assert np.array_equal(ref[2][0, -n_t:], out[2][j, -n_t:])  # rates_inh
        assert np.array_equal(ref[5][0, -n_t:], out[5][j, -n_t:])  # adaptation current


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError):
        aln.node_arrays(_neurolib_params() | {"tau_se": np.ones(3)}, 80)


def test_shared_state_options_are_refused():
    with pytest.raises(ValueError):
        aln.time_integration(_neurolib_params(filter_sigma=True))


def test_recording_leaves_the_integration_unchanged():
    params = _neurolib_params(sigma_ou=0.05, c_gl=0.5)
    plain = aln.time_integration(copy.deepcopy(params))
    rec = aln.time_integration(copy.deepcopy(params), record_every=10)
    assert len(rec) == len(plain) + 1
    for r, o in zip(plain, rec[:-1], strict=True):
        assert np.array_equal(r, o)
    n_t = len(plain[0])
    assert rec[-1].shape == (2, len(params["Cmat"]), n_t // 10)
    assert (rec[-1][0] >= 0).all() and (rec[-1][1] <= 0).all()


def test_recording_is_the_synaptic_input_entering_mue():
    """Step-wise recording: the last recorded value is J * s at the start of the last step."""
    params = _neurolib_params(sigma_ou=0.0, c_gl=0.5, Jei_max=-2.5)
    dt = params["dt"]
    first = aln.time_integration(copy.deepcopy(params))
    longer = aln.time_integration(
        copy.deepcopy(params | {"duration": params["duration"] + dt}), record_every=1
    )
    assert np.allclose(longer[-1][0][:, -1], params["Jee_max"] * first[6], rtol=0, atol=1e-12)
    assert np.allclose(longer[-1][1][:, -1], -2.5 * first[7], rtol=0, atol=1e-12)
    blocks = aln.time_integration(copy.deepcopy(params), record_every=4)[-1]
    steps = aln.time_integration(copy.deepcopy(params), record_every=1)[-1]
    m = blocks.shape[2]
    assert np.allclose(blocks, steps[:, :, : 4 * m].reshape(2, -1, m, 4).mean(axis=3))


def test_negative_record_every_is_refused():
    with pytest.raises(ValueError):
        aln.time_integration(_neurolib_params(), record_every=-1)
