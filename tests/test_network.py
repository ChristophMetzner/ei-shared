import copy

import numpy as np
import pytest

from ei_shared import network


@pytest.mark.parametrize(
    "extra",
    [
        {"exc_ext": 0.5, "sigma_ou": 0.01, "K_gl": 0.6},
        {"exc_ext": 1.0, "sigma_ou": 0.0, "K_gl": 0.6, "tau_inh": 8.0},
    ],
)
def test_identical_nodes_reproduce_neurolib_bit_for_bit(extra):
    from neurolib.models.wc import WCModel

    cmat, lengths = network.connectome()
    model = WCModel(Cmat=cmat, Dmat=lengths)
    model.params.update(extra)
    model.params.update(duration=200.0, seed=3)
    params = copy.deepcopy(dict(model.params))
    model.run()
    res = network.simulate(params, duration_ms=200.0, seed=3)
    assert np.array_equal(model.exc, res.exc[:, -model.exc.shape[1] :])
    assert np.array_equal(model.inh, res.inh[:, -model.inh.shape[1] :])


def test_node_parameters_act_per_node():
    params = network.default_params()
    params.update(exc_ext=0.5, K_gl=0.0, sigma_ou=0.0)
    c = np.full(80, 12.0)
    c[5] = 6.0
    res = network.simulate(params, {"c_inhexc": c}, duration_ms=500.0, seed=0, init=(0.0, 0.0))
    e = res.exc[:, -1]
    others = np.delete(e, 5)
    assert np.allclose(others, others[0])  # uncoupled, identical nodes
    assert e[5] > others[0] + 0.1  # less inhibition, more activity


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError):
        network.node_arrays(network.default_params(), {"tau_inh": np.ones(3)}, 80)
