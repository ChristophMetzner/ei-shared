import numpy as np
import pytest

from ei_shared import bold, sl
from ei_shared.control import models
from ei_shared.sim.regions import gradient


def test_gradients_span_zero_to_one():
    for kind in ("pa", "hier"):
        g = gradient(kind)
        assert g.shape == (80,)
        assert g.min() == 0.0 and g.max() == 1.0
    with pytest.raises(ValueError):
        gradient("lr")


def test_node_arrays_follow_the_gradient_and_draw():
    p = {"a": -5.0, "da": 15.0, "gradient": "hier", "f_node": 10.0, "sigma_f": 1.0, "het_seed": 2}
    a, f = sl.node_arrays(p)
    assert a.max() == -5.0 and a.min() == -20.0
    np.testing.assert_allclose([f.mean(), f.std()], [10.0, 1.0])
    assert not np.array_equal(f, sl.node_arrays(p | {"het_seed": 3})[1])


def test_simulate_is_reproducible_and_coupling_matters():
    a, f = sl.node_arrays({"a": -5.0, "f_node": 10.0})
    run = dict(k=0.1, md_ms=3.0, beta=0.001, duration_s=0.2, transient_s=0.1)
    z = sl.simulate(a, f, seed=4, **run)
    assert z.shape == (80, 200) and np.iscomplexobj(z)
    np.testing.assert_array_equal(z, sl.simulate(a, f, seed=4, **run))
    assert not np.array_equal(z, sl.simulate(a, f, seed=4, coupling="diffusive", **run))
    with pytest.raises(ValueError):
        sl.simulate(a, f, seed=4, coupling="other", **run)


def test_reference_point_is_just_below_threshold():
    rec = models.load("sl_v1")["network"]
    assert rec["k"] == pytest.approx(rec["k_factor"] * rec["k_crit"], rel=1e-12)
    p = models.sl_point()
    below, hz = sl.growth_rate(p["a"], p["f_node"], p["k"], p["md_ms"])
    above, _ = sl.growth_rate(p["a"], p["f_node"], 1.03 * rec["k_crit"], p["md_ms"])
    assert below < 0 < above
    assert 9.0 < hz < 10.5


def test_bold_and_envelope_readouts():
    t = np.arange(30_000) / 1000.0
    x = np.vstack([np.sin(2 * np.pi * 10 * t), 2 * np.sin(2 * np.pi * 10 * t)])
    env = bold.band_envelope(x, (8.0, 12.0))
    assert env.dtype == np.float32
    np.testing.assert_allclose(np.median(env, axis=1), [1.0, 2.0], rtol=0.01)
    b = bold.from_drive(env + np.linspace(0, 1, t.size))
    assert b.shape == (2, int(np.ceil((30.0 - 20.0) / 0.72)))
    assert np.isfinite(b).all()
