import numpy as np

from ei_shared import network
from ei_shared.control import linear
from ei_shared.control import working_point as wp


def test_fixed_point_matches_noise_free_simulation():
    params, node = wp.setup()
    fp = linear.fixed_point(params, node)
    assert fp.converged and fp.same_state and fp.max_real_eig < 0
    quiet = dict(params, sigma_ou=0.0)
    r = network.simulate(quiet, node, duration_ms=3000, seed=0, init=(0.0, 0.0))
    np.testing.assert_allclose(fp.exc, r.exc[:, -1], atol=1e-6)
    np.testing.assert_allclose(fp.inh, r.inh[:, -1], atol=1e-6)


def test_variance_from_spectrum_matches_lyapunov():
    params, node = wp.setup()
    fp = linear.fixed_point(params, node)
    sd = linear.sd_e(params, node, fp)
    freqs = np.arange(0.25, 500.01, 0.25)
    sp = linear.spectra(params, node, fp, freqs_hz=freqs)
    var = sp.see.sum(axis=0) * 0.25  # one-sided density integrated over frequency
    np.testing.assert_allclose(np.sqrt(var), sd, rtol=0.03)


def test_unstable_network_is_detected():
    params, node = wp.setup()
    fp = linear.fixed_point(dict(params, K_gl=params["K_gl"] * 32), node)
    assert fp.max_real_eig > 0


def test_zero_frequency_fc_is_a_correlation_matrix():
    params, node = wp.setup()
    fp = linear.fixed_point(params, node)
    fc = linear.zero_freq_fc(params, node, fp)
    np.testing.assert_allclose(np.diag(fc), 1.0)
    np.testing.assert_allclose(fc, fc.T, atol=1e-12)
    assert np.all(np.abs(fc) <= 1 + 1e-12)
