import numpy as np
from scipy.signal import butter, sosfiltfilt

from ei_shared import envelope_fc


def _signals(seed=0, fs=200.0, seconds=180):
    """Regions: 0 and 1 share a slow alpha envelope with independent carriers (true coupling);
    2 is 0 leaked at zero lag plus independent noise (no true coupling to 0 beyond leakage);
    3 is independent."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    sos = butter(4, [8, 12], "band", fs=fs, output="sos")
    carrier = sosfiltfilt(sos, rng.standard_normal((4, n)), axis=1)
    carrier /= carrier.std(axis=1, keepdims=True)
    slow = sosfiltfilt(butter(2, 0.05, fs=fs, output="sos"), rng.standard_normal(n))
    m = np.exp(0.8 * slow / slow.std())  # strong shared slow amplitude modulation
    x = np.empty((4, n))
    x[0] = m * carrier[0]
    x[1] = m * carrier[1]
    x[2] = 0.8 * x[0] + 0.6 * carrier[2]
    x[3] = carrier[3] * (1 + 0.8 * np.sin(2 * np.pi * 0.013 * t + 1.0))
    return x, fs


def test_shape_symmetry_and_diagonal():
    x, fs = _signals()
    res = envelope_fc.band_aec(x, fs, {"alpha": envelope_fc.BANDS_HZ["alpha"]})
    for kind in ("orth", "raw"):
        c = res["alpha"][kind]
        assert c.shape == (4, 4)
        np.testing.assert_allclose(c, c.T, atol=1e-12)
        assert np.all(np.diag(c) == 0)
        assert np.all(np.abs(c) <= 1)


def test_orthogonalisation_removes_zero_lag_leakage_but_keeps_true_coupling():
    x, fs = _signals()
    res = envelope_fc.band_aec(x, fs, {"alpha": envelope_fc.BANDS_HZ["alpha"]})["alpha"]
    assert res["raw"][0, 2] > 0.6  # leakage looks like strong coupling without correction
    assert abs(res["orth"][0, 2]) < 0.2 * res["raw"][0, 2]
    # shared envelope, independent carriers: true coupling survives orthogonalisation
    assert res["raw"][0, 1] > 0.4
    assert res["orth"][0, 1] > 0.7 * res["raw"][0, 1]
    assert abs(res["orth"][0, 3]) < 0.2 and abs(res["raw"][0, 3]) < 0.2


def test_resample_to_100_hz():
    x = np.random.default_rng(1).standard_normal((2, 10_000))
    assert envelope_fc.resample(x, 1000.0).shape == (2, 1000)
    assert envelope_fc.resample(x, 200.0).shape == (2, 5000)


def test_band_aec_ignores_a_large_common_offset():
    """A constant offset must not create envelope correlation (resample_poly edge steps)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 60_000)) * 0.002 + 0.25  # independent noise on a large mean
    fc = envelope_fc.band_aec(x, 1000.0, {"alpha": (8.0, 12.0)})["alpha"]
    iu = np.triu_indices(4, 1)
    assert np.abs(fc["raw"][iu]).max() < 0.2
    assert np.abs(fc["orth"][iu]).max() < 0.2
