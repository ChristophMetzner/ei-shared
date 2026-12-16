import numpy as np
import pytest

from ei_shared import spectral

FS = 1000.0


def colored(chi, seconds=20.0, peak_hz=None, seed=0):
    """Gaussian signal with power spectrum 1/f**chi, optionally times a bump at peak_hz."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    s = f**-chi
    if peak_hz:
        s = s * (1 + 3.0 * np.exp(-0.5 * ((f - peak_hz) / 2.0) ** 2))
    return np.fft.irfft(np.sqrt(s) * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), n)


def test_power_law_exponent_and_peak_are_recovered():
    df = spectral.spectral_features(colored(1.5, peak_hz=10.0), FS)
    row = df.iloc[0]
    assert abs(row.ap_exponent - 1.5) < 0.3
    assert abs(row.peak_hz - 10.0) < 1.0
    assert row.fit_r2 > 0.9


def test_one_row_per_channel_and_band_powers_are_fractions():
    x = np.stack([colored(1.0, seed=s) for s in range(3)])
    df = spectral.spectral_features(x, FS)
    assert len(df) == 3 and list(df.columns) == list(spectral.FEATURES)
    bands = df[[f"relpow_{b}" for b in spectral.BANDS_HZ]]
    assert (bands > 0).all().all() and (bands.sum(axis=1) <= 1).all()


def test_limit_cycle_frequency_of_a_wc_node():
    from ei_shared.atlas.dynamics import oscillation_frequency, simulate_node
    from ei_shared.signals import downsample, lfp_proxy

    params = {"exc_ext": 1.0}
    exc, _ = simulate_node(params, 3.0, 0.1, seed=0, sigma_ou=0.0)
    truth = oscillation_frequency(exc[10000:], 1e4)
    exc, inh = simulate_node(params, 11.0, 0.1, seed=1, sigma_ou=0.002)
    x, fs = downsample(lfp_proxy(exc, inh, 0.1)[10000:], 0.1, FS)
    row = spectral.spectral_features(x, fs).iloc[0]
    assert abs(row.peak_hz - truth) <= max(1.0, 0.1 * truth)


def test_failed_fit_gives_nan_and_short_signal_raises():
    f = np.linspace(0, 500, 1001)
    row = spectral.features_from_psd(f, np.zeros_like(f)).iloc[0]
    assert np.isnan(row.ap_exponent) and row.n_peaks == 0
    with pytest.raises(ValueError):
        spectral.psd(np.zeros(100), FS)


def test_settings_are_named():
    assert spectral.SETTINGS["version"] == spectral.SPECTRAL_VERSION
    assert spectral.SETTINGS["specparam"]["aperiodic_mode"] == "fixed"
