"""features-v0 (prep item S3): known answers, identity with criteria-v1, input handling."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly, welch

from ei_shared import envelope_fc, features
from ei_shared.features import settings

ROOT = Path(__file__).resolve().parents[1]


def colored(rng, n, samples, fs, exponent):
    """Noise with power ~ 1/f^exponent."""
    w = np.fft.rfft(rng.standard_normal((n, samples)), axis=-1)
    f = np.fft.rfftfreq(samples, 1 / fs)
    f[0] = f[1]
    return np.fft.irfft(w / f ** (exponent / 2), n=samples, axis=-1)


def band_noise(rng, samples, fs, band):
    from mne.filter import filter_data

    return filter_data(rng.standard_normal(samples), fs, *band, verbose=False)


def known_spectrum(seed=0, n=3, fs=1000.0, seconds=120, exponent=1.5, alpha_hz=10.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    x = colored(rng, n, len(t), fs, exponent)
    x /= x.std(axis=1, keepdims=True)
    phase = np.cumsum(rng.standard_normal((n, len(t))), axis=1) * np.sqrt(2 * np.pi / fs)
    alpha = np.sin(2 * np.pi * alpha_hz * t + phase)  # a peak at alpha_hz, about 1 Hz wide
    return x + 0.6 * alpha / alpha.std(axis=1, keepdims=True)


# spectra --------------------------------------------------------------------------------


def test_spectral_features_recover_known_exponent_and_alpha():
    x = known_spectrum()
    t = features.spectral_table(features.from_array(x, 1000.0))
    assert np.allclose(t["ap_exponent"], 1.5, atol=0.2)
    assert np.allclose(t["alpha_hz"], 10.0, atol=0.5)
    assert (t["alpha_power"] > 0.2).all() and (t["fit_r2"] > 0.9).all()
    assert (t["relpow_alpha"] > t["relpow_beta"]).all()
    rel = t[[f"relpow_{b}" for b in settings.POWER_BANDS_HZ]].sum(axis=1)
    assert ((rel > 0.9) & (rel <= 1.0 + 1e-9)).all()  # 45-55 Hz is in the total only


PAIRS = (
    ("offset", "ap_offset"), ("exponent", "ap_exponent"), ("r2", "fit_r2"),
    ("alpha_cf", "alpha_hz"), ("alpha_pw", "alpha_power"), ("alpha_bw", "alpha_bw_hz"),
)  # fmt: skip


def test_spectra_match_the_criteria_v1_functions():
    """features-v0 is what criteria-v1 scores with (studies/criteria_v1)."""
    spec = importlib.util.spec_from_file_location(
        "empirical_targets", ROOT / "studies/criteria_v1/empirical_targets.py"
    )
    et = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(et)
    x = known_spectrum(seed=3, n=4, seconds=60)
    # criteria-v1's model spectra (studies/criteria_v1/simulate_score.py, meg_spectra)
    y = resample_poly(x - x.mean(axis=1, keepdims=True), 1, 5, axis=1)
    f0, p0 = welch(y, fs=200.0, window="hann", nperseg=800, noverlap=400, axis=1)
    sel = (f0 >= 1.0) & (f0 <= 90.0)
    f0, p0 = f0[sel], p0[:, sel]
    f, p = features.spectrum(features.from_array(x, 1000.0))
    np.testing.assert_array_equal(f, f0)
    np.testing.assert_allclose(p, p0, rtol=1e-12)
    t = features.table_from_spectrum(f, p)
    rp = et.relpow(f0, p0)
    for b in rp:
        np.testing.assert_allclose(t[f"relpow_{b}"], rp[b], rtol=1e-12)
    for i in range(len(p)):
        ref = et.fit_region(f0, p0[i])
        got = t.iloc[i]
        for k_ref, k in PAIRS:
            assert got[k] == pytest.approx(ref[k_ref], rel=1e-9, nan_ok=True), k
    assert et.FC_BANDS_HZ == settings.CONNECTIVITY_BANDS_HZ
    assert et.RELPOW_BANDS_HZ == settings.POWER_BANDS_HZ
    assert et.SPECPARAM == settings.SPECPARAM and et.FIT_RANGE_HZ == settings.FIT_RANGE_HZ


def test_epochs_average_their_spectra_and_input_is_checked():
    x = known_spectrum(n=2, seconds=24)
    ep = x.reshape(2, 3, -1).transpose(1, 0, 2)  # 3 epochs of 8 s
    f, p = features.spectrum(features.from_array(ep, 1000.0, contiguous=False))
    ps = [features.spectrum_of(e, 1000.0)[1] for e in ep]
    np.testing.assert_allclose(p, np.mean(ps, axis=0))
    _, pc = features.spectrum(features.from_array(ep, 1000.0, contiguous=True))
    np.testing.assert_allclose(pc, features.spectrum_of(x, 1000.0)[1])  # joined, then Welch
    with pytest.raises(ValueError, match="below"):
        features.spectrum(features.from_array(x[:, ::8], 125.0))
    with pytest.raises(ValueError, match="Welch window"):
        features.spectrum(features.from_array(x[:, :3000], 1000.0))
    bad = x.copy()
    bad[0, 5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        features.from_array(bad, 1000.0)
    with pytest.raises(ValueError, match="names"):
        features.from_array(x, 1000.0, names=["a"])


# connectivity ---------------------------------------------------------------------------


def mixed_sources(seed=1, fs=250.0, seconds=120, lag_s=None, leak=0.0):
    """Two alpha-band sources with a shared slow envelope; optional lag of the second, and
    zero-lag leakage of each into the other."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    env = 1 + 0.8 * band_noise(rng, n, fs, (0.02, 0.1)) / 0.05
    env = np.clip(env, 0.1, None)
    s1 = env * band_noise(rng, n, fs, (9, 11))
    s2 = env * band_noise(rng, n, fs, (9, 11)) if lag_s is None else np.roll(s1, int(lag_s * fs))
    s2 = s2 + 0.3 * s2.std() * rng.standard_normal(n) if lag_s is not None else s2
    x = np.stack([s1 + leak * s2, s2 + leak * s1])
    return x + 0.05 * x.std() * rng.standard_normal(x.shape), t


def test_aec_matches_envelope_fc_and_orthogonalisation_removes_leakage():
    x, _ = mixed_sources(leak=0.0)
    c = features.band_connectivity(x, 250.0, metrics=("aec_orth", "aec_raw"))
    ref = envelope_fc.band_aec(x, 250.0, settings.CONNECTIVITY_BANDS_HZ)
    for b in settings.CONNECTIVITY_BANDS_HZ:
        np.testing.assert_allclose(c["aec_orth"][b], ref[b]["orth"])
        np.testing.assert_allclose(c["aec_raw"][b], ref[b]["raw"])
    assert c["aec_raw"]["alpha"][0, 1] > 0.5  # a shared envelope


def independent_source(seed, fs=250.0, seconds=240):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    env = np.clip(1 + 0.8 * band_noise(rng, n, fs, (0.02, 0.1)) / 0.05, 0.1, None)
    return env * band_noise(rng, n, fs, (9, 11))


def test_orthogonalisation_and_wpli_ignore_zero_lag_leakage():
    a, b = independent_source(10), independent_source(11)
    leaky = np.stack([a + 0.5 * b, b + 0.5 * a])  # each signal leaks into the other
    c = features.band_connectivity(leaky, 250.0, bands={"alpha": (8.0, 12.0)})
    assert c["aec_raw"]["alpha"][0, 1] > 0.8  # leakage inflates raw AEC
    assert abs(c["aec_orth"]["alpha"][0, 1]) < 0.15  # ... not the orthogonalised one
    assert c["wpli"]["alpha"][0, 1] < 0.15  # ... nor the phase-lag index


def test_wpli_sees_a_consistent_phase_lag():
    x, _ = mixed_sources(lag_s=0.025)  # a quarter cycle at 10 Hz
    w = features.band_connectivity(x, 250.0, metrics=("wpli",))["wpli"]
    assert w["alpha"][0, 1] > 0.9 and w["alpha"][1, 0] == w["alpha"][0, 1]
    assert w["alpha"][0, 0] == 0.0


def test_separate_epochs_pool_wpli_and_warn_on_short_aec():
    x, _ = mixed_sources(lag_s=0.025, seconds=40)
    ep = x.reshape(2, 4, -1).transpose(1, 0, 2)  # 4 epochs of 10 s
    w = features.band_connectivity(ep, 250.0, contiguous=False, metrics=("wpli",))["wpli"]["alpha"]
    assert w[0, 1] > 0.9
    with pytest.warns(UserWarning, match="envelope low-pass"):
        features.band_connectivity(ep, 250.0, contiguous=False, metrics=("aec_raw",))


def test_summaries_and_static_fc():
    c = np.array([[0, 0.5, 0.1, 0.2], [0.5, 0, 0.3, 0.4], [0.1, 0.3, 0, 0.6], [0.2, 0.4, 0.6, 0]])
    s, strength = features.summarise(c, ["A", "A", "B", "B"])
    assert s["mean"] == pytest.approx(np.mean([0.5, 0.1, 0.2, 0.3, 0.4, 0.6]))
    assert s["within"] == pytest.approx(0.55) and s["A__A"] == 0.5 and s["B__B"] == 0.6
    assert s["between"] == pytest.approx(0.25) and s["A__B"] == pytest.approx(0.25)
    np.testing.assert_allclose(strength, [0.8 / 3, 1.2 / 3, 1.0 / 3, 1.2 / 3])
    rng = np.random.default_rng(0)
    b = rng.standard_normal((5, 200))
    fc = features.static_fc(b)
    np.testing.assert_allclose(features.upper(fc), features.upper(np.corrcoef(b)))
    assert not fc.diagonal().any()


# the whole set --------------------------------------------------------------------------


def test_compute_gives_node_table_subject_row_and_matrices():
    x = known_spectrum(n=4, fs=500.0, seconds=60)
    nets = ["vis", "vis", "dmn", "dmn"]
    rec = features.from_array(x, 500.0, ["a", "b", "c", "d"], "meg", nets, subject_id="s1")
    bold = np.random.default_rng(0).standard_normal((4, 100))
    fs = features.compute(rec, bold=bold)
    assert fs.nodes.shape[0] == 4 and fs.nodes["network"].tolist() == nets
    n_mat = len(settings.CONNECTIVITY_BANDS_HZ) * len(settings.CONNECTIVITY_METRICS) + 1
    assert len(fs.matrices) == n_mat and "bold_fc" in fs.matrices
    s = fs.subject
    assert s["features_version"] == "features-v0" and s["subject_id"] == "s1"
    assert {
        "aec_orth_alpha_mean",
        "wpli_beta_within",
        "bold_fc_net_dmn__vis",
        "alpha_share",
    } <= set(s)
    row = features.subject_row(fs)
    assert row["ap_exponent__c"] == fs.nodes.loc[2, "ap_exponent"]
    assert row["aec_orth_alpha_strength__a"] == fs.nodes.loc[0, "aec_orth_alpha_strength"]
    assert len(features.settings_record()["power_bands_hz"]) == 6


def test_mne_raw_and_epochs():
    mne = pytest.importorskip("mne")
    x = known_spectrum(n=4, fs=250.0, seconds=60) * 1e-5
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 250.0, "eeg")
    raw = mne.io.RawArray(x, info, verbose=False)
    raw.info["bads"] = ["Fz"]
    rec = features.from_mne(raw)
    assert rec.kind == "eeg" and rec.names == ("Cz", "Pz", "Oz") and rec.contiguous
    np.testing.assert_array_equal(rec.data, x[1:])
    epochs = mne.make_fixed_length_epochs(raw, duration=20.0, verbose=False)
    rec_e = features.from_mne(epochs)
    assert rec_e.data.shape == (3, 3, 5000) and not rec_e.contiguous
    fs = features.compute(rec_e, metrics=("wpli",))
    assert fs.nodes["signal"].tolist() == ["Cz", "Pz", "Oz"]
    raw.set_annotations(mne.Annotations([10.0], [2.0], ["BAD_muscle"]))
    with pytest.raises(ValueError, match="bad segments"):
        features.from_mne(raw)
