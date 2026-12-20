import numpy as np
import pytest

from ei_shared import aln_network as an
from ei_shared.control import models
from ei_shared.control import working_point as wp


def test_sl_perturbation_changes_only_the_selected_regions():
    base = models.sl_point()
    p = models.sl_point(perturb={"a": 0.85, "f_node": 0.75}, nodes="hubs")
    hubs = np.sort(wp.target_nodes())
    changed = np.flatnonzero(p["a"] != base["a"])
    np.testing.assert_array_equal(changed, hubs)
    np.testing.assert_allclose(p["f_node"][hubs], 0.75 * base["f_node"][hubs])
    np.testing.assert_array_equal(np.delete(p["f_node"], hubs), np.delete(base["f_node"], hubs))
    with pytest.raises(KeyError):
        models.sl_point(perturb={"k": 1.1})


def test_perturbation_sets_name_known_parameters():
    for name, allowed in (("sl_v1", set(models.SL_PERTURBABLE)), ("aln_v1", set(an.NODE))):
        rec = models.load(name)
        assert set(rec["perturbations"]) == {"half", "full"}
        for factors in rec["perturbations"].values():
            assert set(factors) <= allowed
        for where in ("all", "hubs"):
            for lo, hi in rec["tolerance"][where].values():
                assert lo <= 1.0 <= hi


@pytest.mark.slow
def test_aln_perturbation_keeps_the_baseline_hold():
    base = models.aln_point()
    p = models.aln_point(perturb={"Jie_max": 0.75}, nodes="network:visual")
    np.testing.assert_array_equal(p["offset"], base["offset"])
    changed = np.flatnonzero(p["node"]["Jie_max"] != base["node"]["Jie_max"])
    assert 0 < len(changed) < 80
    np.testing.assert_array_equal(p["node"]["Jei_max"], base["node"]["Jei_max"])
    with pytest.raises(KeyError):
        models.aln_point(perturb={"c_gl": 1.1})


def test_summary_features_of_a_noisy_alpha_signal():
    rng = np.random.default_rng(0)
    t = np.arange(20_000) / 1000.0
    x = np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.3, (80, 1)))
    x += np.cumsum(rng.standard_normal((80, t.size)), axis=1) * 0.02
    x += 0.3 * rng.standard_normal((80, t.size))
    f = models.summary_features(x, bold=rng.standard_normal((80, 30)))
    assert f["median_peak_hz"] == pytest.approx(10.0, abs=0.5)
    assert {"hubs_relpow_alpha", "aec_alpha_orth", "aec_alpha_raw", "bold_fc_mean"} <= set(f)
    assert abs(f["bold_fc_mean"]) < 0.1
