import numpy as np
import pytest

from ei_shared import aln_network as an
from ei_shared.control import models


def test_jei_gradient_scales_only_jei():
    node = an.jei_gradient("pa", 0.92, 1.04)
    jei = node["Jei_max"] / an.NODE["Jei_max"]
    np.testing.assert_allclose([jei.min(), jei.max()], [0.92, 1.04])
    assert {k: v for k, v in node.items() if k != "Jei_max"} == {
        k: v for k, v in an.NODE.items() if k != "Jei_max"
    }
    np.testing.assert_array_equal(
        an.jei_gradient(None, 0.9, 1.1)["Jei_max"], an.NODE["Jei_max"] * 1.1
    )


def test_chunks_continue_the_full_state(monkeypatch):
    run = dict(node=an.NODE, c_gl=0.1, signal_v=20.0, offset=None, sigma_ou=0.0, seed=1)
    monkeypatch.setattr(an, "TRANSIENT_MS", 200.0)
    monkeypatch.setattr(an, "CHUNK_MS", 400.0)
    one = an.simulate(**run, total_s=0.4, syn_s=0.4)
    monkeypatch.setattr(an, "CHUNK_MS", 100.0)
    four = an.simulate(**run, total_s=0.4, syn_s=0.4)
    np.testing.assert_array_equal(one[0], four[0])
    np.testing.assert_array_equal(one[1], four[1])
    assert one[0].shape == (80, 400) and one[1].shape == (2, 80, 400)


def test_syn_abs_is_the_sum_of_magnitudes():
    run = dict(node=an.NODE, c_gl=0.1, signal_v=20.0, offset=None, sigma_ou=0.01, seed=1)
    _, s = an.simulate(**run, total_s=0.1, syn_s=0.1)
    assert (s[0] >= 0).all() and (s[1] <= 0).all()
    np.testing.assert_allclose(an.syn_abs(s), np.abs(s[0]) + np.abs(s[1]), rtol=1e-6)


def test_aln_v1_record_matches_the_package():
    rec = models.load("aln_v1")
    assert rec["node"] == an.NODE
    node = models.aln_node()
    np.testing.assert_array_equal(node["Jei_max"], an.jei_gradient("pa", 0.92, 1.04)["Jei_max"])


@pytest.mark.slow
def test_aln_v1_hold_keeps_the_uncoupled_rates():
    p = models.aln_point()
    assert p["c_gl"] == pytest.approx(0.95 * 0.2295703125)
    assert p["hold_info"]["hold_err"] < 0.005
    assert p["offset"].shape == (80,)
