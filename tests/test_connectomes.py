"""Individual and jittered connectomes for S2 on sl_v1 and aln_v1 (ei_shared.connectomes)."""

from importlib.resources import files

import numpy as np
import pytest

from ei_shared import connectomes, sl
from ei_shared.control import models
from ei_shared.sim import build_model, load_subject, simulate_subject

OFF = ~np.eye(80, dtype=bool)
SHORT = {"epochs": 1, "epoch_s": 4, "transient_s": 0.2}


def subject(wp="sl_v1", seed=3, **connectome):
    return load_subject(
        {"subject_id": "s", "group": "control", "seed": seed, "working_point": wp,
         "connectome": connectome, "signals": SHORT}
    )  # fmt: skip


def test_individual_connectomes_share_the_average_scale():
    c0, d0 = connectomes.average()
    pattern = []
    for i in range(connectomes.N_HCP):
        c, d = connectomes.hcp_individual(i)
        assert np.isclose(c[OFF].mean(), c0[OFF].mean()) and np.isclose(
            d[OFF].mean(), d0[OFF].mean()
        )
        assert np.allclose(c, c.T) and np.allclose(d, d.T) and not np.diag(c).any()
        pattern.append(np.corrcoef(c[OFF], c0[OFF])[0, 1])
        assert not np.array_equal(c, c0)
    assert min(pattern) > 0.95  # individual, but close to the average
    with pytest.raises(ValueError):
        connectomes.hcp_individual(connectomes.N_HCP)


def test_individuals_are_ordered_by_hcp_subject_id():
    """neurolib lists the subjects in file-system order, which differs between platforms."""
    from neurolib.utils.loadData import Dataset

    ids = connectomes.hcp_ids()
    assert list(ids) == sorted(ids) and len(ids) == connectomes.N_HCP
    ds = Dataset("hcp")
    for i, sid in enumerate(ids):
        raw = np.asarray(ds.data["subjects"][sid]["cm"], dtype=float)
        c, _ = connectomes.hcp_individual(i)
        assert np.corrcoef(c[OFF], raw[OFF])[0, 1] > 0.9999, sid


def test_jitter_is_symmetric_and_reproducible():
    conn = connectomes.average()
    a = connectomes.jitter(conn, 0.25, 0.1, np.random.default_rng([5, 2]))
    b = connectomes.jitter(conn, 0.25, 0.1, np.random.default_rng([5, 2]))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert np.allclose(a[0], a[0].T) and np.allclose(a[1], a[1].T)
    ratio = a[0][OFF] / conn[0][OFF]
    assert 0.2 < np.log(ratio).std() < 0.3  # sd 0.25 on the log scale
    same = connectomes.jitter(conn, 0.0, 0.0, np.random.default_rng(0))
    assert np.array_equal(same[0], conn[0]) and same[0] is not conn[0]


def test_pool_table_and_hold_tables_ship_with_the_package():
    for i in range(connectomes.N_HCP):
        for name in ("sl_v1", "aln_v1"):
            crit, source = models.threshold(name, i)
            point, _ = models.threshold(name)
            assert source == "table" and 0.8 < crit / point < 1.2
        assert (files("ei_shared.control") / f"aln_v1_holds_hcp-{i}.csv").is_file()
        offset, source = models.aln_hold(0.935, "aln_v1", i)
        assert source == "table" and offset.shape == (80,)
    assert models.threshold("aln_v1") == (models.load("aln_v1")["network"]["c_gl_crit"], "point")


def test_build_draws_the_connectome_from_the_seed():
    drawn = [build_model(subject(seed=s, individual="draw")).connectome for s in range(40)]
    assert set(drawn) <= {f"hcp-{i}" for i in range(connectomes.N_HCP)} and len(set(drawn)) >= 5
    again = [build_model(subject(seed=s, individual="draw")).connectome for s in range(5)]
    assert again == drawn[:5]
    b = build_model(subject("aln_v1", individual=3))
    crit, _ = models.threshold("aln_v1", 3)
    assert (b.connectome, b.threshold_source, b.hold_source) == ("hcp-3", "table", "table")
    assert np.isclose(b.coupling, b.fraction * crit)
    assert np.isclose(b.threshold_ratio, crit / models.threshold("aln_v1")[0])
    base = build_model(subject("aln_v1"))
    assert (base.connectome, base.conn, base.threshold_ratio) == ("average", None, 1.0)


def test_sl_stays_damped_on_every_pool_connectome():
    """threshold-v0 on each individual connectome: damped at u 0.98 with a or f_node at -2 SD, and
    with both at -2 SD up to u 0.97. The corner u 0.98 with both at -2 SD is neutral (|growth|
    < 0.01 /s; slightly positive on hcp-2 and hcp-6, -0.005 /s on the average connectome)."""
    rec = models.load("sl_v1")
    a, f_node = sl.node_arrays(rec["node"])
    f = np.exp(-0.02)
    for i in range(connectomes.N_HCP):
        crit, _ = models.threshold("sl_v1", i)
        conn = connectomes.hcp_individual(i)
        for fa, ff, u, limit in (
            (f, 1, 0.98, 0),
            (1, f, 0.98, 0),
            (f, f, 0.97, 0),
            (f, f, 0.98, 0.01),
        ):
            g, _ = sl.growth_rate(
                a * fa, f_node * ff, u * crit, rec["network"]["md_ms"], rec["network"]["coupling"],
                conn=conn,
            )  # fmt: skip
            assert g < limit, (i, fa, ff, u, g)


@pytest.mark.slow
def test_jittered_sl_subject_gets_its_own_threshold():
    b = build_model(subject(weight_sd=0.25, length_sd=0.1, seed=8))
    assert (b.jittered, b.threshold_source) == (True, "computed")
    assert np.isclose(b.threshold, models.sl_threshold("sl_v1", b.conn))
    r = simulate_subject(subject(weight_sd=0.25, length_sd=0.1, seed=8))
    rec = r.record
    assert rec["connectome_jittered"] and rec["damped"] and rec["threshold_source"] == "computed"


@pytest.mark.parametrize("wp", ["aln_v1", "sl_v1"])
def test_simulate_on_an_individual_connectome(wp):
    key = "rate_e" if wp == "aln_v1" else "amp"
    r = simulate_subject(subject(wp, individual=5))
    rec = r.record
    assert rec["connectome"] == "hcp-5" and rec["threshold_source"] == "table"
    assert r.features.shape[0] == 80 and np.isfinite(r.features["peak_hz"]).any()
    assert rec["damped"] if wp == "sl_v1" else rec["hold"] == "table"
    r0 = simulate_subject(subject(wp))  # same seed and noise, average connectome
    assert not np.allclose(r.features[f"mean_{key}"], r0.features[f"mean_{key}"])
