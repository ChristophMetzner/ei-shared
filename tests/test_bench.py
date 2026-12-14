import getpass
import json
import re
import socket

import numpy as np
import pandas as pd
import pytest

from ei_shared.bench.__main__ import main
from ei_shared.bench.accuracy import compare
from ei_shared.bench.features import provisional_features, resolve_feature_fn
from ei_shared.bench.machine import machine_info, machine_label
from ei_shared.bench.simulate import simulate


def test_features_find_a_known_rhythm():
    fs = 1000.0
    t = np.arange(0, 10, 1 / fs)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 40 * t) + 0.1 * rng.standard_normal((6, t.size))
    feats = provisional_features(x, fs)
    assert feats["peak_freq_hz"] == pytest.approx(40, abs=0.5)
    assert feats["relpow_gamma"] > 0.8
    assert sum(feats[f"relpow_{b}"] for b in ("theta", "alpha", "beta", "gamma")) <= 1.0
    assert feats["fc_mean"] > 0.9


def test_feature_fn_is_pluggable():
    assert resolve_feature_fn("ei_shared.bench.features:provisional_features") is (
        provisional_features
    )


def test_simulation_subsamples_to_feature_rate():
    a = simulate({"sigma_ou": 0.01}, duration_s=1.0, dt_ms=0.5, transient_s=0.5)
    b = simulate({"sigma_ou": 0.01}, duration_s=1.0, dt_ms=0.2, transient_s=0.5)
    assert a.fs == b.fs == 1000.0
    assert a.exc.shape == b.exc.shape == (80, 1000)


def test_compare_measures_shift_in_reference_sd():
    rows = [
        {"point": "p", "variant": v, "seed": s, "feature": "f", "value": base + s}
        for v, base in (("reference", 10.0), ("coarse", 13.0))
        for s in range(3)
    ]
    out = compare(pd.DataFrame(rows))
    assert len(out) == 1
    assert out.shift_in_sd.iloc[0] == pytest.approx(3.0)
    assert not out.within_seed_spread.iloc[0]


def _identifying_strings() -> list[str]:
    names = [socket.gethostname(), getpass.getuser()]
    return [n.lower() for n in names if n and len(n) > 2]


def test_machine_info_is_anonymous():
    info = machine_info()
    text = json.dumps(info).lower()
    for name in _identifying_strings():
        assert name not in text
    assert re.fullmatch(r"[a-z0-9-]+-\d+c-\d+gb", machine_label(info))


def test_smoke_run_writes_results_and_overview(tmp_path):
    main(["--preset", "smoke", "--out", str(tmp_path)])
    (folder,) = tmp_path.iterdir()
    names = {p.name for p in folder.iterdir()}
    assert {"run.json", "summary.md", "timing.parquet", "parallel.parquet"} <= names
    assert "accuracy.parquet" in names
    assert "## Single runs" in (folder / "summary.md").read_text(encoding="utf-8")

    published = "".join(
        (folder / n).read_text(encoding="utf-8") for n in ("run.json", "summary.md")
    ).lower()
    for name in _identifying_strings():
        assert name not in published

    main(["--collect", str(tmp_path)])
    assert folder.name.split("_", 1)[1] in (tmp_path / "overview.md").read_text(encoding="utf-8")
