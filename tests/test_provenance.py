import pandas as pd
import pytest
from conftest import load_config

from ei_shared.io import read_provenance, write_parquet
from ei_shared.provenance import collect_provenance, config_hash


def test_roundtrip(cfg, tmp_path):
    prov = collect_provenance(cfg)
    path = write_parquet(pd.DataFrame({"a": [1, 2]}), tmp_path / "x.parquet", prov)
    back = read_provenance(path)
    assert back["seed"] == cfg.seed
    assert back["config_hash"] == config_hash(cfg)
    assert "numpy" in back["packages"]
    assert pd.read_parquet(path)["a"].tolist() == [1, 2]


def test_hash_ignores_paths_but_not_science():
    a = load_config(["paths.results_dir=/somewhere"])
    b = load_config(["paths.results_dir=/elsewhere", "tracking.enabled=false"])
    c = load_config(["seed=1"])
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)


def test_missing_provenance(tmp_path):
    path = tmp_path / "plain.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(KeyError):
        read_provenance(path)
