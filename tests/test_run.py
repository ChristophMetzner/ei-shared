import subprocess
import sys

import pandas as pd
import pytest
from conftest import load_config

from ei_shared.io import read_provenance
from ei_shared.run import run


def test_same_seed_same_result(tmp_path):
    def result(seed, folder):
        cfg = load_config(
            [
                f"seed={seed}",
                f"paths.results_dir={(tmp_path / folder).as_posix()}",
                "tracking.enabled=false",
            ]
        )
        return pd.read_parquet(run(cfg))

    pd.testing.assert_frame_equal(result(0, "a"), result(0, "b"))
    assert not result(0, "c").equals(result(1, "d"))


def test_run_writes_provenance(cfg):
    path = run(cfg)
    assert read_provenance(path)["project_id"] == cfg.project_id


def test_run_logs_to_mlflow(tmp_path):
    cfg = load_config([f"paths.results_dir={tmp_path.as_posix()}"])
    run(cfg)
    run(cfg)  # second run reuses the experiment
    import mlflow

    runs = mlflow.search_runs(experiment_names=[cfg.tracking.experiment])
    assert len(runs) == 2
    assert (tmp_path / "mlflow" / "mlflow.db").exists()


def test_parallel_sweep_on_laptop(tmp_path):
    """The joblib launcher runs a multirun sweep in parallel processes."""
    cmd = [
        sys.executable,
        "-m",
        "ei_shared.run",
        "--multirun",
        "seed=0,1",
        "hydra/launcher=joblib",
        "hydra.launcher.n_jobs=2",
        "tracking.enabled=false",
        f"paths.results_dir={tmp_path.as_posix()}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    assert sorted(p.name for p in (tmp_path / "example").glob("*.parquet")) == [
        "seed0.parquet",
        "seed1.parquet",
    ]


@pytest.mark.parametrize(
    ("sim", "wp", "folder"),
    [("reference", "aln_v1", "s2-demo-aln"), ("reference_v0", "control_v0", "s2-demo")],
)
def test_cohort_task_runs_the_reference_simulation(tmp_path, sim, wp, folder):
    cfg = load_config(
        [
            "task=cohort",
            f"sim={sim}",
            "sim.groups.0.n=1",
            "sim.groups.1.n=1",
            "sim.common.signals.epochs=1",
            "sim.common.signals.epoch_s=2",
            "sim.common.signals.transient_s=0.2",
            f"paths.results_dir={tmp_path.as_posix()}",
            "tracking.enabled=false",
        ]
    )
    subjects = pd.read_parquet(run(cfg))
    assert subjects["group"].tolist() == ["control", "patient"]
    assert subjects["working_point"].tolist() == [wp, wp]
    assert (tmp_path / "cohorts" / folder / "features.parquet").exists()
