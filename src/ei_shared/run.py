"""Entry point for all runs.

    # defaults, or with overrides
    uv run python -m ei_shared.run
    uv run python -m ei_shared.run seed=3 task.n_subjects=50
    # sweep, one job after another / in parallel on all cores
    uv run python -m ei_shared.run --multirun seed=0,1,2
    uv run python -m ei_shared.run --multirun seed=0,1,2 hydra/launcher=joblib

Every run logs its parameters and provenance to MLflow and writes a Parquet
file with the provenance embedded. Add new tasks to ``TASKS`` and a matching
config file in ``configs/task/``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from .io import write_parquet
from .provenance import collect_provenance

log = logging.getLogger(__name__)


def example_task(cfg: DictConfig) -> pd.DataFrame:
    """Placeholder task: a seeded random feature table, one row per subject."""
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal((cfg.task.n_subjects, cfg.task.n_features))
    df = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(x.shape[1])])
    df.insert(0, "subject", np.arange(len(df)))
    return df


def cohort_task(cfg: DictConfig) -> pd.DataFrame:
    """S2: simulate the cohort in ``cfg.sim``; returns the subjects table."""
    from .sim import run_cohort

    spec = OmegaConf.to_container(cfg.sim, resolve=True)
    out = Path(cfg.paths.results_dir) / "cohorts" / spec["cohort"]
    paths = run_cohort(spec, out, n_jobs=int(cfg.task.get("n_jobs", 1)))
    return pd.read_parquet(paths["subjects"])


TASKS: dict[str, Callable[[DictConfig], pd.DataFrame]] = {
    "example": example_task,
    "cohort": cohort_task,
}


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def output_path(cfg: DictConfig) -> Path:
    if cfg.get("output_file"):
        return Path(cfg.output_file)
    return Path(cfg.paths.results_dir) / cfg.task.name / f"seed{cfg.seed}.parquet"


def run(cfg: DictConfig) -> Path:
    """Run the configured task and write its result. Usable without Hydra (tests, notebooks)."""
    provenance = collect_provenance(cfg)
    df = TASKS[cfg.task.name](cfg)
    path = write_parquet(df, output_path(cfg), provenance)
    log.info("wrote %s (%d rows, config %s)", path, len(df), provenance["config_hash"])

    if cfg.tracking.enabled:
        _log_to_mlflow(cfg, provenance, path)
    return path


def _log_to_mlflow(cfg: DictConfig, provenance: dict[str, Any], path: Path) -> None:
    """Log one run to a local MLflow store: <tracking.dir>/mlflow.db plus artifacts/."""
    import mlflow

    root = Path(cfg.tracking.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    name = cfg.tracking.experiment
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name, artifact_location=(root / "artifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    with mlflow.start_run(experiment_id=experiment_id):
        mlflow.log_params(_flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags(
            {
                "config_hash": provenance["config_hash"],
                "git_commit": provenance["git_commit"],
                "git_dirty": str(provenance["git_dirty"]),
            }
        )
        mlflow.log_dict(provenance, "provenance.json")
        mlflow.log_artifact(str(path))


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
