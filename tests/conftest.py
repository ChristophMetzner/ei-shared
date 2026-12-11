from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Compose the project config as Hydra would, without running the app."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides or [])


@pytest.fixture
def cfg(tmp_path: Path) -> DictConfig:
    """Default config writing into a temporary results directory, MLflow off."""
    return load_config([f"paths.results_dir={tmp_path.as_posix()}", "tracking.enabled=false"])
