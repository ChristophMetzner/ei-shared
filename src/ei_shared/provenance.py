"""Provenance record attached to every result file.

The record answers "how do I regenerate this exactly?": project, seed, resolved
config (and its hash), git commit, Python and package versions.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

from omegaconf import DictConfig, OmegaConf

# Versions recorded in every provenance record (missing packages are skipped).
KEY_PACKAGES = (
    "ei-shared",
    "ei-shared",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "hydra-core",
    "neurolib",
    "specparam",
    "scikit-learn",
    "lightgbm",
    "shap",
    "torch",
    "jax",
    "mne",
)


# Config keys that say where a run happened, not what it computed. They are
# left out of the hash so that laptop and cluster runs of one config match.
HASH_EXCLUDE = ("paths", "tracking", "output_file")


def config_hash(cfg: DictConfig) -> str:
    """Short SHA-256 of the resolved scientific config (without paths and logging)."""
    container = OmegaConf.to_container(cfg, resolve=True)
    for key in HASH_EXCLUDE:
        container.pop(key, None)
    text = OmegaConf.to_yaml(OmegaConf.create(container), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info() -> dict[str, Any]:
    """Commit of the working tree and whether it has uncommitted changes."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit or "unknown", "git_dirty": bool(status) if commit else None}


def package_versions(names: tuple[str, ...] = KEY_PACKAGES) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def collect_provenance(cfg: DictConfig) -> dict[str, Any]:
    """Everything needed to regenerate a result file."""
    return {
        "project_id": cfg.get("project_id"),
        "seed": cfg.get("seed"),
        "config_hash": config_hash(cfg),
        **git_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "packages": package_versions(),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
