"""Virtual-subject schema ``virtual-subject-v0`` (S2): one YAML file describes one subject.

A draft for the kick-off contract: the students fix the final schema in week 1. Unknown keys
are errors, so typos do not pass silently.

    schema: virtual-subject-v0
    subject_id: pat-0007
    group: patient                     # control | patient
    seed: 1007
    working_point: control_v0
    variation: {sd: 0.05}              # jitter-v0: between-subject differences (provisional)
    covariates: {age_like: 0.4}
    covariate_effects:
      - {covariate: age_like, parameter: K_gl, slope: -0.2}   # K_gl x exp(-0.2 * 0.4)
    perturbation:
      - {parameter: c_inhexc, factor: 0.75, nodes: "network:default", label: moderate}
    signals: {epochs: 4, epoch_s: 10, transient_s: 2, bold_s: 0, keep_raw: false}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import network
from .regions import resolve_nodes

SCHEMA_VERSION = "virtual-subject-v0"
VARIATION_VERSION = "jitter-v0"
#: parameters a subject's variation may change by default (one factor per subject)
VARIATION_PARAMS = (
    "K_gl",
    "c_excexc",
    "c_excinh",
    "c_inhexc",
    "c_inhinh",
    "tau_exc",
    "tau_inh",
    "exc_ext",
)
GLOBAL_PARAMS = ("K_gl", "sigma_ou", "signalV")
TR_S = 2.0  # BOLD sampling interval (neurolib's BOLD model)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Connectome(_Strict):
    dataset: Literal["hcp"] = "hcp"
    weight_sd: float = Field(0.0, ge=0, description="log-normal jitter of each connection weight")
    length_sd: float = Field(0.0, ge=0, description="log-normal jitter of each fibre length")


class Variation(_Strict):
    """Between-subject differences: each parameter times exp(sd * z), z ~ N(0, 1) per subject."""

    version: Literal["jitter-v0"] = VARIATION_VERSION
    sd: float = Field(0.05, ge=0, le=0.5)
    params: tuple[str, ...] = VARIATION_PARAMS
    node_sd: float = Field(0.0, ge=0, le=0.5, description="extra jitter per node (default off)")

    @field_validator("params")
    @classmethod
    def _known(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        bad = set(v) - set(network.NODE_PARAMS) - {"K_gl"}
        if bad:
            raise ValueError(f"cannot vary {sorted(bad)}")
        return v


class CovariateEffect(_Strict):
    """parameter x exp(slope * covariate value), applied to every node."""

    covariate: str
    parameter: str
    slope: float

    @field_validator("parameter")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in network.NODE_PARAMS and v not in GLOBAL_PARAMS:
            raise ValueError(f"unknown parameter {v!r}")
        return v


class Perturbation(_Strict):
    """parameter x factor in the selected nodes (after variation and covariates)."""

    parameter: str
    factor: float = Field(gt=0)
    nodes: str | list[int | str]
    label: str = ""

    @field_validator("parameter")
    @classmethod
    def _node_param(cls, v: str) -> str:
        if v not in network.NODE_PARAMS:
            raise ValueError(f"{v!r} is not a node parameter")
        return v

    @field_validator("nodes")
    @classmethod
    def _resolvable(cls, v: str | list[int | str]) -> str | list[int | str]:
        if len(resolve_nodes(v)) == 0:
            raise ValueError(f"selector {v!r} selects no node")
        return v


class Signals(_Strict):
    epochs: int = Field(4, ge=1)
    epoch_s: float = Field(10.0, ge=2.0, description="at least one 2 s Welch window")
    transient_s: float = Field(2.0, ge=0.0)
    bold_s: float = Field(0.0, ge=0.0, description="BOLD length kept (0 = no BOLD)")
    bold_discard_s: float = Field(20.0, ge=0.0, description="BOLD start-up dropped first")
    keep_raw: bool = False

    @model_validator(mode="after")
    def _bold_grid(self) -> Signals:
        if 0 < self.transient_s < 0.1:
            raise ValueError("transient_s must be 0 or at least 0.1")
        if self.bold_s > 0:
            for name in ("epoch_s", "transient_s", "bold_s", "bold_discard_s"):
                if getattr(self, name) % TR_S:
                    raise ValueError(f"with BOLD, {name} must be a multiple of {TR_S:g} s")
        return self

    @property
    def run_s(self) -> float:
        """Simulated time after the transient."""
        bold = self.bold_discard_s + self.bold_s if self.bold_s > 0 else 0.0
        return max(self.epochs * self.epoch_s, bold)


class Subject(_Strict):
    schema_: Literal["virtual-subject-v0"] = Field(SCHEMA_VERSION, alias="schema")
    subject_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    group: Literal["control", "patient"]
    seed: int = Field(ge=0, lt=2**32)
    working_point: str = "control_v0"
    connectome: Connectome = Connectome()
    variation: Variation = Variation()
    covariates: dict[str, float] = {}
    covariate_effects: list[CovariateEffect] = []
    perturbation: list[Perturbation] = []
    signals: Signals = Signals()

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    @model_validator(mode="after")
    def _consistent(self) -> Subject:
        if self.group == "control" and self.perturbation:
            raise ValueError("a control has no perturbation")
        if self.group == "patient" and not self.perturbation:
            raise ValueError("a patient needs at least one perturbation")
        missing = {e.covariate for e in self.covariate_effects} - set(self.covariates)
        if missing:
            raise ValueError(f"covariate effects without a value: {sorted(missing)}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


def load_subject(source: str | Path | dict[str, Any]) -> Subject:
    """A subject from a YAML file, a YAML string or a dict; checked against the schema."""
    if isinstance(source, dict):
        data = source
    else:
        text = Path(source).read_text(encoding="utf-8") if _is_file(source) else str(source)
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("a subject must be a mapping")
    return Subject.model_validate(data)


def _is_file(source: str | Path) -> bool:
    if isinstance(source, Path):
        return True
    return "\n" not in source and source.endswith((".yaml", ".yml"))
