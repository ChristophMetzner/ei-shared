"""Virtual-subject schema (S2): one YAML file describes one subject.

A draft for the kick-off contract: the students fix the final schema in week 1. Unknown keys
are errors, so typos do not pass silently.

``virtual-subject-v1`` (current) runs on one of three working points: ``aln_v1`` (default, the
E/I control model), ``sl_v1`` (the Stuart-Landau reference fit) or ``control_v0``
(Wilson-Cowan)::

    schema: virtual-subject-v1
    subject_id: pat-0007
    group: patient                     # control | patient
    seed: 1007
    working_point: aln_v1
    variation: {coupling: [0.90, 0.98]}  # threshold-v0: fraction of the noise-free threshold
    covariates: {age_like: 0.4}
    covariate_effects:
      - {covariate: age_like, parameter: coupling, slope: -0.02}  # fraction x exp(-0.02 * 0.4)
    perturbation:
      - {parameter: Jei_max, factor: 0.7, nodes: "network:default", label: moderate}
    signals: {epochs: 4, epoch_s: 10, transient_s: 2, bold_s: 0, keep_raw: false}

``virtual-subject-v0`` files keep their meaning: ``control_v0`` with ``jitter-v0`` variation
(each parameter times a log-normal factor, 5 % SD).

Variation ``threshold-v0`` (``sl_v1``, ``aln_v1``): both points sit just below the noise-free
threshold of a collective alpha mode, where a 5 % change of coupling or J_ei crosses it. So a
subject's coupling is drawn uniformly as a fraction of that threshold (``coupling``), and node
parameters get only a small log-normal jitter (``sd``, truncated at +-2 SD) on ``params``:
SL a and f_node, 1 %; ALN none by default, since its node parameters tolerate no 1 % change in
both directions (docs/control_models.md, tolerance).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import network
from .regions import resolve_nodes

SCHEMA_V0 = "virtual-subject-v0"
SCHEMA_VERSION = "virtual-subject-v1"
VARIATION_VERSION = "jitter-v0"  #: variation of control_v0
THRESHOLD_VARIATION = "threshold-v0"  #: variation of sl_v1 and aln_v1
#: working point -> model family
WORKING_POINTS = {"control_v0": "wc", "sl_v1": "sl", "aln_v1": "aln"}
DEFAULT_WORKING_POINT = {SCHEMA_V0: "control_v0", SCHEMA_VERSION: "aln_v1"}
#: parameters a control_v0 subject's variation may change by default (one factor per subject)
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
#: threshold-v0 defaults per model family
THRESHOLD_DEFAULTS = {
    "sl": {"coupling": (0.95, 0.98), "sd": 0.01, "params": ("a", "f_node")},
    "aln": {"coupling": (0.90, 0.98), "sd": 0.01, "params": ()},
}
SL_PARAMS = ("a", "f_node")
TR_S = 2.0  # BOLD sampling interval of control_v0 (neurolib's BOLD model)
TR_MODELS_S = 0.72  # BOLD sampling interval of sl_v1 and aln_v1 (ei_shared.bold)


@cache
def node_params(family: str) -> tuple[str, ...]:
    """Node parameters a perturbation, variation or covariate effect may change."""
    if family == "wc":
        return tuple(network.NODE_PARAMS)
    if family == "sl":
        return SL_PARAMS
    from ..control import working_point

    return tuple(working_point.load("aln_v1")["node"])


def family(working_point: str) -> str:
    return WORKING_POINTS[working_point]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Connectome(_Strict):
    """Structure: the average connectome or one of neurolib's individual HCP connectomes, plus
    optional log-normal jitter (:mod:`ei_shared.connectomes`)."""

    dataset: Literal["hcp"] = "hcp"
    individual: int | Literal["draw"] | None = Field(
        None,
        description="individual HCP connectome 0-6, 'draw' (one from the subject's seed) or "
        "None (the average); sl_v1 and aln_v1 only",
    )
    weight_sd: float = Field(0.0, ge=0, description="log-normal jitter of each connection weight")
    length_sd: float = Field(0.0, ge=0, description="log-normal jitter of each fibre length")

    @field_validator("individual")
    @classmethod
    def _individual(cls, v):
        from ..connectomes import N_HCP

        if isinstance(v, int) and not 0 <= v < N_HCP:
            raise ValueError(f"individual must be 0 to {N_HCP - 1}, 'draw' or null")
        return v

    @property
    def jittered(self) -> bool:
        return self.weight_sd > 0 or self.length_sd > 0


class Variation(_Strict):
    """Between-subject differences.

    ``jitter-v0`` (control_v0): each parameter times exp(sd * z), z ~ N(0, 1) per subject.
    ``threshold-v0`` (sl_v1, aln_v1): coupling = u x the noise-free threshold, u uniform in
    ``coupling``; each of ``params`` times exp(sd * z), z truncated at +-2.
    """

    version: Literal["jitter-v0", "threshold-v0"] = VARIATION_VERSION
    sd: float = Field(0.05, ge=0, le=0.5)
    params: tuple[str, ...] = VARIATION_PARAMS
    node_sd: float = Field(0.0, ge=0, le=0.5, description="extra jitter per node (default off)")
    coupling: tuple[float, float] | None = Field(
        None, description="threshold-v0: range of the coupling as a fraction of the threshold"
    )

    @model_validator(mode="after")
    def _coupling(self) -> Variation:
        if self.version == THRESHOLD_VARIATION:
            if self.coupling is None:
                raise ValueError("threshold-v0 needs a coupling range")
            lo, hi = self.coupling
            if not 0 < lo <= hi < 1:
                raise ValueError("coupling must satisfy 0 < lo <= hi < 1 (below threshold)")
        elif self.coupling is not None:
            raise ValueError("coupling is a threshold-v0 setting")
        return self


class CovariateEffect(_Strict):
    """parameter x exp(slope * covariate value), applied to every node.

    For sl_v1 and aln_v1 the parameter "coupling" scales the subject's coupling fraction.
    """

    covariate: str
    parameter: str
    slope: float


class Perturbation(_Strict):
    """parameter x factor in the selected nodes (after variation and covariates)."""

    parameter: str
    factor: float = Field(gt=0)
    nodes: str | list[int | str]
    label: str = ""

    @field_validator("nodes")
    @classmethod
    def _resolvable(cls, v: str | list[int | str]) -> str | list[int | str]:
        if len(resolve_nodes(v)) == 0:
            raise ValueError(f"selector {v!r} selects no node")
        return v


class Signals(_Strict):
    epochs: int = Field(4, ge=1)
    epoch_s: float = Field(10.0, ge=4.0, description="at least one 4 s Welch window (features-v0)")
    transient_s: float = Field(2.0, ge=0.0)
    bold_s: float = Field(0.0, ge=0.0, description="BOLD length kept (0 = no BOLD)")
    bold_discard_s: float = Field(20.0, ge=0.0, description="BOLD start-up dropped first")
    keep_raw: bool = False

    @model_validator(mode="after")
    def _transient(self) -> Signals:
        if 0 < self.transient_s < 0.1:
            raise ValueError("transient_s must be 0 or at least 0.1")
        return self

    @property
    def run_s(self) -> float:
        """Simulated time after the transient."""
        bold = self.bold_discard_s + self.bold_s if self.bold_s > 0 else 0.0
        return max(self.epochs * self.epoch_s, bold)


class Subject(_Strict):
    schema_: Literal["virtual-subject-v0", "virtual-subject-v1"] = Field(
        SCHEMA_VERSION, alias="schema"
    )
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

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        """Fill the working point and its variation defaults, so the written YAML is explicit."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        schema = data.get("schema", data.get("schema_", SCHEMA_VERSION))
        wp = data.get("working_point") or DEFAULT_WORKING_POINT.get(schema, "control_v0")
        data["working_point"] = wp
        fam = WORKING_POINTS.get(wp)
        var = data.get("variation")
        if fam in THRESHOLD_DEFAULTS and (var is None or isinstance(var, dict)):
            var = dict(var or {})
            var.setdefault("version", THRESHOLD_VARIATION)
            if var["version"] == THRESHOLD_VARIATION:
                for k, v in THRESHOLD_DEFAULTS[fam].items():
                    var.setdefault(k, v)
            data["variation"] = var
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Subject:
        if self.working_point not in WORKING_POINTS:
            raise ValueError(f"unknown working point {self.working_point!r}")
        fam = family(self.working_point)
        if self.schema_ == SCHEMA_V0 and fam != "wc":
            raise ValueError("virtual-subject-v0 runs only on control_v0")
        if self.group == "control" and self.perturbation:
            raise ValueError("a control has no perturbation")
        if self.group == "patient" and not self.perturbation:
            raise ValueError("a patient needs at least one perturbation")
        missing = {e.covariate for e in self.covariate_effects} - set(self.covariates)
        if missing:
            raise ValueError(f"covariate effects without a value: {sorted(missing)}")

        nodes = set(node_params(fam))
        want = VARIATION_VERSION if fam == "wc" else THRESHOLD_VARIATION
        if self.variation.version != want:
            raise ValueError(f"{self.working_point} uses variation {want}")
        globals_ = set(GLOBAL_PARAMS) if fam == "wc" else {"coupling"}
        allowed_var = nodes | ({"K_gl"} if fam == "wc" else set())
        bad = set(self.variation.params) - allowed_var
        if bad:
            raise ValueError(f"cannot vary {sorted(bad)} on {self.working_point}")
        for e in self.covariate_effects:
            if e.parameter not in nodes | globals_:
                raise ValueError(f"unknown parameter {e.parameter!r} for {self.working_point}")
        for p in self.perturbation:
            if p.parameter not in nodes:
                raise ValueError(f"{p.parameter!r} is not a node parameter of {self.working_point}")
        if fam == "wc" and self.connectome.individual is not None:
            raise ValueError("individual connectomes are for sl_v1 and aln_v1, not control_v0")
        s = self.signals
        if fam == "wc" and s.bold_s > 0:
            for name in ("epoch_s", "transient_s", "bold_s", "bold_discard_s"):
                if getattr(s, name) % TR_S:
                    raise ValueError(f"with BOLD, {name} must be a multiple of {TR_S:g} s")
        return self

    @property
    def family(self) -> str:
        """Model family of the working point: "wc", "sl" or "aln"."""
        return family(self.working_point)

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
