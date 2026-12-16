"""Cohorts: a YAML file that expands into many virtual subjects, run in parallel (S2).

    cohort: demo
    seed: 20270101                 # every subject's seed is derived from it
    common:                        # merged into every subject (virtual-subject-v0 keys)
      variation: {sd: 0.05}
      signals: {epochs: 4, epoch_s: 10}
    groups:
      - {name: control, group: control, n: 10}
      - name: same_nodes           # the same target nodes in every patient
        group: patient
        n: 10
        perturbation:
          - {parameter: c_inhexc, factor: [0.9, 0.75, 0.6], label: [mild, moderate, severe],
             nodes: "network:default"}
      - name: specific_nodes       # a random half of the network, drawn per patient
        group: patient
        n: 10
        perturbation:
          - {parameter: c_inhexc, factor: 0.75, nodes: {from: "network:default", fraction: 0.5}}
    covariates:                    # drawn per subject: a number, {uniform: [lo, hi]},
      age_like: {uniform: [0, 1]}  # {normal: [mean, sd]} or {choice: [...]}
    covariate_effects:
      - {covariate: age_like, parameter: K_gl, slope: -0.2}

A list of factors (and labels) is cycled over the patients of a group, so severities are
balanced. Every expanded subject is written as YAML next to the results, so any subject can
be re-run on its own.
"""

from __future__ import annotations

import copy
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from ..io import write_parquet
from ..provenance import git_info, package_versions
from .regions import resolve_nodes
from .schema import Subject, load_subject
from .subject import simulate_subject

TABLES = ("subjects", "features", "ground_truth")


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _draw(spec: Any, rng: np.random.Generator) -> float:
    if not isinstance(spec, dict):
        return float(spec)
    ((kind, args),) = spec.items()
    if kind == "uniform":
        return float(rng.uniform(*args))
    if kind == "normal":
        return float(rng.normal(*args))
    if kind == "choice":
        return float(rng.choice(args))
    raise ValueError(f"unknown distribution {kind!r}")


def _cycle(value: Any, i: int) -> Any:
    return value[i % len(value)] if isinstance(value, list) else value


def expand(spec: dict[str, Any]) -> list[Subject]:
    """The subjects of a cohort, in order; deterministic given the cohort's seed."""
    if "single" in spec:  # one subject given in full (the command line's single-subject mode)
        return [load_subject(spec["single"])]
    known = {"cohort", "seed", "common", "groups", "covariates", "covariate_effects"}
    extra = set(spec) - known
    if extra:
        raise ValueError(f"unknown cohort keys {sorted(extra)}")
    groups = spec["groups"]
    total = sum(int(g["n"]) for g in groups)
    seeds = np.random.SeedSequence(int(spec["seed"])).generate_state(total)
    subjects = []
    k = 0
    for g in groups:
        unknown = set(g) - {"name", "group", "n", "id_prefix", "perturbation", "overrides"}
        if unknown:
            raise ValueError(f"group {g.get('name')}: unknown keys {sorted(unknown)}")
        prefix = g.get("id_prefix", g["name"])
        for i in range(int(g["n"])):
            seed = int(seeds[k])
            k += 1
            rng = np.random.default_rng([seed, 3])
            covs = {c: _draw(d, rng) for c, d in (spec.get("covariates") or {}).items()}
            perts = []
            for p in g.get("perturbation") or []:
                nodes = p["nodes"]
                if isinstance(nodes, dict):
                    pool = resolve_nodes(nodes["from"])
                    m = max(1, round(float(nodes["fraction"]) * len(pool)))
                    nodes = sorted(int(x) for x in rng.choice(pool, size=m, replace=False))
                pert = {
                    "parameter": p["parameter"],
                    "factor": _cycle(p["factor"], i),
                    "nodes": nodes,
                }
                if "label" in p:
                    pert["label"] = _cycle(p["label"], i)
                perts.append(pert)
            data = _merge(spec.get("common") or {}, g.get("overrides") or {})
            data.update(
                {
                    "subject_id": f"{prefix}-{i:04d}",
                    "group": g["group"],
                    "seed": seed,
                    "covariates": covs,
                    "covariate_effects": spec.get("covariate_effects") or [],
                    "perturbation": perts,
                }
            )
            subjects.append(load_subject(data))
    ids = [s.subject_id for s in subjects]
    if len(set(ids)) != len(ids):
        raise ValueError("subject ids are not unique (check id_prefix)")
    return subjects


def _run_one(subject: Subject, out: Path) -> str:
    part = out / "parts" / subject.subject_id
    if (part / "done").exists():
        return subject.subject_id
    r = simulate_subject(subject)
    part.mkdir(parents=True, exist_ok=True)
    r.features.to_parquet(part / "features.parquet")
    r.ground_truth.to_parquet(part / "ground_truth.parquet")
    pd.DataFrame([r.record]).to_parquet(part / "subjects.parquet")
    if r.epochs is not None or r.bold is not None:
        (out / "signals").mkdir(exist_ok=True)
        arrays = {"fs": r.fs, "tr_s": r.tr_s}
        if r.epochs is not None:
            arrays["current_proxy"] = r.epochs
        if r.bold is not None:
            arrays["bold"] = r.bold
        np.savez(out / "signals" / f"{subject.subject_id}.npz", **arrays)
    (part / "done").write_text("")
    return subject.subject_id


def provenance(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "cohort": spec.get("cohort"),
        **git_info(),
        "python": platform.python_version(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "packages": package_versions(),
        "cohort_spec": spec,
    }


def run_cohort(
    spec: dict[str, Any] | str | Path, out: str | Path, n_jobs: int = 1
) -> dict[str, Path]:
    """Simulate every subject of a cohort into ``out``; resumable (finished subjects are kept).

    Writes ``subjects.parquet``, ``features.parquet`` and ``ground_truth.parquet`` (with
    provenance), ``cohort.yaml``, one YAML per subject in ``subjects/`` and, for subjects
    with ``keep_raw``, ``signals/<subject_id>.npz``.
    """
    if not isinstance(spec, dict):
        spec = yaml.safe_load(Path(spec).read_text(encoding="utf-8"))
    out = Path(out)
    subjects = expand(spec)
    (out / "subjects").mkdir(parents=True, exist_ok=True)
    (out / "cohort.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    for s in subjects:
        (out / "subjects" / f"{s.subject_id}.yaml").write_text(s.to_yaml(), encoding="utf-8")
    Parallel(n_jobs=n_jobs, batch_size=1)(delayed(_run_one)(s, out) for s in subjects)
    prov = provenance(spec)
    paths = {}
    for name in TABLES:
        parts = [
            pd.read_parquet(out / "parts" / s.subject_id / f"{name}.parquet") for s in subjects
        ]
        parts = [p for p in parts if len(p)] or parts[:1]
        df = pd.concat(parts, ignore_index=True)
        paths[name] = write_parquet(df, out / f"{name}.parquet", prov)
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str), encoding="utf-8")
    return paths
