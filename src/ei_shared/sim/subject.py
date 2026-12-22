"""Simulate one virtual subject (S2): parameters, one continuous run, signals, features.

Order of construction, each step multiplying the one before:

1. the working point (``control_v0``), the same in every node;
2. the subject's variation (``jitter-v0``): one log-normal factor per parameter, optionally
   one more per node;
3. covariate effects: ``exp(slope * value)`` per effect;
4. the perturbation: ``factor`` in the selected nodes (the ground truth).

The run is chunked (``transient_s``, then chunks of ``epoch_s``); activity history and noise
state carry over, so it is one continuous run with bounded memory. The epochs are the first
``epochs`` chunks after the transient. Random streams, all from the subject's ``seed``: the noise
from ``seed`` itself; the variation, connectome jitter, cohort draws and initial state from
``(seed, 1)``, ``(seed, 2)``, ``(seed, 3)`` and ``(seed, 4)``, so changing one never changes the
others.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .. import connectomes, features, network, signals
from ..control import THRESHOLDS
from ..control import working_point as wp_mod
from .regions import regions, resolve_nodes
from .schema import TR_S, Subject

SIM_VERSION = "reference-v3"  # v3: features-v0 (S3); v2 added sl_v1, aln_v1 (2026-12-22)
MIN_BOLD_VOLUMES = 20  #: shorter BOLD gets no static FC
# v1: BOLD driven by activity relative to rest (2026-12-20)
FS_HZ = 1000.0  #: sampling rate of the current proxy
BOLD_INPUT_SCALE = 50.0  #: neurolib's WC boldInputTransform scale; applied to E - E_rest


@dataclass
class Built:
    params: dict[str, Any]
    node: dict[str, np.ndarray]
    factors: dict[str, float]  # per-subject factor of each varied parameter (with covariates)
    perturbed: dict[int, list[int]] = field(default_factory=dict)  # perturbation -> nodes


@dataclass
class SubjectResult:
    subject: Subject
    features: pd.DataFrame  # one row per node
    ground_truth: pd.DataFrame  # one row per perturbed node and perturbation
    record: dict[str, Any]  # one row of the subjects table
    epochs: np.ndarray | None = None  # (epochs, nodes, samples) float32, current proxy
    fs: float = FS_HZ
    bold: np.ndarray | None = None  # (nodes, samples) float32, one sample per TR
    tr_s: float = TR_S


def _lognormal(rng: np.random.Generator, sd: float, shape=()) -> np.ndarray:
    return np.exp(sd * rng.standard_normal(shape))


def build(subject: Subject) -> Built:
    """Parameters of a control_v0 subject, ready for :func:`ei_shared.network.simulate`.

    sl_v1 and aln_v1 subjects: :func:`ei_shared.sim.controls.build_model`.
    """
    if subject.family != "wc":
        raise ValueError(
            f"build is for control_v0; use controls.build_model for {subject.working_point}"
        )
    params, node = wp_mod.setup(subject.working_point)
    n = len(params["Cmat"])
    arrays = network.node_arrays(params, node, n)
    var = subject.variation

    rng = np.random.default_rng([subject.seed, 1])
    factors = {p: float(_lognormal(rng, var.sd)) for p in var.params}
    node_factors = {
        p: _lognormal(rng, var.node_sd, n) for p in var.params if p in network.NODE_PARAMS
    }
    for e in subject.covariate_effects:
        f = math.exp(e.slope * subject.covariates[e.covariate])
        factors[e.parameter] = factors.get(e.parameter, 1.0) * f

    for p, f in factors.items():
        if p in network.NODE_PARAMS:
            arrays[p] = arrays[p] * f
        else:
            params[p] = float(params[p]) * f
    for p, f in node_factors.items():
        arrays[p] = arrays[p] * f

    c = subject.connectome
    if c.weight_sd > 0 or c.length_sd > 0:
        rng_c = np.random.default_rng([subject.seed, 2])
        params["Cmat"], params["lengthMat"] = connectomes.jitter(
            (np.asarray(params["Cmat"]), np.asarray(params["lengthMat"])),
            c.weight_sd,
            c.length_sd,
            rng_c,
        )

    # neurolib draws a random start on every call; draw it from the subject's own stream
    rng_i = np.random.default_rng([subject.seed, 4])
    params["exc_init"] = 0.05 * rng_i.uniform(0, 1, (n, 1))
    params["inh_init"] = 0.05 * rng_i.uniform(0, 1, (n, 1))

    perturbed = {}
    for k, pert in enumerate(subject.perturbation):
        idx = resolve_nodes(pert.nodes, subject.working_point)
        arrays[pert.parameter][idx] = arrays[pert.parameter][idx] * pert.factor
        perturbed[k] = idx.tolist()
    return Built(params=params, node=arrays, factors=factors, perturbed=perturbed)


def _chunks_ms(subject: Subject) -> tuple[list[float], int]:
    s = subject.signals
    n_main = math.ceil(s.run_s / s.epoch_s - 1e-9)
    head = [s.transient_s * 1000] if s.transient_s > 0 else []
    return head + [s.epoch_s * 1000] * n_main, len(head)


def bold_rest(params: dict, node: dict) -> tuple[np.ndarray, str]:
    """Each node's resting E for the BOLD input, from a noise-free run of this network.

    The balloon model expects activity relative to rest. neurolib's WC convention, E x 50,
    drives resting flow to many times baseline at fixed points E ~ 0.1, where BOLD barely
    responds and BOLD FC collapses (docs/s2_reference.md). The run starts from the subject's own
    initial state and lasts criteria-v0's ``settle_s``; the rest is the mean E over its last
    ``settle_window_s``. The source is "fixed_point" if E settled there (peak-to-peak below
    ``settle_ptp``), else "noise_free_mean" (the mean of a noise-free oscillation or drift).
    """
    t = THRESHOLDS
    r = network.simulate(dict(params, sigma_ou=0.0), node, duration_ms=t["settle_s"] * 1000, seed=0)
    tail = r.exc[:, -int(round(t["settle_window_s"] * 1000 / r.dt_ms)) :]
    settled = bool(np.all(tail.max(axis=1) - tail.min(axis=1) < t["settle_ptp"]))
    return tail.mean(axis=1, keepdims=True), "fixed_point" if settled else "noise_free_mean"


def feature_set(subject: Subject, epochs: np.ndarray, fs: float, bold=None) -> features.FeatureSet:
    """features-v0 of a subject's MEG-like epochs (contiguous; epochs x regions x samples) and,
    with at least :data:`MIN_BOLD_VOLUMES` volumes, of its BOLD (static FC)."""
    reg = regions()
    rec = features.from_array(
        epochs, fs, reg["name"], "simulation", reg["network"], contiguous=True,
        subject_id=subject.subject_id,
    )  # fmt: skip
    use_bold = bold if bold is not None and bold.shape[1] >= MIN_BOLD_VOLUMES else None
    return features.compute(rec, bold=use_bold)


def feature_record(fset: features.FeatureSet) -> dict[str, Any]:
    """The subject-level features for the subjects table, and the legacy peak summary."""
    skip = {"subject_id", "kind", "n_signals", "n_epochs", "duration_s"}
    out = {k: v for k, v in fset.subject.items() if k not in skip}
    out["clear_peak_share"] = float(
        (fset.nodes["peak_power"] >= THRESHOLDS["clear_peak_power"]).mean()
    )
    return out


def node_tables(
    subject: Subject,
    perturbed: dict[int, list[int]],
    activity: dict[str, np.ndarray],
    feats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The per-node features table, the ground truth and the mask of perturbed nodes."""
    reg = regions()
    n = len(reg)
    mask = np.zeros(n, dtype=bool)
    for idx in perturbed.values():
        mask[idx] = True
    features = pd.concat(
        [
            pd.DataFrame(
                {
                    "subject_id": subject.subject_id,
                    "group": subject.group,
                    "node": reg["node"],
                    "name": reg["name"],
                    "network": reg["network"],
                    "perturbed": mask,
                    **activity,
                }
            ),
            feats,
        ],
        axis=1,
    )
    gt_rows = [
        {
            "subject_id": subject.subject_id,
            "perturbation": k,
            "parameter": pert.parameter,
            "factor": pert.factor,
            "label": pert.label,
            "selector": pert.nodes if isinstance(pert.nodes, str) else "list",
            "node": i,
            "name": reg["name"].iloc[i],
            "network": reg["network"].iloc[i],
        }
        for k, pert in enumerate(subject.perturbation)
        for i in perturbed[k]
    ]
    gt_cols = ["subject_id", "perturbation", "parameter", "factor", "label", "selector", "node"]
    ground_truth = pd.DataFrame(gt_rows, columns=[*gt_cols, "name", "network"])
    return features, ground_truth, mask


def simulate_subject(subject: Subject, keep_raw: bool | None = None) -> SubjectResult:
    """Simulate ``subject``; raw signals are returned if ``keep_raw`` (default: the YAML's).

    control_v0 subjects run here; sl_v1 and aln_v1 subjects in :mod:`ei_shared.sim.controls`.
    """
    if subject.family != "wc":
        from . import controls

        return controls.simulate(subject, keep_raw)
    from neurolib.models.bold import BOLDModel

    t0 = time.perf_counter()
    keep = subject.signals.keep_raw if keep_raw is None else keep_raw
    b = build(subject)
    dt = float(b.params["dt"])
    n = len(b.params["Cmat"])
    chunks, first = _chunks_ms(subject)
    s = subject.signals

    stream = signals.CurrentProxyStream(n, dt, FS_HZ)
    bold = BOLDModel(n, dt) if s.bold_s > 0 else None
    e_rest, rest_source = bold_rest(b.params, b.node) if bold is not None else (None, "")
    kept = []
    sum_e = np.zeros(n)
    sum_e2 = np.zeros(n)
    count = 0
    for k, r in enumerate(
        network.simulate_chunked(b.params, b.node, chunks_ms=chunks, seed=subject.seed)
    ):
        y = stream.push(r.exc, r.inh)
        if bold is not None:
            bold.run((r.exc - e_rest) * BOLD_INPUT_SCALE, append=True)
        if k < first:
            continue
        sum_e += r.exc.sum(axis=1)
        sum_e2 += (r.exc**2).sum(axis=1)
        count += r.exc.shape[1]
        if k - first < s.epochs:
            kept.append(y.astype(np.float32))
    sd_e = np.sqrt(np.maximum(sum_e2 / count - (sum_e / count) ** 2, 0.0))

    bold_out = None
    if bold is not None:
        t_s = np.asarray(bold.t_BOLD, dtype=float).ravel() / 1000.0
        start = s.transient_s + s.bold_discard_s
        keep_idx = np.flatnonzero(t_s > start + 1e-9)[: int(round(s.bold_s / TR_S))]
        bold_out = np.asarray(bold.BOLD)[:, keep_idx].astype(np.float32)

    fset = feature_set(subject, np.stack(kept), stream.fs, bold_out)
    feats = fset.nodes.drop(columns=["signal", "network"])
    node_feats, ground_truth, mask = node_tables(
        subject, b.perturbed, {"mean_e": sum_e / count, "sd_e": sd_e}, feats
    )

    max_sd = float(sd_e.max())
    record = {
        "subject_id": subject.subject_id,
        "group": subject.group,
        "seed": subject.seed,
        "schema": subject.schema_,
        "sim_version": SIM_VERSION,
        "working_point": subject.working_point,
        "variation": subject.variation.version,
        "variation_sd": subject.variation.sd,
        **{f"factor_{p}": f for p, f in b.factors.items()},
        **{f"cov_{k}": v for k, v in subject.covariates.items()},
        "n_perturbed_nodes": int(mask.sum()),
        "perturbation": "; ".join(
            f"{p.parameter} x{p.factor:g} @ {p.nodes if isinstance(p.nodes, str) else 'list'}"
            for p in subject.perturbation
        ),
        "K_gl": float(b.params["K_gl"]),
        "sigma_ou": float(b.params["sigma_ou"]),
        "max_sd_e": max_sd,
        "bold_rest": rest_source,
        "near_linear": max_sd <= THRESHOLDS["sd_e_max"],
        **feature_record(fset),
        "simulated_s": sum(chunks) / 1000.0,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "signal_version": signals.LFP_PROXY_VERSION,
        "proxy_delay_ms": stream.delay_ms,
    }
    return SubjectResult(
        subject=subject,
        features=node_feats,
        ground_truth=ground_truth,
        record=record,
        epochs=np.stack(kept) if keep else None,
        fs=stream.fs,
        bold=bold_out,
    )
