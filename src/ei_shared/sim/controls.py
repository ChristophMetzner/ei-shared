"""Simulate a virtual subject on the control models after criteria-v1: ``sl_v1`` and ``aln_v1``.

Order of construction, as for control_v0 (:mod:`ei_shared.sim.subject`):

1. the working point's per-region node parameters (``ei_shared.control.models``);
2. the subject's variation (``threshold-v0``): the coupling as a fraction u of the noise-free
   threshold, u uniform in ``variation.coupling``; a log-normal factor (truncated at +-2 SD) on
   each of ``variation.params``, optionally one more per node;
3. covariate effects: ``exp(slope * value)`` per effect; "coupling" scales u;
4. the perturbation: ``factor`` in the selected nodes (the ground truth).

The structure: the average connectome, or an individual HCP connectome (named or drawn), with
optional log-normal jitter of weights and lengths (:mod:`ei_shared.connectomes`). The threshold
is that of the subject's own connectome: from the point (average), the pool table (individual)
or computed (jittered: SL about 10 s, ALN about 5 min), so u keeps its meaning.

ALN keeps the hold of the healthy point at the subject's coupling (from the package's hold
table): it is the external input of the unperturbed network, so node variation and
perturbations act on top of it, as in ``models.aln_point``.

Signals are each model's readouts: MEG proxy (SL Re z; ALN the sum of absolute synaptic
currents onto E) at 1 kHz and BOLD at TR 0.72 s (SL from |z|; ALN from the 1-45 Hz envelope of
the MEG proxy). The model's own start-up (SL 5 s, ALN 7.2 s) always runs; ``transient_s`` is
dropped after it. Random streams from the subject's ``seed``: the noise from ``seed`` (SL) or
from ``network.chunk_seeds(seed, ...)`` (ALN chunks); the variation from ``(seed, 1)``; the
connectome (drawn individual, then jitter of weights, then of lengths) from ``(seed, 2)``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import connectomes, envelope_fc, network, spectral
from ..control import THRESHOLDS, models
from .regions import resolve_nodes
from .schema import TR_MODELS_S, Subject

FS_HZ = 1000.0
SIGNAL_VERSION = {"sl": "sl_v1 readouts (MEG Re z, BOLD |z|)", "aln": "aln readouts v1"}


@dataclass
class BuiltModel:
    family: str  # "sl" or "aln"
    arrays: dict[str, Any]  # SL: a, f_node per region; ALN: the node dict (arrays where changed)
    fraction: float  # coupling as a fraction of the noise-free threshold
    coupling: float  # SL k; ALN c_gl
    factors: dict[str, float]  # per-subject factor of each varied parameter (with covariates)
    perturbed: dict[int, list[int]] = field(default_factory=dict)  # perturbation -> nodes
    offset: np.ndarray | None = None  # ALN hold
    hold_source: str = ""
    conn: tuple[np.ndarray, np.ndarray] | None = None  # None: the average connectome
    connectome: str = "average"  # "average" or "hcp-<i>"
    jittered: bool = False
    threshold: float = 0.0  # noise-free threshold on the subject's connectome
    threshold_ratio: float = 1.0  # ... relative to the point's (average connectome)
    threshold_source: str = "point"  # "point", "table" or "computed"


def _truncated(rng: np.random.Generator, sd: float, shape=()) -> np.ndarray:
    return np.exp(sd * np.clip(rng.standard_normal(shape), -2.0, 2.0))


def _scale(arrays: dict[str, Any], key: str, factor, idx=slice(None)) -> None:
    arr = np.broadcast_to(np.asarray(arrays[key], dtype=float), (80,)).copy()
    arr[idx] = arr[idx] * factor
    arrays[key] = arr


def build_model(subject: Subject) -> BuiltModel:
    """Parameters of a subject on sl_v1 or aln_v1."""
    fam, name = subject.family, subject.working_point
    rec = models.load(name)
    var = subject.variation

    rng = np.random.default_rng([subject.seed, 1])
    lo, hi = var.coupling
    fraction = float(rng.uniform(lo, hi))
    factors = {p: float(_truncated(rng, var.sd)) for p in var.params}
    node_factors = {p: _truncated(rng, var.node_sd, 80) for p in var.params}
    for e in subject.covariate_effects:
        f = math.exp(e.slope * subject.covariates[e.covariate])
        if e.parameter == "coupling":
            fraction *= f
        else:
            factors[e.parameter] = factors.get(e.parameter, 1.0) * f

    cs = subject.connectome
    rng_c = np.random.default_rng([subject.seed, 2])
    individual = cs.individual
    if individual == "draw":
        individual = int(rng_c.integers(connectomes.N_HCP))
    conn = None
    if cs.jittered:
        conn = connectomes.jitter(connectomes.get(individual), cs.weight_sd, cs.length_sd, rng_c)
    elif individual is not None:
        conn = connectomes.get(individual)
    crit, crit_source = models.threshold(name, individual, conn if cs.jittered else None)
    crit_point, _ = models.threshold(name)

    if fam == "sl":
        from .. import sl

        a, f_node = sl.node_arrays(rec["node"])
        arrays: dict[str, Any] = {"a": a, "f_node": f_node}
    else:
        arrays = models.aln_node(name)
    for p, f in factors.items():
        _scale(arrays, p, f)
    for p, f in node_factors.items():
        if var.node_sd > 0:
            _scale(arrays, p, f)

    perturbed = {}
    for k, pert in enumerate(subject.perturbation):
        idx = resolve_nodes(pert.nodes)
        _scale(arrays, pert.parameter, pert.factor, idx)
        perturbed[k] = idx.tolist()

    offset, source = None, ""
    if fam == "aln" and rec["network"]["hold"]:
        offset, source = models.aln_hold(
            fraction, name, individual, conn if cs.jittered else None, crit
        )
    return BuiltModel(
        family=fam,
        arrays=arrays,
        fraction=fraction,
        coupling=fraction * crit,
        factors=factors,
        perturbed=perturbed,
        offset=offset,
        hold_source=source,
        conn=conn,
        connectome=connectomes.label(individual),
        jittered=cs.jittered,
        threshold=crit,
        threshold_ratio=crit / crit_point,
        threshold_source=crit_source,
    )


def _run(subject: Subject, b: BuiltModel) -> dict[str, Any]:
    """MEG proxy and activity after the transient, BOLD if asked, and model diagnostics."""
    s = subject.signals
    rec = models.load(subject.working_point)
    drop = int(round(s.transient_s * FS_HZ))
    if b.family == "sl":
        from .. import sl

        net = rec["network"]
        z = sl.simulate(
            b.arrays["a"], b.arrays["f_node"], b.coupling, float(net["md_ms"]),
            float(net["beta"]), s.run_s, subject.seed,
            transient_s=float(rec["analysis"]["transient_s"]) + s.transient_s,
            coupling=net["coupling"], conn=b.conn,
        )  # fmt: skip
        out = {
            "meg": sl.meg(z).astype(np.float32),
            "activity": {"amp": np.abs(z).astype(np.float32)},
            "bold": sl.bold(z, discard_s=s.bold_discard_s) if s.bold_s > 0 else None,
        }
        del z
        growth, freq = sl.growth_rate(
            b.arrays["a"], b.arrays["f_node"], b.coupling, float(net["md_ms"]), net["coupling"],
            conn=b.conn,
        )  # fmt: skip
        out["diag"] = {
            "beta": float(net["beta"]),
            "growth_rate": growth,
            "growth_freq_hz": freq,
            "damped": growth < 0,
        }
        return out

    from .. import aln_network

    net = rec["network"]
    total = s.transient_s + s.run_s
    seeds = network.chunk_seeds(subject.seed, aln_network.n_chunks_of(total))
    args = (b.arrays, b.coupling, float(net["signalV"]), b.offset, float(net["sigma_ou"]))
    if s.bold_s > 0:
        r = aln_network.readouts(
            *args, subject.seed, total, discard_s=s.transient_s + s.bold_discard_s,
            chunk_seeds=seeds, conn=b.conn,
        )  # fmt: skip
        meg, rate, bold = r["meg"], r["rate_e"], r["bold"]
    else:
        rate, syn = aln_network.simulate(
            *args, subject.seed, total, syn_s=total, chunk_seeds=seeds, conn=b.conn
        )
        meg, bold = aln_network.syn_abs(syn), None
        del syn
    return {
        "meg": meg[:, drop:],
        "activity": {"rate_e": rate[:, drop:]},
        "bold": bold,
        "diag": {"sigma_ou": float(net["sigma_ou"]), "hold": b.hold_source},
    }


def simulate(subject: Subject, keep_raw: bool | None = None):
    """Simulate ``subject`` (sl_v1 or aln_v1); returns a :class:`~.subject.SubjectResult`."""
    from .subject import SIM_VERSION, SubjectResult, node_tables

    t0 = time.perf_counter()
    keep = subject.signals.keep_raw if keep_raw is None else keep_raw
    s = subject.signals
    b = build_model(subject)
    r = _run(subject, b)
    meg = r["meg"]

    n_ep = int(round(s.epoch_s * FS_HZ))
    psd_sum, kept = None, []
    for i in range(s.epochs):
        y = meg[:, i * n_ep : (i + 1) * n_ep]
        f, p = spectral.psd(y, FS_HZ)
        psd_sum = p if psd_sum is None else psd_sum + p
        if keep:
            kept.append(np.asarray(y, dtype=np.float32))
    feats = spectral.features_from_psd(f, psd_sum / s.epochs)

    activity = {}
    for key, x in r["activity"].items():
        activity[f"mean_{key}"] = x.mean(axis=1, dtype=float)
        activity[f"sd_{key}"] = x.std(axis=1, dtype=float)
    features, ground_truth, mask = node_tables(subject, b.perturbed, activity, feats)

    iu = np.triu_indices(len(meg), 1)
    aec = envelope_fc.band_aec(
        np.asarray(meg[:, : s.epochs * n_ep], dtype=float),
        FS_HZ,
        {"alpha": envelope_fc.BANDS_HZ["alpha"]},
    )["alpha"]
    bold_out, bold_fc = None, float("nan")
    if r["bold"] is not None:
        bold_out = np.asarray(r["bold"])[:, : int(round(s.bold_s / TR_MODELS_S))].astype(np.float32)
        if bold_out.shape[1] >= 20:
            bold_fc = float(np.nanmean(np.corrcoef(bold_out)[iu]))

    record = {
        "subject_id": subject.subject_id,
        "group": subject.group,
        "seed": subject.seed,
        "schema": subject.schema_,
        "sim_version": SIM_VERSION,
        "working_point": subject.working_point,
        "variation": subject.variation.version,
        "variation_sd": subject.variation.sd,
        "coupling_fraction": b.fraction,
        "coupling": b.coupling,
        "connectome": b.connectome,
        "connectome_jittered": b.jittered,
        "threshold": b.threshold,
        "threshold_ratio": b.threshold_ratio,
        "threshold_source": b.threshold_source,
        **{f"factor_{p}": f for p, f in b.factors.items()},
        **{f"cov_{k}": v for k, v in subject.covariates.items()},
        "n_perturbed_nodes": int(mask.sum()),
        "perturbation": "; ".join(
            f"{p.parameter} x{p.factor:g} @ {p.nodes if isinstance(p.nodes, str) else 'list'}"
            for p in subject.perturbation
        ),
        **r["diag"],
        "clear_peak_share": float((feats["peak_power"] >= THRESHOLDS["clear_peak_power"]).mean()),
        "median_peak_hz": float(feats["peak_hz"].median()),
        "aec_alpha_orth": float(np.nanmean(aec["orth"][iu])),
        "aec_alpha_raw": float(np.nanmean(aec["raw"][iu])),
        "bold_fc_mean": bold_fc,
        "simulated_s": s.transient_s + s.run_s,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "signal_version": SIGNAL_VERSION[b.family],
        "spectral_version": spectral.SPECTRAL_VERSION,
    }
    return SubjectResult(
        subject=subject,
        features=features,
        ground_truth=ground_truth,
        record=record,
        epochs=np.stack(kept) if keep else None,
        fs=FS_HZ,
        bold=bold_out,
        tr_s=TR_MODELS_S,
    )
