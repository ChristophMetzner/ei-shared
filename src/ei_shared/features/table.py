"""The shared feature set of one recording: a node table, a subject row and the matrices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import fc as conn
from . import spectra
from .recording import Recording
from .settings import CONNECTIVITY_METRICS, FEATURES_VERSION, POWER_BANDS_HZ

SUBJECT_MEDIANS = (
    "ap_exponent", "ap_offset", "peak_hz", "alpha_hz", "alpha_power",
    *(f"relpow_{b}" for b in POWER_BANDS_HZ),
)  # fmt: skip


@dataclass
class FeatureSet:
    nodes: pd.DataFrame  # one row per signal: spectral features, connectivity strengths
    subject: dict[str, Any]  # one row per subject: summaries
    matrices: dict[str, np.ndarray] = field(default_factory=dict)  # "<metric>_<band>", "bold_fc"
    freqs: np.ndarray | None = None
    power: np.ndarray | None = None  # signals x frequencies


def _add_matrix(fs: FeatureSet, key: str, c: np.ndarray, networks) -> None:
    summary, strength = conn.summarise(c, networks)
    fs.matrices[key] = c
    fs.nodes[f"{key}_strength"] = strength
    for k, v in summary.items():
        fs.subject[f"{key}_{k}" if k in ("mean", "within", "between") else f"{key}_net_{k}"] = v


def compute(
    rec: Recording,
    connectivity: bool = True,
    metrics=CONNECTIVITY_METRICS,
    bands=None,
    bold: np.ndarray | None = None,
) -> FeatureSet:
    """features-v0 of a recording; ``bold`` (signals x volumes, same signals) adds static FC."""
    f, p = spectra.spectrum(rec)
    nodes = spectra.table_from_spectrum(f, p, rec.names)
    if rec.networks is not None:
        nodes.insert(1, "network", list(rec.networks))
    e = rec.epochs
    subject: dict[str, Any] = {
        "subject_id": rec.subject_id,
        "kind": rec.kind,
        "n_signals": rec.n_signals,
        "n_epochs": int(e.shape[0]),
        "duration_s": rec.duration_s,
        "features_version": FEATURES_VERSION,
    }
    for c in SUBJECT_MEDIANS:
        subject[f"median_{c}"] = float(np.nanmedian(nodes[c])) if nodes[c].notna().any() else np.nan
    subject["alpha_share"] = float(nodes["alpha_hz"].notna().mean())
    out = FeatureSet(nodes, subject, {}, f, p)
    if connectivity:
        for m, per_band in conn.connectivity(rec, bands, metrics).items():
            for b, c in per_band.items():
                _add_matrix(out, f"{m}_{b}", c, rec.networks)
    if bold is not None:
        bold = np.asarray(bold, dtype=float)
        if bold.shape[0] != rec.n_signals:
            raise ValueError("bold must have the recording's signals as rows")
        _add_matrix(out, "bold_fc", conn.static_fc(bold), rec.networks)
        out.subject["bold_volumes"] = int(bold.shape[1])
    return out


def subject_row(fs: FeatureSet, nodes: bool = True) -> dict[str, Any]:
    """One flat row: the subject summaries and, with ``nodes``, every node feature as
    ``<feature>__<signal>``."""
    row = dict(fs.subject)
    if nodes:
        cols = [c for c in fs.nodes.columns if c not in ("signal", "network")]
        for _, r in fs.nodes.iterrows():
            for c in cols:
                row[f"{c}__{r['signal']}"] = r[c]
    return row
