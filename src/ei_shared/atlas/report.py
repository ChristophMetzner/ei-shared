"""Summary (markdown) and figures of the atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .grid import Grid

# Chart palette: the first three categorical slots of the shared reference palette
# (validated for all-pairs use, i.e. heatmaps) for the regimes that matter; a pale
# step of the fixed-point blue for Euler-step oscillations (stable foci of the
# equations); neutral grays for silent and saturated; a one-hue blue ramp for magnitudes.
INK, INK_2, GRID_INK, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
REGIME_COLORS = {
    "fixed_point": "#257de0",
    "oscillation": "#f47230",
    "bistable": "#00b894",
    "dt_artifact": "#b6d5f8",
    "silent": "#d9d9d9",
    "saturated": "#7a7a7a",
}
REGIME_LABELS = {
    "fixed_point": "fixed point (valid)",
    "oscillation": "oscillation (valid)",
    "bistable": "bistable",
    "dt_artifact": "Euler-step oscillation",
    "silent": "silent",
    "saturated": "saturated",
}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BAND_EDGES = [4, 8, 13, 30, 80]

#: panels of the map figures: rows tau_inh, columns c_excinh (nearest grid levels)
MAP_TAU = (3.75, 8.5, 18.0, 40.0)
MAP_CEI = (8.0, 15.0, 25.0)
#: noise level shown in the feature maps
MAP_SIGMA = 0.01


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _q(s: pd.Series, digits: int = 1) -> str:
    s = s.dropna()
    if s.empty:
        return "–"
    lo, med, hi = np.percentile(s, [10, 50, 90])
    return f"{med:.{digits}f} [{lo:.{digits}f}–{hi:.{digits}f}]"


def _table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _nearest(levels: np.ndarray, value: float) -> float:
    return float(levels[np.abs(levels - value).argmin()])


def reference_points() -> dict[str, dict[str, float]]:
    """Points worth seeing in the summary: neurolib's default and the S6 benchmark points."""
    return {
        "neurolib default (exc_ext 0)": {},
        "benchmark noise-driven (exc_ext 0.5)": {"exc_ext": 0.5},
        "benchmark oscillatory (exc_ext 1.0)": {"exc_ext": 1.0},
    }


def summary(
    dyn: pd.DataFrame, feats: pd.DataFrame, grid: Grid, ranges: dict[str, Any], meta: dict
) -> str:
    from .dataset import lookup

    n = len(dyn)
    out = [
        "# D1 single-node regime atlas",
        "",
        f"ei-shared {ranges['ei_shared']}, preset `{grid.preset}`, grid hash `{grid.hash()}`, "
        f"created {ranges['created']}. {n:,} grid points; {meta.get('elapsed_min', 0):.1f} min "
        f"on {meta.get('n_jobs', '?')} workers.",
        "",
        "Single neurolib WC node; all parameters not on the grid at neurolib defaults "
        "(see `valid_ranges.yaml` for the criteria). Regimes come from noise-free runs "
        "from a low and a high start; features from noisy runs of the LFP-like proxy.",
        "",
        "## Grid",
        "",
    ]
    out.append(
        _table(
            pd.DataFrame(
                [
                    {
                        "parameter": a,
                        "range": f"{min(v):g}–{max(v):g}",
                        "levels": len(v),
                        "valid envelope": "–"
                        if ranges["axes"][a]["valid_envelope"] is None
                        else "{:g}–{:g}".format(*ranges["axes"][a]["valid_envelope"]),
                    }
                    for a, v in grid.axes.items()
                ]
            )
        )
    )
    out += [
        "",
        f"Noise levels (feature pass): {', '.join(f'{s:g}' for s in grid.sigma_ou)}; "
        f"{grid.seeds} seeds × {grid.feat_duration_s:g} s each.",
        "",
    ]

    out += ["## Regimes", ""]
    counts = dyn["regime"].value_counts()
    out.append(
        _table(
            pd.DataFrame(
                {
                    "regime": counts.index,
                    "points": [f"{v:,}" for v in counts.values],
                    "share": [_pct(v / n) for v in counts.values],
                }
            )
        )
    )
    out += [
        "",
        f"**Valid: {_pct(dyn['valid'].mean())}** of the grid ({int(dyn['valid'].sum()):,} points: "
        "fixed point or oscillation, no second attractor, not an artefact of the step). "
        "Excluded on top of the regimes above: "
        f"{int(dyn['hidden_bistable'].sum()):,} points with hidden bistability (a second "
        "attractor found by the stability check only) and "
        f"{int(dyn['dt_artifact'].sum()):,} oscillations that exist only because of "
        f"neurolib's Euler step at dt = {grid.dt_ms:g} ms (the differential equation has a "
        "stable focus there; the oscillation vanishes at a finer step). Not yet settled after "
        f"{grid.dyn_duration_s:g} s: {int((~dyn['settled']).sum()):,} points.",
        "",
        "Limit-cycle frequency of valid oscillations (noise-free): "
        f"{_q(dyn.loc[dyn['valid'] & (dyn['regime'] == 'oscillation'), 'osc_freq_hz'])} Hz "
        "(median [10–90 %]); "
        f"{_pct((dyn.loc[dyn['valid'], 'osc_freq_hz'] > 100).sum() / max(1, dyn['valid'].sum()))}"
        " of valid points oscillate faster than 100 Hz, above the feature range. They count "
        "as valid by the criteria; filter on `osc_freq_hz` if a prior should exclude them.",
        "",
        "## Cross-check: simulation against linear stability",
        "",
    ]
    ct = pd.crosstab(dyn["regime"], dyn["lin_regime_dt"]).reset_index()
    ct.columns.name = None
    out.append(_table(ct))
    ode = pd.crosstab(dyn["lin_regime"], dyn["lin_regime_dt"]).reset_index()
    ode.columns.name = None
    out += [
        "",
        f"Rows: simulated regime; columns: stability of neurolib's Euler map at dt = "
        f"{grid.dt_ms:g} ms. Agreement: {_pct(dyn['lin_agrees'].mean())}. Expected pairs: "
        "oscillation – unstable, bistable – multistable, every fixed-point regime – stable. "
        "A fixed-point regime with multistable means a second stable state neither start "
        "reached; an oscillation with stable means a limit cycle coexists with a stable fixed "
        "point. Both are counted as hidden bistability.",
        "",
        "Differential equation (rows) against the Euler map (columns); off-diagonal "
        "cells are points where the step changes the dynamics:",
        "",
        _table(ode),
        "",
        "## Valid fraction by parameter level",
        "",
    ]
    for a in grid.axes:
        frac = ranges["axes"][a]["valid_fraction_by_level"]
        cells = ", ".join(f"{k:g}: {100 * v:.0f}%" for k, v in frac.items())
        out.append(f"- **{a}**: {cells}")
    out += ["", "## Features (valid points)", ""]
    if feats.empty:
        out.append("No feature pass was run.")
    else:
        rows = []
        for s, g in feats.groupby("sigma_ou"):
            rows.append(
                {
                    "sigma_ou": f"{s:g}",
                    "points": f"{len(g):,}",
                    "peak Hz, median [10–90 %]": _q(g["peak_hz"]),
                    "aperiodic exponent": _q(g["ap_exponent"], 2),
                    "fit R² ≥ 0.9": _pct((g["sp_r2"] >= 0.9).mean()),
                    "noisy gain E < 0.05": _pct((g["noisy_gain_e"] < 0.05).mean()),
                }
            )
        out.append(_table(pd.DataFrame(rows)))
        out += [
            "",
            "Aperiodic fit: specparam, fixed mode, 2–100 Hz. The proxy spectrum is flat below "
            "~40 Hz and falls steeply above (synaptic kernels, 5 ms noise time constant), so a "
            "single exponent is a compromise across a knee: compare exponents within the atlas, "
            "not with EEG values. S3 should settle range and mode.",
            "",
            f"### Peak frequency by tau_inh (sigma_ou = {MAP_SIGMA:g})",
            "",
        ]
        sub = feats[np.isclose(feats["sigma_ou"], MAP_SIGMA)].merge(
            dyn[["point_id", "tau_inh", "regime"]], on="point_id"
        )
        rows = []
        for tau, g in sub.groupby("tau_inh"):
            osc, fp = g[g["regime"] == "oscillation"], g[g["regime"] == "fixed_point"]
            rows.append(
                {
                    "tau_inh (ms)": f"{tau:g}",
                    "oscillation: peak Hz": _q(osc["peak_hz"]),
                    "fixed point: peak Hz": _q(fp["peak_hz"]),
                    "peak in alpha (8–13 Hz)": _pct(g["peak_hz"].between(8, 13).mean()),
                    "peak in gamma (30–80 Hz)": _pct(g["peak_hz"].between(30, 80).mean()),
                }
            )
        out.append(_table(pd.DataFrame(rows)))

    out += ["", "## Reference points", ""]
    rows = []
    for name, params in reference_points().items():
        r = lookup(params, dyn).iloc[0]
        row = {
            "point": name,
            "regime": r["regime"],
            "mean E": f"{r['mean_e']:.3f}",
            "gain E": f"{r['gain_e']:.3f}",
            "limit-cycle Hz": "–" if np.isnan(r["osc_freq_hz"]) else f"{r['osc_freq_hz']:.1f}",
            "resonance Hz": "–"
            if np.isnan(r["lin_resonance_hz"])
            else f"{r['lin_resonance_hz']:.1f}",
        }
        f = feats[(feats["point_id"] == r["point_id"]) & np.isclose(feats["sigma_ou"], MAP_SIGMA)]
        row["noisy peak Hz"] = f"{f['peak_hz'].iloc[0]:.1f}" if len(f) else "–"
        row["exponent"] = f"{f['ap_exponent'].iloc[0]:.2f}" if len(f) else "–"
        rows.append(row)
    out.append(_table(pd.DataFrame(rows)))
    out += [
        "",
        "## Caveats",
        "",
        "- Single node. In the 80-node network each node also receives K_gl × connectome × E, "
        "which shifts its effective input; check any working point in the network (S2).",
        "- Regimes are judged at dt = 0.1 ms (Euler, as in neurolib). The grid is coarse: "
        "near a boundary use `ei_shared.atlas.classify` instead of `lookup`.",
        "- Silence and saturation are defined by sigmoid gain (< "
        f"{ranges['criteria']['gain_min']:g} of its maximum), not by rate.",
        "- LFP proxy and feature settings are provisional (S2/S3 own them); they are recorded "
        "in `valid_ranges.yaml` and in the Parquet provenance.",
        "",
    ]
    return "\n".join(out)


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.edgecolor": "#c2c2c2",
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.titlesize": 9,
            "axes.titlecolor": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.dpi": 150,
        }
    )
    return plt


def _panel_grid(dyn: pd.DataFrame):
    taus = [_nearest(np.sort(dyn["tau_inh"].unique()), t) for t in MAP_TAU]
    ceis = [_nearest(np.sort(dyn["c_excinh"].unique()), c) for c in MAP_CEI]
    return list(dict.fromkeys(taus)), list(dict.fromkeys(ceis))


def _edges(levels: np.ndarray) -> np.ndarray:
    mid = (levels[1:] + levels[:-1]) / 2
    first = levels[0] - (mid[0] - levels[0]) if len(levels) > 1 else levels[0] - 0.5
    last = levels[-1] + (levels[-1] - mid[-1]) if len(levels) > 1 else levels[-1] + 0.5
    return np.concatenate([[first], mid, [last]])


def _maps(dyn, value_of, cmap, norm, title, cbar_label, path, legend=None, ticks=None):
    plt = _style()
    taus, ceis = _panel_grid(dyn)
    ext = np.sort(dyn["exc_ext"].unique())
    cie = np.sort(dyn["c_inhexc"].unique())
    fig, axes = plt.subplots(
        len(taus),
        len(ceis),
        figsize=(2.6 * len(ceis) + 1.6, 2.2 * len(taus) + 0.9),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    mesh = None
    for r, tau in enumerate(taus):
        for c, cei in enumerate(ceis):
            ax = axes[r, c]
            sub = dyn[np.isclose(dyn["tau_inh"], tau) & np.isclose(dyn["c_excinh"], cei)]
            sub = sub.assign(_v=value_of(sub))
            z = sub.pivot_table(index="c_inhexc", columns="exc_ext", values="_v", aggfunc="first")
            z = z.reindex(index=cie, columns=ext)
            mesh = ax.pcolormesh(
                _edges(ext),
                _edges(cie),
                z.to_numpy(float),
                cmap=cmap,
                norm=norm,
                edgecolors=SURFACE,
                linewidth=0.3,
            )
            ax.set_title(f"tau_inh {tau:g} ms · c_excinh {cei:g}", loc="left", pad=3)
            if r == len(taus) - 1:
                ax.set_xlabel("exc_ext")
            if c == 0:
                ax.set_ylabel("c_inhexc")
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    if legend:
        from matplotlib.patches import Patch

        handles = [Patch(color=col, label=lab) for lab, col in legend]
        fig.legend(
            handles=handles,
            loc="upper right",
            ncol=len(handles),
            frameon=False,
            bbox_to_anchor=(0.99, 1.0),
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout(rect=(0, 0, 0.9, 0.95))
        cax = fig.add_axes((0.92, 0.15, 0.015, 0.7))
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_label(cbar_label, color=INK_2)
        cb.outline.set_visible(False)
        if ticks is not None:
            cb.set_ticks(ticks)
            cb.set_ticklabels([f"{t:g}" for t in ticks])
    fig.savefig(path)
    plt.close(fig)
    return path


def figures(dyn: pd.DataFrame, feats: pd.DataFrame, out: Path) -> list[Path]:
    """Regime map, peak-frequency map, exponent map and peak frequency against tau_inh."""
    _style()
    from matplotlib.colors import (
        BoundaryNorm,
        LinearSegmentedColormap,
        ListedColormap,
        LogNorm,
        Normalize,
    )

    out.mkdir(parents=True, exist_ok=True)
    order = ["fixed_point", "oscillation", "bistable", "dt_artifact", "silent", "saturated"]
    code = {k: i for i, k in enumerate(order)}
    regime = dyn["regime"].where(~dyn["hidden_bistable"], "bistable")
    regime = regime.where(~dyn["dt_artifact"], "dt_artifact")
    d = dyn.assign(_regime=regime)
    paths = [
        _maps(
            d,
            lambda s: s["_regime"].map(code),
            ListedColormap([REGIME_COLORS[k] for k in order]),
            BoundaryNorm(np.arange(len(order) + 1) - 0.5, len(order)),
            "Regimes of a single WC node (noise-free)",
            None,
            out / "regimes.png",
            legend=[(REGIME_LABELS[k], REGIME_COLORS[k]) for k in order],
        )
    ]
    if feats.empty:
        return paths
    ramp = LinearSegmentedColormap.from_list("blue", BLUE_RAMP).with_extremes(bad=SURFACE)
    sub = feats[np.isclose(feats["sigma_ou"], MAP_SIGMA)].set_index("point_id")
    d = dyn.join(sub[["peak_hz", "ap_exponent"]], on="point_id")
    paths.append(
        _maps(
            d,
            lambda s: s["peak_hz"],
            ramp,
            LogNorm(2, 100),
            f"Peak frequency of the LFP proxy (sigma_ou {MAP_SIGMA:g}; blank = not valid)",
            "peak frequency (Hz)",
            out / "peak_frequency.png",
            ticks=[2, *BAND_EDGES, 100],
        )
    )
    ex = d["ap_exponent"].dropna()
    lo, hi = np.percentile(ex, [2, 98]) if len(ex) else (0, 1)
    paths.append(
        _maps(
            d,
            lambda s: s["ap_exponent"],
            ramp,
            Normalize(lo, hi),
            f"Aperiodic exponent of the LFP proxy (sigma_ou {MAP_SIGMA:g}; provisional fit)",
            "exponent (2–100 Hz, fixed mode)",
            out / "aperiodic_exponent.png",
        )
    )
    paths.append(_peak_vs_tau(dyn, feats, out / "peak_vs_tau_inh.png"))
    return paths


def _peak_vs_tau(dyn: pd.DataFrame, feats: pd.DataFrame, path: Path) -> Path:
    plt = _style()
    sub = feats[np.isclose(feats["sigma_ou"], MAP_SIGMA)].merge(
        dyn[["point_id", "tau_inh", "regime"]], on="point_id"
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for lo, hi, name in [(8, 13, "alpha"), (30, 80, "gamma")]:
        ax.axhspan(lo, hi, color="#f3f3f3", zorder=0, lw=0)
        ax.text(
            1.002,
            np.sqrt(lo * hi),
            name,
            transform=ax.get_yaxis_transform(),
            color=INK_2,
            va="center",
            fontsize=8,
        )
    for regime, color, label in [
        ("oscillation", REGIME_COLORS["oscillation"], "oscillation"),
        ("fixed_point", REGIME_COLORS["fixed_point"], "fixed point, noise-driven"),
    ]:
        g = sub[sub["regime"] == regime].groupby("tau_inh")["peak_hz"]
        if g.ngroups == 0:
            continue
        q = g.quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(q.index, q[0.1], q[0.9], color=color, alpha=0.18, lw=0)
        ax.plot(q.index, q[0.5], color=color, lw=2, marker="o", ms=4)
        ax.annotate(
            label,
            (q.index[-1], q[0.5].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=INK,
            fontsize=8,
            va="center",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tau_inh (ms)")
    ax.set_ylabel("peak frequency (Hz)")
    ticks = sorted(sub["tau_inh"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks([4, 8, 13, 30, 80])
    ax.set_yticklabels(["4", "8", "13", "30", "80"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID_INK, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(
        f"Peak frequency of valid points: median and 10–90 % (sigma_ou {MAP_SIGMA:g})",
        loc="left",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
