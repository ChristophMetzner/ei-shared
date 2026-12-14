"""Markdown summaries: one per machine, and an overview across machines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .accuracy import compare
from .timing import DOCUMENT_SECONDS, extrapolate_bold, summarize_grid


def _fmt(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def machine_summary(
    run: dict[str, Any],
    timing: pd.DataFrame,
    parallel: pd.DataFrame | None,
    accuracy: pd.DataFrame | None,
) -> str:
    m = run["machine"]
    lines = [
        f"# Benchmark: {run['label']}",
        "",
        f"{run['date']} · preset `{run['settings']['preset']}` · ei-shared {run['ei_shared']}"
        f" · {run['elapsed_min']:.1f} min",
        "",
        f"CPU: {m['cpu_model']} ({m['cores_physical']} cores / {m['cores_logical']} threads)"
        f" · RAM {m['ram_gb']} GB · {m['os']} · neurolib {m['neurolib']} · numba {m['numba']}",
        "",
        "## Single runs (one core, 80 nodes)",
        "",
    ]
    summary = summarize_grid(timing)
    shown = summary.rename(
        columns={
            "duration_s": "simulated s",
            "dt_ms": "dt ms",
            "bold": "BOLD",
            "median_wall_s": "wall s (median)",
            "s_per_sim_min": "wall s per simulated min",
            "document_s": "document s",
            "ratio_to_document": "ratio to document",
        }
    )
    lines += [_table(shown), ""]
    bold10 = extrapolate_bold(summary)
    if bold10 is not None:
        doc = DOCUMENT_SECONDS[(600.0, 0.1, True)]
        lines += [
            f"10 min of BOLD, extrapolated from the longest BOLD run: **{bold10 / 60:.1f} min**"
            f" (document: {doc / 60:.1f} min).",
            "",
        ]
    probes = run.get("probes", {})
    if "compile" in probes:
        lines += [
            f"First run in a new Python process (numba compilation): "
            f"{probes['compile']['compile_s']:.1f} s extra.",
            "",
        ]
    if parallel is not None:
        shown = parallel.drop(columns="duration_s").rename(
            columns={
                "n_jobs": "runs at once",
                "mean_wall_s": "wall s per run",
                "efficiency": "efficiency",
                "speedup": "throughput (× one core)",
            }
        )
        lines += [
            "## Parallel runs",
            "",
            f"Each run simulates {parallel.duration_s.iloc[0]:g} s.",
            "",
            _table(shown),
            "",
        ]
        best = parallel.sort_values("speedup").iloc[-1]
        lines += [
            f"Best throughput: {best.speedup:.1f}× one core, with {int(best.n_jobs)} runs at once."
            " The document's core-hour estimates assume one core per run.",
            "",
        ]
    if "memory" in probes:
        mem = probes["memory"]
        d, dt = run["settings"]["memory_probe"]
        lines += [
            "## Memory",
            "",
            f"{d:g} s at dt = {dt:g} ms: peak {mem['peak_rss_mb']:.0f} MB per process"
            f" ({mem['run_increase_mb']:.0f} MB for the run itself).",
            "",
        ]
    if accuracy is not None and not accuracy.empty:
        cmp = compare(accuracy)
        lines += [
            "## Accuracy (provisional features)",
            "",
            "Shift of each variant's median from the reference (dt = 0.1 ms, 60 s), in units of"
            " the reference's SD across seeds. |shift| ≤ 1 means the variant changes the feature"
            " less than another noise seed would. Features are stand-ins until S3; the"
            " systematic study is part of B7.",
            "",
        ]
        for point, group in cmp.groupby("point"):
            wide = group.pivot(index="feature", columns="variant", values="shift_in_sd")
            wide = wide.reset_index()
            lines += [f"**{point}**", "", _table(wide), ""]
    return "\n".join(lines)


def overview(root: Path) -> str:
    """One row per machine folder under ``root``."""
    rows = []
    for run_file in sorted(root.glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        summary = summarize_grid(pd.read_parquet(run_file.parent / "timing.parquet"))

        def wall(d: float, b: bool, summary: pd.DataFrame = summary) -> float | None:
            sel = summary[(summary.duration_s == d) & (summary.dt_ms == 0.1) & (summary.bold == b)]
            return float(sel.median_wall_s.iloc[0]) if len(sel) else None

        speedup = None
        par_file = run_file.parent / "parallel.parquet"
        if par_file.exists():
            speedup = float(pd.read_parquet(par_file).speedup.max())
        bold10 = extrapolate_bold(summary)
        m = run["machine"]
        rows.append(
            {
                "machine": run["label"],
                "date": run["date"],
                "cores": m["cores_physical"],
                "RAM GB": m["ram_gb"],
                "10 s": wall(10.0, False),
                "60 s": wall(60.0, False),
                "60 s + BOLD": wall(60.0, True),
                "10 min BOLD (min)": bold10 / 60 if bold10 else None,
                "best speedup": speedup,
                "compile s": run.get("probes", {}).get("compile", {}).get("compile_s"),
            }
        )
    if not rows:
        return "No benchmark results found."
    doc = {
        "machine": "document (Section 2)",
        "date": "",
        "cores": 8,
        "RAM GB": None,
        "10 s": 3.3,
        "60 s": 19.5,
        "60 s + BOLD": 27.0,
        "10 min BOLD (min)": 4.5,
        "best speedup": None,
        "compile s": None,
    }
    return "\n".join(
        [
            "# Benchmarks across machines",
            "",
            "Wall-clock seconds per run on one core, dt = 0.1 ms, 80 nodes (medians).",
            "",
            _table(pd.DataFrame([doc, *rows])),
            "",
        ]
    )
