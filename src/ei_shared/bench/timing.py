"""Wall-clock cost of simulations: single runs, parallel runs, compile time, memory."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from .simulate import simulate, warm_up

#: Figures from Section 2 of the portfolio document (neurolib 0.6.1, 80 nodes,
#: dt = 0.1 ms, one core of the reference laptop). Key: (duration_s, dt_ms, bold).
DOCUMENT_SECONDS: dict[tuple[float, float, bool], float] = {
    (10.0, 0.1, False): 3.3,
    (60.0, 0.1, False): 19.5,
    (60.0, 0.1, True): 27.0,
    (600.0, 0.1, True): 270.0,  # extrapolated in the document
}

#: Parameters used for all timing runs (noise on, so the noise code path is timed).
TIMING_PARAMS: dict[str, Any] = {"sigma_ou": 0.01}


def time_grid(
    grid: Iterable[tuple[float, float, bool]], repeats: int, params: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Time ``model.run()`` for each (duration_s, dt_ms, bold), ``repeats`` times each."""
    params = TIMING_PARAMS if params is None else params
    warm_up()
    rows = []
    for duration_s, dt_ms, bold in grid:
        for repeat in range(repeats):
            result = simulate(
                params, duration_s, dt_ms=dt_ms, seed=repeat, bold=bold, keep_signal=False
            )
            rows.append(
                {
                    "duration_s": float(duration_s),
                    "dt_ms": float(dt_ms),
                    "bold": bool(bold),
                    "repeat": repeat,
                    "wall_s": result.wall_s,
                }
            )
    return pd.DataFrame(rows)


def summarize_grid(timing: pd.DataFrame) -> pd.DataFrame:
    """Median per setting, seconds per simulated minute, and the document's figure."""
    summary = (
        timing.groupby(["duration_s", "dt_ms", "bold"], as_index=False)["wall_s"]
        .median()
        .rename(columns={"wall_s": "median_wall_s"})
    )
    summary["s_per_sim_min"] = summary["median_wall_s"] / summary["duration_s"] * 60.0
    summary["document_s"] = [
        DOCUMENT_SECONDS.get((d, dt, b))
        for d, dt, b in zip(summary.duration_s, summary.dt_ms, summary.bold, strict=True)
    ]
    summary["ratio_to_document"] = summary["median_wall_s"] / summary["document_s"]
    return summary


def extrapolate_bold(summary: pd.DataFrame, minutes: float = 10.0) -> float | None:
    """Seconds for ``minutes`` of BOLD simulation, from the longest BOLD run timed."""
    bold = summary[summary.bold & (summary.dt_ms == 0.1)]
    if bold.empty:
        return None
    longest = bold.sort_values("duration_s").iloc[-1]
    return float(longest.s_per_sim_min * minutes)


def _timed_task(params: dict[str, Any], duration_s: float) -> float:
    warm_up()  # every worker compiles once before it is timed
    return simulate(params, duration_s, seed=0, keep_signal=False).wall_s


def parallel_efficiency(
    levels: Iterable[int], duration_s: float, params: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Run ``n`` simulations at once for each level ``n``.

    ``efficiency`` = single-run time / mean run time under load; ``speedup`` =
    n × efficiency, i.e. how many cores' worth of throughput the laptop delivers.
    """
    params = TIMING_PARAMS if params is None else params
    rows = []
    for n in levels:
        pool = Parallel(n_jobs=n, backend="loky")
        # Compile in the workers first, so that no worker compiles while others are timed
        # (loky reuses the same workers for the next call with the same n_jobs).
        pool(delayed(warm_up)() for _ in range(2 * n))
        times = pool(delayed(_timed_task)(params, duration_s) for _ in range(n))
        rows.append({"n_jobs": n, "mean_wall_s": float(pd.Series(times).mean())})
    df = pd.DataFrame(rows)
    single = df.loc[df.n_jobs == df.n_jobs.min(), "mean_wall_s"].iloc[0]
    df["efficiency"] = single / df["mean_wall_s"]
    df["speedup"] = df["n_jobs"] * df["efficiency"]
    df["duration_s"] = float(duration_s)
    return df


def default_levels(cores_physical: int, cores_logical: int) -> list[int]:
    return sorted({1, min(4, cores_logical), cores_physical, cores_logical})


def run_probe(mode: str, *args: str) -> dict[str, float]:
    """Run :mod:`ei_shared.bench._probe` in a fresh interpreter."""
    out = subprocess.run(
        [sys.executable, "-m", "ei_shared.bench._probe", mode, *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=1800,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])
