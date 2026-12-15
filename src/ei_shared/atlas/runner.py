"""Running the atlas: blocks of grid points in parallel, resumable.

Work is split into blocks of ``grid.chunk_size`` consecutive point ids, and each
block is written to ``<out>/chunks/`` as soon as it is done. A block file
records which (point, noise level) it holds, so a rerun computes only what is
missing: after an interruption, or when a change of the validity criteria adds
points to the feature pass. Rows that are no longer needed are dropped. A
different grid in the same folder is refused, so results from two grids are
never mixed.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .dynamics import VALID_REGIMES, classify, wc_defaults
from .features import node_features
from .grid import AXES, Grid
from .stability import summarise

#: expected linear regime for each simulated regime
EXPECTED_LIN = {
    "oscillation": "unstable",
    "fixed_point": "stable",
    "silent": "stable",
    "saturated": "stable",
    "bistable": "multistable",
}


def _dynamics_rows(grid: Grid, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        params = {a: it[a] for a in AXES}
        res = classify(params, grid.dyn_duration_s, grid.dyn_window_s, grid.dt_ms)
        out.append({"point_id": it["point_id"], **res})
    return out


def _feature_rows(grid: Grid, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        params = {a: it[a] for a in AXES}
        seeds = [grid.seed(it["point_id"], it["sigma_index"], r) for r in range(grid.seeds)]
        res = node_features(
            params,
            it["sigma_ou"],
            seeds,
            duration_s=grid.feat_duration_s,
            transient_s=grid.feat_transient_s,
            dt_ms=grid.dt_ms,
        )
        out.append({"point_id": it["point_id"], "sigma_ou": it["sigma_ou"], "seeds": seeds, **res})
    return out


STAGES = {
    "dynamics": (_dynamics_rows, ["point_id"]),
    "features": (_feature_rows, ["point_id", "sigma_ou"]),
}


def _keys(df: pd.DataFrame, cols: list[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[cols])


def _block(
    stage: str, grid: dict[str, Any], missing: list[dict[str, Any]], path: str, wanted: pd.DataFrame
) -> int:
    """Compute ``missing``, merge with what the block file already holds, keep ``wanted``."""
    fn, cols = STAGES[stage]
    new = pd.DataFrame(fn(Grid(**grid), missing))
    p = Path(path)
    df = pd.concat([pd.read_parquet(p), new], ignore_index=True) if p.exists() else new
    df = df[_keys(df, cols).isin(_keys(wanted, cols))]
    df.to_parquet(p, index=False)
    return len(missing)


def _check_manifest(out: Path, grid: Grid) -> None:
    manifest = out / "grid.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("hash") != grid.hash():
            raise RuntimeError(
                f"{out} holds results of a different grid (preset '{old.get('preset')}'). "
                "Use another --out folder or --fresh."
            )
    else:
        out.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"hash": grid.hash(), **grid.as_dict()}, indent=2)
        manifest.write_text(text, encoding="utf-8")


def _run_blocks(
    stage: str,
    grid: Grid,
    items: list[dict[str, Any]],
    out: Path,
    n_jobs: int,
    log: Callable[[str], None],
) -> pd.DataFrame:
    _, cols = STAGES[stage]
    chunk_dir = out / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    blocks: dict[int, list[dict[str, Any]]] = {}
    for it in items:
        blocks.setdefault(int(it["point_id"]) // grid.chunk_size, []).append(it)
    todo, paths = [], []
    for b, its in sorted(blocks.items()):
        path = chunk_dir / f"{stage}_{b:05d}.parquet"
        paths.append(path)
        wanted = pd.DataFrame(its)[cols]
        have = pd.read_parquet(path, columns=cols) if path.exists() else wanted.iloc[:0]
        have_keys = _keys(have, cols)
        missing = [it for it, k in zip(its, _keys(wanted, cols), strict=True) if k not in have_keys]
        if missing or not have_keys.isin(_keys(wanted, cols)).all():
            todo.append((missing, path, wanted))
    total = sum(len(m) for m, _, _ in todo)
    if total < len(items):
        log(f"{stage}: {len(items) - total} of {len(items)} already done, resuming")
    if todo:
        start = time.perf_counter()
        jobs = (delayed(_block)(stage, grid.as_dict(), m, str(p), w) for m, p, w in todo)
        par = Parallel(n_jobs=n_jobs, return_as="generator_unordered")
        next_report, done = 0.1, 0
        for n in par(jobs):
            done += n
            if total and (done / total >= next_report or done == total):
                rate = done / (time.perf_counter() - start)
                eta = (total - done) / rate / 60 if rate else float("nan")
                log(f"{stage}: {done}/{total} ({done / total:4.0%}), about {eta:.1f} min left")
                next_report += 0.1
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def run_dynamics(grid: Grid, out: Path, n_jobs: int, log: Callable[[str], None]) -> pd.DataFrame:
    """Dynamics pass and the linear-stability cross-check, one row per grid point."""
    _check_manifest(out, grid)
    points = grid.points()
    dyn = _run_blocks("dynamics", grid, points.to_dict("records"), out, n_jobs, log)
    df = points.merge(dyn, on="point_id", how="left").sort_values("point_id")
    df = df.reset_index(drop=True)
    log("linear stability of all points")
    lin = summarise(df[list(AXES)], wc_defaults(), dt_ms=grid.dt_ms)
    return label(pd.concat([df, lin], axis=1))


def label(df: pd.DataFrame) -> pd.DataFrame:
    """Combine simulated regime and linear stability into the validity flags.

    The simulations use neurolib's Euler step, so they are compared with the
    stability of the Euler map (``lin_regime_dt``):

    * ``dt_artifact``: an oscillation that exists only because of the step; the
      differential equation has a stable fixed point there (it disappears at a
      finer dt).
    * ``hidden_bistable``: a second attractor that neither start reached, i.e. a
      further stable fixed point, or a stable fixed point of the Euler map while
      both runs ended on a limit cycle.
    * ``valid``: fixed point or oscillation, neither of the above.
    """
    df = df.copy()
    df["lin_agrees"] = df["regime"].map(EXPECTED_LIN) == df["lin_regime_dt"]
    osc = df["regime"] == "oscillation"
    df["dt_artifact"] = osc & (df["lin_regime"] == "stable") & (df["lin_regime_dt"] == "unstable")
    df["hidden_bistable"] = (
        (df["regime"] != "bistable") & (df["lin_regime_dt"] == "multistable")
    ) | (osc & (df["lin_regime_dt"] == "stable"))
    df["valid"] = df["regime"].isin(VALID_REGIMES) & ~df["hidden_bistable"] & ~df["dt_artifact"]
    return df


def run_features(
    grid: Grid, dyn: pd.DataFrame, out: Path, n_jobs: int, log: Callable[[str], None]
) -> pd.DataFrame:
    """Feature pass for all valid points at every noise level."""
    valid = dyn.loc[dyn["valid"], ["point_id", *AXES]]
    tasks = [
        {**row, "sigma_index": k, "sigma_ou": float(s)}
        for k, s in enumerate(grid.sigma_ou)
        for row in valid.to_dict("records")
    ]
    feats = _run_blocks("features", grid, tasks, out, n_jobs, log)
    if feats.empty:
        return feats
    feats["seeds"] = feats["seeds"].apply(lambda s: [int(v) for v in np.asarray(s)])
    return feats.sort_values(["point_id", "sigma_ou"]).reset_index(drop=True)
