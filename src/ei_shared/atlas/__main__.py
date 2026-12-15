"""Command line: ``python -m ei_shared.atlas --help``."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import psutil
from omegaconf import OmegaConf

from ..io import write_parquet
from ..provenance import collect_provenance
from .dataset import FILES, derive_ranges, write_ranges
from .features import SETTINGS as FEATURE_SETTINGS
from .grid import PRESETS, Grid
from .report import figures, summary
from .runner import run_dynamics, run_features


def _logger(start: float):
    def log(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:5.1f} min] {msg}", flush=True)

    return log


def _pack(folder: Path, name: str) -> tuple[Path, str]:
    """Zip the files a user needs; returns the path and its SHA-256."""
    path = folder / name
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in FILES:
            zf.write(folder / f, arcname=f)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def run(grid: Grid, out: Path, n_jobs: int, fresh: bool) -> Path:
    start = time.perf_counter()
    log = _logger(start)
    if fresh and out.exists():
        shutil.rmtree(out / "chunks", ignore_errors=True)
        (out / "grid.json").unlink(missing_ok=True)
    log(f"D1 atlas, preset '{grid.preset}': {grid.n_points:,} points on {n_jobs} workers -> {out}")
    dyn = run_dynamics(grid, out, n_jobs, log)
    log(f"valid points: {int(dyn['valid'].sum()):,} of {len(dyn):,}")
    feats = run_features(grid, dyn, out, n_jobs, log)

    cfg = OmegaConf.create(
        {
            "project_id": "D1-atlas",
            "seed": grid.base_seed,
            "grid": grid.as_dict(),
            "features": FEATURE_SETTINGS,
        }
    )
    provenance = collect_provenance(cfg)
    write_parquet(dyn, out / "dynamics.parquet", provenance)
    write_parquet(feats, out / "features.parquet", provenance)
    ranges = derive_ranges(dyn, grid)
    write_ranges(ranges, out / "valid_ranges.yaml")
    elapsed = (time.perf_counter() - start) / 60
    # Wall time of every invocation on this folder, so a resumed run reports the total.
    log_path = out / "timing.json"
    runs = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    runs.append({"elapsed_min": round(elapsed, 2), "n_jobs": n_jobs})
    log_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    meta = {
        "elapsed_min": elapsed,
        "total_min": sum(r["elapsed_min"] for r in runs),
        "invocations": len(runs),
        "n_jobs": n_jobs,
    }
    log("figures and summary")
    figures(dyn, feats, out / "figures")
    text = summary(dyn, feats, grid, ranges, meta)
    (out / "summary.md").write_text(text, encoding="utf-8")
    zip_path, digest = _pack(out, f"d1_atlas_{grid.preset}.zip")
    (out / "run.json").write_text(
        json.dumps({**meta, "zip": zip_path.name, "sha256": digest}, indent=2), encoding="utf-8"
    )
    log(f"done; {zip_path.name} sha256 {digest}")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ei_shared.atlas",
        description="Regime atlas of a single Wilson-Cowan node (prep item D1): regimes, "
        "validity and spectral features over c_excinh, c_inhexc, tau_inh and exc_ext.",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    parser.add_argument(
        "--out", type=Path, help="result folder (default data/d1_atlas/<preset>); resumable"
    )
    parser.add_argument("--n-jobs", type=int, help="workers (default: logical cores)")
    parser.add_argument("--fresh", action="store_true", help="discard finished chunks")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    grid = PRESETS[args.preset]()
    out = args.out or Path("data") / "d1_atlas" / grid.preset
    n_jobs = args.n_jobs or psutil.cpu_count(logical=True) or 1
    run(grid, out, n_jobs, args.fresh)


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
