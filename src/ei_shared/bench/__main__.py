"""Command line: ``python -m ei_shared.bench --help``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from importlib import metadata
from pathlib import Path

import pandas as pd
import psutil
from omegaconf import OmegaConf

from ..io import write_parquet
from ..provenance import collect_provenance
from .accuracy import run_accuracy
from .machine import machine_info, machine_label
from .report import machine_summary, overview
from .settings import PRESETS
from .timing import default_levels, parallel_efficiency, run_probe, time_grid

#: Memory one accuracy worker needs: a 60 s run at dt = 0.1 ms peaked at about 2 GB.
GB_PER_ACCURACY_WORKER = 2.5


def _log(msg: str, start: float) -> None:
    print(f"[{(time.perf_counter() - start) / 60:5.1f} min] {msg}", flush=True)


def _folder(out: Path, label: str) -> Path:
    base = out / f"{date.today().isoformat()}_{label}"
    folder, i = base, 2
    while folder.exists():
        folder, i = Path(f"{base}-{i}"), i + 1
    return folder


def _accuracy_jobs(requested: int | None, cores_physical: int) -> int:
    if requested:
        return requested
    free_gb = psutil.virtual_memory().available / 2**30
    return max(1, min(cores_physical, int(free_gb // GB_PER_ACCURACY_WORKER)))


def run(preset: str, out: Path, n_jobs: int | None, seeds: int | None) -> Path:
    start = time.perf_counter()
    settings = PRESETS[preset]()
    if seeds:
        settings.seeds = seeds
    info = machine_info()
    label = machine_label(info)
    folder = _folder(out, label)
    cfg = OmegaConf.create({"project_id": "S6-bench", "seed": None, **settings.as_dict()})
    provenance = collect_provenance(cfg)
    _log(f"Benchmark '{preset}' on {info['cpu_model']}, results in {folder}", start)

    record: dict = {
        "label": label,
        "date": date.today().isoformat(),
        "ei_shared": metadata.version("ei-shared"),
        "machine": info,
        "settings": settings.as_dict(),
        "probes": {},
    }
    if settings.compile_probe:
        _log("compile time (fresh process)", start)
        record["probes"]["compile"] = run_probe("compile")

    _log(f"single runs: {len(settings.timing_grid)} settings x {settings.repeats}", start)
    timing = time_grid(settings.timing_grid, settings.repeats)

    levels = settings.parallel_levels or default_levels(
        info["cores_physical"], info["cores_logical"]
    )
    _log(f"parallel runs: {levels}", start)
    parallel = parallel_efficiency(levels, settings.parallel_duration_s)

    if settings.memory_probe:
        _log("peak memory (fresh process)", start)
        d, dt = settings.memory_probe
        record["probes"]["memory"] = run_probe("memory", str(d), str(dt))

    accuracy = None
    if settings.accuracy:
        jobs = _accuracy_jobs(n_jobs, info["cores_physical"])
        n_runs = len(settings.points) * len(settings.variants) * settings.seeds
        _log(f"accuracy: {n_runs} feature sets on {jobs} workers", start)
        accuracy = run_accuracy(
            settings.points, settings.variants, settings.seeds, jobs, settings.feature_fn
        )

    record["elapsed_min"] = (time.perf_counter() - start) / 60
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_parquet(timing, folder / "timing.parquet", provenance)
    write_parquet(parallel, folder / "parallel.parquet", provenance)
    if accuracy is not None:
        write_parquet(accuracy, folder / "accuracy.parquet", provenance)
    summary = machine_summary(record, timing, parallel, accuracy)
    (folder / "summary.md").write_text(summary, encoding="utf-8")
    _log("done", start)
    print()
    print(summary)
    return folder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ei_shared.bench",
        description="Time neurolib Wilson-Cowan simulations on this machine and check how "
        "features change with coarser dt or shorter runs (prep item S6).",
    )
    parser.add_argument("--quick", action="store_true", help="timing only, about 5 minutes")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="overrides --quick")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"), help="result folder")
    parser.add_argument("--n-jobs", type=int, help="workers for the accuracy check")
    parser.add_argument("--seeds", type=int, help="noise seeds per variant (default 5)")
    parser.add_argument(
        "--collect", type=Path, metavar="DIR", help="write DIR/overview.md from all results"
    )
    args = parser.parse_args(argv)
    # Windows consoles often use cp1252; replace characters such as '≤' instead of failing.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.collect:
        text = overview(args.collect)
        (args.collect / "overview.md").write_text(text, encoding="utf-8")
        print(text)
        return
    preset = args.preset or ("quick" if args.quick else "full")
    run(preset, args.out, args.n_jobs, args.seeds)


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
