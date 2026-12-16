"""python -m ei_shared.sim <subject-or-cohort.yaml> --out <folder> [--jobs N]"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .cohort import run_cohort


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ei_shared.sim", description=__doc__)
    ap.add_argument("spec", type=Path, help="a subject (virtual-subject-v0) or a cohort YAML")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--jobs", type=int, default=1, help="parallel subjects (default 1)")
    args = ap.parse_args(argv)
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    if "cohort" not in spec:  # a single subject: a cohort of one
        spec = {"cohort": spec["subject_id"], "single": spec}
    paths = run_cohort(spec, args.out, n_jobs=args.jobs)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
