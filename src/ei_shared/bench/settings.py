"""Presets: how much the harness measures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .accuracy import DEFAULT_FEATURE_FN, POINTS, VARIANTS


@dataclass
class Settings:
    preset: str
    #: (simulated seconds, dt in ms, with BOLD) for the single-run timings
    timing_grid: list[tuple[float, float, bool]]
    repeats: int
    #: numbers of simultaneous runs; None = 1, 4, physical and logical cores
    parallel_levels: list[int] | None
    parallel_duration_s: float
    compile_probe: bool
    memory_probe: tuple[float, float] | None  # (duration_s, dt_ms) or None
    accuracy: bool
    seeds: int = 5
    points: dict[str, dict[str, Any]] = field(default_factory=lambda: dict(POINTS))
    variants: dict[str, dict[str, float]] = field(default_factory=lambda: dict(VARIANTS))
    feature_fn: str = DEFAULT_FEATURE_FN

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timing_grid"] = [list(row) for row in self.timing_grid]
        d["memory_probe"] = list(self.memory_probe) if self.memory_probe else None
        return d


def full() -> Settings:
    return Settings(
        preset="full",
        timing_grid=[
            (10.0, 0.1, False),
            (60.0, 0.1, False),
            (10.0, 0.2, False),
            (60.0, 0.2, False),
            (10.0, 0.5, False),
            (60.0, 0.5, False),
            (60.0, 0.1, True),
            (120.0, 0.1, True),
        ],
        repeats=3,
        parallel_levels=None,
        parallel_duration_s=20.0,
        compile_probe=True,
        memory_probe=(60.0, 0.1),
        accuracy=True,
    )


def quick() -> Settings:
    return Settings(
        preset="quick",
        timing_grid=[(10.0, 0.1, False), (60.0, 0.1, False), (60.0, 0.1, True)],
        repeats=1,
        parallel_levels=None,
        parallel_duration_s=10.0,
        compile_probe=True,
        memory_probe=None,
        accuracy=False,
    )


def smoke() -> Settings:
    """Seconds, for tests only."""
    return Settings(
        preset="smoke",
        timing_grid=[(0.5, 0.5, False), (2.5, 0.5, True)],
        repeats=1,
        parallel_levels=[1, 2],
        parallel_duration_s=0.5,
        compile_probe=False,
        memory_probe=(0.5, 0.5),
        accuracy=True,
        seeds=2,
        points={"noise_driven": dict(POINTS["noise_driven"])},
        variants={
            "reference": {"dt_ms": 0.2, "duration_s": 3.0, "segments": 1},
            "dt_0.5ms": {"dt_ms": 0.5, "duration_s": 3.0, "segments": 1},
        },
    )


PRESETS = {"full": full, "quick": quick, "smoke": smoke}
