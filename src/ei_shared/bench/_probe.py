"""Measurements that need a fresh Python process. Prints one JSON line.

python -m ei_shared.bench._probe compile
python -m ei_shared.bench._probe memory <duration_s> <dt_ms>
"""

from __future__ import annotations

import json
import sys
import time

import psutil


def _peak_rss_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        import resource

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = maxrss if sys.platform == "darwin" else maxrss * 1024  # bytes vs KiB
    return peak / 2**20


def probe_compile() -> dict[str, float]:
    from ei_shared.bench.simulate import connectome, simulate

    connectome()  # data loading is not part of the compile time
    first = time.perf_counter()
    simulate({}, duration_s=0.2, keep_signal=False)
    first = time.perf_counter() - first
    second = time.perf_counter()
    simulate({}, duration_s=0.2, keep_signal=False)
    second = time.perf_counter() - second
    return {"first_run_s": first, "second_run_s": second, "compile_s": first - second}


def probe_memory(duration_s: float, dt_ms: float) -> dict[str, float]:
    from ei_shared.bench.simulate import connectome, simulate, warm_up

    connectome()
    warm_up()
    before = psutil.Process().memory_info().rss / 2**20
    simulate({"sigma_ou": 0.01}, duration_s=duration_s, dt_ms=dt_ms, keep_signal=False)
    peak = _peak_rss_mb()
    return {"rss_before_mb": before, "peak_rss_mb": peak, "run_increase_mb": peak - before}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compile":
        result = probe_compile()
    elif mode == "memory":
        result = probe_memory(float(sys.argv[2]), float(sys.argv[3]))
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    print(json.dumps(result))
