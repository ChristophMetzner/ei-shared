"""Timing and accuracy harness for neurolib Wilson–Cowan simulations (prep item S6).

Run on a laptop with::

    uv run python -m ei_shared.bench --quick   # about 5 min, timing only
    uv run python -m ei_shared.bench           # full run: timing, parallel, memory, accuracy

Results go to ``benchmarks/<date>_<machine>/`` and are submitted by pull request.
The systematic study of integration step and simulation length per feature is
part of thesis B7; this harness only provides the tool and a first check.
"""
