"""Hold table of the ALN control point for S2's coupling variation (2026-12-22).

S2 (threshold-v0) draws each subject's coupling as a fraction of the noise-free threshold. The
ALN threshold is measured with the network held at every coupling (aln_network.threshold), so a
subject needs the hold at its own coupling; one hold takes about 14 s. This computes the holds
on a grid of fractions and stores them with the package; ei_shared.sim interpolates linearly
between grid points.

Check: at off-grid fractions the interpolated offset is compared with a direct hold, and the
noise-free E rates it gives with each region's target rate (the hold's own error measure).

usage: python studies/control_models/aln_holds.py [<out.csv>]
       (default: src/ei_shared/control/aln_v1_holds.csv; model-side data only. A text file:
       the repository ignores *.npz as data.)
"""

import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

NAME = "aln_v1"
FRACTIONS = np.round(np.arange(0.85, 1.0001, 0.01), 2)
CHECK = (0.855, 0.935, 0.955, 0.975)


def _point():
    from ei_shared.control import models

    w = models.load(NAME)["network"]
    return models.aln_node(NAME), float(w["c_gl_crit"]), float(w["signalV"])


def one(frac: float) -> tuple[float, np.ndarray, dict]:
    from ei_shared import aln_network

    node, crit, v = _point()
    offset, info = aln_network.hold(frac * crit, v, node)
    return frac, offset, info


def held_error(frac: float, offset: np.ndarray) -> float:
    """Largest |E rate - target rate| (Hz) of the noise-free network with this offset."""
    from ei_shared import aln_network as an

    node, crit, v = _point()
    r_star, _ = an.isolated(v, node)
    q = an.params(frac * crit, v, node)
    re, _, dt = an.run(q, an.SETTLE_MS, an._ext(q, offset, 1))
    return float(np.abs(re[:, -int(round(500 / dt)) :].mean(1) - r_star).max())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    default = root / "src/ei_shared/control/aln_v1_holds.csv"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    res = Parallel(n_jobs=8)(delayed(one)(f) for f in [*FRACTIONS, *CHECK])
    grid = {f: (o, i) for f, o, i in res if f in FRACTIONS}
    offsets = np.stack([grid[f][0] for f in FRACTIONS])
    hold_err = np.array([grid[f][1]["hold_err"] for f in FRACTIONS])
    header = "fraction,hold_err_hz," + ",".join(f"offset_{i}" for i in range(offsets.shape[1]))
    table = np.column_stack([FRACTIONS, hold_err, offsets])
    with open(out, "w", newline="") as fh:  # newline="" keeps LF on Windows
        np.savetxt(fh, table, delimiter=",", fmt="%.17g", header=header, comments="", newline="\n")
    print(f"wrote {out.name}: {len(FRACTIONS)} fractions, max hold error {hold_err.max():.4f} Hz")
    for f, o, info in res:
        if f in FRACTIONS:
            continue
        interp = np.array([np.interp(f, FRACTIONS, offsets[:, i]) for i in range(offsets.shape[1])])
        print(
            f"check {f}: max |interp - direct| offset {np.abs(interp - o).max():.2e}, "
            f"held error direct {info['hold_err']:.4f} Hz, "
            f"interpolated {held_error(f, interp):.4f} Hz"
        )
