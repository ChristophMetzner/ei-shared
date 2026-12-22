"""Thresholds and ALN hold tables of the control points on neurolib's individual HCP connectomes.

S2 can run a subject on one of the 7 individual connectomes that ship with neurolib's 'hcp'
dataset (public; ``ei_shared.connectomes``, scaled to the average's mean weight and length;
individual i is the i-th by HCP subject ID).
Each subject's coupling is a fraction of the noise-free threshold on its own connectome, which
moves by several percent between connectomes (ALN more than SL). This computes, per connectome:
- sl_v1's k_crit (``models.sl_threshold``, relative tolerance 0.002, as for sl_v1);
- aln_v1's held threshold c_gl (``models.aln_threshold``, tolerance 0.0005);
- aln_v1's hold table at fractions 0.85-1.00 of that threshold (as studies/control_models/
  aln_holds.py does for the average connectome).

Checks printed: the same functions on the average connectome against the points' own values,
and per connectome the interpolated hold at fraction 0.935 against a direct hold.

usage: python studies/control_models/connectome_pool.py [<out_dir>]
       (default: src/ei_shared/control; model-side data only)
"""

import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

FRACTIONS = np.round(np.arange(0.85, 1.0001, 0.01), 2)
CHECK = 0.935
POOL = (None, *range(7))  # None: the average connectome (check only)


def thresholds(individual):
    from ei_shared import connectomes
    from ei_shared.control import models

    conn = connectomes.get(individual)
    t = time.time()
    k = models.sl_threshold("sl_v1", conn)
    c = models.aln_threshold("aln_v1", conn)
    return individual, k, c, time.time() - t


def one_hold(individual, crit, frac):
    from ei_shared import aln_network, connectomes
    from ei_shared.control import models

    v = float(models.load("aln_v1")["network"]["signalV"])
    offset, info = aln_network.hold(
        frac * crit, v, models.aln_node("aln_v1"), conn=connectomes.get(individual)
    )
    return individual, frac, offset, info


def held_error(individual, crit, frac, offset) -> float:
    """Largest |E rate - target rate| (Hz) of the noise-free network with this offset."""
    from ei_shared import aln_network as an
    from ei_shared import connectomes
    from ei_shared.control import models

    v, node = float(models.load("aln_v1")["network"]["signalV"]), models.aln_node("aln_v1")
    r_star, _ = an.isolated(v, node)
    q = an.params(frac * crit, v, node, connectomes.get(individual))
    re, _, dt = an.run(q, an.SETTLE_MS, an._ext(q, offset, 1))
    return float(np.abs(re[:, -int(round(500 / dt)) :].mean(1) - r_star).max())


if __name__ == "__main__":
    from ei_shared import connectomes
    from ei_shared.control import models

    root = Path(__file__).resolve().parents[2]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "src/ei_shared/control"
    res = Parallel(n_jobs=8)(delayed(thresholds)(i) for i in POOL)
    thr = {i: (k, c) for i, k, c, _ in res}
    k0, c0 = (
        float(models.load(n)["network"][key])
        for n, key in (("sl_v1", "k_crit"), ("aln_v1", "c_gl_crit"))
    )
    print(f"average connectome: sl k_crit {thr[None][0]:.5f} (point {k0:.5f}), "
          f"aln c_gl_crit {thr[None][1]:.5f} (point {c0:.5f})")  # fmt: skip
    for i, k, c, dt in res:
        if i is not None:
            print(
                f"{connectomes.label(i)}: sl {k / k0:.3f}, aln {c / c0:.3f} x the point's "
                f"({dt:.0f} s)"
            )

    rows = ["connectome,sl_v1_k_crit,aln_v1_c_gl_crit"]
    rows += [f"{connectomes.label(i)},{thr[i][0]!r},{thr[i][1]!r}" for i in POOL if i is not None]
    (out / models.POOL_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    jobs = [(i, f) for i in POOL if i is not None for f in (*FRACTIONS, CHECK)]
    holds = Parallel(n_jobs=8)(delayed(one_hold)(i, thr[i][1], f) for i, f in jobs)
    for i in POOL:
        if i is None:
            continue
        grid = {f: (o, info) for j, f, o, info in holds if j == i and f in FRACTIONS}
        offsets = np.stack([grid[f][0] for f in FRACTIONS])
        err = np.array([grid[f][1]["hold_err"] for f in FRACTIONS])
        header = "fraction,hold_err_hz," + ",".join(f"offset_{n}" for n in range(offsets.shape[1]))
        with open(out / f"aln_v1_holds_{connectomes.label(i)}.csv", "w", newline="") as fh:
            np.savetxt(
                fh,
                np.column_stack([FRACTIONS, err, offsets]),
                delimiter=",",
                fmt="%.17g",
                header=header,
                comments="",
                newline="\n",
            )  # fmt: skip (newline="" keeps LF on Windows)
        direct = next(o for j, f, o, _ in holds if j == i and f == CHECK)
        interp = np.array(
            [np.interp(CHECK, FRACTIONS, offsets[:, n]) for n in range(offsets.shape[1])]
        )
        print(
            f"{connectomes.label(i)}: max hold error {err.max():.4f} Hz; at {CHECK} "
            f"|interp - direct| {np.abs(interp - direct).max():.2e}, held error "
            f"{held_error(i, thr[i][1], CHECK, interp):.4f} Hz"
        )
