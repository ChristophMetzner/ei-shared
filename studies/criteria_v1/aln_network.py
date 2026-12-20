"""ALN whole-brain network with the chosen node (2026-12-18): collective alpha mode vs coupling.

The code now lives in ei_shared.aln_network; this module re-exports it for the studies.

Node: "2 Hz s3" of docs/aln_assessment.md (robust search, rate_E floor 2 Hz): rate_E 2.0 Hz,
rate_I 3.1 Hz, slowest oscillatory mode 9.56 Hz damped 8.8 /s; stays a fixed point under all
one-at-a-time +-10 % parameter changes. Network: neurolib's ALN on its 80-region 'hcp' connectome
(Cmat, fibre lengths), coupling c_gl * Ke_gl * sum_j C_ij r_E,j(t - L_ij / v) into E (driven).
Integrated with ei_shared.aln (neurolib's scheme with region-level parameters: any NODE entry
may be a length-80 array; bit-identical to neurolib for identical regions).

The network's least damped mode is measured like the single node's (aln_node.py), without a
Jacobian: two noise-free runs from the same settled start, one with a 1 ms pulse to E along a
random spatial pattern; the RMS (over regions) of their difference, in 100 ms windows, decays at
the leading mode's rate once faster modes have died out.
"""

from __future__ import annotations

from ei_shared.aln_network import (  # noqa: F401 - moved into the package (2026-12-19)
    FIT_FROM_MS,
    KICK_AMP,
    NODE,
    RESP_MS,
    SETTLE_MS,
    WIN_MS,
    _base_params,
    _ext,
    hold,
    isolated,
    params,
    response,
    run,
    threshold,
)
