"""D1: regime atlas of a single Wilson–Cowan node.

Which combinations of c_excinh, c_inhexc, tau_inh and exc_ext give a responsive
fixed point or an oscillation, and which are silent, saturated or bistable;
plus the spectral features of every valid point at three noise levels.

Typical use::

    from ei_shared import atlas

    dyn, feats = atlas.load()                 # downloads the release once
    atlas.lookup({"c_inhexc": 10, "exc_ext": 1.2}, dyn)   # nearest grid point
    atlas.classify({"c_inhexc": 10.3, "exc_ext": 1.17})   # exact, about 10 ms
    atlas.valid_ranges()["axes"]["tau_inh"]   # prior-range information

Regenerate: ``python -m ei_shared.atlas`` (about 25 min on a 10-core laptop).
"""

from .dataset import criteria, fetch, load, lookup, valid_ranges
from .dynamics import GAIN_MIN, VALID_REGIMES, classify
from .features import node_features
from .grid import PRESETS, Grid
from .report import dominant_frequency
from .stability import fixed_points, summarise

__all__ = [
    "GAIN_MIN",
    "PRESETS",
    "VALID_REGIMES",
    "Grid",
    "classify",
    "criteria",
    "dominant_frequency",
    "fetch",
    "fixed_points",
    "load",
    "lookup",
    "node_features",
    "summarise",
    "valid_ranges",
]
