"""Reference simulation (prep item S2): virtual subjects from YAML.

Subjects run on ``aln_v1`` (default of ``virtual-subject-v1``, the E/I control model),
``sl_v1`` (the Stuart-Landau reference fit) or ``control_v0`` (Wilson-Cowan; the only working
point of ``virtual-subject-v0`` files).

>>> from ei_shared import sim
>>> s = sim.load_subject("subject.yaml")       # schema virtual-subject-v1 (or -v0)
>>> r = sim.simulate_subject(s)                # features, ground truth, record (+ raw signals)
>>> sim.run_cohort("cohort.yaml", "results/cohort", n_jobs=3)

Command line: ``python -m ei_shared.sim <subject-or-cohort.yaml> --out <folder> [--jobs N]``.
See docs/s2_reference.md.
"""

from .cohort import expand, run_cohort
from .controls import build_model
from .regions import NETWORKS, regions, resolve_nodes
from .schema import SCHEMA_V0, SCHEMA_VERSION, WORKING_POINTS, Subject, load_subject
from .subject import SIM_VERSION, SubjectResult, bold_rest, build, simulate_subject

__all__ = [
    "NETWORKS",
    "SCHEMA_V0",
    "SCHEMA_VERSION",
    "SIM_VERSION",
    "WORKING_POINTS",
    "bold_rest",
    "Subject",
    "SubjectResult",
    "build",
    "build_model",
    "expand",
    "load_subject",
    "regions",
    "resolve_nodes",
    "run_cohort",
    "simulate_subject",
]
