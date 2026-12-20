"""Reference simulation (prep item S2): virtual subjects from YAML, simulated with ``control_v0``.

>>> from ei_shared import sim
>>> s = sim.load_subject("subject.yaml")       # schema virtual-subject-v0
>>> r = sim.simulate_subject(s)                # features, ground truth, record (+ raw signals)
>>> sim.run_cohort("cohort.yaml", "results/cohort", n_jobs=3)

Command line: ``python -m ei_shared.sim <subject-or-cohort.yaml> --out <folder> [--jobs N]``.
See docs/s2_reference.md.
"""

from .cohort import expand, run_cohort
from .regions import NETWORKS, regions, resolve_nodes
from .schema import SCHEMA_VERSION, Subject, load_subject
from .subject import SIM_VERSION, SubjectResult, bold_rest, build, simulate_subject

__all__ = [
    "NETWORKS",
    "SCHEMA_VERSION",
    "SIM_VERSION",
    "bold_rest",
    "Subject",
    "SubjectResult",
    "build",
    "expand",
    "load_subject",
    "regions",
    "resolve_nodes",
    "run_cohort",
    "simulate_subject",
]
