"""Control working point (prep item S2): criteria now, the calibrated point later.

>>> from ei_shared.control import criteria
>>> criteria.evaluate({"exc_ext": 0.5, "K_gl": 0.6, "sigma_ou": 0.002}, stage="screen")
"""

from . import criteria
from .criteria import CRITERIA_VERSION, THRESHOLDS, evaluate

__all__ = ["CRITERIA_VERSION", "THRESHOLDS", "criteria", "evaluate"]
