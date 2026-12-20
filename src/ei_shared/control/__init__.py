"""Control working point (prep item S2): the criteria and the calibrated point.

>>> from ei_shared.control import criteria, working_point
>>> params, node = working_point.setup()  # control_v0, ready for network.simulate
>>> criteria.evaluate(working_point.candidate(), stage="screen")
"""

from . import criteria, models, working_point
from .criteria import CRITERIA_VERSION, THRESHOLDS, evaluate

__all__ = ["CRITERIA_VERSION", "THRESHOLDS", "criteria", "evaluate", "models", "working_point"]
