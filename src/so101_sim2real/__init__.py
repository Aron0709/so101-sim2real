"""so101_sim2real: a sim-to-real pipeline for the SO-101 robot arm."""

from .robot import JOINT_LIMITS, JOINT_NAMES, Robot
from .servo import NOMINAL, ServoParams

__all__ = ["JOINT_LIMITS", "JOINT_NAMES", "NOMINAL", "Robot", "ServoParams"]
__version__ = "0.1.0"
