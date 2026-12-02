"""Backend-agnostic robot interface.

Control code (scripted policies, teleop, system identification) is written
against :class:`Robot` only, so the exact same code drives the MuJoCo twin
(:class:`~so101_sim2real.sim.SimRobot`) and the physical arm
(:class:`~so101_sim2real.real.RealRobot`).

Conventions
-----------
* Joint order is :data:`JOINT_NAMES` (LeRobot SO-101 naming).
* Angles are radians, 0 = middle of the servo range (tick 2048), using the
  sign conventions of the MuJoCo model.
* ``wait(dt)`` is the only way time advances: the simulator integrates physics
  for ``dt`` seconds, the hardware backend sleeps to hold the control rate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

import numpy as np
from numpy.typing import NDArray

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS = JOINT_NAMES[:5]
N_JOINTS = len(JOINT_NAMES)

# Joint limits (rad), read from the vendored Menagerie so101.xml.
JOINT_LIMITS = np.array(
    [
        [-1.91986, 1.91986],
        [-1.7453293, 1.7453293],
        [-1.69, 1.69],
        [-1.658063, 1.658063],
        [-2.7438473, 2.8412063],
        [-0.174533, 1.7453292],
    ]
)


def clip_to_limits(q: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.clip(np.asarray(q, dtype=np.float64), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


class Robot(ABC):
    """Minimal position-controlled arm interface shared by sim and hardware."""

    joint_names: tuple[str, ...] = JOINT_NAMES

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def read_joint_positions(self) -> NDArray[np.float64]:
        """Measured joint angles (rad), as the servo encoders report them."""

    @abstractmethod
    def write_joint_targets(self, q: NDArray[np.float64]) -> None:
        """Send goal positions (rad). Values are clipped to joint limits."""

    @abstractmethod
    def set_torque_enabled(self, enabled: bool) -> None:
        """Enable/disable servo torque (disabled = back-drivable leader arm)."""

    @abstractmethod
    def wait(self, dt: float) -> None:
        """Advance time by ``dt`` seconds (simulate or sleep)."""

    @property
    @abstractmethod
    def time(self) -> float:
        """Seconds since connect (sim time or wall-clock)."""

    def __enter__(self) -> Robot:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.disconnect()
