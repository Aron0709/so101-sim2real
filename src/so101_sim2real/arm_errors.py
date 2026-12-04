"""Per-arm calibration error and unobserved play: the "real" arms of the edge-case study.

Two assembly errors that a factory-fresh SO-101 has and the twin does not:

* **Joint zero offsets.** The servo horn sits on a 25-tooth spline and the
  calibration pose is set by eye, so each joint's encoder zero is off by a
  degree or three, differently on every arm. The encoder still agrees with the
  command, so nothing in the joint-space loop notices. Only the end effector is
  in the wrong place.
* **Horn / link play.** Lash between the encoder-side shaft and the link
  (spline, horn screws, printed-part fit). The encoder cannot see it, so the
  link rests on one side of the gap or the other depending on gravity load and
  on the direction of the last move. Implemented in :class:`ServoBank` as
  ``ServoParams.horn_play``.

:class:`MiscalibratedRobot` wraps a :class:`SimRobot` so the control code sees
exactly what it would see on such an arm: readings and commands in the arm's
own (wrong) joint frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from .robot import N_JOINTS, Robot
from .servo import ServoParams
from .sim import SimRobot

N_ARM = 5
"""Arm joints that carry offsets/play (the gripper is excluded)."""


@dataclass(frozen=True)
class ArmErrors:
    offsets: NDArray[np.float64]
    """Per-joint zero offset [rad], (6,), gripper entry 0. Link = reported + offset."""
    horn_play: NDArray[np.float64]
    """Per-joint total unobserved play [rad], (6,), gripper entry 0."""

    @staticmethod
    def none() -> ArmErrors:
        return ArmErrors(np.zeros(N_JOINTS), np.zeros(N_JOINTS))

    def apply_to(self, servos: list[ServoParams]) -> list[ServoParams]:
        return [replace(p, horn_play=float(h)) for p, h in zip(servos, self.horn_play, strict=True)]


def sample_arm_errors(
    rng: np.random.Generator,
    offset_deg: tuple[float, float] = (1.0, 3.0),
    play_deg: tuple[float, float] = (1.0, 3.0),
) -> ArmErrors:
    """Offsets with |offset| ~ U(offset_deg) and random sign; play ~ U(play_deg)."""
    off = np.zeros(N_JOINTS)
    play = np.zeros(N_JOINTS)
    off[:N_ARM] = np.deg2rad(rng.uniform(*offset_deg, N_ARM)) * rng.choice([-1.0, 1.0], N_ARM)
    play[:N_ARM] = np.deg2rad(rng.uniform(*play_deg, N_ARM))
    return ArmErrors(off, play)


class MiscalibratedRobot(Robot):
    """A :class:`SimRobot` seen through a wrong joint calibration.

    ``read`` returns encoder angles minus the hidden offset and ``write`` adds it
    back, exactly like a servo whose horn was mounted a few degrees off.
    """

    def __init__(self, sim: SimRobot, errors: ArmErrors) -> None:
        self.sim = sim
        self.errors = errors

    def connect(self) -> None:
        self.sim.connect()

    def disconnect(self) -> None:
        self.sim.disconnect()

    def read_joint_positions(self) -> NDArray[np.float64]:
        return self.sim.read_joint_positions() - self.errors.offsets

    def write_joint_targets(self, q: NDArray[np.float64]) -> None:
        self.sim.write_joint_targets(np.asarray(q, dtype=np.float64) + self.errors.offsets)

    def set_torque_enabled(self, enabled: bool) -> None:
        self.sim.set_torque_enabled(enabled)

    def wait(self, dt: float) -> None:
        self.sim.wait(dt)

    @property
    def time(self) -> float:
        return self.sim.time


class DirectionTracker:
    """Sign of the last commanded motion of each joint (+1/-1, 0 = unknown).

    Uses hysteresis: the sign flips only once the command has moved back by more
    than ``eps`` from its last extreme, so slow drifts and IK jitter that stay
    inside the servo deadband do not toggle it.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = eps
        self.anchor: NDArray[np.float64] | None = None
        self.sign = np.zeros(N_JOINTS)

    def update(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        q = np.asarray(q, dtype=np.float64)
        if self.anchor is None:
            self.anchor = q.copy()
            return self.sign.copy()
        d = q - self.anchor
        flip_up = (self.sign <= 0) & (d > self.eps)
        flip_down = (self.sign >= 0) & (d < -self.eps)
        self.sign = np.where(flip_up, 1.0, np.where(flip_down, -1.0, self.sign))
        # Anchor follows the extreme in the current direction.
        extend = ((self.sign > 0) & (d > 0)) | ((self.sign < 0) & (d < 0)) | flip_up | flip_down
        self.anchor = np.where(extend, q, self.anchor)
        return self.sign.copy()

    def reset(self, q: NDArray[np.float64] | None = None) -> None:
        self.anchor = None if q is None else np.asarray(q, dtype=np.float64).copy()
        self.sign = np.zeros(N_JOINTS)
