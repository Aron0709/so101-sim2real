"""Servo-realistic actuator model for the Feetech STS3215.

The MuJoCo model from Menagerie drives each joint with an ideal ``<position>``
actuator. Real hobby servos are less polite. This module replaces those
actuators with a torque-level model of what happens inside the servo:

* **Quantisation** – the magnetic encoder has 4096 ticks/rev (0.088 deg/tick);
  goal positions are integers on the same grid.
* **Latency** – a goal position written over the bus only takes effect after a
  delay (serial transfer + servo firmware loop).
* **Deadband** – the servo firmware ignores position errors smaller than a few
  ticks (the STS "dead zone" registers).
* **PD law with torque limit** – ``u = kp*e - kd*qdot`` saturated at the stall
  torque, minus motor back-EMF ``(stall/no_load_speed)*qdot``. That gives the
  linear DC-motor torque-speed curve; it is only present while the servo is
  powered (torque disabled = freely back-drivable).
* **Gear backlash** – the output shaft can move freely inside a lash band; when
  the commanded torque reverses, no torque is transmitted until the motor side
  has crossed the band (at motor no-load speed).

The model is deliberately simple and *all of its parameters are identifiable*
from step-response logs (see :mod:`so101_sim2real.sysid`). Default values are
plausible for an STS3215 at 12 V but are **not** measured on hardware yet.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.typing import NDArray

TICKS_PER_REV = 4096
RAD_PER_TICK = 2.0 * np.pi / TICKS_PER_REV
TICKS_PER_RAD = 1.0 / RAD_PER_TICK
CENTER_TICK = 2048
MAX_TICK = TICKS_PER_REV - 1


def rad_to_ticks(q: NDArray[np.float64] | float) -> NDArray[np.int64]:
    """Map joint angle (rad, 0 = mid-range) to raw servo ticks in [0, 4095]."""
    ticks = np.rint(np.asarray(q, dtype=np.float64) / RAD_PER_TICK) + CENTER_TICK
    return np.clip(ticks, 0, MAX_TICK).astype(np.int64)


def ticks_to_rad(ticks: NDArray[np.int64] | int) -> NDArray[np.float64]:
    """Inverse of :func:`rad_to_ticks` (exact on the tick grid)."""
    return (np.asarray(ticks, dtype=np.float64) - CENTER_TICK) * RAD_PER_TICK


def quantize(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Round an angle to the encoder grid (what the servo can measure/command)."""
    return ticks_to_rad(rad_to_ticks(q))


@dataclass(frozen=True)
class ServoParams:
    """Parameters of one servo. Units: SI (rad, s, N*m)."""

    kp: float = 30.0
    """Proportional gain [N*m/rad]."""
    kd: float = 0.6
    """Derivative gain [N*m*s/rad]."""
    torque_limit: float = 2.94
    """Stall torque [N*m] (STS3215 datasheet: 30 kg*cm at 12 V)."""
    max_speed: float = 4.9
    """No-load speed [rad/s]. Back-EMF damping is torque_limit / max_speed
    (= 0.6 N*m*s/rad, the joint damping Menagerie uses for the STS3215)."""
    latency: float = 0.010
    """Command-to-actuation delay [s]."""
    deadband_ticks: int = 1
    """Position errors with |e| <= deadband (ticks) produce no P action."""
    backlash: float = np.deg2rad(0.5)
    """Total gear lash [rad] (between motor and the encoder-side output shaft)."""
    horn_play: float = 0.0
    """Total play between the encoder-side shaft and the link [rad]; invisible to the encoder."""

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    def with_(self, **kwargs: float) -> ServoParams:
        return replace(self, **kwargs)  # type: ignore[arg-type]


NOMINAL = ServoParams()
GRIPPER_NOMINAL = ServoParams(torque_limit=0.5 * 2.94)
"""LeRobot's SO-101 follower config caps the gripper's Max_Torque_Limit at 50 %
so the servo does not overheat while squeezing an object; we mirror that."""
NOMINAL_PER_JOINT: tuple[ServoParams, ...] = (NOMINAL,) * 5 + (GRIPPER_NOMINAL,)


class ServoBank:
    """Vectorised servo model for ``n`` joints, stepped at the physics rate."""

    def __init__(self, params: ServoParams | Sequence[ServoParams], n: int, dt: float):
        plist = [params] * n if isinstance(params, ServoParams) else list(params)
        if len(plist) != n:
            raise ValueError(f"expected {n} ServoParams, got {len(plist)}")
        self.params = plist
        self.n = n
        self.dt = dt
        self.kp = np.array([p.kp for p in plist])
        self.kd = np.array([p.kd for p in plist])
        self.tau_max = np.array([p.torque_limit for p in plist])
        self.v_max = np.array([p.max_speed for p in plist])
        self.deadband = np.array([p.deadband_ticks for p in plist], dtype=np.int64)
        self.half_lash = np.array([(p.backlash + p.horn_play) / 2.0 for p in plist])
        # Both lash elements are in series, so they are modelled as one band;
        # the share that sits after the encoder is unobserved.
        total = np.array([p.backlash + p.horn_play for p in plist])
        self.unobserved = np.divide(np.array([p.horn_play for p in plist]), total,
                                    out=np.zeros(n), where=total > 0)
        # Latency is realised as an integer number of physics steps per joint.
        self.delay_steps = np.array([int(round(p.latency / dt)) for p in plist], dtype=np.int64)
        # Precomputed per-step constants.
        self.kp_tick = self.kp * RAD_PER_TICK
        self.b_emf = self.tau_max / self.v_max
        self.lash_step = self.v_max * dt
        self.torque_enabled = True
        self.reset(np.zeros(n))

    def reset(self, q: NDArray[np.float64]) -> None:
        q = np.asarray(q, dtype=np.float64)
        self.goal_ticks = rad_to_ticks(q).astype(np.float64)
        self._pending: deque[tuple[int, NDArray[np.int64]]] = deque()
        self._step = 0
        # Motor-side angle relative to the output shaft, inside the lash band.
        self.lash = np.zeros(self.n)

    def command(self, q_goal: NDArray[np.float64]) -> None:
        """Queue a goal position (rad). Quantised now, applied after the latency."""
        ticks = rad_to_ticks(q_goal)
        self._pending.append((self._step, ticks))

    def _apply_pending(self) -> None:
        # Each joint has its own delay, so apply per joint.
        keep: deque[tuple[int, NDArray[np.int64]]] = deque()
        for t_cmd, ticks in self._pending:
            due = self._step - t_cmd >= self.delay_steps
            self.goal_ticks = np.where(due, ticks, self.goal_ticks).astype(np.float64)
            if not np.all(due):
                keep.append((t_cmd, ticks))
        self._pending = keep

    def encoder_angle(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """Output-shaft angle seen by the encoder for link angle ``q`` (unquantised)."""
        return q + self.unobserved * self.lash

    def torque(self, q: NDArray[np.float64], qd: NDArray[np.float64]) -> NDArray[np.float64]:
        """Advance one physics step and return the torque applied to each joint."""
        if self._pending:
            self._apply_pending()
        self._step += 1
        if not self.torque_enabled:
            self.lash[:] = 0.0
            return np.zeros(self.n)
        # Encoder reading, in ticks (same grid as the goal). It sits on the
        # output shaft, i.e. offset from the link by the horn-play share of the lash.
        enc = np.rint(self.encoder_angle(q) * TICKS_PER_RAD) + CENTER_TICK
        err_ticks = self.goal_ticks - enc
        err_ticks[np.abs(err_ticks) <= self.deadband] = 0.0
        u = self.kp_tick * err_ticks - self.kd * qd
        # Saturate the "voltage" command at stall torque, then subtract back-EMF:
        # tau = clip(u) - (stall/no_load)*qd  -> linear torque-speed curve.
        u = np.minimum(np.maximum(u, -self.tau_max), self.tau_max) - self.b_emf * qd
        # Backlash: torque is only transmitted when the motor side is pressed
        # against the lash boundary in the direction of u. Otherwise the motor
        # traverses the gap at no-load speed and nothing reaches the link.
        direction = np.sign(u)
        target = direction * self.half_lash
        gap = target - self.lash
        engaged = (direction == 0) | (np.abs(gap) < 1e-12)
        if engaged.all():
            self.lash = np.where(direction == 0, self.lash, target)
            return u
        moved = self.lash + np.minimum(np.maximum(gap, -self.lash_step), self.lash_step)
        self.lash = np.where(engaged, np.where(direction == 0, self.lash, target), moved)
        return np.where(engaged, u, 0.0)
