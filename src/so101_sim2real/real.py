"""Hardware backend: SO-101 with Feetech STS3215 servos on one serial bus.

STATUS: implemented against the documented Feetech protocol and tested only
against :class:`~so101_sim2real.mock_serial.MockServoBus`. It has NOT been
run on a physical arm yet. Joint directions/offsets in particular must be
verified with ``scripts/calibrate_real.py`` before enabling torque.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .feetech import STS3215, FeetechBus, Transport
from .robot import JOINT_NAMES, N_JOINTS, Robot, clip_to_limits
from .servo import RAD_PER_TICK

DEFAULT_IDS = (1, 2, 3, 4, 5, 6)  # LeRobot SO-101 convention: base=1 ... gripper=6


@dataclass
class Calibration:
    """Maps raw ticks to model radians: ``q = direction * (ticks - zero_tick) * RAD_PER_TICK``.

    ``zero_tick`` is the raw reading when the physical joint is at the MuJoCo
    model's 0 rad. ``direction`` flips joints whose servo counts the other way.
    """

    zero_tick: list[int] = field(default_factory=lambda: [2048] * N_JOINTS)
    direction: list[int] = field(default_factory=lambda: [1] * N_JOINTS)

    def to_rad(self, ticks: NDArray[np.int64]) -> NDArray[np.float64]:
        return np.asarray(self.direction) * (np.asarray(ticks) - np.asarray(self.zero_tick)) * RAD_PER_TICK

    def to_ticks(self, q: NDArray[np.float64]) -> NDArray[np.int64]:
        raw = np.rint(np.asarray(q) / RAD_PER_TICK * np.asarray(self.direction)) + np.asarray(self.zero_tick)
        return np.clip(raw, 0, 4095).astype(np.int64)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls(**json.loads(path.read_text()))


def open_serial(port: str, baudrate: int = 1_000_000, timeout: float = 0.02) -> Transport:
    try:
        import serial  # type: ignore[import-untyped]
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise ImportError("RealRobot needs pyserial: pip install 'so101-sim2real[hardware]'") from e
    return serial.Serial(port, baudrate=baudrate, timeout=timeout)  # type: ignore[no-any-return]


class RealRobot(Robot):
    def __init__(
        self,
        port: str | Transport,
        calibration: Calibration | None = None,
        ids: tuple[int, ...] = DEFAULT_IDS,
        p_coefficient: int = 16,
        gripper_torque_limit: int = 500,
    ) -> None:
        self._port_arg = port
        self.calibration = calibration or Calibration()
        self.ids = ids
        self.p_coefficient = p_coefficient
        self.gripper_torque_limit = gripper_torque_limit
        self.bus: FeetechBus | None = None
        self._t0 = 0.0
        self._next_tick = 0.0

    def _bus(self) -> FeetechBus:
        if self.bus is None:
            raise RuntimeError("RealRobot is not connected")
        return self.bus

    def connect(self) -> None:
        transport = open_serial(self._port_arg) if isinstance(self._port_arg, str) else self._port_arg
        self.bus = FeetechBus(transport)
        missing = [i for i in self.ids if not self.bus.ping(i)]
        if missing:
            raise RuntimeError(f"servos {missing} did not answer ping - check wiring/IDs/power")
        # Same servo settings LeRobot uses for the SO-101 follower.
        for i in self.ids:
            self.bus.write(i, STS3215.P_COEFFICIENT, self.p_coefficient)
            self.bus.write(i, STS3215.D_COEFFICIENT, 32)
            self.bus.write(i, STS3215.I_COEFFICIENT, 0)
        self.bus.write(self.ids[-1], STS3215.TORQUE_LIMIT, self.gripper_torque_limit)
        self._t0 = time.monotonic()
        self._next_tick = self._t0

    def disconnect(self) -> None:
        if self.bus is not None:
            self.set_torque_enabled(False)
            self.bus.close()
            self.bus = None

    def read_raw(self) -> NDArray[np.int64]:
        vals = self._bus().sync_read(STS3215.PRESENT_POSITION, self.ids)
        return np.array([vals[i] for i in self.ids], dtype=np.int64)

    def read_joint_positions(self) -> NDArray[np.float64]:
        return self.calibration.to_rad(self.read_raw())

    def write_joint_targets(self, q: NDArray[np.float64]) -> None:
        ticks = self.calibration.to_ticks(clip_to_limits(q))
        self._bus().sync_write(STS3215.GOAL_POSITION, dict(zip(self.ids, (int(t) for t in ticks), strict=False)))

    def set_torque_enabled(self, enabled: bool) -> None:
        self._bus().sync_write(STS3215.TORQUE_ENABLE, {i: int(enabled) for i in self.ids})

    def wait(self, dt: float) -> None:
        """Hold a fixed control rate (sleep until the next deadline)."""
        self._next_tick = max(self._next_tick + dt, time.monotonic() - dt)
        delay = self._next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    @property
    def time(self) -> float:
        return time.monotonic() - self._t0


assert len(JOINT_NAMES) == len(DEFAULT_IDS)
