"""Leader-follower teleoperation (as in LeRobot SO-101 setups).

The leader arm has torque disabled and is moved by hand; its encoder readings
are streamed as goal positions to the follower. Both are plain
:class:`~so101_sim2real.robot.Robot` objects, so a real leader can drive the
simulated twin (useful before the follower is built) or the real follower.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .robot import Robot


def teleop(
    leader: Robot,
    follower: Robot,
    duration: float,
    hz: float = 50.0,
    on_step: Callable[[NDArray[np.float64], NDArray[np.float64]], None] | None = None,
    max_step: float = 0.2,
) -> int:
    """Mirror ``leader`` onto ``follower`` for ``duration`` seconds. Returns #steps.

    ``max_step`` (rad per tick) rate-limits the follower so a glitchy read
    cannot make it jump.
    """
    leader.set_torque_enabled(False)
    follower.set_torque_enabled(True)
    q_cmd = follower.read_joint_positions()
    n = int(round(duration * hz))
    for _ in range(n):
        q_lead = leader.read_joint_positions()
        q_cmd = q_cmd + np.clip(q_lead - q_cmd, -max_step, max_step)
        follower.write_joint_targets(q_cmd)
        if on_step is not None:
            on_step(q_lead, follower.read_joint_positions())
        follower.wait(1.0 / hz)
    return n
