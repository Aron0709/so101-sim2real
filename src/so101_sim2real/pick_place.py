"""Scripted cube-to-bowl pick-and-place written against the generic Robot API.

The policy only uses ``read_joint_positions`` / ``write_joint_targets`` /
``wait``, so it runs unchanged on :class:`SimRobot` or :class:`RealRobot`.
Object poses come from the caller (in sim: ground truth; on hardware: a
camera or a fixed fixture – see README).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .kinematics import Kinematics
from .robot import Robot

DOWN = np.array([0.0, 0.0, -1.0])
PAN_AXIS_XY = np.array([0.0388353, 0.0])
"""Location of the shoulder_pan axis in the base frame (from so101.xml)."""


@dataclass
class PickPlaceConfig:
    control_hz: float = 50.0
    hover_height: float = 0.06
    """Tool-tip height above the object for the approach/retreat waypoints [m]."""
    grasp_height: float = 0.010
    """Tool-tip height during the grasp [m] (cube centre is at 0.0125)."""
    place_height: float = 0.06
    gripper_open: float = 0.9
    gripper_closed: float = -0.15
    """Commanded closed position; deliberately past contact so the servo squeezes."""
    move_time: float = 1.0
    """Duration of each free-space segment [s]."""
    descend_time: float = 0.8
    via_clearance: float = 0.04
    """Extra height of the via-points used for free-space moves [m]."""
    grip_time: float = 0.6
    settle_time: float = 0.8
    closed_loop: bool = True
    """Re-target each waypoint using measured joint error (sag compensation)."""
    correction_iters: int = 2
    max_correction: float = 0.06
    """Largest per-joint pre-compensation [rad] the closed-loop step may add."""


@dataclass
class EpisodeResult:
    success: bool
    cube_final: NDArray[np.float64]
    dist_to_bowl: float
    lifted: bool
    ik_ok: bool
    info: dict[str, float] = field(default_factory=dict)


def min_jerk(s: NDArray[np.float64] | float) -> NDArray[np.float64]:
    s = np.clip(s, 0.0, 1.0)
    return np.asarray(10 * s**3 - 15 * s**4 + 6 * s**5)


class ScriptedPickPlace:
    def __init__(
        self,
        robot: Robot,
        kin: Kinematics,
        cfg: PickPlaceConfig | None = None,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self.robot = robot
        self.kin = kin
        self.cfg = cfg or PickPlaceConfig()
        self.on_tick = on_tick
        self.q_cmd = robot.read_joint_positions()
        self.ik_ok = True
        self.before_grasp: Callable[[], None] | None = None

    # ----------------------------------------------------------- primitives
    def _tick(self) -> None:
        self.robot.wait(1.0 / self.cfg.control_hz)
        if self.on_tick is not None:
            self.on_tick()

    def move_joints(self, q_goal: NDArray[np.float64], duration: float) -> None:
        q_start = self.q_cmd.copy()
        n = max(1, int(round(duration * self.cfg.control_hz)))
        for i in range(1, n + 1):
            q = q_start + (q_goal - q_start) * min_jerk(i / n)
            self.robot.write_joint_targets(q)
            self.q_cmd = q
            self._tick()

    def hold(self, duration: float) -> None:
        for _ in range(max(1, int(round(duration * self.cfg.control_hz)))):
            self.robot.write_joint_targets(self.q_cmd)
            self._tick()

    def solve(self, pos: NDArray[np.float64], roll: float, gripper: float, strict: bool = True) -> NDArray[np.float64]:
        res = self.kin.ik_multi_start(pos, DOWN, q0=self.q_cmd, wrist_roll=roll, gripper=gripper)
        if strict:
            self.ik_ok &= res.success
        return res.q

    def _correct(self, q_goal: NDArray[np.float64]) -> None:
        """Pre-compensate steady-state servo error (gravity sag).

        Position servos are P(D)-only, so a joint carrying load settles short of
        its goal. Measure the error with the encoders and shift the command,
        exactly as one would on the real arm.
        """
        if not self.cfg.closed_loop:
            return
        for _ in range(self.cfg.correction_iters):
            self.hold(0.15)
            err = q_goal[:4] - self.robot.read_joint_positions()[:4]
            q_corr = self.q_cmd.copy()
            # Bound the total offset: sag is a few degrees at most, a larger
            # error means we are blocked by something and must not push harder.
            offset = np.clip(q_corr[:4] + err - q_goal[:4], -self.cfg.max_correction, self.cfg.max_correction)
            q_corr[:4] = q_goal[:4] + offset
            self.move_joints(q_corr, 0.15)

    def move_to(self, pos: NDArray[np.float64], roll: float, gripper: float, duration: float,
                strict: bool = True) -> None:
        """Joint-space move (min-jerk) to an IK solution. Used for free-space transfers."""
        q_goal = self.solve(pos, roll, gripper, strict)
        self.move_joints(q_goal, duration)
        if strict:
            self._correct(q_goal)

    def move_linear(self, pos: NDArray[np.float64], roll: float, gripper: float, duration: float) -> None:
        """Straight-line Cartesian move of the tool tip (IK solved every control tick)."""
        start, _ = self.kin.fk(self.q_cmd)
        n = max(1, int(round(duration * self.cfg.control_hz)))
        q = self.q_cmd.copy()
        q[4], q[5] = roll, gripper
        q_roll_start, q_grip_start = self.q_cmd[4], self.q_cmd[5]
        for i in range(1, n + 1):
            s = float(min_jerk(i / n))
            p = start + (pos - start) * s
            res = self.kin.ik(p, DOWN, q0=q, wrist_roll=q_roll_start + (roll - q_roll_start) * s,
                              gripper=q_grip_start + (gripper - q_grip_start) * s, max_iter=30)
            q = res.q
            self.robot.write_joint_targets(q)
            self.q_cmd = q
            self._tick()
        final = self.kin.ik(pos, DOWN, q0=q, wrist_roll=roll, gripper=gripper)
        self.ik_ok &= final.success
        self._correct(final.q)

    def set_gripper(self, value: float, duration: float) -> None:
        q = self.q_cmd.copy()
        q[5] = value
        self.move_joints(q, duration)

    def refine_hover(self, above: NDArray[np.float64], roll: float) -> NDArray[np.float64]:
        """Return the hover point to descend from. Open-loop policy: unchanged."""
        return above

    # -------------------------------------------------------------- episode
    def run(self, cube_pos: NDArray[np.float64], cube_yaw: float, bowl_pos: NDArray[np.float64]) -> None:
        c = self.cfg
        roll = grasp_roll(cube_pos, cube_yaw)
        above = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + c.hover_height])
        grasp = np.array([cube_pos[0], cube_pos[1], c.grasp_height])
        over_bowl = np.array([bowl_pos[0], bowl_pos[1], c.place_height])
        via = np.array([0.0, 0.0, c.via_clearance])

        # Open while still far from the cube: an opening jaw sweeping past a
        # cube knocks it away (the main failure mode of the first version).
        self.set_gripper(c.gripper_open, 0.4)
        self.move_to(above + via, roll, c.gripper_open, c.move_time, strict=False)
        self.move_linear(above, roll, c.gripper_open, 0.4)
        # Hook for closed-loop refinement of the hover point (e.g. visual servoing).
        hover = self.refine_hover(above, roll)
        grasp = grasp + (hover - above)
        grasp[2] = max(grasp[2], 0.0)
        self.move_linear(grasp, roll, c.gripper_open, c.descend_time)
        if self.before_grasp is not None:
            self.before_grasp()
        self.set_gripper(c.gripper_closed, c.grip_time)
        self.hold(0.2)
        self.move_linear(hover, roll, c.gripper_closed, c.descend_time)
        self.move_to(over_bowl + via, 0.0, c.gripper_closed, c.move_time, strict=False)
        self.move_linear(over_bowl, 0.0, c.gripper_closed, 0.4)
        self.set_gripper(c.gripper_open, c.grip_time)
        self.move_linear(over_bowl + [0, 0, 0.03], 0.0, c.gripper_open, c.descend_time)
        self.hold(c.settle_time)


def grasp_roll(cube_pos: NDArray[np.float64], cube_yaw: float) -> float:
    """Wrist roll that aligns the jaws with a cube face.

    With a top-down approach the jaw axis yaw is ``pan + roll`` (up to sign),
    so pick the roll that makes the jaws parallel to the cube's faces, using
    the 90-degree symmetry of the cube to keep |roll| small.
    """
    rel_xy = np.asarray(cube_pos[:2]) - PAN_AXIS_XY
    radial = np.arctan2(rel_xy[1], rel_xy[0])
    rel = (cube_yaw - radial + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(rel)
