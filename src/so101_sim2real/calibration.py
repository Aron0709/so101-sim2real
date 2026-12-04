"""Cheap per-arm calibration: joint offsets and unobserved play from a fixed camera.

Routine (what one would do on the bench in about a minute):

1. Fix a camera next to the arm and stick an AprilTag-like marker on the
   gripper. The detector gives the 3D position of two marker points on the
   gripper body (the tool tip and a point next to the wrist camera, which is off
   the roll axis so wrist-roll offsets are observable).
2. Drive the arm to ``K`` known joint poses. Approach each pose twice, once
   from below and once from above in joint space (a small pre-load move), and
   record the encoder reading and the marker positions after settling.
3. Least squares over the forward kinematics:
   ``link = reported + offset - s * half_play`` where ``s`` is the approach
   direction. Joints that gravity keeps pressed on one side show no direction
   dependence, so their play is absorbed into the offset.

The camera is *not rendered* here: tag detection is modelled as a 3D point
measurement with anisotropic noise (0.5 mm across the view ray, 2 mm along it),
roughly what a 640x480 camera at 0.7 m gives for a 3 cm tag.

:class:`CalibratedRobot` then applies the fitted offsets plus a backlash-inverse
feed-forward (shift the command by the estimated half-play in the direction of
motion), without touching the control code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from .arm_errors import N_ARM, DirectionTracker
from .kinematics import TOOL_SITE, Kinematics
from .pick_place import min_jerk
from .robot import N_JOINTS, Robot
from .sim import SimRobot

CALIB_GRIPPER = 0.3
PRELOAD = np.deg2rad(4.0)


# --------------------------------------------------------------------- markers
class MarkerGeometry:
    """Two marker points rigidly attached to the gripper body."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.body = model.body("gripper").id
        site = model.site(TOOL_SITE)
        cam = model.camera("wrist_cam")
        mount = model.body("camera_mount")
        if int(site.bodyid[0]) != self.body or int(mount.parentid[0]) != self.body:
            raise ValueError("unexpected SO-101 tree: marker points must sit on the gripper body")
        self.local = np.array([site.pos, mount.pos + cam.pos], dtype=np.float64)

    def points(self, data: mujoco.MjData) -> NDArray[np.float64]:
        """World positions (2, 3) of the marker points in ``data`` (kinematics must be current)."""
        pos = data.xpos[self.body]
        rot = data.xmat[self.body].reshape(3, 3)
        return np.asarray(pos + self.local @ rot.T, dtype=np.float64)


@dataclass
class MarkerCamera:
    """Fixed external camera measuring marker points with ray-aligned noise."""

    pos: NDArray[np.float64]
    sigma_lateral: float = 0.5e-3
    sigma_depth: float = 2.0e-3

    def ray(self, p: NDArray[np.float64]) -> NDArray[np.float64]:
        d = p - self.pos
        return np.asarray(d / np.linalg.norm(d, axis=-1, keepdims=True), dtype=np.float64)

    def measure(self, points: NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.float64]:
        n = rng.normal(0.0, self.sigma_lateral, points.shape)
        r = self.ray(points)
        along = (n * r).sum(-1, keepdims=True)
        n = n - along * r + r * rng.normal(0.0, self.sigma_depth, points.shape[:-1] + (1,))
        return np.asarray(points + n, dtype=np.float64)

    def whiten(self, points: NDArray[np.float64], resid: NDArray[np.float64]) -> NDArray[np.float64]:
        """Residuals scaled to unit noise (lateral and depth components separately)."""
        r = self.ray(points)
        along = (resid * r).sum(-1, keepdims=True)
        lat = resid - along * r
        return np.concatenate([(lat / self.sigma_lateral).ravel(), (along / self.sigma_depth).ravel()])


DEFAULT_CAMERA_POS = np.array([0.55, -0.45, 0.45])


# ----------------------------------------------------------------------- poses
_POSE_CACHE: dict[int, NDArray[np.float64]] = {}


def calibration_poses(kin: Kinematics, k: int = 12) -> NDArray[np.float64]:
    """``k`` fixed, well-spread joint poses (deterministic) for calibration.

    Tool positions span the workspace at two heights, with downward and tilted
    approach directions and varied wrist roll, so that pitch-joint offsets are
    separable and wrist roll is observable.
    """
    if k in _POSE_CACHE:
        return _POSE_CACHE[k].copy()
    rng = np.random.default_rng(1234)
    home = np.array([0.0, -1.0, 1.0, 0.8, 0.0, CALIB_GRIPPER])
    poses: list[NDArray[np.float64]] = []
    tries = 0
    while len(poses) < k and tries < 500:
        tries += 1
        target = np.array([rng.uniform(0.14, 0.30), rng.uniform(-0.18, 0.18), rng.uniform(0.05, 0.16)])
        tilt = rng.uniform(0.0, 0.7)
        radial = target[:2] / np.linalg.norm(target[:2])
        approach = np.array([np.sin(tilt) * radial[0], np.sin(tilt) * radial[1], -np.cos(tilt)])
        roll = rng.uniform(-1.2, 1.2)
        res = kin.ik_multi_start(target, approach, q0=home, wrist_roll=roll, gripper=CALIB_GRIPPER)
        if res.success and np.all(np.abs(res.q[:4]) < 1.6):
            poses.append(res.q)
    arr = np.array(poses)
    _POSE_CACHE[k] = arr
    return arr.copy()


# --------------------------------------------------------------------- motion
def move_joints(robot: Robot, q_from: NDArray[np.float64], q_to: NDArray[np.float64], duration: float,
                hz: float = 50.0) -> None:
    n = max(1, int(round(duration * hz)))
    for i in range(1, n + 1):
        robot.write_joint_targets(q_from + (q_to - q_from) * min_jerk(i / n))
        robot.wait(1.0 / hz)


def settle_at(robot: Robot, q_from: NDArray[np.float64], q_goal: NDArray[np.float64], direction: NDArray[np.float64],
              preload: float = PRELOAD, move_time: float = 0.6, hold: float = 0.4) -> None:
    """Go to ``q_goal`` via ``q_goal - direction * preload`` so the last motion has a known sign."""
    mask = np.zeros(N_JOINTS)
    mask[:N_ARM] = 1.0
    pre = q_goal - direction * preload * mask
    move_joints(robot, q_from, pre, move_time)
    move_joints(robot, pre, q_goal, 0.3)
    for _ in range(max(1, int(round(hold * 50)))):
        robot.write_joint_targets(q_goal)
        robot.wait(0.02)


@dataclass
class CalibData:
    q_cmd: NDArray[np.float64]
    """(N, 6) commanded poses (arm's own joint frame)."""
    q_rep: NDArray[np.float64]
    """(N, 6) encoder readings after settling."""
    sign: NDArray[np.float64]
    """(N, 6) approach direction of the last move."""
    obs: NDArray[np.float64]
    """(N, 2, 3) measured marker points."""


def collect_calibration(
    robot: Robot,
    sim: SimRobot,
    kin: Kinematics,
    camera: MarkerCamera,
    rng: np.random.Generator,
    directions: Sequence[float] = (1.0, -1.0),
    k: int = 12,
) -> CalibData:
    """Run the calibration routine on ``robot``; ``sim`` only provides the camera's ground truth."""
    markers = MarkerGeometry(sim.model)
    poses = calibration_poses(kin, k)
    q_now = robot.read_joint_positions()
    rows: dict[str, list[NDArray[np.float64]]] = {"q_cmd": [], "q_rep": [], "sign": [], "obs": []}
    for q in poses:
        for d in directions:
            sign = np.zeros(N_JOINTS)
            sign[:N_ARM] = d
            settle_at(robot, q_now, q, sign)
            q_now = q
            rows["q_cmd"].append(q.copy())
            rows["q_rep"].append(robot.read_joint_positions())
            rows["sign"].append(sign)
            rows["obs"].append(camera.measure(markers.points(sim.data), rng))
    return CalibData(**{k_: np.array(v) for k_, v in rows.items()})


# ------------------------------------------------------------------------ fit
@dataclass
class CalibResult:
    offsets: NDArray[np.float64]
    """(6,) estimated joint offsets [rad] (link = reported + offset)."""
    half_play: NDArray[np.float64]
    """(6,) estimated half play [rad]; 0 where not fitted."""
    rms_mm: float
    """RMS marker residual after the fit [mm]."""


def predicted_markers(kin: Kinematics, markers: MarkerGeometry, q_link: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.empty((len(q_link), 2, 3))
    for i, q in enumerate(q_link):
        kin.fk(q)
        out[i] = markers.points(kin.data)
    return out


def fit_calibration(kin: Kinematics, data: CalibData, camera: MarkerCamera, fit_play: bool = True) -> CalibResult:
    markers = MarkerGeometry(kin.model)

    def unpack(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        off = np.zeros(N_JOINTS)
        play = np.zeros(N_JOINTS)
        off[:N_ARM] = x[:N_ARM]
        if fit_play:
            play[:N_ARM] = x[N_ARM:]
        return off, play

    def resid(x: NDArray[np.float64]) -> NDArray[np.float64]:
        off, play = unpack(x)
        pred = predicted_markers(kin, markers, data.q_rep + off - data.sign * play)
        return camera.whiten(data.obs, data.obs - pred)

    n = 2 * N_ARM if fit_play else N_ARM
    lim = np.deg2rad(10.0)
    lo = np.full(n, -lim)
    hi = np.full(n, lim)
    if fit_play:
        lo[N_ARM:] = 0.0
        hi[N_ARM:] = np.deg2rad(5.0)
    x0 = np.zeros(n)
    x0[N_ARM:] = np.deg2rad(0.5)  # strictly inside the bounds, otherwise TRF does not move
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=np.full(n, 0.02), diff_step=1e-3)
    off, play = unpack(sol.x)
    pred = predicted_markers(kin, markers, data.q_rep + off - data.sign * play)
    rms = float(np.sqrt(np.mean(np.sum((data.obs - pred) ** 2, -1)))) * 1e3
    return CalibResult(off, play, rms)


class CalibratedRobot(Robot):
    """Applies fitted offsets and a backlash-inverse feed-forward to an inner robot."""

    def __init__(self, inner: Robot, calib: CalibResult, backlash_ff: bool = True) -> None:
        self.inner = inner
        self.calib = calib
        self.backlash_ff = backlash_ff
        self.tracker = DirectionTracker()

    def _shift(self) -> NDArray[np.float64]:
        s = self.tracker.sign if self.backlash_ff else np.zeros(N_JOINTS)
        return np.asarray(self.calib.offsets - s * self.calib.half_play, dtype=np.float64)

    def connect(self) -> None:
        self.inner.connect()

    def disconnect(self) -> None:
        self.inner.disconnect()

    def read_joint_positions(self) -> NDArray[np.float64]:
        return self.inner.read_joint_positions() + self._shift()

    def write_joint_targets(self, q: NDArray[np.float64]) -> None:
        self.tracker.update(q)
        self.inner.write_joint_targets(np.asarray(q, dtype=np.float64) - self._shift())

    def set_torque_enabled(self, enabled: bool) -> None:
        self.inner.set_torque_enabled(enabled)

    def wait(self, dt: float) -> None:
        self.inner.wait(dt)

    @property
    def time(self) -> float:
        return self.inner.time


def tool_tip(sim: SimRobot) -> NDArray[np.float64]:
    """Ground-truth tool-tip position of the simulated arm."""
    return np.asarray(sim.data.site(TOOL_SITE).xpos.copy(), dtype=np.float64)

