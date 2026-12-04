"""Edge-case study: miscalibrated arms with play, and three fixes.

A "real" arm here is the twin with hidden, per-arm errors the controller does
not know about: joint zero offsets, unobserved horn play, and the usual
domain-randomised servo/friction parameters. Fixes:

* ``calib_offsets`` – camera calibration, offsets only (12 poses, one direction).
* ``calib_full``   – offsets + direction-dependent play (12 poses x 2 directions)
  and a backlash-inverse feed-forward.
* ``gapnet``       – learned residual model fed the same 24 calibration measurements.
* ``+vs``          – wrist-camera visual servoing of the hover point (combinable).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .arm_errors import N_ARM, ArmErrors, MiscalibratedRobot, sample_arm_errors
from .calibration import (
    DEFAULT_CAMERA_POS,
    CalibData,
    CalibratedRobot,
    CalibResult,
    MarkerCamera,
    MarkerGeometry,
    collect_calibration,
    fit_calibration,
    settle_at,
    tool_tip,
)
from .evaluation import BOWL_POS, CUBE_HALF, CUBE_REGION, HOME, check_success
from .gapnet import GapCorrectedRobot, GapNet, context_features
from .kinematics import Kinematics
from .pick_place import DOWN, PickPlaceConfig, ScriptedPickPlace
from .randomization import DRSample, ModelRandomizer, nominal_sample, sample
from .robot import JOINT_LIMITS, N_JOINTS, Robot
from .sim import SimRobot, SimulationUnstableError
from .visual_servo import VisualServoPickPlace, WristCamera

Array = NDArray[np.float64]
CORRECTIONS = ("none", "calib_offsets", "calib_full", "gapnet")


@dataclass
class EdgeArm:
    seed: int
    dr: DRSample
    errors: ArmErrors


def make_arm(seed: int, offset_deg: tuple[float, float] = (1.0, 3.0), play_deg: tuple[float, float] = (1.0, 3.0),
             randomize: bool = True) -> EdgeArm:
    """A reproducible "real" arm. ``(0, 0)`` ranges give an error-free arm with the same servo draw."""
    rng = np.random.default_rng([seed, 101])
    dr = sample(rng) if randomize else nominal_sample()
    err_rng = np.random.default_rng([seed, 202])
    errors = sample_arm_errors(err_rng, offset_deg, play_deg)
    return EdgeArm(seed, dr, errors)


@dataclass
class EdgeEnv:
    sim: SimRobot
    kin: Kinematics
    rnd: ModelRandomizer
    camera: MarkerCamera
    wrist: WristCamera | None = None


def make_edge_env(with_wrist_camera: bool = False) -> EdgeEnv:
    sim = SimRobot()
    kin = Kinematics(sim.model)
    env = EdgeEnv(sim, kin, ModelRandomizer(sim.model), MarkerCamera(DEFAULT_CAMERA_POS))
    if with_wrist_camera:
        env.wrist = WristCamera(sim.model)
    return env


FAR_AWAY = np.array([0.0, 0.6, 0.0])


def install(env: EdgeEnv, arm: EdgeArm, clear_workspace: bool = False) -> MiscalibratedRobot:
    """Load ``arm`` into the twin. ``clear_workspace`` parks bowl and cube out of reach
    (calibration and data collection should not bump into them)."""
    env.rnd.apply(arm.dr)
    env.sim.set_servo_params(arm.errors.apply_to(arm.dr.servos))
    env.sim.set_fixed_body_pos("bowl", FAR_AWAY if clear_workspace else BOWL_POS)
    env.sim.reset(HOME)
    if clear_workspace:
        env.sim.set_body_pose("cube", FAR_AWAY + [0.2, 0.0, CUBE_HALF])
    return MiscalibratedRobot(env.sim, arm.errors)


# ----------------------------------------------------------------- per-arm fixes
@dataclass
class ArmFixes:
    data: CalibData
    calib_offsets: CalibResult
    calib_full: CalibResult
    context: Array


def calibrate(env: EdgeEnv, arm: EdgeArm) -> ArmFixes:
    """Run the 24-measurement calibration routine once and fit every fix from it."""
    robot = install(env, arm, clear_workspace=True)
    rng = np.random.default_rng([arm.seed, 303])
    data = collect_calibration(robot, env.sim, env.kin, env.camera, rng)
    up = data.sign[:, 0] > 0
    one_dir = CalibData(data.q_cmd[up], data.q_rep[up], data.sign[up], data.obs[up])
    return ArmFixes(
        data=data,
        calib_offsets=fit_calibration(env.kin, one_dir, env.camera, fit_play=False),
        calib_full=fit_calibration(env.kin, data, env.camera, fit_play=True),
        context=context_features(env.kin, data),
    )


def wrap(robot: Robot, correction: str, fixes: ArmFixes | None, kin: Kinematics, net: GapNet | None) -> Robot:
    if correction == "none":
        return robot
    assert fixes is not None
    if correction == "calib_offsets":
        return CalibratedRobot(robot, fixes.calib_offsets, backlash_ff=False)
    if correction == "calib_full":
        return CalibratedRobot(robot, fixes.calib_full, backlash_ff=True)
    if correction == "gapnet":
        assert net is not None
        return GapCorrectedRobot(robot, kin, net, fixes.context)
    raise ValueError(correction)


# ------------------------------------------------------------- query data / EE
def random_target(rng: np.random.Generator, z: tuple[float, float] = (0.015, 0.15)) -> Array:
    return np.array([rng.uniform(0.14, 0.30), rng.uniform(-0.18, 0.18), rng.uniform(*z)])


def random_down_pose(kin: Kinematics, rng: np.random.Generator, z: tuple[float, float] = (0.015, 0.15),
                     roll: float = 1.2) -> tuple[Array, Array]:
    """A reachable random top-down tool pose: (target position, model-frame joint solution)."""
    for _ in range(50):
        target = random_target(rng, z)
        res = kin.ik_multi_start(target, DOWN, q0=HOME, wrist_roll=float(rng.uniform(-roll, roll)), gripper=0.3)
        if res.success:
            return target, np.clip(res.q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    raise RuntimeError("no reachable random pose found")


def collect_queries(env: EdgeEnv, robot: Robot, rng: np.random.Generator, m: int) -> dict[str, Array]:
    """Settle at ``m`` random downward tool poses, approached from random directions; record the tip.

    Returns commanded joints (arm frame), approach signs, and the camera-measured
    tip position (noisy) plus the ground truth (for evaluation only).
    """
    markers = MarkerGeometry(env.sim.model)
    q_now = robot.read_joint_positions()
    rows: dict[str, list[Array]] = {"q_cmd": [], "sign": [], "obs_tip": [], "true_tip": []}
    for _ in range(m):
        _, q = random_down_pose(env.kin, rng)
        sign = np.zeros(N_JOINTS)
        sign[:N_ARM] = rng.choice([-1.0, 1.0], N_ARM)
        settle_at(robot, q_now, q, sign)
        q_now = q
        rows["q_cmd"].append(q)
        rows["sign"].append(sign)
        rows["obs_tip"].append(env.camera.measure(markers.points(env.sim.data), rng)[0])
        rows["true_tip"].append(tool_tip(env.sim))
    return {k: np.array(v) for k, v in rows.items()}


def static_tip_errors(env: EdgeEnv, arm: EdgeArm, correction: str, fixes: ArmFixes | None, net: GapNet | None,
                      n: int = 10, seed: int = 0) -> Array:
    """Tool-tip error [m] at ``n`` random hover targets, each approached along a min-jerk joint move.

    The target is a Cartesian point; the controller solves IK in its (twin) model
    and sends the joints through the correction wrapper. Error = true tip - target.
    """
    robot = wrap(install(env, arm, clear_workspace=True), correction, fixes, env.kin, net)
    rng = np.random.default_rng([arm.seed, seed, 404])
    q_now = robot.read_joint_positions()
    errs = []
    for _ in range(n):
        target, q = random_down_pose(env.kin, rng, (0.03, 0.12), roll=1.0)
        # Plain joint move as the pick-and-place makes it (no special approach direction).
        nsteps = 40
        for i in range(1, nsteps + 1):
            s = i / nsteps
            robot.write_joint_targets(q_now + (q - q_now) * (10 * s**3 - 15 * s**4 + 6 * s**5))
            robot.wait(0.02)
        for _ in range(20):
            robot.write_joint_targets(q)
            robot.wait(0.02)
        q_now = q
        errs.append(tool_tip(env.sim) - target)
    return np.array(errs)


# ------------------------------------------------------------------- episodes
def cube_pose(trial_seed: int) -> tuple[Array, float]:
    rng = np.random.default_rng([trial_seed, 505])
    xy = np.array([rng.uniform(*CUBE_REGION[0]), rng.uniform(*CUBE_REGION[1])])
    return np.array([xy[0], xy[1], CUBE_HALF]), float(rng.uniform(-np.pi, np.pi))


def run_edge_episode(
    env: EdgeEnv,
    arm: EdgeArm,
    trial_seed: int,
    correction: str,
    vs: bool,
    fixes: ArmFixes | None,
    net: GapNet | None,
    on_tick: Any = None,
    vs_grasp_z_bias: float = -0.004,
) -> dict[str, Any]:
    base = install(env, arm)
    cube, yaw = cube_pose(trial_seed)
    env.sim.set_body_pose("cube", cube, yaw)
    env.sim.wait(0.3)
    cube_est = env.sim.body_pos("cube")
    robot = wrap(base, correction, fixes, env.kin, net)
    cfg = replace(PickPlaceConfig(), closed_loop=False)
    policy: ScriptedPickPlace
    if vs:
        assert env.wrist is not None, "visual servoing needs make_edge_env(with_wrist_camera=True)"
        policy = VisualServoPickPlace(robot, env.kin, env.wrist, env.sim.data, (cube_est, yaw), cfg,
                                      grasp_z_bias=vs_grasp_z_bias)
    else:
        policy = ScriptedPickPlace(robot, env.kin, cfg)
    lifted = False
    grasp_err = np.full(3, np.nan)

    def tick() -> None:
        nonlocal lifted
        lifted |= bool(env.sim.body_pos("cube")[2] > 0.04)
        if on_tick is not None:
            on_tick()

    def before_grasp() -> None:
        nonlocal grasp_err
        # Tool tip relative to the cube centre (where the cube is *now*: it may have been pushed).
        grasp_err = tool_tip(env.sim) - env.sim.body_pos("cube")

    policy.on_tick = tick
    policy.before_grasp = before_grasp
    unstable = False
    try:
        policy.run(cube_est, yaw, BOWL_POS)
    except SimulationUnstableError:
        unstable = True
    ok, dist, _ = check_success(env.sim, BOWL_POS)
    out: dict[str, Any] = {
        "arm": arm.seed,
        "trial": trial_seed,
        "correction": correction,
        "vs": vs,
        "success": bool(ok and not unstable),
        "lifted": bool(lifted),
        "unstable": unstable,
        "dist_to_bowl": dist,
        # The tip is ~10 mm above the cube centre by design (grasp_height); report the
        # horizontal error and the height above the table separately.
        "grasp_xy_err_mm": float(np.linalg.norm(grasp_err[:2]) * 1e3),
        "grasp_tip_z_mm": float((grasp_err[2] + CUBE_HALF) * 1e3),
        "cube_pushed_mm": float(np.linalg.norm(env.sim.body_pos("cube")[:2] - cube_est[:2]) * 1e3) if not lifted
        else float("nan"),
    }
    if isinstance(policy, VisualServoPickPlace):
        out.update({f"vs_{k}": v for k, v in vars(policy.log).items()})
    return out

