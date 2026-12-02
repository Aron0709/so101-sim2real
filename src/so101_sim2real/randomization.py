"""Domain randomisation over the servo model and the scene physics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .robot import JOINT_NAMES, N_JOINTS
from .servo import NOMINAL_PER_JOINT, ServoParams


@dataclass(frozen=True)
class DRRanges:
    """Randomisation ranges. Multiplicative factors are applied to nominal values."""

    kp_scale: tuple[float, float] = (0.5, 1.5)
    kd_scale: tuple[float, float] = (0.5, 2.0)
    torque_scale: tuple[float, float] = (0.6, 1.1)
    speed_scale: tuple[float, float] = (0.7, 1.1)
    latency: tuple[float, float] = (0.0, 0.040)
    deadband_ticks: tuple[int, int] = (0, 4)
    backlash_deg: tuple[float, float] = (0.0, 2.0)
    joint_friction_scale: tuple[float, float] = (0.5, 2.0)
    joint_damping_scale: tuple[float, float] = (0.5, 2.0)
    armature_scale: tuple[float, float] = (0.7, 1.3)
    cube_mass: tuple[float, float] = (0.01, 0.08)
    cube_friction: tuple[float, float] = (0.5, 1.2)


@dataclass
class DRSample:
    servos: list[ServoParams]
    joint_friction_scale: np.ndarray
    joint_damping_scale: np.ndarray
    armature_scale: np.ndarray
    cube_mass: float
    cube_friction: float
    summary: dict[str, float] = field(default_factory=dict)


def nominal_sample(nominal: Sequence[ServoParams] = NOMINAL_PER_JOINT) -> DRSample:
    ones = np.ones(N_JOINTS)
    return DRSample(list(nominal), ones, ones, ones, cube_mass=0.03, cube_friction=1.0)


def sample(
    rng: np.random.Generator,
    ranges: DRRanges = DRRanges(),
    nominal_per_joint: Sequence[ServoParams] = NOMINAL_PER_JOINT,
) -> DRSample:
    """Draw independent parameters for every joint plus object physics."""
    servos = []
    for nominal in nominal_per_joint:
        servos.append(
            ServoParams(
                kp=nominal.kp * rng.uniform(*ranges.kp_scale),
                kd=nominal.kd * rng.uniform(*ranges.kd_scale),
                torque_limit=nominal.torque_limit * rng.uniform(*ranges.torque_scale),
                max_speed=nominal.max_speed * rng.uniform(*ranges.speed_scale),
                latency=rng.uniform(*ranges.latency),
                deadband_ticks=int(rng.integers(ranges.deadband_ticks[0], ranges.deadband_ticks[1] + 1)),
                backlash=np.deg2rad(rng.uniform(*ranges.backlash_deg)),
            )
        )
    s = DRSample(
        servos=servos,
        joint_friction_scale=rng.uniform(*ranges.joint_friction_scale, N_JOINTS),
        joint_damping_scale=rng.uniform(*ranges.joint_damping_scale, N_JOINTS),
        armature_scale=rng.uniform(*ranges.armature_scale, N_JOINTS),
        cube_mass=float(rng.uniform(*ranges.cube_mass)),
        cube_friction=float(rng.uniform(*ranges.cube_friction)),
    )
    s.summary = {
        "kp_mean": float(np.mean([p.kp for p in servos])),
        "kp_min": float(np.min([p.kp for p in servos[:4]])),
        "latency_max": float(np.max([p.latency for p in servos])),
        "backlash_max_deg": float(np.rad2deg(np.max([p.backlash for p in servos]))),
        "deadband_max": float(np.max([p.deadband_ticks for p in servos])),
        "torque_min": float(np.min([p.torque_limit for p in servos])),
        "gripper_torque": float(servos[5].torque_limit),
        "cube_mass": s.cube_mass,
        "cube_friction": s.cube_friction,
    }
    return s


class ModelRandomizer:
    """Applies a :class:`DRSample` to a compiled model, restoring nominal first."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.dof = np.array([model.joint(n).dofadr[0] for n in JOINT_NAMES])
        self.nom_friction = model.dof_frictionloss[self.dof].copy()
        self.nom_damping = model.dof_damping[self.dof].copy()
        self.nom_armature = model.dof_armature[self.dof].copy()
        self.cube_body = model.body("cube").id
        self.cube_geom = model.geom("cube").id
        self.nom_cube_inertia = model.body_inertia[self.cube_body].copy()
        self.nom_cube_mass = float(model.body_mass[self.cube_body])

    def apply(self, s: DRSample) -> None:
        m = self.model
        m.dof_frictionloss[self.dof] = self.nom_friction * s.joint_friction_scale
        m.dof_damping[self.dof] = self.nom_damping * s.joint_damping_scale
        m.dof_armature[self.dof] = self.nom_armature * s.armature_scale
        ratio = s.cube_mass / self.nom_cube_mass
        m.body_mass[self.cube_body] = s.cube_mass
        m.body_inertia[self.cube_body] = self.nom_cube_inertia * ratio
        m.geom_friction[self.cube_geom, 0] = s.cube_friction
        # Mass/armature feed MuJoCo's derived constants (body_invweight0,
        # dof_invweight0) that scale constraint regularisation. Skipping this
        # recompute made light/heavy cubes explode through the gripper.
        mujoco.mj_setConst(m, mujoco.MjData(m))
