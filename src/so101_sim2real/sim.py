"""MuJoCo digital twin of the SO-101 with servo-realistic actuators."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from .robot import JOINT_NAMES, N_JOINTS, Robot, clip_to_limits
from .servo import NOMINAL_PER_JOINT, ServoBank, ServoParams, quantize

ASSET_DIR = Path(str(resources.files("so101_sim2real") / "assets" / "so101"))
ARM_XML = ASSET_DIR / "so101.xml"
SCENE_XML = ASSET_DIR / "scene_pick_place.xml"

PHYSICS_DT = 0.002
MECHANICAL_DAMPING = 0.05
"""Passive joint damping [N*m*s/rad] left in the MJCF (gear lubrication; a guess).
Menagerie's 0.6 represents motor back-EMF, which ServoBank now models itself."""


class SimulationUnstableError(RuntimeError):
    """MuJoCo reported NaN/Inf/huge accelerations and auto-reset the state."""


def load_model(path: Path | str = SCENE_XML, physics_dt: float = PHYSICS_DT) -> mujoco.MjModel:
    """Compile the scene and turn the ideal position actuators into torque motors.

    Joint damping is reduced to a small mechanical value because the
    back-EMF part of it is now inside the servo model (otherwise it is counted
    twice and the arm is ~2x too sluggish - a bug found during development).

    The Menagerie actuators are ``<position>`` servos (force = kp*(ctrl-q) - kv*qd).
    We rewrite them as plain motors (force = ctrl) and compute the torque in
    :class:`~so101_sim2real.servo.ServoBank`, so latency, quantisation,
    deadband, backlash and saturation are all under our control.
    """
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = physics_dt
    for name in JOINT_NAMES:
        model.dof_damping[model.joint(name).dofadr[0]] = MECHANICAL_DAMPING
    for i in range(model.nu):
        model.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_gainprm[i, :] = 0.0
        model.actuator_gainprm[i, 0] = 1.0
        model.actuator_biasprm[i, :] = 0.0
        model.actuator_ctrlrange[i] = [-10.0, 10.0]
        model.actuator_forcerange[i] = [-10.0, 10.0]
    return model


class SimRobot(Robot):
    """Simulated SO-101 exposing the same API as the hardware backend.

    Parameters
    ----------
    servo:
        One :class:`ServoParams` for all joints or one per joint.
    model:
        Optional pre-compiled model (e.g. with randomised physics).
    """

    def __init__(
        self,
        servo: ServoParams | Sequence[ServoParams] = NOMINAL_PER_JOINT,
        model: mujoco.MjModel | None = None,
        physics_dt: float = PHYSICS_DT,
    ) -> None:
        self.model = model if model is not None else load_model(physics_dt=physics_dt)
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self._qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self._vadr = np.array([self.model.joint(n).dofadr[0] for n in JOINT_NAMES])
        self._act = np.array([self.model.actuator(n).id for n in JOINT_NAMES])
        self.servos = ServoBank(servo, N_JOINTS, self.dt)
        self.check_stability = True
        """Raise :class:`SimulationUnstableError` instead of silently continuing."""
        self._connected = False
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, q: NDArray[np.float64] | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q0 = np.zeros(N_JOINTS) if q is None else clip_to_limits(q)
        self.data.qpos[self._qadr] = q0
        mujoco.mj_forward(self.model, self.data)
        self.servos.reset(q0)

    def set_servo_params(self, servo: ServoParams | Sequence[ServoParams]) -> None:
        q = self.data.qpos[self._qadr].copy()
        self.servos = ServoBank(servo, N_JOINTS, self.dt)
        self.servos.reset(q)

    # -------------------------------------------------------------- interface
    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def read_joint_positions(self) -> NDArray[np.float64]:
        return quantize(self.servos.encoder_angle(self.data.qpos[self._qadr]))

    def true_joint_positions(self) -> NDArray[np.float64]:
        """Ground-truth (unquantised) joint angles; sim-only debugging aid."""
        return self.data.qpos[self._qadr].copy()

    def write_joint_targets(self, q: NDArray[np.float64]) -> None:
        self.servos.command(clip_to_limits(q))

    def set_torque_enabled(self, enabled: bool) -> None:
        self.servos.torque_enabled = enabled

    def wait(self, dt: float) -> None:
        n = max(1, int(round(dt / self.dt)))
        for _ in range(n):
            self.step()
        if self.check_stability and self._unstable():
            raise SimulationUnstableError(f"simulation diverged at t={self.data.time:.3f}s")

    def step(self) -> None:
        q = self.data.qpos[self._qadr]
        qd = self.data.qvel[self._vadr]
        self.data.ctrl[self._act] = self.servos.torque(q, qd)
        mujoco.mj_step(self.model, self.data)

    def _unstable(self) -> bool:
        w = self.data.warning
        return any(
            w[k].number > 0
            for k in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQVEL,
                      mujoco.mjtWarning.mjWARN_BADQPOS)
        ) or bool(np.abs(self.data.qvel).max() > 1000.0)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ---------------------------------------------------------------- helpers
    def body_pos(self, name: str) -> NDArray[np.float64]:
        return self.data.body(name).xpos.copy()

    def set_body_pose(self, name: str, pos: Sequence[float] | NDArray[np.float64], yaw: float = 0.0) -> None:
        """Place a free-jointed body (e.g. the cube)."""
        jnt = self.model.body(name).jntadr[0]
        adr = self.model.jnt_qposadr[jnt]
        self.data.qpos[adr : adr + 3] = pos
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        dadr = self.model.jnt_dofadr[jnt]
        self.data.qvel[dadr : dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_fixed_body_pos(self, name: str, pos: Sequence[float] | NDArray[np.float64]) -> None:
        """Move a static body (e.g. the bowl) – modifies the model."""
        self.model.body(name).pos[:] = pos
        mujoco.mj_forward(self.model, self.data)
