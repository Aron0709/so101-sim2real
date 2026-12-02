"""Forward / inverse kinematics for the 5-DOF SO-101 (+ gripper).

The SO-101 has five arm joints: a vertical pan axis, three parallel pitch
axes (shoulder_lift, elbow_flex, wrist_flex) and a wrist roll about the
approach axis. That means a full 6-DOF pose target is generally *not*
reachable. What is reachable:

* tool **position** (3 DOF),
* the **pitch** of the approach axis inside the vertical plane selected by
  the pan joint (1 DOF),
* the **roll** about the approach axis (1 DOF, wrist_roll).

The approach direction's azimuth is slaved to the pan angle (it can only
point "radially"). :func:`Kinematics.ik` therefore solves position plus an
optional approach direction with damped least squares over the four
pan/pitch joints and takes wrist roll as a direct input. If the requested
approach vector is not in the reachable set, the solver returns the
least-squares compromise and reports the residual instead of pretending.

FK uses MuJoCo itself (on a private ``MjData``) so it can never drift from
the simulated geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from .robot import JOINT_LIMITS, JOINT_NAMES

TOOL_SITE = "gripperframe"
IK_JOINTS = 4  # pan, lift, elbow, wrist_flex


@dataclass
class IKResult:
    q: NDArray[np.float64]
    pos_error: float
    """Euclidean position residual [m]."""
    approach_error: float
    """Angle between achieved and requested approach axis [rad] (0 if unused)."""
    iterations: int
    success: bool


class Kinematics:
    def __init__(self, model: mujoco.MjModel, site: str = TOOL_SITE) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(site).id
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.vadr = np.array([model.joint(n).dofadr[0] for n in JOINT_NAMES])

    def fk(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return tool position (3,) and rotation matrix (3, 3) in the world frame.

        The tool frame's x-axis is the approach direction (out of the jaws).
        """
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        return pos, rot

    def approach(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.fk(q)[1][:, 0]

    def _jacobian(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site_id)
        return jp[:, self.vadr], jr[:, self.vadr]

    def ik(
        self,
        target_pos: NDArray[np.float64],
        approach: NDArray[np.float64] | None = None,
        q0: NDArray[np.float64] | None = None,
        wrist_roll: float | None = None,
        gripper: float | None = None,
        approach_weight: float = 0.05,
        max_iter: int = 200,
        tol_pos: float = 1e-4,
        tol_ang: float = 1e-3,
        damping: float = 1e-3,
    ) -> IKResult:
        """Damped-least-squares IK over (pan, lift, elbow, wrist_flex).

        ``approach_weight`` (metres per radian) trades position vs. approach
        error when both cannot be met exactly.
        """
        q = np.zeros(len(JOINT_NAMES)) if q0 is None else np.array(q0, dtype=np.float64)
        if wrist_roll is not None:
            q[4] = wrist_roll
        if gripper is not None:
            q[5] = gripper
        target_pos = np.asarray(target_pos, dtype=np.float64)
        a_des = None if approach is None else np.asarray(approach, float) / np.linalg.norm(approach)
        lo, hi = JOINT_LIMITS[:IK_JOINTS, 0], JOINT_LIMITS[:IK_JOINTS, 1]
        pos_err = ang_err = np.inf
        it = 0
        for it in range(1, max_iter + 1):  # noqa: B007 - it is returned
            pos, rot = self.fk(q)
            e_pos = target_pos - pos
            pos_err = float(np.linalg.norm(e_pos))
            jp, jr = self._jacobian(q)
            if a_des is None:
                err, jac = e_pos, jp[:, :IK_JOINTS]
                ang_err = 0.0
            else:
                a = rot[:, 0]
                ang_err = float(np.arccos(np.clip(a @ a_des, -1.0, 1.0)))
                # The approach axis rotates with the site: da/dq_i = w_i x a.
                ja = np.cross(jr[:, :IK_JOINTS].T, a).T
                err = np.concatenate([e_pos, approach_weight * (a_des - a)])
                jac = np.vstack([jp[:, :IK_JOINTS], approach_weight * ja])
            if pos_err < tol_pos and ang_err < tol_ang:
                break
            jjt = jac @ jac.T + damping * np.eye(jac.shape[0])
            dq = jac.T @ np.linalg.solve(jjt, err)
            # Limit step size for robustness.
            norm = np.linalg.norm(dq)
            if norm > 0.3:
                dq *= 0.3 / norm
            q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + dq, lo, hi)
        success = pos_err < 2e-3 and ang_err < np.deg2rad(2.0)
        return IKResult(q=q, pos_error=pos_err, approach_error=ang_err, iterations=it, success=success)

    def ik_multi_start(
        self,
        target_pos: NDArray[np.float64],
        approach: NDArray[np.float64] | None = None,
        q0: NDArray[np.float64] | None = None,
        seeds: int = 8,
        rng: np.random.Generator | None = None,
        **kwargs: float,
    ) -> IKResult:
        """Run :meth:`ik` from ``q0`` and random seeds; return the best solution."""
        rng = rng or np.random.default_rng(0)
        base = np.zeros(len(JOINT_NAMES)) if q0 is None else np.asarray(q0, float)
        best: IKResult | None = None
        for k in range(seeds):
            start = base.copy()
            if k > 0:
                start[:IK_JOINTS] = rng.uniform(JOINT_LIMITS[:IK_JOINTS, 0], JOINT_LIMITS[:IK_JOINTS, 1]) * 0.8
            res = self.ik(target_pos, approach, q0=start, **kwargs)  # type: ignore[arg-type]
            score = res.pos_error + 0.05 * res.approach_error
            if best is None or score < best.pos_error + 0.05 * best.approach_error:
                best = res
            if res.success:
                return res
        assert best is not None
        return best
