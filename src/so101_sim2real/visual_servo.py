"""Image-based visual servoing with the SO-101 wrist camera for the final approach.

The open-loop policy hovers above where it *believes* the cube is. With a
miscalibrated arm the tool is really somewhere else. Here the wrist camera
(``wrist_cam`` in the Menagerie model) closes the loop on pixels:

1. **Teach image from the twin.** Render what the wrist camera *should* see at
   the hover pose (twin arm at the commanded joints, cube at its estimated
   pose). Its red-blob centroid ``(u*, v*)`` and size ``s* = sqrt(area)`` are the
   servo goal.
2. **Image Jacobian from the twin.** Nudge the twin's tool by a few mm in
   x / y / z and re-render to get ``d(u, v, s) / d(x, y, z)`` numerically.
3. **Servo on the real image.** Render the "real" arm's camera, detect the cube,
   and move the commanded hover point by ``-gain * J^+ (feature - goal)`` until
   the pixel error is below a pixel. Then descend the nominal distance.

The correction is applied to the commanded Cartesian point, so it absorbs any
kinematic error between twin and arm (offsets, play, deadband) as long as the
error does not change much over the short descent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from .kinematics import Kinematics
from .pick_place import DOWN, PickPlaceConfig, ScriptedPickPlace
from .robot import JOINT_NAMES, Robot

Array = NDArray[np.float64]
WRIST_CAM = "wrist_cam"


@dataclass
class BlobFeature:
    u: float
    v: float
    size: float
    """sqrt(pixel area)."""

    def vec(self) -> Array:
        return np.array([self.u, self.v, self.size])


def detect_red_blob(img: NDArray[np.uint8], min_pixels: int = 12) -> BlobFeature | None:
    """Centroid and size of the red cube in an RGB image (simple colour threshold)."""
    rgb = img.astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r > 90) & (r > 2 * g) & (r > 2 * b)
    n = int(mask.sum())
    if n < min_pixels:
        return None
    vs, us = np.nonzero(mask)
    return BlobFeature(float(us.mean()), float(vs.mean()), float(np.sqrt(n)))


class WristCamera:
    """Offscreen renderer for the wrist camera."""

    def __init__(self, model: mujoco.MjModel, width: int = 160, height: int = 120) -> None:
        self.model = model
        self.renderer = mujoco.Renderer(model, height, width)
        self.scratch = mujoco.MjData(model)
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])

    def render(self, data: mujoco.MjData) -> NDArray[np.uint8]:
        self.renderer.update_scene(data, WRIST_CAM)
        return np.asarray(self.renderer.render(), dtype=np.uint8)

    def render_twin(self, q: Array, cube_pos: Array, cube_yaw: float) -> NDArray[np.uint8]:
        """Render the twin with the arm at ``q`` (model joint frame) and the cube at its estimated pose."""
        d = self.scratch
        d.qpos[:] = 0.0
        d.qpos[self.qadr] = q
        jnt = self.model.body("cube").jntadr[0]
        adr = self.model.jnt_qposadr[jnt]
        d.qpos[adr : adr + 3] = cube_pos
        d.qpos[adr + 3 : adr + 7] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
        mujoco.mj_forward(self.model, d)
        return self.render(d)

    def close(self) -> None:
        self.renderer.close()


@dataclass
class ServoLog:
    iterations: int = 0
    initial_px: float = float("nan")
    final_px: float = float("nan")
    lost: bool = False
    correction_mm: float = 0.0


class VisualServoPickPlace(ScriptedPickPlace):
    """Scripted pick-and-place with an image-based visual-servo hover refinement."""

    def __init__(
        self,
        robot: Robot,
        kin: Kinematics,
        camera: WristCamera,
        real_data: mujoco.MjData,
        cube_est: tuple[Array, float],
        cfg: PickPlaceConfig | None = None,
        on_tick: Callable[[], None] | None = None,
        gain: float = 0.8,
        max_iters: int = 8,
        tol_px: float = 0.8,
        max_step: float = 0.015,
        mid_height: float = 0.02,
        grasp_z_bias: float = -0.004,
    ) -> None:
        super().__init__(robot, kin, cfg, on_tick)
        self.camera = camera
        self.real_data = real_data
        self.cube_est = cube_est
        self.gain = gain
        self.max_iters = max_iters
        self.tol_px = tol_px
        self.max_step = max_step
        self.mid_height = mid_height
        self.grasp_z_bias = grasp_z_bias
        """Added to the servoed grasp height [m]. The open-loop grasp height was tuned on
        servos that sag ~4 mm under gravity; servoing removes the sag, so without this
        offset the jaws close near the top of the cube and it slips out in transfer."""
        """Second servo stage: tool this far above the grasp height [m]."""
        self.log = ServoLog()

    def _twin_feature(self, pos: Array, roll: float) -> BlobFeature | None:
        q = self.kin.ik(pos, DOWN, q0=self.q_cmd, wrist_roll=roll, gripper=float(self.q_cmd[5])).q
        return detect_red_blob(self.camera.render_twin(q, *self.cube_est))

    def image_jacobian(self, above: Array, roll: float, h: float = 0.004) -> tuple[BlobFeature, Array] | None:
        goal = self._twin_feature(above, roll)
        if goal is None:
            return None
        jac = np.zeros((3, 3))
        for i in range(3):
            dp = np.zeros(3)
            dp[i] = h
            fp, fm = self._twin_feature(above + dp, roll), self._twin_feature(above - dp, roll)
            if fp is None or fm is None:
                return None
            jac[:, i] = (fp.vec() - fm.vec()) / (2 * h)
        return goal, jac

    def servo(self, nominal: Array, roll: float, start: Array) -> Array:
        """Servo the commanded point (starting at ``start``) until the real image matches the twin's
        image at ``nominal``. Returns the corrected commanded point."""
        tj = self.image_jacobian(nominal, roll)
        if tj is None:
            self.log.lost = True
            return start
        goal, jac = tj
        jac_pinv = np.linalg.pinv(jac)
        point = start.copy()
        for _ in range(self.max_iters):
            self.hold(0.2)
            feat = detect_red_blob(self.camera.render(self.real_data))
            if feat is None:
                self.log.lost = True
                break
            err = feat.vec() - goal.vec()
            px = float(np.linalg.norm(err[:2]))
            if np.isnan(self.log.initial_px):
                self.log.initial_px = px
            self.log.final_px = px
            self.log.iterations += 1
            if px < self.tol_px and abs(err[2]) < 0.5:
                break
            step = -self.gain * (jac_pinv @ err)
            n = float(np.linalg.norm(step))
            if n > self.max_step:
                step *= self.max_step / n
            point = point + step
            self.move_linear(point, roll, self.cfg.gripper_open, 0.3)
        return point

    def refine_hover(self, above: Array, roll: float) -> Array:
        # Stage 1 at the hover height, stage 2 close to the cube. A camera that is
        # *rotated* (pitch/roll offsets) still sees a matching image when the tool
        # is displaced by (distance to cube) x (rotation), so the second, closer
        # stage shrinks that lever arm.
        hover = self.servo(above, roll, above)
        mid_nominal = above.copy()
        mid_nominal[2] = self.cfg.grasp_height + self.mid_height
        mid = mid_nominal + (hover - above)
        if not self.log.lost:
            self.move_linear(mid, roll, self.cfg.gripper_open, 0.4)
            mid = self.servo(mid_nominal, roll, mid)
        corrected = mid + (above - mid_nominal)
        corrected[2] += self.grasp_z_bias
        self.log.correction_mm = float(np.linalg.norm(corrected - above)) * 1e3
        return np.asarray(corrected, dtype=np.float64)
