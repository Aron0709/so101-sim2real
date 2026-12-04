"""Before/after GIF for the miscalibration edge case -> media/edge_case_calibration.gif.

Left: a "real" arm with hidden joint offsets and horn play, driven open-loop by
the twin's kinematics. Right: the same arm and cube after the camera
calibration + backlash feed-forward, with wrist-camera visual servoing for the
final approach (the wrist-camera view is inset, the twin's teach image is not shown).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from so101_sim2real.edge_eval import calibrate, cube_pose, make_arm, make_edge_env, run_edge_episode  # noqa: E402

W, H = 400, 300


def record(env, arm, trial, correction, vs, fixes, every: int, inset: bool) -> tuple[list[np.ndarray], dict]:
    renderer = mujoco.Renderer(env.sim.model, H, W)
    cam = mujoco.MjvCamera()
    cube, _ = cube_pose(trial)
    cam.lookat[:] = [cube[0] - 0.03, cube[1] - 0.06, 0.06]
    cam.distance, cam.azimuth, cam.elevation = 0.5, 145.0, -24.0
    frames: list[np.ndarray] = []
    count = 0

    def on_tick() -> None:
        nonlocal count
        count += 1
        if count % every:
            return
        renderer.update_scene(env.sim.data, cam)
        frame = renderer.render().copy()
        if inset and env.wrist is not None:
            small = env.wrist.render(env.sim.data)  # 160x120
            frame[6 : 6 + small.shape[0], W - small.shape[1] - 6 : W - 6] = small
        frames.append(frame)

    res = run_edge_episode(env, arm, trial, correction, vs, fixes, None, on_tick=on_tick)
    renderer.close()
    return frames, res


def label(frame: np.ndarray, title: str, sub: str) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 40, W, H], fill=(20, 20, 20))
    d.text((8, H - 36), title, fill=(255, 255, 255))
    d.text((8, H - 20), sub, fill=(200, 200, 200))
    return np.asarray(img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, default=0)
    ap.add_argument("--trial", type=int, default=1000)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("media/edge_case_calibration.gif"))
    args = ap.parse_args()

    env = make_edge_env(with_wrist_camera=True)
    arm = make_arm(args.arm)
    fixes = calibrate(env, arm)
    left, r0 = record(env, arm, args.trial, "none", False, fixes, args.every, inset=False)
    right, r1 = record(env, arm, args.trial, "calib_full", True, fixes, args.every, inset=True)
    off = np.rad2deg(arm.errors.offsets[:5])
    play = np.rad2deg(arm.errors.horn_play[:5])
    print(f"arm {args.arm}: offsets {np.round(off, 1)} deg, play {np.round(play, 1)} deg")
    print(f"before: lifted={r0['lifted']} success={r0['success']} grasp xy err {r0['grasp_xy_err_mm']:.1f} mm")
    print(f"after : lifted={r1['lifted']} success={r1['success']} grasp xy err {r1['grasp_xy_err_mm']:.1f} mm")
    n = max(len(left), len(right))
    left += [left[-1]] * (n - len(left))
    right += [right[-1]] * (n - len(right))
    t0 = f"Before: offsets + play, open loop ({'picked' if r0['lifted'] else 'missed'})"
    t1 = f"After: calibration + backlash FF + wrist servo ({'picked' if r1['lifted'] else 'missed'})"
    s0 = f"tip-to-cube error at grasp {r0['grasp_xy_err_mm']:.0f} mm"
    s1 = f"tip-to-cube error at grasp {r1['grasp_xy_err_mm']:.0f} mm (inset: wrist camera)"
    frames = [np.concatenate([label(a, t0, s0), np.full((H, 4, 3), 255, np.uint8), label(b, t1, s1)], 1)
              for a, b in zip(left, right, strict=True)]
    frames += [frames[-1]] * 15
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, duration=args.every / 50.0, loop=0)  # type: ignore[arg-type]
    imageio.imwrite(args.out.with_suffix(".png"), frames[int(len(frames) * 0.42)])
    print(f"{args.out}: {len(frames)} frames, {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
