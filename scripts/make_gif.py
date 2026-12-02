"""Render one pick-and-place episode to media/pick_place.gif (+ a PNG frame)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from so101_sim2real.evaluation import EpisodeSpec, make_env, run_episode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("media/pick_place.gif"))
    args = ap.parse_args()

    robot, kin, rnd = make_env()
    renderer = mujoco.Renderer(robot.model, 300, 400)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.17, -0.01, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 140.0, -28.0
    frames: list[np.ndarray] = []
    count = 0

    def on_tick() -> None:
        nonlocal count
        count += 1
        if count % 3 == 0:  # 50 Hz control -> ~16.7 fps
            renderer.update_scene(robot.data, cam)
            frames.append(renderer.render())

    res, _ = run_episode(robot, kin, rnd, EpisodeSpec(seed=args.seed, randomize=args.randomize), on_tick=on_tick)
    print(f"success={res.success} frames={len(frames)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames[::1], duration=1 / 16.7, loop=0)
    imageio.imwrite(args.out.with_suffix(".png"), frames[int(len(frames) * 0.45)])
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
