"""Interactive calibration for the physical SO-101 (UNTESTED - no hardware yet).

1. Torque is disabled; pose the arm by hand in the MuJoCo zero pose
   (all joints 0: upper arm vertical, forearm and gripper horizontal pointing
   forward along +x, wrist roll level, jaw at the model's 0;
   see media/calibration_pose.png) and press Enter -> zero ticks recorded.
2. For each joint, move it by hand in the direction the sim calls positive
   (printed hint) and press Enter -> direction sign recorded.
Saves calib.json for RealRobot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from so101_sim2real.real import Calibration, RealRobot
from so101_sim2real.robot import JOINT_NAMES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", type=Path, default=Path("calib.json"))
    args = ap.parse_args()
    with RealRobot(args.port) as robot:
        robot.set_torque_enabled(False)
        input("Pose the arm in the zero pose (see media/calibration_pose.png), then press Enter")
        zero = robot.read_raw()
        direction = []
        for j, name in enumerate(JOINT_NAMES):
            input(f"Move {name} ~20 deg in the sim-positive direction, then press Enter")
            delta = int(robot.read_raw()[j] - zero[j])
            direction.append(1 if delta >= 0 else -1)
            print(f"  {name}: delta {delta} ticks -> direction {direction[-1]:+d}")
        cal = Calibration(zero_tick=[int(z) for z in zero], direction=direction)
    cal.save(args.out)
    print(f"saved {args.out}; zero ticks {np.asarray(cal.zero_tick)}")


if __name__ == "__main__":
    main()
