"""Record step-response logs for system identification.

    # on hardware (UNTESTED - no arm available yet):
    python scripts/record_step_response.py --port /dev/ttyACM0 --calib calib.json --joint elbow_flex
    # in sim (same code path through the Robot API):
    python scripts/record_step_response.py --sim --joint elbow_flex

Writes a JSON list of StepLog that scripts/sysid_demo.py --logs can fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from so101_sim2real.robot import JOINT_NAMES, Robot
from so101_sim2real.sysid import StepLog, save_logs, step_profile


def record(robot: Robot, joint: int, q0: np.ndarray, amplitudes: list[float], rate: float) -> list[StepLog]:
    logs = []
    for amp in amplitudes:
        robot.write_joint_targets(q0)
        robot.wait(1.0)  # settle
        t, q_cmd = step_profile(joint, q0, amp, rate=rate)
        meas = np.empty_like(t)
        target = q0.copy()
        for i in range(len(t)):
            meas[i] = robot.read_joint_positions()[joint]
            target[joint] = q_cmd[i]
            robot.write_joint_targets(target)
            robot.wait(1.0 / rate)
        logs.append(StepLog(joint=joint, t=t, q_cmd=q_cmd, q_meas=meas, q0=q0.copy()))
    return logs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--joint", default="elbow_flex", choices=JOINT_NAMES)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--out", type=Path, default=Path("step_logs.json"))
    args = ap.parse_args()

    robot: Robot
    if args.sim:
        from so101_sim2real.sim import SimRobot
        robot = SimRobot()
    else:
        from so101_sim2real.real import Calibration, RealRobot
        robot = RealRobot(args.port, Calibration.load(args.calib))
    q0 = np.array([0.0, -0.6, 0.6, 0.3, 0.0, 0.3])
    with robot:
        robot.set_torque_enabled(True)
        logs = record(robot, JOINT_NAMES.index(args.joint), q0, [0.06, -0.12], args.rate)
    save_logs(logs, args.out)
    print(f"wrote {len(logs)} logs to {args.out}")


if __name__ == "__main__":
    main()
