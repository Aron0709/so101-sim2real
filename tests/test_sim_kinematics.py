import numpy as np
import pytest

from so101_sim2real.kinematics import Kinematics
from so101_sim2real.robot import JOINT_LIMITS
from so101_sim2real.sim import SimRobot


@pytest.fixture(scope="module")
def robot():
    return SimRobot()


def test_joint_names_match_model(robot):
    for i, name in enumerate(robot.joint_names):
        assert np.allclose(robot.model.joint(name).range, JOINT_LIMITS[i], atol=1e-4)


def test_step_response_tracks_target(robot):
    robot.reset(np.zeros(6))
    target = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(50):
        robot.write_joint_targets(target)
        robot.wait(0.02)
    assert abs(robot.read_joint_positions()[0] - 0.4) < 0.01
    # readings are on the tick grid
    ticks = robot.read_joint_positions() / (2 * np.pi / 4096)
    assert np.allclose(ticks, np.rint(ticks))


def test_fk_ik_roundtrip(robot):
    kin = Kinematics(robot.model)
    rng = np.random.default_rng(3)
    ok = 0
    for _ in range(15):
        q = rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]) * 0.8
        pos, rot = kin.fk(q)
        res = kin.ik_multi_start(pos, rot[:, 0], wrist_roll=q[4])
        ok += res.success
        if res.success:
            assert np.linalg.norm(kin.fk(res.q)[0] - pos) < 2e-3
    assert ok >= 14


def test_unreachable_orientation_reports_residual(robot):
    kin = Kinematics(robot.model)
    # Approach axis pointing sideways (tangential) is outside the 5-DOF reachable set.
    res = kin.ik(np.array([0.2, 0.0, 0.1]), approach=np.array([0.0, 1.0, 0.0]))
    assert not res.success and res.approach_error > np.deg2rad(5)
