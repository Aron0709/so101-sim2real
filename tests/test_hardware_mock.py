import numpy as np
import pytest

from so101_sim2real.feetech import (
    STS3215,
    FeetechBus,
    FeetechError,
    build_packet,
    checksum,
    decode_sign_magnitude,
    encode_sign_magnitude,
)
from so101_sim2real.mock_serial import MockServoBus
from so101_sim2real.real import Calibration, RealRobot
from so101_sim2real.sim import SimRobot
from so101_sim2real.teleop import teleop


def test_packet_format():
    # Ping servo 1: FF FF 01 02 01 FB (example from the Feetech manual)
    assert build_packet(1, 0x01) == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])
    assert checksum(bytes([1, 2, 1])) == 0xFB


def test_sign_magnitude():
    assert encode_sign_magnitude(-5, 15) == 0x8005
    assert decode_sign_magnitude(0x8005, 15) == -5
    assert decode_sign_magnitude(encode_sign_magnitude(100, 11), 11) == 100


def test_read_write_sync():
    bus = FeetechBus(MockServoBus())
    assert bus.ping(3) and not bus.ping(9)
    bus.write(2, STS3215.GOAL_POSITION, 3000)
    bus.write(2, STS3215.TORQUE_ENABLE, 1)
    assert bus.read(2, STS3215.PRESENT_POSITION) == 3000
    bus.sync_write(STS3215.GOAL_POSITION, {1: 100, 4: 4000})
    assert bus.read(4, STS3215.GOAL_POSITION) == 4000
    assert bus.sync_read(STS3215.GOAL_POSITION, [1, 4]) == {1: 100, 4: 4000}


def test_bad_checksum_raises():
    mock = MockServoBus(corrupt_next_reply=True)
    with pytest.raises(FeetechError):
        FeetechBus(mock).read(1, STS3215.PRESENT_POSITION)


def test_real_robot_against_mock():
    mock = MockServoBus()
    cal = Calibration(zero_tick=[2048, 2000, 2100, 2048, 2048, 2048], direction=[1, -1, 1, 1, 1, 1])
    robot = RealRobot(mock, calibration=cal)
    robot.connect()
    assert mock.register(6, STS3215.TORQUE_LIMIT) == 500  # gripper torque capped
    robot.set_torque_enabled(True)
    q = np.array([0.3, -0.2, 0.1, 0.0, 0.5, 0.2])
    robot.write_joint_targets(q)
    assert np.allclose(robot.read_joint_positions(), q, atol=2 * np.pi / 4096)
    assert mock.register(2, STS3215.GOAL_POSITION) == 2000 + round(0.2 / (2 * np.pi / 4096))
    robot.disconnect()
    assert mock.register(1, STS3215.TORQUE_ENABLE) == 0


def test_teleop_mock_leader_drives_sim_follower():
    mock = MockServoBus()
    leader = RealRobot(mock)
    leader.connect()
    target = np.array([0.3, -0.4, 0.5, 0.2, 0.0, 0.4])
    for i, t in zip(leader.ids, Calibration().to_ticks(target), strict=False):
        mock.set_present_position(i, int(t))  # "human" moves the leader
    follower = SimRobot()
    teleop(leader, follower, duration=1.5, hz=50)
    assert mock.register(1, STS3215.TORQUE_ENABLE) == 0
    assert np.allclose(follower.read_joint_positions(), target, atol=0.03)
