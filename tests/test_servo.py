import numpy as np

from so101_sim2real.servo import RAD_PER_TICK, ServoBank, ServoParams, quantize, rad_to_ticks, ticks_to_rad


def test_tick_roundtrip_and_range():
    assert rad_to_ticks(0.0) == 2048
    assert rad_to_ticks(10.0) == 4095 and rad_to_ticks(-10.0) == 0
    q = np.array([0.1234, -0.5])
    assert np.all(np.abs(quantize(q) - q) <= RAD_PER_TICK / 2 + 1e-12)
    assert np.allclose(ticks_to_rad(rad_to_ticks(quantize(q))), quantize(q))


def test_latency_delays_command():
    bank = ServoBank(ServoParams(latency=0.010, backlash=0.0), n=1, dt=0.002)
    bank.command(np.array([0.5]))
    torques = [bank.torque(np.zeros(1), np.zeros(1))[0] for _ in range(8)]
    assert torques[:5] == [0.0] * 5  # 5 steps = 10 ms of nothing
    assert torques[5] > 0


def test_deadband_and_torque_limit():
    bank = ServoBank(ServoParams(deadband_ticks=3, latency=0.0, backlash=0.0), n=1, dt=0.002)
    bank.command(np.array([2 * RAD_PER_TICK]))
    assert bank.torque(np.zeros(1), np.zeros(1))[0] == 0.0  # inside deadband
    bank.command(np.array([1.0]))
    assert np.isclose(bank.torque(np.zeros(1), np.zeros(1))[0], 2.94)  # saturated at stall


def test_backlash_blocks_torque_on_reversal():
    p = ServoParams(latency=0.0, backlash=np.deg2rad(2.0), deadband_ticks=0)
    bank = ServoBank(p, n=1, dt=0.002)
    bank.command(np.array([0.5]))
    bank.torque(np.zeros(1), np.zeros(1))  # engages on + side over a few steps
    for _ in range(10):
        bank.torque(np.zeros(1), np.zeros(1))
    bank.command(np.array([-0.5]))
    assert bank.torque(np.zeros(1), np.zeros(1))[0] == 0.0  # crossing the lash


def test_torque_disabled_is_backdrivable():
    bank = ServoBank(ServoParams(), n=2, dt=0.002)
    bank.torque_enabled = False
    assert np.all(bank.torque(np.ones(2), np.ones(2)) == 0)
