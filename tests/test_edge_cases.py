"""Fast tests for the miscalibration / play edge case and its fixes."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pytest

from so101_sim2real.arm_errors import ArmErrors, DirectionTracker, MiscalibratedRobot, sample_arm_errors
from so101_sim2real.calibration import CalibratedRobot, CalibResult, fit_calibration
from so101_sim2real.edge_eval import calibrate, make_arm, make_edge_env, run_edge_episode
from so101_sim2real.gapnet import GapNet
from so101_sim2real.robot import N_JOINTS
from so101_sim2real.servo import ServoBank, ServoParams
from so101_sim2real.sim import SimRobot
from so101_sim2real.visual_servo import detect_red_blob


def test_horn_play_is_invisible_to_encoder():
    p = ServoParams(latency=0.0, backlash=0.0, horn_play=np.deg2rad(2.0), deadband_ticks=0)
    bank = ServoBank(p, n=1, dt=0.002)
    bank.command(np.array([0.5]))
    for _ in range(50):
        bank.torque(np.zeros(1), np.zeros(1))
    # Link at 0, but the encoder-side shaft sits at the far side of the play.
    assert np.isclose(bank.encoder_angle(np.zeros(1))[0], np.deg2rad(1.0))
    assert np.isclose(ServoBank(ServoParams(), 1, 0.002).encoder_angle(np.zeros(1))[0], 0.0)


def test_miscalibrated_robot_hides_offset():
    sim = SimRobot()
    err = ArmErrors(np.deg2rad([2.0, -3.0, 1.5, 2.5, -1.0, 0.0]), np.zeros(N_JOINTS))
    arm = MiscalibratedRobot(sim, err)
    q = np.array([0.1, -0.8, 0.9, 0.6, 0.2, 0.3])
    for _ in range(60):
        arm.write_joint_targets(q)
        arm.wait(0.02)
    # The arm reports (roughly) what it was told; the link is really offset.
    assert np.abs(arm.read_joint_positions()[[0, 4]] - q[[0, 4]]).max() < np.deg2rad(0.5)
    assert np.allclose(sim.true_joint_positions()[[0, 4]] - q[[0, 4]], err.offsets[[0, 4]], atol=np.deg2rad(0.5))


def test_sample_arm_errors_magnitudes():
    e = sample_arm_errors(np.random.default_rng(0), (1.0, 3.0), (1.0, 2.0))
    mag = np.rad2deg(np.abs(e.offsets[:5]))
    assert np.all((mag >= 1.0) & (mag <= 3.0)) and e.offsets[5] == 0.0
    assert np.all(np.rad2deg(e.horn_play[:5]) >= 1.0) and e.horn_play[5] == 0.0


def test_direction_tracker_hysteresis():
    t = DirectionTracker(eps=0.01)
    base = np.zeros(N_JOINTS)
    for x in (0.0, 0.02, 0.05):
        s = t.update(base + x)
    assert s[0] == 1.0
    s = t.update(base + 0.045)  # small dip inside the hysteresis band
    assert s[0] == 1.0
    s = t.update(base + 0.03)
    assert s[0] == -1.0


class _Recorder(MiscalibratedRobot):
    def __init__(self) -> None:
        self.written: list[np.ndarray] = []

    def write_joint_targets(self, q):
        self.written.append(np.asarray(q))

    def read_joint_positions(self):
        return self.written[-1]


def test_calibrated_robot_applies_offset_and_backlash_inverse():
    off = np.array([0.01, 0.02, 0, 0, 0, 0.0])
    play = np.array([0.005, 0, 0, 0, 0, 0.0])
    inner = _Recorder()
    rob = CalibratedRobot(inner, CalibResult(off, play, 0.0))
    rob.write_joint_targets(np.zeros(N_JOINTS))
    rob.write_joint_targets(np.full(N_JOINTS, 0.1))  # moving up: command beyond by the half play
    assert np.isclose(inner.written[-1][0], 0.1 - 0.01 + 0.005)
    assert np.allclose(rob.read_joint_positions(), 0.1)
    rob.write_joint_targets(np.full(N_JOINTS, 0.05))  # moving down
    assert np.isclose(inner.written[-1][0], 0.05 - 0.01 - 0.005)


def test_calibration_recovers_offsets_and_reduces_tip_error():
    env = make_edge_env()
    arm = make_arm(3, (2.0, 3.0), (0.0, 0.0), randomize=False)
    fixes = calibrate(env, arm)
    err = np.rad2deg(np.abs(fixes.calib_offsets.offsets[:5] - arm.errors.offsets[:5]))
    # Nominal servos sag a little under gravity (P-only), which the fit absorbs into
    # the pitch offsets; pan and roll are gravity-free and must come out accurately.
    assert err[0] < 0.4 and err[4] < 0.6, err
    assert err.max() < 1.5, err
    assert fixes.calib_full.rms_mm < 3.0
    refit = fit_calibration(env.kin, fixes.data, env.camera, fit_play=False)
    assert np.allclose(refit.offsets, fixes.calib_full.offsets, atol=np.deg2rad(1.0))


def test_gapnet_learns_context_dependent_residual():
    # Synthetic operator: residual = A(q) @ c, with c the per-"arm" context.
    rng = np.random.default_rng(0)
    n_arms, m = 120, 20
    ctx = rng.normal(size=(n_arms, 4))
    rows_c, rows_q, rows_y = [], [], []
    for c in ctx:
        q = rng.uniform(-1, 1, (m, 10))
        y = np.stack([np.sin(q[:, 0]) * c[0] + q[:, 1] * c[1], np.cos(q[:, 2]) * c[2], q[:, 3] * c[3]], 1) * 0.01
        rows_c.append(np.repeat(c[None], m, 0))
        rows_q.append(q)
        rows_y.append(y)
    c_all, q_all, y_all = (np.concatenate(r) for r in (rows_c, rows_q, rows_y))
    net = GapNet(4, 10, width=32, basis=8)
    baseline = float(np.sqrt(np.mean(np.sum(y_all**2, -1)))) * 1e3
    net.fit(c_all, q_all, y_all, epochs=60, batch=128, lr=5e-3)
    assert net.rmse_mm(c_all, q_all, y_all) < 0.3 * baseline


def test_gapnet_save_load_roundtrip(tmp_path):
    net = GapNet(6, 10, width=16, basis=4, seed=1)
    path = tmp_path / "m.npz"
    net.save(path)
    loaded = GapNet.load(path)
    c, q = np.ones(6), np.linspace(-1, 1, 10)
    assert np.allclose(net.predict(c, q), loaded.predict(c, q))


def test_detect_red_blob():
    img = np.full((40, 60, 3), 230, dtype=np.uint8)
    img[10:20, 30:40] = [200, 30, 30]
    f = detect_red_blob(img)
    assert f is not None and abs(f.u - 34.5) < 1e-6 and abs(f.v - 14.5) < 1e-6 and abs(f.size - 10) < 1e-6
    assert detect_red_blob(np.full((40, 60, 3), 230, dtype=np.uint8)) is None


def _can_render() -> bool:
    try:
        import mujoco

        m = mujoco.MjModel.from_xml_string("<mujoco/>")
        mujoco.Renderer(m, 8, 8).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _can_render(), reason="no OpenGL context for offscreen rendering")
def test_visual_servo_fixes_miscalibrated_pick():
    env = make_edge_env(with_wrist_camera=True)
    arm = make_arm(0)  # an arm the open-loop policy misses (see results/edge_cases.json)
    fixes = calibrate(env, arm)
    open_loop = run_edge_episode(env, arm, 1000, "none", False, fixes, None)
    servo = run_edge_episode(env, arm, 1000, "none", True, fixes, None)
    assert servo["vs_final_px"] < 2.0
    assert servo["grasp_xy_err_mm"] < 0.5 * open_loop["grasp_xy_err_mm"]
    assert servo["lifted"]
