
from so101_sim2real.servo import NOMINAL
from so101_sim2real.sysid import StepSimulator, fit_servo, synthetic_logs


def test_sysid_recovers_known_params():
    sim = StepSimulator()
    true = NOMINAL.with_(kp=22.0, kd=0.9, latency=0.016)
    logs = synthetic_logs(true, sim=sim, amplitudes=(0.06, -0.12), duration=0.5)
    fit = fit_servo(logs, kp_grid=(15.0, 30.0), kd_grid=(0.5, 1.2), latency_grid=(0.0, 0.01, 0.02, 0.03),
                    refine_top=1, maxiter=40, sim=sim)
    p = fit.params
    assert abs(p.kp - 22.0) / 22.0 < 0.15
    assert abs(p.kd - 0.9) / 0.9 < 0.3
    assert abs(p.latency - 0.016) <= 0.0041
    assert fit.rmse < 0.003
