"""System identification of servo parameters from step-response logs.

A log is what the hardware can actually give us: the goal positions we sent
and the encoder positions we read back, at the bus rate. :func:`fit_servo`
finds the :class:`ServoParams` (``kp``, ``kd``, ``latency``) for which the
MuJoCo twin reproduces the logs best:

1. coarse grid over (kp, kd, latency) to avoid local minima created by
   quantisation/deadband (the cost is piecewise constant at small scales),
2. Nelder-Mead refinement of (log kp, log kd) at the best few latencies.

The same function consumes logs recorded on the real arm
(``scripts/record_step_response.py --port ...``) or synthetic logs generated
in sim with known parameters, which is how it is tested.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .robot import JOINT_NAMES, N_JOINTS
from .servo import NOMINAL, ServoParams
from .sim import ARM_XML, SimRobot, load_model


@dataclass
class StepLog:
    """One step-response experiment on a single joint."""

    joint: int
    t: NDArray[np.float64]
    """Sample times [s], starting at 0, at the bus/control rate."""
    q_cmd: NDArray[np.float64]
    """Goal position sent for ``joint`` at each sample [rad]."""
    q_meas: NDArray[np.float64]
    """Encoder reading of ``joint`` at each sample [rad]."""
    q0: NDArray[np.float64]
    """Full 6-joint pose held at the start (other joints stay there)."""

    def to_json(self) -> dict[str, object]:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict[str, object]) -> StepLog:
        return cls(
            joint=int(d["joint"]),  # type: ignore[call-overload]
            t=np.asarray(d["t"], float),
            q_cmd=np.asarray(d["q_cmd"], float),
            q_meas=np.asarray(d["q_meas"], float),
            q0=np.asarray(d["q0"], float),
        )


def save_logs(logs: Sequence[StepLog], path: Path) -> None:
    path.write_text(json.dumps([lg.to_json() for lg in logs]))


def load_logs(path: Path) -> list[StepLog]:
    return [StepLog.from_json(d) for d in json.loads(path.read_text())]


def step_profile(
    joint: int, q0: NDArray[np.float64], amplitude: float, duration: float = 0.8, rate: float = 100.0,
    t_step: float = 0.1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample times and goal trajectory for a step of ``amplitude`` at ``t_step``."""
    t = np.arange(0.0, duration, 1.0 / rate)
    q_cmd = np.where(t >= t_step, q0[joint] + amplitude, q0[joint])
    return t, q_cmd


def run_step(robot: SimRobot, joint: int, t: NDArray[np.float64], q_cmd: NDArray[np.float64],
             q0: NDArray[np.float64]) -> NDArray[np.float64]:
    """Replay a goal trajectory on ``robot`` and return the encoder readings."""
    robot.reset(q0)
    out = np.empty_like(t)
    target = np.array(q0, dtype=np.float64)
    dt = float(t[1] - t[0])
    for i in range(len(t)):
        out[i] = robot.read_joint_positions()[joint]
        target[joint] = q_cmd[i]
        robot.write_joint_targets(target)
        robot.wait(dt)
    return out


class StepSimulator:
    """Reusable arm-only twin for fast repeated rollouts during fitting."""

    def __init__(self, base: ServoParams = NOMINAL, model: mujoco.MjModel | None = None) -> None:
        self.robot = SimRobot(model=model if model is not None else load_model(ARM_XML))
        self.base = base

    def simulate(self, params: ServoParams, log: StepLog) -> NDArray[np.float64]:
        servos = [self.base] * N_JOINTS
        servos[log.joint] = params
        self.robot.set_servo_params(servos)
        return run_step(self.robot, log.joint, log.t, log.q_cmd, log.q0)

    def cost(self, params: ServoParams, logs: Sequence[StepLog]) -> float:
        err = [self.simulate(params, lg) - lg.q_meas for lg in logs]
        return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


@dataclass
class FitResult:
    params: ServoParams
    rmse: float
    """Root-mean-square tracking error of the fitted twin [rad]."""
    evaluations: int
    history: list[tuple[float, float, float, float]] = field(default_factory=list)
    """(kp, kd, latency, rmse) of every grid point (for plotting)."""


def fit_servo(
    logs: Sequence[StepLog],
    base: ServoParams = NOMINAL,
    kp_grid: Sequence[float] = (10.0, 20.0, 35.0, 60.0),
    kd_grid: Sequence[float] = (0.2, 0.5, 1.0, 2.0),
    latency_grid: Sequence[float] = tuple(np.arange(0.0, 0.041, 0.004)),
    refine_top: int = 3,
    maxiter: int = 60,
    sim: StepSimulator | None = None,
) -> FitResult:
    """Fit kp, kd and latency of one joint's servo to step-response logs.

    Torque limit, speed limit, deadband and backlash are held at ``base``;
    they can be fitted the same way but need richer excitation (large and
    reversing steps) than a quick test should require.
    """
    sim = sim or StepSimulator(base)
    evals = 0
    history: list[tuple[float, float, float, float]] = []

    def cost(kp: float, kd: float, lat: float) -> float:
        nonlocal evals
        evals += 1
        return sim.cost(base.with_(kp=kp, kd=kd, latency=lat), logs)

    for kp, kd, lat in itertools.product(kp_grid, kd_grid, latency_grid):
        history.append((kp, kd, lat, cost(kp, kd, lat)))
    history.sort(key=lambda h: h[3])

    best = (history[0][0], history[0][1], history[0][2], history[0][3])
    tried: set[float] = set()
    for kp0, kd0, lat0, _ in history:
        if len(tried) >= refine_top:
            break
        if lat0 in tried:
            continue
        tried.add(lat0)

        def f(x: NDArray[np.float64], lat: float = lat0) -> float:
            return cost(float(np.exp(x[0])), float(np.exp(x[1])), lat)

        res = minimize(f, x0=np.log([kp0, kd0]), method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6, "initial_simplex": None})
        if res.fun < best[3]:
            best = (float(np.exp(res.x[0])), float(np.exp(res.x[1])), lat0, float(res.fun))

    # Latency is only resolvable to one physics step: hill-climb it in steps
    # of dt with kp/kd fixed, then re-polish kp/kd once if it moved.
    dt = sim.robot.dt
    lat_start = best[2]
    improved = True
    while improved:
        improved = False
        for lat in (best[2] - dt, best[2] + dt):
            if lat >= 0:
                c = cost(best[0], best[1], lat)
                if c < best[3] - 1e-9:
                    best, improved = (best[0], best[1], lat, c), True
                    break
    if best[2] != lat_start:
        res = minimize(lambda x: cost(float(np.exp(x[0])), float(np.exp(x[1])), best[2]),
                       x0=np.log([best[0], best[1]]), method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6})
        if res.fun < best[3]:
            best = (float(np.exp(res.x[0])), float(np.exp(res.x[1])), best[2], float(res.fun))

    params = base.with_(kp=best[0], kd=best[1], latency=best[2])
    return FitResult(params=params, rmse=best[3], evaluations=evals, history=history)


def synthetic_logs(
    true: ServoParams,
    joint: int = JOINT_NAMES.index("elbow_flex"),
    amplitudes: Sequence[float] = (0.06, -0.12),
    q0: NDArray[np.float64] | None = None,
    noise_ticks: float = 0.0,
    rng: np.random.Generator | None = None,
    duration: float = 0.8,
    rate: float = 100.0,
    sim: StepSimulator | None = None,
) -> list[StepLog]:
    """Generate step logs from a twin with known parameters (for testing)."""
    rng = rng or np.random.default_rng(0)
    sim = sim or StepSimulator()
    q0 = np.array([0.0, -0.6, 0.6, 0.3, 0.0, 0.3]) if q0 is None else q0
    logs = []
    for amp in amplitudes:
        t, q_cmd = step_profile(joint, q0, amp, duration=duration, rate=rate)
        lg = StepLog(joint=joint, t=t, q_cmd=q_cmd, q_meas=np.zeros_like(t), q0=q0.copy())
        meas = sim.simulate(true, lg)
        if noise_ticks > 0:
            meas = meas + np.rint(rng.normal(0, noise_ticks, meas.shape)) * (2 * np.pi / 4096)
        lg.q_meas = meas
        logs.append(lg)
    return logs
