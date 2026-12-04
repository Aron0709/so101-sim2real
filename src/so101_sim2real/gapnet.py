"""A small learned sim-to-real gap model, in the spirit of NVIDIA's GapONet.

GapONet learns the residual between what the simulator predicts and what the
real robot does, using an operator-network (DeepONet) structure: a *branch*
network encodes context from the specific robot, a *trunk* network encodes the
query, and the output is their inner product. Here, at a much smaller scale:

* **Branch input**: the 24 marker measurements of the calibration routine
  (:mod:`so101_sim2real.calibration`), as residuals ``observed - FK(encoder)``.
  This is the arm's "fingerprint"; the network has to infer its offsets/play from it.
* **Trunk input**: the commanded joint angles and the sign of the last commanded
  motion of each joint (the part of the command history that matters for play).
* **Output**: the tool-tip residual ``achieved - FK(commanded)`` [m].

It is trained on many randomised "real" arms (hidden offsets, play, servo and
friction parameters) and evaluated on held-out arms. :class:`GapCorrectedRobot`
uses it to correct every command: solve IK for ``target - predicted residual``.

Pure numpy (MLPs + Adam) so the package keeps its light dependency set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .arm_errors import N_ARM, DirectionTracker
from .calibration import CalibData, MarkerGeometry, predicted_markers
from .kinematics import Kinematics
from .robot import N_JOINTS, Robot

Array = NDArray[np.float64]
SCALE = 100.0
"""Residuals are learned in centimetres."""


# ------------------------------------------------------------------ features
def context_features(kin: Kinematics, calib: CalibData) -> Array:
    """Flattened marker residuals of the calibration routine, in cm."""
    markers = MarkerGeometry(kin.model)
    pred = predicted_markers(kin, markers, calib.q_rep)
    return np.asarray(((calib.obs - pred) * SCALE).ravel(), dtype=np.float64)


def query_features(q_cmd: Array, sign: Array) -> Array:
    q_cmd = np.atleast_2d(q_cmd)
    sign = np.atleast_2d(sign)
    return np.concatenate([q_cmd[:, :N_ARM], sign[:, :N_ARM]], axis=1)


# ----------------------------------------------------------------------- MLP
class MLP:
    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        self.W = [rng.normal(0.0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._cache: list[Array] = []

    def params(self) -> list[Array]:
        return [*self.W, *self.b]

    def forward(self, x: Array) -> Array:
        self._cache = [x]
        h = x
        for i, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
            self._cache.append(h)
        return h

    def backward(self, g: Array) -> list[Array]:
        gw: list[Array] = [np.empty(0)] * len(self.W)
        gb: list[Array] = [np.empty(0)] * len(self.W)
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (1.0 - self._cache[i + 1] ** 2)
            gw[i] = self._cache[i].T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return [*gw, *gb]


@dataclass
class Normalizer:
    mean: Array
    std: Array

    @staticmethod
    def fit(x: Array) -> Normalizer:
        return Normalizer(x.mean(0), x.std(0) + 1e-6)

    def __call__(self, x: Array) -> Array:
        return np.asarray((x - self.mean) / self.std, dtype=np.float64)


class GapNet:
    """DeepONet-style residual model: out_i = sum_k B_ik(context) * T_k(query) + bias_i."""

    def __init__(self, ctx_dim: int, query_dim: int, width: int = 128, basis: int = 24, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.basis = basis
        self.branch = MLP([ctx_dim, width, width, 3 * basis], rng)
        self.trunk = MLP([query_dim, width, width, basis], rng)
        self.bias = np.zeros(3)
        self.ctx_norm = Normalizer(np.zeros(ctx_dim), np.ones(ctx_dim))
        self.q_norm = Normalizer(np.zeros(query_dim), np.ones(query_dim))

    def _forward(self, ctx: Array, query: Array) -> tuple[Array, Array, Array]:
        b = self.branch.forward(self.ctx_norm(ctx)).reshape(-1, 3, self.basis)
        t = self.trunk.forward(self.q_norm(query))
        return np.einsum("nik,nk->ni", b, t) + self.bias, b, t

    def predict(self, ctx: Array, query: Array) -> Array:
        """Residual [m] for each row; ``ctx`` (n, C) or (C,) broadcast to the queries."""
        query = np.atleast_2d(query)
        ctx = np.broadcast_to(np.atleast_2d(ctx), (len(query), np.atleast_2d(ctx).shape[1]))
        out, _, _ = self._forward(ctx, query)
        return np.asarray(out / SCALE, dtype=np.float64)

    def fit(self, ctx: Array, query: Array, target: Array, epochs: int = 300, batch: int = 256,
            lr: float = 2e-3, weight_decay: float = 1e-5, seed: int = 0,
            val: tuple[Array, Array, Array] | None = None, log_every: int = 50) -> list[dict[str, float]]:
        """Train on rows (ctx, query, target [m]). Returns a log of train/val RMSE [mm]."""
        rng = np.random.default_rng(seed)
        self.ctx_norm = Normalizer.fit(ctx)
        self.q_norm = Normalizer.fit(query)
        y = target * SCALE
        self.bias = y.mean(0)
        params = [*self.branch.params(), *self.trunk.params(), self.bias]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        log: list[dict[str, float]] = []
        n = len(ctx)
        for ep in range(1, epochs + 1):
            lr_ep = lr * 0.5 * (1 + np.cos(np.pi * (ep - 1) / epochs))  # cosine decay
            perm = rng.permutation(n)
            for s in range(0, n, batch):
                idx = perm[s : s + batch]
                out, b, t = self._forward(ctx[idx], query[idx])
                g = 2.0 * (out - y[idx]) / len(idx) / 3.0
                gb = np.einsum("ni,nk->nik", g, t).reshape(len(idx), -1)
                gt = np.einsum("ni,nik->nk", g, b)
                grads = [*self.branch.backward(gb), *self.trunk.backward(gt), g.sum(0)]
                step += 1
                for p, gr, mi, vi in zip(params, grads, m, v, strict=True):
                    gr = gr + weight_decay * p
                    mi *= 0.9
                    mi += 0.1 * gr
                    vi *= 0.999
                    vi += 0.001 * gr * gr
                    p -= lr_ep * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
            if ep % log_every == 0 or ep == epochs:
                row = {"epoch": float(ep), "train_rmse_mm": self.rmse_mm(ctx, query, target)}
                if val is not None:
                    row["val_rmse_mm"] = self.rmse_mm(*val)
                log.append(row)
        return log

    def rmse_mm(self, ctx: Array, query: Array, target: Array) -> float:
        out, _, _ = self._forward(ctx, query)
        return float(np.sqrt(np.mean(np.sum((out / SCALE - target) ** 2, -1)))) * 1e3

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        arrays: dict[str, Array] = {"bias": self.bias, "ctx_mean": self.ctx_norm.mean, "ctx_std": self.ctx_norm.std,
                                    "q_mean": self.q_norm.mean, "q_std": self.q_norm.std}
        for name, net in (("branch", self.branch), ("trunk", self.trunk)):
            for i, (w, b) in enumerate(zip(net.W, net.b, strict=True)):
                arrays[f"{name}_W{i}"] = w
                arrays[f"{name}_b{i}"] = b
        meta = {"basis": self.basis, "width": int(self.trunk.W[0].shape[1]),
                "ctx_dim": int(self.branch.W[0].shape[0]), "query_dim": int(self.trunk.W[0].shape[0])}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)  # type: ignore[arg-type]

    @staticmethod
    def load(path: Path) -> GapNet:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        net = GapNet(meta["ctx_dim"], meta["query_dim"], meta["width"], meta["basis"])
        net.bias = z["bias"]
        net.ctx_norm = Normalizer(z["ctx_mean"], z["ctx_std"])
        net.q_norm = Normalizer(z["q_mean"], z["q_std"])
        for name, mlp in (("branch", net.branch), ("trunk", net.trunk)):
            for i in range(len(mlp.W)):
                mlp.W[i] = z[f"{name}_W{i}"]
                mlp.b[i] = z[f"{name}_b{i}"]
        return net


class GapCorrectedRobot(Robot):
    """Pre-distorts every command so that FK(command) + predicted residual = intended tool position."""

    def __init__(self, inner: Robot, kin: Kinematics, net: GapNet, context: Array, iters: int = 2,
                 direction_eps: float = 0.02) -> None:
        self.inner = inner
        self.kin = kin
        self.net = net
        self.context = context
        self.iters = iters
        # The model was trained on approaches that moved >= 4 deg; with a hair-trigger tracker
        # (first version: 1e-3 rad) the small back-and-forth moves of visual servoing flipped
        # the predicted play every few ticks and the servo never converged. ~1 deg hysteresis
        # is about the size of the play itself.
        self.tracker = DirectionTracker(eps=direction_eps)
        self._delta = np.zeros(N_JOINTS)

    def correct(self, q_des: Array, sign: Array) -> Array:
        p_des, rot = self.kin.fk(q_des)
        approach = rot[:, 0].copy()
        q = np.array(q_des, dtype=np.float64)
        for _ in range(self.iters):
            r = self.net.predict(self.context, query_features(q, sign))[0]
            q = self.kin.ik(p_des - r, approach, q0=q, wrist_roll=float(q_des[4]), gripper=float(q_des[5]),
                            max_iter=25).q
        return q

    def connect(self) -> None:
        self.inner.connect()

    def disconnect(self) -> None:
        self.inner.disconnect()

    def read_joint_positions(self) -> Array:
        return self.inner.read_joint_positions() - self._delta

    def write_joint_targets(self, q: Array) -> None:
        q = np.asarray(q, dtype=np.float64)
        sign = self.tracker.update(q)
        q_cmd = self.correct(q, sign)
        self._delta = q_cmd - q
        self.inner.write_joint_targets(q_cmd)

    def set_torque_enabled(self, enabled: bool) -> None:
        self.inner.set_torque_enabled(enabled)

    def wait(self, dt: float) -> None:
        self.inner.wait(dt)

    @property
    def time(self) -> float:
        return self.inner.time
