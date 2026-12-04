"""Collect data from randomised "real" arms and train the GapNet residual model.

Usage:
    python scripts/train_gapnet.py --arms 400 --queries 40 --workers 2
    python scripts/train_gapnet.py --reuse-data   # retrain only
Writes data/gapnet_data.npz (not committed), results/gapnet_model.npz and
results/gapnet_training.json. Training arms use seeds 10000+, evaluation arms 0..N,
so the evaluation never sees a training arm.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402

from so101_sim2real.edge_eval import EdgeEnv, calibrate, collect_queries, install, make_arm, make_edge_env  # noqa: E402
from so101_sim2real.gapnet import GapNet, query_features  # noqa: E402

TRAIN_SEED0 = 10_000
_ENV: EdgeEnv | None = None


def _arm_data(args: tuple[int, int]) -> dict[str, np.ndarray]:
    global _ENV
    if _ENV is None:
        _ENV = make_edge_env()
    env = _ENV
    seed, m = args
    arm = make_arm(seed)
    fixes = calibrate(env, arm)
    robot = install(env, arm, clear_workspace=True)
    q = collect_queries(env, robot, np.random.default_rng([seed, 606]), m)
    pred = np.array([env.kin.fk(qc)[0] for qc in q["q_cmd"]])
    return {
        "ctx": fixes.context,
        "query": query_features(q["q_cmd"], q["sign"]),
        "target": q["obs_tip"] - pred,
        "target_true": q["true_tip"] - pred,
    }


def build(seeds: list[int], m: int, workers: int) -> dict[str, np.ndarray]:
    with get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_arm_data, [(s, m) for s in seeds], chunksize=2)
    return {
        "ctx": np.concatenate([np.repeat(r["ctx"][None], len(r["query"]), 0) for r in rows]),
        "query": np.concatenate([r["query"] for r in rows]),
        "target": np.concatenate([r["target"] for r in rows]),
        "target_true": np.concatenate([r["target_true"] for r in rows]),
        "arm": np.concatenate([np.full(len(r["query"]), s) for s, r in zip(seeds, rows, strict=True)]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=int, default=300)
    ap.add_argument("--val-arms", type=int, default=40)
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--data", type=Path, default=Path("data/gapnet_data.npz"))
    ap.add_argument("--reuse-data", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/gapnet_model.npz"))
    args = ap.parse_args()

    t0 = time.time()
    if args.reuse_data and args.data.exists():
        z = np.load(args.data)
        train = {k[6:]: z[k] for k in z.files if k.startswith("train_")}
        val = {k[4:]: z[k] for k in z.files if k.startswith("val_")}
    else:
        train = build(list(range(TRAIN_SEED0, TRAIN_SEED0 + args.arms)), args.queries, args.workers)
        val = build(list(range(TRAIN_SEED0 + 5000, TRAIN_SEED0 + 5000 + args.val_arms)), args.queries, args.workers)
        args.data.parent.mkdir(parents=True, exist_ok=True)
        arrays = {**{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in val.items()}}
        np.savez_compressed(args.data, **arrays)  # type: ignore[arg-type]
    t_data = time.time() - t0
    print(f"data: {len(train['query'])} train / {len(val['query'])} val rows in {t_data:.0f} s")

    net = GapNet(train["ctx"].shape[1], train["query"].shape[1])
    t1 = time.time()
    log = net.fit(train["ctx"], train["query"], train["target"], epochs=args.epochs,
                  weight_decay=args.weight_decay, val=(val["ctx"], val["query"], val["target_true"]), log_every=25)
    t_train = time.time() - t1
    for row in log:
        print(row)
    zero = float(np.sqrt(np.mean(np.sum(val["target_true"] ** 2, -1)))) * 1e3
    final = {
        "train_arms": int(len(np.unique(train["arm"]))),
        "val_arms": int(len(np.unique(val["arm"]))),
        "queries_per_arm": int(len(train["query"]) // len(np.unique(train["arm"]))),
        "data_reused": bool(args.reuse_data),
        "train_rows": int(len(train["query"])),
        "epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "val_rmse_mm_no_model": zero,
        "val_rmse_mm": net.rmse_mm(val["ctx"], val["query"], val["target_true"]),
        "train_rmse_mm": net.rmse_mm(train["ctx"], train["query"], train["target"]),
        "data_seconds": t_data,
        "train_seconds": t_train,
        "log": log,
    }
    print(json.dumps({k: v for k, v in final.items() if k != "log"}, indent=1))
    net.save(args.out)
    args.out.with_name("gapnet_training.json").write_text(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
