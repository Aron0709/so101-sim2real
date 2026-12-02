"""Evaluate the scripted pick-and-place under nominal vs. randomised dynamics.

Usage:
    python scripts/evaluate_robustness.py --episodes 100 --workers 2
Writes results/robustness.json (per-episode records + summary).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402

from so101_sim2real.evaluation import EpisodeSpec, make_env, run_episode  # noqa: E402

CONDITIONS: dict[str, dict[str, object]] = {
    "nominal": {"randomize": False, "closed_loop": True},
    "nominal_open_loop": {"randomize": False, "closed_loop": False},
    "randomized": {"randomize": True, "closed_loop": True},
    "randomized_open_loop": {"randomize": True, "closed_loop": False},
    "randomized_perception_5mm": {"randomize": True, "closed_loop": True, "perception_noise": 0.005},
}

_ENV = None


def _worker(args: tuple[str, int]) -> dict[str, object]:
    global _ENV
    if _ENV is None:
        _ENV = make_env()
    robot, kin, rnd = _ENV
    name, seed = args
    spec = EpisodeSpec(seed=seed, **CONDITIONS[name])  # type: ignore[arg-type]
    res, dr = run_episode(robot, kin, rnd, spec)
    return {
        "condition": name,
        "seed": seed,
        "success": bool(res.success),
        "lifted": bool(res.lifted),
        "ik_ok": bool(res.ik_ok),
        "dist_to_bowl": res.dist_to_bowl,
        "cube_final": res.cube_final.tolist(),
        **res.info,
        **{f"dr_{k}": v for k, v in dr.summary.items()},
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--out", type=Path, default=Path("results/robustness.json"))
    args = ap.parse_args()

    jobs = [(c, s) for c in args.conditions for s in range(args.episodes)]
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        records = pool.map(_worker, jobs, chunksize=4)
    elapsed = time.time() - t0

    summary = {}
    for c in args.conditions:
        rs = [r for r in records if r["condition"] == c]
        k = sum(bool(r["success"]) for r in rs)
        lo, hi = wilson(k, len(rs))
        summary[c] = {
            "episodes": len(rs),
            "successes": k,
            "success_rate": k / len(rs),
            "ci95": [lo, hi],
            "lift_rate": sum(bool(r["lifted"]) for r in rs) / len(rs),
            "median_dist_to_bowl_mm": float(np.median([r["dist_to_bowl"] for r in rs]) * 1000),
        }
        print(f"{c:28s} {k:3d}/{len(rs)} = {k / len(rs):.0%}  (95% CI {lo:.0%}-{hi:.0%})"
              f"  lifted {summary[c]['lift_rate']:.0%}")
    print(f"{len(jobs)} episodes in {elapsed:.0f} s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "elapsed_s": elapsed, "episodes": records}, indent=1))


if __name__ == "__main__":
    main()
