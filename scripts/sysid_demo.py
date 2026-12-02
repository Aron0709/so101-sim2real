"""Validate system identification: recover known servo params from synthetic logs.

For several randomly drawn "true" servos, generate step-response logs in sim
(with optional encoder noise), fit kp/kd/latency, and report the errors.
Writes results/sysid.json.  Fit real logs instead with:
    python scripts/sysid_demo.py --logs my_logs.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402

from so101_sim2real.servo import NOMINAL  # noqa: E402
from so101_sim2real.sysid import StepSimulator, fit_servo, load_logs, synthetic_logs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--noise-ticks", type=float, default=1.0)
    ap.add_argument("--logs", type=Path, help="fit recorded logs instead of synthetic ones")
    ap.add_argument("--out", type=Path, default=Path("results/sysid.json"))
    args = ap.parse_args()
    sim = StepSimulator()

    if args.logs:
        fit = fit_servo(load_logs(args.logs), sim=sim)
        print(fit.params, f"rmse={fit.rmse:.5f} rad")
        return

    rng = np.random.default_rng(42)
    rows = []
    for k in range(args.trials):
        true = NOMINAL.with_(kp=float(rng.uniform(15, 45)), kd=float(rng.uniform(0.3, 1.5)),
                             latency=float(rng.choice(np.arange(0.0, 0.032, 0.002))))
        logs = synthetic_logs(true, sim=sim, noise_ticks=args.noise_ticks, rng=rng)
        t0 = time.time()
        fit = fit_servo(logs, sim=sim)
        p = fit.params
        row = {
            "true": {"kp": true.kp, "kd": true.kd, "latency": true.latency},
            "fit": {"kp": p.kp, "kd": p.kd, "latency": p.latency},
            "kp_err_pct": 100 * abs(p.kp - true.kp) / true.kp,
            "kd_err_pct": 100 * abs(p.kd - true.kd) / true.kd,
            "latency_err_ms": 1000 * abs(p.latency - true.latency),
            "rmse_rad": fit.rmse,
            "evaluations": fit.evaluations,
            "seconds": time.time() - t0,
        }
        rows.append(row)
        print(f"trial {k}: kp {true.kp:5.1f}->{p.kp:5.1f}  kd {true.kd:.2f}->{p.kd:.2f}  "
              f"lat {1000 * true.latency:4.0f}->{1000 * p.latency:4.0f} ms  rmse {fit.rmse:.4f} rad")
    summary = {
        "noise_ticks": args.noise_ticks,
        "median_kp_err_pct": float(np.median([r["kp_err_pct"] for r in rows])),
        "max_kp_err_pct": float(np.max([r["kp_err_pct"] for r in rows])),
        "median_kd_err_pct": float(np.median([r["kd_err_pct"] for r in rows])),
        "max_kd_err_pct": float(np.max([r["kd_err_pct"] for r in rows])),
        "max_latency_err_ms": float(np.max([r["latency_err_ms"] for r in rows])),
    }
    print(json.dumps(summary, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "trials": rows}, indent=1))


if __name__ == "__main__":
    main()
