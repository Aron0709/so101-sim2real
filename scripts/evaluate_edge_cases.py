"""Edge-case evaluation: miscalibrated arms with play vs. calibration, GapNet and visual servoing.

Usage:
    python scripts/evaluate_edge_cases.py sweep --arms 20 --workers 2   # results/edge_sweep.json
    python scripts/evaluate_edge_cases.py main  --arms 50 --trials 3 --workers 2   # results/edge_cases.json
    # or in parts (e.g. before the GapNet model exists), then merge:
    python scripts/evaluate_edge_cases.py main --only gapnet gapnet+vs --out results/edge_gapnet.json
    python scripts/evaluate_edge_cases.py merge --inputs results/edge_part1.json results/edge_gapnet.json \
        --exclude 0:gapnet 0:gapnet+vs --out results/edge_cases_final.json

``sweep`` measures, without any fix, how tool error and pick success grow with
the offset and play magnitudes. ``main`` draws 50 random "real" arms (offsets
1-3 deg with random sign, play 1-3 deg, domain-randomised servos/friction) and
runs every fix on the same arms and cube poses.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402

from so101_sim2real.edge_eval import (  # noqa: E402
    CORRECTIONS,
    EdgeEnv,
    calibrate,
    make_arm,
    make_edge_env,
    run_edge_episode,
    static_tip_errors,
)
from so101_sim2real.gapnet import GapNet  # noqa: E402

MODEL = Path("results/gapnet_model.npz")
_ENV: EdgeEnv | None = None
_NET: GapNet | None = None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


def _env(wrist: bool) -> EdgeEnv:
    global _ENV, _NET
    if _ENV is None:
        _ENV = make_edge_env(with_wrist_camera=wrist)
        if MODEL.exists():
            _NET = GapNet.load(MODEL)
    return _ENV


# ---------------------------------------------------------------------- sweep
def _sweep_job(args: tuple[float, float, int, int]) -> dict[str, Any]:
    off, play, seed, trials = args
    env = _env(False)
    arm = make_arm(seed, (off, off), (play, play))
    tip = static_tip_errors(env, arm, "none", None, None, n=8)
    eps = [run_edge_episode(env, arm, 1000 + t, "none", False, None, None) for t in range(trials)]
    return {
        "offset_deg": off,
        "play_deg": play,
        "arm": seed,
        "tip_err_mm": (np.linalg.norm(tip, axis=1) * 1e3).tolist(),
        "episodes": eps,
    }


def sweep(args: argparse.Namespace) -> None:
    grid = [(o, p) for o in (0.0, 1.0, 2.0, 3.0) for p in (0.0, 1.0, 2.0, 3.0)]
    jobs = [(o, p, s, args.trials) for o, p in grid for s in range(args.arms)]
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_sweep_job, jobs, chunksize=2)
    elapsed = time.time() - t0
    table = []
    for o, p in grid:
        rs = [r for r in rows if r["offset_deg"] == o and r["play_deg"] == p]
        tip = np.concatenate([r["tip_err_mm"] for r in rs])
        eps = [e for r in rs for e in r["episodes"]]
        k = sum(e["success"] for e in eps)
        lifted = sum(e["lifted"] for e in eps)
        cell = {
            "offset_deg": o,
            "play_deg": p,
            "tip_err_median_mm": float(np.median(tip)),
            "tip_err_p90_mm": float(np.percentile(tip, 90)),
            "episodes": len(eps),
            "success": k,
            "success_ci95": wilson(k, len(eps)),
            "lifted": lifted,
            "grasp_xy_err_median_mm": float(np.median([e["grasp_xy_err_mm"] for e in eps])),
        }
        table.append(cell)
        print(f"offset {o:.0f} deg  play {p:.0f} deg  tip err median {cell['tip_err_median_mm']:5.1f} mm "
              f"p90 {cell['tip_err_p90_mm']:5.1f}  pick {lifted:3d}/{len(eps)}  place {k:3d}/{len(eps)}")
    print(f"{len(jobs)} arm jobs in {elapsed:.0f} s")
    out = Path(args.out or "results/edge_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": table, "elapsed_s": elapsed, "arms": rows}, indent=1))


# ----------------------------------------------------------------------- main
CONDITIONS: list[tuple[str, str, bool]] = [
    ("ideal_arm", "none", False),
    *[(c, c, False) for c in CORRECTIONS],
    *[(f"{c}+vs", c, True) for c in CORRECTIONS],
]


def _main_job(args: tuple[int, int, bool, list[str], float]) -> dict[str, Any]:
    seed, trials, use_net, only, z_bias = args
    env = _env(True)
    net = _NET if use_net else None
    arm = make_arm(seed)
    t0 = time.time()
    fixes = calibrate(env, arm)
    t_cal = time.time() - t0
    rec: dict[str, Any] = {
        "arm": seed,
        "true_offsets_deg": np.rad2deg(arm.errors.offsets[:5]).tolist(),
        "true_half_play_deg": np.rad2deg(arm.errors.horn_play[:5] / 2).tolist(),
        "est_offsets_deg": np.rad2deg(fixes.calib_offsets.offsets[:5]).tolist(),
        "est_full_offsets_deg": np.rad2deg(fixes.calib_full.offsets[:5]).tolist(),
        "est_full_half_play_deg": np.rad2deg(fixes.calib_full.half_play[:5]).tolist(),
        "calib_rms_mm": [fixes.calib_offsets.rms_mm, fixes.calib_full.rms_mm],
        "calib_seconds_wall": t_cal,
        "static_tip_err_mm": {},
        "episodes": [],
    }
    ideal = make_arm(seed, (0.0, 0.0), (0.0, 0.0))
    if "ideal_arm" in only:
        rec["static_tip_err_mm"]["ideal_arm"] = (np.linalg.norm(
            static_tip_errors(env, ideal, "none", None, None), axis=1) * 1e3).tolist()
    for c in CORRECTIONS:
        if (c == "gapnet" and net is None) or c not in only:
            continue
        rec["static_tip_err_mm"][c] = (np.linalg.norm(
            static_tip_errors(env, arm, c, fixes, net), axis=1) * 1e3).tolist()
    for name, corr, vs in CONDITIONS:
        if (corr == "gapnet" and net is None) or name not in only:
            continue
        for t in range(trials):
            t1 = time.time()
            a = ideal if name == "ideal_arm" else arm
            ep = run_edge_episode(env, a, 1000 + t, corr, vs, fixes, net, vs_grasp_z_bias=z_bias)
            ep["condition"] = name
            if vs:
                ep["vs_grasp_z_bias"] = z_bias
            ep["wall_s"] = time.time() - t1
            rec["episodes"].append(ep)
    return rec


def main_eval(args: argparse.Namespace) -> None:
    """Runs arms in parallel and appends each finished arm to a .jsonl file, so a long run can be
    resumed (``--resume``) and partial results are never lost. The summary covers every arm in the file."""
    use_net = MODEL.exists()
    if not use_net:
        print(f"{MODEL} not found: skipping GapNet conditions (run scripts/train_gapnet.py)")
    only = args.only or [n for n, _, _ in CONDITIONS]
    out = Path(args.out or "results/edge_cases.json")
    log = out.with_suffix(".jsonl")
    done: set[int] = set()
    if args.resume and log.exists():
        done = {json.loads(line)["arm"] for line in log.read_text().splitlines() if line.strip()}
    elif log.exists():
        log.unlink()
    jobs = [(s, args.trials, use_net, only, args.vs_z_bias) for s in range(args.arms) if s not in done]
    print(f"{len(jobs)} arms to run ({len(done)} already in {log})", flush=True)
    t0 = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.workers) as pool:
        for rec in pool.imap_unordered(_main_job, jobs):
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"arm {rec['arm']} done at {time.time() - t0:.0f} s", flush=True)
    elapsed = time.time() - t0
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: r["arm"])
    print(f"{len(jobs)} arms in {elapsed:.0f} s; summarising {len(rows)} arms")
    summarize(rows, {"this_run": elapsed}, out)


def summarize_jsonl(args: argparse.Namespace) -> None:
    out = Path(args.out or "results/edge_cases.json")
    rows = [json.loads(line) for line in out.with_suffix(".jsonl").read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: r["arm"])
    summarize(rows, {}, out)


def merge_rows(parts: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Merge per-arm records of several runs (same arms, disjoint conditions)."""
    by_arm: dict[int, dict[str, Any]] = {}
    for rows in parts:
        for r in rows:
            if r["arm"] not in by_arm:
                by_arm[r["arm"]] = {**r, "static_tip_err_mm": dict(r["static_tip_err_mm"]),
                                    "episodes": list(r["episodes"])}
            else:
                m = by_arm[r["arm"]]
                assert np.allclose(m["est_offsets_deg"], r["est_offsets_deg"]), "runs disagree on calibration"
                m["static_tip_err_mm"].update(r["static_tip_err_mm"])
                m["episodes"] += r["episodes"]
    return [by_arm[k] for k in sorted(by_arm)]


def summarize(rows: list[dict[str, Any]], elapsed: dict[str, float], out: Path) -> None:
    summary: dict[str, Any] = {}
    present = {e["condition"] for r in rows for e in r["episodes"]}
    names = [n for n, _, _ in CONDITIONS if n in present]
    for name in names:
        eps = [e for r in rows for e in r["episodes"] if e["condition"] == name]
        k = sum(e["success"] for e in eps)
        lifted = sum(e["lifted"] for e in eps)
        gx = np.array([e["grasp_xy_err_mm"] for e in eps])
        summary[name] = {
            "episodes": len(eps),
            "lifted": lifted,
            "lift_rate": lifted / len(eps),
            "lift_ci95": wilson(lifted, len(eps)),
            "success": k,
            "success_rate": k / len(eps),
            "success_ci95": wilson(k, len(eps)),
            "grasp_xy_err_median_mm": float(np.nanmedian(gx)),
            "grasp_xy_err_p90_mm": float(np.nanpercentile(gx, 90)),
            "arms_all_trials_lifted": sum(
                all(e["lifted"] for e in r["episodes"] if e["condition"] == name) for r in rows),
            "unstable": sum(e["unstable"] for e in eps),
            "mean_wall_s": float(np.mean([e["wall_s"] for e in eps])),
        }
        s = summary[name]
        lo, hi = s["lift_ci95"]
        print(f"{name:22s} pick {lifted:3d}/{len(eps)} ({s['lift_rate']:.0%}, CI {lo:.0%}-{hi:.0%})  "
              f"place {k:3d}/{len(eps)} ({s['success_rate']:.0%})  grasp xy err median "
              f"{s['grasp_xy_err_median_mm']:.1f} mm p90 {s['grasp_xy_err_p90_mm']:.1f}")
    static: dict[str, Any] = {}
    keys = [k for k in ["ideal_arm", *CORRECTIONS] if k in rows[0]["static_tip_err_mm"]]
    for key in keys:
        e = np.concatenate([r["static_tip_err_mm"][key] for r in rows])
        static[key] = {"median_mm": float(np.median(e)), "p90_mm": float(np.percentile(e, 90)),
                       "max_mm": float(e.max()), "n": int(len(e))}
        print(f"static tip error {key:15s} median {static[key]['median_mm']:5.1f} mm  p90 "
              f"{static[key]['p90_mm']:5.1f}  max {static[key]['max_mm']:5.1f}")
    off_err = np.array([np.subtract(r["est_offsets_deg"], r["true_offsets_deg"]) for r in rows])
    full_err = np.array([np.subtract(r["est_full_offsets_deg"], r["true_offsets_deg"]) for r in rows])
    calib = {
        "offsets_only_abs_err_deg_median_per_joint": np.median(np.abs(off_err), 0).tolist(),
        "full_abs_err_deg_median_per_joint": np.median(np.abs(full_err), 0).tolist(),
        "rms_mm_median": np.median([r["calib_rms_mm"] for r in rows], 0).tolist(),
        "seconds_wall_median": float(np.median([r["calib_seconds_wall"] for r in rows])),
    }
    print("calibration:", json.dumps(calib))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "static_tip_error": static, "calibration": calib,
                               "elapsed_s": elapsed, "arms": rows}, indent=1))


def merge(args: argparse.Namespace) -> None:
    datas = [json.loads(Path(p).read_text()) for p in args.inputs]
    # --exclude I:COND drops condition COND from input I (e.g. superseded by a later run).
    for item in args.exclude:
        idx, cond = item.split(":", 1)
        for r in datas[int(idx)]["arms"]:
            r["episodes"] = [e for e in r["episodes"] if e["condition"] != cond]
            r["static_tip_err_mm"].pop(cond, None)
    elapsed = {f"part{i}": d["elapsed_s"] for i, d in enumerate(datas)}
    summarize(merge_rows([d["arms"] for d in datas]), elapsed, Path(args.out or "results/edge_cases.json"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "main", "merge", "summarize"])
    ap.add_argument("--arms", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--resume", action="store_true", help="main: skip arms already in the .jsonl log")
    ap.add_argument("--only", nargs="*", default=None, help="main: subset of condition names")
    ap.add_argument("--inputs", nargs="*", default=[], help="merge: JSON files written by 'main'")
    ap.add_argument("--exclude", nargs="*", default=[], help="merge: INPUT_INDEX:CONDITION entries to drop")
    ap.add_argument("--vs-z-bias", type=float, default=-0.004,
                    help="main: grasp-height bias of the visual servo [m] (0 = first version, see README)")
    args = ap.parse_args()
    if args.mode == "sweep":
        sweep(args)
    elif args.mode == "merge":
        merge(args)
    elif args.mode == "summarize":
        summarize_jsonl(args)
    else:
        main_eval(args)


if __name__ == "__main__":
    main()
