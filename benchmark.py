"""Parallel batch benchmark script for the 50-file subset or full 1000-file dataset.

Usage:
    python benchmark.py --subset results/subset_50.json --workers 8 --time-limit 60
    python benchmark.py --all --workers 10 --time-limit 60
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from checker import check_solution
from nesting.packer import compute_upper_bound, solve_instance


def _worker_solve(args: tuple[str, float, int]) -> dict[str, Any]:
    fpath, time_limit, seed = args
    fname = os.path.basename(fpath)
    t0 = time.perf_counter()
    with open(fpath, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    n_upper, a_set, _ = compute_upper_bound(input_data)
    output_data = solve_instance(input_data, time_limit=time_limit, seed=seed)
    res = check_solution(input_data, output_data)
    elapsed = time.perf_counter() - t0

    return {
        "file": fname,
        "valid": bool(res["valid"]),
        "n": int(res["n"]),
        "n_upper": int(n_upper),
        "WA": float(res["WA"]),
        "A_set": float(a_set),
        "utilization": float(res["utilization"]),
        "time_sec": round(elapsed, 3),
        "errors": res["errors"][:3],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark nesting solver across dataset")
    parser.add_argument("--subset", type=str, default=None, help="JSON list of filenames to test")
    parser.add_argument("--all", action="store_true", help="Run on all files in data/ITHackathon/train/")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    parser.add_argument("--time-limit", type=float, default=60.0, help="Per-file time limit in seconds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--tag", type=str, default="bench", help="Output filename tag under results/")
    args = parser.parse_args()

    train_dir = os.path.join("data", "ITHackathon", "train")
    if args.subset:
        with open(args.subset, "r", encoding="utf-8") as f:
            names = json.load(f)
        files = [os.path.join(train_dir, name) for name in names]
    else:
        files = sorted(glob.glob(os.path.join(train_dir, "set_*.json")))

    if not files:
        print("No input files found.", file=sys.stderr)
        return 1

    os.makedirs("results", exist_ok=True)
    t_wall0 = time.perf_counter()
    tasks = [(fp, args.time_limit, args.seed) for fp in files]
    rows: list[dict[str, Any]] = []
    done = 0
    invalid_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_worker_solve, t) for t in tasks]
        for fut in as_completed(futures):
            r = fut.result()
            rows.append(r)
            done += 1
            if not r["valid"]:
                invalid_count += 1
            if done % 25 == 0 or done == len(tasks):
                utils = [x["utilization"] for x in rows]
                times = [x["time_sec"] for x in rows]
                print(
                    f"[{done}/{len(tasks)}] valid={done - invalid_count}/{done} "
                    f"mean_util={np.mean(utils)*100:.2f}% mean_t={np.mean(times):.2f}s "
                    f"max_t={np.max(times):.2f}s wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )

    rows.sort(key=lambda r: r["file"])
    csv_path = os.path.join("results", f"{args.tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "valid", "n", "n_upper", "WA", "A_set", "utilization", "time_sec"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    ns = np.array([r["n"] for r in rows], dtype=np.float64)
    n_ups = np.array([r["n_upper"] for r in rows], dtype=np.float64)
    was = np.array([r["WA"] for r in rows], dtype=np.float64)
    utils = np.array([r["utilization"] for r in rows], dtype=np.float64)
    times = np.array([r["time_sec"] for r in rows], dtype=np.float64)

    summary = {
        "total_files": len(rows),
        "valid_files": int(sum(1 for r in rows if r["valid"])),
        "invalid_files": int(invalid_count),
        "timeouts_over_120s": int(sum(1 for r in rows if r["time_sec"] > 120.0)),
        "total_n": int(ns.sum()),
        "total_n_upper": int(n_ups.sum()),
        "n_over_n_upper_pct": round(float(ns.sum() / max(1.0, n_ups.sum()) * 100.0), 2),
        "mean_n": round(float(ns.mean()), 2),
        "total_WA_mm2": round(float(was.sum()), 2),
        "mean_WA_mm2": round(float(was.mean()), 2),
        "mean_utilization_pct": round(float(utils.mean() * 100.0), 2),
        "median_utilization_pct": round(float(np.median(utils) * 100.0), 2),
        "min_utilization_pct": round(float(utils.min() * 100.0), 2),
        "max_utilization_pct": round(float(utils.max() * 100.0), 2),
        "mean_time_sec": round(float(times.mean()), 2),
        "median_time_sec": round(float(np.median(times)), 2),
        "p95_time_sec": round(float(np.percentile(times, 95)), 2),
        "max_time_sec": round(float(times.max()), 2),
        "wall_time_sec": round(time.perf_counter() - t_wall0, 2),
        "errors_sample": [r for r in rows if not r["valid"]][:5],
    }

    summary_path = os.path.join("results", f"{args.tag}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if invalid_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
