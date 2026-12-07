"""CLI entry point for IT Hackathon 2026 fabric nesting solver.

Usage:
    python solve.py input.json output.json [--time-limit 95]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from checker import check_solution
from nesting.packer import solve_instance


def main() -> int:
    parser = argparse.ArgumentParser(description="2D Irregular Garment Nesting Solver")
    parser.add_argument("input_json", help="Path to input JSON file")
    parser.add_argument("output_json", help="Path to output JSON file")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=95.0,
        help="Soft wall-clock budget in seconds (default: 95.0, hard limit is 120s)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(args.input_json, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    output_data = solve_instance(input_data, time_limit=args.time_limit, seed=args.seed)

    # Final independent exact vector geometry check before writing output
    res = check_solution(input_data, output_data)
    if not res["valid"]:
        # Defensive fallback: strip sets from highest set_id down until valid (or empty)
        placements = output_data.get("placements", [])
        set_ids = sorted({p["set_id"] for p in placements if isinstance(p.get("set_id"), int)}, reverse=True)
        for drop_sid in set_ids:
            placements = [p for p in placements if p.get("set_id") != drop_sid]
            cand = {"placements": placements}
            chk = check_solution(input_data, cand)
            if chk["valid"]:
                output_data = cand
                res = chk
                break
        if not res["valid"]:
            output_data = {"placements": []}
            res = check_solution(input_data, output_data)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, separators=(",", ":"))

    elapsed = time.perf_counter() - t0
    if not args.quiet:
        print(
            f"Solved {args.input_json}: valid={res['valid']} n={res['n']} "
            f"WA={res['WA']:.2f} util={res['utilization']*100:.2f}% time={elapsed:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
