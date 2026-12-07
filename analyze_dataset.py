"""Profile the 1000 training files and compute theoretical upper bounds."""

from __future__ import annotations

import glob
import json
import math
import os
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from checker import compute_piece_area


def piece_buffered_area(piece: dict[str, Any], radius: float = 0.4999) -> float:
    """Compute rigorous inscribed 0.5mm-buffered area using Shapely (quad_segs=32)."""
    if "vertices" in piece:
        poly = Polygon(piece["vertices"])
        return float(poly.buffer(radius, quad_segs=32).area)
    r = float(piece["radius"])
    return math.pi * (r + radius) ** 2


def main() -> None:
    files = sorted(glob.glob(os.path.join("data", "ITHackathon", "train", "set_*.json")))
    if not files:
        raise FileNotFoundError("No dataset files found under data/ITHackathon/train/")

    os.makedirs("results", exist_ok=True)
    records = []

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        L = float(data["L"])
        W = float(data["W"])
        pieces = data["pieces"]
        n_types = len(pieces)
        n_pieces = sum(int(p["quantity"]) for p in pieces)
        max_verts = max((len(p["vertices"]) for p in pieces if "vertices" in p), default=0)
        min_verts = min((len(p["vertices"]) for p in pieces if "vertices" in p), default=0)
        n_circles = sum(1 for p in pieces if "radius" in p)

        a_set = sum(int(p["quantity"]) * compute_piece_area(p) for p in pieces)
        a_buf_set = sum(int(p["quantity"]) * piece_buffered_area(p, 0.4999) for p in pieces)

        n_area_max = int(math.floor((L * W) / a_set)) if a_set > 0 else 0
        n_buf_max = int(math.floor(((L + 1.0) * (W + 1.0)) / a_buf_set)) if a_buf_set > 0 else 0
        n_upper = min(n_area_max, n_buf_max)

        records.append({
            "file": os.path.basename(fpath),
            "n_types": n_types,
            "n_pieces": n_pieces,
            "min_verts": min_verts,
            "max_verts": max_verts,
            "n_circles": n_circles,
            "A_set": a_set,
            "A_buf_set": a_buf_set,
            "n_area_max": n_area_max,
            "n_buf_max": n_buf_max,
            "n_upper": n_upper,
        })

    n_uppers = np.array([r["n_upper"] for r in records])
    a_sets = np.array([r["A_set"] for r in records])
    n_pcs = np.array([r["n_pieces"] for r in records])
    n_types = np.array([r["n_types"] for r in records])
    max_v = np.array([r["max_verts"] for r in records])

    # Stratified selection of 50 files sorted by (n_upper, n_pieces, file)
    sorted_recs = sorted(records, key=lambda r: (r["n_upper"], r["n_pieces"], r["file"]))
    indices = np.linspace(0, len(sorted_recs) - 1, 50, dtype=int)
    subset_50 = [sorted_recs[int(i)]["file"] for i in indices]

    summary = {
        "total_files": len(records),
        "n_types_min_max": [int(n_types.min()), int(n_types.max())],
        "n_pieces_min_max_mean": [int(n_pcs.min()), int(n_pcs.max()), round(float(n_pcs.mean()), 2)],
        "max_verts_min_max": [int(max_v.min()), int(max_v.max())],
        "A_set_min_median_max": [round(float(a_sets.min()), 1), round(float(np.median(a_sets)), 1), round(float(a_sets.max()), 1)],
        "n_upper_min_median_mean_max": [
            int(n_uppers.min()),
            float(np.median(n_uppers)),
            round(float(n_uppers.mean()), 2),
            int(n_uppers.max()),
        ],
        "total_n_upper_sum": int(n_uppers.sum()),
    }

    with open("results/dataset_profile.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    with open("results/subset_50.json", "w", encoding="utf-8") as f:
        json.dump(subset_50, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved 50 stratified files to results/subset_50.json (first 5: {subset_50[:5]}, last 5: {subset_50[-5:]})")


if __name__ == "__main__":
    main()
