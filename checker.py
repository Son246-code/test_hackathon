"""Independent exact vector geometry checker for IT Hackathon 2026.

Implements all validation rules from Section 5 of HACKATHON_BRIEF.md using
IEEE-754 float64 vector geometry directly on the original input polygons and
circles, completely independent of Shapely/Pyclipper approximations.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np

EPS: float = 1e-6
GAP: float = 1.0


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def polygon_area(vertices: np.ndarray) -> float:
    """Compute polygon area using the shoelace formula."""
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_piece_area(piece: dict[str, Any]) -> float:
    """Compute exact area of an input piece (polygon or circle)."""
    if "vertices" in piece:
        verts = np.asarray(piece["vertices"], dtype=np.float64)
        return polygon_area(verts)
    if "radius" in piece:
        r = float(piece["radius"])
        return math.pi * r * r
    raise ValueError(f"Piece {piece.get('id')} has neither 'vertices' nor 'radius'")


def compute_set_area(input_data: dict[str, Any]) -> float:
    """Compute total area A_set of one complete set of pieces."""
    return sum(int(p["quantity"]) * compute_piece_area(p) for p in input_data["pieces"])


def fit_rigid_copy(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, float]:
    """Find best rigid transform (rotation + translation, NO reflection) mapping P -> Q.

    Uses vertex centroids and complex inner product as specified in Section 5.1.
    Returns (Q_hat, max_vertex_error).
    """
    P_mean = P.mean(axis=0)
    Q_mean = Q.mean(axis=0)
    p = P - P_mean
    q = Q - Q_mean

    C = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1]))
    D = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))
    norm = math.hypot(C, D)
    if norm == 0.0:
        return np.empty_like(Q), float("inf")

    cos_t = C / norm
    sin_t = D / norm

    Q_hat = np.empty_like(Q)
    Q_hat[:, 0] = Q_mean[0] + cos_t * p[:, 0] - sin_t * p[:, 1]
    Q_hat[:, 1] = Q_mean[1] + sin_t * p[:, 0] + cos_t * p[:, 1]

    errs = np.hypot(Q[:, 0] - Q_hat[:, 0], Q[:, 1] - Q_hat[:, 1])
    return Q_hat, float(np.max(errs))


def point_in_or_on_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    """Return True if point (px, py) is inside or on the boundary of simple polygon poly."""
    px, py = pt
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    # Check if point lies on any edge within tiny tolerance
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    # Project pt onto each segment
    t = np.where(seg_len_sq > 0.0, ((px - x1) * dx + (py - y1) * dy) / np.where(seg_len_sq > 0.0, seg_len_sq, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    dist_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
    if float(np.min(dist_sq)) <= 1e-18:
        return True

    # Standard ray-casting to +x
    cond = (y1 > py) != (y2 > py)
    if not np.any(cond):
        return False
    x_intersect = x1[cond] + (py - y1[cond]) * (x2[cond] - x1[cond]) / (y2[cond] - y1[cond])
    crossings = int(np.sum(px < x_intersect))
    return (crossings % 2) == 1


def min_points_to_segments(points: np.ndarray, poly: np.ndarray) -> float:
    """Compute minimum Euclidean distance from array of points (N, 2) to edges of poly (M, 2)."""
    a = poly  # (M, 2)
    b = np.roll(poly, -1, axis=0)  # (M, 2)
    ab = b - a  # (M, 2)
    ab_len_sq = ab[:, 0] ** 2 + ab[:, 1] ** 2  # (M,)

    # Broadcast: points (N, 1, 2), a (1, M, 2)
    ap_x = points[:, 0:1] - a[None, :, 0]  # (N, M)
    ap_y = points[:, 1:2] - a[None, :, 1]  # (N, M)

    denom = np.where(ab_len_sq > 0.0, ab_len_sq, 1.0)[None, :]
    t = (ap_x * ab[None, :, 0] + ap_y * ab[None, :, 1]) / denom
    t = np.clip(t, 0.0, 1.0)

    dx = ap_x - t * ab[None, :, 0]
    dy = ap_y - t * ab[None, :, 1]
    min_sq = float(np.min(dx * dx + dy * dy))
    return math.sqrt(max(0.0, min_sq))


def segments_properly_intersect(poly1: np.ndarray, poly2: np.ndarray) -> bool:
    """Check if any edge of poly1 properly crosses any edge of poly2."""
    a = poly1
    b = np.roll(poly1, -1, axis=0)
    c = poly2
    d = np.roll(poly2, -1, axis=0)

    # Edge bounding-box prefilter
    a_minx = np.minimum(a[:, 0], b[:, 0])[:, None]
    a_maxx = np.maximum(a[:, 0], b[:, 0])[:, None]
    a_miny = np.minimum(a[:, 1], b[:, 1])[:, None]
    a_maxy = np.maximum(a[:, 1], b[:, 1])[:, None]

    c_minx = np.minimum(c[:, 0], d[:, 0])[None, :]
    c_maxx = np.maximum(c[:, 0], d[:, 0])[None, :]
    c_miny = np.minimum(c[:, 1], d[:, 1])[None, :]
    c_maxy = np.maximum(c[:, 1], d[:, 1])[None, :]

    overlap = (a_maxx >= c_minx) & (c_maxx >= a_minx) & (a_maxy >= c_miny) & (c_maxy >= a_miny)
    idx1, idx2 = np.nonzero(overlap)
    if len(idx1) == 0:
        return False

    ax, ay = a[idx1, 0], a[idx1, 1]
    bx, by = b[idx1, 0], b[idx1, 1]
    cx, cy = c[idx2, 0], c[idx2, 1]
    dx, dy = d[idx2, 0], d[idx2, 1]

    # Cross products for orientation
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy

    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)

    if np.any(((o1 > 0) != (o2 > 0)) & ((o3 > 0) != (o4 > 0)) & (o1 != 0) & (o2 != 0) & (o3 != 0) & (o4 != 0)):
        return True
    return False


def exact_shape_distance(shape_a: dict[str, Any], shape_b: dict[str, Any]) -> float:
    """Compute exact minimum Euclidean distance between two filled shapes (polygon or circle)."""
    ka = shape_a["kind"]
    kb = shape_b["kind"]

    if ka == "circle" and kb == "circle":
        cx1, cy1 = shape_a["center"]
        cx2, cy2 = shape_b["center"]
        d = math.hypot(cx1 - cx2, cy1 - cy2) - shape_a["radius"] - shape_b["radius"]
        return max(0.0, d)

    if ka == "circle" and kb == "polygon":
        cx, cy = shape_a["center"]
        poly = shape_b["verts"]
        if point_in_or_on_polygon((cx, cy), poly):
            return 0.0
        pt = np.array([[cx, cy]], dtype=np.float64)
        return max(0.0, min_points_to_segments(pt, poly) - shape_a["radius"])

    if ka == "polygon" and kb == "circle":
        return exact_shape_distance(shape_b, shape_a)

    # Polygon - Polygon
    p1 = shape_a["verts"]
    p2 = shape_b["verts"]
    if segments_properly_intersect(p1, p2):
        return 0.0
    if point_in_or_on_polygon((float(p1[0, 0]), float(p1[0, 1])), p2):
        return 0.0
    if point_in_or_on_polygon((float(p2[0, 0]), float(p2[0, 1])), p1):
        return 0.0

    d1 = min_points_to_segments(p1, p2)
    d2 = min_points_to_segments(p2, p1)
    return min(d1, d2)


def check_solution(input_data: dict[str, Any], output_data: dict[str, Any], max_errors: int = 20) -> dict[str, Any]:
    """Validate an output placement solution against input_data per Section 5.

    Returns dict with keys:
      valid (bool), n (int), WA (float), utilization (float), A_set (float), errors (list[str])
    """
    L = float(input_data["L"])
    W = float(input_data["W"])
    fabric_area = L * W
    A_set = compute_set_area(input_data)

    def fail(errs: list[str]) -> dict[str, Any]:
        return {
            "valid": False,
            "n": 0,
            "WA": fabric_area,
            "utilization": 0.0,
            "A_set": A_set,
            "errors": errs[:max_errors],
        }

    if not isinstance(output_data, dict) or "placements" not in output_data:
        return fail(["Missing 'placements' key in output JSON."])

    placements = output_data["placements"]
    if not isinstance(placements, list):
        return fail(["'placements' must be a list."])

    if len(placements) == 0:
        return {
            "valid": True,
            "n": 0,
            "WA": fabric_area,
            "utilization": 0.0,
            "A_set": A_set,
            "errors": [],
        }

    pieces_list = input_data.get("pieces", [])
    if not pieces_list:
        return fail(["Input has no pieces, but output has non-empty placements."])

    piece_map: dict[str, dict[str, Any]] = {}
    piece_verts_map: dict[str, np.ndarray] = {}
    for p in pieces_list:
        pid = p["id"]
        piece_map[pid] = p
        if "vertices" in p:
            piece_verts_map[pid] = np.asarray(p["vertices"], dtype=np.float64)

    errors: list[str] = []
    sets_counts: dict[int, dict[str, int]] = {}
    placed_shapes: list[dict[str, Any]] = []

    for idx, pl in enumerate(placements):
        if not isinstance(pl, dict):
            errors.append(f"Placement[{idx}] is not an object.")
            if len(errors) >= max_errors:
                return fail(errors)
            continue

        set_id = pl.get("set_id")
        if not isinstance(set_id, int) or isinstance(set_id, bool):
            errors.append(f"Placement[{idx}] invalid set_id: {set_id!r}.")
            if len(errors) >= max_errors:
                return fail(errors)
            continue

        pid = pl.get("piece_id")
        if pid not in piece_map:
            errors.append(f"Placement[{idx}] unknown piece_id: {pid!r}.")
            if len(errors) >= max_errors:
                return fail(errors)
            continue

        counts = sets_counts.setdefault(set_id, {})
        counts[pid] = counts.get(pid, 0) + 1

        spec = piece_map[pid]
        if "vertices" in spec:
            if "vertices" not in pl or not isinstance(pl["vertices"], list):
                errors.append(f"Placement[{idx}] ({pid}, set {set_id}) missing 'vertices' list.")
                if len(errors) >= max_errors:
                    return fail(errors)
                continue
            P_in = piece_verts_map[pid]
            raw_q = pl["vertices"]
            if len(raw_q) != len(P_in):
                errors.append(
                    f"Placement[{idx}] ({pid}, set {set_id}) vertex count mismatch: "
                    f"got {len(raw_q)}, expected {len(P_in)}."
                )
                if len(errors) >= max_errors:
                    return fail(errors)
                continue
            valid_coords = True
            for pt in raw_q:
                if not isinstance(pt, (list, tuple)) or len(pt) != 2 or not (_is_finite_number(pt[0]) and _is_finite_number(pt[1])):
                    valid_coords = False
                    break
            if not valid_coords:
                errors.append(f"Placement[{idx}] ({pid}, set {set_id}) contains invalid vertex coordinates.")
                if len(errors) >= max_errors:
                    return fail(errors)
                continue

            Q = np.asarray(raw_q, dtype=np.float64)
            Q_hat, max_err = fit_rigid_copy(P_in, Q)
            if max_err > EPS:
                errors.append(
                    f"Placement[{idx}] ({pid}, set {set_id}) not a valid rigid copy "
                    f"(max vertex deviation {max_err:.3e} > {EPS:.1e})."
                )
                if len(errors) >= max_errors:
                    return fail(errors)
                continue

            min_x = float(np.min(Q_hat[:, 0]))
            max_x = float(np.max(Q_hat[:, 0]))
            min_y = float(np.min(Q_hat[:, 1]))
            max_y = float(np.max(Q_hat[:, 1]))
            if min_x < -EPS or max_x > L + EPS or min_y < -EPS or max_y > W + EPS:
                errors.append(
                    f"Placement[{idx}] ({pid}, set {set_id}) out of fabric bounds "
                    f"[{min_x:.6f}, {max_x:.6f}] x [{min_y:.6f}, {max_y:.6f}] vs [0, {L}] x [0, {W}]."
                )
                if len(errors) >= max_errors:
                    return fail(errors)
                continue

            placed_shapes.append({
                "idx": idx,
                "set_id": set_id,
                "piece_id": pid,
                "kind": "polygon",
                "verts": Q_hat,
                "min_x": min_x,
                "max_x": max_x,
                "min_y": min_y,
                "max_y": max_y,
            })

        else:
            # Circle piece
            if "vertices" in pl:
                errors.append(f"Placement[{idx}] ({pid}, set {set_id}) is a circle but supplied 'vertices'.")
                if len(errors) >= max_errors:
                    return fail(errors)
                continue
            center = pl.get("center")
            if not isinstance(center, (list, tuple)) or len(center) != 2 or not (_is_finite_number(center[0]) and _is_finite_number(center[1])):
                errors.append(f"Placement[{idx}] ({pid}, set {set_id}) invalid circle 'center'.")
                if len(errors) >= max_errors:
                    return fail(errors)
                continue
            cx = float(center[0])
            cy = float(center[1])
            r = float(spec["radius"])
            min_x, max_x = cx - r, cx + r
            min_y, max_y = cy - r, cy + r
            if min_x < -EPS or max_x > L + EPS or min_y < -EPS or max_y > W + EPS:
                errors.append(
                    f"Placement[{idx}] ({pid}, set {set_id}) circle out of fabric bounds "
                    f"[{min_x:.6f}, {max_x:.6f}] x [{min_y:.6f}, {max_y:.6f}]."
                )
                if len(errors) >= max_errors:
                    return fail(errors)
                continue

            placed_shapes.append({
                "idx": idx,
                "set_id": set_id,
                "piece_id": pid,
                "kind": "circle",
                "center": (cx, cy),
                "radius": r,
                "min_x": min_x,
                "max_x": max_x,
                "min_y": min_y,
                "max_y": max_y,
            })

    # Validate set completeness
    for sid in sorted(sets_counts.keys()):
        counts = sets_counts[sid]
        for p in pieces_list:
            pid = p["id"]
            expected_qty = int(p["quantity"])
            got_qty = counts.get(pid, 0)
            if got_qty != expected_qty:
                errors.append(f"Set {sid}: piece '{pid}' count is {got_qty}, expected {expected_qty}.")
                if len(errors) >= max_errors:
                    return fail(errors)

    if errors:
        return fail(errors)

    # Sweep-line pairwise gap check >= GAP - EPS
    placed_shapes.sort(key=lambda s: s["min_x"])
    gap_threshold = GAP - EPS
    n_shapes = len(placed_shapes)

    for i in range(n_shapes):
        si = placed_shapes[i]
        limit_x = si["max_x"] + GAP
        si_miny = si["min_y"]
        si_maxy = si["max_y"]
        for j in range(i + 1, n_shapes):
            sj = placed_shapes[j]
            if sj["min_x"] > limit_x:
                break
            if sj["min_y"] > si_maxy + GAP or si_miny > sj["max_y"] + GAP:
                continue
            dist = exact_shape_distance(si, sj)
            if dist < gap_threshold:
                errors.append(
                    f"Gap violation between ({si['piece_id']}, set {si['set_id']}, #{si['idx']}) and "
                    f"({sj['piece_id']}, set {sj['set_id']}, #{sj['idx']}): dist={dist:.8f} mm < {gap_threshold:.6f} mm."
                )
                if len(errors) >= max_errors:
                    return fail(errors)

    if errors:
        return fail(errors)

    n_sets = len(sets_counts)
    wa = fabric_area - n_sets * A_set
    util = (n_sets * A_set) / fabric_area if fabric_area > 0 else 0.0
    return {
        "valid": True,
        "n": n_sets,
        "WA": wa,
        "utilization": util,
        "A_set": A_set,
        "errors": [],
    }


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python checker.py <input.json> <output.json>", file=sys.stderr)
        return 2

    input_path, output_path = sys.argv[1], sys.argv[2]
    with open(input_path, "r", encoding="utf-8") as f:
        input_data = json.load(f)
    with open(output_path, "r", encoding="utf-8") as f:
        output_data = json.load(f)

    res = check_solution(input_data, output_data)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
