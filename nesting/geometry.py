"""Geometry normalization, safe gap inflation, and convex decomposition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyclipper
import shapely
from shapely import affinity
from shapely.geometry import Polygon

SCALE: int = 1000  # 1 integer unit = 0.001 mm
HALF_GAP: float = 0.506  # > 0.5 mm so touching inflated polygons have true gap >= 1.01 mm
MIN_SAFE_HALF_GAP: float = 0.502
BOUND_EPS: float = 0.005  # Safe inner margin inside [0, L] x [0, W]


@dataclass
class PieceSpec:
    """Normalized representation of an input pattern piece type."""

    piece_idx: int
    piece_id: str
    quantity: int
    is_circle: bool
    area: float
    radius: float
    raw_verts: np.ndarray | None
    centroid: np.ndarray
    local_verts: np.ndarray | None
    base_angle: float
    sym_order: int  # 0=circle, 4=90-deg sym, 2=180-deg sym, 1=asymmetric
    obb_length: float
    obb_width: float
    hull_area: float
    hull_edge_angles: list[float]


@dataclass
class OrientedTemplate:
    """Preprocessed oriented template with inflated polygon and convex decomposition."""

    template_id: int
    piece_idx: int
    piece_id: str
    angle_rad: float
    cos_t: float
    sin_t: float
    is_circle: bool
    radius: float
    exact_local_verts: np.ndarray | None
    uninf_xmin: float
    uninf_ymin: float
    uninf_xmax: float
    uninf_ymax: float
    inf_poly_int: list[tuple[int, int]]
    inf_xmin: int
    inf_ymin: int
    inf_xmax: int
    inf_ymax: int
    convex_parts: list[np.ndarray]  # Each (K, 2) int64 CCW
    convex_part_bboxes: np.ndarray  # (P, 4) int64 [xmin, ymin, xmax, ymax]


def shoelace_area_and_centroid(verts: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute polygon area and area-weighted shoelace centroid."""
    x = verts[:, 0]
    y = verts[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    signed_area = 0.5 * float(np.sum(cross))
    area = abs(signed_area)
    if area < 1e-12:
        return 0.0, verts.mean(axis=0)
    cx = float(np.sum((x + x_next) * cross)) / (6.0 * signed_area)
    cy = float(np.sum((y + y_next) * cross)) / (6.0 * signed_area)
    return area, np.array([cx, cy], dtype=np.float64)


def rotate_points(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate (N, 2) points CCW by angle_rad around origin."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    out = np.empty_like(pts)
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
    return out


def _normalize_angle_0_2pi(rad: float) -> float:
    twopi = 2.0 * math.pi
    val = rad % twopi
    if val >= twopi - 1e-12:
        val = 0.0
    return val


def _analyze_polygon_frame(
    local_verts: np.ndarray, area: float
) -> tuple[float, float, float, float, int, list[float]]:
    """Compute canonical OBB base angle, OBB dims, hull area, symmetry, and major hull edge angles."""
    poly = Polygon(local_verts)
    hull = poly.convex_hull
    hull_area = float(hull.area)
    hull_coords = np.asarray(hull.exterior.coords[:-1], dtype=np.float64)
    n_h = len(hull_coords)

    best_area = float("inf")
    best_angle = 0.0
    best_w = 0.0
    best_h = 0.0

    edge_lengths_angles: list[tuple[float, float]] = []
    for i in range(n_h):
        p1 = hull_coords[i]
        p2 = hull_coords[(i + 1) % n_h]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        elen = math.hypot(dx, dy)
        if elen < 1e-9:
            continue
        ang = math.atan2(dy, dx)
        edge_lengths_angles.append((elen, -ang))

        rot = rotate_points(hull_coords, -ang)
        w = float(rot[:, 0].max() - rot[:, 0].min())
        h = float(rot[:, 1].max() - rot[:, 1].min())
        obb_a = w * h
        if obb_a < best_area - 1e-9:
            best_area = obb_a
            best_angle = -ang
            best_w = w
            best_h = h

    if best_h > best_w:
        best_angle += math.pi / 2.0
        best_w, best_h = best_h, best_w

    # Canonicalize 0 vs 180 deg so larger Y-span half is on left (x < 0)
    rot0 = rotate_points(local_verts, best_angle)
    left_mask = rot0[:, 0] < 0
    right_mask = rot0[:, 0] > 0
    left_span = float(rot0[left_mask, 1].max() - rot0[left_mask, 1].min()) if np.any(left_mask) else 0.0
    right_span = float(rot0[right_mask, 1].max() - rot0[right_mask, 1].min()) if np.any(right_mask) else 0.0
    if right_span > left_span + 1e-3:
        best_angle += math.pi
        rot0 = -rot0

    best_angle = _normalize_angle_0_2pi(best_angle)

    # Detect rotational symmetry
    poly0 = Polygon(rot0)
    sym_order = 1
    if area > 1e-6:
        poly90 = affinity.rotate(poly0, 90.0, origin=(0.0, 0.0), use_radians=False)
        if poly0.symmetric_difference(poly90).area / area < 1e-4:
            sym_order = 4
        else:
            poly180 = affinity.rotate(poly0, 180.0, origin=(0.0, 0.0), use_radians=False)
            if poly0.symmetric_difference(poly180).area / area < 1e-4:
                sym_order = 2

    # Collect top 3 longest distinct convex hull edge angles (relative to canonical frame)
    edge_lengths_angles.sort(key=lambda t: t[0], reverse=True)
    hull_angles: list[float] = []
    for _, ang in edge_lengths_angles:
        rel = _normalize_angle_0_2pi(ang - best_angle)
        if all(min(abs(rel - a), 2.0 * math.pi - abs(rel - a)) > 0.06 for a in hull_angles):
            hull_angles.append(rel)
            if len(hull_angles) >= 3:
                break

    return best_angle, best_w, best_h, hull_area, sym_order, hull_angles


def build_piece_spec(piece_idx: int, piece: dict[str, Any]) -> PieceSpec:
    """Create a normalized PieceSpec from an input JSON piece dict."""
    pid = str(piece["id"])
    qty = int(piece["quantity"])
    if "radius" in piece:
        r = float(piece["radius"])
        area = math.pi * r * r
        return PieceSpec(
            piece_idx=piece_idx,
            piece_id=pid,
            quantity=qty,
            is_circle=True,
            area=area,
            radius=r,
            raw_verts=None,
            centroid=np.zeros(2, dtype=np.float64),
            local_verts=None,
            base_angle=0.0,
            sym_order=0,
            obb_length=2.0 * r,
            obb_width=2.0 * r,
            hull_area=area,
            hull_edge_angles=[],
        )

    raw = np.asarray(piece["vertices"], dtype=np.float64)
    area, centroid = shoelace_area_and_centroid(raw)
    local_verts = raw - centroid
    base_ang, obb_l, obb_w, hull_area, sym_order, hull_angles = _analyze_polygon_frame(local_verts, area)

    return PieceSpec(
        piece_idx=piece_idx,
        piece_id=pid,
        quantity=qty,
        is_circle=False,
        area=area,
        radius=0.0,
        raw_verts=raw,
        centroid=centroid,
        local_verts=local_verts,
        base_angle=base_ang,
        sym_order=sym_order,
        obb_length=obb_l,
        obb_width=obb_w,
        hull_area=hull_area,
        hull_edge_angles=hull_angles,
    )


def _ensure_ccw_int(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not pyclipper.Orientation(path):
        path = list(reversed(path))
    # Remove consecutive duplicates and collinear vertices
    cleaned: list[tuple[int, int]] = []
    n = len(path)
    for i in range(n):
        p = path[i]
        if not cleaned or p != cleaned[-1]:
            cleaned.append(p)
    if len(cleaned) > 1 and cleaned[-1] == cleaned[0]:
        cleaned.pop()
    # Drop strictly collinear middle points
    res: list[tuple[int, int]] = []
    m = len(cleaned)
    for i in range(m):
        a = cleaned[i - 1]
        b = cleaned[i]
        c = cleaned[(i + 1) % m]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross != 0:
            res.append(b)
    return res if len(res) >= 3 else cleaned


def _outward_reflex_bridge(
    pts: list[tuple[int, int]], orig_poly: Polygon, max_depth_int: int = 450
) -> list[tuple[int, int]]:
    """Greedily bridge shallow reflex vertices outward while strictly preserving safety & simplicity."""
    cur = list(pts)
    orig_area = float(orig_poly.area)
    if orig_area <= 1e-6:
        return cur
    max_added_area = 0.005 * orig_area * (SCALE * SCALE)
    added_area = 0.0

    while len(cur) > 6:
        n = len(cur)
        best_i = -1
        best_d = max_depth_int
        best_tri_area = 0.0
        for i in range(n):
            a = cur[i - 1]
            b = cur[i]
            c = cur[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross >= 0:
                continue  # Convex or collinear
            ac_len = math.hypot(c[0] - a[0], c[1] - a[1])
            if ac_len <= 1e-6:
                continue
            depth = abs(cross) / ac_len
            if depth < best_d:
                tri_area = 0.5 * abs(cross)
                if added_area + tri_area <= max_added_area:
                    best_d = depth
                    best_i = i
                    best_tri_area = tri_area
        if best_i < 0:
            break

        # Verify no other vertex lies inside triangle (a, b, c) so bridging cannot self-intersect
        a = cur[best_i - 1]
        b = cur[best_i]
        c = cur[(best_i + 1) % n]
        minx = min(a[0], b[0], c[0])
        maxx = max(a[0], b[0], c[0])
        miny = min(a[1], b[1], c[1])
        maxy = max(a[1], b[1], c[1])
        # Note: a->b->c is CW (since b is reflex), so a->c->b is CCW
        safe = True
        for k in range(n):
            if k == (best_i - 1) % n or k == best_i or k == (best_i + 1) % n:
                continue
            p = cur[k]
            if p[0] < minx or p[0] > maxx or p[1] < miny or p[1] > maxy:
                continue
            c1 = (c[0] - a[0]) * (p[1] - a[1]) - (c[1] - a[1]) * (p[0] - a[0])
            c2 = (b[0] - c[0]) * (p[1] - c[1]) - (b[1] - c[1]) * (p[0] - c[0])
            c3 = (a[0] - b[0]) * (p[1] - b[1]) - (a[1] - b[1]) * (p[0] - b[0])
            if c1 >= 0 and c2 >= 0 and c3 >= 0:
                safe = False
                break
        if not safe:
            # Skip permanently by breaking to keep fast; check validity at end
            break
        cur.pop(best_i)
        added_area += best_tri_area

    cand = _ensure_ccw_int(cur)
    check_poly = Polygon([(x / SCALE, y / SCALE) for x, y in cand])
    if check_poly.is_valid and check_poly.contains(orig_poly):
        if float(orig_poly.exterior.distance(check_poly.exterior)) >= MIN_SAFE_HALF_GAP:
            return cand
    return pts


def _inflate_polygon_safe(verts_mm: np.ndarray, half_gap: float = HALF_GAP) -> list[tuple[int, int]]:
    """Safely inflate CCW polygon outward by >= MIN_SAFE_HALF_GAP in SCALE integer coords."""
    orig_poly = Polygon(verts_mm)
    pts_int = [(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in verts_mm]
    if not pyclipper.Orientation(pts_int):
        pts_int.reverse()

    # Try buffered + slightly simplified version first to keep convex part count low
    for extra, simp_tol in ((0.045, 0.035), (0.008, 0.0), (0.025, 0.0)):
        pco = pyclipper.PyclipperOffset(miter_limit=2.0, arc_tolerance=10.0)
        pco.AddPath(pts_int, pyclipper.JT_SQUARE, pyclipper.ET_CLOSEDPOLYGON)
        res = pco.Execute(int(round((half_gap + extra) * SCALE)))
        if not res:
            continue
        res = pyclipper.SimplifyPolygons(res, pyclipper.PFT_NONZERO)
        if not res:
            continue
        best = max(res, key=lambda p: abs(pyclipper.Area(p)))
        cand = [(int(p[0]), int(p[1])) for p in best]
        cand = _ensure_ccw_int(cand)
        if len(cand) < 3:
            continue

        if simp_tol > 0.0:
            cand_poly = Polygon([(x / SCALE, y / SCALE) for x, y in cand]).simplify(simp_tol, preserve_topology=True)
            if cand_poly.is_valid and not cand_poly.is_empty:
                cand_coords = list(cand_poly.exterior.coords)[:-1]
                cand = _ensure_ccw_int([(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in cand_coords])

        check_poly = Polygon([(x / SCALE, y / SCALE) for x, y in cand])
        if check_poly.is_valid and check_poly.contains(orig_poly):
            ext_dist = float(orig_poly.exterior.distance(check_poly.exterior))
            if ext_dist >= MIN_SAFE_HALF_GAP:
                return _outward_reflex_bridge(cand, orig_poly, max_depth_int=450)

    # Ultimate fallback: Shapely buffer with join_style=2 (mitre)
    buf = orig_poly.buffer(half_gap + 0.02, join_style=2, mitre_limit=2.0)
    coords = list(buf.exterior.coords)[:-1]
    cand = _ensure_ccw_int([(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in coords])
    return _outward_reflex_bridge(cand, orig_poly, max_depth_int=450)


def _is_convex_ccw(pts: list[tuple[int, int]]) -> bool:
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < 0:
            return False
    return True


def _hertel_mehlhorn_merge(tris: list[list[tuple[int, int]]]) -> list[np.ndarray]:
    """Greedily merge adjacent CCW convex polygons across shared diagonals while preserving convexity."""
    polys: list[list[tuple[int, int]] | None] = [list(t) for t in tris]

    def build_edge_map() -> dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]]:
        emap: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]] = {}
        for idx, poly in enumerate(polys):
            if poly is None:
                continue
            m = len(poly)
            for i in range(m):
                u = poly[i]
                v = poly[(i + 1) % m]
                emap[(u, v)] = (idx, i)
        return emap

    merged = True
    while merged:
        merged = False
        emap = build_edge_map()
        best_pair = None
        best_len = -1

        for (u, v), (pi, ei) in emap.items():
            if polys[pi] is None:
                continue
            rev = emap.get((v, u))
            if rev is None:
                continue
            pj, ej = rev
            if pi >= pj or polys[pj] is None:
                continue

            poly_i = polys[pi]
            poly_j = polys[pj]
            mi = len(poly_i)
            mj = len(poly_j)

            # In poly_i: ... -> u_prev -> u -> v -> v_next -> ...
            u_prev = poly_i[(ei - 1) % mi]
            v_next = poly_i[(ei + 2) % mi]
            # In poly_j: ... -> v_prev -> v -> u -> u_next -> ...
            v_prev = poly_j[(ej - 1) % mj]
            u_next = poly_j[(ej + 2) % mj]

            # Check convexity at u: (u_prev -> u) x (u -> u_next) >= 0
            cu = (u[0] - u_prev[0]) * (u_next[1] - u[1]) - (u[1] - u_prev[1]) * (u_next[0] - u[0])
            if cu < 0:
                continue
            # Check convexity at v: (v_prev -> v) x (v -> v_next) >= 0
            cv = (v[0] - v_prev[0]) * (v_next[1] - v[1]) - (v[1] - v_prev[1]) * (v_next[0] - v[0])
            if cv < 0:
                continue

            diag_len_sq = (v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2
            if diag_len_sq > best_len:
                best_len = diag_len_sq
                best_pair = (pi, ei, pj, ej)

        if best_pair is not None:
            pi, ei, pj, ej = best_pair
            poly_i = polys[pi]
            poly_j = polys[pj]
            assert poly_i is not None and poly_j is not None
            mi = len(poly_i)
            mj = len(poly_j)

            # Splice poly_i starting from v (ei+1) around to u (ei) inclusive,
            # then poly_j from u_next (ej+2) around to v_prev (ej-1).
            new_poly: list[tuple[int, int]] = []
            for k in range(1, mi + 1):
                new_poly.append(poly_i[(ei + k) % mi])
            for k in range(2, mj):
                new_poly.append(poly_j[(ej + k) % mj])

            polys[pi] = _ensure_ccw_int(new_poly)
            polys[pj] = None
            merged = True

    out: list[np.ndarray] = []
    for poly in polys:
        if poly is not None and len(poly) >= 3:
            out.append(np.asarray(poly, dtype=np.int64))
    return out


def convex_decompose_ccw(poly_int: list[tuple[int, int]], max_parts: int = 28) -> list[np.ndarray]:
    """Decompose a CCW simple polygon into CCW convex parts (int64)."""
    if _is_convex_ccw(poly_int):
        return [np.asarray(poly_int, dtype=np.int64)]

    poly_mm = Polygon([(x / SCALE, y / SCALE) for x, y in poly_int])
    if not poly_mm.is_valid:
        poly_mm = poly_mm.buffer(0)

    cdt = shapely.constrained_delaunay_triangles(poly_mm)
    tris: list[list[tuple[int, int]]] = []
    for g in cdt.geoms:
        coords = list(g.exterior.coords)[:-1]
        if len(coords) != 3:
            continue
        tri = [(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in coords]
        if not pyclipper.Orientation(tri):
            tri.reverse()
        # Reject zero-area degenerate triangles
        a, b, c = tri
        area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if area2 > 0:
            tris.append(tri)

    if not tris:
        # Safe fallback: convex hull (strictly outer conservative)
        hull_coords = list(poly_mm.convex_hull.exterior.coords)[:-1]
        hull_int = _ensure_ccw_int([(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in hull_coords])
        return [np.asarray(hull_int, dtype=np.int64)]

    parts = _hertel_mehlhorn_merge(tris)
    if len(parts) <= max_parts:
        return parts

    # Conservative outer simplification to cap part count on extreme jagged polygons
    outer = poly_mm.buffer(0.18, join_style=2, mitre_limit=2.0).simplify(0.16, preserve_topology=True)
    if outer.is_valid and outer.contains(poly_mm):
        outer_coords = list(outer.exterior.coords)[:-1]
        outer_int = _ensure_ccw_int([(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in outer_coords])
        cdt2 = shapely.constrained_delaunay_triangles(Polygon([(x / SCALE, y / SCALE) for x, y in outer_int]))
        tris2: list[list[tuple[int, int]]] = []
        for g in cdt2.geoms:
            coords = list(g.exterior.coords)[:-1]
            if len(coords) == 3:
                tri = [(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in coords]
                if not pyclipper.Orientation(tri):
                    tri.reverse()
                a, b, c = tri
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0:
                    tris2.append(tri)
        if tris2:
            parts2 = _hertel_mehlhorn_merge(tris2)
            if len(parts2) < len(parts):
                return parts2

    return parts


def build_oriented_template(spec: PieceSpec, template_id: int, angle_rad: float) -> OrientedTemplate:
    """Build an OrientedTemplate for piece spec at absolute rotation angle_rad (CCW)."""
    cos_t = math.cos(angle_rad)
    sin_t = math.sin(angle_rad)

    if spec.is_circle:
        n_gon = 48
        r_circum = (spec.radius + HALF_GAP) / math.cos(math.pi / n_gon)
        inf_poly_int = [
            (
                int(round(r_circum * math.cos(2.0 * math.pi * k / n_gon) * SCALE)),
                int(round(r_circum * math.sin(2.0 * math.pi * k / n_gon) * SCALE)),
            )
            for k in range(n_gon)
        ]
        inf_arr = np.asarray(inf_poly_int, dtype=np.int64)
        inf_xmin = int(inf_arr[:, 0].min())
        inf_ymin = int(inf_arr[:, 1].min())
        inf_xmax = int(inf_arr[:, 0].max())
        inf_ymax = int(inf_arr[:, 1].max())
        bboxes = np.array([[inf_xmin, inf_ymin, inf_xmax, inf_ymax]], dtype=np.int64)
        return OrientedTemplate(
            template_id=template_id,
            piece_idx=spec.piece_idx,
            piece_id=spec.piece_id,
            angle_rad=0.0,
            cos_t=1.0,
            sin_t=0.0,
            is_circle=True,
            radius=spec.radius,
            exact_local_verts=None,
            uninf_xmin=-spec.radius,
            uninf_ymin=-spec.radius,
            uninf_xmax=spec.radius,
            uninf_ymax=spec.radius,
            inf_poly_int=inf_poly_int,
            inf_xmin=inf_xmin,
            inf_ymin=inf_ymin,
            inf_xmax=inf_xmax,
            inf_ymax=inf_ymax,
            convex_parts=[inf_arr],
            convex_part_bboxes=bboxes,
        )

    assert spec.local_verts is not None
    exact_local = rotate_points(spec.local_verts, angle_rad)
    uninf_xmin = float(exact_local[:, 0].min())
    uninf_ymin = float(exact_local[:, 1].min())
    uninf_xmax = float(exact_local[:, 0].max())
    uninf_ymax = float(exact_local[:, 1].max())

    inf_poly_int = _inflate_polygon_safe(exact_local, HALF_GAP)
    inf_arr = np.asarray(inf_poly_int, dtype=np.int64)
    inf_xmin = int(inf_arr[:, 0].min())
    inf_ymin = int(inf_arr[:, 1].min())
    inf_xmax = int(inf_arr[:, 0].max())
    inf_ymax = int(inf_arr[:, 1].max())

    parts = convex_decompose_ccw(inf_poly_int)
    bboxes = np.array(
        [[int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())] for p in parts],
        dtype=np.int64,
    )
    return OrientedTemplate(
        template_id=template_id,
        piece_idx=spec.piece_idx,
        piece_id=spec.piece_id,
        angle_rad=angle_rad,
        cos_t=cos_t,
        sin_t=sin_t,
        is_circle=False,
        radius=0.0,
        exact_local_verts=exact_local,
        uninf_xmin=uninf_xmin,
        uninf_ymin=uninf_ymin,
        uninf_xmax=uninf_xmax,
        uninf_ymax=uninf_ymax,
        inf_poly_int=inf_poly_int,
        inf_xmin=inf_xmin,
        inf_ymin=inf_ymin,
        inf_xmax=inf_xmax,
        inf_ymax=inf_ymax,
        convex_parts=parts,
        convex_part_bboxes=bboxes,
    )
