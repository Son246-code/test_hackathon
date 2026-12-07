"""Cached exact No-Fit Polygon (NFP) and Clipper feasible-region placement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyclipper
import shapely
from shapely.geometry import Polygon

from nesting.geometry import BOUND_EPS, SCALE, OrientedTemplate


def _reorder_ccw_from_min_yx(poly: np.ndarray) -> np.ndarray:
    """Rotate vertex array so index 0 is the lowest (min y, then min x) vertex."""
    # lexsort sorts by last key first -> (x, y) gives min y then min x
    idx = int(np.lexsort((poly[:, 0], poly[:, 1]))[0])
    if idx == 0:
        return poly
    return np.roll(poly, -idx, axis=0)


def _edge_half(dx: int, dy: int) -> int:
    """0 for angle in [0, pi), 1 for angle in [pi, 2*pi)."""
    return 0 if (dy > 0 or (dy == 0 and dx > 0)) else 1


def convex_minkowski_sum_ccw(p: np.ndarray, q: np.ndarray) -> list[tuple[int, int]]:
    """Compute exact Minkowski sum P (+) Q of two CCW convex polygons in O(|P| + |Q|)."""
    n = len(p)
    m = len(q)
    out: list[tuple[int, int]] = []
    i = 0
    j = 0

    while i < n or j < m:
        pi = p[i % n]
        qj = q[j % m]
        out.append((int(pi[0] + qj[0]), int(pi[1] + qj[1])))

        if i == n:
            j += 1
        elif j == m:
            i += 1
        else:
            p_next = p[(i + 1) % n]
            q_next = q[(j + 1) % m]
            epx = int(p_next[0] - pi[0])
            epy = int(p_next[1] - pi[1])
            eqx = int(q_next[0] - qj[0])
            eqy = int(q_next[1] - qj[1])

            hp = _edge_half(epx, epy)
            hq = _edge_half(eqx, eqy)
            if hp != hq:
                if hp < hq:
                    i += 1
                else:
                    j += 1
            else:
                cross = epx * eqy - epy * eqx
                if cross > 0:
                    i += 1
                elif cross < 0:
                    j += 1
                else:
                    i += 1
                    j += 1
    return out


class NFPCache:
    """Lazy cache for exact pairwise NFPs between OrientedTemplates."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, int], tuple[list[list[tuple[int, int]]], tuple[int, int, int, int]]] = {}
        self._prep_pos: dict[int, list[np.ndarray]] = {}
        self._prep_neg: dict[int, list[np.ndarray]] = {}

    def _get_pos(self, tmpl: OrientedTemplate) -> list[np.ndarray]:
        parts = self._prep_pos.get(tmpl.template_id)
        if parts is None:
            parts = [_reorder_ccw_from_min_yx(part) for part in tmpl.convex_parts]
            self._prep_pos[tmpl.template_id] = parts
        return parts

    def _get_neg(self, tmpl: OrientedTemplate) -> list[np.ndarray]:
        parts = self._prep_neg.get(tmpl.template_id)
        if parts is None:
            parts = [_reorder_ccw_from_min_yx(-part) for part in tmpl.convex_parts]
            self._prep_neg[tmpl.template_id] = parts
        return parts

    def get_nfp(
        self, tmpl_a: OrientedTemplate, tmpl_b: OrientedTemplate
    ) -> tuple[list[list[tuple[int, int]]], tuple[int, int, int, int]]:
        """Return (nfp_paths, (xmin, ymin, xmax, ymax)) for placing B around stationary A."""
        key = (tmpl_a.template_id, tmpl_b.template_id)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        # Check symmetry NFP(A, B) = -NFP(B, A)
        rev_key = (tmpl_b.template_id, tmpl_a.template_id)
        rev_cached = self._cache.get(rev_key)
        if rev_cached is not None:
            rev_paths, (rxmin, rymin, rxmax, rymax) = rev_cached
            paths = [[(-x, -y) for x, y in ring] for ring in rev_paths]
            bbox = (-rxmax, -rymax, -rxmin, -rymin)
            res = (paths, bbox)
            self._cache[key] = res
            return res

        parts_a = self._get_pos(tmpl_a)
        parts_b_neg = self._get_neg(tmpl_b)

        n_pairs = len(parts_a) * len(parts_b_neg)
        if n_pairs == 1:
            ring = convex_minkowski_sum_ccw(parts_a[0], parts_b_neg[0])
            paths = [ring]
        elif n_pairs <= 24:
            pc = pyclipper.Pyclipper()
            for ca in parts_a:
                for cb in parts_b_neg:
                    pc.AddPath(convex_minkowski_sum_ccw(ca, cb), pyclipper.PT_SUBJECT, True)
            raw_paths = pc.Execute(pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
            paths = [[(int(pt[0]), int(pt[1])) for pt in ring] for ring in raw_paths]
        else:
            # Shapely GEOS cascading union is substantially faster for large Minkowski batches
            polys = [Polygon(convex_minkowski_sum_ccw(ca, cb)) for ca in parts_a for cb in parts_b_neg]
            merged = shapely.unary_union(polys)
            paths = []
            geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
            for g in geoms:
                if g.is_empty or g.geom_type != "Polygon":
                    continue
                ext = [(int(round(x)), int(round(y))) for x, y in g.exterior.coords[:-1]]
                if len(ext) >= 3:
                    if not pyclipper.Orientation(ext):
                        ext.reverse()
                    paths.append(ext)
                for interior in g.interiors:
                    hole = [(int(round(x)), int(round(y))) for x, y in interior.coords[:-1]]
                    if len(hole) >= 3:
                        if pyclipper.Orientation(hole):
                            hole.reverse()
                        paths.append(hole)

        if not paths:
            bbox = (0, 0, 0, 0)
        else:
            xs = [pt[0] for ring in paths for pt in ring]
            ys = [pt[1] for ring in paths for pt in ring]
            bbox = (min(xs), min(ys), max(xs), max(ys))

        res = (paths, bbox)
        self._cache[key] = res
        return res


@dataclass
class PlacedItem:
    """Represents a placed piece on the sheet in both scaled int and exact float64."""

    set_id: int
    template: OrientedTemplate
    cx_int: int
    cy_int: int
    cx: float
    cy: float
    # Exact un-inflated geometry dict compatible with checker.exact_shape_distance
    shape_dict: dict
    inf_xmin: int
    inf_ymin: int
    inf_xmax: int
    inf_ymax: int
    uninf_xmin: float
    uninf_ymin: float
    uninf_xmax: float
    uninf_ymax: float


def _precompute_poly_shape(verts: np.ndarray) -> dict:
    """Precompute edge arrays for fast non-rolling exact distance queries."""
    next_v = np.empty_like(verts)
    next_v[:-1] = verts[1:]
    next_v[-1] = verts[0]
    ab = next_v - verts
    ab_len_sq = ab[:, 0] ** 2 + ab[:, 1] ** 2
    return {
        "kind": "polygon",
        "verts": verts,
        "next_v": next_v,
        "ab": ab,
        "ab_len_sq": ab_len_sq,
        "ab_denom": np.where(ab_len_sq > 0.0, ab_len_sq, 1.0),
        "seg_minx": np.minimum(verts[:, 0], next_v[:, 0]),
        "seg_maxx": np.maximum(verts[:, 0], next_v[:, 0]),
        "seg_miny": np.minimum(verts[:, 1], next_v[:, 1]),
        "seg_maxy": np.maximum(verts[:, 1], next_v[:, 1]),
    }


def _fast_point_in_poly(px: float, py: float, sh: dict) -> bool:
    verts = sh["verts"]
    next_v = sh["next_v"]
    ab = sh["ab"]
    denom = sh["ab_denom"]
    x1 = verts[:, 0]
    y1 = verts[:, 1]
    x2 = next_v[:, 0]
    y2 = next_v[:, 1]

    t = ((px - x1) * ab[:, 0] + (py - y1) * ab[:, 1]) / denom
    t = np.clip(t, 0.0, 1.0)
    dx = px - (x1 + t * ab[:, 0])
    dy = py - (y1 + t * ab[:, 1])
    if float(np.min(dx * dx + dy * dy)) <= 1e-18:
        return True

    cond = (y1 > py) != (y2 > py)
    if not np.any(cond):
        return False
    x_int = x1[cond] + (py - y1[cond]) * (x2[cond] - x1[cond]) / (y2[cond] - y1[cond])
    return (int(np.sum(px < x_int)) % 2) == 1


def _fast_min_points_to_segments(points: np.ndarray, sh: dict) -> float:
    a = sh["verts"]
    ab = sh["ab"]
    denom = sh["ab_denom"][None, :]
    ap_x = points[:, 0:1] - a[None, :, 0]
    ap_y = points[:, 1:2] - a[None, :, 1]
    t = np.clip((ap_x * ab[None, :, 0] + ap_y * ab[None, :, 1]) / denom, 0.0, 1.0)
    dx = ap_x - t * ab[None, :, 0]
    dy = ap_y - t * ab[None, :, 1]
    return math.sqrt(max(0.0, float(np.min(dx * dx + dy * dy))))


def _fast_segments_intersect(s1: dict, s2: dict) -> bool:
    overlap = (
        (s1["seg_maxx"][:, None] >= s2["seg_minx"][None, :])
        & (s2["seg_maxx"][None, :] >= s1["seg_minx"][:, None])
        & (s1["seg_maxy"][:, None] >= s2["seg_miny"][None, :])
        & (s2["seg_maxy"][None, :] >= s1["seg_miny"][:, None])
    )
    idx1, idx2 = np.nonzero(overlap)
    if len(idx1) == 0:
        return False

    a = s1["verts"]
    ab = s1["ab"]
    c = s2["verts"]
    cd = s2["ab"]
    ax, ay = a[idx1, 0], a[idx1, 1]
    cx, cy = c[idx2, 0], c[idx2, 1]
    abx, aby = ab[idx1, 0], ab[idx1, 1]
    cdx, cdy = cd[idx2, 0], cd[idx2, 1]
    bx, by = ax + abx, ay + aby
    dx, dy = cx + cdx, cy + cdy

    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)
    return bool(
        np.any(((o1 > 0) != (o2 > 0)) & ((o3 > 0) != (o4 > 0)) & (o1 != 0) & (o2 != 0) & (o3 != 0) & (o4 != 0))
    )


def _fast_exact_distance(sa: dict, sb: dict) -> float:
    ka = sa["kind"]
    kb = sb["kind"]
    if ka == "circle" and kb == "circle":
        cx1, cy1 = sa["center"]
        cx2, cy2 = sb["center"]
        return max(0.0, math.hypot(cx1 - cx2, cy1 - cy2) - sa["radius"] - sb["radius"])
    if ka == "circle" and kb == "polygon":
        cx, cy = sa["center"]
        if _fast_point_in_poly(cx, cy, sb):
            return 0.0
        pt = np.array([[cx, cy]], dtype=np.float64)
        return max(0.0, _fast_min_points_to_segments(pt, sb) - sa["radius"])
    if ka == "polygon" and kb == "circle":
        return _fast_exact_distance(sb, sa)

    if _fast_segments_intersect(sa, sb):
        return 0.0
    p1 = sa["verts"]
    p2 = sb["verts"]
    if _fast_point_in_poly(float(p1[0, 0]), float(p1[0, 1]), sb):
        return 0.0
    if _fast_point_in_poly(float(p2[0, 0]), float(p2[0, 1]), sa):
        return 0.0
    return min(_fast_min_points_to_segments(p1, sb), _fast_min_points_to_segments(p2, sa))


def make_placed_item(set_id: int, tmpl: OrientedTemplate, cx_int: int, cy_int: int) -> PlacedItem:
    """Create a PlacedItem from template and integer scaled center (cx_int, cy_int)."""
    cx = cx_int / SCALE
    cy = cy_int / SCALE
    if tmpl.is_circle:
        r = tmpl.radius
        shape_dict = {
            "kind": "circle",
            "center": (cx, cy),
            "radius": r,
        }
    else:
        assert tmpl.exact_local_verts is not None
        verts = tmpl.exact_local_verts + np.array([cx, cy], dtype=np.float64)
        shape_dict = _precompute_poly_shape(verts)

    return PlacedItem(
        set_id=set_id,
        template=tmpl,
        cx_int=cx_int,
        cy_int=cy_int,
        cx=cx,
        cy=cy,
        shape_dict=shape_dict,
        inf_xmin=cx_int + tmpl.inf_xmin,
        inf_ymin=cy_int + tmpl.inf_ymin,
        inf_xmax=cx_int + tmpl.inf_xmax,
        inf_ymax=cy_int + tmpl.inf_ymax,
        uninf_xmin=cx + tmpl.uninf_xmin,
        uninf_ymin=cy + tmpl.uninf_ymin,
        uninf_xmax=cx + tmpl.uninf_xmax,
        uninf_ymax=cy + tmpl.uninf_ymax,
    )


def ifr_bounds_int(
    tmpl: OrientedTemplate, x_min_mm: float, x_max_mm: float, W: float, bound_eps: float = BOUND_EPS
) -> tuple[int, int, int, int] | None:
    """Compute Inner-Fit Rectangle integer bounds (tx_min, ty_min, tx_max, ty_max) for tmpl."""
    tx_min = int(math.ceil((x_min_mm - tmpl.uninf_xmin + bound_eps) * SCALE))
    tx_max = int(math.floor((x_max_mm - tmpl.uninf_xmax - bound_eps) * SCALE))
    ty_min = int(math.ceil((-tmpl.uninf_ymin + bound_eps) * SCALE))
    ty_max = int(math.floor((W - tmpl.uninf_ymax - bound_eps) * SCALE))
    if tx_min > tx_max or ty_min > ty_max:
        return None
    return tx_min, ty_min, tx_max, ty_max


def verify_candidate_exact(
    tmpl: OrientedTemplate,
    cx_int: int,
    cy_int: int,
    placed: list[PlacedItem],
    L: float,
    W: float,
    min_gap: float = 1.0002,
) -> bool:
    """Fast exact vector verification that candidate satisfies sheet bounds and gap >= min_gap."""
    cx = cx_int / SCALE
    cy = cy_int / SCALE
    xmin = cx + tmpl.uninf_xmin
    xmax = cx + tmpl.uninf_xmax
    ymin = cy + tmpl.uninf_ymin
    ymax = cy + tmpl.uninf_ymax
    if xmin < 0.0 or xmax > L or ymin < 0.0 or ymax > W:
        return False

    if tmpl.is_circle:
        cand_shape = {"kind": "circle", "center": (cx, cy), "radius": tmpl.radius}
    else:
        assert tmpl.exact_local_verts is not None
        cand_shape = _precompute_poly_shape(tmpl.exact_local_verts + np.array([cx, cy], dtype=np.float64))

    pad = min_gap + 0.05
    for item in placed:
        if item.uninf_xmax + pad < xmin or xmax + pad < item.uninf_xmin:
            continue
        if item.uninf_ymax + pad < ymin or ymax + pad < item.uninf_ymin:
            continue
        if _fast_exact_distance(cand_shape, item.shape_dict) < min_gap:
            return False
    return True


def find_feasible_vertices(
    tmpl: OrientedTemplate,
    placed: list[PlacedItem],
    nfp_cache: NFPCache,
    x_min_mm: float,
    x_max_mm: float,
    W: float,
) -> np.ndarray | None:
    """Compute all feasible placement vertices (K, 2) int64 inside [x_min_mm, x_max_mm] x [0, W]."""
    bounds = ifr_bounds_int(tmpl, x_min_mm, x_max_mm, W)
    if bounds is None:
        return None
    tx_min, ty_min, tx_max, ty_max = bounds

    ifr = [(tx_min, ty_min), (tx_max, ty_min), (tx_max, ty_max), (tx_min, ty_max)]
    if not placed:
        return np.asarray(ifr, dtype=np.int64)

    # BBox filter in inflated NFP space
    b_inf_xmin = tmpl.inf_xmin
    b_inf_ymin = tmpl.inf_ymin
    b_inf_xmax = tmpl.inf_xmax
    b_inf_ymax = tmpl.inf_ymax

    clip_paths: list[list[tuple[int, int]]] = []
    for item in placed:
        # Rough inflated AABB check: NFP(A, B) + (ax, ay) fits inside [ax + A.xmin - B.xmax, ax + A.xmax - B.xmin]
        if item.inf_xmax - b_inf_xmin < tx_min or item.inf_xmin - b_inf_xmax > tx_max:
            continue
        if item.inf_ymax - b_inf_ymin < ty_min or item.inf_ymin - b_inf_ymax > ty_max:
            continue

        nfp_paths, (nx0, ny0, nx1, ny1) = nfp_cache.get_nfp(item.template, tmpl)
        ax, ay = item.cx_int, item.cy_int
        if ax + nx1 < tx_min or ax + nx0 > tx_max or ay + ny1 < ty_min or ay + ny0 > ty_max:
            continue
        for ring in nfp_paths:
            clip_paths.append([(px + ax, py + ay) for px, py in ring])

    if not clip_paths:
        return np.asarray(ifr, dtype=np.int64)

    pc = pyclipper.Pyclipper()
    pc.AddPath(ifr, pyclipper.PT_SUBJECT, True)
    pc.AddPaths(clip_paths, pyclipper.PT_CLIP, True)
    feasible = pc.Execute(pyclipper.CT_DIFFERENCE, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
    if not feasible:
        return None

    pts = [pt for ring in feasible for pt in ring]
    if not pts:
        return None
    return np.asarray(pts, dtype=np.int64)


def find_best_placement(
    tmpl: OrientedTemplate,
    placed: list[PlacedItem],
    nfp_cache: NFPCache,
    W: float,
    x_limit_mm: float,
    cur_xmax_mm: float,
    score_mode: str = "bl",
    x_window_start_mm: float = 0.0,
    sheet_L_mm: float | None = None,
    best_score_cutoff: float = float("inf"),
) -> tuple[float, int, int] | None:
    """Find best feasible (score, cx_int, cy_int) for tmpl among placed items.

    score_mode:
      'bl': bottom-left (minimize uninf_xmin + 0.015 * uninf_ymin)
      'bl_tight': minimize uninf_xmax * 2.0 + uninf_xmin + 0.01 * uninf_ymin
      'tl': top-left (minimize uninf_xmin - 0.015 * uninf_ymax)
      'br': bottom-right (maximize uninf_xmax - 0.015 * uninf_ymin -> negate for min)
      'strip': minimize max(cur_xmax, uninf_xmax) * 8.0 + uninf_xmin + 0.02 * uninf_ymin
    """
    pts = find_feasible_vertices(tmpl, placed, nfp_cache, x_window_start_mm, x_limit_mm, W)
    if pts is None or len(pts) == 0:
        return None

    ux_min_int = int(round(tmpl.uninf_xmin * SCALE))
    ux_max_int = int(round(tmpl.uninf_xmax * SCALE))
    uy_min_int = int(round(tmpl.uninf_ymin * SCALE))
    uy_max_int = int(round(tmpl.uninf_ymax * SCALE))

    tx = pts[:, 0].astype(np.float64)
    ty = pts[:, 1].astype(np.float64)
    px_min = tx + ux_min_int
    px_max = tx + ux_max_int
    py_min = ty + uy_min_int
    py_max = ty + uy_max_int

    if score_mode == "bl":
        scores = px_min + 0.015 * py_min
    elif score_mode == "bl_tight":
        scores = px_max * 1.5 + px_min + 0.012 * py_min
    elif score_mode == "tl":
        scores = px_min - 0.015 * py_max
    elif score_mode == "br":
        # Used when jostling right against x_limit_mm
        scores = -px_max + 0.015 * py_min
    elif score_mode == "strip":
        cur_xmax_int = cur_xmax_mm * SCALE
        new_xmax = np.maximum(cur_xmax_int, px_max)
        scores = new_xmax * 8.0 + px_min + 0.02 * py_min
    else:
        scores = px_min + 0.015 * py_min

    min_idx = int(np.argmin(scores))
    min_score = float(scores[min_idx])
    if min_score >= best_score_cutoff:
        return None

    check_L = sheet_L_mm if sheet_L_mm is not None else x_limit_mm
    cx0 = int(pts[min_idx, 0])
    cy0 = int(pts[min_idx, 1])
    if verify_candidate_exact(tmpl, cx0, cy0, placed, check_L, W):
        return min_score, cx0, cy0

    order = np.argsort(scores, kind="mergesort")
    for idx in order[:8]:
        if int(idx) == min_idx:
            continue
        s_val = float(scores[idx])
        if s_val >= best_score_cutoff:
            break
        cx_i = int(pts[idx, 0])
        cy_i = int(pts[idx, 1])
        if verify_candidate_exact(tmpl, cx_i, cy_i, placed, check_L, W):
            return s_val, cx_i, cy_i
    return None
