"""Multi-strategy complete-set nesting optimizer for IT Hackathon 2026."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from checker import check_solution, compute_set_area, exact_shape_distance
from nesting.geometry import (
    BOUND_EPS,
    SCALE,
    OrientedTemplate,
    PieceSpec,
    build_oriented_template,
    build_piece_spec,
)
from nesting.nfp import (
    NFPCache,
    PlacedItem,
    find_best_placement,
    make_placed_item,
)


def _piece_buffered_area(piece: dict[str, Any], radius: float = 0.4999) -> float:
    if "vertices" in piece:
        return float(Polygon(piece["vertices"]).buffer(radius, quad_segs=32).area)
    r = float(piece["radius"])
    return math.pi * (r + radius) ** 2


def compute_upper_bound(input_data: dict[str, Any]) -> tuple[int, float, float]:
    """Compute rigorous theoretical upper bound n_upper, A_set, and A_buf_set."""
    L = float(input_data["L"])
    W = float(input_data["W"])
    pieces = input_data.get("pieces", [])
    if not pieces:
        return 0, 0.0, 0.0

    a_set = compute_set_area(input_data)
    a_buf_set = sum(int(p["quantity"]) * _piece_buffered_area(p, 0.4999) for p in pieces)
    n_area = int(math.floor((L * W) / a_set)) if a_set > 0 else 0
    n_buf = int(math.floor(((L + 1.0) * (W + 1.0)) / a_buf_set)) if a_buf_set > 0 else 0
    return min(n_area, n_buf), a_set, a_buf_set


def _normalize_angle(rad: float) -> float:
    twopi = 2.0 * math.pi
    v = rad % twopi
    return 0.0 if v >= twopi - 1e-12 else v


class TemplateLibrary:
    """Manages base and fine OrientedTemplates lazily for each PieceSpec."""

    def __init__(self, specs: list[PieceSpec], L: float, W: float) -> None:
        self.specs = specs
        self.L = L
        self.W = W
        self._next_tid = 0
        self._by_piece_angle: dict[tuple[int, int], OrientedTemplate] = {}
        self.base_templates: dict[int, list[OrientedTemplate]] = {}
        self.ext_templates: dict[int, list[OrientedTemplate]] = {}

        for s in specs:
            base_angs = self._select_base_angles(s)
            self.base_templates[s.piece_idx] = [self._get_or_build(s, a) for a in base_angs]
            self.ext_templates[s.piece_idx] = list(self.base_templates[s.piece_idx])

    def _fits_fabric(self, tmpl: OrientedTemplate) -> bool:
        w = tmpl.uninf_xmax - tmpl.uninf_xmin
        h = tmpl.uninf_ymax - tmpl.uninf_ymin
        return w <= self.L - 2 * BOUND_EPS and h <= self.W - 2 * BOUND_EPS

    def _get_or_build(self, spec: PieceSpec, angle_rad: float) -> OrientedTemplate:
        ang = _normalize_angle(angle_rad)
        key = (spec.piece_idx, int(round(ang * 10000)))
        existing = self._by_piece_angle.get(key)
        if existing is not None:
            return existing
        tmpl = build_oriented_template(spec, self._next_tid, ang)
        self._next_tid += 1
        self._by_piece_angle[key] = tmpl
        return tmpl

    def _select_base_angles(self, spec: PieceSpec) -> list[float]:
        if spec.is_circle or spec.sym_order == 0:
            return [0.0]
        if spec.sym_order == 4:
            raw = [spec.base_angle]
        elif spec.sym_order == 2:
            raw = [spec.base_angle, spec.base_angle + math.pi / 2.0]
        else:
            raw = [
                spec.base_angle,
                spec.base_angle + math.pi,
                spec.base_angle + math.pi / 2.0,
                spec.base_angle + 1.5 * math.pi,
            ]
        valid: list[float] = []
        for a in raw:
            t = self._get_or_build(spec, a)
            if self._fits_fabric(t):
                valid.append(t.angle_rad)
        if not valid:
            return [spec.base_angle]
        return valid

    def opposite_pair(self, tmpl: OrientedTemplate) -> list[OrientedTemplate]:
        """Return [tmpl] plus its 180-deg opposite if available in base/ext templates."""
        cands = self.ext_templates[tmpl.piece_idx]
        target = _normalize_angle(tmpl.angle_rad + math.pi)
        opp = None
        best_diff = 0.08
        for t in cands:
            diff = min(abs(t.angle_rad - target), 2.0 * math.pi - abs(t.angle_rad - target))
            if diff < best_diff:
                best_diff = diff
                opp = t
        if opp is not None and opp.template_id != tmpl.template_id:
            return [tmpl, opp]
        return [tmpl]

    def ensure_extended_angles(self, spec: PieceSpec) -> list[OrientedTemplate]:
        """Lazily build richer angle candidates for borderline Stage 3 search."""
        if len(self.ext_templates[spec.piece_idx]) > len(self.base_templates[spec.piece_idx]):
            return self.ext_templates[spec.piece_idx]
        if spec.is_circle or spec.sym_order == 0:
            return self.ext_templates[spec.piece_idx]

        extra_deg = [6, -6]
        if spec.sym_order == 1:
            extra_deg += [186, 174]
        candidates = [spec.base_angle + math.radians(d) for d in extra_deg]
        for rel in spec.hull_edge_angles[:1]:
            candidates.append(spec.base_angle + rel)
            if spec.sym_order == 1:
                candidates.append(spec.base_angle + rel + math.pi)

        existing = list(self.base_templates[spec.piece_idx])
        for a in candidates:
            ang = _normalize_angle(a)
            if all(
                min(abs(ang - t.angle_rad), 2.0 * math.pi - abs(ang - t.angle_rad)) > 0.045
                for t in existing
            ):
                t = self._get_or_build(spec, ang)
                if self._fits_fabric(t):
                    existing.append(t)
        self.ext_templates[spec.piece_idx] = existing
        return existing


def _pack_piece_list(
    tasks: list[tuple[int, PieceSpec]],
    templates_map: dict[int, list[OrientedTemplate]],
    nfp_cache: NFPCache,
    L_limit: float,
    W: float,
    score_mode: str = "bl_tight",
    sheet_L: float | None = None,
    use_window: bool = True,
    deadline: float | None = None,
) -> tuple[list[PlacedItem], float] | None:
    """Pack a sequence of (set_id, PieceSpec) into [0, L_limit] x [0, W] using monotonic sliding window."""
    placed: list[PlacedItem] = []
    cur_xmax = 0.0
    check_L = sheet_L if sheet_L is not None else L_limit
    prev_xmin_by_spec: dict[int, float] = {}

    for set_id, spec in tasks:
        if deadline is not None and time.perf_counter() > deadline:
            return None

        cands = templates_map[spec.piece_idx]
        best: tuple[float, OrientedTemplate, int, int] | None = None

        if use_window and len(placed) > 60 and score_mode in ("bl", "bl_tight", "tl", "strip"):
            spec_span = max(spec.obb_length, spec.obb_width)
            back_pad = 28.0 if score_mode in ("bl", "tl") else (0.75 * spec_span + 40.0)
            chunk_w = max(480.0, 1.45 * spec_span + 200.0)
            chunk_step = max(200.0, chunk_w - spec_span - 25.0)
            cursor = max(0.0, prev_xmin_by_spec.get(spec.piece_idx, 0.0) - back_pad)

            while cursor < L_limit - 1e-6:
                w_end = min(L_limit, cursor + chunk_w)
                chunk_best: tuple[float, OrientedTemplate, int, int] | None = None
                for tmpl in cands:
                    cutoff = chunk_best[0] if chunk_best is not None else float("inf")
                    res = find_best_placement(
                        tmpl,
                        placed,
                        nfp_cache,
                        W,
                        w_end,
                        cur_xmax,
                        score_mode=score_mode,
                        x_window_start_mm=cursor,
                        sheet_L_mm=check_L,
                        best_score_cutoff=cutoff,
                    )
                    if res is not None and (chunk_best is None or res[0] < chunk_best[0]):
                        chunk_best = (res[0], tmpl, res[1], res[2])

                if chunk_best is not None:
                    best_xmin = chunk_best[2] / SCALE + chunk_best[1].uninf_xmin
                    if best_xmin <= cursor + chunk_step + 20.0 or w_end >= L_limit - 1e-6:
                        best = chunk_best
                        break
                if w_end >= L_limit - 1e-6:
                    best = chunk_best
                    break
                cursor += chunk_step

        if best is None:
            for tmpl in cands:
                cutoff = best[0] if best is not None else float("inf")
                res = find_best_placement(
                    tmpl,
                    placed,
                    nfp_cache,
                    W,
                    L_limit,
                    cur_xmax,
                    score_mode=score_mode,
                    x_window_start_mm=0.0,
                    sheet_L_mm=check_L,
                    best_score_cutoff=cutoff,
                )
                if res is not None and (best is None or res[0] < best[0]):
                    best = (res[0], tmpl, res[1], res[2])

        if best is None:
            return None

        item = make_placed_item(set_id, best[1], best[2], best[3])
        placed.append(item)
        if item.uninf_xmax > cur_xmax:
            cur_xmax = item.uninf_xmax
        prev_xmin_by_spec[spec.piece_idx] = item.uninf_xmin

    return placed, cur_xmax


def _build_global_tasks(
    specs: list[PieceSpec],
    k_sets: int,
    order_key: str = "area",
    custom_order: list[int] | None = None,
) -> list[tuple[int, PieceSpec]]:
    """Build stratified task list across k_sets (all large pieces first, small pockets last)."""
    if custom_order is not None:
        ordered_specs = [specs[idx] for idx in custom_order]
    elif order_key == "wave4":
        ordered_specs = sorted(specs, key=lambda s: s.area, reverse=True)
        tasks: list[tuple[int, PieceSpec]] = []
        for wave_start in range(1, k_sets + 1, 4):
            wave_end = min(k_sets, wave_start + 3)
            for spec in ordered_specs:
                for sid in range(wave_start, wave_end + 1):
                    for _ in range(spec.quantity):
                        tasks.append((sid, spec))
        return tasks
    elif order_key == "obb_len":
        ordered_specs = sorted(specs, key=lambda s: (s.obb_length, s.area), reverse=True)
    elif order_key == "hull_area":
        ordered_specs = sorted(specs, key=lambda s: (s.hull_area, s.area), reverse=True)
    else:
        ordered_specs = sorted(specs, key=lambda s: s.area, reverse=True)

    tasks = []
    for spec in ordered_specs:
        for sid in range(1, k_sets + 1):
            for _ in range(spec.quantity):
                tasks.append((sid, spec))
    return tasks


def _items_fit_translation_dx(block: list[PlacedItem], dx: float, min_gap: float = 1.001) -> bool:
    """Check if shifting block by (+dx, 0) clears the original block with Euclidean gap >= min_gap."""
    shifted: list[dict[str, Any]] = []
    shifted_bbox: list[tuple[float, float, float, float]] = []
    for it in block:
        if it.shape_dict["kind"] == "circle":
            cx, cy = it.shape_dict["center"]
            shifted.append({"kind": "circle", "center": (cx + dx, cy), "radius": it.shape_dict["radius"]})
        else:
            shifted.append({"kind": "polygon", "verts": it.shape_dict["verts"] + np.array([dx, 0.0], dtype=np.float64)})
        shifted_bbox.append((it.uninf_xmin + dx, it.uninf_ymin, it.uninf_xmax + dx, it.uninf_ymax))

    pad = min_gap + 0.05
    for idx_s, s_shape in enumerate(shifted):
        sminx, sminy, smaxx, smaxy = shifted_bbox[idx_s]
        for it in block:
            if it.uninf_xmax + pad < sminx or smaxx + pad < it.uninf_xmin:
                continue
            if it.uninf_ymax + pad < sminy or smaxy + pad < it.uninf_ymin:
                continue
            if exact_shape_distance(s_shape, it.shape_dict) < min_gap:
                return False
    return True


def _find_periodic_pitch(block: list[PlacedItem], a_block: float, W: float) -> float:
    """Binary search exact minimal horizontal pitch dx for periodic tiling of block."""
    xmin = min(it.uninf_xmin for it in block)
    xmax = max(it.uninf_xmax for it in block)
    span = xmax - xmin
    lo = max(1.0, a_block / W)
    hi = span + 1.02

    while not _items_fit_translation_dx(block, hi):
        hi += 1.0

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _items_fit_translation_dx(block, mid):
            hi = mid
        else:
            lo = mid
    return hi + 0.005


def _tile_and_infill(
    block: list[PlacedItem],
    sets_per_block: int,
    pitch_dx: float,
    specs: list[PieceSpec],
    lib: TemplateLibrary,
    nfp_cache: NFPCache,
    L: float,
    W: float,
    deadline: float,
) -> tuple[int, list[PlacedItem]]:
    """Tile block periodically across [0, L] and greedily infill additional complete sets."""
    xmin = min(it.uninf_xmin for it in block)
    xmax = max(it.uninf_xmax for it in block)
    placed: list[PlacedItem] = []
    cur_set_offset = 0
    tile_idx = 0

    while True:
        shift_x = tile_idx * pitch_dx - xmin + BOUND_EPS
        if shift_x + xmax > L - BOUND_EPS:
            break
        shift_int = int(round(shift_x * SCALE))
        for it in block:
            placed.append(make_placed_item(cur_set_offset + it.set_id, it.template, it.cx_int + shift_int, it.cy_int))
        cur_set_offset += sets_per_block
        tile_idx += 1

    n_sets = cur_set_offset
    if not placed:
        return 0, []

    ordered_specs = sorted(specs, key=lambda s: s.area, reverse=True)
    max_dim = max((max(s.obb_length, s.obb_width) for s in specs), default=500.0)
    while time.perf_counter() < deadline:
        next_sid = n_sets + 1
        trial_placed = list(placed)
        cur_xmax = max(it.uninf_xmax for it in trial_placed)
        ok = True
        for spec in ordered_specs:
            for _ in range(spec.quantity):
                best = None
                w_start = max(0.0, cur_xmax - max_dim - 250.0) if len(trial_placed) > 80 else 0.0
                for tmpl in lib.base_templates[spec.piece_idx]:
                    res = find_best_placement(
                        tmpl,
                        trial_placed,
                        nfp_cache,
                        W,
                        L,
                        cur_xmax,
                        score_mode="bl_tight",
                        x_window_start_mm=w_start,
                        sheet_L_mm=L,
                    )
                    if res is not None and (best is None or res[0] < best[0]):
                        best = (res[0], tmpl, res[1], res[2])
                if best is None and w_start > 0.0:
                    for tmpl in lib.base_templates[spec.piece_idx]:
                        res = find_best_placement(
                            tmpl,
                            trial_placed,
                            nfp_cache,
                            W,
                            L,
                            cur_xmax,
                            score_mode="bl_tight",
                            x_window_start_mm=0.0,
                            sheet_L_mm=L,
                        )
                        if res is not None and (best is None or res[0] < best[0]):
                            best = (res[0], tmpl, res[1], res[2])
                if best is None:
                    ok = False
                    break
                item = make_placed_item(next_sid, best[1], best[2], best[3])
                trial_placed.append(item)
                if item.uninf_xmax > cur_xmax:
                    cur_xmax = item.uninf_xmax
            if not ok:
                break
        if ok:
            placed = trial_placed
            n_sets = next_sid
        else:
            break

    return n_sets, placed


def _jostle_compact(
    items: list[PlacedItem],
    lib: TemplateLibrary,
    nfp_cache: NFPCache,
    W: float,
    L_target: float,
    max_piece_dim: float,
    passes: int = 2,
    deadline: float | None = None,
) -> tuple[list[PlacedItem], float]:
    """Run fast windowed bidirectional Right-then-Left jostle compaction."""
    cur_items = list(items)
    cur_xmax = max((it.uninf_xmax for it in cur_items), default=0.0)

    for _ in range(passes):
        if deadline is not None and time.perf_counter() > deadline:
            break
        wall = cur_xmax

        # Right pass against wall = cur_xmax using local window
        right_order = sorted(cur_items, key=lambda it: it.uninf_xmax, reverse=True)
        right_placed: list[PlacedItem] = []
        ok = True
        for orig in right_order:
            if deadline is not None and time.perf_counter() > deadline:
                ok = False
                break
            cands = lib.opposite_pair(orig.template)
            best = None
            w_start = max(0.0, orig.uninf_xmin - 250.0)
            for tmpl in cands:
                cutoff = best[0] if best is not None else float("inf")
                res = find_best_placement(
                    tmpl,
                    right_placed,
                    nfp_cache,
                    W,
                    wall,
                    wall,
                    score_mode="br",
                    x_window_start_mm=w_start,
                    sheet_L_mm=wall,
                    best_score_cutoff=cutoff,
                )
                if res is not None and (best is None or res[0] < best[0]):
                    best = (res[0], tmpl, res[1], res[2])
            if best is None and w_start > 0.0:
                for tmpl in cands:
                    cutoff = best[0] if best is not None else float("inf")
                    res = find_best_placement(
                        tmpl,
                        right_placed,
                        nfp_cache,
                        W,
                        wall,
                        wall,
                        score_mode="br",
                        x_window_start_mm=0.0,
                        sheet_L_mm=wall,
                        best_score_cutoff=cutoff,
                    )
                    if res is not None and (best is None or res[0] < best[0]):
                        best = (res[0], tmpl, res[1], res[2])
            if best is None:
                ok = False
                break
            right_placed.append(make_placed_item(orig.set_id, best[1], best[2], best[3]))
        if not ok:
            break

        # Left pass against 0 using local window
        left_order = sorted(right_placed, key=lambda it: it.uninf_xmin)
        left_placed: list[PlacedItem] = []
        new_xmax = 0.0
        for orig in left_order:
            if deadline is not None and time.perf_counter() > deadline:
                ok = False
                break
            cands = lib.opposite_pair(orig.template)
            best = None
            w_start = max(0.0, orig.uninf_xmin - max_piece_dim - 250.0)
            w_end = min(wall + 10.0, orig.uninf_xmax + 250.0)
            for tmpl in cands:
                cutoff = best[0] if best is not None else float("inf")
                res = find_best_placement(
                    tmpl,
                    left_placed,
                    nfp_cache,
                    W,
                    w_end,
                    new_xmax,
                    score_mode="bl",
                    x_window_start_mm=w_start,
                    sheet_L_mm=wall + 10.0,
                    best_score_cutoff=cutoff,
                )
                if res is not None and (best is None or res[0] < best[0]):
                    best = (res[0], tmpl, res[1], res[2])
            if best is None:
                for tmpl in cands:
                    cutoff = best[0] if best is not None else float("inf")
                    res = find_best_placement(
                        tmpl,
                        left_placed,
                        nfp_cache,
                        W,
                        wall + 10.0,
                        new_xmax,
                        score_mode="bl",
                        x_window_start_mm=0.0,
                        sheet_L_mm=wall + 10.0,
                        best_score_cutoff=cutoff,
                    )
                    if res is not None and (best is None or res[0] < best[0]):
                        best = (res[0], tmpl, res[1], res[2])
            if best is None:
                ok = False
                break
            it_new = make_placed_item(orig.set_id, best[1], best[2], best[3])
            left_placed.append(it_new)
            if it_new.uninf_xmax > new_xmax:
                new_xmax = it_new.uninf_xmax

        if not ok:
            break
        if new_xmax <= cur_xmax - 0.1:
            cur_items = left_placed
            cur_xmax = new_xmax
            if cur_xmax <= L_target - BOUND_EPS:
                break
        else:
            break

    return cur_items, cur_xmax


def items_to_output_dict(items: list[PlacedItem], specs: list[PieceSpec]) -> dict[str, Any]:
    """Reconstruct exact JSON output directly from original PieceSpec vertices/radii."""
    spec_map = {s.piece_id: s for s in specs}
    placements: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda x: (x.set_id, x.template.piece_idx)):
        spec = spec_map[it.template.piece_id]
        if spec.is_circle:
            placements.append({
                "set_id": int(it.set_id),
                "piece_id": spec.piece_id,
                "center": [round(float(it.cx), 10), round(float(it.cy), 10)],
            })
        else:
            assert spec.local_verts is not None
            c = it.template.cos_t
            s = it.template.sin_t
            px = spec.local_verts[:, 0]
            py = spec.local_verts[:, 1]
            qx = it.cx + c * px - s * py
            qy = it.cy + s * px + c * py
            verts = [[round(float(x), 10), round(float(y), 10)] for x, y in zip(qx, qy)]
            placements.append({
                "set_id": int(it.set_id),
                "piece_id": spec.piece_id,
                "vertices": verts,
            })
    return {"placements": placements}


def solve_instance(input_data: dict[str, Any], time_limit: float = 95.0, seed: int = 42) -> dict[str, Any]:
    """Solve one complete-set 2D irregular nesting instance within time_limit seconds."""
    t_start = time.perf_counter()
    deadline = t_start + max(5.0, time_limit)

    L = float(input_data["L"])
    W = float(input_data["W"])
    pieces_raw = input_data.get("pieces", [])
    if not pieces_raw:
        return {"placements": []}

    n_upper, a_set, _ = compute_upper_bound(input_data)
    if n_upper <= 0:
        return {"placements": []}

    specs = [build_piece_spec(i, p) for i, p in enumerate(pieces_raw)]
    max_piece_dim = max((max(s.obb_length, s.obb_width) for s in specs), default=500.0)
    pieces_per_set = sum(s.quantity for s in specs)
    lib = TemplateLibrary(specs, L, W)
    nfp_cache = NFPCache()

    best_n = 0
    best_items: list[PlacedItem] = []

    def try_commit(n_cand: int, items_cand: list[PlacedItem]) -> bool:
        nonlocal best_n, best_items
        if n_cand <= best_n:
            return False
        out_cand = items_to_output_dict(items_cand, specs)
        chk = check_solution(input_data, out_cand)
        if chk["valid"] and chk["n"] == n_cand:
            best_n = n_cand
            best_items = items_cand
            return True
        return False

    # ------------------------------------------------------------------
    # STAGE 1: Column-Filling Periodic Tiling + Leftover Greedy Infill
    # ------------------------------------------------------------------
    s1_deadline = min(deadline, t_start + min(6.0, time_limit * 0.12))
    col_len = max(350.0, max(s.obb_length for s in specs))
    k_col = max(1, min(n_upper, 6, int(round((col_len * W * 0.78) / a_set))))
    blk_sizes = sorted({1, k_col})

    best_blk_candidate: tuple[float, list[PlacedItem], int, float] | None = None
    for k_blk in blk_sizes:
        if time.perf_counter() > s1_deadline or best_n >= n_upper:
            break
        blk_limit = min(L, col_len * 1.65 + 100.0)
        if k_blk * a_set > blk_limit * W * 0.85:
            blk_limit = L
        blk_tasks = _build_global_tasks(specs, k_blk, order_key="obb_len")
        blk_res = _pack_piece_list(
            blk_tasks,
            lib.base_templates,
            nfp_cache,
            L_limit=blk_limit,
            W=W,
            score_mode="bl",
            sheet_L=blk_limit,
            use_window=False,
            deadline=s1_deadline,
        )
        if blk_res is None and blk_limit < L:
            blk_res = _pack_piece_list(
                blk_tasks,
                lib.base_templates,
                nfp_cache,
                L_limit=L,
                W=W,
                score_mode="bl",
                sheet_L=L,
                use_window=False,
                deadline=s1_deadline,
            )
        if blk_res is None:
            continue
        blk_items, _ = blk_res
        pitch = _find_periodic_pitch(blk_items, a_set * k_blk, W)
        pitch_per_set = pitch / k_blk
        if best_blk_candidate is None or pitch_per_set < best_blk_candidate[0]:
            best_blk_candidate = (pitch_per_set, blk_items, k_blk, pitch)

    if best_blk_candidate is not None and time.perf_counter() < s1_deadline + 3.0:
        _, blk_items, k_blk, pitch = best_blk_candidate
        n_tiled, tiled_items = _tile_and_infill(
            blk_items, k_blk, pitch, specs, lib, nfp_cache, L, W, min(deadline, s1_deadline + 3.0)
        )
        try_commit(n_tiled, tiled_items)
        if best_n >= n_upper:
            return items_to_output_dict(best_items, specs)

    # ------------------------------------------------------------------
    # STAGE 2: Predictive Jump & Binary Search Multi-Set Global Packing
    # ------------------------------------------------------------------
    strategies = [
        ("obb_len", "bl"),
        ("area", "bl"),
        ("obb_len", "tl"),
    ]
    max_global_items = 1100
    x_cap = max(L * 1.30, L + max_piece_dim + 150.0)
    failed_k: dict[int, tuple[float, list[PlacedItem]]] = {}
    tested_k: set[int] = set()
    hi_fail = n_upper + 1

    def evaluate_k(k_target: int, strat_list: list[tuple[str, str]]) -> tuple[bool, float, list[PlacedItem] | None]:
        tested_k.add(k_target)
        best_k_items: list[PlacedItem] | None = None
        best_k_xmax = float("inf")
        for s_idx, (okey, smode) in enumerate(strat_list):
            if time.perf_counter() > deadline - 1.5:
                break
            tasks = _build_global_tasks(specs, k_target, order_key=okey)
            res = _pack_piece_list(
                tasks,
                lib.base_templates,
                nfp_cache,
                L_limit=x_cap,
                W=W,
                score_mode=smode,
                sheet_L=x_cap,
                use_window=True,
                deadline=deadline - 1.0,
            )
            if res is None:
                continue
            t_items, t_xmax = res
            if t_xmax < best_k_xmax:
                best_k_xmax = t_xmax
                best_k_items = t_items
            if t_xmax <= L - BOUND_EPS:
                if try_commit(k_target, t_items):
                    return True, t_xmax, t_items
            if best_k_xmax < float("inf"):
                set_pitch = best_k_xmax / max(1, k_target)
                if s_idx == 0 and (best_k_xmax - L) > 0.75 * set_pitch:
                    break
                if s_idx >= 1 and (best_k_xmax - L) > 0.50 * set_pitch:
                    break
        return False, best_k_xmax, best_k_items

    if best_n < n_upper and (best_n + 1) * pieces_per_set <= max_global_items and time.perf_counter() < deadline - 2.0:
        if best_n == 0:
            k_next = max(1, int(math.floor((L * W * 0.78) / a_set)))
        else:
            k_next = min(n_upper, max(best_n + 1, int(math.floor((L * W * 0.825) / a_set))))
        max_k_allowed = min(n_upper, max_global_items // max(1, pieces_per_set))
        k_next = min(k_next, max_k_allowed)

        while best_n < n_upper and best_n + 1 < hi_fail and k_next >= best_n + 1 and time.perf_counter() < deadline - 2.0:
            if k_next * pieces_per_set > max_global_items:
                break
            if k_next in tested_k:
                # Pick midpoint in (best_n, hi_fail)
                cands_k = [c for c in range(best_n + 1, hi_fail) if c not in tested_k and c * pieces_per_set <= max_global_items]
                if not cands_k:
                    break
                k_next = cands_k[len(cands_k) // 2]

            # Use 1 fast strategy during binary/jump probes; full 5 only when narrowing onto borderline
            is_jump_probe = k_next > best_n + 1 and hi_fail > best_n + 2
            strat_subset = strategies[:1] if is_jump_probe else strategies
            ok, k_xmax, k_items = evaluate_k(k_next, strat_subset)
            if ok:
                if best_n >= n_upper or best_n + 1 >= hi_fail:
                    break
                est = int(math.floor(k_next * (L / max(1.0, k_xmax))))
                if est <= best_n:
                    k_next = best_n + 1
                elif est >= hi_fail:
                    k_next = (best_n + hi_fail) // 2
                else:
                    k_next = est
                k_next = min(k_next, max_k_allowed)
            else:
                hi_fail = min(hi_fail, k_next)
                if k_items is not None:
                    failed_k[k_next] = (k_xmax, k_items)
                if best_n + 1 >= hi_fail:
                    break
                if k_items is None or k_xmax == float("inf"):
                    k_next = (best_n + hi_fail) // 2
                else:
                    est = int(math.floor(k_next * (L / k_xmax)))
                    k_next = max(best_n + 1, min(hi_fail - 1, est))

    # ------------------------------------------------------------------
    # STAGE 3: Fast Windowed Jostle + Borderline Extended Search
    # ------------------------------------------------------------------
    while best_n < n_upper and time.perf_counter() < deadline - 2.0:
        k_border = best_n + 1
        if k_border * pieces_per_set > max_global_items:
            break

        if k_border not in failed_k:
            if k_border in tested_k:
                break
            ok, b_xmax, b_items = evaluate_k(k_border, strategies)
            if ok:
                continue
            if b_items is None:
                break
            failed_k[k_border] = (b_xmax, b_items)

        b_xmax, b_items = failed_k[k_border]

        # Fast windowed Jostle compaction
        if b_xmax <= L * 1.14 and time.perf_counter() < deadline - 1.5:
            j_items, j_xmax = _jostle_compact(
                b_items,
                lib,
                nfp_cache,
                W,
                L,
                max_piece_dim=max_piece_dim,
                passes=2,
                deadline=deadline - 1.0,
            )
            if j_xmax < b_xmax:
                b_xmax = j_xmax
                b_items = j_items
                failed_k[k_border] = (b_xmax, b_items)
            if b_xmax <= L - BOUND_EPS:
                if try_commit(k_border, b_items):
                    continue

        # Early exit for speed tie-breaker when +1 set is clearly unreachable
        target_util = (k_border * a_set) / (L * W)
        overflow_sets = (b_xmax - L) / max(1.0, b_xmax / max(1, k_border))
        if overflow_sets > 0.48 or b_xmax > L * 1.030 or target_util > 0.94:
            break

        # Borderline deep search (within 0.48 set / 3.0% strip length)
        if time.perf_counter() < deadline - 3.0 and k_border * pieces_per_set <= 600:
            rng = random.Random(seed + k_border)
            top_specs = sorted(specs, key=lambda s: s.area, reverse=True)[:2]
            for s in top_specs:
                if time.perf_counter() > deadline - 2.5:
                    break
                lib.ensure_extended_angles(s)

            cur_order = [s.piece_idx for s in sorted(specs, key=lambda s: s.area, reverse=True)]
            stagnant = 0
            advanced = False
            for it_idx in range(5):
                if time.perf_counter() > deadline - 2.0 or stagnant >= 3:
                    break
                cand_order = list(cur_order)
                if len(cand_order) >= 2:
                    i = rng.randrange(len(cand_order))
                    j = min(len(cand_order) - 1, max(0, i + rng.choice([-2, -1, 1, 2])))
                    cand_order[i], cand_order[j] = cand_order[j], cand_order[i]

                smode = "bl" if it_idx % 2 == 0 else "tl"
                tasks = _build_global_tasks(specs, k_border, custom_order=cand_order)
                res = _pack_piece_list(
                    tasks,
                    lib.ext_templates,
                    nfp_cache,
                    L_limit=min(x_cap, b_xmax + 120.0),
                    W=W,
                    score_mode=smode,
                    sheet_L=x_cap,
                    use_window=True,
                    deadline=deadline - 1.5,
                )
                if res is None:
                    stagnant += 1
                    continue
                c_items, c_xmax = res
                if c_xmax <= L - BOUND_EPS:
                    if try_commit(k_border, c_items):
                        advanced = True
                        break
                if c_xmax < b_xmax - 1.0:
                    b_xmax = c_xmax
                    b_items = c_items
                    cur_order = cand_order
                    stagnant = 0
                    if c_xmax <= L * 1.03 and time.perf_counter() < deadline - 2.0:
                        j_items, j_xmax = _jostle_compact(
                            c_items,
                            lib,
                            nfp_cache,
                            W,
                            L,
                            max_piece_dim=max_piece_dim,
                            passes=2,
                            deadline=deadline - 1.5,
                        )
                        if j_xmax <= L - BOUND_EPS:
                            if try_commit(k_border, j_items):
                                advanced = True
                                break
                        if j_xmax < b_xmax:
                            b_xmax = j_xmax
                            b_items = j_items
                else:
                    stagnant += 1

            if advanced:
                continue

        break

    return items_to_output_dict(best_items, specs)
