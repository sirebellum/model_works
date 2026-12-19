"""Geometry-aware thickening modes, Taubin transition smoothing, and region stack evaluation."""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .async_jobs import JobCancelled, ProgressCallback, yield_to_main_thread
from .diagnostics import (
    SelectionGeodesicReport,
    StackSummaryReport,
    ThickeningModeReport,
)
from .geodesic import (
    CREASE_BEVEL_WINDOW_MM,
    _step_crease_ref_normal,
    build_selection_geodesic_report,
    compute_falloff_weights,
    compute_geodesic_distances,
    evaluate_selection_history,
)
from .mesh_cache import MeshGraph

DEFAULT_MITER_CLAMP = 1.5
DEFAULT_SHARP_EDGE_ANGLE_DEG = 35.0
DEFAULT_MIN_FLOOR_RAMP_FRAC = 0.15
DEFAULT_MAX_THICKEN_SLOPE = 0.50
DEFAULT_TAUBIN_LAMBDA = 0.50
DEFAULT_TAUBIN_MU = -0.53
DEFAULT_CORE_SMOOTH_BLEND = 0.08
CAUTION_TAPER_CURVES = ("SMOOTHSTEP", "LINEAR", "EASE_OUT", "EASE_IN")

AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "NEG_Y": (0.0, -1.0, 0.0),
    "POS_Y": (0.0, 1.0, 0.0),
    "NEG_X": (-1.0, 0.0, 0.0),
    "POS_X": (1.0, 0.0, 0.0),
    "NEG_Z": (0.0, 0.0, -1.0),
    "POS_Z": (0.0, 0.0, 1.0),
}


@dataclass
class RegionParams:
    """Pure-Python representation of a PrintGuard reinforcement region."""

    name: str = "Region"
    enabled: bool = True
    seed_vertices: list[int] = field(default_factory=list)
    selection_history: list[dict[str, Any]] = field(default_factory=list)
    seed_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    spread_mm: float = 3.0
    falloff_mm: float = 1.5
    crease_stop_enabled: bool = False
    crease_angle_deg: float = 55.0
    crease_width_mm: float = CREASE_BEVEL_WINDOW_MM
    thickness_mode: str = "MIN_FLOOR"
    target_thickness_mm: float = 1.2
    delta_thickness_mm: float = 0.4
    smooth_iterations: int = 2
    direction_bias: str = "AUTO_INTERIOR"
    backface_bias: float = 0.85
    edge_preserve_strength: float = 0.85
    flip_backface_side: bool = False
    sharp_edge_angle_deg: float = DEFAULT_SHARP_EDGE_ANGLE_DEG
    miter_clamp: float = DEFAULT_MITER_CLAMP
    thicken_threshold_enabled: bool = False
    thicken_threshold_mm: float = 0.7
    caution_taper_enabled: bool = False
    caution_taper_curve: str = "SMOOTHSTEP"
    caution_taper_span: float = 1.0
    caution_danger_mm: float = 0.7
    caution_safe_mm: float = 1.1


def compute_caution_taper_weights(
    thickness_mm: np.ndarray,
    *,
    danger_mm: float,
    safe_mm: float,
    enabled: bool,
    curve: str = "SMOOTHSTEP",
    span: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Compute ``[0, 1]`` taper weights across the Caution zone (``danger_mm`` to ``safe_mm``).

    Returns ``(weights, taper_end_mm)`` where ``1.0`` applies below ``danger_mm`` and
    weights roll off smoothly to ``0.0`` at ``taper_end_mm`` inside the Caution band.
    """
    n_verts = int(thickness_mm.shape[0])
    d = max(float(danger_mm), 0.0)
    s = max(float(safe_mm), d)
    sp = float(np.clip(span, 0.05, 1.0))
    taper_end = d + sp * max(s - d, 0.0)
    if not enabled or n_verts == 0:
        return np.ones(n_verts, dtype=np.float32), float(s)

    width = taper_end - d
    if width <= 1e-5:
        return (thickness_mm < d).astype(np.float32), float(d)

    u = np.clip((thickness_mm - np.float32(d)) / np.float32(width), 0.0, 1.0).astype(np.float32)
    curve_id = str(curve).upper().strip()
    if curve_id == "LINEAR":
        g = 1.0 - u
    elif curve_id == "EASE_OUT":
        g = 1.0 - (u * u)
    elif curve_id == "EASE_IN":
        one_minus = 1.0 - u
        g = one_minus * one_minus
    else:
        g = 1.0 - (u * u * (3.0 - 2.0 * u))

    g = np.where(thickness_mm <= np.float32(d), np.float32(1.0), g)
    g = np.where(thickness_mm >= np.float32(taper_end), np.float32(0.0), g)
    return np.clip(g, 0.0, 1.0).astype(np.float32), float(taper_end)


def _apply_caution_floor_taper(
    thickness_mm: np.ndarray,
    floor_deficit_mm: np.ndarray,
    boundary_deficit_mm: float,
    danger_mm: float,
    taper_end_mm: float,
    taper_w: np.ndarray,
) -> np.ndarray:
    """Extend Danger-boundary floor deficit smoothly across ``danger_mm..taper_end_mm``."""
    d_lim = np.float32(max(float(danger_mm), 0.0))
    end_lim = np.float32(max(float(taper_end_mm), float(d_lim)))
    b_def = np.float32(max(float(boundary_deficit_mm), 0.0))
    in_caution = (thickness_mm > d_lim) & (thickness_mm < end_lim)
    return np.where(
        thickness_mm <= d_lim,
        floor_deficit_mm,
        np.where(in_caution, b_def * taper_w, np.float32(0.0)),
    ).astype(np.float32)


def compute_thickness_eligibility(
    thickness_mm: np.ndarray,
    threshold_mm: float,
    enabled: bool,
) -> np.ndarray:
    """Return ``[0, 1]`` eligibility gate restricting thickening below ``threshold_mm``."""
    n_verts = int(thickness_mm.shape[0])
    if not enabled or n_verts == 0:
        return np.ones(n_verts, dtype=np.float32)

    thresh = max(float(threshold_mm), 1e-4)
    ramp_w = min(0.08, 0.15 * thresh)
    if ramp_w <= 1e-5:
        return (thickness_mm < thresh).astype(np.float32)

    t = np.clip((thresh - thickness_mm) / ramp_w, 0.0, 1.0)
    elig = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return np.where(thickness_mm < thresh, elig, np.float32(0.0)).astype(np.float32)


def compute_smoothed_normals(graph: MeshGraph, iterations: int = 2) -> np.ndarray:
    """Smooth vertex normals across 1-ring neighbors using vectorized numpy ``bincount``."""
    normals = graph.normals.astype(np.float32, copy=True)
    n_verts = normals.shape[0]
    if n_verts == 0 or iterations <= 0 or graph.edge_src.shape[0] == 0:
        return normals

    raw_deg = graph.indptr[1:] - graph.indptr[:-1]
    has_nbrs = raw_deg > 0
    safe_deg = np.maximum(raw_deg, 1).astype(np.float32)[:, None]
    src = graph.edge_src
    dst = graph.indices

    for _ in range(iterations):
        nbr_sum = np.empty_like(normals)
        for c in range(3):
            nbr_sum[:, c] = np.bincount(src, weights=normals[dst, c], minlength=n_verts)
        mean_n = nbr_sum / safe_deg
        blended = np.where(has_nbrs[:, None], 0.5 * normals + 0.5 * mean_n, normals)
        norms = np.linalg.norm(blended, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-12
        normals[valid] = (blended[valid] / norms[valid]).astype(np.float32)

    return normals


def compute_smoothed_normals_active(
    graph: MeshGraph,
    active_mask: np.ndarray,
    iterations: int = 2,
) -> np.ndarray:
    """Smooth vertex normals restricted to edges touching ``active_mask``."""
    normals = graph.normals.astype(np.float32, copy=True)
    n_verts = normals.shape[0]
    if n_verts == 0 or iterations <= 0 or graph.edge_src.shape[0] == 0 or not np.any(active_mask):
        return normals

    e_mask = active_mask[graph.edge_src] | active_mask[graph.indices]
    if not np.any(e_mask):
        return normals
    src = graph.edge_src[e_mask]
    dst = graph.indices[e_mask]
    deg = np.bincount(src, minlength=n_verts).astype(np.float32)[:, None]
    has = (deg[:, 0] > 0) & active_mask
    if not np.any(has):
        return normals
    safe_deg = np.maximum(deg, 1.0)

    for _ in range(int(iterations)):
        nbr_sum = np.empty_like(normals)
        for c in range(3):
            nbr_sum[:, c] = np.bincount(src, weights=normals[dst, c], minlength=n_verts)
        blended = np.where(has[:, None], 0.5 * normals + 0.5 * (nbr_sum / safe_deg), normals)
        norms = np.linalg.norm(blended, axis=1, keepdims=True)
        valid = (norms[:, 0] > 1e-12) & has
        normals[valid] = (blended[valid] / norms[valid]).astype(np.float32)

    return normals


def _compute_bilateral_smoothed_normals_active(
    graph: MeshGraph,
    active_mask: np.ndarray,
    iterations: int = 4,
    edge_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth active vertex normals weighted by normal similarity to avoid rim tilting."""
    normals = graph.normals.astype(np.float32, copy=True)
    n_verts = normals.shape[0]
    if n_verts == 0 or iterations <= 0 or graph.edge_src.shape[0] == 0 or not np.any(active_mask):
        return normals

    e_mask = active_mask[graph.edge_src] | active_mask[graph.indices]
    if edge_mask is not None:
        e_mask = e_mask & edge_mask
    if not np.any(e_mask):
        return normals
    src = graph.edge_src[e_mask]
    dst = graph.indices[e_mask]
    e_w = (np.clip(np.sum(graph.normals[src] * graph.normals[dst], axis=1), 0.0, 1.0) ** 2).astype(
        np.float32
    )
    w_sum = np.bincount(src, weights=e_w, minlength=n_verts).astype(np.float32)
    has = (w_sum > 1e-6) & active_mask
    if not np.any(has):
        return normals
    safe_w = np.maximum(w_sum, 1e-6)[:, None]

    for _ in range(int(iterations)):
        nbr_sum = np.empty_like(normals)
        for c in range(3):
            nbr_sum[:, c] = np.bincount(src, weights=e_w * normals[dst, c], minlength=n_verts)
        blended = np.where(has[:, None], 0.5 * normals + 0.5 * (nbr_sum / safe_w), normals)
        norms = np.linalg.norm(blended, axis=1, keepdims=True)
        valid = (norms[:, 0] > 1e-12) & has
        normals[valid] = (blended[valid] / norms[valid]).astype(np.float32)

    return normals


def compute_displacement_slope_envelope(
    graph: MeshGraph,
    raw_disp_mm: np.ndarray,
    *,
    max_slope: float = DEFAULT_MAX_THICKEN_SLOPE,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 55.0,
    crease_width_mm: float = CREASE_BEVEL_WINDOW_MM,
    allow_mask: np.ndarray | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Enforce a 1-Lipschitz slope ceiling across connected surface edges.

    Propagates ``env[v] >= env[u] - max_slope * edge_len_mm`` outward from steep
    displacement cliffs (such as false-thick rims beside thin faces or selection rims)
    so thickening tapers organically instead of forming hotdog-bun bulges.
    """
    env = np.asarray(raw_disp_mm, dtype=np.float32).copy()
    if allow_mask is not None:
        env = np.where(allow_mask, env, np.float32(0.0)).astype(np.float32)
    n_verts = env.shape[0]
    slope = max(float(max_slope), 1e-3)
    if n_verts == 0 or graph.edge_src.shape[0] == 0:
        return env

    src = graph.edge_src
    dst = graph.indices
    elen = graph.edge_lengths_mm
    can_prop = (env[src] > 1e-4) & (env[src] - np.float32(slope) * elen > env[dst] + 1e-5)
    if allow_mask is not None:
        can_prop = can_prop & allow_mask[src] & allow_mask[dst]
    if crease_stop_enabled:
        can_prop = can_prop & (graph.edge_dihedral_deg < float(crease_angle_deg))
    if not np.any(can_prop):
        return env

    seed_verts = np.unique(src[can_prop])
    heap: list[tuple[float, int]] = [(-float(env[u]), int(u)) for u in seed_verts]
    heapq.heapify(heap)

    indptr = graph.indptr
    verts = graph.verts
    local_to_mm = float(graph.local_to_mm)
    edge_dih = graph.edge_dihedral_deg
    normals = graph.normals
    crease_lim = float(crease_angle_deg)
    eff_width_mm = max(float(crease_width_mm), 0.0)
    use_gradual = eff_width_mm > 1e-6
    is_crease = graph.vertex_max_dihedral_deg >= crease_lim
    cos_thresh = float(np.cos(np.deg2rad(crease_lim)))
    ref_normals = normals.copy() if crease_stop_enabled else None
    pops = 0
    last_yield = time.perf_counter()

    while heap:
        pops += 1
        if (pops & 2047) == 0:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelled("Slope envelope propagation cancelled")
            last_yield = yield_to_main_thread(last_yield)
        neg_d, u = heapq.heappop(heap)
        du = -neg_d
        if du < float(env[u]) - 1e-6:
            continue
        if crease_stop_enabled:
            assert ref_normals is not None
            u_is_crease = bool(is_crease[u])
            rx = float(ref_normals[u, 0])
            ry = float(ref_normals[u, 1])
            rz = float(ref_normals[u, 2])
            ux = float(verts[u, 0])
            uy = float(verts[u, 1])
            uz = float(verts[u, 2])
        else:
            u_is_crease = False
            rx = ry = rz = 0.0
            ux = uy = uz = 0.0
        start = int(indptr[u])
        end = int(indptr[u + 1])
        for ei in range(start, end):
            v = int(dst[ei])
            if allow_mask is not None and not bool(allow_mask[v]):
                continue
            if crease_stop_enabled:
                e_dih = float(edge_dih[ei])
                if e_dih >= crease_lim:
                    continue
                v_cr = bool(is_crease[v])
                vnx = float(normals[v, 0])
                vny = float(normals[v, 1])
                vnz = float(normals[v, 2])
                if (u_is_crease or (use_gradual and not v_cr)) and (
                    rx * vnx + ry * vny + rz * vnz
                ) <= cos_thresh:
                    continue
            else:
                v_cr = False
                vnx = vny = vnz = 0.0
            edge_len = float(elen[ei])
            cand = du - slope * edge_len
            if cand > float(env[v]) + 1e-5:
                env[v] = cand
                if crease_stop_enabled:
                    assert ref_normals is not None
                    ref_normals[v, 0], ref_normals[v, 1], ref_normals[v, 2] = (
                        _step_crease_ref_normal(
                            rx,
                            ry,
                            rz,
                            vnx,
                            vny,
                            vnz,
                            edge_len,
                            ux=ux,
                            uy=uy,
                            uz=uz,
                            vx=float(verts[v, 0]),
                            vy=float(verts[v, 1]),
                            vz=float(verts[v, 2]),
                            local_to_mm=local_to_mm,
                            u_unguarded_seed=False,
                            u_is_crease=u_is_crease,
                            v_is_crease=v_cr,
                            crease_width_mm=eff_width_mm,
                        )
                    )
                heapq.heappush(heap, (-cand, v))

    return env


def _smooth_scalar_active(
    graph: MeshGraph,
    field: np.ndarray,
    active_mask: np.ndarray,
    iterations: int = 4,
    alpha: float = 0.45,
    *,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 55.0,
    vertex_weights: np.ndarray | None = None,
    edge_mask: np.ndarray | None = None,
    edge_weights: np.ndarray | None = None,
    min_field: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth a scalar per-vertex field locally across edges touching ``active_mask``."""
    out = np.asarray(field, dtype=np.float32).copy()
    n_verts = out.shape[0]
    if n_verts == 0 or iterations <= 0 or graph.edge_src.shape[0] == 0 or not np.any(active_mask):
        return out
    e_mask = active_mask[graph.edge_src] | active_mask[graph.indices]
    if edge_mask is not None:
        e_mask = e_mask & edge_mask
    if crease_stop_enabled:
        e_mask = e_mask & (graph.edge_dihedral_deg < float(crease_angle_deg))
    if not np.any(e_mask):
        return out
    src = graph.edge_src[e_mask]
    dst = graph.indices[e_mask]
    if edge_weights is not None:
        ew = np.maximum(np.asarray(edge_weights, dtype=np.float32)[e_mask], 0.0)
        deg = np.bincount(src, weights=ew, minlength=n_verts).astype(np.float32)
        has = (deg > 1e-6) & active_mask
        safe_deg = np.maximum(deg, 1e-6)
    else:
        ew = None
        deg = np.bincount(src, minlength=n_verts).astype(np.float32)
        has = (deg > 0) & active_mask
        safe_deg = np.maximum(deg, 1.0)
    if not np.any(has):
        return out
    a = float(np.clip(alpha, 0.0, 1.0))
    if vertex_weights is not None:
        vw = np.clip(np.asarray(vertex_weights, dtype=np.float32), 0.0, 1.0)
        step_a = np.where(has, np.float32(a) * vw, np.float32(0.0)).astype(np.float32)
    else:
        step_a = None
    for _ in range(int(iterations)):
        w_vals = (ew * out[dst]) if ew is not None else out[dst]
        nbr = np.bincount(src, weights=w_vals, minlength=n_verts).astype(np.float32)
        mean_v = nbr / safe_deg
        if step_a is not None:
            out = ((1.0 - step_a) * out + step_a * mean_v).astype(np.float32)
        else:
            out = np.where(has, (1.0 - a) * out + a * mean_v, out).astype(np.float32)
        if min_field is not None:
            out = np.maximum(out, min_field).astype(np.float32)
    return out


def _relax_backface_rim_displacement(
    graph: MeshGraph,
    disp_local: np.ndarray,
    sel_mask: np.ndarray,
    scores: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 55.0,
) -> np.ndarray:
    """Relax displacement vectors across cloth rims while keeping front detail anchored."""
    n_verts = disp_local.shape[0]
    if n_verts == 0 or graph.edge_src.shape[0] == 0 or not np.any(sel_mask):
        return disp_local

    e_mask = sel_mask[graph.edge_src] & sel_mask[graph.indices]
    if allow_mask is not None:
        e_mask = e_mask & allow_mask[graph.edge_src] & allow_mask[graph.indices]
    if crease_stop_enabled:
        e_mask = e_mask & (graph.edge_dihedral_deg < float(crease_angle_deg))
    if not np.any(e_mask):
        return disp_local

    med_edge = float(np.median(graph.edge_lengths_mm[e_mask]))
    if med_edge >= 0.55:
        return disp_local
    vec_iters = int(np.clip(round(0.70 / max(med_edge, 0.03)), 0, 28))
    if vec_iters == 0:
        return disp_local

    is_rim = sel_mask & (
        (graph.vertex_max_dihedral_deg >= 12.0) | ((scores > 0.22) & (scores < 0.80))
    )
    if not np.any(is_rim):
        return disp_local

    rim_band = _smooth_scalar_active(
        graph,
        is_rim.astype(np.float32),
        sel_mask,
        iterations=min(8, max(2, vec_iters // 3)),
        alpha=0.5,
        crease_stop_enabled=crease_stop_enabled,
        crease_angle_deg=crease_angle_deg,
    )
    front_protect = np.clip((scores - 0.12) / 0.25, 0.0, 1.0)
    relax_w = np.where(
        sel_mask,
        np.clip(rim_band * 3.0, 0.0, 1.0) * (0.20 + 0.80 * front_protect),
        np.float32(0.0),
    ).astype(np.float32)
    if allow_mask is not None:
        relax_w = np.where(allow_mask, relax_w, np.float32(0.0)).astype(np.float32)

    src = graph.edge_src[e_mask]
    dst = graph.indices[e_mask]
    inv_w = (1.0 / np.maximum(graph.edge_lengths_mm[e_mask], 0.015)).astype(np.float32)
    w_deg = np.bincount(src, weights=inv_w, minlength=n_verts).astype(np.float32)
    has_r = (w_deg > 1e-6) & (relax_w > 1e-3)
    if not np.any(has_r):
        return disp_local
    safe_w = np.maximum(w_deg, 1e-6)[:, None]

    cur_vec = disp_local.astype(np.float32, copy=True)
    for _ in range(vec_iters):
        vs = np.empty_like(cur_vec)
        for c in range(3):
            vs[:, c] = np.bincount(src, weights=inv_w * cur_vec[dst, c], minlength=n_verts)
        mean_v = vs / safe_w
        step = 0.5 * relax_w[:, None] * (mean_v - cur_vec)
        step[~has_r] = 0.0
        cur_vec = cur_vec + step
    return cur_vec


def _find_flipped_triangles(graph: MeshGraph, deformed_verts: np.ndarray) -> np.ndarray:
    """Return indices of triangles whose face normal flipped (> 90 deg) relative to baseline."""
    n_tris = graph.tris.shape[0]
    if n_tris == 0 or graph.verts.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)

    moved = np.any(np.abs(deformed_verts - graph.verts) > 1e-7, axis=1)
    if not np.any(moved):
        return np.zeros((0,), dtype=np.int32)

    tris = graph.tris
    tri_mask = moved[tris[:, 0]] | moved[tris[:, 1]] | moved[tris[:, 2]]
    if not np.any(tri_mask):
        return np.zeros((0,), dtype=np.int32)

    sub_idx = np.flatnonzero(tri_mask)
    sub_tris = tris[sub_idx]
    if graph.face_normals is not None and graph.face_normals.shape[0] == n_tris:
        base_n = graph.face_normals[sub_idx]
    else:
        b0 = graph.verts[sub_tris[:, 0]]
        b1 = graph.verts[sub_tris[:, 1]]
        b2 = graph.verts[sub_tris[:, 2]]
        base_cross = np.cross(b1 - b0, b2 - b0)
        b_len = np.linalg.norm(base_cross, axis=1, keepdims=True)
        base_n = np.where(b_len > 1e-12, base_cross / np.maximum(b_len, 1e-12), 0.0)

    d0 = deformed_verts[sub_tris[:, 0]]
    d1 = deformed_verts[sub_tris[:, 1]]
    d2 = deformed_verts[sub_tris[:, 2]]
    new_cross = np.cross(d1 - d0, d2 - d0)
    new_mag = np.linalg.norm(new_cross, axis=1)
    dots = np.sum(new_cross * base_n, axis=1)
    base_mag = np.linalg.norm(base_n, axis=1)
    flipped_sub = (base_mag > 1e-6) & (new_mag > 1e-12) & np.isfinite(dots) & (dots < -1e-12)
    return sub_idx[flipped_sub].astype(np.int32)


def count_flipped_faces(graph: MeshGraph, deformed_verts: np.ndarray) -> int:
    """Count triangles whose face normal flipped (> 90 deg) relative to baseline."""
    return int(_find_flipped_triangles(graph, deformed_verts).shape[0])


def compute_ledge_jump_mm(
    graph: MeshGraph,
    base_verts: np.ndarray,
    cur_verts: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute max neighbor normal-displacement step (mm) across the transition boundary."""
    if graph.edge_src.shape[0] == 0 or graph.verts.shape[0] == 0:
        return 0.0
    safe_scale = max(float(graph.local_to_mm), 1e-6)
    disp_n_mm = np.sum((cur_verts - base_verts) * graph.normals, axis=1) * np.float32(safe_scale)

    wu = weights[graph.edge_src]
    wv = weights[graph.indices]
    in_transition = ((wu > 1e-6) | (wv > 1e-6)) & ~((wu >= 0.999) & (wv >= 0.999))
    if not np.any(in_transition):
        return 0.0
    jumps = np.abs(
        disp_n_mm[graph.edge_src[in_transition]] - disp_n_mm[graph.indices[in_transition]]
    )
    return float(np.max(jumps))


def compute_backface_scores(
    verts: np.ndarray,
    normals: np.ndarray,
    direction_bias: str = "AUTO_INTERIOR",
    seed_normal: tuple[float, float, float] | None = None,
    outward_hit_mask: np.ndarray | None = None,
    ao_openness: np.ndarray | None = None,
    flip_backface_side: bool = False,
) -> np.ndarray:
    """Compute per-vertex ``[0, 1]`` score indicating back/interior side (1.0 = thicken more)."""
    n_verts = verts.shape[0]
    if n_verts == 0:
        return np.zeros((0,), dtype=np.float32)

    if direction_bias in AXIS_VECTORS:
        axis = np.asarray(AXIS_VECTORS[direction_bias], dtype=np.float32)
        dots = normals @ axis
        scores = np.clip(0.5 * (1.0 + dots), 0.0, 1.0).astype(np.float32)

    elif direction_bias == "USER_PICKED" and seed_normal is not None:
        sn = np.asarray(seed_normal, dtype=np.float32)
        sn_len = float(np.linalg.norm(sn))
        if sn_len > 1e-8:
            sn = sn / sn_len
            dots = normals @ sn
            scores = np.clip(0.5 * (1.0 - dots), 0.0, 1.0).astype(np.float32)
        else:
            scores = np.full(n_verts, 0.5, dtype=np.float32)

    else:
        centroid = np.mean(verts, axis=0, keepdims=True)
        to_center = centroid - verts
        tc_norm = np.linalg.norm(to_center, axis=1, keepdims=True)
        valid = tc_norm[:, 0] > 1e-12
        inward_dir = np.zeros_like(to_center)
        inward_dir[valid] = to_center[valid] / tc_norm[valid]
        centroid_score = np.clip(0.5 * (1.0 + np.sum(normals * inward_dir, axis=1)), 0.0, 1.0)

        if ao_openness is not None and len(ao_openness) == n_verts:
            occ_score = 1.0 - np.clip(ao_openness.astype(np.float32), 0.0, 1.0)
            scores = np.clip(0.75 * occ_score + 0.25 * centroid_score, 0.0, 1.0).astype(np.float32)
        elif outward_hit_mask is not None and len(outward_hit_mask) == n_verts:
            occ_score = outward_hit_mask.astype(np.float32)
            scores = np.clip(0.65 * occ_score + 0.35 * centroid_score, 0.0, 1.0).astype(np.float32)
        else:
            scores = centroid_score.astype(np.float32)

    if flip_backface_side:
        scores = (1.0 - scores).astype(np.float32)
    return scores


def compute_region_displacement(
    graph: MeshGraph,
    thickness_mm: np.ndarray,
    weights: np.ndarray,
    params: RegionParams,
    smoothed_normals: np.ndarray | None = None,
    outward_hit_mask: np.ndarray | None = None,
    ao_openness: np.ndarray | None = None,
    metrics_out: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    *,
    precomputed_elig: np.ndarray | None = None,
    precomputed_taper: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """Compute local-space displacement vectors ``(V, 3)`` for a single region."""
    n_verts = graph.verts.shape[0]
    elig = (
        precomputed_elig
        if precomputed_elig is not None
        else compute_thickness_eligibility(
            thickness_mm,
            float(params.thicken_threshold_mm),
            bool(params.thicken_threshold_enabled),
        )
    )
    if precomputed_taper is not None:
        taper_w, taper_end_mm = precomputed_taper
    else:
        taper_w, taper_end_mm = compute_caution_taper_weights(
            thickness_mm,
            danger_mm=float(params.caution_danger_mm),
            safe_mm=float(params.caution_safe_mm),
            enabled=bool(params.caution_taper_enabled),
            curve=str(params.caution_taper_curve),
            span=float(params.caution_taper_span),
        )
    eff_weights = (weights * elig * taper_w).astype(np.float32)
    if n_verts == 0 or not np.any(eff_weights > 1e-6):
        if metrics_out is not None:
            metrics_out["clamp_activations"] = 0
        return np.zeros((n_verts, 3), dtype=np.float32)

    safe_scale = max(float(graph.local_to_mm), 1e-6)
    mode = params.thickness_mode
    sel_mask = eff_weights > 1e-4
    allow_mask: np.ndarray | None = None
    if params.thicken_threshold_enabled:
        allow_mask = thickness_mm < float(params.thicken_threshold_mm)
    if params.caution_taper_enabled:
        taper_mask = thickness_mm < float(taper_end_mm)
        allow_mask = taper_mask if allow_mask is None else (allow_mask & taper_mask)
    if params.crease_stop_enabled:
        allow_mask = sel_mask if allow_mask is None else (allow_mask & sel_mask)

    smooth_iters = max(int(params.smooth_iterations), 0)
    eff_max_slope = (
        DEFAULT_MAX_THICKEN_SLOPE
        if smooth_iters == 0
        else max(0.15, DEFAULT_MAX_THICKEN_SLOPE / (1.0 + 0.12 * smooth_iters))
    )

    def _apply_envelope_and_c1(raw_mm: np.ndarray, iters_s1: int = 6) -> np.ndarray:
        env = compute_displacement_slope_envelope(
            graph,
            raw_mm,
            max_slope=eff_max_slope,
            crease_stop_enabled=bool(params.crease_stop_enabled),
            crease_angle_deg=float(params.crease_angle_deg),
            crease_width_mm=float(params.crease_width_mm),
            allow_mask=allow_mask,
            cancel_event=cancel_event,
        )
        if np.any(env > raw_mm + 1e-5):
            act = env > 1e-4
            if allow_mask is not None:
                act = act & allow_mask
            s1 = _smooth_scalar_active(
                graph,
                env,
                act,
                iterations=iters_s1,
                alpha=0.50,
                crease_stop_enabled=bool(params.crease_stop_enabled),
                crease_angle_deg=float(params.crease_angle_deg),
            )
            out = _smooth_scalar_active(
                graph,
                np.maximum(s1, raw_mm * 0.95),
                act,
                iterations=max(2, iters_s1 // 2),
                alpha=0.45,
                crease_stop_enabled=bool(params.crease_stop_enabled),
                crease_angle_deg=float(params.crease_angle_deg),
            )
        else:
            out = env

        if smooth_iters > 0 and graph.edge_src.shape[0] > 0:
            src = graph.edge_src
            dst = graph.indices
            n_dot = np.sum(graph.normals[src] * graph.normals[dst], axis=1)
            zero_v = out <= 1e-5
            if allow_mask is not None:
                zero_v = zero_v | (~allow_mask)
            rim_zero_e = (zero_v[src] != zero_v[dst]) & (n_dot < 0.75)
            valid_e = ~rim_zero_e
            if params.crease_stop_enabled:
                valid_e = valid_e & (graph.edge_dihedral_deg < float(params.crease_angle_deg))

            # 1. Transition band: Caution taper + geodesic falloff (0 < eff_weights < 0.98)
            smooth_w = np.where(
                (eff_weights > 1e-4) & (eff_weights < 0.98),
                np.float32(1.0),
                np.float32(0.0),
            ).astype(np.float32)

            # 2. Smooth-surface cliff/boundary edges where displacement jumps (> 8% of peak)
            cliff_zone = np.zeros(n_verts, dtype=bool)
            max_out = float(np.max(out)) if out.size > 0 else 0.0
            if max_out > 1e-5:
                cliff_e = valid_e & (np.abs(out[src] - out[dst]) > (0.08 * max_out))
                if allow_mask is not None:
                    cliff_e = cliff_e & (
                        (allow_mask[src] != allow_mask[dst])
                        | (eff_weights[src] < 0.98)
                        | (eff_weights[dst] < 0.98)
                    )
                else:
                    cliff_e = cliff_e & ((eff_weights[src] < 0.98) | (eff_weights[dst] < 0.98))
                if np.any(cliff_e):
                    cliff_v = np.zeros(n_verts, dtype=bool)
                    cliff_v[src[cliff_e]] = True
                    cliff_v[dst[cliff_e]] = True
                    if allow_mask is not None:
                        cliff_v &= allow_mask
                    cliff_zone |= cliff_v
                    smooth_w = np.maximum(smooth_w, cliff_v.astype(np.float32))
                    if smooth_iters >= 3:
                        hop_weights = (
                            (0.55,)
                            if smooth_iters < 8
                            else ((0.65, 0.30) if smooth_iters < 14 else (0.70, 0.45, 0.20))
                        )
                        frontier = cliff_v
                        for hop_w in hop_weights:
                            em = valid_e & (frontier[src] | frontier[dst])
                            nxt = np.zeros(n_verts, dtype=bool)
                            if np.any(em):
                                nxt[src[em]] = True
                                nxt[dst[em]] = True
                            nxt &= ~frontier
                            if allow_mask is not None:
                                nxt &= allow_mask
                            if not np.any(nxt):
                                break
                            cliff_zone |= nxt
                            smooth_w = np.maximum(
                                smooth_w, nxt.astype(np.float32) * np.float32(hop_w)
                            )
                            frontier = frontier | nxt

            if allow_mask is not None:
                smooth_w = np.where(allow_mask, smooth_w, np.float32(0.0)).astype(np.float32)

            act_s = smooth_w > 1e-4
            if np.any(act_s):
                e_act = valid_e & (act_s[src] | act_s[dst])
                med_edge = float(np.median(graph.edge_lengths_mm[e_act])) if np.any(e_act) else 0.25
                density_scale = float(np.clip(0.25 / max(med_edge, 0.05), 1.0, 3.0))
                n_passes = int(np.clip(round(smooth_iters * 1.5 * density_scale), 1, 48))
                core_protect = (eff_weights >= 0.98) & (~cliff_zone)
                core_floor = np.where(
                    core_protect, raw_mm * np.float32(0.92), np.float32(0.0)
                ).astype(np.float32)
                out = _smooth_scalar_active(
                    graph,
                    out,
                    act_s,
                    iterations=n_passes,
                    alpha=0.50,
                    crease_stop_enabled=bool(params.crease_stop_enabled),
                    crease_angle_deg=float(params.crease_angle_deg),
                    vertex_weights=smooth_w,
                    edge_mask=valid_e,
                    min_field=core_floor,
                )

        if allow_mask is not None:
            out = np.where(allow_mask, out, np.float32(0.0)).astype(np.float32)
        return out

    def _floor_half_disp(target_val: float, *, soft_ramp: bool) -> tuple[np.ndarray, np.ndarray]:
        deficit = target_val - thickness_mm
        if soft_ramp:
            ramp_w = max(min(0.15, DEFAULT_MIN_FLOOR_RAMP_FRAC * target_val), 1e-4)

            def _shape(d_arr: np.ndarray) -> np.ndarray:
                u = np.clip(d_arr / ramp_w, 0.0, 1.0)
                return np.where(
                    d_arr >= ramp_w,
                    d_arr,
                    np.where(d_arr > 0.0, ramp_w * (u * u * (2.0 - u)), 0.0),
                )
        else:

            def _shape(d_arr: np.ndarray) -> np.ndarray:
                return np.maximum(0.0, d_arr)

        shaped_def = _shape(deficit)
        if params.caution_taper_enabled:
            d_lim = max(float(params.caution_danger_mm), 0.0)
            b_def = float(_shape(np.array([target_val - d_lim], dtype=np.float32))[0])
            tapered = _apply_caution_floor_taper(
                thickness_mm, shaped_def, b_def, d_lim, taper_end_mm, taper_w
            )
            raw_mm = (0.5 * tapered * weights * elig).astype(np.float32)
        else:
            raw_mm = (0.5 * shaped_def * eff_weights).astype(np.float32)
        return raw_mm, deficit

    bf_scores: np.ndarray | None = None
    if mode == "MIN_FLOOR":
        target = float(params.target_thickness_mm)
        raw_disp, deficit = _floor_half_disp(target, soft_ramp=True)
        disp_mm = _apply_envelope_and_c1(raw_disp, iters_s1=6)

        if metrics_out is not None and np.any(sel_mask):
            sel_def = np.maximum(0.0, deficit[sel_mask])
            untouched = float(np.mean(thickness_mm[sel_mask] >= target) * 100.0)
            pos_def = sel_def[sel_def > 0.0]
            metrics_out.update(
                {
                    "min_floor_target_mm": target,
                    "min_floor_pct_untouched": untouched,
                    "min_floor_mean_deficit_mm": float(np.mean(pos_def)) if pos_def.size else 0.0,
                    "min_floor_max_boost_mm": float(np.max(disp_mm[sel_mask])) * 2.0,
                }
            )

    elif mode == "ADDITIVE":
        half_delta = np.full(n_verts, float(params.delta_thickness_mm) * 0.5, dtype=np.float32)
        raw_disp = (half_delta * eff_weights).astype(np.float32)
        disp_mm = _apply_envelope_and_c1(raw_disp, iters_s1=4)
        if metrics_out is not None:
            metrics_out["additive_requested_delta_mm"] = float(params.delta_thickness_mm)

    elif mode == "BACKFACE_WEIGHTED":
        if params.target_thickness_mm > 0.0:
            raw_base, _ = _floor_half_disp(float(params.target_thickness_mm), soft_ramp=True)
        else:
            base_mm = np.full(n_verts, float(params.delta_thickness_mm) * 0.5, dtype=np.float32)
            raw_base = (base_mm * eff_weights).astype(np.float32)
        env_base = _apply_envelope_and_c1(raw_base, iters_s1=5)
        scores = compute_backface_scores(
            graph.verts,
            graph.normals,
            direction_bias=params.direction_bias,
            seed_normal=params.seed_normal,
            outward_hit_mask=outward_hit_mask,
            ao_openness=ao_openness,
            flip_backface_side=bool(params.flip_backface_side),
        )
        if graph.edge_src.shape[0] > 0 and np.any(sel_mask):
            e_sel = sel_mask[graph.edge_src] | sel_mask[graph.indices]
            med_e_sc = float(np.median(graph.edge_lengths_mm[e_sel])) if np.any(e_sel) else 1.0
            if med_e_sc < 0.6:
                sc_iters = int(np.clip(round(0.30 / max(med_e_sc, 0.03)), 0, 16))
                if sc_iters > 0:
                    sc_ew = (
                        np.clip(
                            np.sum(
                                graph.normals[graph.edge_src] * graph.normals[graph.indices],
                                axis=1,
                            ),
                            0.15,
                            1.0,
                        )
                        ** 2
                    ).astype(np.float32)
                    sc_active = (sel_mask & allow_mask) if allow_mask is not None else sel_mask
                    scores = _smooth_scalar_active(
                        graph,
                        scores,
                        sc_active,
                        iterations=sc_iters,
                        alpha=0.5,
                        crease_stop_enabled=bool(params.crease_stop_enabled),
                        crease_angle_deg=float(params.crease_angle_deg),
                        edge_weights=sc_ew,
                    )
        bf_scores = scores
        bias = float(np.clip(params.backface_bias, 0.0, 1.0))
        side_factor = (1.0 - bias) + 2.0 * bias * scores
        disp_mm = (env_base * side_factor).astype(np.float32)

        if metrics_out is not None and np.any(sel_mask):
            s_sel = scores[sel_mask]
            front_m = sel_mask & (scores < 0.4)
            back_m = sel_mask & (scores > 0.6)
            neut_m = sel_mask & (scores >= 0.4) & (scores <= 0.6)
            n_sel = float(np.sum(sel_mask))

            if ao_openness is not None and len(ao_openness) == n_verts:
                ao_vals = ao_openness
            elif outward_hit_mask is not None and len(outward_hit_mask) == n_verts:
                ao_vals = (~outward_hit_mask).astype(np.float32)
            else:
                ao_vals = 1.0 - scores

            ao_f = float(np.mean(ao_vals[front_m])) if np.any(front_m) else 0.0
            ao_b = float(np.mean(ao_vals[back_m])) if np.any(back_m) else 0.0
            disp_f = float(np.mean(disp_mm[front_m])) if np.any(front_m) else 0.0
            disp_b = float(np.mean(disp_mm[back_m])) if np.any(back_m) else 0.0
            if disp_f > 1e-6:
                ratio = disp_b / disp_f
            else:
                ratio = disp_b / 1e-4 if disp_b > 0 else 1.0
            metrics_out.update(
                {
                    "backface_bias": bias,
                    "backface_flipped_override": bool(params.flip_backface_side),
                    "backface_pct_front": 100.0 * float(np.sum(front_m)) / n_sel,
                    "backface_pct_back": 100.0 * float(np.sum(back_m)) / n_sel,
                    "backface_pct_neutral": 100.0 * float(np.sum(neut_m)) / n_sel,
                    "backface_ao_front": ao_f,
                    "backface_ao_back": ao_b,
                    "backface_disp_front_mm": disp_f,
                    "backface_disp_back_mm": disp_b,
                    "backface_ratio": float(ratio),
                    "_scores": s_sel,
                }
            )

    elif mode == "EDGE_PRESERVING":
        raw_base, _ = _floor_half_disp(float(params.target_thickness_mm), soft_ramp=False)
        env_base = _apply_envelope_and_c1(raw_base, iters_s1=5)
        sharp_deg = float(np.clip(params.sharp_edge_angle_deg, 10.0, 170.0))
        low_deg = 0.55 * sharp_deg
        high_deg = min(170.0, 1.45 * sharp_deg)
        span = max(high_deg - low_deg, 1.0)
        t = np.clip((graph.vertex_max_dihedral_deg - low_deg) / span, 0.0, 1.0)
        sharpness = t * t * (3.0 - 2.0 * t)
        strength = float(np.clip(params.edge_preserve_strength, 0.0, 1.0))
        edge_factor = np.maximum(0.05, 1.0 - strength * sharpness)
        disp_mm = (env_base * edge_factor).astype(np.float32)

        if metrics_out is not None and np.any(sel_mask):
            sharp_mask = sel_mask & (graph.vertex_max_dihedral_deg >= sharp_deg)
            flat_mask = sel_mask & (graph.vertex_max_dihedral_deg < sharp_deg)
            n_sel = int(np.sum(sel_mask))
            n_sharp = int(np.sum(sharp_mask))
            flat_d = float(np.mean(disp_mm[flat_mask])) if np.any(flat_mask) else 0.0
            sharp_d = float(np.mean(disp_mm[sharp_mask])) if np.any(sharp_mask) else 0.0
            if sharp_d > 1e-6:
                ratio = flat_d / sharp_d
            else:
                ratio = 1.0 if flat_d == 0 else 99.0
            metrics_out.update(
                {
                    "edge_sharp_angle_deg": sharp_deg,
                    "edge_sharp_vert_count": n_sharp,
                    "edge_sharp_vert_pct": 100.0 * float(n_sharp) / float(max(n_sel, 1)),
                    "edge_flat_disp_mm": flat_d,
                    "edge_sharp_disp_mm": sharp_d,
                    "edge_flat_to_edge_ratio": float(ratio),
                }
            )

    else:
        disp_mm = np.zeros(n_verts, dtype=np.float32)

    if mode == "EDGE_PRESERVING":
        disp_dir = graph.normals
    elif smoothed_normals is not None:
        disp_dir = smoothed_normals
    else:
        act_d = disp_mm > 1e-5
        if np.any(act_d) and graph.edge_src.shape[0] > 0:
            e_act = act_d[graph.edge_src] | act_d[graph.indices]
            med_edge = float(np.median(graph.edge_lengths_mm[e_act])) if np.any(e_act) else 0.1
            max_d = float(np.max(disp_mm[act_d]))
            n_iters = int(np.clip(round(max_d / max(med_edge, 0.05)), 2, 12))
            if mode == "BACKFACE_WEIGHTED":
                disp_dir = _compute_bilateral_smoothed_normals_active(
                    graph, act_d, iterations=min(n_iters, 4)
                )
            else:
                disp_dir = compute_smoothed_normals_active(graph, act_d, iterations=n_iters)
        else:
            disp_dir = graph.normals

    # Miter-spike and hard max-displacement safety clamp
    disp_before_clamp = disp_mm.copy()
    miter_limit = max(float(params.miter_clamp), 0.5)
    if mode != "EDGE_PRESERVING" and graph.vertex_max_dihedral_deg.shape[0] == n_verts:
        sharp_corner = graph.vertex_max_dihedral_deg > 110.0
        if np.any(sharp_corner):
            half_ang = np.deg2rad(np.minimum(graph.vertex_max_dihedral_deg, 170.0) * 0.5)
            miter_factor = np.where(
                sharp_corner,
                np.clip(np.cos(half_ang) * miter_limit, 0.40, 1.0),
                1.0,
            ).astype(np.float32)
            disp_mm = disp_mm * miter_factor

    max_req = max(float(params.target_thickness_mm), float(params.delta_thickness_mm), 0.5)
    abs_cap_mm = max_req * max(miter_limit, 1.0)
    disp_mm = np.clip(disp_mm, 0.0, abs_cap_mm).astype(np.float32)

    clamp_count = int(np.sum(sel_mask & (disp_mm < disp_before_clamp - 1e-6)))
    if metrics_out is not None:
        metrics_out["clamp_activations"] = clamp_count
        metrics_out["additive_miter_clamps"] = clamp_count if mode == "ADDITIVE" else 0
        metrics_out["additive_mean_normal_shift_mm"] = (
            float(np.mean(disp_mm[sel_mask])) if np.any(sel_mask) else 0.0
        )
        metrics_out["disp_mm_array"] = disp_mm

    disp_local = ((disp_mm / np.float32(safe_scale))[:, None] * disp_dir).astype(np.float32)
    if mode == "BACKFACE_WEIGHTED" and bf_scores is not None:
        disp_local = _relax_backface_rim_displacement(
            graph,
            disp_local,
            sel_mask,
            bf_scores,
            allow_mask=allow_mask,
            crease_stop_enabled=bool(params.crease_stop_enabled),
            crease_angle_deg=float(params.crease_angle_deg),
        )
        if metrics_out is not None and np.any(sel_mask):
            final_disp_mm = (np.linalg.norm(disp_local, axis=1) * np.float32(safe_scale)).astype(
                np.float32
            )
            metrics_out["disp_mm_array"] = final_disp_mm
            front_m = sel_mask & (bf_scores < 0.4)
            back_m = sel_mask & (bf_scores > 0.6)
            disp_f = float(np.mean(final_disp_mm[front_m])) if np.any(front_m) else 0.0
            disp_b = float(np.mean(final_disp_mm[back_m])) if np.any(back_m) else 0.0
            ratio = (disp_b / disp_f) if disp_f > 1e-6 else (disp_b / 1e-4 if disp_b > 0 else 1.0)
            metrics_out["backface_disp_front_mm"] = disp_f
            metrics_out["backface_disp_back_mm"] = disp_b
            metrics_out["backface_ratio"] = float(ratio)
            metrics_out["additive_mean_normal_shift_mm"] = float(np.mean(final_disp_mm[sel_mask]))
    if disp_dir is not graph.normals and graph.tris.shape[0] > 0:
        dir_work = disp_dir.astype(np.float32, copy=True)
        eff_mag_mm = (
            (np.linalg.norm(disp_local, axis=1) * np.float32(safe_scale)).astype(np.float32)
            if mode == "BACKFACE_WEIGHTED"
            else disp_mm
        )
        for pass_idx in range(6):
            flipped_tris = _find_flipped_triangles(graph, graph.verts + disp_local)
            if flipped_tris.size == 0:
                break
            bad_v = np.unique(graph.tris[flipped_tris])
            if pass_idx == 0:
                blended = 0.5 * dir_work[bad_v] + 0.5 * graph.normals[bad_v]
                b_norm = np.linalg.norm(blended, axis=1, keepdims=True)
                valid_b = b_norm[:, 0] > 1e-12
                dir_work[bad_v[valid_b]] = (blended[valid_b] / b_norm[valid_b]).astype(np.float32)
                if not np.all(valid_b):
                    dir_work[bad_v[~valid_b]] = graph.normals[bad_v[~valid_b]]
            else:
                dir_work[bad_v] = graph.normals[bad_v]
            disp_local[bad_v] = (
                (eff_mag_mm[bad_v] / np.float32(safe_scale))[:, None] * dir_work[bad_v]
            ).astype(np.float32)
    return disp_local


def taubin_smooth_transition(
    verts: np.ndarray,
    graph: MeshGraph,
    region_weights: np.ndarray,
    iterations: int,
    lam: float = DEFAULT_TAUBIN_LAMBDA,
    mu: float = DEFAULT_TAUBIN_MU,
    core_blend: float = DEFAULT_CORE_SMOOTH_BLEND,
    base_verts: np.ndarray | None = None,
    metrics_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply volume-preserving Taubin smoothing weighted to the falloff transition band."""
    n_verts = verts.shape[0]
    cur = verts.astype(np.float32, copy=True)
    if n_verts == 0 or iterations <= 0 or graph.edge_src.shape[0] == 0:
        if metrics_out is not None:
            metrics_out.update(
                {
                    "smooth_iterations": int(iterations),
                    "smooth_lambda": float(lam),
                    "smooth_mu": float(mu),
                    "smooth_band_verts": 0,
                    "smooth_ledge_before_mm": 0.0,
                    "smooth_ledge_after_mm": 0.0,
                    "smooth_vol_retain_pct": 100.0,
                }
            )
        return cur

    w = np.clip(np.nan_to_num(region_weights, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    cb = float(np.clip(core_blend, 0.0, 0.5))
    band_w = np.where(
        w > 1e-4,
        np.clip(4.0 * w * (1.0 - w) + cb * (w * w), 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    def _fill_noop_metrics() -> None:
        if metrics_out is not None:
            metrics_out.update(
                {
                    "smooth_iterations": int(iterations),
                    "smooth_lambda": float(lam),
                    "smooth_mu": float(mu),
                    "smooth_band_verts": 0,
                    "smooth_ledge_before_mm": 0.0,
                    "smooth_ledge_after_mm": 0.0,
                    "smooth_vol_retain_pct": 100.0,
                }
            )

    band_verts = int(np.sum(band_w > 1e-4))
    if band_verts == 0:
        _fill_noop_metrics()
        return cur

    ref_base = base_verts if base_verts is not None else graph.verts
    ledge_before = compute_ledge_jump_mm(graph, ref_base, cur, w)
    vol_before = float(np.sum((cur - ref_base) * graph.normals))

    active_band = band_w > 1e-4
    e_mask = active_band[graph.edge_src] | active_band[graph.indices]
    if not np.any(e_mask):
        _fill_noop_metrics()
        return cur
    src = graph.edge_src[e_mask]
    dst = graph.indices[e_mask]
    deg = np.bincount(src, minlength=n_verts).astype(np.float32)[:, None]
    has_nbrs = (deg[:, 0] > 0) & active_band
    safe_deg = np.maximum(deg, 1.0)

    delta = (cur - ref_base).astype(np.float32, copy=True)
    for _ in range(int(iterations)):
        for factor in (float(lam), float(mu)):
            nbr_sum = np.empty_like(delta)
            for c in range(3):
                nbr_sum[:, c] = np.bincount(src, weights=delta[dst, c], minlength=n_verts)
            lap = (nbr_sum / safe_deg) - delta
            lap[~has_nbrs] = 0.0
            delta = delta + (factor * band_w[:, None]) * lap
    cur = (ref_base + delta).astype(np.float32)

    if metrics_out is not None:
        ledge_after = compute_ledge_jump_mm(graph, ref_base, cur, w)
        vol_after = float(np.sum((cur - ref_base) * graph.normals))
        if abs(vol_before) > 1e-6:
            vol_retain = float(np.clip(100.0 * (vol_after / vol_before), 0.0, 200.0))
        else:
            vol_retain = 100.0
        metrics_out.update(
            {
                "smooth_iterations": int(iterations),
                "smooth_lambda": float(lam),
                "smooth_mu": float(mu),
                "smooth_band_verts": band_verts,
                "smooth_ledge_before_mm": ledge_before,
                "smooth_ledge_after_mm": ledge_after,
                "smooth_vol_retain_pct": vol_retain,
            }
        )

    return cur.astype(np.float32)


def evaluate_region_stack(
    graph: MeshGraph,
    thickness_mm: np.ndarray,
    regions: list[RegionParams],
    precomputed_weights: list[np.ndarray] | None = None,
    outward_hit_mask: np.ndarray | None = None,
    ao_openness: np.ndarray | None = None,
    selection_reports: list[SelectionGeodesicReport | None] | None = None,
    diagnostics_out: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, float | int]]]:
    """Evaluate all enabled regions deterministically from baseline ``graph.verts``.

    Non-additive modes combine via max displacement magnitude per vertex; ``ADDITIVE``
    regions layer additively on top. Transition smoothing is applied across the union of
    active smoothing regions and full heuristic telemetry is captured when
    ``diagnostics_out`` is provided.
    """
    t_stack_0 = time.perf_counter()
    n_verts = graph.verts.shape[0]
    base_verts = graph.verts.astype(np.float32, copy=True)

    per_region_weights: list[np.ndarray] = []
    per_region_stats: list[dict[str, float | int]] = []

    best_floor_disp = np.zeros((n_verts, 3), dtype=np.float32)
    best_floor_mag = np.zeros(n_verts, dtype=np.float32)
    additive_disp = np.zeros((n_verts, 3), dtype=np.float32)
    bf_pair_gain_mm = np.zeros(n_verts, dtype=np.float32)

    max_smooth_iters = 0
    combined_smooth_weights = np.zeros(n_verts, dtype=np.float32)
    active_region_hits = np.zeros(n_verts, dtype=np.int32)
    region_records: list[
        tuple[
            RegionParams,
            np.ndarray,
            np.ndarray,
            dict[str, Any],
            float,
            SelectionGeodesicReport | None,
        ]
    ] = []

    for idx, reg in enumerate(regions):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Region stack evaluation cancelled")
        if progress_cb is not None:
            progress_cb(
                0.1 + 0.65 * (idx / max(len(regions), 1)),
                f"Evaluating region '{reg.name}'...",
            )
        t_reg_0 = time.perf_counter()
        sel_rep: SelectionGeodesicReport | None = (
            selection_reports[idx]
            if selection_reports is not None and idx < len(selection_reports)
            else None
        )
        if precomputed_weights is not None and idx < len(precomputed_weights):
            eff_seeds = list(reg.seed_vertices)
            w = precomputed_weights[idx]
        else:
            if reg.selection_history:
                eff_seeds = evaluate_selection_history(
                    graph,
                    thickness_mm,
                    reg.selection_history,
                    spread_mm=float(reg.spread_mm),
                    falloff_mm=float(reg.falloff_mm),
                    crease_stop_enabled=bool(reg.crease_stop_enabled),
                    crease_angle_deg=float(reg.crease_angle_deg),
                    crease_width_mm=float(reg.crease_width_mm),
                    danger_mm=float(reg.caution_danger_mm),
                    safe_mm=float(reg.caution_safe_mm),
                    thicken_threshold_enabled=bool(reg.thicken_threshold_enabled),
                    thicken_threshold_mm=float(reg.thicken_threshold_mm),
                    cancel_event=cancel_event,
                )
            else:
                eff_seeds = list(reg.seed_vertices)

            if eff_seeds:
                geo_stats: dict[str, Any] = {}
                dists = compute_geodesic_distances(
                    graph,
                    eff_seeds,
                    max_radius_mm=float(reg.spread_mm),
                    crease_stop_enabled=reg.crease_stop_enabled,
                    crease_angle_deg=reg.crease_angle_deg,
                    crease_width_mm=float(reg.crease_width_mm),
                    stats_out=geo_stats,
                    cancel_event=cancel_event,
                )
                w = compute_falloff_weights(dists, reg.spread_mm, reg.falloff_mm)
                if sel_rep is None and diagnostics_out is not None:
                    sel_rep = build_selection_geodesic_report(
                        graph,
                        reg.name,
                        len(eff_seeds),
                        dists,
                        w,
                        spread_mm=reg.spread_mm,
                        falloff_mm=reg.falloff_mm,
                        crease_stop_enabled=reg.crease_stop_enabled,
                        crease_angle_deg=reg.crease_angle_deg,
                        blocked_edges=int(geo_stats.get("blocked_edges", 0)),
                        exec_time_ms=float(geo_stats.get("exec_time_ms", 0.0)),
                    )
            else:
                w = np.zeros(n_verts, dtype=np.float32)

        elig = compute_thickness_eligibility(
            thickness_mm,
            float(reg.thicken_threshold_mm),
            bool(reg.thicken_threshold_enabled),
        )
        taper_pair = compute_caution_taper_weights(
            thickness_mm,
            danger_mm=float(reg.caution_danger_mm),
            safe_mm=float(reg.caution_safe_mm),
            enabled=bool(reg.caution_taper_enabled),
            curve=str(reg.caution_taper_curve),
            span=float(reg.caution_taper_span),
        )
        taper_w = taper_pair[0]
        gated_w = (w * elig * taper_w).astype(np.float32)
        per_region_weights.append(gated_w)

        has_seeds_or_precomp = bool(eff_seeds) or (
            precomputed_weights is not None and idx < len(precomputed_weights)
        )
        if not reg.enabled or not has_seeds_or_precomp or not np.any(gated_w > 1e-6):
            elapsed_reg = (time.perf_counter() - t_reg_0) * 1000.0
            region_records.append(
                (reg, gated_w, np.zeros((n_verts, 3), dtype=np.float32), {}, elapsed_reg, sel_rep)
            )
            continue

        reg_metrics: dict[str, Any] = {}
        disp = compute_region_displacement(
            graph,
            thickness_mm,
            w,
            reg,
            smoothed_normals=None,
            outward_hit_mask=outward_hit_mask,
            ao_openness=ao_openness,
            metrics_out=reg_metrics if diagnostics_out is not None else None,
            cancel_event=cancel_event,
            precomputed_elig=elig,
            precomputed_taper=taper_pair,
        )
        elapsed_reg = (time.perf_counter() - t_reg_0) * 1000.0

        safe_s = max(float(graph.local_to_mm), 1e-6)
        disp_mag_mm = (np.linalg.norm(disp, axis=1) * safe_s).astype(np.float32)
        max_d = float(np.max(disp_mag_mm)) if disp_mag_mm.size > 0 else 0.0
        if max_d > 1e-4:
            env_w = np.clip(disp_mag_mm / max(0.30 * max_d, 0.12), 0.0, 1.0).astype(np.float32)
            eff_w = np.maximum(gated_w, env_w)
        else:
            eff_w = gated_w
        per_region_weights[-1] = eff_w

        region_records.append((reg, eff_w, disp, reg_metrics, elapsed_reg, sel_rep))

        active_region_hits += (eff_w > 1e-4).astype(np.int32)

        if reg.thickness_mode == "ADDITIVE":
            additive_disp += disp
        else:
            mag = np.linalg.norm(disp, axis=1)
            take = mag > best_floor_mag
            best_floor_disp[take] = disp[take]
            best_floor_mag[take] = mag[take]
            if reg.thickness_mode == "BACKFACE_WEIGHTED":
                pair_gain = (
                    np.maximum(0.0, float(reg.target_thickness_mm) - thickness_mm)
                    if reg.target_thickness_mm > 0.0
                    else np.full(n_verts, float(reg.delta_thickness_mm), dtype=np.float32)
                ) * eff_w
                bf_pair_gain_mm = np.maximum(bf_pair_gain_mm, pair_gain.astype(np.float32))

        if reg.smooth_iterations > 0:
            max_smooth_iters = max(max_smooth_iters, int(reg.smooth_iterations))
            combined_smooth_weights = np.maximum(combined_smooth_weights, eff_w)

    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled("Region stack evaluation cancelled")
    deformed = base_verts + best_floor_disp + additive_disp
    smooth_metrics: dict[str, Any] = {}
    if max_smooth_iters > 0 and np.any(combined_smooth_weights > 1e-4):
        if progress_cb is not None:
            progress_cb(0.80, "Applying Taubin transition smoothing...")
        deformed = taubin_smooth_transition(
            deformed,
            graph,
            combined_smooth_weights,
            iterations=max_smooth_iters,
            base_verts=base_verts,
            metrics_out=smooth_metrics if diagnostics_out is not None else None,
        )

    safe_scale = max(float(graph.local_to_mm), 1e-6)
    total_disp_mm = np.sum((deformed - base_verts) * graph.normals, axis=1) * safe_scale
    sym_gain_mm = 2.0 * total_disp_mm
    has_bf = bf_pair_gain_mm > 1e-6
    wall_gain_mm = np.where(has_bf, np.maximum(sym_gain_mm, bf_pair_gain_mm), sym_gain_mm)
    est_after_mm = np.maximum(0.0, thickness_mm + wall_gain_mm).astype(np.float32)
    if diagnostics_out is not None:
        diagnostics_out["est_after_mm"] = est_after_mm

    total_flipped = count_flipped_faces(graph, deformed) if diagnostics_out is not None else 0
    mode_reports: list[ThickeningModeReport] = []

    for reg, w, reg_disp, reg_metrics, elapsed_reg, sel_rep in region_records:
        mask = w > 0.25
        affected_mask = w > 1e-4
        reg_flipped = (
            count_flipped_faces(graph, base_verts + reg_disp)
            if (diagnostics_out is not None and reg.enabled and np.any(affected_mask))
            else 0
        )

        if np.any(mask):
            b_vals = thickness_mm[mask]
            a_vals = est_after_mm[mask]
            b_min, b_p10, b_med = (float(x) for x in np.percentile(b_vals, [0.0, 10.0, 50.0]))
            a_min, a_p10, a_med = (float(x) for x in np.percentile(a_vals, [0.0, 10.0, 50.0]))
            stats: dict[str, float | int] = {
                "min_before_mm": b_min,
                "avg_before_mm": float(np.mean(b_vals)),
                "min_after_mm": a_min,
                "avg_after_mm": float(np.mean(a_vals)),
                "vertex_count": int(np.sum(w > 0.01)),
                "flipped_faces": reg_flipped,
            }
        else:
            b_min = b_p10 = b_med = a_min = a_p10 = a_med = 0.0
            stats = {
                "min_before_mm": 0.0,
                "avg_before_mm": 0.0,
                "min_after_mm": 0.0,
                "avg_after_mm": 0.0,
                "vertex_count": 0,
                "flipped_faces": 0,
            }
        per_region_stats.append(stats)

        if diagnostics_out is not None:
            disp_mags_mm = (np.linalg.norm(reg_disp, axis=1) * safe_scale).astype(np.float32)
            sel_mags = disp_mags_mm[affected_mask] if np.any(affected_mask) else np.zeros(0)
            if sel_mags.size > 0:
                d_min = float(np.min(sel_mags))
                d_mean = float(np.mean(sel_mags))
                d_p95 = float(np.percentile(sel_mags, 95.0))
                d_max = float(np.max(sel_mags))
                displaced_v = int(np.sum(sel_mags > 1e-5))
            else:
                d_min = d_mean = d_p95 = d_max = 0.0
                displaced_v = 0

            rem_below = (
                int(np.sum(est_after_mm[affected_mask] < reg.target_thickness_mm - 1e-3))
                if (reg.thickness_mode == "MIN_FLOOR" and np.any(affected_mask))
                else 0
            )
            mode_reports.append(
                ThickeningModeReport(
                    region_name=reg.name,
                    mode=reg.thickness_mode,
                    enabled=bool(reg.enabled),
                    exec_time_ms=float(elapsed_reg),
                    displaced_verts=displaced_v,
                    disp_min_mm=d_min,
                    disp_mean_mm=d_mean,
                    disp_p95_mm=d_p95,
                    disp_max_mm=d_max,
                    clamp_activations=int(reg_metrics.get("clamp_activations", 0)),
                    thick_before_min=b_min,
                    thick_before_p10=b_p10,
                    thick_before_median=b_med,
                    thick_after_min=a_min,
                    thick_after_p10=a_p10,
                    thick_after_median=a_med,
                    flipped_faces=reg_flipped,
                    selection=sel_rep,
                    min_floor_target_mm=float(
                        reg_metrics.get("min_floor_target_mm", reg.target_thickness_mm)
                    ),
                    min_floor_pct_untouched=float(reg_metrics.get("min_floor_pct_untouched", 0.0)),
                    min_floor_mean_deficit_mm=float(
                        reg_metrics.get("min_floor_mean_deficit_mm", 0.0)
                    ),
                    min_floor_max_boost_mm=float(reg_metrics.get("min_floor_max_boost_mm", 0.0)),
                    min_floor_remaining_below=rem_below,
                    additive_requested_delta_mm=float(
                        reg_metrics.get("additive_requested_delta_mm", reg.delta_thickness_mm)
                    ),
                    additive_miter_clamps=int(reg_metrics.get("additive_miter_clamps", 0)),
                    additive_mean_normal_shift_mm=float(
                        reg_metrics.get("additive_mean_normal_shift_mm", 0.0)
                    ),
                    backface_bias=float(reg_metrics.get("backface_bias", reg.backface_bias)),
                    backface_flipped_override=bool(
                        reg_metrics.get("backface_flipped_override", reg.flip_backface_side)
                    ),
                    backface_pct_front=float(reg_metrics.get("backface_pct_front", 0.0)),
                    backface_pct_back=float(reg_metrics.get("backface_pct_back", 0.0)),
                    backface_pct_neutral=float(reg_metrics.get("backface_pct_neutral", 0.0)),
                    backface_ao_front=float(reg_metrics.get("backface_ao_front", 0.0)),
                    backface_ao_back=float(reg_metrics.get("backface_ao_back", 0.0)),
                    backface_disp_front_mm=float(reg_metrics.get("backface_disp_front_mm", 0.0)),
                    backface_disp_back_mm=float(reg_metrics.get("backface_disp_back_mm", 0.0)),
                    backface_ratio=float(reg_metrics.get("backface_ratio", 0.0)),
                    edge_sharp_angle_deg=float(
                        reg_metrics.get("edge_sharp_angle_deg", reg.sharp_edge_angle_deg)
                    ),
                    edge_sharp_vert_count=int(reg_metrics.get("edge_sharp_vert_count", 0)),
                    edge_sharp_vert_pct=float(reg_metrics.get("edge_sharp_vert_pct", 0.0)),
                    edge_flat_disp_mm=float(reg_metrics.get("edge_flat_disp_mm", 0.0)),
                    edge_sharp_disp_mm=float(reg_metrics.get("edge_sharp_disp_mm", 0.0)),
                    edge_flat_to_edge_ratio=float(reg_metrics.get("edge_flat_to_edge_ratio", 0.0)),
                    smooth_iterations=int(
                        smooth_metrics.get("smooth_iterations", reg.smooth_iterations)
                    ),
                    smooth_lambda=float(smooth_metrics.get("smooth_lambda", DEFAULT_TAUBIN_LAMBDA)),
                    smooth_mu=float(smooth_metrics.get("smooth_mu", DEFAULT_TAUBIN_MU)),
                    smooth_band_verts=int(smooth_metrics.get("smooth_band_verts", 0)),
                    smooth_ledge_before_mm=float(smooth_metrics.get("smooth_ledge_before_mm", 0.0)),
                    smooth_ledge_after_mm=float(smooth_metrics.get("smooth_ledge_after_mm", 0.0)),
                    smooth_vol_retain_pct=float(smooth_metrics.get("smooth_vol_retain_pct", 100.0)),
                )
            )

    if diagnostics_out is not None:
        total_ms = (time.perf_counter() - t_stack_0) * 1000.0
        total_disp_v = int(
            np.sum(np.linalg.norm(deformed - base_verts, axis=1) * safe_scale > 1e-5)
        )
        overlapping = int(np.sum(active_region_hits >= 2))
        enabled_cnt = sum(
            1 for r in regions if r.enabled and (r.seed_vertices or r.selection_history)
        )
        diagnostics_out["stack_report"] = StackSummaryReport(
            enabled_region_count=enabled_cnt,
            total_region_count=len(regions),
            overlapping_verts=overlapping,
            blend_strategy="max_floor + additive_sum",
            total_exec_time_ms=float(total_ms),
            total_displaced_verts=total_disp_v,
            total_flipped_faces=total_flipped,
            smooth_iterations=int(smooth_metrics.get("smooth_iterations", max_smooth_iters)),
            smooth_lambda=float(smooth_metrics.get("smooth_lambda", DEFAULT_TAUBIN_LAMBDA)),
            smooth_mu=float(smooth_metrics.get("smooth_mu", DEFAULT_TAUBIN_MU)),
            smooth_band_verts=int(smooth_metrics.get("smooth_band_verts", 0)),
            smooth_ledge_before_mm=float(smooth_metrics.get("smooth_ledge_before_mm", 0.0)),
            smooth_ledge_after_mm=float(smooth_metrics.get("smooth_ledge_after_mm", 0.0)),
            smooth_vol_retain_pct=float(smooth_metrics.get("smooth_vol_retain_pct", 100.0)),
            region_reports=mode_reports,
        )

    return deformed.astype(np.float32), per_region_weights, per_region_stats
