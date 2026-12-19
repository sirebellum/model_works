"""Wall-thickness estimation (mm), overhang/support-risk scoring, and heatmap colors."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .async_jobs import JobCancelled, ProgressCallback, yield_now, yield_to_main_thread
from .diagnostics import ScaleMeshReport, ThicknessAnalysisReport, get_diagnostics_manager
from .units import compute_world_normal_mat3

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]

DEFAULT_CONE_RAYS = 5
DEFAULT_CONE_ANGLE_DEG = 14.0
GRAZING_ANGLE_DEG = 80.0
GRAZING_MIN_COS = float(np.cos(np.deg2rad(GRAZING_ANGLE_DEG)))
THICKNESS_QUANTILE = 50.0
DEFAULT_AO_RAYS = 5
DEFAULT_AO_CONE_ANGLE_DEG = 35.0
SUPPORT_RISK_THRESHOLD = 0.45


def build_cone_rays(
    normals: np.ndarray,
    cone_angle_deg: float = DEFAULT_CONE_ANGLE_DEG,
    num_rays: int = DEFAULT_CONE_RAYS,
) -> np.ndarray:
    """Build inward ray cones ``(V, num_rays, 3)`` around ``-normals``.

    Ray 0 is directly along ``-normal``; remaining rays tilt by ``cone_angle_deg``
    evenly around the azimuth circle in the tangent plane.
    """
    n_verts = normals.shape[0]
    k_rays = max(1, int(num_rays))
    if n_verts == 0:
        return np.zeros((0, k_rays, 3), dtype=np.float32)

    safe_n = np.nan_to_num(normals.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_len = np.linalg.norm(safe_n, axis=1, keepdims=True)
    valid_n = n_len[:, 0] > 1e-12
    unit_n = np.empty_like(safe_n)
    unit_n[valid_n] = (safe_n[valid_n] / n_len[valid_n]).astype(np.float32)
    if not np.all(valid_n):
        unit_n[~valid_n] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    inward = -unit_n
    up = np.zeros_like(inward)
    use_x = np.abs(inward[:, 0]) < 0.85
    up[use_x, 0] = 1.0
    up[~use_x, 1] = 1.0

    t1 = np.cross(inward, up)
    t1_norm = np.linalg.norm(t1, axis=1, keepdims=True)
    t1 = t1 / np.maximum(t1_norm, 1e-12)
    t2 = np.cross(inward, t1)

    theta = np.deg2rad(float(cone_angle_deg))
    c = np.float32(np.cos(theta))
    s = np.float32(np.sin(theta))

    rays = np.empty((n_verts, k_rays, 3), dtype=np.float32)
    rays[:, 0, :] = inward

    n_ring = k_rays - 1
    if n_ring > 0:
        for idx in range(n_ring):
            phi = 2.0 * np.pi * idx / float(n_ring)
            tang = np.float32(np.cos(phi)) * t1 + np.float32(np.sin(phi)) * t2
            d = c * inward + s * tang
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            rays[:, idx + 1, :] = d

    return rays


def raycast_triangles_numpy(
    origins: np.ndarray,
    dirs: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
    max_dist: float,
    *,
    stats_out: dict[str, int] | None = None,
    min_opposing_cos: float = GRAZING_MIN_COS,
    opposing_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-numpy Möller–Trumbore ray-triangle intersector for unit testing without Blender.

    Returns ``(hit_dists, hit_normals)`` where misses have ``np.inf``.
    When ``opposing_only`` is True (wall-thickness mode), requires
    ``dot(tri_normal, ray_dir) >= min_opposing_cos`` to reject grazing and
    same-side hits while classifying them for telemetry.
    """
    n_rays = origins.shape[0]
    hit_dists = np.full(n_rays, np.inf, dtype=np.float32)
    hit_normals = np.zeros((n_rays, 3), dtype=np.float32)

    if stats_out is not None:
        stats_out["total_rays"] = stats_out.get("total_rays", 0) + int(n_rays)
        stats_out.setdefault("valid_hits", 0)
        stats_out.setdefault("rejected_grazing", 0)
        stats_out.setdefault("inverted_suspects", 0)
        stats_out.setdefault("clamped_miss", 0)

    if n_rays == 0 or tris.shape[0] == 0:
        if stats_out is not None:
            stats_out["clamped_miss"] += int(n_rays)
        return hit_dists, hit_normals

    v0 = verts[tris[:, 0]].astype(np.float64)  # (T, 3)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    e1 = v1 - v0  # (T, 3)
    e2 = v2 - v0  # (T, 3)

    tri_cross = np.cross(e1, e2)
    tri_len = np.linalg.norm(tri_cross, axis=1, keepdims=True)
    valid_tri = tri_len[:, 0] > 1e-12
    tri_normals = np.zeros_like(tri_cross)
    tri_normals[valid_tri] = tri_cross[valid_tri] / tri_len[valid_tri]

    chunk_size = 256
    eps = 1e-9
    min_cos = float(min_opposing_cos)

    for start in range(0, n_rays, chunk_size):
        end = min(start + chunk_size, n_rays)
        b_len = end - start
        ro = origins[start:end].astype(np.float64)[:, None, :]  # (B, 1, 3)
        rd = dirs[start:end].astype(np.float64)[:, None, :]  # (B, 1, 3)

        pvec = np.cross(rd, e2[None, :, :])  # (B, T, 3)
        det = np.sum(e1[None, :, :] * pvec, axis=2)  # (B, T)

        geom_valid = np.abs(det) > eps
        inv_det = np.zeros_like(det)
        inv_det[geom_valid] = 1.0 / det[geom_valid]

        tvec = ro - v0[None, :, :]  # (B, T, 3)
        u = np.sum(tvec * pvec, axis=2) * inv_det
        geom_valid &= (u >= -1e-6) & (u <= 1.0 + 1e-6)

        qvec = np.cross(tvec, e1[None, :, :])
        v = np.sum(rd * qvec, axis=2) * inv_det
        geom_valid &= (v >= -1e-6) & (u + v <= 1.0 + 1e-6)

        t = np.sum(e2[None, :, :] * qvec, axis=2) * inv_det
        geom_valid &= (t > 1e-7) & (t <= max_dist)

        ndot = np.sum(rd * tri_normals[None, :, :], axis=2)
        if opposing_only:
            valid = geom_valid & (ndot >= min_cos)
        else:
            valid = geom_valid & (np.abs(ndot) >= min_cos * 0.5)

        t_masked = np.where(valid, t, np.inf)
        best_tri = np.argmin(t_masked, axis=1)
        best_t = t_masked[np.arange(b_len), best_tri]

        has_hit = np.isfinite(best_t)
        hit_dists[start:end] = best_t.astype(np.float32)
        if np.any(has_hit):
            hit_normals[start:end][has_hit] = tri_normals[best_tri[has_hit]].astype(np.float32)

        if stats_out is not None:
            n_valid = int(np.sum(has_hit))
            stats_out["valid_hits"] += n_valid

            # Inspect missed rays against raw geometric intersections for telemetry
            miss_mask = ~has_hit
            if np.any(miss_mask):
                t_raw = np.where(geom_valid[miss_mask], t[miss_mask], np.inf)
                raw_best_tri = np.argmin(t_raw, axis=1)
                raw_best_t = t_raw[np.arange(t_raw.shape[0]), raw_best_tri]
                raw_hit = np.isfinite(raw_best_t)
                if np.any(raw_hit):
                    miss_ndot = ndot[miss_mask][raw_hit, raw_best_tri[raw_hit]]
                    grazing = int(np.sum(np.abs(miss_ndot) < min_cos))
                    inverted = int(np.sum(miss_ndot <= -min_cos))
                    stats_out["rejected_grazing"] += grazing
                    stats_out["inverted_suspects"] += inverted
                    stats_out["clamped_miss"] += int(np.sum(~raw_hit))
                else:
                    stats_out["clamped_miss"] += int(np.sum(miss_mask))

    return hit_dists, hit_normals


def raycast_bvh_blender(
    bvh,
    origins: np.ndarray,
    dirs: np.ndarray,
    max_dist: float,
    *,
    stats_out: dict[str, int] | None = None,
    min_opposing_cos: float = GRAZING_MIN_COS,
    opposing_only: bool = True,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Raycast ``(N, 3)`` origins/dirs against a Blender ``BVHTree`` in GIL-friendly chunks."""
    n_rays = origins.shape[0]
    hit_dists = np.full(n_rays, np.inf, dtype=np.float32)
    hit_normals = np.zeros((n_rays, 3), dtype=np.float32)

    if stats_out is not None:
        stats_out["total_rays"] = stats_out.get("total_rays", 0) + int(n_rays)
        stats_out.setdefault("valid_hits", 0)
        stats_out.setdefault("rejected_grazing", 0)
        stats_out.setdefault("inverted_suspects", 0)
        stats_out.setdefault("clamped_miss", 0)

    if bvh is None or n_rays == 0:
        if stats_out is not None:
            stats_out["clamped_miss"] += int(n_rays)
        if progress_cb is not None:
            progress_cb(1.0)
        return hit_dists, hit_normals

    rc = bvh.ray_cast
    max_d = float(max_dist)
    tiny_step = max(max_d * 1e-5, 1e-6)
    min_cos = float(min_opposing_cos)
    non_opp_cos = min_cos * 0.5
    step_chunk = max(256, int(chunk_size))
    last_yield = time.perf_counter()

    valid_hits = 0
    rejected_grazing = 0
    inverted_suspects = 0
    clamped_miss = 0

    for start in range(0, n_rays, step_chunk):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Raycast cancelled")

        end = min(start + step_chunk, n_rays)
        o_chunk = origins[start:end].tolist()
        d_chunk = dirs[start:end].tolist()

        for offset, (orig_t, dir_t) in enumerate(zip(o_chunk, d_chunk, strict=False)):
            dx, dy, dz = dir_t
            rem = max_d
            traveled = 0.0
            cur_o = orig_t
            saw_grazing = False
            saw_inverted = False
            found = False

            for _attempt in range(3):
                if rem <= 0.0:
                    break
                loc, norm, _, dist = rc(cur_o, dir_t, rem)
                if loc is None:
                    break
                nx, ny, nz = norm.x, norm.y, norm.z
                ndot = nx * dx + ny * dy + nz * dz
                accepted = (ndot >= min_cos) if opposing_only else (abs(ndot) >= non_opp_cos)
                if accepted:
                    idx = start + offset
                    hit_dists[idx] = float(traveled + dist)
                    hit_normals[idx, 0] = nx
                    hit_normals[idx, 1] = ny
                    hit_normals[idx, 2] = nz
                    valid_hits += 1
                    found = True
                    break

                if abs(ndot) < min_cos:
                    saw_grazing = True
                elif ndot <= -min_cos:
                    saw_inverted = True

                step = float(dist) + tiny_step
                traveled += step
                rem -= step
                cur_o = (
                    loc.x + dx * tiny_step,
                    loc.y + dy * tiny_step,
                    loc.z + dz * tiny_step,
                )

            if not found:
                if saw_grazing:
                    rejected_grazing += 1
                elif saw_inverted:
                    inverted_suspects += 1
                else:
                    clamped_miss += 1

        if progress_cb is not None:
            progress_cb(float(end) / float(n_rays))
        if end < n_rays:
            # Release the GIL periodically so Blender's main UI event loop stays responsive
            last_yield = yield_to_main_thread(last_yield)

    if stats_out is not None:
        stats_out["valid_hits"] += valid_hits
        stats_out["rejected_grazing"] += rejected_grazing
        stats_out["inverted_suspects"] += inverted_suspects
        stats_out["clamped_miss"] += clamped_miss

    return hit_dists, hit_normals


def _nanpercentile_rows(arr: np.ndarray, q: float) -> np.ndarray:
    """Compute exact linear-interpolated row percentile ignoring non-finite values.

    Avoids ``np.nanpercentile``'s pure-Python per-row loop (which holds the GIL on large
    meshes with any NaN values) while remaining zero-warning for all-NaN rows.
    """
    n_rows, n_cols = arr.shape
    if n_rows == 0:
        return np.zeros((0,), dtype=np.float32)
    if n_cols == 0:
        return np.full(n_rows, np.nan, dtype=np.float32)
    if n_cols == 1:
        col0 = arr[:, 0]
        return np.where(np.isfinite(col0), col0, np.nan).astype(np.float32)

    finite_mask = np.isfinite(arr)
    valid_counts = np.sum(finite_mask, axis=1)
    has_any = valid_counts > 0
    sorted_arr = np.sort(np.where(finite_mask, arr, np.inf), axis=1)

    q_frac = float(np.clip(q, 0.0, 100.0)) / 100.0
    pos = q_frac * np.maximum(valid_counts - 1, 0)
    lo = np.floor(pos).astype(np.intp)
    hi = np.ceil(pos).astype(np.intp)
    frac = (pos - lo).astype(np.float32)

    row_idx = np.arange(n_rows)
    v_lo = sorted_arr[row_idx, lo]
    v_hi = sorted_arr[row_idx, hi]
    safe_lo = np.where(has_any, v_lo, np.float32(0.0))
    safe_hi = np.where(has_any, v_hi, np.float32(0.0))
    interp = safe_lo + frac * (safe_hi - safe_lo)
    return np.where(has_any, interp, np.nan).astype(np.float32)


def estimate_wall_thickness(
    verts: np.ndarray,
    normals: np.ndarray,
    local_to_mm: float,
    max_dist_mm: float,
    raycast_fn: Callable[..., tuple[np.ndarray, np.ndarray]],
    cone_angle_deg: float = DEFAULT_CONE_ANGLE_DEG,
    num_rays: int = DEFAULT_CONE_RAYS,
    quantile: float = THICKNESS_QUANTILE,
    diagnostics_out: dict[str, Any] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Estimate per-vertex wall thickness in millimeters using inward cone raycasting.

    Casts ``num_rays`` rays inside a ``cone_angle_deg`` cone around ``-normal`` starting
    slightly inside the surface, projects valid opposing-wall hit distances onto
    ``-normal``, and aggregates via the ``quantile`` percentile (default lower quartile)
    so thin walls are measured conservatively without single-triangle pinches.
    """
    t0 = time.perf_counter()
    n_verts = verts.shape[0]
    if n_verts == 0:
        if diagnostics_out is not None:
            diagnostics_out.update(
                {
                    "inward_eps_mm": 0.0,
                    "cone_ray_count": int(num_rays),
                    "cone_half_angle_deg": float(cone_angle_deg),
                    "max_ray_clamp_mm": float(max_dist_mm),
                    "total_rays": 0,
                    "valid_hits": 0,
                    "clamped_miss": 0,
                    "rejected_grazing": 0,
                    "inverted_suspects": 0,
                    "exec_time_ms": 0.0,
                }
            )
        return np.zeros((0,), dtype=np.float32)

    safe_scale = max(float(local_to_mm), 1e-6)
    max_dist_local = float(max_dist_mm) / safe_scale

    finite_verts = verts[np.all(np.isfinite(verts), axis=1)]
    if finite_verts.shape[0] > 0:
        bbox_span = np.max(finite_verts, axis=0) - np.min(finite_verts, axis=0)
        bbox_diag_mm = float(np.linalg.norm(bbox_span)) * safe_scale
    else:
        bbox_diag_mm = 1.0
    if not np.isfinite(bbox_diag_mm):
        bbox_diag_mm = 1.0
    eps_mm = min(0.005, max(1e-4, 1e-4 * bbox_diag_mm))
    eps_local = eps_mm / safe_scale

    safe_n = np.nan_to_num(normals.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_len = np.linalg.norm(safe_n, axis=1, keepdims=True)
    valid_n = n_len[:, 0] > 1e-12
    unit_n = np.empty_like(safe_n)
    unit_n[valid_n] = (safe_n[valid_n] / n_len[valid_n]).astype(np.float32)
    if not np.all(valid_n):
        unit_n[~valid_n] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    origins_v = (verts - eps_local * unit_n).astype(np.float32)
    k_rays = max(1, int(num_rays))
    cone_dirs = build_cone_rays(unit_n, cone_angle_deg=cone_angle_deg, num_rays=k_rays)

    flat_origins = np.repeat(origins_v, k_rays, axis=0)
    flat_dirs = cone_dirs.reshape((n_verts * k_rays, 3))

    cos_cone = float(np.cos(np.deg2rad(cone_angle_deg)))
    ray_max_local = max_dist_local / max(cos_cone, 0.5)

    ray_stats: dict[str, int] = {}
    # Support legacy 3-arg callables and stats/progress-aware raycast functions
    try:
        hit_dists, _ = raycast_fn(
            flat_origins,
            flat_dirs,
            ray_max_local,
            stats_out=ray_stats,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    except TypeError:
        try:
            hit_dists, _ = raycast_fn(flat_origins, flat_dirs, ray_max_local, stats_out=ray_stats)
        except TypeError:
            hit_dists, _ = raycast_fn(flat_origins, flat_dirs, ray_max_local)

    hit_dists_2d = hit_dists.reshape((n_verts, k_rays))

    inward = -unit_n[:, None, :]
    cos_to_inward = np.sum(cone_dirs * inward, axis=2)  # (V, K)
    proj_local = (hit_dists_2d + eps_local) * np.maximum(cos_to_inward, 0.0)
    proj_mm = proj_local * np.float32(safe_scale)

    valid = np.isfinite(hit_dists_2d) & np.isfinite(proj_mm)
    proj_mm = np.where(valid, proj_mm, np.nan)

    any_hit = np.any(valid, axis=1)
    thickness_mm = np.full(n_verts, float(max_dist_mm), dtype=np.float32)
    if np.any(any_hit):
        q = float(np.clip(quantile, 0.0, 100.0))
        agg = _nanpercentile_rows(proj_mm[any_hit], q)
        thickness_mm[any_hit] = agg.astype(np.float32)

    thickness_mm = np.nan_to_num(
        thickness_mm, nan=float(max_dist_mm), posinf=float(max_dist_mm), neginf=0.0
    )
    out = np.clip(thickness_mm, 0.0, float(max_dist_mm)).astype(np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if diagnostics_out is not None:
        total_rays = int(ray_stats.get("total_rays", n_verts * k_rays))
        valid_hits = int(ray_stats.get("valid_hits", int(np.sum(valid))))
        clamped_miss = int(ray_stats.get("clamped_miss", total_rays - valid_hits))
        diagnostics_out.update(
            {
                "inward_eps_mm": float(eps_mm),
                "cone_ray_count": k_rays,
                "cone_half_angle_deg": float(cone_angle_deg),
                "max_ray_clamp_mm": float(max_dist_mm),
                "total_rays": total_rays,
                "valid_hits": valid_hits,
                "clamped_miss": clamped_miss,
                "rejected_grazing": int(ray_stats.get("rejected_grazing", 0)),
                "inverted_suspects": int(ray_stats.get("inverted_suspects", 0)),
                "exec_time_ms": float(elapsed_ms),
            }
        )

    return out


def compute_outward_openness(
    verts: np.ndarray,
    normals: np.ndarray,
    local_to_mm: float,
    max_dist_mm: float,
    raycast_fn: Callable[..., tuple[np.ndarray, np.ndarray]],
    cone_angle_deg: float = DEFAULT_AO_CONE_ANGLE_DEG,
    num_rays: int = DEFAULT_AO_RAYS,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Compute per-vertex outward openness / ambient visibility in ``[0.0, 1.0]``.

    ``1.0`` indicates unobstructed open exterior space; values near ``0.0`` indicate
    interior/back-facing surfaces occluded by nearby body geometry (e.g. inside of a cape).
    """
    n_verts = verts.shape[0]
    if n_verts == 0:
        return np.zeros((0,), dtype=np.float32)

    safe_scale = max(float(local_to_mm), 1e-6)
    finite_verts = verts[np.all(np.isfinite(verts), axis=1)]
    if finite_verts.shape[0] > 0:
        span = np.max(finite_verts, axis=0) - np.min(finite_verts, axis=0)
        bbox_diag_mm = float(np.linalg.norm(span)) * safe_scale
    else:
        bbox_diag_mm = 1.0
    if not np.isfinite(bbox_diag_mm):
        bbox_diag_mm = 1.0
    eps_mm = min(0.005, max(1e-4, 1e-4 * bbox_diag_mm))
    eps_local = eps_mm / safe_scale

    safe_n = np.nan_to_num(normals.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_len = np.linalg.norm(safe_n, axis=1, keepdims=True)
    valid_n = n_len[:, 0] > 1e-12
    unit_n = np.empty_like(safe_n)
    unit_n[valid_n] = (safe_n[valid_n] / n_len[valid_n]).astype(np.float32)
    if not np.all(valid_n):
        unit_n[~valid_n] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    origins_v = (verts + eps_local * unit_n).astype(np.float32)
    k_rays = max(1, int(num_rays))
    # build_cone_rays builds rays around -input; pass -unit_n to build around +unit_n
    cone_dirs = build_cone_rays(-unit_n, cone_angle_deg=cone_angle_deg, num_rays=k_rays)
    flat_origins = np.repeat(origins_v, k_rays, axis=0)
    flat_dirs = cone_dirs.reshape((n_verts * k_rays, 3))
    max_dist_local = max(float(max_dist_mm) / safe_scale, 1e-6)

    try:
        hit_dists, _ = raycast_fn(
            flat_origins,
            flat_dirs,
            max_dist_local,
            opposing_only=False,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    except TypeError:
        try:
            hit_dists, _ = raycast_fn(flat_origins, flat_dirs, max_dist_local, opposing_only=False)
        except TypeError:
            hit_dists, _ = raycast_fn(flat_origins, flat_dirs, max_dist_local)

    hit_2d = hit_dists.reshape((n_verts, k_rays))
    ray_open = np.where(
        np.isfinite(hit_2d),
        np.clip(hit_2d / max_dist_local, 0.0, 1.0) * 0.5,
        1.0,
    )
    return np.mean(ray_open, axis=1).astype(np.float32)


def compute_outward_hit_mask(
    verts: np.ndarray,
    normals: np.ndarray,
    local_to_mm: float,
    max_dist_mm: float,
    raycast_fn: Callable[..., tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Detect vertices whose outward hemisphere faces nearby geometry (interior/back side)."""
    openness = compute_outward_openness(
        verts,
        normals,
        local_to_mm=local_to_mm,
        max_dist_mm=max_dist_mm,
        raycast_fn=raycast_fn,
    )
    return openness < 0.6


def compute_support_risk(
    thickness_mm: np.ndarray,
    world_normals: np.ndarray,
    danger_mm: float,
    safe_mm: float,
    overhang_angle_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex support-removal breakage risk ``[0, 1]`` and overhang factor ``[0, 1]``.

    Flags parts that are both thin (< safe_mm) and downward-facing beyond ``overhang_angle_deg``
    from vertical (i.e. ``dot(world_normal, (0, 0, -1)) > cos(overhang_angle_deg)``).
    """
    if thickness_mm.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty

    down_dot = -world_normals[:, 2].astype(np.float32)
    cos_thresh = float(np.cos(np.deg2rad(float(overhang_angle_deg))))
    denom_ang = max(1.0 - cos_thresh, 1e-5)
    overhang_factor = np.clip((down_dot - cos_thresh) / denom_ang, 0.0, 1.0).astype(np.float32)

    denom_thick = max(float(safe_mm) - float(danger_mm), 1e-4)
    thin_severity = np.clip((float(safe_mm) - thickness_mm) / denom_thick, 0.0, 1.0).astype(
        np.float32
    )
    support_risk = (thin_severity * overhang_factor).astype(np.float32)
    return support_risk, overhang_factor


def build_thickness_report(
    thickness_mm: np.ndarray,
    overhang_factor: np.ndarray,
    *,
    danger_mm: float,
    caution_mm: float,
    safe_mm: float,
    overhang_deg: float,
    diag_dict: dict[str, Any] | None = None,
) -> ThicknessAnalysisReport:
    """Build a structured ThicknessAnalysisReport from thickness and raycast metrics."""
    n_verts = int(thickness_mm.shape[0])
    d = diag_dict or {}
    total_rays = max(int(d.get("total_rays", 0)), 0)
    denom_r = float(max(total_rays, 1))

    if n_verts > 0:
        finite_mask = np.isfinite(thickness_mm)
        finite_t = thickness_mm[finite_mask]
        if finite_t.size > 0:
            pcts = np.percentile(finite_t, [0, 5, 25, 50, 75, 95, 100])
            p_min, p05, p25, p50, p75, p95, p_max = (float(x) for x in pcts)
        else:
            p_min = p05 = p25 = p50 = p75 = p95 = p_max = 0.0
        danger_count = int(np.sum(finite_mask & (thickness_mm < float(danger_mm))))
        caution_count = int(
            np.sum(
                finite_mask
                & (thickness_mm >= float(danger_mm))
                & (thickness_mm < float(caution_mm))
            )
        )
        safe_count = int(np.sum(finite_mask & (thickness_mm >= float(caution_mm))))
        overhang_mask = np.isfinite(overhang_factor) & (overhang_factor > 0.01)
        overhang_count = int(np.sum(overhang_mask))
        support_risk_count = int(
            np.sum(finite_mask & (thickness_mm < float(caution_mm)) & overhang_mask)
        )
    else:
        p_min = p05 = p25 = p50 = p75 = p95 = p_max = 0.0
        danger_count = caution_count = safe_count = overhang_count = support_risk_count = 0

    denom_v = float(max(n_verts, 1))
    return ThicknessAnalysisReport(
        vertex_count=n_verts,
        cone_ray_count=int(d.get("cone_ray_count", DEFAULT_CONE_RAYS)),
        cone_half_angle_deg=float(d.get("cone_half_angle_deg", DEFAULT_CONE_ANGLE_DEG)),
        inward_eps_mm=float(d.get("inward_eps_mm", 0.0)),
        max_ray_clamp_mm=float(d.get("max_ray_clamp_mm", 0.0)),
        danger_mm=float(danger_mm),
        caution_mm=float(caution_mm),
        safe_mm=float(safe_mm),
        overhang_deg=float(overhang_deg),
        exec_time_ms=float(d.get("exec_time_ms", 0.0)),
        total_rays=total_rays,
        pct_valid_hits=100.0 * float(d.get("valid_hits", 0)) / denom_r if total_rays else 0.0,
        pct_clamped_miss=100.0 * float(d.get("clamped_miss", 0)) / denom_r if total_rays else 0.0,
        pct_rejected_grazing=(
            100.0 * float(d.get("rejected_grazing", 0)) / denom_r if total_rays else 0.0
        ),
        pct_inverted_suspects=(
            100.0 * float(d.get("inverted_suspects", 0)) / denom_r if total_rays else 0.0
        ),
        p_min=p_min,
        p05=p05,
        p25=p25,
        p50=p50,
        p75=p75,
        p95=p95,
        p_max=p_max,
        danger_count=danger_count,
        danger_pct=100.0 * danger_count / denom_v if n_verts else 0.0,
        caution_count=caution_count,
        caution_pct=100.0 * caution_count / denom_v if n_verts else 0.0,
        safe_count=safe_count,
        safe_pct=100.0 * safe_count / denom_v if n_verts else 0.0,
        overhang_count=overhang_count,
        overhang_pct=100.0 * overhang_count / denom_v if n_verts else 0.0,
        support_risk_count=support_risk_count,
        support_risk_pct=100.0 * support_risk_count / denom_v if n_verts else 0.0,
    )


def compute_heatmap_colors(
    mode: str,
    thickness_mm: np.ndarray | None,
    support_risk: np.ndarray | None,
    selection_weights: np.ndarray | None,
    seed_indices: list[int] | np.ndarray | None,
    danger_mm: float,
    safe_mm: float,
    num_verts: int | None = None,
    *,
    baseline_thickness_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-vertex RGBA ``(V, 4)`` float32 colors for viewport display."""
    if num_verts is None:
        if thickness_mm is not None:
            num_verts = len(thickness_mm)
        elif selection_weights is not None:
            num_verts = len(selection_weights)
        else:
            num_verts = 0

    rgba = np.empty((num_verts, 4), dtype=np.float32)
    rgba[:, 3] = 1.0

    if num_verts == 0:
        return rgba

    d_lim = max(float(danger_mm), 1e-4)
    s_lim = max(float(safe_mm), d_lim + 1e-4)
    caution_span = s_lim - d_lim

    section_t = (
        baseline_thickness_mm
        if (baseline_thickness_mm is not None and len(baseline_thickness_mm) == num_verts)
        else thickness_mm
    )
    has_section_t = section_t is not None and len(section_t) == num_verts

    if mode == "THICKNESS" and thickness_mm is not None:
        t_arr = thickness_mm.astype(np.float32, copy=False)
        is_danger = t_arr < d_lim
        is_caution = (t_arr >= d_lim) & (t_arr < s_lim)

        # Graded Danger: deep crimson -> bright orange-red
        u_d = np.clip(t_arr / d_lim, 0.0, 1.0)
        d_r = 0.88 * (1.0 - u_d) + 0.98 * u_d
        d_g = 0.04 * (1.0 - u_d) + 0.28 * u_d
        d_b = 0.08

        # Graded Caution: warm amber -> bright gold -> yellow-lime
        u_c = np.clip((t_arr - d_lim) / caution_span, 0.0, 1.0)
        c_low = u_c < 0.5
        k_c = np.where(c_low, u_c * 2.0, (u_c - 0.5) * 2.0)
        c_r = np.where(c_low, 0.98 * (1.0 - k_c) + 0.96 * k_c, 0.96 * (1.0 - k_c) + 0.64 * k_c)
        c_g = np.where(c_low, 0.54 * (1.0 - k_c) + 0.86 * k_c, 0.86)
        c_b = np.where(c_low, 0.08 * (1.0 - k_c) + 0.14 * k_c, 0.14 * (1.0 - k_c) + 0.20 * k_c)

        # Graded Safe: bright emerald -> deep cool teal
        u_s = np.clip((t_arr - s_lim) / max(s_lim, 0.5), 0.0, 1.0)
        s_r = 0.14 * (1.0 - u_s) + 0.08 * u_s
        s_g = 0.78 * (1.0 - u_s) + 0.48 * u_s
        s_b = 0.42 * (1.0 - u_s) + 0.54 * u_s

        rgba[:, 0] = np.where(is_danger, d_r, np.where(is_caution, c_r, s_r))
        rgba[:, 1] = np.where(is_danger, d_g, np.where(is_caution, c_g, s_g))
        rgba[:, 2] = np.where(is_danger, d_b, np.where(is_caution, c_b, s_b))

    elif mode == "SUPPORT_RISK" and support_risk is not None:
        r_val = np.clip(support_risk, 0.0, 1.0)
        rgba[:, 0] = 0.22 * (1.0 - r_val) + 0.96 * r_val
        rgba[:, 1] = 0.28 * (1.0 - r_val) + 0.12 * r_val
        rgba[:, 2] = 0.36 * (1.0 - r_val) + 0.22 * r_val

    elif mode == "SELECTION_MASK" and selection_weights is not None:
        w = np.clip(selection_weights, 0.0, 1.0)
        if has_section_t:
            assert section_t is not None
            st = section_t.astype(np.float32, copy=False)
            is_danger = st < d_lim
            is_caution = (st >= d_lim) & (st < s_lim)

            # Danger section: Electric Blue -> Bright Cyan
            u_d = np.clip(st / d_lim, 0.0, 1.0)
            sd_r = 0.06 * (1.0 - u_d) + 0.12 * u_d
            sd_g = 0.56 * (1.0 - u_d) + 0.90 * u_d
            sd_b = 1.00

            # Caution section: Vivid Orange -> Bright Gold
            u_c = np.clip((st - d_lim) / caution_span, 0.0, 1.0)
            sc_r = 0.98
            sc_g = 0.50 * (1.0 - u_c) + 0.88 * u_c
            sc_b = 0.10 * (1.0 - u_c) + 0.20 * u_c

            # Safe section: Bright Mint -> Soft Teal
            u_s = np.clip((st - s_lim) / max(s_lim, 0.5), 0.0, 1.0)
            ss_r = 0.18 * (1.0 - u_s) + 0.12 * u_s
            ss_g = 0.84 * (1.0 - u_s) + 0.58 * u_s
            ss_b = 0.54 * (1.0 - u_s) + 0.50 * u_s

            sec_r = np.where(is_danger, sd_r, np.where(is_caution, sc_r, ss_r))
            sec_g = np.where(is_danger, sd_g, np.where(is_caution, sc_g, ss_g))
            sec_b = np.where(is_danger, sd_b, np.where(is_caution, sc_b, ss_b))

            vis_w = np.where(w > 1e-4, np.power(w, 0.70), 0.0).astype(np.float32)
            rgba[:, 0] = 0.24 * (1.0 - vis_w) + sec_r * vis_w
            rgba[:, 1] = 0.26 * (1.0 - vis_w) + sec_g * vis_w
            rgba[:, 2] = 0.30 * (1.0 - vis_w) + sec_b * vis_w
        else:
            low = w < 0.5
            u = np.where(low, w * 2.0, (w - 0.5) * 2.0)
            rgba[:, 0] = np.where(low, 0.26 * (1.0 - u) + 0.98 * u, 0.98 * (1.0 - u) + 0.10 * u)
            rgba[:, 1] = np.where(low, 0.28 * (1.0 - u) + 0.62 * u, 0.62 * (1.0 - u) + 0.85 * u)
            rgba[:, 2] = np.where(low, 0.32 * (1.0 - u) + 0.12 * u, 0.12 * (1.0 - u) + 1.00 * u)
    else:
        rgba[:, :3] = 0.75

    if mode in ("THICKNESS", "SUPPORT_RISK") and selection_weights is not None:
        w = np.clip(selection_weights, 0.0, 1.0)
        if np.any(w > 0.01):
            # Spotlight dimming reflects the inward falloff gradient smoothly across [0, 1]
            dim = 0.55 * (1.0 - w)
            dim_mask = dim > 1e-4
            if np.any(dim_mask):
                slate = np.array([0.18, 0.20, 0.24], dtype=np.float32)[None, :]
                dm_arr = dim[dim_mask, None]
                rgba[dim_mask, :3] = rgba[dim_mask, :3] * (1.0 - dm_arr) + slate * dm_arr

            # Crisp cyan selection boundary halo on feather band
            rim_mask = (w > 0.02) & (w < 0.98)
            if np.any(rim_mask):
                rim = 4.0 * w[rim_mask] * (1.0 - w[rim_mask])
                rim_blend = (0.80 * rim)[:, None]
                cyan = np.array([0.05, 0.95, 1.0], dtype=np.float32)[None, :]
                rgba[rim_mask, :3] = rgba[rim_mask, :3] * (1.0 - rim_blend) + cyan * rim_blend

    if seed_indices is not None and len(seed_indices) > 0:
        idx_arr = np.asarray(seed_indices, dtype=np.int32)
        idx_arr = idx_arr[(idx_arr >= 0) & (idx_arr < num_verts)]
        n_seeds = len(idx_arr)
        if n_seeds > 0:
            if mode in ("THICKNESS", "SUPPORT_RISK") or (
                mode == "SELECTION_MASK" and has_section_t
            ):
                # Tint only a few manual pins; let flooded selections show thickness/risk grades
                if n_seeds <= 32:
                    mag = np.array([1.0, 0.15, 0.95], dtype=np.float32)[None, :]
                    rgba[idx_arr, :3] = rgba[idx_arr, :3] * 0.55 + mag * 0.45
            elif mode == "SELECTION_MASK":
                if n_seeds <= 64:
                    rgba[idx_arr, 0] = 1.0
                    rgba[idx_arr, 1] = 0.15
                    rgba[idx_arr, 2] = 0.95
                else:
                    mag = np.array([1.0, 0.15, 0.95], dtype=np.float32)[None, :]
                    rgba[idx_arr, :3] = rgba[idx_arr, :3] * 0.75 + mag * 0.25
            else:
                rgba[idx_arr, 0] = 1.0
                rgba[idx_arr, 1] = 0.15
                rgba[idx_arr, 2] = 0.95

    return rgba


def _local_normals_to_world_mat3(
    mat3: np.ndarray,
    local_normals: np.ndarray,
) -> np.ndarray:
    """Transform local normals to world unit normals via precomputed 3x3 normal matrix."""
    if local_normals.shape[0] == 0:
        return local_normals
    world_n = local_normals @ mat3.T
    norms = np.linalg.norm(world_n, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-12
    out = np.empty_like(world_n)
    out[safe] = world_n[safe] / norms[safe]
    if not np.all(safe):
        out[~safe] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return out


def _local_normals_to_world(obj, local_normals: np.ndarray) -> np.ndarray:
    """Transform local normals to world unit normals via inverse-transpose upper 3x3."""
    if obj is None or local_normals.shape[0] == 0:
        return local_normals
    mat3 = compute_world_normal_mat3(obj)
    return _local_normals_to_world_mat3(mat3, local_normals)


@dataclass
class AnalysisSnapshot:
    """Main-thread read-only mesh snapshot for background fragility analysis."""

    obj_key: int
    obj_name: str
    topology_sig: tuple[Any, ...]
    verts: np.ndarray
    tris: np.ndarray
    vert_count: int
    edge_count: int
    face_count: int
    local_to_mm: float
    non_uniform_scale: bool
    bbox_mm: tuple[float, float, float]
    world_normal_mat3: np.ndarray
    danger_mm: float
    caution_mm: float
    safe_mm: float
    overhang_angle_deg: float
    use_deformed: bool = False
    existing_graph: Any = None
    existing_bvh: Any = None
    existing_cache_hit: bool = False
    existing_cache_build_ms: float = 0.0


@dataclass
class AnalysisResult:
    """Pure-data analysis output produced by ``run_analysis_worker``."""

    entry: Any
    scale_report: ScaleMeshReport
    thickness_report: ThicknessAnalysisReport
    thickness_mm: np.ndarray
    support_risk: np.ndarray
    overhang_factor: np.ndarray
    ao_openness: np.ndarray | None
    outward_hit_mask: np.ndarray | None


def capture_analysis_snapshot(
    obj,
    scene,
    *,
    danger_mm: float,
    safe_mm: float,
    overhang_angle_deg: float,
    use_deformed: bool = False,
    caution_mm: float | None = None,
    force_rebuild: bool = False,
) -> AnalysisSnapshot:
    """Extract read-only mesh arrays and parameters on the main thread."""
    from .mesh_cache import (
        _compute_topology_sig,
        extract_blender_mesh_arrays,
        get_mesh_cache,
    )
    from .units import get_object_bbox_mm, get_object_local_to_mm

    mesh = obj.data
    local_to_mm, non_uniform = get_object_local_to_mm(obj, scene)
    bbox_mm = get_object_bbox_mm(obj, scene)
    sig = _compute_topology_sig(mesh, local_to_mm)
    mat3 = compute_world_normal_mat3(obj)
    eff_caution = float(caution_mm) if caution_mm is not None else float(safe_mm)

    existing_graph = None
    existing_bvh = None
    existing_hit = False
    existing_build_ms = 0.0
    if not force_rebuild and not use_deformed:
        cached = get_mesh_cache().get(obj)
        if cached is not None and cached.topology_sig == sig:
            existing_graph = cached.graph
            existing_bvh = cached.bvh_tree
            existing_hit = True
            existing_build_ms = float(cached.last_cache_build_ms)

    if existing_graph is not None and existing_bvh is not None:
        verts = existing_graph.verts
        tris = existing_graph.tris
    else:
        verts, tris, _ = extract_blender_mesh_arrays(
            obj,
            use_basis=not use_deformed,
            use_deformed=use_deformed,
        )

    return AnalysisSnapshot(
        obj_key=mesh.as_pointer(),
        obj_name=str(obj.name),
        topology_sig=sig,
        verts=verts,
        tris=tris,
        vert_count=len(mesh.vertices),
        edge_count=len(mesh.edges),
        face_count=len(mesh.polygons),
        local_to_mm=float(local_to_mm),
        non_uniform_scale=bool(non_uniform),
        bbox_mm=bbox_mm,
        world_normal_mat3=mat3,
        danger_mm=float(danger_mm),
        caution_mm=eff_caution,
        safe_mm=float(safe_mm),
        overhang_angle_deg=float(overhang_angle_deg),
        use_deformed=bool(use_deformed),
        existing_graph=existing_graph,
        existing_bvh=existing_bvh,
        existing_cache_hit=existing_hit,
        existing_cache_build_ms=existing_build_ms,
    )


def run_analysis_worker(
    snapshot: AnalysisSnapshot,
    *,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> AnalysisResult:
    """Execute graph/BVH build, thickness raycast, support risk, and AO off the main thread."""
    from .mesh_cache import CachedMeshEntry, build_bvh_from_arrays, build_mesh_graph

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Analysis cancelled")

    _check_cancel()
    if snapshot.existing_graph is not None and snapshot.existing_bvh is not None:
        graph = snapshot.existing_graph
        bvh = snapshot.existing_bvh
        cache_hit = snapshot.existing_cache_hit
        build_ms = snapshot.existing_cache_build_ms
        _report(0.15, "Using cached mesh BVH")
    else:
        t_b0 = time.perf_counter()
        _report(0.03, "Building mesh adjacency graph...")
        graph = build_mesh_graph(
            snapshot.verts,
            snapshot.tris,
            local_to_mm=snapshot.local_to_mm,
            normals=None,
        )
        _check_cancel()
        _report(0.10, "Building BVH acceleration tree...")
        yield_now()
        bvh = build_bvh_from_arrays(graph.verts, graph.tris)
        yield_now()
        build_ms = (time.perf_counter() - t_b0) * 1000.0
        cache_hit = False
        _report(0.18, "Casting wall-thickness rays...")

    _check_cancel()
    max_dist_mm = max(float(snapshot.safe_mm) * 5.0, 5.0)
    diag_dict: dict[str, Any] = {}
    thickness_mm = estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=graph.local_to_mm,
        max_dist_mm=max_dist_mm,
        raycast_fn=lambda ro, rd, md, **kw: raycast_bvh_blender(bvh, ro, rd, md, **kw),
        diagnostics_out=diag_dict,
        progress_cb=(
            (lambda f: _report(0.18 + 0.44 * f, "Casting wall-thickness rays..."))
            if progress_cb is not None
            else None
        ),
        cancel_event=cancel_event,
    )

    _check_cancel()
    _report(0.64, "Scoring overhang support risk...")
    world_normals = _local_normals_to_world_mat3(snapshot.world_normal_mat3, graph.normals)
    support_risk, overhang_factor = compute_support_risk(
        thickness_mm,
        world_normals,
        danger_mm=snapshot.danger_mm,
        safe_mm=snapshot.safe_mm,
        overhang_angle_deg=snapshot.overhang_angle_deg,
    )

    ao_open: np.ndarray | None = None
    outward_mask: np.ndarray | None = None
    if not snapshot.use_deformed:
        _check_cancel()
        _report(0.66, "Casting outward openness (AO) rays...")
        ao_open = compute_outward_openness(
            graph.verts,
            graph.normals,
            local_to_mm=graph.local_to_mm,
            max_dist_mm=max(float(snapshot.safe_mm) * 10.0, 15.0),
            raycast_fn=lambda ro, rd, md, **kw: raycast_bvh_blender(bvh, ro, rd, md, **kw),
            progress_cb=(
                (lambda f: _report(0.66 + 0.32 * f, "Casting outward openness (AO) rays..."))
                if progress_cb is not None
                else None
            ),
            cancel_event=cancel_event,
        )
        outward_mask = ao_open < 0.6

    entry = CachedMeshEntry(
        topology_sig=snapshot.topology_sig,
        graph=graph,
        bvh_tree=bvh,
        thickness_mm=thickness_mm,
        support_risk=support_risk,
        overhang_factor=overhang_factor,
        outward_hit_mask=outward_mask,
        ao_openness=ao_open,
        world_normal_mat3=snapshot.world_normal_mat3.copy(),
        last_cache_hit=cache_hit,
        last_cache_build_ms=build_ms,
    )
    scale_rep = ScaleMeshReport(
        object_name=snapshot.obj_name,
        vert_count=snapshot.vert_count,
        edge_count=snapshot.edge_count,
        face_count=snapshot.face_count,
        local_to_mm=snapshot.local_to_mm,
        bbox_mm=snapshot.bbox_mm,
        non_uniform_scale=snapshot.non_uniform_scale,
        open_boundary_edges=int(graph.open_boundary_edge_count),
        non_manifold_edges=int(graph.non_manifold_edge_count),
        cache_hit=cache_hit,
        cache_build_ms=build_ms,
    )
    thick_rep = build_thickness_report(
        thickness_mm,
        overhang_factor,
        danger_mm=snapshot.danger_mm,
        caution_mm=snapshot.caution_mm,
        safe_mm=snapshot.safe_mm,
        overhang_deg=snapshot.overhang_angle_deg,
        diag_dict=diag_dict,
    )
    _report(1.0, "Finalizing analysis...")
    return AnalysisResult(
        entry=entry,
        scale_report=scale_rep,
        thickness_report=thick_rep,
        thickness_mm=thickness_mm,
        support_risk=support_risk,
        overhang_factor=overhang_factor,
        ao_openness=ao_open,
        outward_hit_mask=outward_mask,
    )


def commit_analysis_result(obj, scene, result: AnalysisResult) -> None:
    """Commit ``AnalysisResult`` into MeshCache, object stats, and Diagnostics on main thread."""
    from .mesh_cache import get_mesh_cache

    get_mesh_cache().put(obj, result.entry)
    pg_scene = scene.printguard
    pg_obj = obj.printguard
    thickness_mm = result.thickness_mm
    support_risk = result.support_risk

    pg_obj.has_analysis = True
    pg_obj.last_min_thickness_mm = float(np.min(thickness_mm)) if len(thickness_mm) else 0.0
    pg_obj.last_fragile_count = int(np.sum(thickness_mm < pg_scene.danger_mm))
    pg_obj.last_support_risk_count = int(np.sum(support_risk >= SUPPORT_RISK_THRESHOLD))

    dm = get_diagnostics_manager()
    obj_key = obj.data.as_pointer()
    dm.record_scale(obj_key, result.scale_report)
    dm.record_thickness(obj_key, result.thickness_report)


def analyze_blender_object(
    obj,
    scene,
    danger_mm: float,
    safe_mm: float,
    overhang_angle_deg: float,
    use_deformed: bool = False,
    caution_mm: float | None = None,
    *,
    force_rebuild: bool = False,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run wall-thickness and support-risk analysis on a Blender mesh object.

    Returns ``(thickness_mm, support_risk, overhang_factor)``.
    """
    snapshot = capture_analysis_snapshot(
        obj,
        scene,
        danger_mm=danger_mm,
        safe_mm=safe_mm,
        overhang_angle_deg=overhang_angle_deg,
        use_deformed=use_deformed,
        caution_mm=caution_mm,
        force_rebuild=force_rebuild,
    )
    result = run_analysis_worker(
        snapshot,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    if not use_deformed:
        commit_analysis_result(obj, scene, result)
    return result.thickness_mm, result.support_risk, result.overhang_factor
