"""Headless-safe 3D ray picking, seed management, and Smart-Click flood fill."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .diagnostics import get_diagnostics_manager
from .geodesic import flood_thin_region
from .mesh_cache import CachedMeshEntry, get_mesh_cache
from .thickness import analyze_blender_object

try:
    from mathutils import Vector
except ImportError:
    Vector = None  # type: ignore[assignment]


@dataclass
class PickResult:
    """Result of a headless or interactive 3D ray seed pick operation."""

    hit: bool
    hit_vertex: int = -1
    hit_tri: int = -1
    hit_location_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hit_normal_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    action: str = "MISS"
    region_index: int = -1
    region_name: str = ""
    seed_count: int = 0
    flooded_count: int = 0
    smart_click_stats: dict[str, int] = field(default_factory=dict)


def raycast_local_vertex(
    entry: CachedMeshEntry,
    ray_origin_local: Iterable[float],
    ray_dir_local: Iterable[float],
) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    """Cast a local-space ray against ``entry.bvh_tree`` and return nearest hit vertex info.

    Returns ``(hit_vert, tri_idx, loc_arr, norm_arr)`` or ``None`` if the ray misses.
    """
    if entry.bvh_tree is None or entry.graph.tris.shape[0] == 0:
        return None

    origin_np = np.asarray(tuple(ray_origin_local), dtype=np.float64)
    dir_np = np.asarray(tuple(ray_dir_local), dtype=np.float64)
    if origin_np.shape != (3,) or dir_np.shape != (3,):
        return None
    dir_norm = float(np.linalg.norm(dir_np))
    if dir_norm <= 1e-12:
        return None
    dir_unit = dir_np / dir_norm

    loc, norm, tri_idx, _ = entry.bvh_tree.ray_cast(
        (float(origin_np[0]), float(origin_np[1]), float(origin_np[2])),
        (float(dir_unit[0]), float(dir_unit[1]), float(dir_unit[2])),
    )
    if loc is None or tri_idx is None:
        return None

    tri_i = int(tri_idx)
    tri = entry.graph.tris[tri_i]
    loc_arr = np.array([float(loc.x), float(loc.y), float(loc.z)], dtype=np.float32)
    norm_arr = (
        np.array([float(norm.x), float(norm.y), float(norm.z)], dtype=np.float32)
        if norm is not None
        else entry.graph.normals[int(tri[0])].copy()
    )
    tri_verts = entry.graph.verts[tri]
    sq_dists = np.sum((tri_verts - loc_arr) ** 2, axis=1)
    hit_vert = int(tri[int(np.argmin(sq_dists))])
    return hit_vert, tri_i, loc_arr, norm_arr


def pick_seed_from_ray(
    obj,
    scene,
    ray_origin_local: Iterable[float],
    ray_dir_local: Iterable[float],
    *,
    mode: str = "NEW",
    smart_click: bool | None = None,
    refresh_heatmap: bool = True,
    emit_debug: bool = True,
    force_debug: bool = True,
    region_index: int | None = None,
    allow_async: bool = False,
) -> PickResult:
    """Raycast in local space, mutate region seeds (with optional Smart-Click), and evaluate.

    Supported ``mode`` values:
    - ``"NEW"``: Create a new reinforcement region and make it active.
    - ``"ADD"``: Add seeds to the active (or ``region_index``) region, creating one if empty.
    - ``"REMOVE"``: Remove the nearest seed vertex to the hit point on the active region.
    - ``"REPLACE"``: Replace seeds on the active (or ``region_index``) region.
    """
    from ..state.properties import (
        apply_region_stack_to_object,
        get_region_seeds,
        set_region_seeds,
    )

    if obj is None or obj.type != "MESH" or scene is None or len(obj.data.vertices) == 0:
        return PickResult(hit=False, action="MISS")

    pg_obj = obj.printguard
    pg_scene = scene.printguard
    entry = get_mesh_cache().get_or_build(obj, scene)
    if entry.thickness_mm is None:
        analyze_blender_object(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
        )
        entry = get_mesh_cache().get_or_build(obj, scene)

    hit_info = raycast_local_vertex(entry, ray_origin_local, ray_dir_local)
    if hit_info is None:
        return PickResult(hit=False, action="MISS")

    hit_vert, tri_i, loc_arr, norm_arr = hit_info
    action = str(mode).upper().strip()
    if action not in {"NEW", "ADD", "REMOVE", "REPLACE"}:
        raise ValueError(f"Unsupported pick mode: {mode!r}")

    flood_stats: dict[str, int] = {}
    flooded_count = 0

    def _resolve_target_region():
        idx = int(pg_obj.active_region_index) if region_index is None else int(region_index)
        if 0 <= idx < len(pg_obj.regions):
            pg_obj.active_region_index = idx
            return pg_obj.regions[idx], idx
        return None, -1

    if action == "REMOVE":
        reg, target_idx = _resolve_target_region()
        if reg is None:
            return PickResult(
                hit=True,
                hit_vertex=hit_vert,
                hit_tri=tri_i,
                hit_location_local=(float(loc_arr[0]), float(loc_arr[1]), float(loc_arr[2])),
                hit_normal_local=(float(norm_arr[0]), float(norm_arr[1]), float(norm_arr[2])),
                action="REMOVE",
            )
        seeds = get_region_seeds(reg)
        if seeds:
            seed_pts = entry.graph.verts[np.array(seeds, dtype=np.int32)]
            nearest_idx = int(np.argmin(np.sum((seed_pts - loc_arr) ** 2, axis=1)))
            seeds.pop(nearest_idx)
            set_region_seeds(reg, seeds)
        final_seeds = seeds
    else:
        if action in {"ADD", "REPLACE"}:
            reg, target_idx = _resolve_target_region()
            if reg is None:
                reg = pg_obj.regions.add()
                reg.name = f"Region {len(pg_obj.regions)}"
                reg.target_thickness_mm = pg_scene.safe_mm
                reg.thicken_threshold_mm = pg_scene.danger_mm
                target_idx = len(pg_obj.regions) - 1
                pg_obj.active_region_index = target_idx
                existing: list[int] = []
            elif action == "ADD":
                existing = get_region_seeds(reg)
            else:
                existing = []
        else:
            reg = pg_obj.regions.add()
            reg.name = f"Region {len(pg_obj.regions)}"
            reg.target_thickness_mm = pg_scene.safe_mm
            reg.thicken_threshold_mm = pg_scene.danger_mm
            target_idx = len(pg_obj.regions) - 1
            pg_obj.active_region_index = target_idx
            existing = []

        use_smart = pg_scene.smart_click_flood if smart_click is None else bool(smart_click)
        if use_smart and entry.thickness_mm is not None:
            flood_thresh = (
                float(reg.thicken_threshold_mm)
                if reg.thicken_threshold_enabled
                else float(pg_scene.caution_mm)
            )
            flooded = flood_thin_region(
                entry.graph,
                hit_vert,
                entry.thickness_mm,
                threshold_mm=flood_thresh,
                max_radius_mm=max(float(reg.spread_mm) * 3.0, 25.0),
                crease_stop_enabled=bool(reg.crease_stop_enabled),
                crease_angle_deg=float(reg.crease_angle_deg),
                stats_out=flood_stats,
            )
            flooded_count = len(flooded)
            get_diagnostics_manager().record_smart_click(
                obj.data.as_pointer(), reg.name, flood_stats
            )
            new_seeds = existing + flooded
        else:
            new_seeds = existing + [hit_vert]

        set_region_seeds(reg, new_seeds)
        reg.seed_normal = tuple(float(c) for c in entry.graph.normals[hit_vert])
        final_seeds = get_region_seeds(reg)

    if pg_scene.heatmap_mode == "NONE":
        pg_scene.heatmap_mode = "SELECTION_MASK"

    apply_region_stack_to_object(
        obj,
        scene,
        refresh_heatmap=refresh_heatmap,
        emit_debug=emit_debug,
        force_debug=force_debug,
        allow_async=allow_async,
    )

    return PickResult(
        hit=True,
        hit_vertex=hit_vert,
        hit_tri=tri_i,
        hit_location_local=(float(loc_arr[0]), float(loc_arr[1]), float(loc_arr[2])),
        hit_normal_local=(float(norm_arr[0]), float(norm_arr[1]), float(norm_arr[2])),
        action=action,
        region_index=target_idx,
        region_name=str(reg.name),
        seed_count=len(final_seeds),
        flooded_count=flooded_count,
        smart_click_stats=dict(flood_stats),
    )


def pick_seed_from_world_ray(
    obj,
    scene,
    ray_origin_world: Iterable[float],
    ray_dir_world: Iterable[float],
    **kwargs,
) -> PickResult:
    """Transform a world-space ray into ``obj`` local space and run ``pick_seed_from_ray``."""
    if obj is None or obj.type != "MESH":
        return PickResult(hit=False, action="MISS")
    if Vector is None:
        raise RuntimeError("pick_seed_from_world_ray requires mathutils.Vector")

    inv_mw = obj.matrix_world.inverted()
    origin_w = Vector(tuple(float(v) for v in ray_origin_world))
    dir_w = Vector(tuple(float(v) for v in ray_dir_world))
    origin_l = inv_mw @ origin_w
    dir_l = inv_mw.to_3x3() @ dir_w
    if dir_l.length <= 1e-12:
        return PickResult(hit=False, action="MISS")
    dir_l.normalize()

    return pick_seed_from_ray(
        obj,
        scene,
        (float(origin_l.x), float(origin_l.y), float(origin_l.z)),
        (float(dir_l.x), float(dir_l.y), float(dir_l.z)),
        **kwargs,
    )
