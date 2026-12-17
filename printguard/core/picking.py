"""Headless-safe 3D ray picking, seed management, and Smart-Click flood fill."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .diagnostics import get_diagnostics_manager
from .geodesic import evaluate_selection_history, flood_thin_region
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


@dataclass
class ThresholdPickResult:
    """Result of a headless or interactive wall-thickness threshold pick operation."""

    hit: bool
    hit_vertex: int = -1
    hit_tri: int = -1
    hit_location_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sampled_thickness_mm: float = 0.0
    applied_threshold_mm: float = 0.0
    region_index: int = -1
    region_name: str = ""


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


def resolve_smart_click_threshold_mm(
    pg_scene,
    reg,
    *,
    flood_limit: str | None = None,
) -> float:
    """Return the millimeter thickness cutoff for Smart Click flood selection."""
    if reg is not None and getattr(reg, "thicken_threshold_enabled", False):
        return float(reg.thicken_threshold_mm)
    mode = (
        str(
            flood_limit
            if flood_limit is not None
            else getattr(pg_scene, "smart_click_limit", "DANGER")
        )
        .upper()
        .strip()
    )
    if mode == "SAFE":
        return float(pg_scene.safe_mm)
    return float(pg_scene.danger_mm)


def pick_seed_from_ray(
    obj,
    scene,
    ray_origin_local: Iterable[float],
    ray_dir_local: Iterable[float],
    *,
    mode: str = "NEW",
    smart_click: bool | None = None,
    smart_click_limit: str | None = None,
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
    - ``"REMOVE"``: Remove seeds in the clicked area (Smart-Click flood and geodesic
      spread/falloff radius) on the active region.
    - ``"REPLACE"``: Replace seeds on the active (or ``region_index``) region.
    """
    from ..state.properties import (
        configure_new_region_silent,
        get_region_seeds,
        get_region_selection_history,
        set_region_seeds,
        set_region_selection_history,
        update_selection_preview_on_object,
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
    use_smart = pg_scene.smart_click_flood if smart_click is None else bool(smart_click)
    eff_limit = (
        str(
            smart_click_limit
            if smart_click_limit is not None
            else getattr(pg_scene, "smart_click_limit", "DANGER")
        )
        .upper()
        .strip()
    )

    def _eval_history_for_region(target_reg, hist: list[dict[str, object]]) -> list[int]:
        return evaluate_selection_history(
            entry.graph,
            entry.thickness_mm,
            hist,
            spread_mm=float(target_reg.spread_mm),
            falloff_mm=float(target_reg.falloff_mm),
            crease_stop_enabled=bool(target_reg.crease_stop_enabled),
            crease_angle_deg=float(target_reg.crease_angle_deg),
            danger_mm=float(pg_scene.danger_mm),
            safe_mm=float(pg_scene.safe_mm),
            thicken_threshold_enabled=bool(target_reg.thicken_threshold_enabled),
            thicken_threshold_mm=float(target_reg.thicken_threshold_mm),
        )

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
        existing_seeds = get_region_seeds(reg)
        history = get_region_selection_history(reg)
        if existing_seeds or history:
            if not history and existing_seeds:
                history = [{"op": "SEED_SET", "vertices": list(existing_seeds)}]
            if use_smart and entry.thickness_mm is not None:
                flood_thresh = resolve_smart_click_threshold_mm(
                    pg_scene, reg, flood_limit=eff_limit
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

            rem_entry: dict[str, object] = {
                "op": "REMOVE",
                "vertex": int(hit_vert),
                "smart_click": bool(use_smart),
                "flood_limit": eff_limit,
            }
            cand_history = [*history, rem_entry]
            new_seeds = _eval_history_for_region(reg, cand_history)
            if set(new_seeds) != set(existing_seeds):
                final_history = cand_history
                final_seeds = new_seeds
            else:
                final_history = history
                final_seeds = existing_seeds
            set_region_selection_history(reg, final_history)
            set_region_seeds(reg, final_seeds, preserve_history=True)
        final_seeds = get_region_seeds(reg)
    else:
        if action in {"ADD", "REPLACE"}:
            reg, target_idx = _resolve_target_region()
            if reg is None:
                reg = pg_obj.regions.add()
                reg.name = f"Region {len(pg_obj.regions)}"
                target_idx = len(pg_obj.regions) - 1
                configure_new_region_silent(
                    pg_obj,
                    pg_scene,
                    reg,
                    target_idx,
                    use_smart=use_smart,
                    flood_limit=eff_limit,
                )
                history = []
            elif action == "ADD":
                history = get_region_selection_history(reg)
                existing_seeds = get_region_seeds(reg)
                if not history and existing_seeds:
                    history = [{"op": "SEED_SET", "vertices": list(existing_seeds)}]
            else:
                history = []
        else:
            reg = pg_obj.regions.add()
            reg.name = f"Region {len(pg_obj.regions)}"
            target_idx = len(pg_obj.regions) - 1
            configure_new_region_silent(
                pg_obj,
                pg_scene,
                reg,
                target_idx,
                use_smart=use_smart,
                flood_limit=eff_limit,
            )
            history = []

        if use_smart and entry.thickness_mm is not None:
            flood_thresh = resolve_smart_click_threshold_mm(
                pg_scene, reg, flood_limit=eff_limit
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

        add_entry: dict[str, object] = {
            "op": "ADD",
            "vertex": int(hit_vert),
            "smart_click": bool(use_smart),
            "flood_limit": eff_limit,
        }
        new_history = [*history, add_entry]
        new_seeds = _eval_history_for_region(reg, new_history)
        set_region_selection_history(reg, new_history)
        set_region_seeds(reg, new_seeds, preserve_history=True)
        reg.seed_normal = tuple(float(c) for c in entry.graph.normals[hit_vert])
        final_seeds = get_region_seeds(reg)

    if pg_scene.heatmap_mode == "NONE":
        pg_scene.heatmap_mode = "SELECTION_MASK"

    update_selection_preview_on_object(
        obj,
        scene,
        refresh_heatmap=refresh_heatmap,
        emit_debug=emit_debug,
        force_debug=force_debug,
        allow_async=allow_async,
        mark_pending=bool(final_seeds or action == "REMOVE"),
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


def _world_ray_to_local(
    obj,
    ray_origin_world: Iterable[float],
    ray_dir_world: Iterable[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Transform a world-space ray into ``obj`` local space."""
    if Vector is None:
        raise RuntimeError("World ray conversion requires mathutils.Vector")
    inv_mw = obj.matrix_world.inverted()
    origin_w = Vector(tuple(float(v) for v in ray_origin_world))
    dir_w = Vector(tuple(float(v) for v in ray_dir_world))
    origin_l = inv_mw @ origin_w
    dir_l = inv_mw.to_3x3() @ dir_w
    if dir_l.length <= 1e-12:
        return None
    dir_l.normalize()
    return (
        (float(origin_l.x), float(origin_l.y), float(origin_l.z)),
        (float(dir_l.x), float(dir_l.y), float(dir_l.z)),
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
    local_ray = _world_ray_to_local(obj, ray_origin_world, ray_dir_world)
    if local_ray is None:
        return PickResult(hit=False, action="MISS")
    origin_l, dir_l = local_ray
    return pick_seed_from_ray(obj, scene, origin_l, dir_l, **kwargs)


def sample_thickness_from_world_ray(
    obj,
    scene,
    ray_origin_world: Iterable[float],
    ray_dir_world: Iterable[float],
) -> tuple[int, float] | None:
    """Sample cached baseline wall thickness (mm) under a world-space hover ray."""
    if obj is None or obj.type != "MESH" or scene is None or len(obj.data.vertices) == 0:
        return None
    if Vector is None:
        return None
    entry = get_mesh_cache().get_valid(obj, scene)
    if entry is None or entry.bvh_tree is None or entry.thickness_mm is None:
        return None
    local_ray = _world_ray_to_local(obj, ray_origin_world, ray_dir_world)
    if local_ray is None:
        return None
    hit_info = raycast_local_vertex(entry, local_ray[0], local_ray[1])
    if hit_info is None:
        return None
    hit_vert = hit_info[0]
    return hit_vert, float(entry.thickness_mm[hit_vert])


def pick_threshold_from_ray(
    obj,
    scene,
    ray_origin_local: Iterable[float],
    ray_dir_local: Iterable[float],
    *,
    region_index: int | None = None,
    refresh_heatmap: bool = True,
) -> ThresholdPickResult:
    """Raycast in local space, sample wall thickness, and set ``thicken_threshold_mm``."""
    from ..state.properties import set_region_threshold_from_sample

    if obj is None or obj.type != "MESH" or scene is None or len(obj.data.vertices) == 0:
        return ThresholdPickResult(hit=False)

    pg_obj = obj.printguard
    idx = int(pg_obj.active_region_index) if region_index is None else int(region_index)
    if not (0 <= idx < len(pg_obj.regions)):
        return ThresholdPickResult(hit=False)
    reg = pg_obj.regions[idx]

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

    if entry.thickness_mm is None:
        return ThresholdPickResult(hit=False)

    hit_info = raycast_local_vertex(entry, ray_origin_local, ray_dir_local)
    if hit_info is None:
        return ThresholdPickResult(hit=False)

    hit_vert, tri_i, loc_arr, _norm_arr = hit_info
    sampled_mm = float(entry.thickness_mm[hit_vert])
    applied_mm = set_region_threshold_from_sample(
        obj, scene, reg, sampled_mm, refresh_heatmap=refresh_heatmap
    )
    return ThresholdPickResult(
        hit=True,
        hit_vertex=hit_vert,
        hit_tri=tri_i,
        hit_location_local=(float(loc_arr[0]), float(loc_arr[1]), float(loc_arr[2])),
        sampled_thickness_mm=sampled_mm,
        applied_threshold_mm=applied_mm,
        region_index=idx,
        region_name=str(reg.name),
    )


def pick_threshold_from_world_ray(
    obj,
    scene,
    ray_origin_world: Iterable[float],
    ray_dir_world: Iterable[float],
    **kwargs,
) -> ThresholdPickResult:
    """Transform a world-space ray into ``obj`` local space and run ``pick_threshold_from_ray``."""
    if obj is None or obj.type != "MESH":
        return ThresholdPickResult(hit=False)
    local_ray = _world_ray_to_local(obj, ray_origin_world, ray_dir_world)
    if local_ray is None:
        return ThresholdPickResult(hit=False)
    origin_l, dir_l = local_ray
    return pick_threshold_from_ray(obj, scene, origin_l, dir_l, **kwargs)
