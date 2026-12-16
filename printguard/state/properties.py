"""Blender PropertyGroups and non-destructive Region Layer Stack synchronization."""

from __future__ import annotations

import json
import time
from typing import Any

import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from ..core.async_jobs import BackgroundJob, get_job_registry
from ..core.deform import (
    DEFAULT_MITER_CLAMP,
    DEFAULT_SHARP_EDGE_ANGLE_DEG,
    RegionParams,
    evaluate_region_stack,
)
from ..core.diagnostics import format_stack_summary_report, get_diagnostics_manager
from ..core.geodesic import (
    build_selection_geodesic_report,
    compute_falloff_weights,
    compute_geodesic_distances,
)
from ..core.mesh_cache import (
    _compute_topology_sig,
    build_scale_mesh_report,
    compute_vertex_normals_partial,
    get_mesh_cache,
)
from ..core.thickness import (
    _local_normals_to_world_mat3,
    analyze_blender_object,
    capture_analysis_snapshot,
    commit_analysis_result,
    compute_support_risk,
    run_analysis_worker,
)
from ..core.units import PRINTER_PRESETS, get_object_local_to_mm
from ..viewport.overlay import (
    _set_viewport_color_mode,
    get_ghost_manager,
    tag_viewports_redraw,
    update_heatmap_overlay,
)

_UPDATING_STACK = False
ASYNC_STACK_VERT_THRESHOLD = 25_000
EXTERNAL_REANALYZE_DEBOUNCE_SEC = 0.25

_PENDING_STACK_REQUESTS: dict[int, dict[str, Any]] = {}
_SELF_GEOMETRY_UPDATES: dict[int, float] = {}
_PENDING_EXTERNAL_REANALYZE: dict[int, tuple[str, str]] = {}
_EXTERNAL_REANALYZE_ACTIVE: set[int] = set()


def cancel_pending_stack_request(obj_key: int) -> None:
    """Clear any queued debounced stack evaluation request for ``obj_key``."""
    _PENDING_STACK_REQUESTS.pop(obj_key, None)


def _mark_self_geometry_update(obj_key: int) -> None:
    """Record a PrintGuard-initiated mesh write so depsgraph handler skips self-updates."""
    _SELF_GEOMETRY_UPDATES[obj_key] = time.monotonic()


def get_region_seeds(region) -> list[int]:
    """Decode JSON seed vertex list stored on a ``PrintGuardRegion``."""
    raw = region.seed_vertices_json
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return [int(v) for v in data]
    except (ValueError, TypeError):
        return []


def set_region_seeds(region, seeds: list[int]) -> None:
    """Encode unique seed vertex indices onto a ``PrintGuardRegion``."""
    unique = sorted({int(v) for v in seeds if int(v) >= 0})
    region.seed_vertices_json = json.dumps(unique)


def ensure_printguard_shape_keys(obj) -> tuple[bpy.types.ShapeKey, bpy.types.ShapeKey]:
    """Ensure ``Basis`` and active ``PrintGuard`` shape keys exist on ``obj``."""
    mesh = obj.data
    if mesh.shape_keys is None:
        basis = obj.shape_key_add(name="Basis", from_mix=False)
    else:
        basis = mesh.shape_keys.key_blocks.get("Basis") or mesh.shape_keys.reference_key

    pg_sk = mesh.shape_keys.key_blocks.get("PrintGuard")
    if pg_sk is None:
        pg_sk = obj.shape_key_add(name="PrintGuard", from_mix=False)
        n_verts = len(mesh.vertices)
        if n_verts > 0:
            coords = np.empty(n_verts * 3, dtype=np.float32)
            basis.data.foreach_get("co", coords)
            pg_sk.data.foreach_set("co", coords)
    pg_sk.value = 1.0
    pg_sk.mute = False
    return basis, pg_sk


def _snapshot_region_params(pg_obj) -> list[RegionParams]:
    params: list[RegionParams] = []
    for reg in pg_obj.regions:
        params.append(
            RegionParams(
                name=reg.name,
                enabled=bool(reg.enabled),
                seed_vertices=get_region_seeds(reg),
                seed_normal=tuple(float(c) for c in reg.seed_normal),
                spread_mm=float(reg.spread_mm),
                falloff_mm=float(reg.falloff_mm),
                crease_stop_enabled=bool(reg.crease_stop_enabled),
                crease_angle_deg=float(reg.crease_angle_deg),
                thickness_mode=str(reg.thickness_mode),
                target_thickness_mm=float(reg.target_thickness_mm),
                delta_thickness_mm=float(reg.delta_thickness_mm),
                smooth_iterations=int(reg.smooth_iterations),
                direction_bias=str(reg.direction_bias),
                backface_bias=float(reg.backface_bias),
                edge_preserve_strength=float(reg.edge_preserve_strength),
                flip_backface_side=bool(reg.flip_backface_side),
                sharp_edge_angle_deg=float(reg.sharp_edge_angle_deg),
                miter_clamp=float(reg.miter_clamp),
                thicken_threshold_enabled=bool(reg.thicken_threshold_enabled),
                thicken_threshold_mm=float(reg.thicken_threshold_mm),
            )
        )
    return params


def _compute_deformed_display_metrics(
    graph,
    deformed_verts: np.ndarray,
    est_after_mm: np.ndarray,
    world_normal_mat3: np.ndarray | None,
    danger_mm: float,
    safe_mm: float,
    overhang_angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute deformed vertex normals and post-thickening support-risk / overhang arrays."""
    def_normals = compute_vertex_normals_partial(
        graph.verts, deformed_verts, graph.tris, graph.normals
    )
    if world_normal_mat3 is not None:
        world_n = _local_normals_to_world_mat3(world_normal_mat3, def_normals)
    else:
        world_n = def_normals
    def_risk, def_oh = compute_support_risk(
        est_after_mm,
        world_n,
        danger_mm=danger_mm,
        safe_mm=safe_mm,
        overhang_angle_deg=overhang_angle_deg,
    )
    return def_risk, def_oh, def_normals


def _sync_object_analysis_stats(
    obj,
    scene,
    thickness_mm: np.ndarray | None,
    support_risk: np.ndarray | None,
) -> None:
    """Update object-level UI stats from the active (baseline or deformed) arrays."""
    pg_obj = obj.printguard
    pg_scene = scene.printguard
    if thickness_mm is None or thickness_mm.shape[0] == 0:
        pg_obj.last_min_thickness_mm = 0.0
        pg_obj.last_fragile_count = 0
        pg_obj.last_support_risk_count = 0
        return
    pg_obj.last_min_thickness_mm = float(np.min(thickness_mm))
    pg_obj.last_fragile_count = int(np.sum(thickness_mm < float(pg_scene.danger_mm)))
    if support_risk is not None and support_risk.shape[0] == thickness_mm.shape[0]:
        pg_obj.last_support_risk_count = int(np.sum(support_risk >= 0.45))
    else:
        pg_obj.last_support_risk_count = 0


def _commit_stack_outputs(
    obj,
    scene,
    *,
    deformed_verts: np.ndarray | None,
    per_weights: list[np.ndarray],
    per_stats: list[dict[str, float | int]],
    diag_out: dict[str, object],
    deformed_thickness_mm: np.ndarray | None = None,
    deformed_support_risk: np.ndarray | None = None,
    deformed_overhang_factor: np.ndarray | None = None,
    deformed_normals: np.ndarray | None = None,
    refresh_heatmap: bool,
    emit_debug: bool,
    force_debug: bool,
) -> None:
    pg_obj = obj.printguard
    pg_scene = scene.printguard
    obj_key = obj.data.as_pointer()
    dm = get_diagnostics_manager()

    _mark_self_geometry_update(obj_key)
    pg_sk_state = (1.0, False)
    if deformed_verts is not None and (pg_obj.regions or obj.data.shape_keys is not None):
        _, pg_sk = ensure_printguard_shape_keys(obj)
        if len(pg_sk.data) == deformed_verts.shape[0]:
            pg_sk.data.foreach_set("co", deformed_verts.ravel())
            obj.data.update()
        pg_sk_state = (round(float(pg_sk.value), 4), bool(pg_sk.mute))

    total_flipped = 0
    for reg, stats in zip(pg_obj.regions, per_stats, strict=False):
        reg.stat_min_before_mm = float(stats["min_before_mm"])
        reg.stat_avg_before_mm = float(stats["avg_before_mm"])
        reg.stat_min_after_mm = float(stats["min_after_mm"])
        reg.stat_avg_after_mm = float(stats["avg_after_mm"])
        reg.stat_vertex_count = int(stats["vertex_count"])
        reg.stat_flipped_faces = int(stats.get("flipped_faces", 0))
        total_flipped += reg.stat_flipped_faces

    stack_report = diag_out.get("stack_report")
    if stack_report is not None:
        dm.record_stack(obj_key, stack_report)
        pg_obj.last_flipped_faces = int(stack_report.total_flipped_faces)
        if emit_debug and pg_scene.debug_enabled:
            text = format_stack_summary_report(stack_report, include_regions=True)
            dm.emit(
                text,
                category="stack",
                force=force_debug,
                to_stdout=bool(pg_scene.debug_to_console),
                to_text_block=bool(pg_scene.debug_to_text_block),
            )
    else:
        pg_obj.last_flipped_faces = total_flipped

    active_idx = int(pg_obj.active_region_index)
    active_w = per_weights[active_idx] if 0 <= active_idx < len(per_weights) else None
    active_seeds = (
        get_region_seeds(pg_obj.regions[active_idx])
        if 0 <= active_idx < len(pg_obj.regions)
        else None
    )

    entry = get_mesh_cache().get(obj)
    if entry is not None:
        entry.deformed_thickness_mm = deformed_thickness_mm
        entry.deformed_support_risk = deformed_support_risk
        entry.deformed_overhang_factor = deformed_overhang_factor
        entry.deformed_normals = deformed_normals
        entry.last_selection_weights = active_w.copy() if active_w is not None else None
        entry.last_seed_indices = list(active_seeds) if active_seeds is not None else None
        entry.last_pg_sk_state = pg_sk_state

    eff_thickness = (
        deformed_thickness_mm
        if deformed_thickness_mm is not None
        else (entry.thickness_mm if entry is not None else None)
    )
    eff_risk = (
        deformed_support_risk
        if deformed_support_risk is not None
        else (entry.support_risk if entry is not None else None)
    )
    _sync_object_analysis_stats(obj, scene, eff_thickness, eff_risk)

    if refresh_heatmap:
        _mark_self_geometry_update(obj_key)
        update_heatmap_overlay(
            obj,
            scene,
            selection_weights=active_w,
            seed_indices=active_seeds,
        )


def _start_region_stack_worker(
    obj,
    scene,
    entry,
    *,
    refresh_heatmap: bool,
    emit_debug: bool,
    force_debug: bool,
) -> bool:
    """Launch background analysis (if needed) + Region Stack evaluation immediately."""
    timers = getattr(bpy.app, "timers", None)
    if timers is None:
        return False

    obj_name = str(obj.name)
    scene_name = str(scene.name)
    obj_key = obj.data.as_pointer()
    pg_scene = scene.printguard
    danger_mm = float(pg_scene.danger_mm)
    safe_mm = float(pg_scene.safe_mm)
    overhang_angle_deg = float(pg_scene.overhang_angle_deg)
    caution_mm = float(pg_scene.caution_mm)

    region_params = _snapshot_region_params(obj.printguard)
    need_analysis = entry is None or entry.thickness_mm is None
    analysis_snap = (
        capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=danger_mm,
            safe_mm=safe_mm,
            overhang_angle_deg=overhang_angle_deg,
            use_deformed=False,
            caution_mm=caution_mm,
        )
        if need_analysis
        else None
    )
    geo_cache_snap = dict(entry.region_geodesic_cache) if not need_analysis else {}
    sc_by_region = dict(get_diagnostics_manager().get_store(obj_key).smart_click_by_region)
    fallback_world_mat3 = np.array(
        obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32
    )

    def _worker(progress_cb, cancel_event):
        analysis_res = None
        if analysis_snap is not None:
            analysis_res = run_analysis_worker(
                analysis_snap,
                progress_cb=lambda f, s: progress_cb(0.60 * f, s),
                cancel_event=cancel_event,
            )
            cur_entry = analysis_res.entry
            prog_base = 0.60
            prog_span = 0.40
        else:
            cur_entry = entry
            prog_base = 0.0
            prog_span = 1.0

        graph = cur_entry.graph
        thickness_mm = cur_entry.thickness_mm
        outward_hit_mask = cur_entry.outward_hit_mask
        ao_openness = cur_entry.ao_openness
        world_mat3 = (
            cur_entry.world_normal_mat3
            if cur_entry.world_normal_mat3 is not None
            else fallback_world_mat3
        )
        assert thickness_mm is not None

        n_verts = graph.verts.shape[0]
        precomputed_weights: list[np.ndarray] = []
        selection_reports = []
        geo_updates: dict[str, tuple[tuple[object, ...], np.ndarray, int]] = {}

        for idx, rp in enumerate(region_params):
            if not rp.seed_vertices:
                precomputed_weights.append(np.zeros(n_verts, dtype=np.float32))
                selection_reports.append(None)
                continue

            progress_cb(
                prog_base + prog_span * (0.05 + 0.40 * (idx / max(len(region_params), 1))),
                f"Spreading selection '{rp.name}'...",
            )
            max_rad = float(rp.spread_mm) + float(rp.falloff_mm)
            geo_key = f"r_{idx}"
            geo_sig = (
                tuple(rp.seed_vertices),
                bool(rp.crease_stop_enabled),
                round(float(rp.crease_angle_deg), 2),
            )
            cached_geo = geo_cache_snap.get(geo_key)
            need_recompute = cached_geo is None or cached_geo[0][:3] != geo_sig
            if not need_recompute and cached_geo is not None:
                if max_rad > cached_geo[0][3] + 1e-4:
                    need_recompute = True

            geo_ms = 0.0
            if need_recompute:
                compute_rad = max(max_rad * 1.5, max_rad + 8.0)
                geo_stats: dict[str, float | int] = {}
                dists = compute_geodesic_distances(
                    graph,
                    rp.seed_vertices,
                    max_radius_mm=compute_rad,
                    crease_stop_enabled=bool(rp.crease_stop_enabled),
                    crease_angle_deg=float(rp.crease_angle_deg),
                    stats_out=geo_stats,
                    cancel_event=cancel_event,
                )
                blocked_edges = int(geo_stats.get("blocked_edges", 0))
                geo_ms = float(geo_stats.get("exec_time_ms", 0.0))
                geo_updates[geo_key] = ((*geo_sig, compute_rad), dists, blocked_edges)
            else:
                assert cached_geo is not None
                dists = cached_geo[1]
                blocked_edges = int(cached_geo[2]) if len(cached_geo) > 2 else 0

            w = compute_falloff_weights(dists, float(rp.spread_mm), float(rp.falloff_mm))
            precomputed_weights.append(w)
            selection_reports.append(
                build_selection_geodesic_report(
                    graph,
                    rp.name,
                    len(rp.seed_vertices),
                    dists,
                    w,
                    spread_mm=float(rp.spread_mm),
                    falloff_mm=float(rp.falloff_mm),
                    crease_stop_enabled=bool(rp.crease_stop_enabled),
                    crease_angle_deg=float(rp.crease_angle_deg),
                    blocked_edges=blocked_edges,
                    exec_time_ms=geo_ms,
                    smart_click_stats=sc_by_region.get(rp.name),
                )
            )

        diag_out: dict[str, object] = {}
        deformed_verts, per_weights, per_stats = evaluate_region_stack(
            graph,
            thickness_mm,
            region_params,
            precomputed_weights=precomputed_weights,
            outward_hit_mask=outward_hit_mask,
            ao_openness=ao_openness,
            selection_reports=selection_reports,
            diagnostics_out=diag_out,
            cancel_event=cancel_event,
            progress_cb=lambda f, s: progress_cb(prog_base + prog_span * (0.45 + 0.50 * f), s),
        )
        est_after_obj = diag_out.pop("est_after_mm", None)
        est_after_mm = (
            est_after_obj
            if isinstance(est_after_obj, np.ndarray)
            else thickness_mm.copy()
        )
        def_risk, def_oh, def_normals = _compute_deformed_display_metrics(
            graph,
            deformed_verts,
            est_after_mm,
            world_mat3,
            danger_mm,
            safe_mm,
            overhang_angle_deg,
        )
        return (
            analysis_res,
            deformed_verts,
            per_weights,
            per_stats,
            diag_out,
            geo_updates,
            est_after_mm,
            def_risk,
            def_oh,
            def_normals,
        )

    job = BackgroundJob("Updating Reinforcement", _worker)
    reg = get_job_registry()
    gen = reg.register_stack_job(obj_key, job)
    job.start()
    tag_viewports_redraw()

    def _poll_commit() -> float | None:
        global _UPDATING_STACK
        if not reg.is_latest_stack_gen(obj_key, gen):
            return None
        if not job.is_done():
            tag_viewports_redraw()
            return 0.03

        reg.release_stack_job(obj_key, gen)
        if job.is_cancelled or job.error is not None or job.result is None:
            tag_viewports_redraw()
            return None

        live_obj = bpy.data.objects.get(obj_name)
        live_scene = bpy.data.scenes.get(scene_name) or getattr(bpy.context, "scene", None)
        if live_obj is None or live_obj.type != "MESH" or live_scene is None:
            return None
        if live_obj.data.as_pointer() != obj_key:
            return None

        (
            analysis_res,
            deformed_verts,
            per_weights,
            per_stats,
            diag_out,
            geo_updates,
            est_after_mm,
            def_risk,
            def_oh,
            def_normals,
        ) = job.result
        _UPDATING_STACK = True
        try:
            if analysis_res is not None:
                commit_analysis_result(live_obj, live_scene, analysis_res)
            live_entry = get_mesh_cache().get(live_obj)
            if live_entry is not None:
                live_entry.region_geodesic_cache.update(geo_updates)
                if live_entry.world_normal_mat3 is None:
                    live_entry.world_normal_mat3 = fallback_world_mat3
            _commit_stack_outputs(
                live_obj,
                live_scene,
                deformed_verts=deformed_verts,
                per_weights=per_weights,
                per_stats=per_stats,
                diag_out=diag_out,
                deformed_thickness_mm=est_after_mm,
                deformed_support_risk=def_risk,
                deformed_overhang_factor=def_oh,
                deformed_normals=def_normals,
                refresh_heatmap=refresh_heatmap,
                emit_debug=emit_debug,
                force_debug=force_debug,
            )
        finally:
            _UPDATING_STACK = False
        tag_viewports_redraw()

        next_req = _PENDING_STACK_REQUESTS.pop(obj_key, None)
        if next_req is not None:
            next_obj = bpy.data.objects.get(next_req["obj_name"])
            next_scene = bpy.data.scenes.get(next_req["scene_name"]) or getattr(
                bpy.context, "scene", None
            )
            if (
                next_obj is not None
                and next_obj.type == "MESH"
                and next_scene is not None
                and next_obj.data.as_pointer() == obj_key
            ):
                next_entry = get_mesh_cache().get_valid(next_obj, next_scene)
                _start_region_stack_worker(
                    next_obj,
                    next_scene,
                    next_entry,
                    refresh_heatmap=next_req["refresh_heatmap"],
                    emit_debug=next_req["emit_debug"],
                    force_debug=next_req["force_debug"],
                )
        return None

    timers.register(_poll_commit, first_interval=0.03)
    return True


def _schedule_region_stack_async(
    obj,
    scene,
    entry,
    *,
    refresh_heatmap: bool,
    emit_debug: bool,
    force_debug: bool,
) -> bool:
    """Launch immediately if idle, else keep latest slider request without cancelling."""
    timers = getattr(bpy.app, "timers", None)
    if timers is None:
        return False

    obj_key = obj.data.as_pointer()
    reg = get_job_registry()
    if not reg.has_active_stack_job(obj_key):
        _PENDING_STACK_REQUESTS.pop(obj_key, None)
        return _start_region_stack_worker(
            obj,
            scene,
            entry,
            refresh_heatmap=refresh_heatmap,
            emit_debug=emit_debug,
            force_debug=force_debug,
        )

    _PENDING_STACK_REQUESTS[obj_key] = {
        "obj_name": str(obj.name),
        "scene_name": str(scene.name),
        "refresh_heatmap": bool(refresh_heatmap),
        "emit_debug": bool(emit_debug),
        "force_debug": bool(force_debug),
    }
    return True


def apply_region_stack_to_object(
    obj,
    scene,
    refresh_heatmap: bool = True,
    emit_debug: bool = True,
    force_debug: bool = False,
    allow_async: bool = False,
) -> None:
    """Re-evaluate the full Region Layer Stack and update the ``PrintGuard`` Shape Key."""
    global _UPDATING_STACK
    if _UPDATING_STACK or obj is None or obj.type != "MESH" or scene is None:
        return
    if len(obj.data.vertices) == 0:
        return

    has_any_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
    if allow_async and not bpy.app.background and has_any_seeds:
        cached = get_mesh_cache().get_valid(obj, scene)
        if (
            cached is None
            or cached.thickness_mm is None
            or len(obj.data.vertices) >= ASYNC_STACK_VERT_THRESHOLD
        ):
            if _schedule_region_stack_async(
                obj,
                scene,
                cached,
                refresh_heatmap=refresh_heatmap,
                emit_debug=emit_debug,
                force_debug=force_debug,
            ):
                return

    _UPDATING_STACK = True
    try:
        pg_obj = obj.printguard
        pg_scene = scene.printguard
        has_any_seeds = any(bool(get_region_seeds(reg)) for reg in pg_obj.regions)
        if not has_any_seeds:
            obj_key = obj.data.as_pointer()
            cancel_pending_stack_request(obj_key)
            get_job_registry().cancel_stack_job(obj_key)
            _mark_self_geometry_update(obj_key)
            sk = obj.data.shape_keys
            if sk is not None and "PrintGuard" in sk.key_blocks and "Basis" in sk.key_blocks:
                n_verts = len(obj.data.vertices)
                if n_verts > 0:
                    coords = np.empty(n_verts * 3, dtype=np.float32)
                    sk.key_blocks["Basis"].data.foreach_get("co", coords)
                    sk.key_blocks["PrintGuard"].data.foreach_set("co", coords)
                    obj.data.update()
            for reg in pg_obj.regions:
                reg.stat_min_before_mm = 0.0
                reg.stat_avg_before_mm = 0.0
                reg.stat_min_after_mm = 0.0
                reg.stat_avg_after_mm = 0.0
                reg.stat_vertex_count = 0
                reg.stat_flipped_faces = 0
            pg_obj.last_flipped_faces = 0

            cached_entry = get_mesh_cache().get_valid(obj, scene)
            if cached_entry is not None:
                cached_entry.deformed_thickness_mm = None
                cached_entry.deformed_support_risk = None
                cached_entry.deformed_overhang_factor = None
                cached_entry.deformed_normals = None
                cached_entry.last_selection_weights = None
                cached_entry.last_seed_indices = None
                cached_entry.last_pg_sk_state = (1.0, False)
                _sync_object_analysis_stats(
                    obj, scene, cached_entry.thickness_mm, cached_entry.support_risk
                )

            if refresh_heatmap and (pg_scene.heatmap_mode == "NONE" or pg_obj.has_analysis):
                _mark_self_geometry_update(obj_key)
                update_heatmap_overlay(
                    obj,
                    scene,
                    selection_weights=None,
                    seed_indices=None,
                )
            return

        cache = get_mesh_cache()
        entry = cache.get_or_build(obj, scene)
        obj_key = obj.data.as_pointer()
        dm = get_diagnostics_manager()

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
            entry = cache.get(obj) or entry
        elif dm.get_store(obj_key).scale is None:
            dm.record_scale(obj_key, build_scale_mesh_report(obj, scene, entry))

        assert entry.thickness_mm is not None
        graph = entry.graph
        n_verts = graph.verts.shape[0]
        store = dm.get_store(obj_key)

        region_params = _snapshot_region_params(pg_obj)
        precomputed_weights: list[np.ndarray] = []
        selection_reports = []

        for idx, (reg, rp) in enumerate(zip(pg_obj.regions, region_params, strict=False)):
            seeds = rp.seed_vertices
            if not seeds:
                w = np.zeros(n_verts, dtype=np.float32)
                precomputed_weights.append(w)
                selection_reports.append(None)
                continue

            max_rad = float(reg.spread_mm) + float(reg.falloff_mm)
            geo_key = f"r_{idx}"
            geo_sig = (
                tuple(seeds),
                bool(reg.crease_stop_enabled),
                round(float(reg.crease_angle_deg), 2),
            )
            cached_geo = entry.region_geodesic_cache.get(geo_key)
            need_recompute = cached_geo is None or cached_geo[0][:3] != geo_sig
            if not need_recompute and cached_geo is not None:
                prev_rad = cached_geo[0][3]
                if max_rad > prev_rad + 1e-4:
                    need_recompute = True

            geo_ms = 0.0
            if need_recompute:
                compute_rad = max(max_rad * 1.5, max_rad + 8.0)
                geo_stats: dict[str, float | int] = {}
                dists = compute_geodesic_distances(
                    graph,
                    seeds,
                    max_radius_mm=compute_rad,
                    crease_stop_enabled=bool(reg.crease_stop_enabled),
                    crease_angle_deg=float(reg.crease_angle_deg),
                    stats_out=geo_stats,
                )
                blocked_edges = int(geo_stats.get("blocked_edges", 0))
                geo_ms = float(geo_stats.get("exec_time_ms", 0.0))
                entry.region_geodesic_cache[geo_key] = (
                    (*geo_sig, compute_rad),
                    dists,
                    blocked_edges,
                )
            else:
                assert cached_geo is not None
                dists = cached_geo[1]
                blocked_edges = int(cached_geo[2]) if len(cached_geo) > 2 else 0

            w = compute_falloff_weights(dists, float(reg.spread_mm), float(reg.falloff_mm))
            precomputed_weights.append(w)
            sc_stats = store.smart_click_by_region.get(reg.name)
            selection_reports.append(
                build_selection_geodesic_report(
                    graph,
                    reg.name,
                    len(seeds),
                    dists,
                    w,
                    spread_mm=float(reg.spread_mm),
                    falloff_mm=float(reg.falloff_mm),
                    crease_stop_enabled=bool(reg.crease_stop_enabled),
                    crease_angle_deg=float(reg.crease_angle_deg),
                    blocked_edges=blocked_edges,
                    exec_time_ms=geo_ms,
                    smart_click_stats=sc_stats,
                )
            )

        diag_out: dict[str, object] = {}
        deformed_verts: np.ndarray | None = None
        def_thickness_mm: np.ndarray | None = None
        def_risk: np.ndarray | None = None
        def_oh: np.ndarray | None = None
        def_normals: np.ndarray | None = None
        if pg_obj.regions or obj.data.shape_keys is not None:
            deformed_verts, per_weights, per_stats = evaluate_region_stack(
                graph,
                entry.thickness_mm,
                region_params,
                precomputed_weights=precomputed_weights,
                outward_hit_mask=entry.outward_hit_mask,
                ao_openness=entry.ao_openness,
                selection_reports=selection_reports,
                diagnostics_out=diag_out,
            )
            est_after_obj = diag_out.pop("est_after_mm", None)
            def_thickness_mm = (
                est_after_obj
                if isinstance(est_after_obj, np.ndarray)
                else entry.thickness_mm.copy()
            )
            if entry.world_normal_mat3 is None:
                entry.world_normal_mat3 = np.array(
                    obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32
                )
            def_risk, def_oh, def_normals = _compute_deformed_display_metrics(
                graph,
                deformed_verts,
                def_thickness_mm,
                entry.world_normal_mat3,
                pg_scene.danger_mm,
                pg_scene.safe_mm,
                pg_scene.overhang_angle_deg,
            )
        else:
            per_weights = precomputed_weights
            per_stats = []

        _commit_stack_outputs(
            obj,
            scene,
            deformed_verts=deformed_verts,
            per_weights=per_weights,
            per_stats=per_stats,
            diag_out=diag_out,
            deformed_thickness_mm=def_thickness_mm,
            deformed_support_risk=def_risk,
            deformed_overhang_factor=def_oh,
            deformed_normals=def_normals,
            refresh_heatmap=refresh_heatmap,
            emit_debug=emit_debug,
            force_debug=force_debug,
        )
    finally:
        _UPDATING_STACK = False


def _context_mesh_object(context):
    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
        return None
    return obj


def _on_region_param_update(self, context) -> None:
    if _UPDATING_STACK or context is None:
        return
    obj = _context_mesh_object(context)
    scene = getattr(context, "scene", None)
    if obj is not None and scene is not None:
        apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)


def _on_active_region_changed(self, context) -> None:
    if _UPDATING_STACK or context is None:
        return
    obj = _context_mesh_object(context)
    scene = getattr(context, "scene", None)
    if obj is not None and scene is not None:
        apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)


def _refresh_thresholds_and_heatmap(obj, scene) -> None:
    """Recompute baseline and deformed support risk from updated thresholds and repaint heatmap."""
    if obj is None or obj.type != "MESH" or scene is None:
        return
    entry = get_mesh_cache().get_valid(obj, scene)
    if entry is None or entry.thickness_mm is None:
        return

    pg_scene = scene.printguard
    obj_key = obj.data.as_pointer()
    if entry.world_normal_mat3 is None:
        entry.world_normal_mat3 = np.array(
            obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32
        )

    base_world_n = _local_normals_to_world_mat3(entry.world_normal_mat3, entry.graph.normals)
    entry.support_risk, entry.overhang_factor = compute_support_risk(
        entry.thickness_mm,
        base_world_n,
        danger_mm=pg_scene.danger_mm,
        safe_mm=pg_scene.safe_mm,
        overhang_angle_deg=pg_scene.overhang_angle_deg,
    )

    if entry.deformed_thickness_mm is not None:
        def_n = (
            entry.deformed_normals if entry.deformed_normals is not None else entry.graph.normals
        )
        def_world_n = _local_normals_to_world_mat3(entry.world_normal_mat3, def_n)
        entry.deformed_support_risk, entry.deformed_overhang_factor = compute_support_risk(
            entry.deformed_thickness_mm,
            def_world_n,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
        )

    eff_thickness = (
        entry.deformed_thickness_mm
        if entry.deformed_thickness_mm is not None
        else entry.thickness_mm
    )
    eff_risk = (
        entry.deformed_support_risk
        if entry.deformed_support_risk is not None
        else entry.support_risk
    )
    _sync_object_analysis_stats(obj, scene, eff_thickness, eff_risk)

    if pg_scene.show_highlighting and pg_scene.heatmap_mode != "NONE":
        _mark_self_geometry_update(obj_key)
        update_heatmap_overlay(
            obj,
            scene,
            selection_weights=entry.last_selection_weights,
            seed_indices=entry.last_seed_indices,
        )


def _on_threshold_changed(self, context) -> None:
    if _UPDATING_STACK or context is None:
        return
    obj = _context_mesh_object(context)
    scene = getattr(context, "scene", None)
    if obj is None or scene is None:
        return
    has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
    if obj.printguard.has_analysis or has_seeds:
        _refresh_thresholds_and_heatmap(obj, scene)


def _on_preset_changed(self, context) -> None:
    global _UPDATING_STACK
    if _UPDATING_STACK:
        return
    preset = PRINTER_PRESETS.get(self.printer_preset)
    if preset is None:
        return
    _UPDATING_STACK = True
    try:
        self.danger_mm = preset.danger_mm
        self.caution_mm = preset.caution_mm
        self.safe_mm = preset.safe_mm
        self.overhang_angle_deg = preset.overhang_angle_deg
        self.voxel_size_mm = preset.default_voxel_mm
    finally:
        _UPDATING_STACK = False

    if context is not None:
        obj = _context_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is not None and scene is not None:
            has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
            if has_seeds:
                apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
            elif obj.printguard.has_analysis:
                _refresh_thresholds_and_heatmap(obj, scene)


def _on_heatmap_mode_changed(self, context) -> None:
    global _UPDATING_STACK
    if _UPDATING_STACK or context is None:
        return
    if self.heatmap_mode != "NONE" and not self.show_highlighting:
        _UPDATING_STACK = True
        try:
            self.show_highlighting = True
        finally:
            _UPDATING_STACK = False
    obj = _context_mesh_object(context)
    scene = getattr(context, "scene", None)
    if obj is not None and scene is not None:
        _mark_self_geometry_update(obj.data.as_pointer())
        if self.heatmap_mode == "NONE" or not self.show_highlighting:
            update_heatmap_overlay(obj, scene)
            return
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        if obj.printguard.has_analysis or has_seeds:
            entry = get_mesh_cache().get_valid(obj, scene)
            if entry is not None and entry.thickness_mm is not None and (
                entry.deformed_thickness_mm is not None or not has_seeds
            ):
                update_heatmap_overlay(
                    obj,
                    scene,
                    selection_weights=entry.last_selection_weights,
                    seed_indices=entry.last_seed_indices,
                )
            else:
                apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)


def _on_show_highlighting_changed(self, context) -> None:
    global _UPDATING_STACK
    if _UPDATING_STACK or context is None:
        return
    obj = _context_mesh_object(context)
    scene = getattr(context, "scene", None)
    if not self.show_highlighting:
        if obj is not None and scene is not None:
            _mark_self_geometry_update(obj.data.as_pointer())
            update_heatmap_overlay(obj, scene)
        else:
            _set_viewport_color_mode(False)
            tag_viewports_redraw()
        return

    if self.heatmap_mode == "NONE":
        _UPDATING_STACK = True
        try:
            has_anal = obj is not None and obj.printguard.has_analysis
            self.heatmap_mode = "THICKNESS" if has_anal else "SELECTION_MASK"
        finally:
            _UPDATING_STACK = False

    if obj is not None and scene is not None:
        _mark_self_geometry_update(obj.data.as_pointer())
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        entry = get_mesh_cache().get_valid(obj, scene)
        if entry is not None and entry.thickness_mm is not None and (
            entry.deformed_thickness_mm is not None or not has_seeds
        ):
            update_heatmap_overlay(
                obj,
                scene,
                selection_weights=entry.last_selection_weights,
                seed_indices=entry.last_seed_indices,
            )
        elif obj.printguard.has_analysis or has_seeds:
            apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)


def _schedule_external_reanalyze(obj, scene) -> None:
    """Schedule a debounced background re-analysis and stack/heatmap update after mesh edits."""
    timers = getattr(bpy.app, "timers", None)
    if timers is None:
        return
    obj_key = obj.data.as_pointer()
    _PENDING_EXTERNAL_REANALYZE[obj_key] = (str(obj.name), str(scene.name))
    if obj_key in _EXTERNAL_REANALYZE_ACTIVE:
        return
    _EXTERNAL_REANALYZE_ACTIVE.add(obj_key)

    def _run_reanalyze_debounce() -> float | None:
        _EXTERNAL_REANALYZE_ACTIVE.discard(obj_key)
        pair = _PENDING_EXTERNAL_REANALYZE.pop(obj_key, None)
        if pair is None:
            return None
        obj_name, scene_name = pair
        live_obj = bpy.data.objects.get(obj_name)
        live_scene = bpy.data.scenes.get(scene_name) or getattr(bpy.context, "scene", None)
        if (
            live_obj is None
            or live_obj.type != "MESH"
            or live_scene is None
            or live_obj.data.as_pointer() != obj_key
        ):
            return None
        if get_job_registry().has_active_modal():
            _PENDING_EXTERNAL_REANALYZE[obj_key] = pair
            _EXTERNAL_REANALYZE_ACTIVE.add(obj_key)
            return EXTERNAL_REANALYZE_DEBOUNCE_SEC

        pg_scene = live_scene.printguard
        snap = capture_analysis_snapshot(
            live_obj,
            live_scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        job = BackgroundJob(
            "Re-analyzing Modified Model",
            lambda pcb, cev: run_analysis_worker(snap, progress_cb=pcb, cancel_event=cev),
        )
        if not get_job_registry().try_acquire_modal(job):
            _PENDING_EXTERNAL_REANALYZE[obj_key] = pair
            _EXTERNAL_REANALYZE_ACTIVE.add(obj_key)
            return EXTERNAL_REANALYZE_DEBOUNCE_SEC

        job.start()

        def _poll_reanalyze() -> float | None:
            if not job.is_done():
                tag_viewports_redraw()
                return 0.05
            get_job_registry().release_modal(job)
            if job.is_cancelled or job.error is not None or job.result is None:
                return None
            cur_obj = bpy.data.objects.get(obj_name)
            cur_scene = bpy.data.scenes.get(scene_name) or getattr(bpy.context, "scene", None)
            if cur_obj is None or cur_obj.type != "MESH" or cur_scene is None:
                return None
            _mark_self_geometry_update(cur_obj.data.as_pointer())
            commit_analysis_result(cur_obj, cur_scene, job.result)
            has_seeds = any(bool(get_region_seeds(r)) for r in cur_obj.printguard.regions)
            if has_seeds:
                apply_region_stack_to_object(
                    cur_obj, cur_scene, refresh_heatmap=True, emit_debug=False, allow_async=True
                )
            elif (
                cur_scene.printguard.show_highlighting
                and cur_scene.printguard.heatmap_mode != "NONE"
            ):
                update_heatmap_overlay(cur_obj, cur_scene)
            tag_viewports_redraw()
            return None

        timers.register(_poll_reanalyze, first_interval=0.05)
        return None

    timers.register(_run_reanalyze_debounce, first_interval=EXTERNAL_REANALYZE_DEBOUNCE_SEC)


def _trigger_external_reanalyze(obj, scene, *, allow_async: bool) -> None:
    obj_key = obj.data.as_pointer()
    cancel_pending_stack_request(obj_key)
    get_job_registry().cancel_stack_job(obj_key)
    get_mesh_cache().invalidate(obj)

    if allow_async and not bpy.app.background:
        _schedule_external_reanalyze(obj, scene)
        return

    pg_scene = scene.printguard
    analyze_blender_object(
        obj,
        scene,
        danger_mm=pg_scene.danger_mm,
        safe_mm=pg_scene.safe_mm,
        overhang_angle_deg=pg_scene.overhang_angle_deg,
        use_deformed=False,
        caution_mm=pg_scene.caution_mm,
    )
    has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
    if has_seeds:
        apply_region_stack_to_object(
            obj, scene, refresh_heatmap=True, emit_debug=False, allow_async=False
        )
    elif pg_scene.show_highlighting and pg_scene.heatmap_mode != "NONE":
        _mark_self_geometry_update(obj_key)
        update_heatmap_overlay(obj, scene)


def handle_external_object_update(
    obj,
    scene,
    *,
    is_geometry: bool,
    is_transform: bool,
    allow_async: bool = True,
) -> str:
    """Synchronize PrintGuard highlights when a highlighted model changes externally."""
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None or scene is None:
        return "NONE"
    if getattr(obj, "mode", "OBJECT") != "OBJECT":
        return "NONE"
    pg_obj = obj.printguard
    pg_scene = scene.printguard
    if not pg_obj.has_analysis or not pg_scene.show_highlighting or pg_scene.heatmap_mode == "NONE":
        return "NONE"

    entry = get_mesh_cache().get(obj)
    if entry is None or entry.thickness_mm is None:
        return "NONE"

    mesh = obj.data
    obj_key = mesh.as_pointer()
    new_l2m, non_uniform = get_object_local_to_mm(obj, scene)
    new_sig = _compute_topology_sig(mesh, new_l2m)
    new_mat3 = np.array(obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32)

    same_topo = new_sig[:4] == entry.topology_sig[:4]
    if not same_topo or bool(non_uniform):
        _trigger_external_reanalyze(obj, scene, allow_async=allow_async)
        return "REANALYZE"

    old_l2m = max(float(entry.graph.local_to_mm), 1e-6)
    scale_ratio = float(new_l2m) / old_l2m
    if abs(scale_ratio - 1.0) > 1e-4:
        entry.graph.edge_lengths_mm = (
            entry.graph.edge_lengths_mm * np.float32(scale_ratio)
        ).astype(np.float32)
        entry.graph.local_to_mm = float(new_l2m)
        entry.thickness_mm = (entry.thickness_mm * np.float32(scale_ratio)).astype(np.float32)
        if entry.deformed_thickness_mm is not None:
            entry.deformed_thickness_mm = (
                entry.deformed_thickness_mm * np.float32(scale_ratio)
            ).astype(np.float32)
        entry.topology_sig = new_sig
        entry.world_normal_mat3 = new_mat3
        entry.region_geodesic_cache.clear()
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        has_seeds = any(bool(get_region_seeds(r)) for r in pg_obj.regions)
        if has_seeds:
            apply_region_stack_to_object(
                obj, scene, refresh_heatmap=True, emit_debug=False, allow_async=allow_async
            )
        else:
            _refresh_thresholds_and_heatmap(obj, scene)
        return "RESCALED"

    rot_diff = (
        float(np.max(np.abs(new_mat3 - entry.world_normal_mat3)))
        if entry.world_normal_mat3 is not None
        else 1.0
    )
    if rot_diff > 1e-3:
        entry.world_normal_mat3 = new_mat3
        _refresh_thresholds_and_heatmap(obj, scene)
        return "ROTATED"

    sk = mesh.shape_keys
    pg_sk = sk.key_blocks.get("PrintGuard") if sk is not None else None
    n_verts = len(mesh.vertices)
    if pg_sk is not None and len(pg_sk.data) == n_verts:
        cur_sk_state = (round(float(pg_sk.value), 4), bool(pg_sk.mute))
        if cur_sk_state != entry.last_pg_sk_state:
            sk_factor = 0.0 if pg_sk.mute else float(np.clip(pg_sk.value, 0.0, 1.0))
            if sk_factor <= 1e-6:
                entry.deformed_thickness_mm = entry.thickness_mm.copy()
                entry.deformed_support_risk = (
                    entry.support_risk.copy() if entry.support_risk is not None else None
                )
                entry.deformed_overhang_factor = (
                    entry.overhang_factor.copy() if entry.overhang_factor is not None else None
                )
                entry.deformed_normals = entry.graph.normals.copy()
            else:
                pg_coords = np.empty(n_verts * 3, dtype=np.float32)
                pg_sk.data.foreach_get("co", pg_coords)
                pg_3d = pg_coords.reshape((n_verts, 3))
                eff_verts = entry.graph.verts + np.float32(sk_factor) * (
                    pg_3d - entry.graph.verts
                )
                safe_scale = max(float(entry.graph.local_to_mm), 1e-6)
                total_disp_mm = (
                    np.sum((eff_verts - entry.graph.verts) * entry.graph.normals, axis=1)
                    * safe_scale
                )
                est_after_mm = np.maximum(
                    0.0, entry.thickness_mm + 2.0 * total_disp_mm
                ).astype(np.float32)
                def_risk, def_oh, def_normals = _compute_deformed_display_metrics(
                    entry.graph,
                    eff_verts,
                    est_after_mm,
                    entry.world_normal_mat3,
                    pg_scene.danger_mm,
                    pg_scene.safe_mm,
                    pg_scene.overhang_angle_deg,
                )
                entry.deformed_thickness_mm = est_after_mm
                entry.deformed_support_risk = def_risk
                entry.deformed_overhang_factor = def_oh
                entry.deformed_normals = def_normals

            entry.last_pg_sk_state = cur_sk_state
            _sync_object_analysis_stats(
                obj, scene, entry.deformed_thickness_mm, entry.deformed_support_risk
            )
            _mark_self_geometry_update(obj_key)
            update_heatmap_overlay(
                obj,
                scene,
                selection_weights=entry.last_selection_weights,
                seed_indices=entry.last_seed_indices,
            )
            return "SHAPE_KEY"

    if is_geometry and n_verts == entry.graph.verts.shape[0] and n_verts > 0:
        cur_base = np.empty(n_verts * 3, dtype=np.float32)
        has_basis = (
            sk is not None
            and "Basis" in sk.key_blocks
            and len(sk.key_blocks["Basis"].data) == n_verts
        )
        if has_basis:
            sk.key_blocks["Basis"].data.foreach_get("co", cur_base)
        else:
            mesh.vertices.foreach_get("co", cur_base)
        if not np.allclose(cur_base.reshape((n_verts, 3)), entry.graph.verts, atol=1e-6):
            _trigger_external_reanalyze(obj, scene, allow_async=allow_async)
            return "REANALYZE"

    return "NONE"


def _on_depsgraph_update_post(scene, depsgraph=None) -> None:
    """Keep viewport heatmap synchronized when a highlighted mesh is transformed or edited."""
    if _UPDATING_STACK or bpy.app.background or scene is None:
        return
    if depsgraph is None or not hasattr(scene, "printguard"):
        return
    if not scene.printguard.show_highlighting or scene.printguard.heatmap_mode == "NONE":
        return

    now = time.monotonic()
    for k in [k for k, ts in _SELF_GEOMETRY_UPDATES.items() if now - ts > 1.0]:
        _SELF_GEOMETRY_UPDATES.pop(k, None)

    updates_by_name: dict[str, tuple[bool, bool]] = {}
    ctx_obj = getattr(bpy.context, "active_object", None)
    for update in depsgraph.updates:
        uid = getattr(update, "id", None)
        if uid is None:
            continue
        is_geom = bool(getattr(update, "is_updated_geometry", False))
        is_trans = bool(getattr(update, "is_updated_transform", False))
        if not is_geom and not is_trans:
            continue
        orig = getattr(uid, "original", uid)
        target_obj = None
        if isinstance(orig, bpy.types.Object) and orig.type == "MESH":
            target_obj = orig
        elif (
            isinstance(orig, bpy.types.Mesh)
            and ctx_obj is not None
            and ctx_obj.type == "MESH"
            and ctx_obj.data is orig
        ):
            target_obj = ctx_obj
        if target_obj is None or getattr(target_obj, "data", None) is None:
            continue
        prev_g, prev_t = updates_by_name.get(target_obj.name, (False, False))
        updates_by_name[target_obj.name] = (prev_g or is_geom, prev_t or is_trans)

    for obj_name, (is_geom, is_trans) in updates_by_name.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
            continue
        obj_key = obj.data.as_pointer()
        if is_geom and not is_trans and obj_key in _SELF_GEOMETRY_UPDATES:
            _SELF_GEOMETRY_UPDATES.pop(obj_key, None)
            continue
        handle_external_object_update(
            obj, scene, is_geometry=is_geom, is_transform=is_trans, allow_async=True
        )


def _on_ghost_toggle(self, context) -> None:
    get_ghost_manager().set_enabled(bool(self.show_ghost))


class PrintGuardRegion(PropertyGroup):
    """One non-destructive reinforcement layer in the object's Region Stack."""

    name: StringProperty(name="Name", default="Region")
    enabled: BoolProperty(
        name="Enabled",
        default=True,
        description="Toggle this reinforcement region on or off",
        update=_on_region_param_update,
    )
    seed_vertices_json: StringProperty(
        name="Seed Vertices",
        default="[]",
        description="JSON-encoded list of seed vertex indices",
    )
    seed_normal: FloatVectorProperty(
        name="Seed Normal",
        size=3,
        default=(0.0, 0.0, 1.0),
        description="Local surface normal recorded at initial pick click",
    )
    spread_mm: FloatProperty(
        name="Spread Selection (mm)",
        default=4.0,
        min=0.0,
        max=150.0,
        soft_max=30.0,
        step=10,
        precision=2,
        description="Surface-crawling geodesic spread radius in millimeters",
        update=_on_region_param_update,
    )
    falloff_mm: FloatProperty(
        name="Falloff / Feather (mm)",
        default=1.5,
        min=0.0,
        max=50.0,
        soft_max=15.0,
        step=10,
        precision=2,
        description="Smooth boundary feather width in millimeters",
        update=_on_region_param_update,
    )
    crease_stop_enabled: BoolProperty(
        name="Crease Barrier",
        default=False,
        description="Block geodesic spread across sharp dihedral crease edges",
        update=_on_region_param_update,
    )
    crease_angle_deg: FloatProperty(
        name="Crease Angle",
        default=55.0,
        min=5.0,
        max=175.0,
        step=100,
        precision=1,
        description="Dihedral angle threshold (degrees) for blocking spread",
        update=_on_region_param_update,
    )
    thickness_mode: EnumProperty(
        name="Thickening Mode",
        items=[
            ("MIN_FLOOR", "Min Thickness Floor", "Raise thin regions up to Target Thickness (mm)"),
            ("ADDITIVE", "Uniform Additive", "Expand uniformly outward by Delta Thickness (mm)"),
            (
                "BACKFACE_WEIGHTED",
                "Cloth / Backface",
                "Bias added mass toward the back/interior side to preserve front detail",
            ),
            (
                "EDGE_PRESERVING",
                "Blade / Edge-Preserving",
                "Thicken flat blade faces while preserving sharp cutting edges",
            ),
        ],
        default="MIN_FLOOR",
        update=_on_region_param_update,
    )
    target_thickness_mm: FloatProperty(
        name="Target Thickness (mm)",
        default=1.2,
        min=0.1,
        max=20.0,
        soft_max=5.0,
        step=5,
        precision=2,
        description="Minimum target wall thickness in millimeters",
        update=_on_region_param_update,
    )
    delta_thickness_mm: FloatProperty(
        name="Added Thickness (mm)",
        default=0.4,
        min=0.0,
        max=10.0,
        soft_max=3.0,
        step=5,
        precision=2,
        description="Uniform wall thickness increase in millimeters",
        update=_on_region_param_update,
    )
    smooth_iterations: IntProperty(
        name="Transition Smooth",
        default=2,
        min=0,
        max=20,
        description="Volume-preserving Taubin smoothing iterations on the falloff boundary",
        update=_on_region_param_update,
    )
    direction_bias: EnumProperty(
        name="Backface Side",
        items=[
            ("AUTO_INTERIOR", "Auto Interior", "Detect back/interior side automatically"),
            ("USER_PICKED", "Opposite Clicked Side", "Bias away from the clicked front face"),
            ("NEG_Y", "-Y Back", "Bias toward -Y"),
            ("POS_Y", "+Y Front", "Bias toward +Y"),
            ("NEG_X", "-X Left", "Bias toward -X"),
            ("POS_X", "+X Right", "Bias toward +X"),
            ("NEG_Z", "-Z Down", "Bias toward -Z"),
            ("POS_Z", "+Z Up", "Bias toward +Z"),
        ],
        default="AUTO_INTERIOR",
        update=_on_region_param_update,
    )
    backface_bias: FloatProperty(
        name="Backface Bias",
        default=0.85,
        min=0.0,
        max=1.0,
        precision=2,
        description="How strongly Cloth/Backface mode favors the back side over the front",
        update=_on_region_param_update,
    )
    edge_preserve_strength: FloatProperty(
        name="Edge Attenuation",
        default=0.85,
        min=0.0,
        max=1.0,
        precision=2,
        description="How strongly Blade mode attenuates sharp dihedral edges",
        update=_on_region_param_update,
    )
    flip_backface_side: BoolProperty(
        name="Flip Backface Side",
        default=False,
        description="Invert front/back classification in Cloth / Backface mode",
        update=_on_region_param_update,
    )
    sharp_edge_angle_deg: FloatProperty(
        name="Sharp Edge Angle",
        default=DEFAULT_SHARP_EDGE_ANGLE_DEG,
        min=10.0,
        max=170.0,
        precision=1,
        description="Dihedral angle threshold (degrees) identifying sharp blade edges",
        update=_on_region_param_update,
    )
    miter_clamp: FloatProperty(
        name="Miter Spike Clamp",
        default=DEFAULT_MITER_CLAMP,
        min=0.5,
        max=4.0,
        precision=2,
        description="Limits sharp-corner extrusion spikes and maximum displacement multiplier",
        update=_on_region_param_update,
    )
    thicken_threshold_enabled: BoolProperty(
        name="Only Thicken Below",
        default=False,
        description=(
            "Only thicken vertices thinner than Max Thickness (mm) "
            "— e.g. thicken a bowstring without thickening the bow"
        ),
        update=_on_region_param_update,
    )
    thicken_threshold_mm: FloatProperty(
        name="Max Thickness (mm)",
        default=0.7,
        min=0.05,
        max=20.0,
        soft_max=5.0,
        step=5,
        precision=2,
        description="Maximum baseline wall thickness (mm) eligible to receive thickening",
        update=_on_region_param_update,
    )

    # Read-only display stats updated after stack evaluation
    stat_min_before_mm: FloatProperty(name="Min Before (mm)", default=0.0, precision=2)
    stat_avg_before_mm: FloatProperty(name="Avg Before (mm)", default=0.0, precision=2)
    stat_min_after_mm: FloatProperty(name="Min After (mm)", default=0.0, precision=2)
    stat_avg_after_mm: FloatProperty(name="Avg After (mm)", default=0.0, precision=2)
    stat_vertex_count: IntProperty(name="Affected Verts", default=0)
    stat_flipped_faces: IntProperty(name="Flipped Faces", default=0)


class PrintGuardObjectSettings(PropertyGroup):
    """Per-object PrintGuard Region Layer Stack and latest analysis/audit summary."""

    regions: CollectionProperty(type=PrintGuardRegion)
    active_region_index: IntProperty(
        name="Active Region",
        default=0,
        update=_on_active_region_changed,
    )

    has_analysis: BoolProperty(default=False)
    last_min_thickness_mm: FloatProperty(default=0.0, precision=2)
    last_fragile_count: IntProperty(default=0)
    last_support_risk_count: IntProperty(default=0)
    last_flipped_faces: IntProperty(default=0)

    audit_done: BoolProperty(default=False)
    audit_watertight: BoolProperty(default=False)
    audit_non_manifold: IntProperty(default=0)
    audit_boundary: IntProperty(default=0)
    audit_loose: IntProperty(default=0)
    audit_volume_mm3: FloatProperty(default=0.0, precision=2)


class PrintGuardSceneSettings(PropertyGroup):
    """Global PrintGuard printer profile, viewport visualization, and export settings."""

    printer_preset: EnumProperty(
        name="Printer Profile",
        items=[
            ("RESIN_SLA", "Resin (SLA/MSLA)", "Danger < 0.7 mm, Safe > 1.1 mm, Overhang > 45 deg"),
            ("FDM_04", "FDM (0.4 mm Nozzle)", "Danger < 1.2 mm, Safe > 1.8 mm, Overhang > 50 deg"),
            ("FDM_02", "FDM (0.2 mm Nozzle)", "Danger < 0.7 mm, Safe > 1.1 mm, Overhang > 50 deg"),
            ("CUSTOM", "Custom", "User-defined thresholds"),
        ],
        default="RESIN_SLA",
        update=_on_preset_changed,
    )
    danger_mm: FloatProperty(
        name="Danger < (mm)",
        default=0.7,
        min=0.05,
        max=10.0,
        precision=2,
        update=_on_threshold_changed,
    )
    caution_mm: FloatProperty(
        name="Caution < (mm)",
        default=1.1,
        min=0.05,
        max=15.0,
        precision=2,
        update=_on_threshold_changed,
    )
    safe_mm: FloatProperty(
        name="Safe >= (mm)",
        default=1.1,
        min=0.05,
        max=20.0,
        precision=2,
        update=_on_threshold_changed,
    )
    overhang_angle_deg: FloatProperty(
        name="Overhang Angle",
        default=45.0,
        min=5.0,
        max=89.0,
        precision=1,
        update=_on_threshold_changed,
    )
    target_height_mm: FloatProperty(
        name="Target Height (mm)",
        default=32.0,
        min=1.0,
        max=1000.0,
        precision=1,
    )
    show_highlighting: BoolProperty(
        name="Show Highlighting",
        default=True,
        description="Show or hide viewport highlighting while editing without losing Display Mode",
        update=_on_show_highlighting_changed,
    )
    heatmap_mode: EnumProperty(
        name="Display Mode",
        items=[
            ("NONE", "Off", "Restore standard viewport shading"),
            ("THICKNESS", "Wall Thickness", "Show millimeter wall-thickness heatmap"),
            ("SUPPORT_RISK", "Support Risk", "Highlight thin + downward-facing overhang risks"),
            ("SELECTION_MASK", "Selection Mask", "Show active region core and falloff feather"),
        ],
        default="NONE",
        update=_on_heatmap_mode_changed,
    )
    show_ghost: BoolProperty(
        name="Show Original Ghost",
        default=False,
        description="Render translucent wireframe of the unmodified original silhouette",
        update=_on_ghost_toggle,
    )
    smart_click_flood: BoolProperty(
        name="Smart Click (Flood Thin)",
        default=True,
        description="Automatically flood-select connected thin vertices below Caution threshold",
    )

    keep_original_backup: BoolProperty(
        name="Keep Original Backup",
        default=True,
        description="Duplicate mesh before baking shape keys and remeshing",
    )
    voxel_remesh_enabled: BoolProperty(
        name="Watertight Voxel Remesh",
        default=True,
        description="Run OpenVDB voxel remesh to resolve self-intersections before export",
    )
    voxel_size_mm: FloatProperty(
        name="Voxel Size (mm)",
        default=0.05,
        min=0.01,
        max=2.0,
        step=1,
        precision=3,
    )
    remesh_adaptivity: FloatProperty(
        name="Adaptivity",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=2,
    )
    decimate_ratio: FloatProperty(
        name="Decimate Ratio",
        default=1.0,
        min=0.05,
        max=1.0,
        precision=2,
        description="Optional post-remesh decimation ratio (1.0 = disabled)",
    )
    export_format: EnumProperty(
        name="Export Format",
        items=[
            ("STL", "STL (.stl)", "Binary STL in millimeters"),
            ("3MF", "3MF (.3mf)", "3D Manufacturing Format in millimeters"),
        ],
        default="STL",
    )
    export_filepath: StringProperty(
        name="Export Path",
        default="//printguard_export.stl",
        subtype="FILE_PATH",
    )
    show_advanced_tuning: BoolProperty(
        name="Advanced Heuristic Tuning",
        default=False,
        description="Reveal internal heuristic tuning parameters for active region",
    )
    debug_enabled: BoolProperty(
        name="Enable Heuristic Debug Log",
        default=False,
        description="Emit structured numeric telemetry reports for heuristic tuning",
    )
    debug_to_console: BoolProperty(
        name="Log to Console (stdout)",
        default=True,
        description="Print debug telemetry blocks to system console stdout",
    )
    debug_to_text_block: BoolProperty(
        name="Log to PG_DebugLog",
        default=True,
        description="Append debug telemetry blocks to Blender's internal PG_DebugLog text block",
    )


CLASSES = (
    PrintGuardRegion,
    PrintGuardObjectSettings,
    PrintGuardSceneSettings,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.printguard = bpy.props.PointerProperty(type=PrintGuardObjectSettings)
    bpy.types.Scene.printguard = bpy.props.PointerProperty(type=PrintGuardSceneSettings)
    handlers = bpy.app.handlers.depsgraph_update_post
    if _on_depsgraph_update_post not in handlers:
        handlers.append(_on_depsgraph_update_post)


def unregister() -> None:
    _PENDING_STACK_REQUESTS.clear()
    _SELF_GEOMETRY_UPDATES.clear()
    _PENDING_EXTERNAL_REANALYZE.clear()
    _EXTERNAL_REANALYZE_ACTIVE.clear()
    handlers = bpy.app.handlers.depsgraph_update_post
    while _on_depsgraph_update_post in handlers:
        handlers.remove(_on_depsgraph_update_post)
    get_ghost_manager().set_enabled(False)
    if hasattr(bpy.types.Scene, "printguard"):
        del bpy.types.Scene.printguard
    if hasattr(bpy.types.Object, "printguard"):
        del bpy.types.Object.printguard
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
