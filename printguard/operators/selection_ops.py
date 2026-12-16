"""Operators for interactive viewport picking, smart thin flood-fill, and auto-selection."""

from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty
from bpy.types import Operator
from bpy_extras import view3d_utils

from ..core.async_jobs import BackgroundJob, get_job_registry
from ..core.geodesic import compute_falloff_weights, compute_geodesic_distances
from ..core.mesh_cache import _compute_topology_sig, extract_blender_mesh_arrays, get_mesh_cache
from ..core.mesh_edit import (
    DeleteHighlightedOutput,
    DeleteHighlightedPayload,
    apply_mesh_arrays_to_object,
    remap_region_seeds,
    run_delete_highlighted_worker,
)
from ..core.picking import PickResult, pick_seed_from_ray, pick_seed_from_world_ray
from ..core.thickness import (
    analyze_blender_object,
    capture_analysis_snapshot,
    commit_analysis_result,
    run_analysis_worker,
)
from ..core.units import get_object_local_to_mm
from ..state.properties import (
    _mark_self_geometry_update,
    _sync_object_analysis_stats,
    apply_region_stack_to_object,
    cancel_pending_stack_request,
    get_region_seeds,
    set_region_seeds,
)
from ..viewport.overlay import get_ghost_manager, tag_viewports_redraw
from .async_modal import PG_AsyncModalMixin

__all__ = [
    "PG_OT_auto_select_fragile",
    "PG_OT_clear_seeds",
    "PG_OT_delete_highlighted",
    "PG_OT_invert_selection",
    "PG_OT_pick_region",
    "PickResult",
    "is_pick_mode_active",
    "pick_seed_from_ray",
    "pick_seed_from_world_ray",
    "request_stop_pick_mode",
    "reset_pick_mode_state",
]

_PICK_MODE_ACTIVE: bool = False
_PICK_STOP_REQUESTED: bool = False


def is_pick_mode_active() -> bool:
    """Return True while interactive Pick Region modal mode is active."""
    return _PICK_MODE_ACTIVE


def request_stop_pick_mode() -> None:
    """Signal an active Pick Region modal operator to exit cleanly."""
    global _PICK_STOP_REQUESTED
    if _PICK_MODE_ACTIVE:
        _PICK_STOP_REQUESTED = True


def reset_pick_mode_state() -> None:
    """Reset module-level Pick Region state (called on unregister/cleanup)."""
    global _PICK_MODE_ACTIVE, _PICK_STOP_REQUESTED
    _PICK_MODE_ACTIVE = False
    _PICK_STOP_REQUESTED = False


def _point_in_region(region, mouse_x: int, mouse_y: int) -> bool:
    return (
        region.width > 1
        and region.height > 1
        and region.x <= mouse_x < region.x + region.width
        and region.y <= mouse_y < region.y + region.height
    )


def _find_3d_window_region_under_mouse(context, mouse_x: int, mouse_y: int):
    """Return ``(area, win_region, rv3d)`` iff mouse is over a 3D Viewport canvas (not UI)."""
    areas = []
    screen = getattr(context, "screen", None)
    if screen is not None:
        areas = [a for a in screen.areas if a.type == "VIEW_3D"]
    elif getattr(context, "area", None) is not None and context.area.type == "VIEW_3D":
        areas = [context.area]

    for area in areas:
        if not (
            area.x <= mouse_x < area.x + area.width
            and area.y <= mouse_y < area.y + area.height
        ):
            continue
        # If pointer is over any UI chrome (N-Panel, Tools, Header, etc.), pass through to UI
        for reg in area.regions:
            if reg.type != "WINDOW" and _point_in_region(reg, mouse_x, mouse_y):
                return None, None, None
        for reg in area.regions:
            if reg.type == "WINDOW" and _point_in_region(reg, mouse_x, mouse_y):
                space = area.spaces.active
                rv3d = getattr(space, "region_3d", None) if space is not None else None
                if rv3d is not None:
                    return area, reg, rv3d
    return None, None, None

_NAV_EVENTS = {
    "MIDDLEMOUSE",
    "WHEELUPMOUSE",
    "WHEELDOWNMOUSE",
    "WHEELINMOUSE",
    "WHEELOUTMOUSE",
    "TRACKPADPAN",
    "TRACKPADZOOM",
    "MOUSEROTATE",
    "NDOF_MOTION",
    "NUMPAD_1",
    "NUMPAD_2",
    "NUMPAD_3",
    "NUMPAD_4",
    "NUMPAD_5",
    "NUMPAD_6",
    "NUMPAD_7",
    "NUMPAD_8",
    "NUMPAD_9",
    "NUMPAD_0",
    "NUMPAD_PERIOD",
}


def _active_mesh_object(context):
    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
        return None
    return obj


class PG_OT_pick_region(Operator):
    """Click on the mesh in the 3D Viewport to pick or edit reinforcement seed points"""

    bl_idname = "printguard.pick_region"
    bl_label = "Pick Region on Model"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        area = getattr(context, "area", None)
        return (
            obj is not None
            and len(obj.data.vertices) > 0
            and not bpy.app.background
            and area is not None
            and area.type == "VIEW_3D"
        )

    def invoke(self, context, event):
        global _PICK_MODE_ACTIVE, _PICK_STOP_REQUESTED
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        wm = getattr(context, "window_manager", None)
        if obj is None or scene is None or wm is None:
            return {"CANCELLED"}

        # Toggle OFF cleanly if user clicks the N-Panel button while Pick mode is active
        if _PICK_MODE_ACTIVE:
            _PICK_STOP_REQUESTED = True
            _PICK_MODE_ACTIVE = False
            window = getattr(context, "window", None)
            if window is not None:
                window.cursor_modal_restore()
            self._set_header_msg(context, None)
            tag_viewports_redraw()
            return {"FINISHED"}

        self._prep_job: BackgroundJob | None = None
        self._prep_timer = None
        self._prep_obj_name: str = obj.name
        self._prep_progress_open: bool = False
        self._cursor_is_crosshair: bool = False
        self._stop_timer = None

        _PICK_MODE_ACTIVE = True
        _PICK_STOP_REQUESTED = False

        entry = get_mesh_cache().get_valid(obj, scene)
        if entry is None or entry.thickness_mm is None:
            if not self._start_prep_job(context, obj, scene):
                return {"CANCELLED"}
            return {"RUNNING_MODAL"}

        self._stop_timer = wm.event_timer_add(0.1, window=getattr(context, "window", None))
        self._update_cursor_for_mouse(context, event)
        self._update_header(context)
        wm.modal_handler_add(self)
        tag_viewports_redraw()
        return {"RUNNING_MODAL"}

    def _start_prep_job(self, context, obj, scene) -> bool:
        """Start background analysis prep job; return False if busy."""
        wm = getattr(context, "window_manager", None)
        if wm is None:
            return False
        pg_scene = scene.printguard
        if get_job_registry().has_active_modal():
            reset_pick_mode_state()
            self.report({"WARNING"}, "PrintGuard is already running a background calculation")
            return False
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
        )
        job = BackgroundJob(
            "Preparing Pick Analysis",
            lambda pcb, cev: run_analysis_worker(snapshot, progress_cb=pcb, cancel_event=cev),
        )
        if not get_job_registry().try_acquire_modal(job):
            reset_pick_mode_state()
            self.report({"WARNING"}, "PrintGuard is already running a background calculation")
            return False
        self._prep_obj_name = obj.name
        self._prep_job = job
        self._prep_timer = wm.event_timer_add(0.05, window=getattr(context, "window", None))
        wm.progress_begin(0, 100)
        self._prep_progress_open = True
        self._set_crosshair_cursor(context, False)
        self._set_header_msg(context, "PrintGuard: Analyzing mesh for picking... 0% (Esc)")
        wm.modal_handler_add(self)
        job.start()
        tag_viewports_redraw()
        return True

    def _set_crosshair_cursor(self, context, enabled: bool) -> None:
        window = getattr(context, "window", None)
        if window is None:
            return
        if enabled and not self._cursor_is_crosshair:
            window.cursor_modal_set("CROSSHAIR")
            self._cursor_is_crosshair = True
        elif not enabled and self._cursor_is_crosshair:
            window.cursor_modal_restore()
            self._cursor_is_crosshair = False

    def _update_cursor_for_mouse(self, context, event) -> bool:
        """Set crosshair only when hovering the 3D viewport canvas; return True if over canvas."""
        _, win_reg, _ = _find_3d_window_region_under_mouse(
            context, int(event.mouse_x), int(event.mouse_y)
        )
        over_canvas = win_reg is not None
        self._set_crosshair_cursor(context, over_canvas)
        return over_canvas

    def _set_header_msg(self, context, msg: str | None) -> None:
        area = getattr(context, "area", None)
        if area is not None:
            area.header_text_set(msg)
        workspace = getattr(context, "workspace", None)
        if workspace is not None:
            workspace.status_text_set(msg)

    def _update_header(self, context) -> None:
        scene = getattr(context, "scene", None)
        if scene is None:
            return
        flood_state = "ON" if scene.printguard.smart_click_flood else "OFF"
        msg = (
            f"PrintGuard Pick: LMB=New | Shift+LMB=Add | Alt+LMB=Remove | "
            f"F=SmartFlood({flood_state}) | RMB/Enter/Esc=Done"
        )
        self._set_header_msg(context, msg)

    def _cleanup_prep(self, context) -> None:
        wm = getattr(context, "window_manager", None)
        if wm is not None and self._prep_timer is not None:
            try:
                wm.event_timer_remove(self._prep_timer)
            except Exception:
                pass
            self._prep_timer = None
        if wm is not None and self._prep_progress_open:
            try:
                wm.progress_end()
            except Exception:
                pass
            self._prep_progress_open = False
        if self._prep_job is not None:
            get_job_registry().release_modal(self._prep_job)
            self._prep_job = None

    def _finish(self, context) -> None:
        if getattr(self, "_prep_job", None) is not None:
            self._prep_job.cancel()
        self._cleanup_prep(context)
        wm = getattr(context, "window_manager", None)
        if wm is not None and getattr(self, "_stop_timer", None) is not None:
            try:
                wm.event_timer_remove(self._stop_timer)
            except Exception:
                pass
            self._stop_timer = None
        self._set_crosshair_cursor(context, False)
        window = getattr(context, "window", None)
        if window is not None:
            window.cursor_modal_restore()
        reset_pick_mode_state()
        self._set_header_msg(context, None)
        tag_viewports_redraw()

    def cancel(self, context) -> None:
        self._finish(context)

    def modal(self, context, event):
        if _PICK_STOP_REQUESTED:
            self._finish(context)
            return {"FINISHED"}

        # Phase 1: if initial analysis is running in background, keep UI responsive until ready
        if self._prep_job is not None:
            if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
                self._prep_job.cancel()
                self._finish(context)
                self.report({"INFO"}, "Pick Region analysis cancelled")
                return {"CANCELLED"}
            if event.type == "TIMER":
                prog, status = self._prep_job.get_state()
                pct = int(round(prog * 100.0))
                wm = getattr(context, "window_manager", None)
                if wm is not None and self._prep_progress_open:
                    wm.progress_update(pct)
                if not self._prep_job.is_done():
                    self._set_header_msg(
                        context, f"PrintGuard: {status} ({pct}%) — Esc to cancel"
                    )
                    tag_viewports_redraw()
                    return {"RUNNING_MODAL"}

                job = self._prep_job
                self._cleanup_prep(context)
                if job.is_cancelled:
                    self._finish(context)
                    return {"CANCELLED"}
                if job.error is not None:
                    self._finish(context)
                    self.report({"ERROR"}, f"Analysis failed: {job.error}")
                    return {"CANCELLED"}

                obj = bpy.data.objects.get(self._prep_obj_name) or _active_mesh_object(context)
                scene = getattr(context, "scene", None)
                if obj is None or scene is None:
                    self._finish(context)
                    return {"CANCELLED"}
                commit_analysis_result(obj, scene, job.result)
                wm = getattr(context, "window_manager", None)
                if wm is not None and self._stop_timer is None:
                    self._stop_timer = wm.event_timer_add(
                        0.1, window=getattr(context, "window", None)
                    )
                self._update_cursor_for_mouse(context, event)
                self._update_header(context)
                tag_viewports_redraw()
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}

        if event.type == "TIMER":
            return {"PASS_THROUGH"}

        if event.type in {"RIGHTMOUSE", "ESC", "RET", "NUMPAD_ENTER", "SPACE"} and (
            event.value == "PRESS"
        ):
            self._finish(context)
            return {"FINISHED"}

        if event.type == "F" and event.value == "PRESS":
            scene = getattr(context, "scene", None)
            if scene is not None:
                pg_scene = scene.printguard
                pg_scene.smart_click_flood = not pg_scene.smart_click_flood
                self._update_header(context)
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            self._update_cursor_for_mouse(context, event)
            return {"PASS_THROUGH"}

        if event.type in _NAV_EVENTS:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            _, win_reg, rv3d = _find_3d_window_region_under_mouse(
                context, int(event.mouse_x), int(event.mouse_y)
            )
            obj = _active_mesh_object(context)
            scene = getattr(context, "scene", None)
            if win_reg is None or rv3d is None or obj is None or scene is None:
                # Pointer is over N-Panel / Header / another area: let normal UI click through
                self._set_crosshair_cursor(context, False)
                return {"PASS_THROUGH"}

            # Never run a synchronous BVH/thickness build inside a click if cache became stale
            cur_entry = get_mesh_cache().get_valid(obj, scene)
            if cur_entry is None or cur_entry.thickness_mm is None:
                if not self._start_prep_job(context, obj, scene):
                    self._finish(context)
                    return {"CANCELLED"}
                return {"RUNNING_MODAL"}

            coord = (event.mouse_x - win_reg.x, event.mouse_y - win_reg.y)
            ray_origin_w = view3d_utils.region_2d_to_origin_3d(win_reg, rv3d, coord)
            ray_dir_w = view3d_utils.region_2d_to_vector_3d(win_reg, rv3d, coord)

            mode = "REMOVE" if event.alt else ("ADD" if event.shift else "NEW")
            pick_seed_from_world_ray(
                obj,
                scene,
                ray_origin_w,
                ray_dir_w,
                mode=mode,
                refresh_heatmap=True,
                emit_debug=True,
                force_debug=True,
                allow_async=True,
            )
            return {"RUNNING_MODAL"}

        # Pass through clicks/shortcuts outside the 3D viewport canvas
        _, win_reg, _ = _find_3d_window_region_under_mouse(
            context, int(event.mouse_x), int(event.mouse_y)
        )
        if win_reg is None:
            self._set_crosshair_cursor(context, False)
            return {"PASS_THROUGH"}

        return {"RUNNING_MODAL"}


class PG_OT_auto_select_fragile(PG_AsyncModalMixin, Operator):
    """Create a reinforcement region seeded by all vertices below the fragility threshold"""

    bl_idname = "printguard.auto_select_fragile"
    bl_label = "Auto-Select Fragile"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Auto-Selecting Fragile Regions"

    use_support_risk: BoolProperty(
        name="Thin + Overhang Only",
        default=False,
        description="Only select vertices that are both thin and in overhang support risk",
    )

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def prepare_async_payload(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        pg_scene = scene.printguard
        entry = get_mesh_cache().get_valid(obj, scene)
        need_analysis = entry is None or entry.thickness_mm is None or entry.support_risk is None
        if not need_analysis:
            # Already analyzed: selecting mask is a fast vectorized numpy op
            return None
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
        )
        return {
            "obj_name": obj.name,
            "snapshot": snapshot,
            "use_support_risk": bool(self.use_support_risk),
            "danger_mm": float(pg_scene.danger_mm),
        }

    def run_async_worker(self, payload, progress_cb, cancel_event):
        res = run_analysis_worker(
            payload["snapshot"],
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        if payload["use_support_risk"]:
            mask = res.support_risk >= 0.45
        else:
            mask = res.thickness_mm < payload["danger_mm"]
        seeds = np.flatnonzero(mask).astype(int).tolist()
        return {"analysis": res, "seeds": seeds}

    def finish_async(self, context, payload, result):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or _active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        commit_analysis_result(obj, scene, result["analysis"])
        return self._apply_auto_seeds(obj, scene, result["seeds"])

    def _apply_auto_seeds(self, obj, scene, seeds: list[int]):
        pg_scene = scene.printguard
        pg_obj = obj.printguard
        if not seeds:
            self.report({"INFO"}, "No vertices fell below the fragility threshold")
            return {"CANCELLED"}

        reg = pg_obj.regions.add()
        reg.name = "Auto Fragile" if not self.use_support_risk else "Auto Support Risk"
        reg.spread_mm = 1.5
        reg.falloff_mm = 1.5
        reg.target_thickness_mm = pg_scene.safe_mm
        reg.thicken_threshold_mm = pg_scene.danger_mm
        set_region_seeds(reg, seeds)
        pg_obj.active_region_index = len(pg_obj.regions) - 1
        pg_obj.has_analysis = True

        if pg_scene.heatmap_mode == "NONE":
            pg_scene.heatmap_mode = "SELECTION_MASK"

        apply_region_stack_to_object(
            obj, scene, refresh_heatmap=True, force_debug=True, allow_async=True
        )
        self.report({"INFO"}, f"Auto-selected {len(seeds)} fragile seed vertices")
        return {"FINISHED"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        pg_scene = scene.printguard

        entry = get_mesh_cache().get_or_build(obj, scene)
        if entry.thickness_mm is None or entry.support_risk is None:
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

        assert entry.thickness_mm is not None and entry.support_risk is not None
        if self.use_support_risk:
            mask = entry.support_risk >= 0.45
        else:
            mask = entry.thickness_mm < pg_scene.danger_mm

        seeds = np.flatnonzero(mask).astype(int).tolist()
        return self._apply_auto_seeds(obj, scene, seeds)


class PG_OT_clear_seeds(Operator):
    """Clear seed vertices on the active reinforcement region"""

    bl_idname = "printguard.clear_seeds"
    bl_label = "Clear Seeds"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        obj_key = obj.data.as_pointer()
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg = obj.printguard
        reg = pg.regions[pg.active_region_index]
        set_region_seeds(reg, [])
        apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
        return {"FINISHED"}


class PG_OT_invert_selection(PG_AsyncModalMixin, Operator):
    """Invert the active region's current surface coverage into new seeds"""

    bl_idname = "printguard.invert_selection"
    bl_label = "Invert Selection"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Inverting Selection"

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def prepare_async_payload(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        pg = obj.printguard
        reg = pg.regions[pg.active_region_index]
        entry = get_mesh_cache().get_valid(obj, scene)
        need_analysis = entry is None or entry.thickness_mm is None
        if not need_analysis and len(obj.data.vertices) < 25_000:
            return None
        pg_scene = scene.printguard
        snapshot = (
            capture_analysis_snapshot(
                obj,
                scene,
                danger_mm=pg_scene.danger_mm,
                safe_mm=pg_scene.safe_mm,
                overhang_angle_deg=pg_scene.overhang_angle_deg,
                use_deformed=False,
                caution_mm=pg_scene.caution_mm,
            )
            if need_analysis
            else None
        )
        return {
            "obj_name": obj.name,
            "region_index": int(pg.active_region_index),
            "graph": entry.graph if not need_analysis else None,
            "snapshot": snapshot,
            "seeds": get_region_seeds(reg),
            "spread_mm": float(reg.spread_mm),
            "falloff_mm": float(reg.falloff_mm),
            "crease_stop_enabled": bool(reg.crease_stop_enabled),
            "crease_angle_deg": float(reg.crease_angle_deg),
        }

    def run_async_worker(self, payload, progress_cb, cancel_event):
        analysis_res = None
        if payload["snapshot"] is not None:
            analysis_res = run_analysis_worker(
                payload["snapshot"],
                progress_cb=lambda f, s: progress_cb(0.70 * f, s),
                cancel_event=cancel_event,
            )
            graph = analysis_res.entry.graph
            prog_base = 0.70
        else:
            graph = payload["graph"]
            prog_base = 0.0
        progress_cb(prog_base + 0.10, "Computing geodesic surface distances...")
        dists = compute_geodesic_distances(
            graph,
            payload["seeds"],
            max_radius_mm=payload["spread_mm"] + payload["falloff_mm"],
            crease_stop_enabled=payload["crease_stop_enabled"],
            crease_angle_deg=payload["crease_angle_deg"],
            cancel_event=cancel_event,
        )
        progress_cb(prog_base + 0.25, "Inverting selection weights...")
        weights = compute_falloff_weights(dists, payload["spread_mm"], payload["falloff_mm"])
        inverted = np.flatnonzero(weights < 0.5).astype(int).tolist()
        return {"analysis": analysis_res, "inverted": inverted}

    def finish_async(self, context, payload, result):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or _active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        if result["analysis"] is not None:
            commit_analysis_result(obj, scene, result["analysis"])
        pg = obj.printguard
        idx = int(payload["region_index"])
        if not (0 <= idx < len(pg.regions)):
            return {"CANCELLED"}
        reg = pg.regions[idx]
        set_region_seeds(reg, result["inverted"])
        reg.spread_mm = 0.0
        apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
        return {"FINISHED"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        pg = obj.printguard
        reg = pg.regions[pg.active_region_index]
        entry = get_mesh_cache().get_or_build(obj, scene)
        seeds = get_region_seeds(reg)
        dists = compute_geodesic_distances(
            entry.graph,
            seeds,
            max_radius_mm=reg.spread_mm + reg.falloff_mm,
            crease_stop_enabled=reg.crease_stop_enabled,
            crease_angle_deg=reg.crease_angle_deg,
        )
        weights = compute_falloff_weights(dists, reg.spread_mm, reg.falloff_mm)
        inverted = np.flatnonzero(weights < 0.5).astype(int).tolist()
        set_region_seeds(reg, inverted)
        reg.spread_mm = 0.0
        apply_region_stack_to_object(obj, scene, refresh_heatmap=True)
        return {"FINISHED"}


class PG_OT_delete_highlighted(PG_AsyncModalMixin, Operator):
    """Delete the active region's highlighted geometry and cap any cut openings"""

    bl_idname = "printguard.delete_highlighted"
    bl_label = "Delete Highlighted Area"
    bl_description = (
        "Remove the active highlighted region from the mesh and cap newly opened boundaries"
    )
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Deleting Highlighted Area"

    cap_holes: BoolProperty(
        name="Cap Cut Openings (Watertight)",
        description=(
            "Fill newly created cut openings with outward-facing triangles "
            "so the mesh stays watertight"
        ),
        default=True,
    )

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        if not (0 <= pg.active_region_index < len(pg.regions)):
            return False
        return len(get_region_seeds(pg.regions[pg.active_region_index])) > 0

    def _build_payload(self, obj, scene) -> DeleteHighlightedPayload:
        obj_key = obj.data.as_pointer()
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)

        pg = obj.printguard
        reg_idx = int(pg.active_region_index)
        reg = pg.regions[reg_idx]
        pg_scene = scene.printguard
        local_to_mm, _ = get_object_local_to_mm(obj, scene)
        world_normal_mat3 = np.array(
            obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32
        )

        entry = get_mesh_cache().get_valid(obj, scene)
        if entry is not None:
            verts = entry.graph.verts
            tris = entry.graph.tris
            graph = entry.graph
            old_thick = entry.thickness_mm
            old_ao = entry.ao_openness
            old_outward = entry.outward_hit_mask
        else:
            verts, tris, _ = extract_blender_mesh_arrays(
                obj, use_basis=True, use_deformed=False
            )
            graph = None
            old_thick = None
            old_ao = None
            old_outward = None

        return DeleteHighlightedPayload(
            obj_name=str(obj.name),
            region_index=reg_idx,
            local_to_mm=float(local_to_mm),
            world_normal_mat3=world_normal_mat3,
            verts=verts,
            tris=tris,
            graph=graph,
            seeds=get_region_seeds(reg),
            spread_mm=float(reg.spread_mm),
            falloff_mm=float(reg.falloff_mm),
            crease_stop_enabled=bool(reg.crease_stop_enabled),
            crease_angle_deg=float(reg.crease_angle_deg),
            cap_holes=bool(self.cap_holes),
            danger_mm=float(pg_scene.danger_mm),
            safe_mm=float(pg_scene.safe_mm),
            overhang_angle_deg=float(pg_scene.overhang_angle_deg),
            old_thickness_mm=old_thick,
            old_ao_openness=old_ao,
            old_outward_hit_mask=old_outward,
            thicken_threshold_enabled=bool(reg.thicken_threshold_enabled),
            thicken_threshold_mm=float(reg.thicken_threshold_mm),
        )

    def _commit_delete_output(
        self,
        obj,
        scene,
        payload: DeleteHighlightedPayload,
        output: DeleteHighlightedOutput,
        *,
        allow_async: bool,
    ) -> None:
        old_key = obj.data.as_pointer()
        _mark_self_geometry_update(old_key)
        apply_mesh_arrays_to_object(
            obj, output.delete_result.verts, output.delete_result.tris
        )
        get_ghost_manager().invalidate()

        pg = obj.printguard
        idx = int(payload.region_index)
        if 0 <= idx < len(pg.regions):
            pg.regions.remove(idx)
            pg.active_region_index = max(0, min(idx, len(pg.regions) - 1))

        old_to_new = output.delete_result.old_to_new
        for rem_reg in pg.regions:
            remapped = remap_region_seeds(get_region_seeds(rem_reg), old_to_new)
            set_region_seeds(rem_reg, remapped)

        new_entry = output.cache_entry
        new_entry.topology_sig = _compute_topology_sig(obj.data, payload.local_to_mm)
        get_mesh_cache().put(obj, new_entry)

        pg.has_analysis = new_entry.thickness_mm is not None
        _sync_object_analysis_stats(
            obj, scene, new_entry.thickness_mm, new_entry.support_risk
        )

        apply_region_stack_to_object(
            obj,
            scene,
            refresh_heatmap=True,
            allow_async=allow_async,
        )
        tag_viewports_redraw()

        del_res = output.delete_result
        self.report(
            {"INFO"},
            f"Deleted {del_res.deleted_vert_count} verts ({del_res.deleted_tri_count} tris); "
            f"capped {del_res.holes_capped} opening(s)",
        )

    def prepare_async_payload(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        pg = obj.printguard
        if not (0 <= pg.active_region_index < len(pg.regions)):
            return None
        if not get_region_seeds(pg.regions[pg.active_region_index]):
            return None
        return self._build_payload(obj, scene)

    def run_async_worker(self, payload, progress_cb, cancel_event):
        return run_delete_highlighted_worker(
            payload,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def finish_async(self, context, payload, result):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload.obj_name) or _active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        self._commit_delete_output(obj, scene, payload, result, allow_async=True)
        return {"FINISHED"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        pg = obj.printguard
        if not (0 <= pg.active_region_index < len(pg.regions)):
            return {"CANCELLED"}
        if not get_region_seeds(pg.regions[pg.active_region_index]):
            self.report({"WARNING"}, "No highlighted seeds in the active region")
            return {"CANCELLED"}

        payload = self._build_payload(obj, scene)
        try:
            output = run_delete_highlighted_worker(payload)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        self._commit_delete_output(obj, scene, payload, output, allow_async=False)
        return {"FINISHED"}


CLASSES = (
    PG_OT_pick_region,
    PG_OT_auto_select_fragile,
    PG_OT_clear_seeds,
    PG_OT_delete_highlighted,
    PG_OT_invert_selection,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
