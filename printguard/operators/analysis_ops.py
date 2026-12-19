"""Operators for wall-thickness fragility analysis and millimeter scale normalization."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.diagnostics import (
    format_scale_mesh_report,
    format_thickness_report,
    get_diagnostics_manager,
)
from ..core.mesh_cache import build_scale_mesh_report, get_mesh_cache
from ..core.thickness import (
    AnalysisResult,
    analyze_blender_object,
    capture_analysis_snapshot,
    commit_analysis_result,
    run_analysis_worker,
)
from ..core.units import apply_object_scale, scale_object_to_height_mm
from ..state.properties import (
    apply_region_stack_to_object,
    get_region_seeds,
    update_selection_preview_on_object,
)
from ._common import active_mesh_object, ensure_object_mode
from .async_modal import PG_AsyncModalMixin


def _emit_analysis_debug_if_enabled(obj, scene) -> None:
    pg_scene = scene.printguard
    if not pg_scene.debug_enabled:
        return
    dm = get_diagnostics_manager()
    store = dm.get_store(obj.data.as_pointer())
    blocks = []
    if store.scale is not None:
        blocks.append(format_scale_mesh_report(store.scale))
    if store.thickness is not None:
        blocks.append(format_thickness_report(store.thickness))
    if blocks:
        dm.emit(
            "\n".join(blocks),
            category="analysis",
            force=True,
            to_stdout=bool(pg_scene.debug_to_console),
            to_text_block=bool(pg_scene.debug_to_text_block),
        )


class PG_OT_analyze_fragility(PG_AsyncModalMixin, Operator):
    """Run millimeter wall-thickness and overhang support-risk analysis on the active mesh"""

    bl_idname = "printguard.analyze_fragility"
    bl_label = "Analyze Fragility"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Analyzing Fragility"

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def prepare_async_payload(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        ensure_object_mode(obj)
        pg_scene = scene.printguard
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        return {"obj_name": obj.name, "snapshot": snapshot}

    def run_async_worker(self, payload, progress_cb, cancel_event) -> AnalysisResult:
        return run_analysis_worker(
            payload["snapshot"],
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def finish_async(self, context, payload, result: AnalysisResult):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        return self._finalize_analysis(obj, scene, result)

    def _finalize_analysis(self, obj, scene, result: AnalysisResult):
        commit_analysis_result(obj, scene, result)
        pg_scene = scene.printguard
        pg_obj = obj.printguard

        _emit_analysis_debug_if_enabled(obj, scene)

        if not pg_scene.show_highlighting:
            pg_scene.show_highlighting = True
        if pg_scene.heatmap_mode == "NONE":
            pg_scene.heatmap_mode = "THICKNESS"
        else:
            if any(r.enabled for r in pg_obj.regions):
                apply_region_stack_to_object(
                    obj, scene, refresh_heatmap=True, emit_debug=False, allow_async=True
                )
            else:
                update_selection_preview_on_object(
                    obj, scene, refresh_heatmap=True, allow_async=True
                )

        self.report(
            {"INFO"},
            f"Analyzed {len(result.thickness_mm)} verts | "
            f"Min: {pg_obj.last_min_thickness_mm:.2f} mm | "
            f"Danger verts: {pg_obj.last_fragile_count}",
        )
        return {"FINISHED"}

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        pg_scene = scene.printguard

        get_mesh_cache().invalidate(obj)
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        result = run_analysis_worker(snapshot)
        commit_analysis_result(obj, scene, result)
        _emit_analysis_debug_if_enabled(obj, scene)

        if not pg_scene.show_highlighting:
            pg_scene.show_highlighting = True
        if pg_scene.heatmap_mode == "NONE":
            pg_scene.heatmap_mode = "THICKNESS"
        else:
            if any(r.enabled for r in obj.printguard.regions):
                apply_region_stack_to_object(
                    obj, scene, refresh_heatmap=True, emit_debug=False, allow_async=False
                )
            else:
                update_selection_preview_on_object(
                    obj, scene, refresh_heatmap=True, allow_async=False
                )

        self.report(
            {"INFO"},
            f"Analyzed {len(result.thickness_mm)} verts | "
            f"Min: {obj.printguard.last_min_thickness_mm:.2f} mm | "
            f"Danger verts: {obj.printguard.last_fragile_count}",
        )
        return {"FINISHED"}


class PG_OT_normalize_scale(PG_AsyncModalMixin, Operator):
    """Apply object scale into mesh geometry for accurate millimeter calculations"""

    bl_idname = "printguard.normalize_scale"
    bl_label = "Normalize Scale"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Re-analyzing After Scale Normalize"

    @classmethod
    def poll(cls, context) -> bool:
        return active_mesh_object(context) is not None

    def prepare_async_payload(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        if not has_seeds:
            return None
        ensure_object_mode(obj)
        changed = apply_object_scale(obj)
        if not changed:
            return {"obj_name": obj.name, "changed": False, "snapshot": None}
        get_mesh_cache().invalidate(obj)
        pg_scene = scene.printguard
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        return {"obj_name": obj.name, "changed": True, "snapshot": snapshot}

    def run_async_worker(self, payload, progress_cb, cancel_event):
        if payload["snapshot"] is None:
            return None
        return run_analysis_worker(
            payload["snapshot"],
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def finish_async(self, context, payload, result):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        if result is not None:
            commit_analysis_result(obj, scene, result)
            if any(r.enabled for r in obj.printguard.regions):
                apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
            else:
                update_selection_preview_on_object(
                    obj, scene, refresh_heatmap=True, allow_async=True
                )
        else:
            cached_entry = get_mesh_cache().get_valid(obj, scene)
            get_diagnostics_manager().record_scale(
                obj.data.as_pointer(), build_scale_mesh_report(obj, scene, cached_entry)
            )
        msg = (
            "Applied object scale to mesh and shape keys"
            if payload["changed"]
            else "Object scale is already normalized (1, 1, 1)"
        )
        self.report({"INFO"}, msg)
        return {"FINISHED"}

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        changed = apply_object_scale(obj)
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        if changed:
            get_mesh_cache().invalidate(obj)
            if obj.printguard.has_analysis and not has_seeds:
                obj.printguard.has_analysis = False
                if scene.printguard.heatmap_mode in {"THICKNESS", "SUPPORT_RISK"}:
                    scene.printguard.heatmap_mode = "NONE"

        cached_entry = get_mesh_cache().get_valid(obj, scene)
        get_diagnostics_manager().record_scale(
            obj.data.as_pointer(), build_scale_mesh_report(obj, scene, cached_entry)
        )
        if changed and has_seeds:
            if any(r.enabled for r in obj.printguard.regions):
                apply_region_stack_to_object(obj, scene, refresh_heatmap=True)
            else:
                update_selection_preview_on_object(obj, scene, refresh_heatmap=True)

        msg = (
            "Applied object scale to mesh and shape keys"
            if changed
            else "Object scale is already normalized (1, 1, 1)"
        )
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class PG_OT_set_target_height(PG_AsyncModalMixin, Operator):
    """Uniformly scale object so its physical Z height matches Target Height (mm)"""

    bl_idname = "printguard.set_target_height"
    bl_label = "Set Height (mm)"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Re-analyzing After Height Scale"

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def prepare_async_payload(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        if not obj.printguard.has_analysis and not has_seeds:
            # Fast pure-scale path: let execute() finish synchronously in milliseconds
            return None

        ensure_object_mode(obj)
        target_mm = float(scene.printguard.target_height_mm)
        new_h = scale_object_to_height_mm(obj, scene, target_mm)
        get_mesh_cache().invalidate(obj)
        pg_scene = scene.printguard
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=False,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        return {"obj_name": obj.name, "new_h": new_h, "snapshot": snapshot}

    def run_async_worker(self, payload, progress_cb, cancel_event) -> AnalysisResult:
        return run_analysis_worker(
            payload["snapshot"],
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def finish_async(self, context, payload, result: AnalysisResult):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        commit_analysis_result(obj, scene, result)
        if any(r.enabled for r in obj.printguard.regions):
            apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
        else:
            update_selection_preview_on_object(obj, scene, refresh_heatmap=True, allow_async=True)
        self.report({"INFO"}, f"Object height scaled to {payload['new_h']:.2f} mm")
        return {"FINISHED"}

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        target_mm = float(scene.printguard.target_height_mm)
        new_h = scale_object_to_height_mm(obj, scene, target_mm)
        get_mesh_cache().invalidate(obj)
        get_diagnostics_manager().record_scale(
            obj.data.as_pointer(), build_scale_mesh_report(obj, scene, None)
        )
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        if obj.printguard.has_analysis:
            analyze_blender_object(
                obj,
                scene,
                danger_mm=scene.printguard.danger_mm,
                safe_mm=scene.printguard.safe_mm,
                overhang_angle_deg=scene.printguard.overhang_angle_deg,
                use_deformed=False,
                caution_mm=scene.printguard.caution_mm,
            )
        if obj.printguard.has_analysis or has_seeds:
            if any(r.enabled for r in obj.printguard.regions):
                apply_region_stack_to_object(obj, scene, refresh_heatmap=True)
            else:
                update_selection_preview_on_object(obj, scene, refresh_heatmap=True)
        self.report({"INFO"}, f"Object height scaled to {new_h:.2f} mm")
        return {"FINISHED"}


CLASSES = (
    PG_OT_analyze_fragility,
    PG_OT_normalize_scale,
    PG_OT_set_target_height,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
