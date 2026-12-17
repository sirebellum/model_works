"""Operators for Heuristic Debug Snapshot, Clipboard Copy, and PG_DebugLog management."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.deform import evaluate_region_stack
from ..core.diagnostics import (
    DEBUG_TEXT_BLOCK_NAME,
    clear_blender_text_block,
    get_diagnostics_manager,
)
from ..core.mesh_cache import build_scale_mesh_report, get_mesh_cache
from ..core.thickness import (
    capture_analysis_snapshot,
    commit_analysis_result,
    run_analysis_worker,
)
from ..state.properties import (
    _snapshot_region_params,
    apply_region_stack_to_object,
    get_region_seeds,
)
from .async_modal import PG_AsyncModalMixin


def _active_mesh_object(context):
    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
        return None
    return obj


def _ensure_object_snapshot(obj, scene) -> str:
    """Populate missing scale/stack telemetry if needed and return full snapshot text."""
    dm = get_diagnostics_manager()
    obj_key = obj.data.as_pointer()
    entry = get_mesh_cache().get_or_build(obj, scene)
    dm.record_scale(obj_key, build_scale_mesh_report(obj, scene, entry))

    store = dm.get_store(obj_key)
    if store.stack is None and len(obj.printguard.regions) > 0:
        apply_region_stack_to_object(obj, scene, refresh_heatmap=False, emit_debug=False)

    return dm.build_snapshot(obj_key)


class _PG_AsyncDebugBase(PG_AsyncModalMixin):
    """Prepare missing MeshCache/analysis/stack telemetry off the main thread."""

    async_job_label = "Building Diagnostic Snapshot"

    def prepare_async_payload(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        entry = get_mesh_cache().get_valid(obj, scene)
        has_seeds = any(bool(get_region_seeds(r)) for r in obj.printguard.regions)
        store = get_diagnostics_manager().get_store(obj.data.as_pointer())
        need_analysis = entry is None or (has_seeds and entry.thickness_mm is None)
        need_stack = store.stack is None and len(obj.printguard.regions) > 0
        if not need_analysis and not need_stack:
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
            "snapshot": snapshot,
            "entry": entry if not need_analysis else None,
            "need_stack": need_stack,
            "region_params": (
                _snapshot_region_params(obj.printguard, pg_scene) if need_stack else []
            ),
        }

    def run_async_worker(self, payload, progress_cb, cancel_event):
        analysis_res = None
        if payload["snapshot"] is not None:
            analysis_res = run_analysis_worker(
                payload["snapshot"],
                progress_cb=lambda f, s: progress_cb(0.75 * f if payload["need_stack"] else f, s),
                cancel_event=cancel_event,
            )
            entry = analysis_res.entry
        else:
            entry = payload["entry"]

        stack_report = None
        if payload["need_stack"] and entry is not None and entry.thickness_mm is not None:
            diag_out: dict[str, object] = {}
            evaluate_region_stack(
                entry.graph,
                entry.thickness_mm,
                payload["region_params"],
                outward_hit_mask=entry.outward_hit_mask,
                ao_openness=entry.ao_openness,
                diagnostics_out=diag_out,
                cancel_event=cancel_event,
                progress_cb=lambda f, s: progress_cb(0.75 + 0.25 * f, s),
            )
            stack_report = diag_out.get("stack_report")

        return {"analysis": analysis_res, "stack_report": stack_report}

    def finish_async(self, context, payload, result):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload["obj_name"]) or _active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        if result["analysis"] is not None:
            commit_analysis_result(obj, scene, result["analysis"])
        if result["stack_report"] is not None:
            get_diagnostics_manager().record_stack(obj.data.as_pointer(), result["stack_report"])
        return self._finish_with_object(obj, scene)

    def _finish_with_object(self, obj, scene):
        raise NotImplementedError


class PG_OT_debug_snapshot(_PG_AsyncDebugBase, Operator):
    """Capture and emit a full PrintGuard heuristic diagnostic snapshot"""

    bl_idname = "printguard.debug_snapshot"
    bl_label = "Print Full Diagnostic Snapshot"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def _finish_with_object(self, obj, scene):
        pg_scene = scene.printguard
        snapshot = _ensure_object_snapshot(obj, scene)
        dm = get_diagnostics_manager()
        to_console = bool(pg_scene.debug_to_console)
        to_tb = bool(pg_scene.debug_to_text_block) or not to_console
        dm.emit(
            snapshot,
            category="snapshot",
            force=True,
            to_stdout=to_console,
            to_text_block=to_tb,
        )
        self.report({"INFO"}, f"Diagnostic snapshot emitted ({len(snapshot.splitlines())} lines)")
        return {"FINISHED"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        return self._finish_with_object(obj, scene)


class PG_OT_debug_copy(_PG_AsyncDebugBase, Operator):
    """Copy the current PrintGuard diagnostic report to the system clipboard"""

    bl_idname = "printguard.debug_copy"
    bl_label = "Copy Debug Report to Clipboard"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def _finish_with_object(self, obj, scene):
        snapshot = _ensure_object_snapshot(obj, scene)
        wm = getattr(bpy.context, "window_manager", None)
        if wm is not None:
            try:
                wm.clipboard = snapshot
            except Exception as exc:
                if bpy.app.background:
                    self.report({"INFO"}, f"Background mode skipped clipboard ({exc})")
                    return {"FINISHED"}
                self.report({"WARNING"}, f"Clipboard unavailable: {exc}")
                return {"CANCELLED"}
        self.report({"INFO"}, f"Copied {len(snapshot.splitlines())} lines to clipboard")
        return {"FINISHED"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        return self._finish_with_object(obj, scene)


class PG_OT_debug_clear(Operator):
    """Clear the internal PG_DebugLog text datablock"""

    bl_idname = "printguard.debug_clear"
    bl_label = "Clear PG_DebugLog"
    bl_options = {"REGISTER"}

    def execute(self, context):
        cleared = clear_blender_text_block(DEBUG_TEXT_BLOCK_NAME)
        if cleared:
            self.report({"INFO"}, f"Cleared '{DEBUG_TEXT_BLOCK_NAME}'")
        else:
            self.report({"INFO"}, f"'{DEBUG_TEXT_BLOCK_NAME}' is already empty")
        return {"FINISHED"}


CLASSES = (
    PG_OT_debug_snapshot,
    PG_OT_debug_copy,
    PG_OT_debug_clear,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
