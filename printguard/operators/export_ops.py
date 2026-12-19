"""Operators for manifold audit, watertight commit/remesh, and STL/3MF export."""

from __future__ import annotations

import os

import bpy
from bpy.props import StringProperty
from bpy.types import Operator

from ..core.async_jobs import get_job_registry
from ..core.diagnostics import (
    FinalizeExportReport,
    format_finalize_report,
    get_diagnostics_manager,
)
from ..core.finalize import (
    FinalizeResult,
    FinalizeSnapshot,
    audit_manifold,
    audit_manifold_from_arrays,
    capture_finalize_snapshot,
    capture_manifold_snapshot,
    cleanup_finalize_snapshot,
    commit_finalize_result,
    export_for_print,
    finalize_object,
    run_finalize_worker,
)
from ..state.properties import (
    cancel_pending_stack_request,
    has_deferred_edits,
    is_pick_mode_active,
    resume_model_edits_after_picking,
    set_pick_mode_active,
)
from ..viewport.overlay import update_heatmap_overlay
from ._common import active_mesh_object, ensure_object_mode
from .async_modal import PG_AsyncModalMixin
from .selection_ops import request_stop_pick_mode


def _store_audit_report(pg_obj, report) -> None:
    pg_obj.audit_done = True
    pg_obj.audit_watertight = bool(report.is_watertight)
    pg_obj.audit_non_manifold = int(report.non_manifold_edges)
    pg_obj.audit_boundary = int(report.boundary_edges)
    pg_obj.audit_loose = int(report.loose_verts + report.loose_edges)
    pg_obj.audit_volume_mm3 = float(report.volume_mm3)


def _flush_deferred_edits_if_needed(obj, scene) -> None:
    """Exit pick mode and apply any deferred region edits synchronously before audit/export."""
    if obj is None or scene is None:
        return
    if is_pick_mode_active() or has_deferred_edits(obj):
        if is_pick_mode_active():
            request_stop_pick_mode()
            set_pick_mode_active(False)
        resume_model_edits_after_picking(obj, scene, allow_async=False)


class PG_OT_manifold_audit(PG_AsyncModalMixin, Operator):
    """Audit the active mesh for watertightness, non-manifold edges, and loose geometry"""

    bl_idname = "printguard.manifold_audit"
    bl_label = "Check Manifold"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Checking Manifoldness"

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
        _flush_deferred_edits_if_needed(obj, scene)
        if len(obj.data.vertices) < 10_000:
            return None
        return capture_manifold_snapshot(obj, scene)

    def run_async_worker(self, payload, progress_cb, cancel_event):
        return audit_manifold_from_arrays(
            payload.verts,
            payload.tris,
            payload.edges,
            local_to_mm=payload.local_to_mm,
            face_count=payload.face_count,
            volume_scale_mm3=payload.volume_scale_mm3,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def finish_async(self, context, payload, report):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload.obj_name) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            return {"CANCELLED"}
        return self._commit_audit(obj, scene, report)

    def _commit_audit(self, obj, scene, report):
        pg_scene = scene.printguard
        _store_audit_report(obj.printguard, report)

        fin_rep = FinalizeExportReport(
            object_name=str(obj.name),
            pre_vert_count=report.vert_count,
            pre_face_count=report.face_count,
            post_vert_count=report.vert_count,
            post_face_count=report.face_count,
            voxel_remesh_enabled=False,
            voxel_size_mm=float(pg_scene.voxel_size_mm),
            remesh_time_ms=0.0,
            decimate_ratio=1.0,
            is_watertight=bool(report.is_watertight),
            non_manifold_edges=int(report.non_manifold_edges),
            boundary_edges=int(report.boundary_edges),
            degenerate_faces=int(report.zero_area_faces),
            loose_verts=int(report.loose_verts),
            loose_edges=int(report.loose_edges),
            loose_islands=int(report.loose_islands),
            inverted_normals=bool(report.inverted_normals),
            volume_before_mm3=float(report.volume_mm3),
            volume_after_mm3=float(report.volume_mm3),
            volume_delta_pct=0.0,
        )
        dm = get_diagnostics_manager()
        dm.record_finalize(obj.data.as_pointer(), fin_rep)
        if pg_scene.debug_enabled:
            dm.emit(
                format_finalize_report(fin_rep),
                category="finalize",
                force=True,
                to_stdout=bool(pg_scene.debug_to_console),
                to_text_block=bool(pg_scene.debug_to_text_block),
            )

        status = "WATERTIGHT" if report.is_watertight else "ISSUES FOUND"
        self.report(
            {"INFO" if report.is_watertight else "WARNING"},
            f"{status}: {report.non_manifold_edges} non-manifold, "
            f"{report.boundary_edges} boundary, vol={report.volume_mm3:.1f} mm^3",
        )
        return {"FINISHED"}

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        _flush_deferred_edits_if_needed(obj, scene)
        report = audit_manifold(obj, scene)
        return self._commit_audit(obj, scene, report)


class PG_OT_finalize_mesh(PG_AsyncModalMixin, Operator):
    """Bake deformations and optionally voxel-remesh into a watertight print-ready object"""

    bl_idname = "printguard.finalize_mesh"
    bl_label = "Commit & Prepare"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Committing & Repairing Mesh"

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
        _flush_deferred_edits_if_needed(obj, scene)
        obj_key = obj.data.as_pointer()
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg_scene = scene.printguard
        return capture_finalize_snapshot(
            obj,
            scene,
            keep_backup=bool(pg_scene.keep_original_backup),
            voxel_remesh=bool(pg_scene.voxel_remesh_enabled),
            voxel_size_mm=float(pg_scene.voxel_size_mm),
            adaptivity=float(pg_scene.remesh_adaptivity),
            decimate_ratio=(
                float(pg_scene.decimate_ratio) if pg_scene.voxel_remesh_enabled else 1.0
            ),
        )

    def run_async_worker(
        self, payload: FinalizeSnapshot, progress_cb, cancel_event
    ) -> FinalizeResult:
        return run_finalize_worker(
            payload,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def cleanup_async_payload(self, payload: FinalizeSnapshot) -> None:
        cleanup_finalize_snapshot(payload)

    def finish_async(self, context, payload: FinalizeSnapshot, result: FinalizeResult):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload.obj_name) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            cleanup_finalize_snapshot(payload)
            return {"CANCELLED"}
        target, report = commit_finalize_result(obj, scene, payload, result)
        return self._finish_finalize_ui(target, scene, report, result.finalize_report)

    def _finish_finalize_ui(self, target, scene, report, fin_rep):
        pg_scene = scene.printguard
        _store_audit_report(target.printguard, report)
        if pg_scene.show_ghost:
            pg_scene.show_ghost = False
        if pg_scene.show_highlighting:
            pg_scene.show_highlighting = False
        update_heatmap_overlay(target, scene)

        if pg_scene.debug_enabled and isinstance(fin_rep, FinalizeExportReport):
            get_diagnostics_manager().emit(
                format_finalize_report(fin_rep),
                category="finalize",
                force=True,
                to_stdout=bool(pg_scene.debug_to_console),
                to_text_block=bool(pg_scene.debug_to_text_block),
            )

        self.report(
            {"INFO" if report.is_watertight else "WARNING"},
            f"Prepared '{target.name}' ({report.face_count} tris, "
            f"watertight={report.is_watertight})",
        )
        return {"FINISHED"}

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        _flush_deferred_edits_if_needed(obj, scene)
        pg_scene = scene.printguard

        diag_out: dict[str, object] = {}
        target, report = finalize_object(
            obj,
            scene,
            keep_backup=bool(pg_scene.keep_original_backup),
            voxel_remesh=bool(pg_scene.voxel_remesh_enabled),
            voxel_size_mm=float(pg_scene.voxel_size_mm),
            adaptivity=float(pg_scene.remesh_adaptivity),
            decimate_ratio=(
                float(pg_scene.decimate_ratio) if pg_scene.voxel_remesh_enabled else 1.0
            ),
            diag_out=diag_out,
        )
        return self._finish_finalize_ui(target, scene, report, diag_out.get("finalize_report"))


class PG_OT_export_print(PG_AsyncModalMixin, Operator):
    """Commit PrintGuard stack, optionally remesh, and export a millimeter-accurate STL or 3MF"""

    bl_idname = "printguard.export_print"
    bl_label = "Commit & Export"
    bl_options = {"REGISTER", "UNDO"}
    async_job_label = "Committing & Exporting Print"

    filepath: StringProperty(
        name="File Path",
        subtype="FILE_PATH",
        default="",
    )

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        return obj is not None and len(obj.data.vertices) > 0

    def invoke(self, context, event):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        wm = getattr(context, "window_manager", None)
        if obj is None or scene is None or wm is None:
            return {"CANCELLED"}
        pg_scene = scene.printguard
        ext = ".stl" if pg_scene.export_format == "STL" else ".3mf"
        base = self.filepath or pg_scene.export_filepath or f"//{obj.name}{ext}"
        root, _ = os.path.splitext(bpy.path.abspath(base))
        self.filepath = f"{root}{ext}"
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def prepare_async_payload(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return None
        ensure_object_mode(obj)
        _flush_deferred_edits_if_needed(obj, scene)
        obj_key = obj.data.as_pointer()
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg_scene = scene.printguard

        raw_path = self.filepath or pg_scene.export_filepath or f"//{obj.name}"
        abs_path = bpy.path.abspath(raw_path)
        return capture_finalize_snapshot(
            obj,
            scene,
            keep_backup=bool(pg_scene.keep_original_backup),
            voxel_remesh=bool(pg_scene.voxel_remesh_enabled),
            voxel_size_mm=float(pg_scene.voxel_size_mm),
            adaptivity=float(pg_scene.remesh_adaptivity),
            decimate_ratio=(
                float(pg_scene.decimate_ratio) if pg_scene.voxel_remesh_enabled else 1.0
            ),
            export_filepath=abs_path,
            export_format=str(pg_scene.export_format),
        )

    def run_async_worker(
        self, payload: FinalizeSnapshot, progress_cb, cancel_event
    ) -> FinalizeResult:
        return run_finalize_worker(
            payload,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def cleanup_async_payload(self, payload: FinalizeSnapshot) -> None:
        cleanup_finalize_snapshot(payload)

    def finish_async(self, context, payload: FinalizeSnapshot, result: FinalizeResult):
        scene = getattr(context, "scene", None)
        obj = bpy.data.objects.get(payload.obj_name) or active_mesh_object(context)
        if obj is None or obj.type != "MESH" or scene is None:
            cleanup_finalize_snapshot(payload)
            return {"CANCELLED"}
        target, report = commit_finalize_result(obj, scene, payload, result)
        pg_scene = scene.printguard
        _store_audit_report(target.printguard, report)
        if pg_scene.show_ghost:
            pg_scene.show_ghost = False
        if pg_scene.show_highlighting:
            pg_scene.show_highlighting = False
        update_heatmap_overlay(target, scene)

        out_path = result.export_path or ""
        if out_path:
            pg_scene.export_filepath = out_path

        fin_rep = result.finalize_report
        if pg_scene.debug_enabled and fin_rep is not None:
            get_diagnostics_manager().emit(
                format_finalize_report(fin_rep),
                category="finalize",
                force=True,
                to_stdout=bool(pg_scene.debug_to_console),
                to_text_block=bool(pg_scene.debug_to_text_block),
            )

        self.report(
            {"INFO"},
            f"Exported '{out_path}' (watertight={report.is_watertight}, "
            f"vol={report.volume_mm3:.1f} mm^3)",
        )
        return {"FINISHED"}

    def execute(self, context):
        if (
            not bpy.app.background
            and getattr(context, "window_manager", None) is not None
            and not getattr(self, "_pg_force_sync", False)
        ):
            return self.start_async_modal(context)

        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        _flush_deferred_edits_if_needed(obj, scene)
        pg_scene = scene.printguard

        diag_out: dict[str, object] = {}
        target, report = finalize_object(
            obj,
            scene,
            keep_backup=bool(pg_scene.keep_original_backup),
            voxel_remesh=bool(pg_scene.voxel_remesh_enabled),
            voxel_size_mm=float(pg_scene.voxel_size_mm),
            adaptivity=float(pg_scene.remesh_adaptivity),
            decimate_ratio=(
                float(pg_scene.decimate_ratio) if pg_scene.voxel_remesh_enabled else 1.0
            ),
            diag_out=diag_out,
        )
        _store_audit_report(target.printguard, report)
        if pg_scene.show_ghost:
            pg_scene.show_ghost = False
        if pg_scene.show_highlighting:
            pg_scene.show_highlighting = False
        update_heatmap_overlay(target, scene)

        raw_path = self.filepath or pg_scene.export_filepath
        if not raw_path:
            raw_path = f"//{target.name}"
        abs_path = bpy.path.abspath(raw_path)
        out_path = export_for_print(
            target,
            scene,
            filepath=abs_path,
            file_format=pg_scene.export_format,
        )
        pg_scene.export_filepath = out_path

        fin_rep = get_diagnostics_manager().get_store(target.data.as_pointer()).finalize
        if pg_scene.debug_enabled and fin_rep is not None:
            get_diagnostics_manager().emit(
                format_finalize_report(fin_rep),
                category="finalize",
                force=True,
                to_stdout=bool(pg_scene.debug_to_console),
                to_text_block=bool(pg_scene.debug_to_text_block),
            )

        self.report(
            {"INFO"},
            f"Exported '{out_path}' (watertight={report.is_watertight}, "
            f"vol={report.volume_mm3:.1f} mm^3)",
        )
        return {"FINISHED"}


CLASSES = (
    PG_OT_manifold_audit,
    PG_OT_finalize_mesh,
    PG_OT_export_print,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
