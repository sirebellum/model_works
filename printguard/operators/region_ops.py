"""Operators for adding, removing, duplicating, reordering, and resetting regions."""

from __future__ import annotations

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from ..core.async_jobs import get_job_registry
from ..core.mesh_cache import get_mesh_cache
from ..state.properties import (
    apply_active_thickening_to_object,
    apply_region_stack_to_object,
    cancel_pending_stack_request,
    clear_deferred_edits_flag,
    clear_selection_highlight_on_object,
    remove_all_thickening_from_object,
    suppress_stack_updates,
    update_selection_preview_on_object,
)
from ..viewport.overlay import COLOR_ATTR_NAME, update_heatmap_overlay
from ._common import active_mesh_object, ensure_object_mode


class PG_OT_region_add(Operator):
    """Add a new empty reinforcement region to the layer stack"""

    bl_idname = "printguard.region_add"
    bl_label = "Add Region"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return active_mesh_object(context) is not None

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        obj_key = obj.data.as_pointer()
        clear_deferred_edits_flag(obj_key)
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg = obj.printguard
        with suppress_stack_updates():
            reg = pg.regions.add()
            reg.name = f"Region {len(pg.regions)}"
            reg.target_thickness_mm = scene.printguard.safe_mm
            reg.thicken_threshold_mm = scene.printguard.danger_mm
            pg.active_region_index = len(pg.regions) - 1
        clear_selection_highlight_on_object(obj, scene, refresh_heatmap=True)
        update_selection_preview_on_object(obj, scene, refresh_heatmap=True, allow_async=True)
        return {"FINISHED"}


class PG_OT_region_remove(Operator):
    """Remove the active reinforcement region from the layer stack"""

    bl_idname = "printguard.region_remove"
    bl_label = "Remove Region"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        pg = obj.printguard
        idx = int(pg.active_region_index)
        was_enabled = bool(pg.regions[idx].enabled)
        pg.regions.remove(idx)
        with suppress_stack_updates():
            pg.active_region_index = max(0, min(idx, len(pg.regions) - 1))
        clear_selection_highlight_on_object(obj, scene, refresh_heatmap=True)
        if was_enabled:
            apply_region_stack_to_object(obj, scene, refresh_heatmap=True, allow_async=True)
        else:
            update_selection_preview_on_object(obj, scene, refresh_heatmap=True, allow_async=True)
        return {"FINISHED"}


class PG_OT_region_duplicate(Operator):
    """Duplicate the active reinforcement region"""

    bl_idname = "printguard.region_duplicate"
    bl_label = "Duplicate Region"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        obj_key = obj.data.as_pointer()
        clear_deferred_edits_flag(obj_key)
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg = obj.printguard
        src_idx = int(pg.active_region_index)
        with suppress_stack_updates():
            dst = pg.regions.add()
            src = pg.regions[src_idx]
            for prop in src.bl_rna.properties:
                pid = prop.identifier
                if pid == "rna_type" or prop.is_readonly:
                    continue
                setattr(dst, pid, getattr(src, pid))
            dst.name = f"{src.name} Copy"
            dst.enabled = False
            pg.active_region_index = len(pg.regions) - 1
        update_selection_preview_on_object(
            obj, scene, refresh_heatmap=True, allow_async=True, mark_pending=True
        )
        return {"FINISHED"}


class PG_OT_region_move(Operator):
    """Move the active reinforcement region up or down in the stack"""

    bl_idname = "printguard.region_move"
    bl_label = "Move Region"
    bl_options = {"REGISTER", "UNDO"}

    direction: EnumProperty(
        items=[("UP", "Up", ""), ("DOWN", "Down", "")],
        default="UP",
    )

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        if obj is None:
            return False
        return len(obj.printguard.regions) > 1

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        obj_key = obj.data.as_pointer()
        clear_deferred_edits_flag(obj_key)
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg = obj.printguard
        idx = int(pg.active_region_index)
        new_idx = idx - 1 if self.direction == "UP" else idx + 1
        if 0 <= new_idx < len(pg.regions):
            pg.regions.move(idx, new_idx)
            with suppress_stack_updates():
                pg.active_region_index = new_idx
            clear_selection_highlight_on_object(obj, scene, refresh_heatmap=False)
            update_selection_preview_on_object(obj, scene, refresh_heatmap=True, allow_async=True)
        return {"FINISHED"}


class PG_OT_apply_thickening(Operator):
    """Apply the current Geometry-Aware Thickening settings to the model"""

    bl_idname = "printguard.apply_thickening"
    bl_label = "Apply"
    bl_description = "Apply the current thickening settings to the model"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        if obj is None:
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        apply_active_thickening_to_object(obj, scene, allow_async=True)
        return {"FINISHED"}


class PG_OT_remove_thickening(Operator):
    """Remove all thickening deformations from the model while keeping selections"""

    bl_idname = "printguard.remove_thickening"
    bl_label = "Remove"
    bl_description = "Remove all thickening from the model while keeping selected regions"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        obj = active_mesh_object(context)
        if obj is None:
            return False
        sk = obj.data.shape_keys
        has_pg_sk = sk is not None and "PrintGuard" in sk.key_blocks
        return len(obj.printguard.regions) > 0 or has_pg_sk

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        remove_all_thickening_from_object(obj, scene)
        return {"FINISHED"}


class PG_OT_reset_mesh(Operator):
    """Discard all PrintGuard regions and restore the unmodified original mesh"""

    bl_idname = "printguard.reset_mesh"
    bl_label = "Reset PrintGuard"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return active_mesh_object(context) is not None

    def execute(self, context):
        obj = active_mesh_object(context)
        scene = getattr(context, "scene", None)
        if obj is None or scene is None:
            return {"CANCELLED"}
        ensure_object_mode(obj)
        obj_key = obj.data.as_pointer()
        clear_deferred_edits_flag(obj_key)
        cancel_pending_stack_request(obj_key)
        get_job_registry().cancel_stack_job(obj_key)
        pg = obj.printguard
        pg.regions.clear()
        pg.active_region_index = 0
        pg.has_analysis = False
        pg.thickening_pending = False
        pg.audit_done = False

        sk = obj.data.shape_keys
        if sk is not None and "PrintGuard" in sk.key_blocks:
            obj.shape_key_remove(sk.key_blocks["PrintGuard"])
            key_blocks = obj.data.shape_keys.key_blocks
            if len(key_blocks) == 1 and "Basis" in key_blocks:
                obj.shape_key_remove(key_blocks["Basis"])

        ca = obj.data.color_attributes.get(COLOR_ATTR_NAME)
        if ca is not None:
            obj.data.color_attributes.remove(ca)

        get_mesh_cache().invalidate(obj)
        context.scene.printguard.heatmap_mode = "NONE"
        update_heatmap_overlay(obj, context.scene)
        return {"FINISHED"}


CLASSES = (
    PG_OT_region_add,
    PG_OT_region_remove,
    PG_OT_region_duplicate,
    PG_OT_region_move,
    PG_OT_apply_thickening,
    PG_OT_remove_thickening,
    PG_OT_reset_mesh,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
