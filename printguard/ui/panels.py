"""3D Viewport N-Panel UI for PrintGuard."""

from __future__ import annotations

import bpy
from bpy.types import Panel, UIList

from ..core.async_jobs import get_job_registry
from ..core.units import get_object_local_to_mm
from ..operators.selection_ops import is_pick_mode_active
from ..state.properties import is_pick_modifier_deferred, is_threshold_pick_mode_active


class PG_UL_regions(UIList):
    """Layer stack list displaying each reinforcement region and visibility toggle."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "name", text="", emboss=False, icon="MOD_SOLIDIFY")
            sub = row.row(align=True)
            sub.scale_x = 0.85
            if item.stat_vertex_count > 0:
                sub.label(text=f"{item.stat_vertex_count}v")
            vis_icon = "HIDE_OFF" if item.enabled else "HIDE_ON"
            row.prop(item, "enabled", text="", icon=vis_icon, emboss=False)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text="", icon="MOD_SOLIDIFY")


class PG_PT_setup_analysis(Panel):
    """Setup printer profile, fragility analysis, and viewport heatmap."""

    bl_label = "Setup & Analysis"
    bl_idname = "PG_PT_setup_analysis"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PrintGuard"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        pg_scene = scene.printguard
        obj = context.active_object

        is_busy, status_txt, prog = get_job_registry().get_status_banner()
        if is_busy:
            busy_box = layout.box()
            busy_box.label(text=f"{status_txt} ({int(round(prog * 100.0))}%)", icon="TIME")
            busy_box.label(text="Press Esc in viewport to cancel", icon="CANCEL")

        box = layout.box()
        box.prop(pg_scene, "printer_preset")
        col = box.column(align=True)
        row = col.row(align=True)
        row.prop(pg_scene, "danger_mm")
        row.prop(pg_scene, "safe_mm")
        col.prop(pg_scene, "overhang_angle_deg")

        if obj is None or obj.type != "MESH":
            layout.label(text="Select a Mesh object to begin.", icon="INFO")
            return

        pg_obj = obj.printguard
        _, is_non_uniform = get_object_local_to_mm(obj, scene)
        if is_non_uniform:
            warn_box = layout.box()
            warn_row = warn_box.row()
            warn_row.alert = True
            warn_row.label(
                text="Non-uniform scale detected — apply scale for accurate mm",
                icon="ERROR",
            )

        col = layout.column(align=True)
        col.scale_y = 1.25
        col.operator("printguard.analyze_fragility", icon="SHADING_RENDERED")

        if pg_obj.has_analysis:
            stats_box = layout.box()
            stats_box.label(
                text=f"Min Wall: {pg_obj.last_min_thickness_mm:.2f} mm | "
                f"Danger: {pg_obj.last_fragile_count}v | "
                f"Support Risk: {pg_obj.last_support_risk_count}v",
                icon="INFO",
            )

        vis_box = layout.box()
        hl_row = vis_box.row(align=True)
        hl_row.prop(
            pg_scene,
            "show_highlighting",
            text="Hide Highlighting" if pg_scene.show_highlighting else "Show Highlighting",
            icon="HIDE_OFF" if pg_scene.show_highlighting else "HIDE_ON",
            toggle=True,
        )
        vis_box.prop(pg_scene, "heatmap_mode")
        if pg_scene.show_highlighting:
            if pg_scene.heatmap_mode == "THICKNESS":
                vis_box.label(
                    text="Red: Danger | Amber-Yellow: Caution | Green: Safe",
                    icon="COLOR",
                )
            elif pg_scene.heatmap_mode == "SELECTION_MASK":
                vis_box.label(
                    text="Cyan: Danger | Amber-Gold: Caution | Green: Safe",
                    icon="COLOR",
                )
        vis_box.prop(pg_scene, "show_ghost", icon="GHOST_ENABLED")


class PG_PT_regions(Panel):
    """Non-destructive Reinforcement Region Layer Stack."""

    bl_label = "Reinforcement Regions"
    bl_idname = "PG_PT_regions"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PrintGuard"

    @classmethod
    def poll(cls, context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        pg_obj = obj.printguard
        pg_scene = context.scene.printguard

        picking = is_pick_mode_active()
        pick_row = layout.row(align=True)
        pick_row.scale_y = 1.25
        if picking:
            pick_row.alert = True
            pick_row.operator(
                "printguard.pick_region",
                text="Stop Picking (Esc / RMB)",
                icon="CANCEL",
                depress=True,
            )
            hint = layout.row()
            hint.label(text="LMB: New | Shift: Add | Alt: Remove", icon="INFO")
            if is_pick_modifier_deferred():
                defer_hint = layout.row()
                defer_hint.label(text="Edits hidden while Shift/Alt held", icon="HIDE_ON")
        else:
            pick_row.operator("printguard.pick_region", icon="EYEDROPPER")
        layout.prop(pg_scene, "smart_click_flood")
        if pg_scene.smart_click_flood:
            flood_row = layout.row(align=True)
            flood_row.prop(pg_scene, "smart_click_limit", expand=True)

        auto_row = layout.row(align=True)
        op_thin = auto_row.operator(
            "printguard.auto_select_fragile",
            text="Auto-Select Fragile",
            icon="RESTRICT_SELECT_OFF",
        )
        op_thin.use_support_risk = False
        op_risk = auto_row.operator(
            "printguard.auto_select_fragile",
            text="Support Risks",
            icon="ERROR",
        )
        op_risk.use_support_risk = True

        row = layout.row()
        row.template_list(
            "PG_UL_regions",
            "",
            pg_obj,
            "regions",
            pg_obj,
            "active_region_index",
            rows=4,
        )

        col = row.column(align=True)
        col.operator("printguard.region_add", icon="ADD", text="")
        col.operator("printguard.region_remove", icon="REMOVE", text="")
        col.separator()
        col.operator("printguard.region_duplicate", icon="DUPLICATE", text="")
        col.operator("printguard.region_move", icon="TRIA_UP", text="").direction = "UP"
        col.operator("printguard.region_move", icon="TRIA_DOWN", text="").direction = "DOWN"


class PG_PT_active_region(Panel):
    """Selection spread, falloff, thickening mode, and live readout for active region."""

    bl_label = "Active Region Controls"
    bl_idname = "PG_PT_active_region"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PrintGuard"

    @classmethod
    def poll(cls, context) -> bool:
        obj = getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH":
            return False
        pg = obj.printguard
        return 0 <= pg.active_region_index < len(pg.regions)

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        pg = obj.printguard
        reg = pg.regions[pg.active_region_index]
        pg_scene = context.scene.printguard

        vis_row = layout.row(align=True)
        vis_row.prop(
            pg_scene,
            "show_highlighting",
            text="Hide Highlighting" if pg_scene.show_highlighting else "Show Highlighting",
            icon="HIDE_OFF" if pg_scene.show_highlighting else "HIDE_ON",
            toggle=True,
        )

        sel_box = layout.box()
        sel_box.label(text="Selection & Feather", icon="BRUSH_DATA")
        sel_box.prop(reg, "spread_mm", slider=True)
        sel_box.prop(reg, "falloff_mm", slider=True)
        row = sel_box.row(align=True)
        row.prop(reg, "crease_stop_enabled")
        if reg.crease_stop_enabled:
            row.prop(reg, "crease_angle_deg", text="Angle")
            sel_box.prop(reg, "crease_width_mm", text="Gradual Cutoff (mm)", slider=True)
        seed_row = sel_box.row(align=True)
        seed_row.operator("printguard.clear_seeds", icon="X")
        seed_row.operator("printguard.invert_selection", icon="ARROW_LEFTRIGHT")
        del_row = sel_box.row(align=True)
        del_row.operator(
            "printguard.delete_highlighted",
            text="Delete Highlighted Area",
            icon="TRASH",
        )

        thick_box = layout.box()
        thick_box.label(text="Geometry-Aware Thickening", icon="MOD_THICKNESS")
        if not pg.has_analysis and reg.thickness_mode != "ADDITIVE":
            thick_box.label(
                text="Run Analyze Fragility (or Apply will auto-analyze)",
                icon="INFO",
            )
        thick_box.prop(reg, "thickness_mode", text="")
        if reg.thickness_mode == "ADDITIVE":
            thick_box.prop(reg, "delta_thickness_mm", slider=True)
        else:
            thick_box.prop(reg, "target_thickness_mm", slider=True)

        thresh_row = thick_box.row(align=True)
        thresh_row.prop(reg, "thicken_threshold_enabled", text="Only Thicken Below")
        thresh_val = thresh_row.row(align=True)
        thresh_val.enabled = bool(reg.thicken_threshold_enabled)
        thresh_val.prop(reg, "thicken_threshold_mm", text="Max (mm)", slider=True)
        pick_thresh_active = is_threshold_pick_mode_active()
        pick_btn = thresh_row.row(align=True)
        pick_btn.alert = pick_thresh_active
        pick_btn.operator(
            "printguard.pick_threshold",
            text="",
            icon="CANCEL" if pick_thresh_active else "EYEDROPPER",
            depress=pick_thresh_active,
        )
        if pick_thresh_active:
            hint_row = thick_box.row()
            hint_row.label(
                text="Click model to fill Max (mm) (Esc/RMB cancel)",
                icon="EYEDROPPER",
            )

        taper_box = thick_box.box()
        taper_box.prop(reg, "caution_taper_enabled", text="Caution Zone Taper")
        if reg.caution_taper_enabled:
            taper_box.prop(reg, "caution_taper_curve", text="Curve")
            taper_box.prop(reg, "caution_taper_span", slider=True)
            d_mm = max(float(pg_scene.danger_mm), 0.0)
            s_mm = max(float(pg_scene.safe_mm), d_mm)
            end_mm = d_mm + float(reg.caution_taper_span) * max(s_mm - d_mm, 0.0)
            taper_box.label(
                text=f"Smooth taper: {d_mm:.2f} -> {end_mm:.2f} mm",
                icon="SMOOTHCURVE",
            )
            if reg.thicken_threshold_enabled and float(reg.thicken_threshold_mm) < end_mm - 1e-3:
                cap_row = taper_box.row()
                cap_row.alert = True
                cap_row.label(
                    text=f"Capped at {reg.thicken_threshold_mm:.2f} mm by Only Thicken Below",
                    icon="ERROR",
                )

        if reg.thickness_mode == "BACKFACE_WEIGHTED":
            thick_box.prop(reg, "direction_bias")
            thick_box.prop(reg, "backface_bias", slider=True)
        elif reg.thickness_mode == "EDGE_PRESERVING":
            thick_box.prop(reg, "edge_preserve_strength", slider=True)

        thick_box.prop(reg, "smooth_iterations", slider=True)

        if pg.thickening_pending:
            pend_row = thick_box.row()
            pend_row.alert = True
            pend_row.label(text="Pending changes — click Apply", icon="INFO")

        act_row = thick_box.row(align=True)
        act_row.scale_y = 1.15
        act_row.operator("printguard.apply_thickening", text="Apply", icon="CHECKMARK")
        act_row.operator("printguard.remove_thickening", text="Remove", icon="TRASH")

        adv_box = layout.box()
        adv_icon = "TRIA_DOWN" if pg_scene.show_advanced_tuning else "TRIA_RIGHT"
        adv_box.prop(
            pg_scene,
            "show_advanced_tuning",
            text="Advanced Heuristic Tuning",
            icon=adv_icon,
            emboss=False,
        )
        if pg_scene.show_advanced_tuning:
            col = adv_box.column(align=True)
            if reg.thickness_mode != "BACKFACE_WEIGHTED":
                col.prop(reg, "backface_bias", slider=True)
            col.prop(reg, "flip_backface_side")
            col.separator()
            col.prop(reg, "sharp_edge_angle_deg", slider=True)
            if reg.thickness_mode != "EDGE_PRESERVING":
                col.prop(reg, "edge_preserve_strength", slider=True)
            col.separator()
            col.prop(reg, "miter_clamp", slider=True)

        readout = layout.box()
        readout.label(
            text=f"Min: {reg.stat_min_before_mm:.2f} -> {reg.stat_min_after_mm:.2f} mm | "
            f"Avg: {reg.stat_avg_before_mm:.2f} -> {reg.stat_avg_after_mm:.2f} mm",
            icon="DRIVER_DISTANCE",
        )
        if reg.stat_flipped_faces > 0:
            warn = readout.row()
            warn.alert = True
            warn.label(
                text=f"Self-Intersection Warning: {reg.stat_flipped_faces} flipped faces!",
                icon="ERROR",
            )


class PG_PT_finalize_export(Panel):
    """Watertight voxel remesh cleanup, manifold audit, and STL/3MF export."""

    bl_label = "Finalize & Export"
    bl_idname = "PG_PT_finalize_export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PrintGuard"

    @classmethod
    def poll(cls, context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        pg_scene = scene.printguard
        obj = context.active_object

        is_busy, status_txt, prog = get_job_registry().get_status_banner()
        if is_busy:
            busy_box = layout.box()
            busy_box.label(text=f"{status_txt} ({int(round(prog * 100.0))}%)", icon="TIME")
            busy_box.label(text="Press Esc in viewport to cancel", icon="CANCEL")
        pg_obj = obj.printguard

        box = layout.box()
        box.prop(pg_scene, "keep_original_backup")
        box.prop(pg_scene, "voxel_remesh_enabled")
        if pg_scene.voxel_remesh_enabled:
            col = box.column(align=True)
            col.prop(pg_scene, "voxel_size_mm")
            col.prop(pg_scene, "remesh_adaptivity", slider=True)
            col.prop(pg_scene, "decimate_ratio", slider=True)
        elif pg_obj.last_flipped_faces > 0 or (pg_obj.audit_done and not pg_obj.audit_watertight):
            warn = box.row()
            warn.alert = True
            warn.label(
                text="Mesh has flipped/open faces — enable Voxel Remesh to repair",
                icon="ERROR",
            )

        audit_box = layout.box()
        audit_box.operator("printguard.manifold_audit", icon="CHECKMARK")
        if pg_obj.audit_done:
            status_icon = "CHECKMARK" if pg_obj.audit_watertight else "ERROR"
            status_txt = "Watertight Solid" if pg_obj.audit_watertight else "Non-Manifold / Open"
            audit_box.label(text=status_txt, icon=status_icon)
            audit_box.label(
                text=f"Non-Manifold: {pg_obj.audit_non_manifold} | "
                f"Open Edges: {pg_obj.audit_boundary} | Loose: {pg_obj.audit_loose}"
            )
            audit_box.label(text=f"Volume: {pg_obj.audit_volume_mm3:.2f} mm^3")

        exp_box = layout.box()
        exp_box.prop(pg_scene, "export_format")
        row = exp_box.row(align=True)
        row.scale_y = 1.2
        row.operator("printguard.finalize_mesh", icon="MOD_REMESH")
        row.operator("printguard.export_print", icon="EXPORT")

        layout.separator()
        layout.operator("printguard.reset_mesh", icon="LOOP_BACK")


class PG_PT_debug_telemetry(Panel):
    """Collapsible Heuristic Debug Printout & Telemetry Tuning Controls."""

    bl_label = "Debug & Heuristic Tuning"
    bl_idname = "PG_PT_debug_telemetry"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PrintGuard"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        pg_scene = context.scene.printguard
        obj = getattr(context, "active_object", None)

        box = layout.box()
        box.prop(pg_scene, "debug_enabled")
        if pg_scene.debug_enabled:
            row = box.row(align=True)
            row.prop(pg_scene, "debug_to_console", text="Console")
            row.prop(pg_scene, "debug_to_text_block", text="PG_DebugLog")

        if obj is not None and obj.type == "MESH":
            pg_obj = obj.printguard
            if pg_obj.last_flipped_faces > 0:
                warn = layout.row()
                warn.alert = True
                warn.label(
                    text=f"Stack Flipped Faces: {pg_obj.last_flipped_faces}",
                    icon="ERROR",
                )
            elif pg_obj.has_analysis and pg_obj.last_min_thickness_mm < pg_scene.danger_mm:
                info = layout.row()
                info.label(
                    text=f"Min Thickness: {pg_obj.last_min_thickness_mm:.2f} mm "
                    f"(< {pg_scene.danger_mm:.2f} mm)",
                    icon="INFO",
                )

        col = layout.column(align=True)
        col.operator("printguard.debug_snapshot", icon="CONSOLE")
        col.operator("printguard.debug_copy", icon="COPYDOWN")
        col.operator("printguard.debug_clear", icon="TRASH")


CLASSES = (
    PG_UL_regions,
    PG_PT_setup_analysis,
    PG_PT_regions,
    PG_PT_active_region,
    PG_PT_finalize_export,
    PG_PT_debug_telemetry,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
