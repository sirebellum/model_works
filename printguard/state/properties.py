"""Blender PropertyGroups and re-exported Region Layer Stack synchronization helpers."""

from __future__ import annotations

import bpy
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

from ..core.deform import DEFAULT_MITER_CLAMP, DEFAULT_SHARP_EDGE_ANGLE_DEG
from ..core.geodesic import CREASE_BEVEL_WINDOW_MM
from .stack_sync import (
    ASYNC_STACK_VERT_THRESHOLD,
    EXTERNAL_REANALYZE_DEBOUNCE_SEC,
    _active_region_has_seeds,
    _build_selection_preview_stack_report,
    _commit_stack_outputs,
    _compute_deformed_display_metrics,
    _compute_selection_only_stats,
    _context_mesh_object,
    _mark_self_geometry_update,
    _on_active_region_changed,
    _on_caution_taper_enabled_changed,
    _on_depsgraph_update_post,
    _on_ghost_toggle,
    _on_heatmap_mode_changed,
    _on_load_pre,
    _on_preset_changed,
    _on_region_param_update,
    _on_show_highlighting_changed,
    _on_taper_or_threshold_preview_changed,
    _on_thicken_threshold_enabled_changed,
    _on_thicken_threshold_mm_changed,
    _on_thickening_param_changed,
    _on_threshold_changed,
    _refresh_active_region_mask_preview,
    _refresh_thresholds_and_heatmap,
    _resolve_region_params_seeds,
    _set_printguard_shape_key_muted,
    _snapshot_region_params,
    _sync_object_analysis_stats,
    apply_active_thickening_to_object,
    apply_region_stack_to_object,
    cancel_pending_stack_request,
    clear_deferred_edits_flag,
    clear_selection_highlight_on_object,
    configure_new_region_silent,
    ensure_printguard_shape_keys,
    get_region_seeds,
    get_region_selection_history,
    handle_external_object_update,
    has_deferred_edits,
    is_edits_deferred,
    is_pick_mode_active,
    is_pick_modifier_deferred,
    is_threshold_pick_mode_active,
    is_threshold_pick_stop_requested,
    pause_model_edits_for_picking,
    remove_all_thickening_from_object,
    request_stop_threshold_pick_mode,
    reset_all_sync_state,
    resume_model_edits_after_picking,
    set_active_region_index_silent,
    set_pick_mode_active,
    set_pick_modifier_deferred,
    set_region_seeds,
    set_region_selection_history,
    set_region_threshold_from_sample,
    set_threshold_pick_mode_active,
    suppress_stack_updates,
    update_selection_preview_on_object,
)


class PrintGuardRegion(PropertyGroup):
    """One non-destructive reinforcement layer in the object's Region Stack."""

    name: StringProperty(name="Name", default="Region")
    enabled: BoolProperty(
        name="Enabled",
        default=False,
        description="Whether thickening is currently applied for this region",
        update=_on_thickening_param_changed,
    )
    seed_vertices_json: StringProperty(
        name="Seed Vertices",
        default="[]",
        description="JSON-encoded list of seed vertex indices",
    )
    selection_history_json: StringProperty(
        name="Selection History",
        default="[]",
        description=(
            "JSON-encoded ordered pick history for retroactive Selection & Feather updates"
        ),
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
        description="Outer surface-crawling reach in millimeters (controls largest affected area)",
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
        description=(
            "Inward feather gradient width (mm) from outer edge toward center "
            "(does not expand beyond Spread)"
        ),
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
    crease_width_mm: FloatProperty(
        name="Gradual Cutoff (mm)",
        default=CREASE_BEVEL_WINDOW_MM,
        min=0.0,
        max=10.0,
        soft_max=2.0,
        step=5,
        precision=2,
        description=(
            "Maximum bend width (mm) still cut off as a crease. "
            "0 = sharp edges only (keeps all rounded shapes); "
            "higher values cut off more gradual curves"
        ),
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
        update=_on_thickening_param_changed,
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
        update=_on_thickening_param_changed,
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
        update=_on_thickening_param_changed,
    )
    smooth_iterations: IntProperty(
        name="Transition Smooth",
        default=2,
        min=0,
        max=20,
        description="Volume-preserving Taubin smoothing iterations on the falloff boundary",
        update=_on_thickening_param_changed,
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
        update=_on_thickening_param_changed,
    )
    backface_bias: FloatProperty(
        name="Backface Bias",
        default=0.85,
        min=0.0,
        max=1.0,
        precision=2,
        description="How strongly Cloth/Backface mode favors the back side over the front",
        update=_on_thickening_param_changed,
    )
    edge_preserve_strength: FloatProperty(
        name="Edge Attenuation",
        default=0.85,
        min=0.0,
        max=1.0,
        precision=2,
        description="How strongly Blade mode attenuates sharp dihedral edges",
        update=_on_thickening_param_changed,
    )
    flip_backface_side: BoolProperty(
        name="Flip Backface Side",
        default=False,
        description="Invert front/back classification in Cloth / Backface mode",
        update=_on_thickening_param_changed,
    )
    sharp_edge_angle_deg: FloatProperty(
        name="Sharp Edge Angle",
        default=DEFAULT_SHARP_EDGE_ANGLE_DEG,
        min=10.0,
        max=170.0,
        precision=1,
        description="Dihedral angle threshold (degrees) identifying sharp blade edges",
        update=_on_thickening_param_changed,
    )
    miter_clamp: FloatProperty(
        name="Miter Spike Clamp",
        default=DEFAULT_MITER_CLAMP,
        min=0.5,
        max=4.0,
        precision=2,
        description="Limits sharp-corner extrusion spikes and maximum displacement multiplier",
        update=_on_thickening_param_changed,
    )
    thicken_threshold_enabled: BoolProperty(
        name="Only Thicken Below",
        default=False,
        description=(
            "Only thicken vertices thinner than Max Thickness (mm) "
            "— e.g. thicken a bowstring without thickening the bow"
        ),
        update=_on_thicken_threshold_enabled_changed,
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
        update=_on_thicken_threshold_mm_changed,
    )
    caution_taper_enabled: BoolProperty(
        name="Caution Zone Taper",
        default=False,
        description=(
            "Smoothly taper thickening from full strength below Danger down to zero "
            "across the Caution zone (Danger to Safe)"
        ),
        update=_on_caution_taper_enabled_changed,
    )
    caution_taper_curve: EnumProperty(
        name="Taper Curve",
        items=[
            ("SMOOTHSTEP", "Smooth (S-Curve)", "C1 smoothstep transition across the Caution zone"),
            ("LINEAR", "Linear", "Linear ramp across the Caution zone"),
            (
                "EASE_OUT",
                "Ease Out (Gentle)",
                "Holds stronger reinforcement deeper into Caution before tapering off near Safe",
            ),
            (
                "EASE_IN",
                "Ease In (Sharp)",
                "Drops quickly past Danger and feathers gently into Safe",
            ),
        ],
        default="SMOOTHSTEP",
        update=_on_taper_or_threshold_preview_changed,
    )
    caution_taper_span: FloatProperty(
        name="Caution Span",
        default=1.0,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        precision=2,
        description=(
            "Fraction of the Caution band (Danger to Safe) over which thickening tapers to zero"
        ),
        update=_on_taper_or_threshold_preview_changed,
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
    thickening_pending: BoolProperty(default=False)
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
        description=(
            "Automatically flood-select connected thin vertices up to the selected Flood Limit"
        ),
    )
    smart_click_limit: EnumProperty(
        name="Flood Limit",
        items=[
            (
                "DANGER",
                "Below Danger",
                "Flood connected vertices strictly below the Danger threshold",
            ),
            (
                "SAFE",
                "Up to Safe",
                "Flood connected vertices below the Safe threshold (Danger + Caution taper zone)",
            ),
        ],
        default="DANGER",
    )

    keep_original_backup: BoolProperty(
        name="Keep Original Backup",
        default=True,
        description="Duplicate mesh before baking shape keys and remeshing",
    )
    voxel_remesh_enabled: BoolProperty(
        name="Watertight Voxel Remesh",
        default=False,
        description=(
            "Optional OpenVDB voxel remesh to fuse self-intersections or repair "
            "non-manifold meshes (leave off to preserve 100% original mesh detail)"
        ),
    )
    voxel_size_mm: FloatProperty(
        name="Voxel Size (mm)",
        default=0.025,
        min=0.005,
        soft_min=0.01,
        max=2.0,
        step=0.5,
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
    load_handlers = bpy.app.handlers.load_pre
    if _on_load_pre not in load_handlers:
        load_handlers.append(_on_load_pre)


def unregister() -> None:
    reset_all_sync_state(clear_caches=False)
    handlers = bpy.app.handlers.depsgraph_update_post
    while _on_depsgraph_update_post in handlers:
        handlers.remove(_on_depsgraph_update_post)
    load_handlers = bpy.app.handlers.load_pre
    while _on_load_pre in load_handlers:
        load_handlers.remove(_on_load_pre)
    if hasattr(bpy.types.Scene, "printguard"):
        del bpy.types.Scene.printguard
    if hasattr(bpy.types.Object, "printguard"):
        del bpy.types.Object.printguard
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


__all__ = [
    "ASYNC_STACK_VERT_THRESHOLD",
    "CLASSES",
    "EXTERNAL_REANALYZE_DEBOUNCE_SEC",
    "PrintGuardObjectSettings",
    "PrintGuardRegion",
    "PrintGuardSceneSettings",
    "_active_region_has_seeds",
    "_build_selection_preview_stack_report",
    "_commit_stack_outputs",
    "_compute_deformed_display_metrics",
    "_compute_selection_only_stats",
    "_context_mesh_object",
    "_mark_self_geometry_update",
    "_on_depsgraph_update_post",
    "_on_load_pre",
    "_refresh_active_region_mask_preview",
    "_refresh_thresholds_and_heatmap",
    "_resolve_region_params_seeds",
    "_set_printguard_shape_key_muted",
    "_snapshot_region_params",
    "_sync_object_analysis_stats",
    "apply_active_thickening_to_object",
    "apply_region_stack_to_object",
    "cancel_pending_stack_request",
    "clear_deferred_edits_flag",
    "clear_selection_highlight_on_object",
    "configure_new_region_silent",
    "ensure_printguard_shape_keys",
    "get_region_seeds",
    "get_region_selection_history",
    "handle_external_object_update",
    "has_deferred_edits",
    "is_edits_deferred",
    "is_pick_mode_active",
    "is_pick_modifier_deferred",
    "is_threshold_pick_mode_active",
    "is_threshold_pick_stop_requested",
    "pause_model_edits_for_picking",
    "register",
    "remove_all_thickening_from_object",
    "request_stop_threshold_pick_mode",
    "reset_all_sync_state",
    "resume_model_edits_after_picking",
    "set_active_region_index_silent",
    "set_pick_mode_active",
    "set_pick_modifier_deferred",
    "set_region_seeds",
    "set_region_selection_history",
    "set_region_threshold_from_sample",
    "set_threshold_pick_mode_active",
    "suppress_stack_updates",
    "unregister",
    "update_selection_preview_on_object",
]
