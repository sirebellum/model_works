"""Structured Heuristic Debug Telemetry, Fixed-Width Formatters, and Throttled Output."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]

MAX_LOG_LINES = 2000
DEBUG_TEXT_BLOCK_NAME = "PG_DebugLog"
DEFAULT_THROTTLE_SEC = 0.35

_HEADER_WIDTH = 72


def _safe_float(val: float, default: float = 0.0) -> float:
    """Return ``default`` if ``val`` is NaN or infinite."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _fmt(val: float, spec: str = ".2f", fallback: str = "N/A") -> str:
    """Format float safely without ever emitting NaN or Inf."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(f):
        return fallback
    return format(f, spec)


def _header(title: str) -> str:
    tag = f" [PrintGuard Debug: {title}] "
    side = max(4, (_HEADER_WIDTH - len(tag)) // 2)
    bar = "=" * side + tag + "=" * max(4, _HEADER_WIDTH - side - len(tag))
    return bar


def _footer() -> str:
    return "=" * _HEADER_WIDTH


def truncate_log_lines(
    existing: str,
    addition: str,
    max_lines: int = MAX_LOG_LINES,
) -> str:
    """Combine existing text and addition, keeping at most the last ``max_lines`` lines."""
    limit = max(1, int(max_lines))
    parts: list[str] = []
    if existing:
        parts.extend(existing.splitlines())
    if addition:
        parts.extend(addition.splitlines())
    if len(parts) > limit:
        parts = parts[-limit:]
    return "\n".join(parts) + ("\n" if parts else "")


@dataclass
class ScaleMeshReport:
    """Mesh topology, scale normalization, and cache status telemetry."""

    object_name: str
    vert_count: int
    edge_count: int
    face_count: int
    local_to_mm: float
    bbox_mm: tuple[float, float, float]
    non_uniform_scale: bool
    open_boundary_edges: int
    non_manifold_edges: int
    cache_hit: bool
    cache_build_ms: float


@dataclass
class ThicknessAnalysisReport:
    """Wall-thickness raycasting, distribution percentiles, and fragility buckets."""

    vertex_count: int
    cone_ray_count: int
    cone_half_angle_deg: float
    inward_eps_mm: float
    max_ray_clamp_mm: float
    danger_mm: float
    caution_mm: float
    safe_mm: float
    overhang_deg: float
    exec_time_ms: float
    total_rays: int
    pct_valid_hits: float
    pct_clamped_miss: float
    pct_rejected_grazing: float
    pct_inverted_suspects: float
    p_min: float
    p05: float
    p25: float
    p50: float
    p75: float
    p95: float
    p_max: float
    danger_count: int
    danger_pct: float
    caution_count: int
    caution_pct: float
    safe_count: int
    safe_pct: float
    overhang_count: int
    overhang_pct: float
    support_risk_count: int
    support_risk_pct: float


@dataclass
class SelectionGeodesicReport:
    """Geodesic selection, Smart-Click flood metrics, and crease boundary signals."""

    region_name: str
    seed_count: int
    smart_click_used: bool
    flooded_count: int
    stop_thickness_exceeded: int
    stop_crease_blocked: int
    stop_cap_reached: int
    spread_mm: float
    falloff_mm: float
    crease_stop_enabled: bool
    crease_angle_deg: float
    exec_time_ms: float
    core_verts: int
    falloff_verts: int
    total_affected_verts: int
    mesh_vert_count: int
    affected_pct: float
    max_geodesic_mm: float
    blocked_edges: int
    boundary_dihedral_p50: float
    boundary_dihedral_p75: float
    boundary_dihedral_p90: float
    boundary_dihedral_max: float


@dataclass
class ThickeningModeReport:
    """Per-region thickening heuristic telemetry and integrity checks."""

    region_name: str
    mode: str
    enabled: bool
    exec_time_ms: float
    displaced_verts: int
    disp_min_mm: float
    disp_mean_mm: float
    disp_p95_mm: float
    disp_max_mm: float
    clamp_activations: int
    thick_before_min: float
    thick_before_p10: float
    thick_before_median: float
    thick_after_min: float
    thick_after_p10: float
    thick_after_median: float
    flipped_faces: int
    selection: SelectionGeodesicReport | None = None

    # MIN_FLOOR specific
    min_floor_target_mm: float = 0.0
    min_floor_pct_untouched: float = 0.0
    min_floor_mean_deficit_mm: float = 0.0
    min_floor_max_boost_mm: float = 0.0
    min_floor_remaining_below: int = 0

    # ADDITIVE specific
    additive_requested_delta_mm: float = 0.0
    additive_miter_clamps: int = 0
    additive_mean_normal_shift_mm: float = 0.0

    # BACKFACE_WEIGHTED specific
    backface_bias: float = 0.0
    backface_flipped_override: bool = False
    backface_pct_front: float = 0.0
    backface_pct_back: float = 0.0
    backface_pct_neutral: float = 0.0
    backface_ao_front: float = 0.0
    backface_ao_back: float = 0.0
    backface_disp_front_mm: float = 0.0
    backface_disp_back_mm: float = 0.0
    backface_ratio: float = 0.0

    # EDGE_PRESERVING specific
    edge_sharp_angle_deg: float = 0.0
    edge_sharp_vert_count: int = 0
    edge_sharp_vert_pct: float = 0.0
    edge_flat_disp_mm: float = 0.0
    edge_sharp_disp_mm: float = 0.0
    edge_flat_to_edge_ratio: float = 0.0

    # Smoothing summary
    smooth_iterations: int = 0
    smooth_lambda: float = 0.50
    smooth_mu: float = -0.53
    smooth_band_verts: int = 0
    smooth_ledge_before_mm: float = 0.0
    smooth_ledge_after_mm: float = 0.0
    smooth_vol_retain_pct: float = 100.0


@dataclass
class StackSummaryReport:
    """Multi-region stack compositing and overall smoothing telemetry."""

    enabled_region_count: int
    total_region_count: int
    overlapping_verts: int
    blend_strategy: str
    total_exec_time_ms: float
    total_displaced_verts: int
    total_flipped_faces: int
    smooth_iterations: int
    smooth_lambda: float
    smooth_mu: float
    smooth_band_verts: int
    smooth_ledge_before_mm: float
    smooth_ledge_after_mm: float
    smooth_vol_retain_pct: float
    region_reports: list[ThickeningModeReport] = field(default_factory=list)


@dataclass
class FinalizeExportReport:
    """Remesh, manifold audit, volume delta, and file export telemetry."""

    object_name: str
    pre_vert_count: int
    pre_face_count: int
    post_vert_count: int
    post_face_count: int
    voxel_remesh_enabled: bool
    voxel_size_mm: float
    remesh_time_ms: float
    decimate_ratio: float
    is_watertight: bool
    non_manifold_edges: int
    boundary_edges: int
    degenerate_faces: int
    loose_verts: int
    loose_edges: int
    loose_islands: int
    inverted_normals: bool
    volume_before_mm3: float
    volume_after_mm3: float
    volume_delta_pct: float
    export_format: str = ""
    export_path: str = ""
    file_size_bytes: int = 0


def format_scale_mesh_report(r: ScaleMeshReport) -> str:
    """Format ScaleMeshReport as a crisp fixed-width plain-text block."""
    bx, by, bz = r.bbox_mm
    cache_status = "HIT" if r.cache_hit else "MISS (rebuilt)"
    scale_warn = "NON-UNIFORM (!)" if r.non_uniform_scale else "Uniform OK"
    lines = [
        _header("Scale & Mesh"),
        f"Object    : {r.object_name} | Cache: {cache_status} ({_fmt(r.cache_build_ms, '.2f')} ms)",
        f"Topology  : {r.vert_count:,} verts | {r.edge_count:,} edges | {r.face_count:,} faces",
        f"Scale     : local_to_mm={_fmt(r.local_to_mm, '.4f')} | {scale_warn}",
        f"BBox (mm) : X={_fmt(bx, '.2f')} | Y={_fmt(by, '.2f')} | Z={_fmt(bz, '.2f')}",
        f"Edges     : open_boundary={r.open_boundary_edges:,} | "
        f"non_manifold={r.non_manifold_edges:,}",
        _footer(),
    ]
    return "\n".join(lines)


def format_thickness_report(r: ThicknessAnalysisReport) -> str:
    """Format ThicknessAnalysisReport as a crisp fixed-width plain-text block."""
    lines = [
        _header("Thickness & Support Risk"),
        f"Verts     : {r.vertex_count:,} | Time: {_fmt(r.exec_time_ms, '.2f')} ms",
        f"Params    : cone={r.cone_ray_count} rays @ {_fmt(r.cone_half_angle_deg, '.1f')}° | "
        f"eps={_fmt(r.inward_eps_mm, '.4f')} mm | clamp={_fmt(r.max_ray_clamp_mm, '.2f')} mm",
        f"Profile   : danger < {_fmt(r.danger_mm, '.2f')} | "
        f"caution < {_fmt(r.caution_mm, '.2f')} | "
        f"safe >= {_fmt(r.safe_mm, '.2f')} mm | overhang > {_fmt(r.overhang_deg, '.1f')}°",
        f"Raycast   : {r.total_rays:,} rays | valid={_fmt(r.pct_valid_hits, '.1f')}% | "
        f"clamped={_fmt(r.pct_clamped_miss, '.1f')}% | "
        f"grazing={_fmt(r.pct_rejected_grazing, '.1f')}% | "
        f"inverted={_fmt(r.pct_inverted_suspects, '.1f')}%",
        f"Percentil : min {_fmt(r.p_min)} | p05 {_fmt(r.p05)} | p25 {_fmt(r.p25)} | "
        f"med {_fmt(r.p50)} | p75 {_fmt(r.p75)} | p95 {_fmt(r.p95)} | max {_fmt(r.p_max)} mm",
        f"Buckets   : Danger {r.danger_count:,} ({_fmt(r.danger_pct, '.1f')}%) | "
        f"Caution {r.caution_count:,} ({_fmt(r.caution_pct, '.1f')}%) | "
        f"Safe {r.safe_count:,} ({_fmt(r.safe_pct, '.1f')}%)",
        f"Overhang  : {r.overhang_count:,} ({_fmt(r.overhang_pct, '.1f')}%) | "
        f"Support-Risk (Thin+OH): {r.support_risk_count:,} ({_fmt(r.support_risk_pct, '.1f')}%)",
        _footer(),
    ]
    return "\n".join(lines)


def format_selection_report(r: SelectionGeodesicReport) -> str:
    """Format SelectionGeodesicReport as a crisp fixed-width plain-text block."""
    crease_str = (
        f"ON @ {_fmt(r.crease_angle_deg, '.1f')}°"
        if r.crease_stop_enabled
        else f"OFF ({_fmt(r.crease_angle_deg, '.1f')}°)"
    )
    lines = [
        _header("Selection & Geodesic"),
        f'Region    : "{r.region_name}" | Seeds: {r.seed_count:,} | '
        f"Time: {_fmt(r.exec_time_ms, '.2f')} ms",
    ]
    if r.smart_click_used:
        lines.append(
            f"SmartClick: flooded={r.flooded_count:,} | "
            f"stops(thick={r.stop_thickness_exceeded:,}, "
            f"crease={r.stop_crease_blocked:,}, cap={r.stop_cap_reached:,})"
        )
    lines.extend(
        [
            f"Geodesic  : spread={_fmt(r.spread_mm)} mm | falloff={_fmt(r.falloff_mm)} mm | "
            f"max_d={_fmt(r.max_geodesic_mm)} mm",
            f"Selection : {r.total_affected_verts:,} verts (core: {r.core_verts:,} | "
            f"falloff: {r.falloff_verts:,} | {_fmt(r.affected_pct, '.1f')}% of mesh)",
            f"Crease    : {crease_str} | blocked edges: {r.blocked_edges:,} | "
            f"boundary dih p50/p75/p90/max: "
            f"{_fmt(r.boundary_dihedral_p50, '.1f')}° / "
            f"{_fmt(r.boundary_dihedral_p75, '.1f')}° / "
            f"{_fmt(r.boundary_dihedral_p90, '.1f')}° / "
            f"{_fmt(r.boundary_dihedral_max, '.1f')}°",
            _footer(),
        ]
    )
    return "\n".join(lines)


def format_thickening_report(r: ThickeningModeReport) -> str:
    """Format ThickeningModeReport matching the fixed-width heuristic tuning layout."""
    status = "" if r.enabled else " [DISABLED]"
    lines = [
        _header("Thickening"),
        f'Region: "{r.region_name}"{status} | Mode: {r.mode} | '
        f"Time: {_fmt(r.exec_time_ms, '.2f')} ms",
    ]

    sel = r.selection
    if sel is not None:
        if sel.smart_click_used:
            lines.append(
                f"SmartClick: flooded={sel.flooded_count:,} | "
                f"stops(thick={sel.stop_thickness_exceeded:,}, "
                f"crease={sel.stop_crease_blocked:,}, cap={sel.stop_cap_reached:,})"
            )
        lines.append(
            f"Selection : {sel.total_affected_verts:,} verts "
            f"(core: {sel.core_verts:,} | falloff: {sel.falloff_verts:,} | "
            f"{_fmt(sel.affected_pct, '.1f')}% of mesh | max_d: {_fmt(sel.max_geodesic_mm)} mm)"
        )
        crease_str = (
            f"ON @ {_fmt(sel.crease_angle_deg, '.1f')}°"
            if sel.crease_stop_enabled
            else f"OFF ({_fmt(sel.crease_angle_deg, '.1f')}°)"
        )
        lines.append(
            f"Crease    : {crease_str} | blocked edges: {sel.blocked_edges:,} | "
            f"boundary dihedral p50/p90: "
            f"{_fmt(sel.boundary_dihedral_p50, '.1f')}° / "
            f"{_fmt(sel.boundary_dihedral_p90, '.1f')}°"
        )

    if r.mode == "MIN_FLOOR":
        lines.append(
            f"FloorHeur : target={_fmt(r.min_floor_target_mm)} mm | "
            f"untouched={_fmt(r.min_floor_pct_untouched, '.1f')}% | "
            f"mean_def={_fmt(r.min_floor_mean_deficit_mm)} mm | "
            f"max_boost={_fmt(r.min_floor_max_boost_mm)} mm | "
            f"below={r.min_floor_remaining_below:,}"
        )
    elif r.mode == "ADDITIVE":
        lines.append(
            f"AddHeur   : requested={_fmt(r.additive_requested_delta_mm)} mm | "
            f"mean_shift={_fmt(r.additive_mean_normal_shift_mm)} mm | "
            f"miter_clamps={r.additive_miter_clamps:,}"
        )
    elif r.mode == "BACKFACE_WEIGHTED":
        flip_tag = " [FLIPPED]" if r.backface_flipped_override else ""
        lines.append(
            f"ClothHeur : bias={_fmt(r.backface_bias)}{flip_tag} | "
            f"split(F/B/N)={_fmt(r.backface_pct_front, '.0f')}/"
            f"{_fmt(r.backface_pct_back, '.0f')}/"
            f"{_fmt(r.backface_pct_neutral, '.0f')}% | "
            f"AO(F/B)={_fmt(r.backface_ao_front)}/{_fmt(r.backface_ao_back)} | "
            f"disp(F/B)={_fmt(r.backface_disp_front_mm)}/{_fmt(r.backface_disp_back_mm)} mm | "
            f"B/F={_fmt(r.backface_ratio)}x"
        )
    elif r.mode == "EDGE_PRESERVING":
        lines.append(
            f"Edge Heur : sharp verts: {r.edge_sharp_vert_count:,} "
            f"({_fmt(r.edge_sharp_vert_pct, '.1f')}% @ >={_fmt(r.edge_sharp_angle_deg, '.0f')}°) | "
            f"flat disp: {_fmt(r.edge_flat_disp_mm)} mm | "
            f"edge disp: {_fmt(r.edge_sharp_disp_mm)} mm | "
            f"ratio: {_fmt(r.edge_flat_to_edge_ratio)}x"
        )

    lines.append(
        f"Displace  : min {_fmt(r.disp_min_mm)} | mean {_fmt(r.disp_mean_mm)} | "
        f"p95 {_fmt(r.disp_p95_mm)} | max {_fmt(r.disp_max_mm)} mm | "
        f"clamps: {r.clamp_activations:,} ({r.displaced_verts:,}v)"
    )
    lines.append(
        f"Thickness : min {_fmt(r.thick_before_min)} -> {_fmt(r.thick_after_min)} mm | "
        f"p10 {_fmt(r.thick_before_p10)} -> {_fmt(r.thick_after_p10)} mm | "
        f"median {_fmt(r.thick_before_median)} -> {_fmt(r.thick_after_median)} mm"
    )
    lines.append(
        f"Smoothing : Taubin ({r.smooth_iterations} iters, λ={_fmt(r.smooth_lambda)}, "
        f"μ={_fmt(r.smooth_mu)}) | band={r.smooth_band_verts:,}v | "
        f"ledge jump: {_fmt(r.smooth_ledge_before_mm)} -> {_fmt(r.smooth_ledge_after_mm)} mm | "
        f"vol retain: {_fmt(r.smooth_vol_retain_pct, '.1f')}%"
    )
    integrity = "OK" if r.flipped_faces == 0 else "SELF-INTERSECTION WARNING (!)"
    lines.append(f"Integrity : flipped faces: {r.flipped_faces:,} ({integrity})")
    lines.append(_footer())
    return "\n".join(lines)


def format_stack_summary_report(r: StackSummaryReport, include_regions: bool = True) -> str:
    """Format StackSummaryReport and optionally each region's ThickeningModeReport."""
    blocks: list[str] = []
    if include_regions:
        for reg_rep in r.region_reports:
            if reg_rep.enabled:
                blocks.append(format_thickening_report(reg_rep))

    integrity = "OK" if r.total_flipped_faces == 0 else "SELF-INTERSECTION WARNING (!)"
    lines = [
        _header("Region Stack Summary"),
        f"Regions   : {r.enabled_region_count}/{r.total_region_count} enabled | "
        f"Overlapping verts (2+ regions): {r.overlapping_verts:,}",
        f"Composite : {r.blend_strategy} | Total Time: {_fmt(r.total_exec_time_ms, '.2f')} ms | "
        f"Displaced: {r.total_displaced_verts:,}v",
        f"Smoothing : Taubin ({r.smooth_iterations} iters, λ={_fmt(r.smooth_lambda)}, "
        f"μ={_fmt(r.smooth_mu)}) | band={r.smooth_band_verts:,}v | "
        f"ledge: {_fmt(r.smooth_ledge_before_mm)} -> {_fmt(r.smooth_ledge_after_mm)} mm | "
        f"vol retain: {_fmt(r.smooth_vol_retain_pct, '.1f')}%",
        f"Integrity : flipped faces: {r.total_flipped_faces:,} ({integrity})",
        _footer(),
    ]
    blocks.append("\n".join(lines))
    return "\n".join(blocks)


def format_finalize_report(r: FinalizeExportReport) -> str:
    """Format FinalizeExportReport as a crisp fixed-width plain-text block."""
    wt = "WATERTIGHT" if r.is_watertight else "NON-MANIFOLD / OPEN (!)"
    remesh_str = (
        f"ON (voxel={_fmt(r.voxel_size_mm, '.3f')} mm, {_fmt(r.remesh_time_ms, '.1f')} ms)"
        if r.voxel_remesh_enabled
        else "OFF"
    )
    lines = [
        _header("Finalize & Export"),
        f"Object    : {r.object_name} | Status: {wt}",
        f"MeshDelta : {r.pre_vert_count:,}v / {r.pre_face_count:,}f -> "
        f"{r.post_vert_count:,}v / {r.post_face_count:,}f",
        f"Remesh    : {remesh_str} | decimate={_fmt(r.decimate_ratio, '.2f')}",
        f"Audit     : non_manifold={r.non_manifold_edges:,} | boundary={r.boundary_edges:,} | "
        f"degen={r.degenerate_faces:,} | loose_v={r.loose_verts:,} | "
        f"loose_e={r.loose_edges:,} | islands={r.loose_islands:,} | "
        f"inv_norm={r.inverted_normals}",
        f"Volume    : {_fmt(r.volume_before_mm3, '.2f')} -> {_fmt(r.volume_after_mm3, '.2f')} mm^3 "
        f"({_fmt(r.volume_delta_pct, '+.2f')}%)",
    ]
    if r.export_path:
        size_kb = r.file_size_bytes / 1024.0
        lines.append(f"Export    : {r.export_format} | {r.export_path} ({_fmt(size_kb, '.1f')} KB)")
    lines.append(_footer())
    return "\n".join(lines)


def format_full_snapshot(
    scale: ScaleMeshReport | None = None,
    thickness: ThicknessAnalysisReport | None = None,
    stack: StackSummaryReport | None = None,
    finalize: FinalizeExportReport | None = None,
) -> str:
    """Format a consolidated multi-section diagnostic snapshot."""
    sections: list[str] = []
    if scale is not None:
        sections.append(format_scale_mesh_report(scale))
    if thickness is not None:
        sections.append(format_thickness_report(thickness))
    if stack is not None:
        sections.append(format_stack_summary_report(stack, include_regions=True))
    if finalize is not None:
        sections.append(format_finalize_report(finalize))
    if not sections:
        return (
            _header("Diagnostic Snapshot")
            + "\nNo PrintGuard analysis or region evaluation recorded yet.\n"
            + _footer()
        )
    return "\n".join(sections)


def append_to_blender_text_block(
    text: str,
    block_name: str = DEBUG_TEXT_BLOCK_NAME,
    max_lines: int = MAX_LOG_LINES,
) -> bool:
    """Append ``text`` to an internal Blender Text datablock capped at ``max_lines``."""
    if bpy is None or not text:
        return False
    texts = getattr(bpy.data, "texts", None)
    if texts is None:
        return False
    tb = texts.get(block_name)
    if tb is None:
        tb = texts.new(block_name)
    existing = tb.as_string()
    tb.from_string(truncate_log_lines(existing, text, max_lines=max_lines))
    return True


def clear_blender_text_block(block_name: str = DEBUG_TEXT_BLOCK_NAME) -> bool:
    """Clear the internal Blender debug Text datablock if it exists."""
    if bpy is None:
        return False
    texts = getattr(bpy.data, "texts", None)
    if texts is None:
        return False
    tb = texts.get(block_name)
    if tb is None:
        return False
    tb.clear()
    return True


@dataclass
class ObjectDiagnosticsStore:
    """Per-object latest structured diagnostic reports."""

    scale: ScaleMeshReport | None = None
    thickness: ThicknessAnalysisReport | None = None
    stack: StackSummaryReport | None = None
    finalize: FinalizeExportReport | None = None
    smart_click_by_region: dict[str, dict[str, int]] = field(default_factory=dict)


class DiagnosticsManager:
    """Centralized, zero-overhead-when-disabled telemetry store and throttled emitter."""

    def __init__(self) -> None:
        self._stores: dict[Any, ObjectDiagnosticsStore] = {}
        self._last_emit_ts: dict[str, float] = {}
        self._pending_trailing: dict[str, tuple[str, bool, bool]] = {}
        self._timer_registered: bool = False
        self._timer_cb: Any = None

    def clear(self) -> None:
        """Clear all stored diagnostic state and cancel any pending flush timer."""
        if self._timer_cb is not None and bpy is not None:
            timers = getattr(bpy.app, "timers", None)
            if timers is not None:
                try:
                    if timers.is_registered(self._timer_cb):
                        timers.unregister(self._timer_cb)
                except ValueError:
                    pass
        self._timer_registered = False
        self._timer_cb = None
        self._stores.clear()
        self._last_emit_ts.clear()
        self._pending_trailing.clear()

    def prune_dead_stores(self) -> None:
        """Remove diagnostic stores for Mesh datablock pointers no longer in ``bpy.data.meshes``."""
        if bpy is None or not self._stores:
            return
        meshes = getattr(bpy.data, "meshes", None)
        if meshes is None:
            return
        live_ptrs = {m.as_pointer() for m in meshes}
        dead = [k for k in self._stores if isinstance(k, int) and k not in live_ptrs]
        for k in dead:
            self._stores.pop(k, None)

    def get_store(self, obj_key: Any) -> ObjectDiagnosticsStore:
        """Return or create the diagnostic store for ``obj_key``."""
        store = self._stores.get(obj_key)
        if store is None:
            if len(self._stores) > 8:
                self.prune_dead_stores()
            store = ObjectDiagnosticsStore()
            self._stores[obj_key] = store
        return store

    def record_scale(self, obj_key: Any, report: ScaleMeshReport) -> None:
        self.get_store(obj_key).scale = report

    def record_thickness(self, obj_key: Any, report: ThicknessAnalysisReport) -> None:
        self.get_store(obj_key).thickness = report

    def record_smart_click(self, obj_key: Any, region_name: str, stats: dict[str, int]) -> None:
        self.get_store(obj_key).smart_click_by_region[region_name] = dict(stats)

    def record_stack(self, obj_key: Any, report: StackSummaryReport) -> None:
        self.get_store(obj_key).stack = report

    def record_finalize(self, obj_key: Any, report: FinalizeExportReport) -> None:
        self.get_store(obj_key).finalize = report

    def build_snapshot(self, obj_key: Any) -> str:
        """Render the full diagnostic snapshot for ``obj_key``."""
        store = self._stores.get(obj_key)
        if store is None:
            return format_full_snapshot()
        return format_full_snapshot(
            scale=store.scale,
            thickness=store.thickness,
            stack=store.stack,
            finalize=store.finalize,
        )

    def get_formatted_report(
        self,
        obj_key: Any,
        section: str = "full",
        region_index: int | None = None,
    ) -> str:
        """Return formatted plain-text heuristic report without clipboard access.

        Supported sections: ``scale``, ``thickness``, ``selection``, ``stack``,
        ``finalize``, ``full``.
        """
        key = str(section).lower().strip()
        if key == "full":
            return self.build_snapshot(obj_key)

        store = self._stores.get(obj_key)
        if store is None:
            return format_full_snapshot()

        if key == "scale":
            return format_scale_mesh_report(store.scale) if store.scale is not None else ""
        if key == "thickness":
            return format_thickness_report(store.thickness) if store.thickness is not None else ""
        if key == "finalize":
            return format_finalize_report(store.finalize) if store.finalize is not None else ""
        if key == "stack":
            return (
                format_stack_summary_report(store.stack, include_regions=True)
                if store.stack is not None
                else ""
            )
        if key == "selection":
            if store.stack is None or not store.stack.region_reports:
                return ""
            reports = store.stack.region_reports
            if region_index is not None and 0 <= region_index < len(reports):
                sel = reports[region_index].selection
                return format_selection_report(sel) if sel is not None else ""
            sel_blocks = [
                format_selection_report(r.selection)
                for r in reports
                if r.enabled and r.selection is not None
            ]
            if not sel_blocks:
                sel_blocks = [
                    format_selection_report(r.selection) for r in reports if r.selection is not None
                ]
            return "\n".join(sel_blocks)
        raise ValueError(f"Unsupported diagnostic report section: {section!r}")

    def _schedule_trailing_flush(self, delay_sec: float) -> None:
        if bpy is None or bpy.app.background or self._timer_registered:
            return
        timers = getattr(bpy.app, "timers", None)
        if timers is None:
            return

        def _flush_cb() -> float | None:
            self._timer_registered = False
            self._timer_cb = None
            now = time.monotonic()
            pending = dict(self._pending_trailing)
            self._pending_trailing.clear()
            for cat, (txt, to_stdout, to_text_block) in pending.items():
                self._last_emit_ts[cat] = now
                self._write_channels(txt, to_stdout=to_stdout, to_text_block=to_text_block)
            return None

        self._timer_registered = True
        self._timer_cb = _flush_cb
        timers.register(_flush_cb, first_interval=max(delay_sec, 0.05))

    def _write_channels(
        self,
        text: str,
        *,
        to_stdout: bool,
        to_text_block: bool,
    ) -> None:
        if to_stdout and text:
            print(text, flush=True)
        if to_text_block and text:
            append_to_blender_text_block(text)

    def emit(
        self,
        text: str,
        *,
        category: str = "general",
        force: bool = False,
        to_stdout: bool = True,
        to_text_block: bool = True,
        throttle_sec: float = DEFAULT_THROTTLE_SEC,
        now: float | None = None,
    ) -> bool:
        """Emit ``text`` to enabled channels with slider anti-spam throttling."""
        if not text:
            return False
        cur_t = time.monotonic() if now is None else float(now)
        last_t = self._last_emit_ts.get(category, -1e9)

        if not force and (cur_t - last_t) < throttle_sec:
            self._pending_trailing[category] = (text, to_stdout, to_text_block)
            self._schedule_trailing_flush(throttle_sec)
            return False

        self._pending_trailing.pop(category, None)
        self._last_emit_ts[category] = cur_t
        self._write_channels(text, to_stdout=to_stdout, to_text_block=to_text_block)
        return True


_DIAGNOSTICS_MANAGER = DiagnosticsManager()


def get_diagnostics_manager() -> DiagnosticsManager:
    """Return the global DiagnosticsManager singleton."""
    return _DIAGNOSTICS_MANAGER


def get_object_debug_report(
    obj,
    section: str = "full",
    region_index: int | None = None,
) -> str:
    """Return the formatted diagnostic report string for Blender object ``obj``."""
    if obj is None or getattr(obj, "data", None) is None:
        return ""
    return _DIAGNOSTICS_MANAGER.get_formatted_report(
        obj.data.as_pointer(),
        section=section,
        region_index=region_index,
    )
