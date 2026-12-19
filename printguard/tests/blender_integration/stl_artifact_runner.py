"""Real-STL Artifact Test Harness & Per-Tool Visual/File Generator for PrintGuard."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import deque
from dataclasses import asdict
from typing import Any

import bpy
import numpy as np

from ...core.diagnostics import (
    format_scale_mesh_report,
    format_selection_report,
    format_thickening_report,
    format_thickness_report,
    get_diagnostics_manager,
)
from ...core.finalize import _bake_printguard_shape_keys, export_for_print
from ...core.mesh_cache import build_scale_mesh_report, get_mesh_cache
from ...core.picking import pick_seed_from_ray, raycast_local_vertex
from ...core.units import get_object_height_mm
from ...state.properties import apply_region_stack_to_object
from .render_artifacts import (
    compute_region_closeup_frame,
    render_object_view,
    write_delta_heatmap_attribute,
)
from .test_end_to_end import build_synthetic_miniature

_FRONT_34_DIR = (0.62, 0.72, 0.31)
_BACK_34_DIR = (-0.62, -0.72, 0.31)

_PRESET_ALIASES = {
    "RESIN": "RESIN_SLA",
    "RESIN_SLA": "RESIN_SLA",
    "FDM_04": "FDM_04",
    "FDM_02": "FDM_02",
}


def _op_override(obj):
    return bpy.context.temp_override(
        object=obj,
        active_object=obj,
        selected_objects=[obj],
        selected_editable_objects=[obj],
    )


def _normalize_preset(preset: str) -> str:
    key = str(preset).upper().strip()
    return _PRESET_ALIASES.get(key, "RESIN_SLA")


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _find_connected_components(graph) -> tuple[np.ndarray, int]:
    """Label connected components on ``MeshGraph`` using BFS."""
    n_verts = int(graph.verts.shape[0])
    comp = np.full(n_verts, -1, dtype=np.int32)
    indptr = graph.indptr
    indices = graph.indices
    cid = 0
    for start in range(n_verts):
        if comp[start] >= 0:
            continue
        comp[start] = cid
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for ei in range(int(indptr[u]), int(indptr[u + 1])):
                v = int(indices[ei])
                if comp[v] < 0:
                    comp[v] = cid
                    q.append(v)
        cid += 1
    return comp, cid


def _build_inward_ray_for_vertex(
    entry,
    vert_idx: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Build a local-space ray ``(origin, dir)`` guaranteed to hit near ``vert_idx``."""
    v_pos = entry.graph.verts[vert_idx].astype(np.float64)
    v_norm = entry.graph.normals[vert_idx].astype(np.float64)
    n_len = float(np.linalg.norm(v_norm))
    if n_len <= 1e-8:
        v_norm = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        v_norm = v_norm / n_len

    safe_scale = max(float(entry.graph.local_to_mm), 1e-6)
    for eps_mm in (0.6, 0.25, 0.08, 0.02):
        eps_local = eps_mm / safe_scale
        origin = v_pos + v_norm * eps_local
        direction = -v_norm
        hit = raycast_local_vertex(entry, origin, direction)
        if hit is not None:
            return (
                (float(origin[0]), float(origin[1]), float(origin[2])),
                (float(direction[0]), float(direction[1]), float(direction[2])),
            )

    eps_local = 0.05 / safe_scale
    origin = v_pos + v_norm * eps_local
    direction = -v_norm
    return (
        (float(origin[0]), float(origin[1]), float(origin[2])),
        (float(direction[0]), float(direction[1]), float(direction[2])),
    )


def load_stl_sidecar(stl_path: str) -> dict[str, Any]:
    """Load optional ``<model>.stl.json`` sidecar overrides if present."""
    sidecar_path = f"{stl_path}.json"
    if not os.path.isfile(sidecar_path):
        return {}
    with open(sidecar_path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def select_auto_targets(
    entry,
    pg_scene,
    sidecar: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Deterministically pick primary, cloth, and sharp-edge target rays for any STL."""
    thickness = entry.thickness_mm
    risk = entry.support_risk
    ao = entry.ao_openness
    dih = entry.graph.vertex_max_dihedral_deg
    n_verts = int(entry.graph.verts.shape[0])
    assert thickness is not None and risk is not None

    comp_ids, n_comp = _find_connected_components(entry.graph)

    # 1. Primary thin / highest support-risk vertex
    thin_mask = thickness < float(pg_scene.caution_mm)
    if not np.any(thin_mask):
        thin_mask = thickness < (float(np.min(thickness)) + 0.25)

    # Prefer vertices that are thin & high support risk, breaking ties by smallest thickness
    score_primary = np.where(thin_mask, risk * 2.0 + (float(pg_scene.safe_mm) - thickness), -1e6)
    primary_v = int(np.argmax(score_primary))
    primary_comp = int(comp_ids[primary_v]) if n_verts > 0 else 0

    # 2. Cloth / Backface target: prefer a distinct thin component with AO occlusion contrast
    cloth_v = primary_v
    if ao is not None and n_verts > 0:
        other_thin = thin_mask & (comp_ids != primary_comp) if n_comp > 1 else thin_mask
        if not np.any(other_thin):
            other_thin = thin_mask
        # Pick vertex on a thin region with intermediate-to-low AO (or distinct component centroid)
        cand_comps = np.unique(comp_ids[other_thin])
        best_score = -1e9
        for cid in cand_comps:
            cmask = other_thin & (comp_ids == cid)
            if np.sum(cmask) < 4:
                continue
            ao_spread = float(np.std(ao[cmask]))
            mean_thin = float(np.mean(thickness[cmask]))
            sc = ao_spread * 3.0 + max(0.0, float(pg_scene.safe_mm) - mean_thin)
            if sc > best_score:
                best_score = sc
                c_idx = np.flatnonzero(cmask)
                # Pick vertex closest to median thickness in that component
                cloth_v = int(c_idx[int(np.argmin(np.abs(ao[c_idx] - 0.5)))])

    # 3. Sharp-edge thin target: thin component containing sharp dihedral edges (>= 35 deg)
    edge_v = primary_v
    if n_verts > 0:
        sharp_thin = thin_mask & (dih >= 35.0)
        if np.any(sharp_thin):
            sharp_comps = np.unique(comp_ids[sharp_thin])
            best_edge_score = -1e9
            for cid in sharp_comps:
                cmask = thin_mask & (comp_ids == cid)
                s_cmask = sharp_thin & (comp_ids == cid)
                # Prefer a component with both sharp edges and flat faces, e.g., blade
                flat_cmask = cmask & (dih < 35.0)
                score = float(np.sum(s_cmask)) + (50.0 if np.any(flat_cmask) else 0.0)
                if score > best_edge_score:
                    best_edge_score = score
                    if np.any(flat_cmask):
                        f_idx = np.flatnonzero(flat_cmask)
                        edge_v = int(f_idx[int(np.argmin(thickness[f_idx]))])
                    else:
                        s_idx = np.flatnonzero(s_cmask)
                        edge_v = int(s_idx[int(np.argmax(dih[s_idx]))])
        else:
            edge_v = int(np.argmax(np.where(thin_mask, dih, -1.0)))

    seeds_override = sidecar.get("seeds", {}) if isinstance(sidecar.get("seeds"), dict) else {}

    def _target_entry(key: str, default_v: int) -> dict[str, Any]:
        ov = seeds_override.get(key)
        if isinstance(ov, dict) and "ray_origin_local" in ov and "ray_dir_local" in ov:
            return {
                "vertex": default_v,
                "ray_origin_local": tuple(float(x) for x in ov["ray_origin_local"]),
                "ray_dir_local": tuple(float(x) for x in ov["ray_dir_local"]),
                "source": "sidecar",
            }
        ro, rd = _build_inward_ray_for_vertex(entry, default_v)
        return {
            "vertex": default_v,
            "ray_origin_local": ro,
            "ray_dir_local": rd,
            "source": "auto",
        }

    return {
        "primary": _target_entry("primary", primary_v),
        "cloth": _target_entry("cloth", cloth_v),
        "edge": _target_entry("edge", edge_v),
    }


def reset_to_normalized_baseline(obj, scene) -> None:
    """Reset regions and PrintGuard shape key back to Basis while keeping cached analysis."""
    pg_obj = obj.printguard
    pg_obj.regions.clear()
    pg_obj.active_region_index = 0
    pg_obj.last_flipped_faces = 0

    sk = obj.data.shape_keys
    if sk is not None and "Basis" in sk.key_blocks and "PrintGuard" in sk.key_blocks:
        n_verts = len(obj.data.vertices)
        if n_verts > 0:
            coords = np.empty(n_verts * 3, dtype=np.float32)
            sk.key_blocks["Basis"].data.foreach_get("co", coords)
            sk.key_blocks["PrintGuard"].data.foreach_set("co", coords)
            obj.data.update()

    entry = get_mesh_cache().get(obj)
    if entry is not None:
        entry.region_geodesic_cache.clear()
    get_diagnostics_manager().get_store(obj.data.as_pointer()).stack = None
    scene.printguard.heatmap_mode = "NONE"


def export_deformed_stl(obj, scene, filepath: str) -> str:
    """Export ``obj`` with its active ``PrintGuard`` shape key baked into a temporary copy."""
    tmp = obj.copy()
    tmp.data = obj.data.copy()
    tmp.name = f"{obj.name}_TempExport"
    scene.collection.objects.link(tmp)
    try:
        _bake_printguard_shape_keys(tmp)
        return export_for_print(tmp, scene, filepath=filepath, file_format="STL")
    finally:
        tmp_mesh = tmp.data
        bpy.data.objects.remove(tmp, do_unlink=True)
        if tmp_mesh.users == 0:
            bpy.data.meshes.remove(tmp_mesh)


def _get_deformed_verts(obj) -> np.ndarray:
    mesh = obj.data
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float32)
    sk = mesh.shape_keys
    if sk is not None and "PrintGuard" in sk.key_blocks:
        sk.key_blocks["PrintGuard"].data.foreach_get("co", coords)
    else:
        mesh.vertices.foreach_get("co", coords)
    return coords.reshape((n_verts, 3))


def discover_stl_inputs(
    stl_paths: list[str] | None = None,
    stl_dir: str | None = None,
    fallback_dir: str | None = None,
) -> tuple[list[str], bool]:
    """Return ``(stl_files, used_synthetic_fallback)``."""
    found: list[str] = []
    if stl_paths:
        for p in stl_paths:
            ap = os.path.abspath(p)
            if not os.path.isfile(ap):
                raise FileNotFoundError(f"STL input not found: {ap}")
            found.append(ap)
        return found, False

    if stl_dir and os.path.isdir(stl_dir):
        for root, _dirs, files in os.walk(stl_dir):
            for fname in sorted(files):
                if fname.lower().endswith(".stl"):
                    found.append(os.path.join(root, fname))
        if found:
            return sorted(found), False

    if fallback_dir is None:
        raise RuntimeError("No STL files found and no fallback_dir provided")
    os.makedirs(fallback_dir, exist_ok=True)
    fallback_stl = os.path.join(fallback_dir, "synthetic_miniature.stl")

    _clear_scene()
    obj, _ = build_synthetic_miniature("SyntheticMiniature")
    export_for_print(obj, bpy.context.scene, filepath=fallback_stl, file_format="STL")
    return [fallback_stl], True


def _assert_clean_report(txt: str, label: str) -> None:
    if not txt.strip():
        raise AssertionError(f"Empty debug report for {label}")
    low = txt.lower()
    if "nan" in low or "inf" in low:
        raise AssertionError(f"NaN/Inf leaked into debug report for {label}:\n{txt}")


def _build_index_markdown(
    stl_stem: str,
    summary: dict[str, Any],
) -> str:
    lines = [
        f"# PrintGuard Real-STL Artifact Report — `{stl_stem}`",
        "",
        f"- **Source STL:** `{summary['stl_path']}`",
        f"- **Synthetic Fallback:** `{summary['used_synthetic_fallback']}`",
        f"- **Preset:** `{summary['preset']}` | **Height:** `{summary['height_mm']:.2f} mm`",
        f"- **Status:** `{'PASS' if summary['passed'] else 'FAIL'}` | "
        f"**Total Time:** `{summary['total_time_s']:.2f} s`",
        "",
        "## Tool Stages & Metrics",
        "",
        "| Stage | Key Metrics | Status | Report |",
        "| --- | --- | --- | --- |",
    ]
    for st in summary["stages"]:
        name = st["stage"]
        metrics_str = ", ".join(f"{k}={v}" for k, v in st.get("metrics", {}).items())
        status = "PASS" if st["passed"] else "FAIL"
        lines.append(
            f"| `{name}` | {metrics_str} | {status} | "
            f"[`debug_report.txt`]({name}/debug_report.txt) |"
        )

    lines.extend(
        [
            "",
            "## Visual Renders & 3D Exports",
            "",
            "- **00 Input Normalized:** "
            "[input_normalized.stl](00_input_normalized/input_normalized.stl) · "
            "[front](00_input_normalized/render_front_34.png) · "
            "[back](00_input_normalized/render_back_34.png)",
            "- **01 Analysis Heatmap:** "
            "[thickness front](01_analysis_heatmap/render_thickness_front.png) · "
            "[thickness back](01_analysis_heatmap/render_thickness_back.png) · "
            "[support risk](01_analysis_heatmap/render_support_risk.png)",
            "- **02 Selection Spread:** [mask](02_selection_spread/render_selection_mask.png) · "
            "[closeup](02_selection_spread/render_selection_closeup.png)",
            "- **03 MIN_FLOOR:** [result.stl](03_mode_min_floor/result.stl) · "
            "[after](03_mode_min_floor/render_after_34.png) · "
            "[closeup](03_mode_min_floor/render_closeup.png) · "
            "[delta](03_mode_min_floor/render_delta_heatmap.png)",
            "- **04 ADDITIVE:** [result.stl](04_mode_additive/result.stl) · "
            "[after](04_mode_additive/render_after_34.png) · "
            "[closeup](04_mode_additive/render_closeup.png) · "
            "[delta](04_mode_additive/render_delta_heatmap.png)",
            "- **05 BACKFACE_WEIGHTED:** [result.stl](05_mode_backface_weighted/result.stl) · "
            "[after](05_mode_backface_weighted/render_after_34.png) · "
            "[closeup](05_mode_backface_weighted/render_closeup.png) · "
            "[delta](05_mode_backface_weighted/render_delta_heatmap.png)",
            "- **06 EDGE_PRESERVING:** [result.stl](06_mode_edge_preserving/result.stl) · "
            "[after](06_mode_edge_preserving/render_after_34.png) · "
            "[closeup](06_mode_edge_preserving/render_closeup.png) · "
            "[delta](06_mode_edge_preserving/render_delta_heatmap.png)",
            "- **07 Finalized Watertight:** "
            "[final_print.stl](07_finalized_watertight/final_print.stl) · "
            "[final_print.3mf](07_finalized_watertight/final_print.3mf) · "
            "[inspection_scene.blend](07_finalized_watertight/inspection_scene.blend) · "
            "[front](07_finalized_watertight/render_final_front.png) · "
            "[back](07_finalized_watertight/render_final_back.png)",
            "",
        ]
    )
    return "\n".join(lines)


def run_stl_artifact_pipeline(
    stl_path: str,
    artifact_root: str,
    *,
    preset: str = "RESIN",
    target_height_mm: float | None = None,
    render_res: int = 800,
    used_synthetic_fallback: bool = False,
) -> dict[str, Any]:
    """Run all 8 PrintGuard tool stages on ``stl_path`` and write artifacts."""
    t_all_0 = time.perf_counter()
    stl_stem = os.path.splitext(os.path.basename(stl_path))[0]
    out_dir = os.path.abspath(os.path.join(artifact_root, stl_stem))
    os.makedirs(out_dir, exist_ok=True)

    sidecar = load_stl_sidecar(stl_path)
    eff_preset = _normalize_preset(str(sidecar.get("preset", preset)))
    eff_height = (
        float(sidecar["target_height_mm"]) if "target_height_mm" in sidecar else target_height_mm
    )

    _clear_scene()
    get_mesh_cache().clear()
    dm = get_diagnostics_manager()
    dm.clear()

    bpy.ops.wm.stl_import(filepath=stl_path, global_scale=0.001)
    obj = bpy.context.active_object
    if obj is None or obj.type != "MESH":
        raise RuntimeError(f"Failed to import mesh from {stl_path}")
    obj.name = stl_stem

    scene = bpy.context.scene
    pg_scene = scene.printguard
    pg_scene.printer_preset = eff_preset
    pg_scene.debug_enabled = True
    pg_scene.debug_to_console = False
    pg_scene.debug_to_text_block = True

    stages: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 00_input_normalized
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    s0_dir = os.path.join(out_dir, "00_input_normalized")
    os.makedirs(s0_dir, exist_ok=True)
    with _op_override(obj):
        bpy.ops.printguard.normalize_scale()
        if eff_height is not None and eff_height > 0.0:
            pg_scene.target_height_mm = float(eff_height)
            bpy.ops.printguard.set_target_height()

    entry = get_mesh_cache().get_or_build(obj, scene)
    scale_rep = build_scale_mesh_report(obj, scene, entry)
    dm.record_scale(obj.data.as_pointer(), scale_rep)
    scale_txt = format_scale_mesh_report(scale_rep)
    _assert_clean_report(scale_txt, "00_input_normalized")
    _write_text(os.path.join(s0_dir, "debug_report.txt"), scale_txt)
    export_for_print(
        obj, scene, filepath=os.path.join(s0_dir, "input_normalized.stl"), file_format="STL"
    )
    render_object_view(
        scene,
        obj,
        os.path.join(s0_dir, "render_front_34.png"),
        view_dir=_FRONT_34_DIR,
        material_mode="CLAY",
        render_res=render_res,
    )
    render_object_view(
        scene,
        obj,
        os.path.join(s0_dir, "render_back_34.png"),
        view_dir=_BACK_34_DIR,
        material_mode="CLAY",
        render_res=render_res,
    )
    height_mm = get_object_height_mm(obj, scene)
    stages.append(
        {
            "stage": "00_input_normalized",
            "passed": True,
            "time_s": round(time.perf_counter() - t0, 3),
            "metrics": {
                "verts": scale_rep.vert_count,
                "faces": scale_rep.face_count,
                "height_mm": round(height_mm, 2),
            },
        }
    )

    # ------------------------------------------------------------------
    # 01_analysis_heatmap
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    s1_dir = os.path.join(out_dir, "01_analysis_heatmap")
    os.makedirs(s1_dir, exist_ok=True)
    with _op_override(obj):
        bpy.ops.printguard.analyze_fragility()
        pg_scene.heatmap_mode = "THICKNESS"

    entry = get_mesh_cache().get_or_build(obj, scene)
    store = dm.get_store(obj.data.as_pointer())
    assert store.thickness is not None
    thick_txt = format_thickness_report(store.thickness)
    _assert_clean_report(thick_txt, "01_analysis_heatmap")
    _write_text(os.path.join(s1_dir, "debug_report.txt"), thick_txt)

    render_object_view(
        scene,
        obj,
        os.path.join(s1_dir, "render_thickness_front.png"),
        view_dir=_FRONT_34_DIR,
        material_mode="ATTRIBUTE",
        render_res=render_res,
    )
    render_object_view(
        scene,
        obj,
        os.path.join(s1_dir, "render_thickness_back.png"),
        view_dir=_BACK_34_DIR,
        material_mode="ATTRIBUTE",
        render_res=render_res,
    )
    with _op_override(obj):
        pg_scene.heatmap_mode = "SUPPORT_RISK"
    render_object_view(
        scene,
        obj,
        os.path.join(s1_dir, "render_support_risk.png"),
        view_dir=_FRONT_34_DIR,
        material_mode="ATTRIBUTE",
        render_res=render_res,
    )
    stages.append(
        {
            "stage": "01_analysis_heatmap",
            "passed": True,
            "time_s": round(time.perf_counter() - t0, 3),
            "metrics": {
                "p_min_mm": round(store.thickness.p_min, 3),
                "danger_verts": store.thickness.danger_count,
                "support_risk_verts": store.thickness.support_risk_count,
            },
        }
    )

    targets = select_auto_targets(entry, pg_scene, sidecar)

    # ------------------------------------------------------------------
    # 02_selection_spread
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    s2_dir = os.path.join(out_dir, "02_selection_spread")
    os.makedirs(s2_dir, exist_ok=True)
    reset_to_normalized_baseline(obj, scene)
    prim = targets["primary"]
    pick_res = pick_seed_from_ray(
        obj,
        scene,
        prim["ray_origin_local"],
        prim["ray_dir_local"],
        mode="NEW",
        smart_click=True,
        refresh_heatmap=True,
        emit_debug=False,
    )
    if not pick_res.hit:
        raise AssertionError("Primary ray pick missed mesh in 02_selection_spread")

    reg0 = obj.printguard.regions[0]
    with _op_override(obj):
        reg0.spread_mm = float(sidecar.get("spread_mm", 4.0))
        reg0.falloff_mm = float(sidecar.get("falloff_mm", 1.5))
        reg0.crease_stop_enabled = bool(sidecar.get("crease_stop_enabled", True))
        reg0.crease_angle_deg = float(sidecar.get("crease_angle_deg", 55.0))
        pg_scene.heatmap_mode = "SELECTION_MASK"

    stack_rep = dm.get_store(obj.data.as_pointer()).stack
    assert stack_rep is not None and stack_rep.region_reports[0].selection is not None
    sel_rep = stack_rep.region_reports[0].selection
    sel_txt = format_selection_report(sel_rep)
    _assert_clean_report(sel_txt, "02_selection_spread")
    _write_text(os.path.join(s2_dir, "debug_report.txt"), sel_txt)

    from ...core.geodesic import compute_falloff_weights, compute_geodesic_distances
    from ...state.properties import get_region_seeds

    dists = compute_geodesic_distances(
        entry.graph,
        get_region_seeds(reg0),
        max_radius_mm=float(reg0.spread_mm),
        crease_stop_enabled=reg0.crease_stop_enabled,
        crease_angle_deg=reg0.crease_angle_deg,
    )
    sel_w = compute_falloff_weights(dists, reg0.spread_mm, reg0.falloff_mm)
    focus_bounds, focus_dir = compute_region_closeup_frame(obj, sel_w, entry.graph.normals)

    render_object_view(
        scene,
        obj,
        os.path.join(s2_dir, "render_selection_mask.png"),
        view_dir=_FRONT_34_DIR,
        material_mode="ATTRIBUTE",
        render_res=render_res,
    )
    render_object_view(
        scene,
        obj,
        os.path.join(s2_dir, "render_selection_closeup.png"),
        view_dir=focus_dir,
        focus_bounds=focus_bounds,
        material_mode="ATTRIBUTE",
        render_res=render_res,
    )
    stages.append(
        {
            "stage": "02_selection_spread",
            "passed": True,
            "time_s": round(time.perf_counter() - t0, 3),
            "metrics": {
                "seed_count": sel_rep.seed_count,
                "affected_verts": sel_rep.total_affected_verts,
                "blocked_edges": sel_rep.blocked_edges,
            },
        }
    )

    # ------------------------------------------------------------------
    # 03-06 Thickening Modes (isolated from normalized baseline)
    # ------------------------------------------------------------------
    mode_specs = [
        ("03_mode_min_floor", "MIN_FLOOR", "primary", {"spread_mm": 4.0, "falloff_mm": 1.5}),
        (
            "04_mode_additive",
            "ADDITIVE",
            "primary",
            {"spread_mm": 4.0, "falloff_mm": 1.5, "delta_thickness_mm": 0.35},
        ),
        (
            "05_mode_backface_weighted",
            "BACKFACE_WEIGHTED",
            "cloth",
            {
                "spread_mm": 14.0,
                "falloff_mm": 2.0,
                "backface_bias": 0.85,
                "direction_bias": "AUTO_INTERIOR",
            },
        ),
        (
            "06_mode_edge_preserving",
            "EDGE_PRESERVING",
            "edge",
            {
                "spread_mm": 14.0,
                "falloff_mm": 2.0,
                "sharp_edge_angle_deg": 35.0,
                "edge_preserve_strength": 0.90,
            },
        ),
    ]

    for stage_name, mode_id, target_key, defaults in mode_specs:
        t0 = time.perf_counter()
        s_dir = os.path.join(out_dir, stage_name)
        os.makedirs(s_dir, exist_ok=True)
        reset_to_normalized_baseline(obj, scene)

        tgt = targets[target_key]
        pick_r = pick_seed_from_ray(
            obj,
            scene,
            tgt["ray_origin_local"],
            tgt["ray_dir_local"],
            mode="NEW",
            smart_click=(target_key == "primary"),
            refresh_heatmap=False,
            emit_debug=False,
        )
        if not pick_r.hit:
            raise AssertionError(f"Ray pick missed in {stage_name}")

        reg = obj.printguard.regions[0]
        reg.name = mode_id
        default_target = max(pg_scene.safe_mm, 1.1)
        with _op_override(obj):
            reg.enabled = True
            reg.thickness_mode = mode_id
            reg.target_thickness_mm = float(sidecar.get("target_thickness_mm", default_target))
            reg.spread_mm = float(defaults.get("spread_mm", 4.0))
            reg.falloff_mm = float(defaults.get("falloff_mm", 1.5))
            if "delta_thickness_mm" in defaults:
                reg.delta_thickness_mm = float(defaults["delta_thickness_mm"])
            if "backface_bias" in defaults:
                reg.backface_bias = float(defaults["backface_bias"])
            if "direction_bias" in defaults:
                reg.direction_bias = str(defaults["direction_bias"])
            if "sharp_edge_angle_deg" in defaults:
                reg.sharp_edge_angle_deg = float(defaults["sharp_edge_angle_deg"])
            if "edge_preserve_strength" in defaults:
                reg.edge_preserve_strength = float(defaults["edge_preserve_strength"])
            reg.smooth_iterations = 2

        apply_region_stack_to_object(obj, scene, refresh_heatmap=False, emit_debug=False)
        stack_rep = dm.get_store(obj.data.as_pointer()).stack
        assert stack_rep is not None and len(stack_rep.region_reports) == 1
        mode_rep = stack_rep.region_reports[0]
        mode_txt = format_thickening_report(mode_rep)
        _assert_clean_report(mode_txt, stage_name)
        _write_text(os.path.join(s_dir, "debug_report.txt"), mode_txt)

        if mode_rep.flipped_faces != 0:
            raise AssertionError(f"{stage_name} produced {mode_rep.flipped_faces} flipped faces")

        deformed_verts = _get_deformed_verts(obj)
        max_disp_mm = write_delta_heatmap_attribute(
            obj,
            entry.graph.verts,
            deformed_verts,
            entry.graph.local_to_mm,
            attr_name="PG_DeltaHeatmap",
        )
        export_deformed_stl(obj, scene, os.path.join(s_dir, "result.stl"))

        m_dists = compute_geodesic_distances(
            entry.graph,
            get_region_seeds(reg),
            max_radius_mm=float(reg.spread_mm),
            crease_stop_enabled=reg.crease_stop_enabled,
            crease_angle_deg=reg.crease_angle_deg,
        )
        m_w = compute_falloff_weights(m_dists, reg.spread_mm, reg.falloff_mm)
        m_bounds, m_dir = compute_region_closeup_frame(obj, m_w, entry.graph.normals)

        render_object_view(
            scene,
            obj,
            os.path.join(s_dir, "render_after_34.png"),
            view_dir=_FRONT_34_DIR,
            material_mode="CLAY",
            render_res=render_res,
        )
        render_object_view(
            scene,
            obj,
            os.path.join(s_dir, "render_closeup.png"),
            view_dir=m_dir,
            focus_bounds=m_bounds,
            material_mode="CLAY",
            render_res=render_res,
        )
        render_object_view(
            scene,
            obj,
            os.path.join(s_dir, "render_delta_heatmap.png"),
            view_dir=m_dir,
            focus_bounds=m_bounds,
            material_mode="ATTRIBUTE",
            attr_name="PG_DeltaHeatmap",
            render_res=render_res,
        )

        metrics_dict: dict[str, Any] = {
            "displaced_verts": mode_rep.displaced_verts,
            "max_disp_mm": round(max_disp_mm, 3),
            "thick_min": f"{mode_rep.thick_before_min:.2f}->{mode_rep.thick_after_min:.2f}",
            "flipped_faces": mode_rep.flipped_faces,
        }
        if mode_id == "BACKFACE_WEIGHTED":
            metrics_dict["backface_ratio"] = round(mode_rep.backface_ratio, 2)
        elif mode_id == "EDGE_PRESERVING":
            metrics_dict["flat_to_edge_ratio"] = round(mode_rep.edge_flat_to_edge_ratio, 2)

        stages.append(
            {
                "stage": stage_name,
                "passed": True,
                "time_s": round(time.perf_counter() - t0, 3),
                "metrics": metrics_dict,
                "report": asdict(mode_rep),
            }
        )

    # ------------------------------------------------------------------
    # 07_finalized_watertight (Combined multi-region stack -> remesh -> export)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    s7_dir = os.path.join(out_dir, "07_finalized_watertight")
    os.makedirs(s7_dir, exist_ok=True)
    reset_to_normalized_baseline(obj, scene)

    # Build combined multi-region stack on the model
    for idx_m, (m_id, t_key, defaults) in enumerate(
        [
            ("MIN_FLOOR", "primary", {"spread_mm": 3.0, "falloff_mm": 1.5}),
            (
                "EDGE_PRESERVING",
                "edge",
                {
                    "spread_mm": 14.0,
                    "falloff_mm": 2.0,
                    "sharp_edge_angle_deg": 35.0,
                    "edge_preserve_strength": 0.9,
                },
            ),
            (
                "BACKFACE_WEIGHTED",
                "cloth",
                {
                    "spread_mm": 14.0,
                    "falloff_mm": 2.0,
                    "backface_bias": 0.85,
                    "direction_bias": "AUTO_INTERIOR",
                },
            ),
        ]
    ):
        tgt = targets[t_key]
        pick_seed_from_ray(
            obj,
            scene,
            tgt["ray_origin_local"],
            tgt["ray_dir_local"],
            mode="NEW",
            smart_click=(idx_m == 0),
            refresh_heatmap=False,
            emit_debug=False,
        )
        reg = obj.printguard.regions[idx_m]
        reg.name = f"Combined_{m_id}"
        reg.enabled = True
        reg.thickness_mode = m_id
        default_target = max(pg_scene.safe_mm, 1.1)
        reg.target_thickness_mm = float(sidecar.get("target_thickness_mm", default_target))
        reg.spread_mm = float(defaults["spread_mm"])
        reg.falloff_mm = float(defaults["falloff_mm"])
        if "backface_bias" in defaults:
            reg.backface_bias = float(defaults["backface_bias"])
        if "direction_bias" in defaults:
            reg.direction_bias = str(defaults["direction_bias"])
        if "sharp_edge_angle_deg" in defaults:
            reg.sharp_edge_angle_deg = float(defaults["sharp_edge_angle_deg"])
        if "edge_preserve_strength" in defaults:
            reg.edge_preserve_strength = float(defaults["edge_preserve_strength"])

    apply_region_stack_to_object(obj, scene, refresh_heatmap=True, emit_debug=False)

    # Create un-deformed Original backup object for inspection_scene.blend
    orig_obj = obj.copy()
    orig_obj.data = obj.data.copy()
    orig_obj.name = f"{stl_stem}_Original"
    if orig_obj.data.shape_keys is not None:
        for kb in list(orig_obj.data.shape_keys.key_blocks)[::-1]:
            orig_obj.shape_key_remove(kb)
    scene.collection.objects.link(orig_obj)
    orig_obj.hide_viewport = False
    orig_obj.hide_render = True

    pg_scene.keep_original_backup = True
    pg_scene.voxel_remesh_enabled = True
    pg_scene.voxel_size_mm = float(sidecar.get("voxel_size_mm", max(pg_scene.voxel_size_mm, 0.10)))

    final_stl = os.path.join(s7_dir, "final_print.stl")
    pg_scene.export_format = "STL"
    with _op_override(obj):
        bpy.ops.printguard.export_print(filepath=final_stl)
    ready_obj = bpy.context.view_layer.objects.active
    assert ready_obj is not None

    final_3mf = os.path.join(s7_dir, "final_print.3mf")
    export_for_print(ready_obj, scene, filepath=final_3mf, file_format="3MF")

    fin_txt = dm.get_formatted_report(ready_obj.data.as_pointer(), "finalize")
    _assert_clean_report(fin_txt, "07_finalized_watertight")
    _write_text(os.path.join(s7_dir, "debug_report.txt"), fin_txt)

    if not ready_obj.printguard.audit_watertight or ready_obj.printguard.audit_non_manifold != 0:
        raise AssertionError(
            "Finalized mesh is not watertight: "
            f"non_manifold={ready_obj.printguard.audit_non_manifold}, "
            f"boundary={ready_obj.printguard.audit_boundary}"
        )

    render_object_view(
        scene,
        ready_obj,
        os.path.join(s7_dir, "render_final_front.png"),
        view_dir=_FRONT_34_DIR,
        material_mode="CLAY",
        render_res=render_res,
    )
    render_object_view(
        scene,
        ready_obj,
        os.path.join(s7_dir, "render_final_back.png"),
        view_dir=_BACK_34_DIR,
        material_mode="CLAY",
        render_res=render_res,
    )

    blend_path = os.path.join(s7_dir, "inspection_scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)

    stages.append(
        {
            "stage": "07_finalized_watertight",
            "passed": True,
            "time_s": round(time.perf_counter() - t0, 3),
            "metrics": {
                "watertight": bool(ready_obj.printguard.audit_watertight),
                "non_manifold": int(ready_obj.printguard.audit_non_manifold),
                "boundary_edges": int(ready_obj.printguard.audit_boundary),
                "volume_mm3": round(float(ready_obj.printguard.audit_volume_mm3), 2),
            },
        }
    )

    summary: dict[str, Any] = {
        "stl_stem": stl_stem,
        "stl_path": stl_path,
        "used_synthetic_fallback": used_synthetic_fallback,
        "preset": eff_preset,
        "height_mm": round(height_mm, 3),
        "render_res": int(render_res),
        "passed": all(s["passed"] for s in stages),
        "total_time_s": round(time.perf_counter() - t_all_0, 3),
        "targets": targets,
        "stages": stages,
    }
    _write_text(os.path.join(out_dir, "summary.json"), json.dumps(summary, indent=2))
    _write_text(os.path.join(out_dir, "index.md"), _build_index_markdown(stl_stem, summary))
    return summary


def run_stl_artifact_suite(
    *,
    stl_paths: list[str] | None = None,
    stl_dir: str | None = None,
    artifact_dir: str = "test_artifacts",
    preset: str = "RESIN",
    target_height_mm: float | None = None,
    render_res: int = 800,
) -> list[dict[str, Any]]:
    """Discover STLs (or generate synthetic fallback) and run the artifact harness on each."""
    import printguard

    printguard.register()
    try:
        with tempfile.TemporaryDirectory() as fallback_tmp:
            stls, used_fallback = discover_stl_inputs(
                stl_paths=stl_paths,
                stl_dir=stl_dir,
                fallback_dir=fallback_tmp,
            )
            results: list[dict[str, Any]] = []
            for stl_file in stls:
                summary = run_stl_artifact_pipeline(
                    stl_file,
                    artifact_root=artifact_dir,
                    preset=preset,
                    target_height_mm=target_height_mm,
                    render_res=render_res,
                    used_synthetic_fallback=used_fallback,
                )
                results.append(summary)
            return results
    finally:
        printguard.unregister()
