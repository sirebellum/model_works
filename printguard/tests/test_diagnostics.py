"""Unit tests for Heuristic Debug Printout & Telemetry formatting, throttling, and accuracy."""

from __future__ import annotations

import numpy as np

from printguard.core.deform import RegionParams, evaluate_region_stack
from printguard.core.diagnostics import (
    DiagnosticsManager,
    FinalizeExportReport,
    ScaleMeshReport,
    SelectionGeodesicReport,
    StackSummaryReport,
    ThickeningModeReport,
    ThicknessAnalysisReport,
    format_finalize_report,
    format_full_snapshot,
    format_scale_mesh_report,
    format_selection_report,
    format_stack_summary_report,
    format_thickening_report,
    format_thickness_report,
    truncate_log_lines,
)
from printguard.core.geodesic import (
    build_selection_geodesic_report,
    compute_falloff_weights,
    compute_geodesic_distances,
)
from printguard.core.mesh_cache import build_mesh_graph


def test_all_report_formatters_and_nan_inf_safety():
    """All formatters emit clean fixed-width text and never leak NaN or Inf strings."""
    nan = float("nan")
    inf = float("inf")
    scale_r = ScaleMeshReport(
        object_name="MiniAsset",
        vert_count=1200,
        edge_count=3500,
        face_count=2300,
        local_to_mm=1000.0,
        bbox_mm=(12.0, nan, 32.0),
        non_uniform_scale=False,
        open_boundary_edges=0,
        non_manifold_edges=0,
        cache_hit=True,
        cache_build_ms=2.45,
    )
    thick_r = ThicknessAnalysisReport(
        vertex_count=1200,
        cone_ray_count=5,
        cone_half_angle_deg=14.0,
        inward_eps_mm=0.004,
        max_ray_clamp_mm=10.0,
        danger_mm=0.7,
        caution_mm=1.1,
        safe_mm=1.1,
        overhang_deg=45.0,
        exec_time_ms=inf,
        total_rays=6000,
        pct_valid_hits=92.5,
        pct_clamped_miss=5.0,
        pct_rejected_grazing=2.0,
        pct_inverted_suspects=0.5,
        p_min=0.25,
        p05=0.32,
        p25=0.80,
        p50=2.50,
        p75=5.10,
        p95=8.90,
        p_max=10.0,
        danger_count=180,
        danger_pct=15.0,
        caution_count=120,
        caution_pct=10.0,
        safe_count=900,
        safe_pct=75.0,
        overhang_count=240,
        overhang_pct=20.0,
        support_risk_count=60,
        support_risk_pct=5.0,
    )
    sel_r = SelectionGeodesicReport(
        region_name="SwordBlade",
        seed_count=12,
        smart_click_used=True,
        flooded_count=48,
        stop_thickness_exceeded=10,
        stop_crease_blocked=4,
        stop_cap_reached=0,
        spread_mm=6.0,
        falloff_mm=2.0,
        crease_stop_enabled=True,
        crease_angle_deg=45.0,
        exec_time_ms=1.2,
        core_verts=120,
        falloff_verts=80,
        total_affected_verts=200,
        mesh_vert_count=1200,
        affected_pct=16.7,
        max_geodesic_mm=7.9,
        blocked_edges=24,
        boundary_dihedral_p50=15.0,
        boundary_dihedral_p75=32.0,
        boundary_dihedral_p90=48.0,
        boundary_dihedral_max=89.0,
    )
    mode_r = ThickeningModeReport(
        region_name="SwordBlade",
        mode="EDGE_PRESERVING",
        enabled=True,
        exec_time_ms=3.1,
        displaced_verts=195,
        disp_min_mm=0.01,
        disp_mean_mm=0.28,
        disp_p95_mm=0.41,
        disp_max_mm=0.45,
        clamp_activations=2,
        thick_before_min=0.25,
        thick_before_p10=0.30,
        thick_before_median=0.45,
        thick_after_min=0.92,
        thick_after_p10=0.98,
        thick_after_median=1.10,
        flipped_faces=0,
        selection=sel_r,
        edge_sharp_angle_deg=35.0,
        edge_sharp_vert_count=24,
        edge_sharp_vert_pct=12.0,
        edge_flat_disp_mm=0.35,
        edge_sharp_disp_mm=0.04,
        edge_flat_to_edge_ratio=8.75,
        smooth_iterations=2,
        smooth_band_verts=80,
        smooth_ledge_before_mm=0.18,
        smooth_ledge_after_mm=0.04,
        smooth_vol_retain_pct=99.1,
    )
    stack_r = StackSummaryReport(
        enabled_region_count=1,
        total_region_count=1,
        overlapping_verts=0,
        blend_strategy="max_floor + additive_sum",
        total_exec_time_ms=3.5,
        total_displaced_verts=195,
        total_flipped_faces=0,
        smooth_iterations=2,
        smooth_lambda=0.50,
        smooth_mu=-0.53,
        smooth_band_verts=80,
        smooth_ledge_before_mm=0.18,
        smooth_ledge_after_mm=0.04,
        smooth_vol_retain_pct=99.1,
        region_reports=[mode_r],
    )
    fin_r = FinalizeExportReport(
        object_name="MiniAsset_PrintReady",
        pre_vert_count=1200,
        pre_face_count=2300,
        post_vert_count=18000,
        post_face_count=36000,
        voxel_remesh_enabled=True,
        voxel_size_mm=0.05,
        remesh_time_ms=115.0,
        decimate_ratio=1.0,
        is_watertight=True,
        non_manifold_edges=0,
        boundary_edges=0,
        degenerate_faces=0,
        loose_verts=0,
        loose_edges=0,
        loose_islands=0,
        inverted_normals=False,
        volume_before_mm3=1450.0,
        volume_after_mm3=1512.0,
        volume_delta_pct=4.28,
        export_format="STL",
        export_path="/tmp/mini.stl",
        file_size_bytes=1800084,
    )

    texts = [
        format_scale_mesh_report(scale_r),
        format_thickness_report(thick_r),
        format_selection_report(sel_r),
        format_thickening_report(mode_r),
        format_stack_summary_report(stack_r),
        format_finalize_report(fin_r),
        format_full_snapshot(scale=scale_r, thickness=thick_r, stack=stack_r, finalize=fin_r),
    ]
    for txt in texts:
        lower = txt.lower()
        assert "nan" not in lower
        assert "inf" not in lower
        assert "N/A" in texts[0] or "N/A" in texts[1]
    assert "[PrintGuard Debug: Thickening]" in texts[3]
    assert "Edge Heur" in texts[3]
    assert "[PrintGuard Debug: Finalize & Export]" in texts[5]


def test_truncate_log_lines_enforces_cap():
    """truncate_log_lines keeps only the most recent max_lines lines."""
    existing = "\n".join(f"line_{i}" for i in range(15))
    addition = "\n".join(f"new_{j}" for j in range(10))
    out = truncate_log_lines(existing, addition, max_lines=8)
    lines = out.splitlines()
    assert len(lines) == 8
    assert lines[0] == "new_2"
    assert lines[-1] == "new_9"


def test_diagnostics_manager_throttling(capsys):
    """DiagnosticsManager suppresses rapid slider repeats unless force=True."""
    dm = DiagnosticsManager()
    assert dm.emit("first", category="stack", force=False, to_text_block=False, now=10.0)
    assert not dm.emit("second", category="stack", force=False, to_text_block=False, now=10.1)
    assert dm.emit("third", category="stack", force=False, to_text_block=False, now=10.5)
    assert dm.emit("forced", category="stack", force=True, to_text_block=False, now=10.51)

    captured = capsys.readouterr().out
    assert "first" in captured
    assert "second" not in captured
    assert "third" in captured
    assert "forced" in captured


def test_deform_and_geodesic_telemetry_ratios():
    """Stack evaluation populates accurate flat-to-edge, back/front, and boundary percentiles."""
    # 1. Diamond blade mesh for EDGE_PRESERVING telemetry
    verts = np.array(
        [
            [0.0, 0.0, 0.15],
            [0.0, 5.0, 0.15],
            [-0.5, 0.0, 0.10],
            [-0.5, 5.0, 0.10],
            [-1.0, 0.0, 0.0],
            [-1.0, 5.0, 0.0],
            [0.0, 0.0, -0.15],
            [0.0, 5.0, -0.15],
            [-0.5, 0.0, -0.10],
            [-0.5, 5.0, -0.10],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 3],
            [0, 3, 1],
            [2, 4, 5],
            [2, 5, 3],
            [4, 8, 9],
            [4, 9, 5],
            [8, 6, 7],
            [8, 7, 9],
        ],
        dtype=np.int32,
    )
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(len(verts), 0.25, dtype=np.float32)

    reg = RegionParams(
        name="Blade",
        seed_vertices=[2],
        spread_mm=10.0,
        falloff_mm=1.0,
        thickness_mode="EDGE_PRESERVING",
        target_thickness_mm=1.0,
        edge_preserve_strength=1.0,
        sharp_edge_angle_deg=35.0,
        smooth_iterations=0,
    )
    diag: dict[str, object] = {}
    evaluate_region_stack(graph, thickness, [reg], diagnostics_out=diag)
    stack_rep = diag["stack_report"]
    assert isinstance(stack_rep, StackSummaryReport)
    m_rep = stack_rep.region_reports[0]
    assert m_rep.edge_sharp_vert_count >= 2
    assert m_rep.edge_flat_to_edge_ratio > 5.0

    # 2. SelectionGeodesicReport boundary dihedral check on a flat grid + bend
    dists = compute_geodesic_distances(graph, [2], max_radius_mm=1.2)
    weights = compute_falloff_weights(dists, spread_mm=0.6, falloff_mm=0.4)
    sel_rep = build_selection_geodesic_report(
        graph,
        "Blade",
        1,
        dists,
        weights,
        spread_mm=0.6,
        falloff_mm=0.4,
        crease_stop_enabled=False,
        crease_angle_deg=45.0,
    )
    assert sel_rep.total_affected_verts > 0
    assert sel_rep.boundary_dihedral_max >= sel_rep.boundary_dihedral_p50 >= 0.0


def test_diagnostics_manager_get_formatted_report_sections():
    """DiagnosticsManager.get_formatted_report returns targeted sections cleanly."""
    dm = DiagnosticsManager()
    key = 42
    dm.record_scale(
        key,
        ScaleMeshReport(
            object_name="TestObj",
            vert_count=10,
            edge_count=20,
            face_count=10,
            local_to_mm=1000.0,
            bbox_mm=(10.0, 10.0, 32.0),
            non_uniform_scale=False,
            open_boundary_edges=0,
            non_manifold_edges=0,
            cache_hit=False,
            cache_build_ms=1.0,
        ),
    )
    assert "[PrintGuard Debug: Scale & Mesh]" in dm.get_formatted_report(key, "scale")
    assert dm.get_formatted_report(key, "thickness") == ""
    assert "[PrintGuard Debug: Scale & Mesh]" in dm.get_formatted_report(key, "full")
