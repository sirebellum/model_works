"""Pure-numpy unit tests for thickening modes, Taubin smoothing, and region stack."""

from __future__ import annotations

import numpy as np

from printguard.core.deform import (
    RegionParams,
    compute_caution_taper_weights,
    compute_ledge_jump_mm,
    compute_region_displacement,
    count_flipped_faces,
    evaluate_region_stack,
    taubin_smooth_transition,
)
from printguard.core.mesh_cache import build_mesh_graph


def _make_closed_box(
    lx: float,
    ly: float,
    lz: float,
    nx: int = 5,
    ny: int = 5,
    nz: int = 3,
    x_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight subdivided box centered at (x_offset, 0, 0) using face grids."""
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    xs = np.linspace(-hx + x_offset, hx + x_offset, nx)
    ys = np.linspace(-hy, hy, ny)
    zs = np.linspace(-hz, hz, nz)

    # Generate unique surface vertices on an integer grid boundary
    coord_to_idx: dict[tuple[int, int, int], int] = {}
    verts_list: list[list[float]] = []

    def get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in coord_to_idx:
            coord_to_idx[key] = len(verts_list)
            verts_list.append([float(xs[ix]), float(ys[iy]), float(zs[iz])])
        return coord_to_idx[key]

    tris: list[list[int]] = []

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        tris.append([a, b, c])
        tris.append([a, c, d])

    # +Z and -Z faces
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            add_quad(
                get_v(ix, iy, nz - 1),
                get_v(ix + 1, iy, nz - 1),
                get_v(ix + 1, iy + 1, nz - 1),
                get_v(ix, iy + 1, nz - 1),
            )
            add_quad(
                get_v(ix, iy, 0),
                get_v(ix, iy + 1, 0),
                get_v(ix + 1, iy + 1, 0),
                get_v(ix + 1, iy, 0),
            )

    # +Y and -Y faces
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            add_quad(
                get_v(ix, ny - 1, iz),
                get_v(ix, ny - 1, iz + 1),
                get_v(ix + 1, ny - 1, iz + 1),
                get_v(ix + 1, ny - 1, iz),
            )
            add_quad(
                get_v(ix, 0, iz),
                get_v(ix + 1, 0, iz),
                get_v(ix + 1, 0, iz + 1),
                get_v(ix, 0, iz + 1),
            )

    # +X and -X faces
    for iy in range(ny - 1):
        for iz in range(nz - 1):
            add_quad(
                get_v(nx - 1, iy, iz),
                get_v(nx - 1, iy + 1, iz),
                get_v(nx - 1, iy + 1, iz + 1),
                get_v(nx - 1, iy, iz + 1),
            )
            add_quad(
                get_v(0, iy, iz),
                get_v(0, iy, iz + 1),
                get_v(0, iy + 1, iz + 1),
                get_v(0, iy + 1, iz),
            )

    return np.array(verts_list, dtype=np.float32), np.array(tris, dtype=np.int32)


def _signed_volume(verts: np.ndarray, tris: np.ndarray) -> float:
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def test_min_floor_thickens_thin_and_preserves_thick():
    """MIN_FLOOR raises 0.3 mm section to 1.0 mm while leaving 2.0 mm section untouched."""
    # Two parallel interior-like plates via simple vertex normals
    verts = np.array(
        [
            [0.0, 0.0, 0.15],
            [1.0, 0.0, 0.15],
            [0.0, 1.0, 0.15],
            [0.0, 0.0, -0.15],
            [1.0, 0.0, -0.15],
            [0.0, 1.0, -0.15],
            [5.0, 0.0, 1.0],
            [6.0, 0.0, 1.0],
            [5.0, 1.0, 1.0],
            [5.0, 0.0, -1.0],
            [6.0, 0.0, -1.0],
            [5.0, 1.0, -1.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 5, 4], [6, 7, 8], [9, 11, 10]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.array([0.3] * 6 + [2.0] * 6, dtype=np.float32)
    weights = np.ones(12, dtype=np.float32)

    params = RegionParams(thickness_mode="MIN_FLOOR", target_thickness_mm=1.0, smooth_iterations=0)
    disp = compute_region_displacement(graph, thickness, weights, params)
    deformed = verts + disp

    thin_z_span = float(np.max(deformed[:6, 2]) - np.min(deformed[:6, 2]))
    thick_z_span = float(np.max(deformed[6:, 2]) - np.min(deformed[6:, 2]))

    assert np.isclose(thin_z_span, 1.0, atol=1e-4)
    assert np.isclose(thick_z_span, 2.0, atol=1e-4)
    assert np.allclose(disp[6:], 0.0)


def test_additive_thickens_symmetrically():
    """ADDITIVE expands both opposing faces symmetrically by delta_thickness_mm * 0.5."""
    verts = np.array(
        [
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
            [0.0, 0.0, -0.2],
            [1.0, 0.0, -0.2],
            [0.0, 1.0, -0.2],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(6, 0.4, dtype=np.float32)
    weights = np.ones(6, dtype=np.float32)

    params = RegionParams(thickness_mode="ADDITIVE", delta_thickness_mm=0.6)
    disp = compute_region_displacement(graph, thickness, weights, params)
    deformed = verts + disp

    assert np.isclose(deformed[0, 2], 0.5, atol=1e-5)
    assert np.isclose(deformed[3, 2], -0.5, atol=1e-5)


def test_backface_weighted_favors_back_side():
    """BACKFACE_WEIGHTED puts most added mass on the back side while hitting target thickness."""
    verts = np.array(
        [
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
            [0.0, 0.0, -0.2],
            [1.0, 0.0, -0.2],
            [0.0, 1.0, -0.2],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(6, 0.4, dtype=np.float32)
    weights = np.ones(6, dtype=np.float32)

    params = RegionParams(
        thickness_mode="BACKFACE_WEIGHTED",
        target_thickness_mm=1.2,
        direction_bias="USER_PICKED",
        seed_normal=(0.0, 0.0, 1.0),
        backface_bias=0.85,
    )
    disp = compute_region_displacement(graph, thickness, weights, params)
    front_move = abs(float(disp[0, 2]))
    back_move = abs(float(disp[3, 2]))

    assert back_move > front_move * 8.0
    total_span = (0.2 + front_move) - (-0.2 - back_move)
    assert np.isclose(total_span, 1.2, atol=1e-4)


def test_edge_preserving_protects_sharp_blade_edge():
    """EDGE_PRESERVING thickens flat blade faces much more than sharp cutting-edge vertices."""
    # Diamond-profile sword blade segment: flat faces + sharp edge at x = +-1.0
    verts = np.array(
        [
            [0.0, 0.0, 0.15],   # 0: top spine (sharpish ridge)
            [0.0, 5.0, 0.15],   # 1: top spine
            [-0.5, 0.0, 0.10],  # 2: flat bevel face left
            [-0.5, 5.0, 0.10],  # 3: flat bevel face left
            [-1.0, 0.0, 0.0],   # 4: sharp cutting edge left
            [-1.0, 5.0, 0.0],   # 5: sharp cutting edge left
            [0.0, 0.0, -0.15],  # 6: bottom spine
            [0.0, 5.0, -0.15],  # 7: bottom spine
            [-0.5, 0.0, -0.10], # 8: bottom bevel face left
            [-0.5, 5.0, -0.10], # 9: bottom bevel face left
        ],
        dtype=np.float32,
    )
    # Build two flat-ish bevel faces meeting sharply at edge (4, 5)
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
    weights = np.ones(len(verts), dtype=np.float32)

    params = RegionParams(
        thickness_mode="EDGE_PRESERVING",
        target_thickness_mm=1.0,
        edge_preserve_strength=1.0,
    )
    disp = compute_region_displacement(graph, thickness, weights, params)
    flat_face_disp = float(np.linalg.norm(disp[2]))
    sharp_edge_disp = float(np.linalg.norm(disp[4]))

    assert flat_face_disp > sharp_edge_disp * 5.0


def test_taubin_smoothing_preserves_volume():
    """Taubin transition smoothing softens step bumps without collapsing closed-mesh volume."""
    verts, tris = _make_closed_box(6.0, 6.0, 2.0, nx=9, ny=9, nz=5)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    vol_before = _signed_volume(verts, tris)

    weights = np.clip((verts[:, 0] + 1.5) / 3.0, 0.0, 1.0).astype(np.float32)
    bumped = verts.copy()
    bumped[:, 2] += 0.3 * weights * np.sign(verts[:, 2])

    vol_bumped = _signed_volume(bumped, tris)
    smoothed = taubin_smooth_transition(bumped, graph, weights, iterations=6)
    vol_smoothed = _signed_volume(smoothed, tris)

    assert vol_before > 0.0
    assert abs(vol_smoothed - vol_bumped) / vol_bumped < 0.03


def test_evaluate_region_stack_toggle_off_restores_baseline():
    """Disabling a region in the stack deterministically restores exact baseline vertices."""
    verts, tris = _make_closed_box(4.0, 4.0, 0.4, nx=5, ny=5, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(len(verts), 0.4, dtype=np.float32)

    reg_on = RegionParams(
        enabled=True,
        seed_vertices=[0],
        spread_mm=10.0,
        falloff_mm=2.0,
        thickness_mode="MIN_FLOOR",
        target_thickness_mm=1.2,
    )
    deformed_on, _, stats_on = evaluate_region_stack(graph, thickness, [reg_on])
    assert np.max(np.linalg.norm(deformed_on - verts, axis=1)) > 0.3
    assert stats_on[0]["min_after_mm"] > 1.0

    reg_off = RegionParams(
        enabled=False,
        seed_vertices=[0],
        spread_mm=10.0,
        falloff_mm=2.0,
        thickness_mode="MIN_FLOOR",
        target_thickness_mm=1.2,
    )
    deformed_off, _, _ = evaluate_region_stack(graph, thickness, [reg_off])
    assert np.allclose(deformed_off, verts)


def test_backface_ao_and_flip_override():
    """BACKFACE_WEIGHTED honors ao_openness and flip_backface_side reverses the favored side."""
    verts = np.array(
        [
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
            [0.0, 0.0, -0.2],
            [1.0, 0.0, -0.2],
            [0.0, 1.0, -0.2],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(6, 0.4, dtype=np.float32)
    weights = np.ones(6, dtype=np.float32)
    # Front (+Z) is open (1.0), Back (-Z) is occluded (0.05)
    ao = np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05], dtype=np.float32)

    p_normal = RegionParams(
        thickness_mode="BACKFACE_WEIGHTED",
        target_thickness_mm=1.2,
        direction_bias="AUTO_INTERIOR",
        backface_bias=0.85,
        flip_backface_side=False,
    )
    m_norm: dict[str, object] = {}
    disp_norm = compute_region_displacement(
        graph, thickness, weights, p_normal, ao_openness=ao, metrics_out=m_norm
    )
    assert abs(float(disp_norm[3, 2])) > abs(float(disp_norm[0, 2])) * 3.0
    assert float(m_norm["backface_ratio"]) > 3.0

    p_flip = RegionParams(
        thickness_mode="BACKFACE_WEIGHTED",
        target_thickness_mm=1.2,
        direction_bias="AUTO_INTERIOR",
        backface_bias=0.85,
        flip_backface_side=True,
    )
    disp_flip = compute_region_displacement(graph, thickness, weights, p_flip, ao_openness=ao)
    assert abs(float(disp_flip[0, 2])) > abs(float(disp_flip[3, 2])) * 3.0


def test_taubin_reduces_ledge_jump_and_detects_flipped_faces():
    """Taubin smoothing reduces transition ledge jump; count_flipped_faces catches folds."""
    # Flat subdivided sheet along XY with a sharp step bump in Z across x == 0
    nx, ny = 15, 7
    xs = np.linspace(-7.0, 7.0, nx, dtype=np.float32)
    ys = np.linspace(-3.0, 3.0, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx).ravel()], axis=1)
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    tris_arr = np.array(tris, dtype=np.int32)
    graph = build_mesh_graph(verts, tris_arr, local_to_mm=1.0)

    weights = np.clip(1.0 - np.maximum(verts[:, 0] - 0.5, 0.0) / 3.0, 0.0, 1.0).astype(np.float32)
    # Create an abrupt thickness-threshold step ledge at x == 0.5 inside the falloff band
    bumped = verts.copy()
    bumped[:, 2] += np.where(verts[:, 0] <= 0.5, 0.6, 0.0).astype(np.float32)

    ledge_before = compute_ledge_jump_mm(graph, verts, bumped, weights)
    s_metrics: dict[str, object] = {}
    smoothed = taubin_smooth_transition(
        bumped, graph, weights, iterations=4, base_verts=verts, metrics_out=s_metrics
    )
    ledge_after = compute_ledge_jump_mm(graph, verts, smoothed, weights)
    assert ledge_after < ledge_before
    assert float(s_metrics["smooth_vol_retain_pct"]) > 90.0

    # Deliberately over-invert a closed box to trigger flipped faces
    b_verts, b_tris = _make_closed_box(4.0, 4.0, 2.0, nx=5, ny=5, nz=3)
    b_graph = build_mesh_graph(b_verts, b_tris, local_to_mm=1.0)
    inverted = b_verts.copy()
    inverted[:, 2] = -b_verts[:, 2] * 2.0
    assert count_flipped_faces(b_graph, inverted) > 0


def test_multi_region_overlap_and_miter_clamp():
    """Multi-region stack reports overlapping vertices and sharp-corner miter clamping."""
    # Sharp 20-deg wedge (dihedral ~ 160 deg > 95 deg) for miter clamp verification
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [2.0, 0.0, 0.35],
            [2.0, 4.0, 0.35],
            [2.0, 0.0, -0.35],
            [2.0, 4.0, -0.35],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 3],
            [0, 3, 1],
            [0, 1, 5],
            [0, 5, 4],
        ],
        dtype=np.int32,
    )
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(len(verts), 0.3, dtype=np.float32)

    r1 = RegionParams(
        name="R1",
        seed_vertices=[0],
        spread_mm=10.0,
        falloff_mm=1.0,
        thickness_mode="MIN_FLOOR",
        target_thickness_mm=1.2,
        miter_clamp=1.0,
    )
    r2 = RegionParams(
        name="R2",
        seed_vertices=[2],
        spread_mm=10.0,
        falloff_mm=1.0,
        thickness_mode="ADDITIVE",
        delta_thickness_mm=0.3,
    )
    diag: dict[str, object] = {}
    evaluate_region_stack(graph, thickness, [r1, r2], diagnostics_out=diag)
    eval_rep = diag["stack_report"]
    assert eval_rep.enabled_region_count == 2
    assert eval_rep.overlapping_verts > 0
    assert eval_rep.region_reports[0].clamp_activations > 0


def test_slope_envelope_eliminates_hotdog_bun_rim_cleft():
    """Slope envelope lifts false-thick rim vertices smoothly and expands selection weights."""
    verts, tris = _make_closed_box(8.0, 8.0, 0.3, nx=9, ny=9, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    # Outer rim verts (|x|==4 or |y|==4 or |z|<0.14) have false-thick 5.0 mm lengthwise rays;
    # flat faces (|z|>0.14 inside rim) have thin 0.3 mm measurements.
    is_rim = (
        (np.abs(np.abs(verts[:, 0]) - 4.0) < 1e-4)
        | (np.abs(np.abs(verts[:, 1]) - 4.0) < 1e-4)
        | (np.abs(verts[:, 2]) < 0.14)
    )
    thickness = np.where(is_rim, 5.0, 0.3).astype(np.float32)

    # Seed only flat thin interior with narrow spread (< edge distance)
    center_face_v = int(np.argmin(verts[:, 0] ** 2 + verts[:, 1] ** 2 + (verts[:, 2] - 0.15) ** 2))
    raw_weights = np.where(is_rim, 0.0, 1.0).astype(np.float32)

    reg = RegionParams(
        name="RimBridge",
        seed_vertices=[center_face_v],
        spread_mm=1.0,
        falloff_mm=0.5,
        thickness_mode="MIN_FLOOR",
        target_thickness_mm=1.6,
        smooth_iterations=2,
    )
    diag: dict[str, object] = {}
    deformed, per_weights, _ = evaluate_region_stack(
        graph,
        thickness,
        [reg],
        precomputed_weights=[raw_weights],
        diagnostics_out=diag,
    )

    disp_mag = np.linalg.norm(deformed - verts, axis=1)
    face_disp = float(np.median(disp_mag[~is_rim]))
    rim_disp = float(np.median(disp_mag[is_rim]))
    assert rim_disp > 0.5 * face_disp, "False-thick rim must lift smoothly without a cleft"

    # Slope across any connected edge stays bounded by the 1-Lipschitz envelope + C1 smooth
    max_edge_jump = float(np.max(np.abs(disp_mag[graph.edge_src] - disp_mag[graph.indices])))
    assert max_edge_jump < 0.55, f"Expected smooth slope transition, got {max_edge_jump:.3f} mm"
    assert int(np.sum(per_weights[0] > 0.01)) > int(np.sum(raw_weights > 0.01))
    assert count_flipped_faces(graph, deformed) == 0


def test_thickness_threshold_excludes_bow_while_thickening_bowstring():
    """Threshold filter thickens thin bowstring (0.25 mm) while leaving bow (0.85 mm) untouched."""
    verts, tris = _make_closed_box(10.0, 2.0, 0.25, nx=11, ny=3, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    # Left half (x < 0): 0.25 mm bowstring; Right half (x >= 0): 0.85 mm bow limb
    string_mask = verts[:, 0] < -1e-4
    bow_mask = ~string_mask
    thickness = np.where(string_mask, 0.25, 0.85).astype(np.float32)
    full_weights = np.ones(verts.shape[0], dtype=np.float32)

    # 1. With threshold OFF, 0.85 mm bow limb is also thickened toward 1.2 mm target
    reg_off = RegionParams(
        name="NoThresh",
        seed_vertices=[0],
        spread_mm=20.0,
        falloff_mm=1.0,
        thickness_mode="MIN_FLOOR",
        target_thickness_mm=1.2,
        thicken_threshold_enabled=False,
        thicken_threshold_mm=0.50,
    )
    def_off, _, _ = evaluate_region_stack(
        graph, thickness, [reg_off], precomputed_weights=[full_weights]
    )
    bow_disp_off = np.linalg.norm(def_off[bow_mask] - verts[bow_mask], axis=1)
    assert float(np.mean(bow_disp_off)) > 0.10

    # 2. With threshold ON (max 0.50 mm), bow limb has strictly 0 displacement across all 4 modes
    for mode in ("MIN_FLOOR", "ADDITIVE", "BACKFACE_WEIGHTED", "EDGE_PRESERVING"):
        reg_on = RegionParams(
            name=f"Thresh_{mode}",
            seed_vertices=[0],
            spread_mm=20.0,
            falloff_mm=1.0,
            thickness_mode=mode,
            target_thickness_mm=1.2,
            delta_thickness_mm=0.5,
            smooth_iterations=3,
            thicken_threshold_enabled=True,
            thicken_threshold_mm=0.50,
        )
        def_on, per_w, _ = evaluate_region_stack(
            graph, thickness, [reg_on], precomputed_weights=[full_weights]
        )
        bow_disp_on = np.linalg.norm(def_on[bow_mask] - verts[bow_mask], axis=1)
        string_disp_on = np.linalg.norm(def_on[string_mask] - verts[string_mask], axis=1)
        assert float(np.max(bow_disp_on)) < 1e-6, (
            f"{mode}: expected 0 displacement on bow above threshold, got {np.max(bow_disp_on)}"
        )
        assert float(np.max(per_w[0][bow_mask])) == 0.0
        assert float(np.mean(string_disp_on)) > 0.15, f"{mode}: bowstring should thicken"


def test_caution_taper_weights_curves_and_span():
    """Caution taper curves satisfy boundary conditions, midpoint ordering, and span."""
    thick = np.array([0.40, 0.70, 0.90, 1.10, 1.50], dtype=np.float32)

    w_off, end_off = compute_caution_taper_weights(
        thick, danger_mm=0.7, safe_mm=1.1, enabled=False
    )
    assert np.allclose(w_off, 1.0)
    assert np.isclose(end_off, 1.1)

    midpoints: dict[str, float] = {}
    for curve in ("SMOOTHSTEP", "LINEAR", "EASE_OUT", "EASE_IN"):
        w, end_mm = compute_caution_taper_weights(
            thick, danger_mm=0.7, safe_mm=1.1, enabled=True, curve=curve, span=1.0
        )
        assert np.isclose(end_mm, 1.1)
        assert np.allclose(w[:2], 1.0), f"{curve}: Danger and <=danger_mm must be 1.0"
        assert np.allclose(w[3:], 0.0), f"{curve}: >=safe_mm must be 0.0"
        assert 0.0 < float(w[2]) < 1.0
        midpoints[curve] = float(w[2])

    assert midpoints["EASE_OUT"] > midpoints["SMOOTHSTEP"] > midpoints["EASE_IN"]
    assert np.isclose(midpoints["SMOOTHSTEP"], 0.5, atol=1e-4)
    assert np.isclose(midpoints["LINEAR"], 0.5, atol=1e-4)

    # Half span ends taper at 0.7 + 0.5 * (1.1 - 0.7) = 0.9 mm
    w_half, end_half = compute_caution_taper_weights(
        thick, danger_mm=0.7, safe_mm=1.1, enabled=True, curve="LINEAR", span=0.5
    )
    assert np.isclose(end_half, 0.9)
    assert np.isclose(w_half[1], 1.0)
    assert np.allclose(w_half[2:], 0.0)


def test_caution_taper_smooth_transition_across_modes():
    """Caution taper smoothly attenuates thickening from Danger through Caution to Safe."""
    verts, tris = _make_closed_box(12.0, 2.0, 0.35, nx=13, ny=3, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    # Ramp baseline wall thickness across X:
    # Danger (<0.7): x < -2 -> 0.35 mm
    # Caution (0.7..1.1): -2 <= x <= 2 -> linear 0.75..1.05 mm
    # Safe (>=1.1): x > 2 -> 1.50 mm
    xs = verts[:, 0]
    danger_m = xs < -2.0 - 1e-4
    caution_m = (xs >= -2.0 - 1e-4) & (xs <= 2.0 + 1e-4)
    safe_m = xs > 2.0 + 1e-4
    caution_u = np.clip((xs - (-2.0)) / 4.0, 0.0, 1.0)
    thickness = np.where(
        danger_m,
        0.35,
        np.where(caution_m, 0.75 + 0.30 * caution_u, 1.50),
    ).astype(np.float32)

    full_w = np.ones(verts.shape[0], dtype=np.float32)
    for mode in ("MIN_FLOOR", "ADDITIVE", "BACKFACE_WEIGHTED", "EDGE_PRESERVING"):
        reg = RegionParams(
            name=f"Taper_{mode}",
            seed_vertices=[0],
            spread_mm=30.0,
            falloff_mm=1.0,
            thickness_mode=mode,
            target_thickness_mm=1.4,
            delta_thickness_mm=0.5,
            smooth_iterations=2,
            caution_taper_enabled=True,
            caution_taper_curve="SMOOTHSTEP",
            caution_taper_span=1.0,
            caution_danger_mm=0.7,
            caution_safe_mm=1.1,
        )
        deformed, per_w, _ = evaluate_region_stack(
            graph, thickness, [reg], precomputed_weights=[full_w]
        )
        disp = np.linalg.norm(deformed - verts, axis=1)
        d_mean = float(np.mean(disp[danger_m]))
        c_early = float(np.mean(disp[caution_m & (xs < -0.5)]))
        c_late = float(np.mean(disp[caution_m & (xs > 0.5)]))
        s_max = float(np.max(disp[safe_m]))

        assert d_mean > 0.15, f"{mode}: Danger zone should thicken"
        assert d_mean > c_early > c_late > 0.0, (
            f"{mode}: expected monotonic taper across Caution zone, "
            f"got danger={d_mean:.3f}, early={c_early:.3f}, late={c_late:.3f}"
        )
        assert s_max < 1e-6, f"{mode}: Safe zone should have 0 displacement, got {s_max}"
        assert float(np.max(per_w[0][safe_m])) == 0.0
        assert count_flipped_faces(graph, deformed) == 0


def test_caution_taper_curves_and_span_visible_at_default_safe_target():
    """Caution taper curves and span produce distinct, non-trivial lifts at default target=safe."""
    verts, tris = _make_closed_box(12.0, 2.0, 0.35, nx=49, ny=5, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    xs = verts[:, 0]
    top = verts[:, 2] > 0.1
    t_ramp = np.where(
        xs < -2.0,
        0.35,
        np.where(xs <= 2.0, 0.70 + 0.40 * (xs + 2.0) / 4.0, 1.50),
    ).astype(np.float32)
    safe_m = top & (xs > 2.25)
    mid_m = top & (xs >= -0.25) & (xs <= 0.25)
    full_w = np.ones(verts.shape[0], dtype=np.float32)

    mid_disps: dict[str, float] = {}
    for curve in ("EASE_OUT", "SMOOTHSTEP", "EASE_IN"):
        reg = RegionParams(
            name=f"DefaultSafe_{curve}",
            seed_vertices=[0],
            spread_mm=30.0,
            falloff_mm=1.0,
            thickness_mode="MIN_FLOOR",
            target_thickness_mm=1.1,
            smooth_iterations=2,
            caution_taper_enabled=True,
            caution_taper_curve=curve,
            caution_taper_span=1.0,
            caution_danger_mm=0.7,
            caution_safe_mm=1.1,
        )
        deformed, _, _ = evaluate_region_stack(
            graph, t_ramp, [reg], precomputed_weights=[full_w]
        )
        disp = np.linalg.norm(deformed - verts, axis=1)
        mid_disps[curve] = float(np.mean(disp[mid_m]))
        assert float(np.max(disp[safe_m])) < 1e-6
        assert count_flipped_faces(graph, deformed) == 0

    assert mid_disps["SMOOTHSTEP"] >= 0.08
    assert mid_disps["EASE_OUT"] > mid_disps["SMOOTHSTEP"] > mid_disps["EASE_IN"]
    assert (mid_disps["EASE_OUT"] - mid_disps["EASE_IN"]) >= 0.06

    # Narrow span stops thickening well before Safe, producing much less mid-to-late Caution lift
    late_m = top & (xs >= 0.50) & (xs <= 1.50)
    span_disps: dict[float, float] = {}
    for sp in (0.35, 1.0):
        reg_sp = RegionParams(
            name=f"Span_{sp}",
            seed_vertices=[0],
            spread_mm=30.0,
            falloff_mm=1.0,
            thickness_mode="MIN_FLOOR",
            target_thickness_mm=1.1,
            smooth_iterations=2,
            caution_taper_enabled=True,
            caution_taper_curve="SMOOTHSTEP",
            caution_taper_span=sp,
            caution_danger_mm=0.7,
            caution_safe_mm=1.1,
        )
        def_sp, _, _ = evaluate_region_stack(
            graph, t_ramp, [reg_sp], precomputed_weights=[full_w]
        )
        disp_sp = np.linalg.norm(def_sp - verts, axis=1)
        span_disps[sp] = float(np.mean(disp_sp[late_m]))
        assert float(np.max(disp_sp[top & (t_ramp >= 0.7 + sp * 0.4 + 1e-4)])) < 1e-6
    assert span_disps[1.0] > span_disps[0.35] + 0.02


def test_transition_smooth_iterations_monotonically_reduce_ledge_jump():
    """Increasing smooth_iterations progressively lowers transition ledge jump without flips."""
    verts, tris = _make_closed_box(12.0, 2.0, 0.35, nx=49, ny=5, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    xs = verts[:, 0]
    top = verts[:, 2] > 0.1
    t_step = np.where(xs < -1.0, 0.35, np.where(xs <= 2.0, 0.90, 1.50)).astype(np.float32)
    danger_core = top & (xs < -2.5)
    safe_m = top & (xs > 2.25)
    full_w = np.ones(verts.shape[0], dtype=np.float32)

    for taper_on, thresh_on in ((True, False), (False, True)):
        ledges: list[float] = []
        for iters in (0, 4, 16):
            reg = RegionParams(
                name=f"Smooth_{iters}",
                seed_vertices=[0],
                spread_mm=30.0,
                falloff_mm=1.0,
                thickness_mode="MIN_FLOOR",
                target_thickness_mm=1.1,
                smooth_iterations=iters,
                thicken_threshold_enabled=thresh_on,
                thicken_threshold_mm=0.7,
                caution_taper_enabled=taper_on,
                caution_taper_curve="SMOOTHSTEP",
                caution_taper_span=1.0,
                caution_danger_mm=0.7,
                caution_safe_mm=1.1,
            )
            deformed, per_w, _ = evaluate_region_stack(
                graph, t_step, [reg], precomputed_weights=[full_w]
            )
            disp = np.linalg.norm(deformed - verts, axis=1)
            above_m = safe_m if taper_on else (top & (xs > -0.9))
            assert float(np.mean(disp[danger_core])) > 0.30
            assert float(np.max(disp[above_m])) < 1e-6
            assert count_flipped_faces(graph, deformed) == 0
            ledges.append(compute_ledge_jump_mm(graph, verts, deformed, per_w[0]))

        assert ledges[0] > ledges[1] > ledges[2], (
            f"Expected strictly decreasing ledge jump across iterations (0,4,16), got {ledges}"
        )
        assert ledges[2] < ledges[0] * 0.65, (
            f"Expected strong smoothing reduction at 16 iters, "
            f"got {ledges[0]:.4f} -> {ledges[2]:.4f}"
        )
