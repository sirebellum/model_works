"""Pure-numpy unit tests for surface-crawling geodesic distance, crease barriers, and falloff."""

from __future__ import annotations

import numpy as np

from printguard.core.geodesic import (
    build_selection_geodesic_report,
    compute_falloff_weights,
    compute_geodesic_distances,
    evaluate_selection_history,
    flood_thin_region,
)
from printguard.core.mesh_cache import build_mesh_graph


def _make_grid_mesh(
    nx: int = 11,
    ny: int = 11,
    size_x: float = 10.0,
    size_y: float = 10.0,
    z_offset: float = 0.0,
    vert_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, size_x, nx, dtype=np.float32)
    ys = np.linspace(0.0, size_y, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.full_like(gx, z_offset)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = vert_offset + i * ny + j
            v10 = vert_offset + (i + 1) * ny + j
            v01 = vert_offset + i * ny + (j + 1)
            v11 = vert_offset + (i + 1) * ny + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return verts, np.array(tris, dtype=np.int32)


def _make_l_bend_mesh(
    nx_a: int = 6,
    nz_b: int = 6,
    ny: int = 5,
    step_mm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 90-degree L-bend mesh: Leg A on z=0 (x=0..L), Leg B on x=L (z=0..H)."""
    verts = []
    # Profile points in (x, z)
    profile: list[tuple[float, float]] = []
    for i in range(nx_a):
        profile.append((i * step_mm, 0.0))
    bend_x = (nx_a - 1) * step_mm
    for k in range(1, nz_b):
        profile.append((bend_x, k * step_mm))

    for px, pz in profile:
        for j in range(ny):
            verts.append([px, j * step_mm, pz])
    verts_arr = np.array(verts, dtype=np.float32)

    n_prof = len(profile)
    tris = []
    for i in range(n_prof - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return verts_arr, np.array(tris, dtype=np.int32), verts_arr[:, 2]


def test_parallel_sheets_zero_bleed():
    """Geodesic spread on one sheet must never bleed across air onto a 0.5 mm parallel sheet."""
    v1, t1 = _make_grid_mesh(nx=11, ny=11, size_x=10.0, size_y=10.0, z_offset=0.0, vert_offset=0)
    v2, t2 = _make_grid_mesh(
        nx=11, ny=11, size_x=10.0, size_y=10.0, z_offset=0.5, vert_offset=len(v1)
    )
    verts = np.vstack([v1, v2])
    tris = np.vstack([t1, t2])
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    # Seed at center of sheet 1
    seed = 5 * 11 + 5
    dists = compute_geodesic_distances(graph, [seed], max_radius_mm=6.0)
    weights = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=2.0)

    sheet1_weights = weights[: len(v1)]
    sheet2_weights = weights[len(v1) :]

    assert np.sum(sheet1_weights > 0.5) >= 15
    assert np.sum(sheet1_weights > 0.0) > 20
    assert np.all(sheet2_weights == 0.0)
    assert np.all(np.isinf(dists[len(v1) :]))


def test_crease_barrier_blocks_90_deg_bend():
    """Crease barrier at 60 deg stops propagation at a 90 deg bend."""
    verts, tris, z_coords = _make_l_bend_mesh(nx_a=6, nz_b=6, ny=5, step_mm=1.0)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    # Seed at x=0, y=2, z=0 on Leg A
    seed = 2
    dists_blocked = compute_geodesic_distances(
        graph, [seed], max_radius_mm=20.0, crease_stop_enabled=True, crease_angle_deg=60.0
    )
    # No vertex strictly on Leg B (z > 0.1) should be reached
    assert np.all(np.isinf(dists_blocked[z_coords > 0.1]))
    # Leg A vertices should be reached
    assert np.all(np.isfinite(dists_blocked[z_coords < 0.01]))

    # Without crease barrier, Leg B vertices are reached
    dists_free = compute_geodesic_distances(
        graph, [seed], max_radius_mm=20.0, crease_stop_enabled=False
    )
    assert np.all(np.isfinite(dists_free[z_coords > 0.1]))


def test_smooth_curve_not_blocked_by_crease_barrier():
    """Smooth quarter-cylinder curvature (5 deg/step) must not be blocked by a 45 deg barrier."""
    n_arc = 19  # 18 segments * 5 deg = 90 deg total bend
    ny = 5
    r = 10.0
    verts = []
    for i in range(n_arc):
        ang = np.deg2rad(i * 5.0)
        for j in range(ny):
            verts.append([r * np.cos(ang), float(j), r * np.sin(ang)])
    verts_arr = np.array(verts, dtype=np.float32)

    tris = []
    for i in range(n_arc - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    graph = build_mesh_graph(verts_arr, np.array(tris, dtype=np.int32), local_to_mm=1.0)

    dists = compute_geodesic_distances(
        graph, [2], max_radius_mm=50.0, crease_stop_enabled=True, crease_angle_deg=45.0
    )
    assert np.all(np.isfinite(dists))


def test_smoothstep_falloff_bounds_and_shape():
    """Inward falloff stays bounded by spread_mm and shapes the center-to-edge gradient."""
    dists = np.array([0.0, 2.0, 3.0, 4.0, 5.0, 10.0, np.inf], dtype=np.float32)
    w = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=2.0)

    assert np.all((w >= 0.0) & (w <= 1.0))
    assert np.isclose(w[0], 1.0)
    assert np.isclose(w[1], 1.0)
    assert np.isclose(w[2], 0.5, atol=1e-5)
    assert np.isclose(w[3], 0.0)
    assert np.isclose(w[4], 0.0)
    assert np.isclose(w[5], 0.0)
    assert np.isclose(w[6], 0.0)

    # Zero falloff acts as a crisp step at spread_mm
    w_step = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=0.0)
    assert np.allclose(w_step, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    # Increasing falloff_mm (0 -> 2 -> 4 -> 8) never expands past spread_mm=4 and steepens gradient
    w_2 = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=2.0)
    w_4 = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=4.0)
    w_8 = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=8.0)
    for w_k in (w_step, w_2, w_4, w_8):
        assert np.all(w_k[dists > 4.0] == 0.0)
    assert w_step[1] >= w_2[1] > w_4[1] > w_8[1] > 0.0
    assert np.isclose(w_4[1], 0.5, atol=1e-5)
    assert np.isclose(w_8[1], 0.25, atol=1e-5)


def test_flood_thin_region_stops_at_thick_boundary():
    """Smart thin flood-fill collects connected thin vertices and stops at thick walls."""
    verts, tris = _make_grid_mesh(nx=10, ny=5, size_x=9.0, size_y=4.0)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)

    thickness = np.where(verts[:, 0] < 4.5, 0.4, 2.0).astype(np.float32)
    flooded = flood_thin_region(graph, start_vertex=2, thickness_mm=thickness, threshold_mm=1.1)
    assert len(flooded) == 5 * 5
    assert all(verts[v, 0] < 4.5 for v in flooded)


def test_crease_telemetry_and_flood_stop_reasons():
    """Crease barrier records blocked_edges and flood_thin_region records all stop reasons."""
    verts, tris, z_coords = _make_l_bend_mesh(nx_a=6, nz_b=6, ny=5, step_mm=1.0)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    geo_stats: dict[str, object] = {}
    dists = compute_geodesic_distances(
        graph,
        [2],
        max_radius_mm=20.0,
        crease_stop_enabled=True,
        crease_angle_deg=60.0,
        stats_out=geo_stats,
    )
    assert int(geo_stats["blocked_edges"]) > 0
    weights = compute_falloff_weights(dists, spread_mm=10.0, falloff_mm=2.0)
    sel_rep = build_selection_geodesic_report(
        graph,
        "L_Bend",
        1,
        dists,
        weights,
        spread_mm=10.0,
        falloff_mm=2.0,
        crease_stop_enabled=True,
        crease_angle_deg=60.0,
        blocked_edges=int(geo_stats["blocked_edges"]),
    )
    assert sel_rep.blocked_edges > 0
    assert sel_rep.boundary_dihedral_max >= 60.0

    # Flood stop reasons: crease + thickness + cap
    thick = np.where(verts[:, 0] < 3.5, 0.3, 2.0).astype(np.float32)
    sc_stats: dict[str, int] = {}
    flood_thin_region(
        graph,
        start_vertex=2,
        thickness_mm=thick,
        threshold_mm=1.0,
        max_radius_mm=20.0,
        crease_stop_enabled=True,
        crease_angle_deg=60.0,
        stats_out=sc_stats,
    )
    assert sc_stats["stop_thickness_exceeded"] > 0

    cap_stats: dict[str, int] = {}
    capped = flood_thin_region(
        graph,
        start_vertex=2,
        thickness_mm=np.full(len(verts), 0.3, dtype=np.float32),
        threshold_mm=1.0,
        max_radius_mm=50.0,
        crease_stop_enabled=True,
        crease_angle_deg=60.0,
        max_verts=6,
        stats_out=cap_stats,
    )
    assert len(capped) == 6
    assert cap_stats["stop_cap_reached"] > 0


def test_evaluate_selection_history_retroactively_applies_crease_and_spread():
    """History replay applies Crease Barrier and Spread/Falloff to EVERY selection."""
    v1, t1, z1 = _make_l_bend_mesh(nx_a=6, nz_b=6, ny=5, step_mm=1.0)
    v2, t2, z2 = _make_l_bend_mesh(nx_a=6, nz_b=6, ny=5, step_mm=1.0)
    v2 = v2.copy()
    v2[:, 1] += 20.0
    t2 = t2 + len(v1)

    verts = np.vstack([v1, v2])
    tris = np.vstack([t1, t2])
    z_all = np.concatenate([z1, z2])
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(len(verts), 0.35, dtype=np.float32)

    # First selection on Tab 1 (leg A, vertex 2); Second selection on Tab 2 (leg A, len(v1) + 2)
    tab1_mask = np.arange(len(verts)) < len(v1)
    tab2_mask = ~tab1_mask
    vert_arm_mask = z_all > 0.5

    history = [
        {"op": "ADD", "vertex": 2, "smart_click": True, "flood_limit": "DANGER"},
        {"op": "ADD", "vertex": len(v1) + 2, "smart_click": True, "flood_limit": "DANGER"},
    ]

    # With Crease Barrier OFF, both Tab 1 and Tab 2 flood across their 90-deg bends
    seeds_open = evaluate_selection_history(
        graph,
        thickness,
        history,
        spread_mm=4.0,
        falloff_mm=1.5,
        crease_stop_enabled=False,
        crease_angle_deg=45.0,
    )
    open_set = set(seeds_open)
    assert any(v in open_set for v in np.flatnonzero(tab1_mask & vert_arm_mask))
    assert any(v in open_set for v in np.flatnonzero(tab2_mask & vert_arm_mask))

    # Turning Crease Barrier ON retroactively stops BOTH Selection 1 and Selection 2
    seeds_creased = evaluate_selection_history(
        graph,
        thickness,
        history,
        spread_mm=4.0,
        falloff_mm=1.5,
        crease_stop_enabled=True,
        crease_angle_deg=45.0,
    )
    creased_set = set(seeds_creased)
    assert any(v in creased_set for v in np.flatnonzero(tab1_mask & ~vert_arm_mask))
    assert any(v in creased_set for v in np.flatnonzero(tab2_mask & ~vert_arm_mask))
    assert not any(v in creased_set for v in np.flatnonzero(tab1_mask & vert_arm_mask))
    assert not any(v in creased_set for v in np.flatnonzero(tab2_mask & vert_arm_mask))

    # Full spread+falloff geodesic propagation from guarded crease seeds still blocks both arms
    dists_creased = compute_geodesic_distances(
        graph,
        seeds_creased,
        max_radius_mm=6.0,
        crease_stop_enabled=True,
        crease_angle_deg=45.0,
    )
    w_creased = compute_falloff_weights(dists_creased, spread_mm=4.0, falloff_mm=2.0)
    assert float(np.max(w_creased[vert_arm_mask])) == 0.0

    # Turning Crease Barrier back OFF restores BOTH vertical arms
    seeds_reopen = evaluate_selection_history(
        graph,
        thickness,
        history,
        spread_mm=4.0,
        falloff_mm=1.5,
        crease_stop_enabled=False,
        crease_angle_deg=45.0,
    )
    assert seeds_reopen == seeds_open

    # Non-smart REMOVE replay responds retroactively to spread_mm + falloff_mm changes
    rem_hist = [
        {"op": "SEED_SET", "vertices": list(range(len(v1)))},
        {"op": "REMOVE", "vertex": 2, "smart_click": False, "flood_limit": "DANGER"},
    ]
    rem_small = evaluate_selection_history(
        graph, thickness, rem_hist, spread_mm=0.5, falloff_mm=0.5
    )
    rem_large = evaluate_selection_history(
        graph, thickness, rem_hist, spread_mm=4.0, falloff_mm=2.0
    )
    assert len(rem_large) < len(rem_small)


def test_geodesic_falloff_zero_spread_zero_isolated_and_nan_thickness():
    """Test falloff_mm==0, spread_mm==0, isolated verts, and NaN thickness in flood."""
    from printguard.core.geodesic import compute_falloff_weights

    # 1. falloff_mm == 0 and spread_mm == 0
    dists = np.array([0.0, 0.5, 1.0, 1.5, np.inf], dtype=np.float32)
    w0 = compute_falloff_weights(dists, spread_mm=0.0, falloff_mm=0.0)
    assert np.allclose(w0, [1.0, 0.0, 0.0, 0.0, 0.0])

    # 2. Isolated vertex and single-vertex seed
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [9.0, 9.0, 9.0]],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    gd = compute_geodesic_distances(graph, [0], max_radius_mm=5.0)
    assert gd[0] == 0.0 and np.isinf(gd[3])

    # 3. NaN thickness stops Smart-Click flood instead of flooding as thin
    thick = np.array([0.3, np.nan, 0.3, 0.3], dtype=np.float32)
    stats: dict[str, int] = {}
    flooded = flood_thin_region(graph, 0, thick, threshold_mm=0.7, stats_out=stats)
    assert 1 not in flooded
    assert 0 in flooded and 2 in flooded
    assert stats["stop_thickness_exceeded"] >= 1

    # NaN at start_vertex returns only [start_vertex]
    assert flood_thin_region(graph, 1, thick, threshold_mm=0.7) == [1]


def test_beveled_crease_barrier_blocks_sculpted_bend_and_passes_smooth_curve():
    """Sculpted 90-deg bevels (each edge 18 deg < 55 deg) are still blocked by Crease Barrier."""
    # Build Leg A (x in [-4, 0], z=0) -> 5 tiny bevel steps (18 deg each over 0.25 mm total) ->
    # Leg B (x=0.25..., z up to 4.0)
    ny = 5
    profile: list[tuple[float, float]] = [(-4.0 + i * 0.5, 0.0) for i in range(9)]  # ends at (0, 0)
    # 5 bevel segments summing to 90 deg, total arc ~0.25 mm (0.05 mm per step)
    cx, cz = 0.0, 0.0
    step_len = 0.05
    for k in range(1, 6):
        ang = np.deg2rad(k * 18.0)
        cx += step_len * np.cos(ang)
        cz += step_len * np.sin(ang)
        profile.append((float(cx), float(cz)))
    for i in range(1, 9):
        profile.append((float(cx), float(cz + i * 0.5)))

    n_prof = len(profile)
    verts = np.array(
        [[px, float(y), pz] for (px, pz) in profile for y in range(ny)], dtype=np.float32
    )
    tris = []
    for i in range(n_prof - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    graph = build_mesh_graph(verts, np.array(tris, dtype=np.int32), local_to_mm=1.0)

    # Confirm no single edge reaches 55 deg (pure beveled/sculpted crease)
    assert float(np.max(graph.edge_dihedral_deg)) < 25.0

    leg_b_mask = verts[:, 2] > 0.5
    seed = 2 * ny + 2  # middle of Leg A

    # Geodesic spread: Crease Barrier OFF reaches Leg B; ON blocks Leg B
    d_free = compute_geodesic_distances(
        graph, [seed], max_radius_mm=10.0, crease_stop_enabled=False
    )
    assert np.all(np.isfinite(d_free[leg_b_mask]))

    geo_stats: dict[str, object] = {}
    d_blocked = compute_geodesic_distances(
        graph,
        [seed],
        max_radius_mm=10.0,
        crease_stop_enabled=True,
        crease_angle_deg=55.0,
        stats_out=geo_stats,
    )
    assert int(geo_stats["blocked_edges"]) > 0
    assert np.all(np.isinf(d_blocked[leg_b_mask]))
    assert np.all(np.isfinite(d_blocked[verts[:, 0] < -0.5]))

    # Smart-Click flood_thin_region also blocks across the beveled 90-deg crease
    thick = np.full(len(verts), 0.35, dtype=np.float32)
    sc_stats: dict[str, int] = {}
    flooded = flood_thin_region(
        graph,
        seed,
        thick,
        threshold_mm=0.7,
        max_radius_mm=10.0,
        crease_stop_enabled=True,
        crease_angle_deg=55.0,
        stats_out=sc_stats,
    )
    assert sc_stats["stop_crease_blocked"] > 0
    assert not any(leg_b_mask[v] for v in flooded)

    # At crease_width_mm=0.0 (sharp edges only), the 0.25 mm bevel is allowed through
    d_sharp = compute_geodesic_distances(
        graph,
        [seed],
        max_radius_mm=10.0,
        crease_stop_enabled=True,
        crease_angle_deg=55.0,
        crease_width_mm=0.0,
    )
    assert np.all(np.isfinite(d_sharp[leg_b_mask]))


def test_crease_width_slider_rounded_cylinder_meeting_perpendicular_sheet():
    """Rounded cylinder keeps 100% coverage while perpendicular sheet cuts off cleanly."""
    n_theta, n_z, n_r = 20, 7, 5
    r_cyl = 1.5
    verts: list[list[float]] = []
    for iz in range(n_z):
        z = 6.0 * (1.0 - iz / (n_z - 1))
        for it in range(n_theta):
            th = 2.0 * np.pi * it / n_theta
            verts.append([r_cyl * float(np.cos(th)), r_cyl * float(np.sin(th)), z])
    for ir in range(1, n_r):
        rr = r_cyl + float(ir)
        for it in range(n_theta):
            th = 2.0 * np.pi * it / n_theta
            verts.append([rr * float(np.cos(th)), rr * float(np.sin(th)), 0.0])

    verts_arr = np.array(verts, dtype=np.float32)
    tris = []
    for ir in range(n_z + n_r - 2):
        for it in range(n_theta):
            it2 = (it + 1) % n_theta
            a = ir * n_theta + it
            b = ir * n_theta + it2
            c = (ir + 1) * n_theta + it
            d = (ir + 1) * n_theta + it2
            tris.extend([[a, c, d], [a, d, b]])
    graph = build_mesh_graph(verts_arr, np.array(tris, dtype=np.int32), local_to_mm=1.0)

    cyl_mask = verts_arr[:, 2] > 0.1
    sheet_mask = np.hypot(verts_arr[:, 0], verts_arr[:, 1]) > r_cyl + 0.1
    seed = 2 * n_theta
    thick = np.full(len(verts_arr), 0.35, dtype=np.float32)

    # At 0.0 and 0.35 mm, entire rounded cylinder is reached and perpendicular sheet stays 0%
    for width_mm in (0.0, 0.35):
        dists = compute_geodesic_distances(
            graph,
            [seed],
            max_radius_mm=20.0,
            crease_stop_enabled=True,
            crease_angle_deg=55.0,
            crease_width_mm=width_mm,
        )
        assert np.all(np.isfinite(dists[cyl_mask]))
        assert np.all(np.isinf(dists[sheet_mask]))

        flooded = flood_thin_region(
            graph,
            seed,
            thick,
            threshold_mm=0.7,
            max_radius_mm=20.0,
            crease_stop_enabled=True,
            crease_angle_deg=55.0,
            crease_width_mm=width_mm,
        )
        flood_set = set(flooded)
        assert all(int(v) in flood_set for v in np.flatnonzero(cyl_mask))
        assert not any(int(v) in flood_set for v in np.flatnonzero(sheet_mask))

    # At high gradual cutoff (2.5 mm), even the R=1.5 mm rounded cylinder is partially cut off
    dists_tight = compute_geodesic_distances(
        graph,
        [seed],
        max_radius_mm=20.0,
        crease_stop_enabled=True,
        crease_angle_deg=55.0,
        crease_width_mm=2.5,
    )
    assert int(np.sum(np.isfinite(dists_tight[cyl_mask]))) < int(np.sum(cyl_mask))
    assert np.all(np.isinf(dists_tight[sheet_mask]))
