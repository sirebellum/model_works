"""Pure-numpy unit tests for surface-crawling geodesic distance, crease barriers, and falloff."""

from __future__ import annotations

import numpy as np

from printguard.core.geodesic import (
    build_selection_geodesic_report,
    compute_falloff_weights,
    compute_geodesic_distances,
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

    assert np.sum(sheet1_weights > 0.5) > 20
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
    """Smoothstep falloff stays in [0, 1], equals 1 inside spread, 0.5 at midpoint, 0 outside."""
    dists = np.array([0.0, 2.0, 4.0, 5.0, 6.0, 10.0, np.inf], dtype=np.float32)
    w = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=2.0)

    assert np.all((w >= 0.0) & (w <= 1.0))
    assert np.isclose(w[0], 1.0)
    assert np.isclose(w[1], 1.0)
    assert np.isclose(w[2], 1.0)
    assert np.isclose(w[3], 0.5, atol=1e-5)
    assert np.isclose(w[4], 0.0)
    assert np.isclose(w[5], 0.0)
    assert np.isclose(w[6], 0.0)

    # Zero falloff acts as a crisp step
    w_step = compute_falloff_weights(dists, spread_mm=4.0, falloff_mm=0.0)
    assert np.allclose(w_step, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])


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
