"""Pure-numpy unit tests for wall-thickness raycast estimation and support-risk scoring."""

from __future__ import annotations

import numpy as np

from printguard.core.mesh_cache import build_mesh_graph
from printguard.core.thickness import (
    build_thickness_report,
    compute_heatmap_colors,
    compute_outward_openness,
    compute_support_risk,
    estimate_wall_thickness,
    raycast_triangles_numpy,
)


def _make_box_mesh(lx: float, ly: float, lz: float, nx: int = 5, ny: int = 5, nz: int = 5):
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    xs = np.linspace(-hx, hx, nx)
    ys = np.linspace(-hy, hy, ny)
    zs = np.linspace(-hz, hz, nz)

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


def _make_cylinder_mesh(
    diameter: float = 1.0, height: float = 10.0, n_seg: int = 24, n_rings: int = 5
):
    r = diameter * 0.5
    zs = np.linspace(-height * 0.5, height * 0.5, n_rings)
    verts = []
    for z in zs:
        for s in range(n_seg):
            ang = 2.0 * np.pi * s / n_seg
            verts.append([r * np.cos(ang), r * np.sin(ang), float(z)])
    bot_center = len(verts)
    verts.append([0.0, 0.0, -height * 0.5])
    top_center = len(verts)
    verts.append([0.0, 0.0, height * 0.5])

    tris = []
    for k in range(n_rings - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            a = k * n_seg + s
            b = k * n_seg + s_next
            c = (k + 1) * n_seg + s_next
            d = (k + 1) * n_seg + s
            tris.append([a, b, c])
            tris.append([a, c, d])

    # Bottom cap (outward normal -Z) and top cap (outward normal +Z)
    top_ring = (n_rings - 1) * n_seg
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        tris.append([bot_center, s_next, s])
        tris.append([top_center, top_ring + s, top_ring + s_next])

    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.int32)


def test_cube_wall_thickness():
    """Interior face vertices of a 2.0 mm cube measure ~2.0 mm."""
    verts, tris = _make_box_mesh(2.0, 2.0, 2.0, nx=5, ny=5, nz=5)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=10.0,
        raycast_fn=lambda ro, rd, md: raycast_triangles_numpy(ro, rd, graph.verts, graph.tris, md),
    )

    # Interior vertices on +Z face (z == 1.0, |x| < 0.9, |y| < 0.9)
    top_interior = (
        (np.abs(verts[:, 2] - 1.0) < 1e-4)
        & (np.abs(verts[:, 0]) < 0.9)
        & (np.abs(verts[:, 1]) < 0.9)
    )
    assert np.any(top_interior)
    assert np.allclose(thickness[top_interior], 2.0, atol=0.05)


def test_thin_plate_wall_thickness():
    """Interior vertices of a 0.3 mm x 10 mm x 10 mm plate measure ~0.3 mm."""
    verts, tris = _make_box_mesh(10.0, 10.0, 0.3, nx=5, ny=5, nz=3)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=10.0,
        raycast_fn=lambda ro, rd, md: raycast_triangles_numpy(ro, rd, graph.verts, graph.tris, md),
    )

    interior = (
        (np.abs(verts[:, 2]) > 0.14) & (np.abs(verts[:, 0]) < 3.0) & (np.abs(verts[:, 1]) < 3.0)
    )
    assert np.any(interior)
    assert np.allclose(thickness[interior], 0.3, atol=0.03)


def test_cylinder_diameter_thickness():
    """Lateral vertices of a 1.0 mm diameter cylinder measure ~1.0 mm."""
    verts, tris = _make_cylinder_mesh(diameter=1.0, height=10.0, n_seg=24, n_rings=5)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=10.0,
        raycast_fn=lambda ro, rd, md: raycast_triangles_numpy(ro, rd, graph.verts, graph.tris, md),
    )

    mid_ring = np.abs(verts[:, 2]) < 1.0
    assert np.any(mid_ring)
    assert np.allclose(thickness[mid_ring], 1.0, atol=0.08)


def test_support_risk_combines_thin_and_overhang():
    """Support risk flags thin downward-facing faces while ignoring upward or thick faces."""
    thickness = np.array([0.3, 0.3, 2.5, 0.3], dtype=np.float32)
    world_normals = np.array(
        [
            [0.0, 0.0, -1.0],  # straight down + thin -> high risk
            [0.0, 0.0, 1.0],  # straight up + thin -> zero risk
            [0.0, 0.0, -1.0],  # straight down + thick -> zero risk
            [0.0, 1.0, 0.0],  # vertical wall + thin -> zero risk
        ],
        dtype=np.float32,
    )
    risk, overhang = compute_support_risk(
        thickness, world_normals, danger_mm=0.7, safe_mm=1.1, overhang_angle_deg=45.0
    )

    assert risk[0] > 0.9
    assert overhang[0] > 0.9
    assert np.isclose(risk[1], 0.0)
    assert np.isclose(risk[2], 0.0)
    assert np.isclose(risk[3], 0.0)


def test_open_sheet_clamps_and_reports_clamped_miss():
    """A single-sided open sheet has no opposing wall and clamps to max_dist_mm."""
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    diag: dict[str, object] = {}
    thickness = estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=8.0,
        raycast_fn=lambda ro, rd, md, **kw: raycast_triangles_numpy(
            ro, rd, graph.verts, graph.tris, md, **kw
        ),
        diagnostics_out=diag,
    )
    assert np.allclose(thickness, 8.0)
    rep = build_thickness_report(
        thickness,
        np.zeros_like(thickness),
        danger_mm=0.7,
        caution_mm=1.1,
        safe_mm=1.1,
        overhang_deg=45.0,
        diag_dict=diag,
    )
    assert rep.pct_clamped_miss == 100.0
    assert rep.safe_count == 3


def test_inverted_normals_trigger_inverted_suspects_telemetry():
    """Opposing face with inverted winding triggers inverted_suspects > 0."""
    # Two parallel plates at z=0.5 (top, normal +Z) and z=-0.5 (bottom, normal ALSO +Z = inverted)
    verts = np.array(
        [
            [-2.0, -2.0, 0.5],
            [2.0, -2.0, 0.5],
            [2.0, 2.0, 0.5],
            [-2.0, 2.0, 0.5],
            [-2.0, -2.0, -0.5],
            [2.0, -2.0, -0.5],
            [2.0, 2.0, -0.5],
            [-2.0, 2.0, -0.5],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int32,
    )
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    diag: dict[str, object] = {}
    estimate_wall_thickness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=10.0,
        raycast_fn=lambda ro, rd, md, **kw: raycast_triangles_numpy(
            ro, rd, graph.verts, graph.tris, md, **kw
        ),
        diagnostics_out=diag,
    )
    assert diag["inverted_suspects"] > 0


def test_outward_openness_distinguishes_occluded_and_open_sides():
    """Outward AO openness is low for a face occluded by a wider parallel plate, ~1.0 outside."""
    # Small Plate A at z=0 (facing +Z toward wide Plate B at z=0.5, also facing +Z)
    verts = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-5.0, -5.0, 0.5],
            [5.0, -5.0, 0.5],
            [5.0, 5.0, 0.5],
            [-5.0, 5.0, 0.5],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int32,
    )
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    openness = compute_outward_openness(
        graph.verts,
        graph.normals,
        local_to_mm=1.0,
        max_dist_mm=10.0,
        raycast_fn=lambda ro, rd, md, **kw: raycast_triangles_numpy(
            ro, rd, graph.verts, graph.tris, md, **kw
        ),
    )
    assert float(np.mean(openness[:4])) < 0.25
    assert np.allclose(openness[4:], 1.0)


def test_heatmap_spread_growth_and_flooded_seeds():
    """Expanding selection_weights grows visible highlights across all modes even with >64 seeds."""
    n_verts = 200
    thickness = np.full(n_verts, 0.35, dtype=np.float32)
    risk = np.full(n_verts, 0.85, dtype=np.float32)
    flooded_seeds = list(range(80))

    w_narrow = np.zeros(n_verts, dtype=np.float32)
    w_narrow[:80] = 1.0
    w_narrow[80:90] = 0.5

    w_wide = np.zeros(n_verts, dtype=np.float32)
    w_wide[:140] = 1.0
    w_wide[140:160] = 0.5

    for mode in ("THICKNESS", "SUPPORT_RISK", "SELECTION_MASK"):
        rgba_n = compute_heatmap_colors(
            mode,
            thickness,
            risk,
            w_narrow,
            flooded_seeds,
            danger_mm=0.7,
            safe_mm=1.1,
        )
        rgba_w = compute_heatmap_colors(
            mode,
            thickness,
            risk,
            w_wide,
            flooded_seeds,
            danger_mm=0.7,
            safe_mm=1.1,
        )
        # Vertices 100..139 became newly highlighted when selection spread grew
        diff = np.linalg.norm(rgba_w[100:140, :3] - rgba_n[100:140, :3], axis=1)
        assert np.all(diff > 0.25), f"Expected clear visual growth in {mode} mode"

    # Flooded seeds (>32) in THICKNESS mode must show red danger, not opaque magenta
    rgba_thick = compute_heatmap_colors(
        "THICKNESS", thickness, risk, w_narrow, flooded_seeds, danger_mm=0.7, safe_mm=1.1
    )
    assert np.all(rgba_thick[:80, 0] > 0.85)
    assert np.all(rgba_thick[:80, 2] < 0.25)


def test_heatmap_post_thickening_color_shift():
    """Post-thickening thickness lift transitions THICKNESS colors from danger red to safe green."""
    n_verts = 100
    before = np.full(n_verts, 0.35, dtype=np.float32)
    after = np.where(np.arange(n_verts) < 60, 1.4, 0.35).astype(np.float32)
    risk_before = np.zeros(n_verts, dtype=np.float32)
    weights = np.zeros(n_verts, dtype=np.float32)
    weights[:60] = 1.0
    flooded_seeds = list(range(50))

    rgba_before = compute_heatmap_colors(
        "THICKNESS", before, risk_before, weights, flooded_seeds, danger_mm=0.7, safe_mm=1.1
    )
    rgba_after = compute_heatmap_colors(
        "THICKNESS", after, risk_before, weights, flooded_seeds, danger_mm=0.7, safe_mm=1.1
    )
    # Seeded+selected vertices shift from red (R > G) to safe green/teal (G > R)
    assert np.all(rgba_before[:50, 0] > rgba_before[:50, 1])
    assert np.all(rgba_after[:50, 1] > rgba_after[:50, 0])


def test_heatmap_graded_section_highlighting():
    """Danger, Caution, and Safe zones show distinct hues and internal gradients."""
    # Verts: [Danger deep, Danger edge, Caution low, Caution high, Safe low, Safe thick]
    t = np.array([0.20, 0.60, 0.75, 1.05, 1.15, 2.20], dtype=np.float32)
    risk = np.zeros_like(t)

    # 1. THICKNESS mode has graded Danger (red), Caution (amber->gold), and Safe (green->teal)
    rgba_t = compute_heatmap_colors("THICKNESS", t, risk, None, None, danger_mm=0.7, safe_mm=1.1)
    assert rgba_t[0, 0] > 0.85 and rgba_t[0, 1] < 0.25  # Danger red
    assert rgba_t[1, 1] > rgba_t[0, 1] + 0.08  # Internal Danger gradient
    assert rgba_t[2, 0] > 0.85 and rgba_t[2, 1] > 0.45  # Caution amber
    assert rgba_t[3, 1] > rgba_t[2, 1] + 0.10  # Internal Caution gradient
    assert rgba_t[4, 1] > rgba_t[4, 0] + 0.40  # Safe green
    assert rgba_t[5, 1] < rgba_t[4, 1] - 0.10  # Internal Safe gradient

    # 2. SELECTION_MASK shows distinct zone hues and smooth Caution taper fading
    w_full = np.ones_like(t)
    rgba_s = compute_heatmap_colors(
        "SELECTION_MASK", t, risk, w_full, None, danger_mm=0.7, safe_mm=1.1
    )
    # Danger -> blue/cyan (B > R), Caution -> amber/gold (R > B), Safe -> mint/teal (G > R)
    assert rgba_s[0, 2] - rgba_s[0, 0] > 0.60
    assert rgba_s[1, 1] > rgba_s[0, 1] + 0.15
    assert rgba_s[2, 0] - rgba_s[2, 2] > 0.60
    assert rgba_s[3, 1] > rgba_s[2, 1] + 0.15
    assert rgba_s[4, 1] - rgba_s[4, 0] > 0.45

    w_taper = np.array([1.0, 1.0, 0.85, 0.15, 0.0, 0.0], dtype=np.float32)
    rgba_taper = compute_heatmap_colors(
        "SELECTION_MASK",
        t,
        risk,
        w_taper,
        None,
        danger_mm=0.7,
        safe_mm=1.1,
        baseline_thickness_mm=t,
    )
    # Safe vertices (weight 0) remain neutral slate; tapered Caution fades toward slate
    assert np.allclose(rgba_taper[4, :3], [0.24, 0.26, 0.30], atol=1e-4)
    assert rgba_taper[2, 0] > rgba_taper[3, 0] + 0.30


def test_zero_normals_nan_thickness_and_rotated_support_risk():
    """Zero normals, NaN thickness values, and rotated normals are handled cleanly without NaNs."""
    from printguard.core.thickness import _local_normals_to_world_mat3, build_cone_rays
    from printguard.core.units import compute_world_normal_mat3

    # 1. Zero / NaN normals in build_cone_rays yield unit finite rays
    bad_n = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rays = build_cone_rays(bad_n, cone_angle_deg=14.0, num_rays=5)
    assert rays.shape == (3, 5, 3)
    assert np.all(np.isfinite(rays))
    ray_lens = np.linalg.norm(rays, axis=2)
    assert np.allclose(ray_lens, 1.0, atol=1e-5)

    # 2. NaN thickness in build_thickness_report emits finite values
    t_nan = np.array([0.3, np.nan, 1.5], dtype=np.float32)
    oh = np.array([0.8, 0.8, 0.0], dtype=np.float32)
    rep = build_thickness_report(
        t_nan, oh, danger_mm=0.7, caution_mm=1.1, safe_mm=1.1, overhang_deg=45.0
    )
    assert np.isfinite(rep.p_min) and np.isfinite(rep.p50) and np.isfinite(rep.p_max)
    assert rep.danger_count == 1 and rep.safe_count == 1

    # 3. 180-deg X rotation flips +Z local normal to -Z world normal (high support risk)
    rot_x_180 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    world_n = _local_normals_to_world_mat3(rot_x_180, np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    risk, oh_f = compute_support_risk(
        np.array([0.3], dtype=np.float32),
        world_n,
        danger_mm=0.7,
        safe_mm=1.1,
        overhang_angle_deg=45.0,
    )
    assert float(oh_f[0]) > 0.99 and float(risk[0]) > 0.99

    # 4. compute_world_normal_mat3(None) returns identity
    assert np.allclose(compute_world_normal_mat3(None), np.eye(3, dtype=np.float32))


def test_nanpercentile_rows_matches_numpy_and_handles_edge_cases():
    """Vectorized _nanpercentile_rows matches np.nanpercentile without RuntimeWarnings."""
    import warnings

    from printguard.core.thickness import _nanpercentile_rows

    rng = np.random.default_rng(42)
    arr = rng.uniform(0.05, 5.0, size=(200, 5)).astype(np.float32)
    arr[rng.random(arr.shape) < 0.25] = np.nan
    arr[0, :] = np.nan  # all-NaN row
    arr[1, :] = [1.0, np.inf, -np.inf, 2.0, np.nan]  # non-finite values alongside finite

    for q in (0.0, 25.0, 50.0, 75.0, 100.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            got = _nanpercentile_rows(arr, q)
        assert got.shape == (200,)
        assert np.isnan(got[0])
        assert np.isclose(got[1], float(np.percentile([1.0, 2.0], q)), atol=1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanpercentile(arr[2:], q, axis=1).astype(np.float32)
        assert np.allclose(got[2:], ref, atol=1e-5, equal_nan=True)

    # Empty and single-column edge cases
    assert _nanpercentile_rows(np.zeros((0, 5), dtype=np.float32), 50.0).shape == (0,)
    assert np.all(np.isnan(_nanpercentile_rows(np.zeros((3, 0), dtype=np.float32), 50.0)))
    single = _nanpercentile_rows(np.array([[1.2], [np.nan]], dtype=np.float32), 50.0)
    assert np.isclose(single[0], 1.2, atol=1e-6) and np.isnan(single[1])
