"""Comprehensive pytest verification suite for hollow_and_punch.py."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import manifold3d as m3d
import numpy as np
import pytest
import scipy.ndimage as ndi
import trimesh

OTHER_DIR = Path(__file__).resolve().parent.parent
if str(OTHER_DIR) not in sys.path:
    sys.path.insert(0, str(OTHER_DIR))

import hollow_and_punch as hp

SCRIPT_PATH = OTHER_DIR / "hollow_and_punch.py"


# ---------------------------------------------------------------------------
# Helpers for Programmatic Watertight Fixture Generation
# ---------------------------------------------------------------------------


def _m3d_to_trimesh(solid: m3d.Manifold) -> trimesh.Trimesh:
    assert solid.status() == m3d.Error.NoError
    m = solid.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(m.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(m.tri_verts, dtype=np.int64),
        process=True,
    )


def _write_stl(solid_or_mesh: m3d.Manifold | trimesh.Trimesh, path: Path) -> Path:
    mesh = (
        _m3d_to_trimesh(solid_or_mesh)
        if isinstance(solid_or_mesh, m3d.Manifold)
        else solid_or_mesh
    )
    assert mesh.is_watertight, "Fixture mesh must be watertight"
    assert mesh.volume > 0.0, "Fixture mesh must have positive volume"
    data = trimesh.exchange.stl.export_stl(mesh)
    path.write_bytes(data)
    return path


def _make_standard_pedestal_model() -> m3d.Manifold:
    """Cylinder torso mounted cleanly on a wider cylindrical pedestal resting at Z=0."""
    pedestal = m3d.Manifold.cylinder(6.0, 20.0, 20.0, 48, False)
    torso = m3d.Manifold.cylinder(30.0, 15.0, 15.0, 48, False).translate([0.0, 0.0, 6.0])
    return pedestal + torso


def _make_cylinder_between(p0: np.ndarray, p1: np.ndarray, radius: float, segments: int = 36) -> m3d.Manifold:
    """Create a cylinder manifold connecting 3D points p0 and p1."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    direction = vec / length
    cyl = m3d.Manifold.cylinder(length, radius, radius, segments, False)
    rot = hp._rotation_matrix_from_z(direction)
    mat = np.zeros((3, 4), dtype=np.float64)
    mat[:, :3] = rot
    mat[:, 3] = p0
    return cyl.transform(mat)


def _run_cli(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _mesh_contains_points(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Exact point-in-solid test using manifold3d winding number (no rtree needed)."""
    solid = hp.trimesh_to_manifold(mesh, label="test_mesh")
    pts = np.ascontiguousarray(points, dtype=np.float64)
    return np.asarray(solid.winding_number(pts), dtype=np.int64) > 0


def _assert_pairwise_3d_spacing(holes_json: list[dict[str, object]], min_spacing: float) -> None:
    objs: list[hp.DrainHole] = []
    for h in holes_json:
        objs.append(
            hp.DrainHole(
                entry_point=np.asarray(h["entry_xyz"], dtype=np.float64),
                direction=np.asarray(h["dir_xyz"], dtype=np.float64),
                surface_normal=np.asarray(h["surface_normal_xyz"], dtype=np.float64),
                radius=float(h["radius_mm"]),
                drill_length=float(h["drill_length_mm"]),
                overshoot_out=float(h["overshoot_out_mm"]),
                kind=str(h["kind"]),  # type: ignore[arg-type]
                breach_distance=float(h["breach_distance_mm"]),
            )
        )
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            clr = hp.cylinder_clearance_3d(objs[i], objs[j])
            assert clr >= min_spacing - 1e-3, (
                f"Holes {i+1} and {j+1} violate 3D spacing: {clr:.3f} < {min_spacing:.3f}"
            )


# ---------------------------------------------------------------------------
# 1. Standard Pedestal Model (Happy Path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_holes", [1, 2, 3, 4])
def test_standard_pedestal_happy_path(tmp_path: Path, num_holes: int) -> None:
    in_stl = _write_stl(_make_standard_pedestal_model(), tmp_path / "pedestal.stl")
    out_stl = tmp_path / f"out_{num_holes}.stl"
    report_path = tmp_path / f"report_{num_holes}.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        str(num_holes),
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(report_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert out_stl.exists()
    assert report_path.exists()

    report = json.loads(report_path.read_text())
    assert report["hollowed_shell_count"] == 2
    assert report["punched_shell_count"] == 1
    assert report["material_saved_pct"] > 35.0
    assert len(report["holes"]) == num_holes
    assert all(h["kind"] == "bottom_vertical" for h in report["holes"])
    assert all(abs(h["tilt_deg"]) < 1e-3 for h in report["holes"])
    assert all(v > 0.0 for v in report["per_hole_breach_intersection_mm3"])
    _assert_pairwise_3d_spacing(report["holes"], report["min_hole_spacing_mm"])

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    assert out_mesh.is_winding_consistent
    assert len(out_mesh.split(only_watertight=False)) == 1


# ---------------------------------------------------------------------------
# 2. Isolated Disconnected Part Remains Solid
# ---------------------------------------------------------------------------


def test_isolated_disconnected_part_stays_solid(tmp_path: Path) -> None:
    primary = _make_standard_pedestal_model()
    sphere = m3d.Manifold.sphere(10.0, 32).translate([45.0, 0.0, 20.0])
    sphere_vol_orig = float(sphere.volume())
    combined = trimesh.util.concatenate([_m3d_to_trimesh(primary), _m3d_to_trimesh(sphere)])

    in_stl = _write_stl(combined, tmp_path / "with_isolated.stl")
    out_stl = tmp_path / "out.stl"
    report_path = tmp_path / "report.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(report_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"

    report = json.loads(report_path.read_text())
    assert report["input_components"] == 2
    assert report["preserved_parts_count"] == 1
    assert report["hollowed_shell_count"] == 2
    assert report["punched_shell_count"] == 1

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    parts = list(out_mesh.split(only_watertight=False))
    assert len(parts) == 2

    # Find the floating sphere component by centroid X
    floating = max(parts, key=lambda p: float(p.centroid[0]))
    assert floating.centroid[0] > 30.0
    assert math.isclose(float(floating.volume), sphere_vol_orig, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# 3. Two Pinched-Off Internal Pockets (Single-Cavity Enforcement)
# ---------------------------------------------------------------------------


def test_single_cavity_prunes_smaller_pinched_lobe(tmp_path: Path) -> None:
    large_lobe = m3d.Manifold.cube([28.0, 24.0, 28.0]).translate([-34.0, -12.0, 0.0])
    small_lobe = m3d.Manifold.cube([18.0, 18.0, 18.0]).translate([14.0, -9.0, 0.0])
    # Narrow neck (3.2x3.2) < 2 * shell_thickness (5.0) pinches cavities apart
    neck = m3d.Manifold.cube([24.0, 3.2, 3.2]).translate([-8.0, -1.6, 5.0])
    model = large_lobe + small_lobe + neck

    in_stl = _write_stl(model, tmp_path / "dumbbell.stl")
    out_stl = tmp_path / "out.stl"
    report_path = tmp_path / "report.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(report_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"

    report = json.loads(report_path.read_text())
    assert report["cavity"]["raw_cavity_components"] == 2
    assert report["hollowed_shell_count"] == 2
    assert report["punched_shell_count"] == 1

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    # Large lobe interior must be hollowed; small lobe interior must stay solid
    contained = _mesh_contains_points(out_mesh, np.array([[-20.0, 0.0, 14.0], [23.0, 0.0, 9.0]]))
    assert not contained[0], "Large lobe center should be hollowed"
    assert contained[1], "Smaller pinched-off lobe center must remain solid"


# ---------------------------------------------------------------------------
# 4. Crevice Prevention (Closing Distance)
# ---------------------------------------------------------------------------


def test_crevice_prevention_closes_narrow_slit(tmp_path: Path) -> None:
    body = m3d.Manifold.cube([30.0, 30.0, 30.0]).translate([-15.0, -15.0, 0.0])
    # Side fin thickness 7.2 mm: with shell_thickness=2.0 (dx=0.4), interior cavity slit
    # half-width is ~1.2 mm, so closing_radius=2.0 pinches it off while 0 leaves it open.
    fin = m3d.Manifold.cube([12.0, 7.2, 26.0]).translate([14.0, -3.6, 2.0])
    in_stl = _write_stl(body + fin, tmp_path / "finned_box.stl")

    out_off = tmp_path / "off.stl"
    rep_off = tmp_path / "off.json"
    out_on = tmp_path / "on.stl"
    rep_on = tmp_path / "on.json"

    res_off = _run_cli(
        str(in_stl),
        "-o",
        str(out_off),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "4.0",
        "--closing-radius",
        "0",
        "--report-json",
        str(rep_off),
    )
    res_on = _run_cli(
        str(in_stl),
        "-o",
        str(out_on),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "4.0",
        "--closing-radius",
        "2.0",
        "--report-json",
        str(rep_on),
    )
    assert res_off.returncode == 0, res_off.stderr
    assert res_on.returncode == 0, res_on.stderr

    j_off = json.loads(rep_off.read_text())
    j_on = json.loads(rep_on.read_text())
    assert j_on["cavity"]["closing_applied"] is True
    assert j_on["cavity"]["cavity_volume_mm3"] < j_off["cavity"]["cavity_volume_mm3"]

    probe = np.array([[20.0, 0.0, 15.0]])
    mesh_off = trimesh.load_mesh(str(out_off), process=True)
    mesh_on = trimesh.load_mesh(str(out_on), process=True)
    assert not _mesh_contains_points(mesh_off, probe)[0], (
        "Slit should remain hollow when closing_radius=0"
    )
    assert _mesh_contains_points(mesh_on, probe)[0], (
        "Slit should be filled solid when closing_radius=2.0"
    )


# ---------------------------------------------------------------------------
# 5. Two-Phase Fallback Enforcement (Exit 2 -> Flag Success)
# ---------------------------------------------------------------------------


def test_tilted_bottom_fallback_enforcement(tmp_path: Path) -> None:
    """Thin pedestal + slanted solid leg + offset hollow torso requires tilted hole."""
    plate = m3d.Manifold.cube([38.0, 24.0, 4.0]).translate([-22.0, -12.0, 0.0])
    # Slanted leg tilted ~34.7 deg from +Z; radius 4.2 mm stays solid (closing_radius=2.0
    # pinches off any narrow leg cavity) yet comfortably holds a tilted 3.5 mm drain hole.
    leg = _make_cylinder_between(
        np.array([-12.0, 0.0, 0.0]),
        np.array([6.0, 0.0, 26.0]),
        radius=4.2,
        segments=40,
    )
    torso = m3d.Manifold.cube([30.0, 24.0, 22.0]).translate([-2.0, -12.0, 22.0])
    # Clip bottom cleanly to Z=0 so pedestal rests flat
    model = (plate + leg + torso).trim_by_plane([0.0, 0.0, 1.0], 0.0)
    in_stl = _write_stl(model, tmp_path / "slanted_leg.stl")

    out_fail = tmp_path / "should_not_exist.stl"
    res_fail = _run_cli(
        str(in_stl),
        "-o",
        str(out_fail),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--closing-radius",
        "2.0",
    )
    assert res_fail.returncode == 2, f"Expected exit 2, got {res_fail.returncode}: {res_fail.stderr}"
    assert not out_fail.exists()
    assert "--allow-angled-fallback" in (res_fail.stderr + res_fail.stdout)

    out_ok = tmp_path / "tilted_ok.stl"
    rep_ok = tmp_path / "tilted_ok.json"
    res_ok = _run_cli(
        str(in_stl),
        "-o",
        str(out_ok),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--closing-radius",
        "2.0",
        "--allow-angled-fallback",
        "--report-json",
        str(rep_ok),
    )
    assert res_ok.returncode == 0, f"stderr:\n{res_ok.stderr}"
    assert out_ok.exists()
    rep = json.loads(rep_ok.read_text())
    assert rep["punched_shell_count"] == 1
    assert rep["tier_counts"]["bottom_tilted"] >= 1
    assert all(h["tilt_deg"] <= rep["max_tilt_deg"] + 1e-3 for h in rep["holes"])
    assert trimesh.load_mesh(str(out_ok), process=True).is_watertight


def test_pedestal_side_wall_fallback_enforcement(tmp_path: Path) -> None:
    """Narrow tall pedestal cannot pack 4 bottom holes, triggering side-wall fallback."""
    pedestal = m3d.Manifold.cylinder(22.0, 7.5, 7.5, 48, False)
    torso = m3d.Manifold.cylinder(28.0, 20.0, 20.0, 48, False).translate([0.0, 0.0, 22.0])
    in_stl = _write_stl(pedestal + torso, tmp_path / "narrow_pedestal.stl")

    out_fail = tmp_path / "refused.stl"
    res_fail = _run_cli(
        str(in_stl),
        "-o",
        str(out_fail),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "4",
        "--hole-diameter",
        "4.0",
        "--edge-margin",
        "2.0",
        "--min-hole-spacing",
        "3.0",
        "--pedestal-height",
        "22.0",
    )
    assert res_fail.returncode == 2
    assert not out_fail.exists()
    assert "--allow-angled-fallback" in (res_fail.stderr + res_fail.stdout)

    out_ok = tmp_path / "side_wall_ok.stl"
    rep_ok = tmp_path / "side_wall_ok.json"
    res_ok = _run_cli(
        str(in_stl),
        "-o",
        str(out_ok),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "4",
        "--hole-diameter",
        "4.0",
        "--edge-margin",
        "2.0",
        "--min-hole-spacing",
        "3.0",
        "--pedestal-height",
        "22.0",
        "--allow-angled-fallback",
        "--report-json",
        str(rep_ok),
    )
    assert res_ok.returncode == 0, f"stderr:\n{res_ok.stderr}"
    rep = json.loads(rep_ok.read_text())
    assert rep["punched_shell_count"] == 1
    assert rep["tier_counts"]["side_wall"] >= 1
    assert len(rep["holes"]) == 4
    assert all(h["tilt_deg"] <= rep["max_tilt_deg"] + 1e-3 for h in rep["holes"])
    _assert_pairwise_3d_spacing(rep["holes"], rep["min_hole_spacing_mm"])
    out_mesh = trimesh.load_mesh(str(out_ok), process=True)
    assert out_mesh.is_watertight
    assert len(out_mesh.split(only_watertight=False)) == 1


# ---------------------------------------------------------------------------
# 6. Direct Unit Tests: Elliptical Rim Margin, 3D Spacing & Far-Wall Safety
# ---------------------------------------------------------------------------


def test_oblique_ellipse_margin_check() -> None:
    dx = 0.5
    nx, ny = 80, 80
    origin = np.array([-20.0, -20.0, 0.0])
    # Circular flat bottom pad of radius 10 mm centered at (0, 0)
    gx, gy = np.meshgrid(origin[0] + np.arange(nx) * dx, origin[1] + np.arange(ny) * dx, indexing="ij")
    bottom = (gx * gx + gy * gy) <= 10.0 ** 2
    bottom_dist_2d = ndi.distance_transform_edt(bottom, sampling=(dx, dx))

    # Place entry center at x=5.5 (true distance to rim = 4.5 mm).
    # With r=2.0 and edge_margin=2.0, vertical circle needs 4.0 mm -> PASSES.
    entry = np.array([5.5, 0.0, 0.0])
    ok_v, reason_v = hp.check_bottom_ellipse_margin(
        entry, np.array([0.0, 0.0, 1.0]), 2.0, 2.0, bottom_dist_2d, origin, dx, max_tilt_deg=45.0
    )
    assert ok_v, f"Vertical hole should pass: {reason_v}"

    # Tilted 38 deg outward (+X): ellipse semi-major = 2.0 / cos(38 deg) = 2.538 mm.
    # Outer tip at x = 8.038 mm leaves only 1.96 mm < 2.0 mm -> MUST FAIL.
    rad = math.radians(38.0)
    d_tilt = np.array([math.sin(rad), 0.0, math.cos(rad)])
    ok_t, reason_t = hp.check_bottom_ellipse_margin(
        entry, d_tilt, 2.0, 2.0, bottom_dist_2d, origin, dx, max_tilt_deg=45.0
    )
    assert not ok_t and reason_t == "rim_margin"

    # Tilt exceeding max_tilt_deg -> MUST FAIL with tilt_exceeded
    ok_ang, reason_ang = hp.check_bottom_ellipse_margin(
        np.array([0.0, 0.0, 0.0]),
        np.array([math.sin(math.radians(50.0)), 0.0, math.cos(math.radians(50.0))]),
        2.0,
        2.0,
        bottom_dist_2d,
        origin,
        dx,
        max_tilt_deg=40.0,
    )
    assert not ok_ang and reason_ang == "tilt_exceeded"


def test_segment_distance_and_3d_cylinder_clearance() -> None:
    # Parallel segments separated by 3.0 mm
    assert math.isclose(
        hp.segment_to_segment_distance([0, 0, 0], [0, 0, 10], [3, 0, 0], [3, 0, 10]),
        3.0,
        abs_tol=1e-9,
    )
    # Intersecting X segments
    assert math.isclose(
        hp.segment_to_segment_distance([-5, 0, 5], [5, 0, 5], [0, -5, 5], [0, 5, 5]),
        0.0,
        abs_tol=1e-9,
    )
    # Degenerate point-to-point
    assert math.isclose(
        hp.segment_to_segment_distance([0, 0, 0], [0, 0, 0], [0, 3, 4], [0, 3, 4]),
        5.0,
        abs_tol=1e-9,
    )

    # Converging tilted holes whose Z=0 entries are 16 mm apart but collide near Z=12
    n_up = np.array([0.0, 0.0, 1.0])
    d_right = np.array([8.0, 0.0, 12.0])
    d_right /= np.linalg.norm(d_right)
    d_left = np.array([-8.0, 0.0, 12.0])
    d_left /= np.linalg.norm(d_left)
    h1 = hp.DrainHole(np.array([-8.0, 0.0, 0.0]), d_right, n_up, 2.0, 18.0, 2.0, "bottom_tilted")
    h2 = hp.DrainHole(np.array([8.0, 0.0, 0.0]), d_left, n_up, 2.0, 18.0, 2.0, "bottom_tilted")
    assert hp.cylinder_clearance_3d(h1, h2) < 0.0, "Converging tilted holes must collide in 3D"


def test_tilted_hole_stops_before_thin_roof(tmp_path: Path) -> None:
    """Ensure a tilted hole inside a low-ceiling box never punches through the top roof."""
    box = m3d.Manifold.cube([32.0, 24.0, 12.0]).translate([-16.0, -12.0, 0.0])
    in_stl = _write_stl(box, tmp_path / "low_box.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--override-check",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, res.stderr
    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    # Outer top face Z=12 must remain completely intact (exclude inner cavity floor!)
    top_area_faces = (out_mesh.face_normals[:, 2] > 0.99) & (out_mesh.triangles_center[:, 2] > 11.9)
    top_z_area = float(out_mesh.area_faces[top_area_faces].sum())
    assert math.isclose(top_z_area, 32.0 * 24.0, rel_tol=1e-2)


# ---------------------------------------------------------------------------
# 7. Error Guards & Atomic Output Integrity
# ---------------------------------------------------------------------------


def test_error_guard_shell_too_thick(tmp_path: Path) -> None:
    in_stl = _write_stl(m3d.Manifold.cube([10.0, 10.0, 10.0]).translate([-5.0, -5.0, 0.0]), tmp_path / "tiny.stl")
    out_stl = tmp_path / "out.stl"
    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "6.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--override-check",
    )
    assert res.returncode == 1
    assert not out_stl.exists()


def test_error_guard_non_watertight_input(tmp_path: Path) -> None:
    cube = _m3d_to_trimesh(m3d.Manifold.cube([20.0, 20.0, 20.0]).translate([-10.0, -10.0, 0.0]))
    # Remove one triangle to break watertightness
    broken = trimesh.Trimesh(vertices=cube.vertices, faces=cube.faces[:-1], process=True)
    assert not broken.is_watertight
    in_stl = tmp_path / "broken.stl"
    in_stl.write_bytes(trimesh.exchange.stl.export_stl(broken))
    out_stl = tmp_path / "out.stl"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--repair-mode",
        "off",
    )
    assert res.returncode == 1
    assert "boundary_edges=" in res.stderr
    assert not out_stl.exists()


def test_error_guard_impossible_num_holes_with_fallback(tmp_path: Path) -> None:
    in_stl = _write_stl(m3d.Manifold.cylinder(20.0, 10.0, 10.0, 32, False), tmp_path / "small_cyl.stl")
    out_stl = tmp_path / "out.stl"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "25",
        "--hole-diameter",
        "4.0",
        "--allow-angled-fallback",
        "--override-check",
    )
    assert res.returncode == 2
    assert not out_stl.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_error_guard_bad_cli_args_exit_1(tmp_path: Path) -> None:
    in_stl = _write_stl(m3d.Manifold.cube([20.0, 20.0, 20.0]).translate([-10.0, -10.0, 0.0]), tmp_path / "cube.stl")
    res = _run_cli(
        str(in_stl),
        "-o",
        str(tmp_path / "out.stl"),
        "--shell-thickness",
        "-2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
    )
    assert res.returncode == 1

    res_missing = _run_cli()
    assert res_missing.returncode == 1

    res_bad_mode = _run_cli(str(in_stl), "--repair-mode", "invalid")
    assert res_bad_mode.returncode == 1


def test_default_output_path_next_to_input(tmp_path: Path) -> None:
    """Without -o/--output, write <stem>_hollowed.stl alongside input (and not on exit 2)."""
    in_stl = _write_stl(_make_standard_pedestal_model(), tmp_path / "statue.stl")
    expected_out = tmp_path / "statue_hollowed.stl"

    res = _run_cli(
        str(in_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert expected_out.exists()
    out_mesh = trimesh.load_mesh(str(expected_out), process=True)
    assert out_mesh.is_watertight
    assert len(out_mesh.split(only_watertight=False)) == 1

    # Exit-2 refusal without -o must not create <stem>_hollowed.stl
    small_stl = _write_stl(m3d.Manifold.cylinder(20.0, 10.0, 10.0, 32, False), tmp_path / "mini.stl")
    expected_refused = tmp_path / "mini_hollowed.stl"
    res_fail = _run_cli(
        str(small_stl),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "25",
        "--hole-diameter",
        "4.0",
        "--allow-angled-fallback",
        "--override-check",
    )
    assert res_fail.returncode == 2
    assert not expected_refused.exists()


# ---------------------------------------------------------------------------
# 8. Automatic Watertight & Non-Manifold Detection + 3-Tier Repair
# ---------------------------------------------------------------------------


def _write_raw_stl(mesh: trimesh.Trimesh, path: Path) -> Path:
    """Export a possibly broken mesh to binary STL without running repair/processing."""
    path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    return path


def test_repair_clean_input_fast_path(tmp_path: Path) -> None:
    base_mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    in_stl = _write_stl(base_mesh, tmp_path / "clean.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["input_health"]["is_clean"] is True
    assert rep["input_health"]["vertex_count"] == len(base_mesh.vertices)
    assert rep["input_health"]["face_count"] == len(base_mesh.faces)
    assert rep["repair"]["tier_used"] == "none"
    assert rep["repair"]["repaired"] is False


def test_repair_tier0_sanitize_and_micro_weld(tmp_path: Path) -> None:
    """Inverted winding + degenerate zero-area face + 1e-5 seam gap -> tier0_sanitize."""
    mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()

    # Invert all face winding so signed volume is negative
    faces = faces[:, ::-1]
    # Inject a degenerate zero-area triangle
    degen = np.array([[0, 0, 1]], dtype=np.int64)
    # Introduce a tiny unwelded seam by splitting one vertex copy slightly
    v_split_idx = len(verts)
    verts = np.vstack([verts, verts[0] + np.array([2e-4, 0.0, 0.0])])
    r_idx, c_idx = np.argwhere(faces == 0)[0]
    faces[r_idx, c_idx] = v_split_idx
    # Inject a duplicate of a different untouched face (after splitting vertex 0)
    other_face_idx = (r_idx + 1) % len(faces)
    dup = faces[other_face_idx : other_face_idx + 1].copy()

    dirty = trimesh.Trimesh(
        vertices=verts, faces=np.vstack([faces, degen, dup]), process=False
    )
    in_stl = _write_raw_stl(dirty, tmp_path / "tier0_dirty.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["input_health"]["is_clean"] is False
    assert rep["repair"]["tier_used"] == "tier0_sanitize"
    assert rep["repair"]["repaired"] is True
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight


def test_repair_tier1_open_boundary_holes(tmp_path: Path) -> None:
    """Deleting 2 non-adjacent faces creates 2 boundary loops repaired by Tier 1."""
    mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    faces = np.asarray(mesh.faces, dtype=np.int64)
    # Pick two top-side faces that don't share vertices
    drop = {0}
    used_v = set(faces[0].tolist())
    for i in range(1, len(faces)):
        fv = set(faces[i].tolist())
        if not (fv & used_v):
            drop.add(i)
            break
    keep = np.array([i for i in range(len(faces)) if i not in drop], dtype=np.int64)
    broken = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces[keep], process=False)

    in_stl = _write_raw_stl(broken, tmp_path / "open_holes.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["input_health"]["boundary_edge_count"] >= 6
    assert rep["input_health"]["boundary_loop_count"] >= 2
    assert rep["repair"]["tier_used"] == "tier1_local_pymeshlab"
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    assert trimesh.load_mesh(str(out_stl), process=True).is_watertight


def test_repair_tier1_non_manifold_edge_fin(tmp_path: Path) -> None:
    """Welded extraneous triangle fin (3 faces sharing 1 edge) -> Tier 1."""
    mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    # Attach a fin triangle onto edge (faces[0, 0], faces[0, 1]) sticking outward
    a, b = int(faces[0, 0]), int(faces[0, 1])
    mid = 0.5 * (verts[a] + verts[b])
    radial = np.array([mid[0], mid[1], 0.0])
    rn = float(np.linalg.norm(radial))
    offset = (radial / rn * 2.0) if rn > 1e-6 else np.array([0.0, 0.0, 2.0])
    tip_idx = len(verts)
    verts = np.vstack([verts, mid + offset])
    fin_face = np.array([[a, b, tip_idx]], dtype=np.int64)

    dirty = trimesh.Trimesh(vertices=verts, faces=np.vstack([faces, fin_face]), process=False)
    in_stl = _write_raw_stl(dirty, tmp_path / "edge_fin.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["input_health"]["non_manifold_edge_count"] >= 1
    assert rep["repair"]["tier_used"] == "tier1_local_pymeshlab"
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    assert trimesh.load_mesh(str(out_stl), process=True).is_watertight


def test_repair_tier1_pinch_vertex(tmp_path: Path) -> None:
    """Two closed cubes touching at a single shared bowtie/pinch vertex -> audit + Tier 1."""
    c1 = _m3d_to_trimesh(m3d.Manifold.cube([20.0, 20.0, 20.0]).translate([-20.0, -20.0, 0.0]))
    c2 = _m3d_to_trimesh(m3d.Manifold.cube([14.0, 14.0, 14.0]).translate([0.0, 0.0, 20.0]))
    # Combine sharing exact pinch vertex (0, 0, 20)
    combined = trimesh.Trimesh(
        vertices=np.vstack([c1.vertices, c2.vertices]),
        faces=np.vstack([c1.faces, c2.faces + len(c1.vertices)]),
        process=False,
    )
    combined.merge_vertices(merge_tex=True, merge_norm=True)
    health = hp.audit_mesh_health(combined)
    assert health.non_manifold_vertex_count >= 1, f"Expected pinch vertex defect: {health}"

    in_stl = _write_raw_stl(combined, tmp_path / "pinch.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "4.0",
        "--override-check",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["input_health"]["non_manifold_vertex_count"] >= 1
    assert rep["repair"]["tier_used"] == "tier1_local_pymeshlab"
    assert rep["repair"]["repaired_health"]["non_manifold_vertex_count"] == 0
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    assert trimesh.load_mesh(str(out_stl), process=True).is_watertight


def test_repair_tier2_alpha_wrap_and_local_refusal(tmp_path: Path) -> None:
    """Massive open patch (>60 boundary edges) fails local mode and succeeds via Tier 2."""
    # High-segment cylinder so removing top cap leaves >60 boundary edges (> Tier 1 maxholesize=60)
    ped = m3d.Manifold.cylinder(6.0, 20.0, 20.0, 64, False)
    torso = m3d.Manifold.cylinder(30.0, 15.0, 15.0, 64, False).translate([0.0, 0.0, 6.0])
    solid = _m3d_to_trimesh(ped + torso)
    # Remove the entire flat top cap (64-edge open hole)
    keep_faces = ~((solid.face_normals[:, 2] > 0.99) & (solid.triangles_center[:, 2] > 35.9))
    severely_open = trimesh.Trimesh(
        vertices=solid.vertices.copy(),
        faces=solid.faces[keep_faces],
        process=False,
    )
    in_stl = _write_raw_stl(severely_open, tmp_path / "huge_hole.stl")

    # --repair-mode local must fail exit 1 and advise --repair-mode auto
    out_local = tmp_path / "local_fail.stl"
    res_local = _run_cli(
        str(in_stl),
        "-o",
        str(out_local),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--repair-mode",
        "local",
    )
    assert res_local.returncode == 1
    assert "--repair-mode auto" in res_local.stderr
    assert not out_local.exists()

    # Default --repair-mode auto escalates to Tier 2 alpha wrap and restores flat Z=0 base
    out_auto = tmp_path / "auto_ok.stl"
    rep_path = tmp_path / "auto_ok.json"
    res_auto = _run_cli(
        str(in_stl),
        "-o",
        str(out_auto),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res_auto.returncode == 0, f"stderr:\n{res_auto.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["repair"]["tier_used"] == "tier2_alpha_wrap"
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    out_mesh = trimesh.load_mesh(str(out_auto), process=True)
    assert out_mesh.is_watertight
    assert math.isclose(float(out_mesh.bounds[0, 2]), 0.0, abs_tol=1e-3)


def test_repair_preserves_clean_isolated_part(tmp_path: Path) -> None:
    """Broken primary body is repaired & hollowed; clean isolated sphere stays untouched."""
    primary = _m3d_to_trimesh(_make_standard_pedestal_model())
    broken_primary = trimesh.Trimesh(
        vertices=primary.vertices.copy(), faces=primary.faces[:-1].copy(), process=False
    )
    sphere_m = m3d.Manifold.sphere(10.0, 32).translate([45.0, 0.0, 20.0])
    sphere_vol_orig = float(sphere_m.volume())
    sphere = _m3d_to_trimesh(sphere_m)

    combined = trimesh.util.concatenate([broken_primary, sphere])
    in_stl = _write_raw_stl(combined, tmp_path / "broken_plus_sphere.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["repair"]["tier_used"] == "tier1_local_pymeshlab"
    assert rep["preserved_parts_count"] == 1

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    parts = list(out_mesh.split(only_watertight=False))
    assert len(parts) == 2
    floating = max(parts, key=lambda p: float(p.centroid[0]))
    assert math.isclose(float(floating.volume), sphere_vol_orig, rel_tol=1e-4)


def test_fidelity_guard_rejects_carved_chunk() -> None:
    """Fidelity guard must reject a repaired mesh missing a large chunk despite same bbox."""
    orig = _m3d_to_trimesh(m3d.Manifold.cube([30.0, 30.0, 30.0]).translate([-15.0, -15.0, 0.0]))
    orig_samples = hp.sample_surface_points(orig, n_samples=3000, seed=42)

    # Carve a huge chunk out of the middle while keeping identical X/Y/Z outer extents
    outer = m3d.Manifold.cube([30.0, 30.0, 30.0]).translate([-15.0, -15.0, 0.0])
    bite = m3d.Manifold.cube([20.0, 20.0, 22.0]).translate([-10.0, -10.0, 4.0]).translate([6.0, 0.0, 0.0])
    carved = _m3d_to_trimesh(outer - bite)
    assert np.allclose(carved.extents, orig.extents, atol=1e-4)

    health = hp.audit_mesh_health(carved)
    assert health.is_clean
    fidelity = hp.check_repair_fidelity(carved, carved, health, orig.extents, orig_samples)
    assert not fidelity.passed
    assert fidelity.coverage_pct < 95.0


def test_save_repaired_and_report_json(tmp_path: Path) -> None:
    """--save-repaired writes an atomic watertight pre-hollow STL and populates JSON metrics."""
    mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    broken = trimesh.Trimesh(
        vertices=mesh.vertices.copy(), faces=mesh.faces[:-1].copy(), process=False
    )
    in_stl = _write_raw_stl(broken, tmp_path / "broken.stl")
    saved_rep = tmp_path / "pre_hollow_repaired.stl"
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "report.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--save-repaired",
        str(saved_rep),
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    assert saved_rep.exists()
    repaired_mesh = trimesh.load_mesh(str(saved_rep), process=True)
    assert repaired_mesh.is_watertight
    assert len(repaired_mesh.split(only_watertight=False)) == 1
    assert list(tmp_path.glob("*.tmp")) == []

    rep = json.loads(rep_path.read_text())
    assert "input_health" in rep and "repair" in rep
    assert rep["repair"]["repaired"] is True
    assert rep["repair"]["saved_repaired_path"] == str(saved_rep)
    assert rep["repair"]["coverage_pct"] >= 95.0
    assert rep["repair"]["p95_surface_deviation_mm"] >= 0.0
    assert rep["repair"]["repaired_health"]["is_clean"] is True


def test_repair_reorient_exception_escalates_and_local_fails_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PyMeshLabException in Tier 1 reorient/close_holes must never crash as UNEXPECTED ERROR."""
    import pymeshlab as pml

    real_meshset = pml.MeshSet

    # Build a broken pedestal with stacked non-manifold edge fins + open hole
    # plus a clean isolated sphere to verify healthy components stay intact.
    ped = _m3d_to_trimesh(_make_standard_pedestal_model())
    verts = np.asarray(ped.vertices, dtype=np.float64).copy()
    faces = np.asarray(ped.faces, dtype=np.int64).copy()
    a, b = int(faces[0, 0]), int(faces[0, 1])
    mid = 0.5 * (verts[a] + verts[b])
    radial = np.array([mid[0], mid[1], 0.0])
    rn = float(np.linalg.norm(radial))
    base_dir = (radial / rn) if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    t1 = len(verts)
    t2 = len(verts) + 1
    verts = np.vstack([verts, mid + base_dir * 2.0, mid + base_dir * 2.0 + np.array([0.0, 0.0, 1.5])])
    stacked_fins = np.array([[a, b, t1], [a, b, t2]], dtype=np.int64)
    # Also delete one unrelated face to open a boundary hole
    drop_idx = next(i for i in range(1, len(faces)) if a not in faces[i] and b not in faces[i])
    kept_faces = np.delete(faces, drop_idx, axis=0)
    broken_ped = trimesh.Trimesh(
        vertices=verts, faces=np.vstack([kept_faces, stacked_fins]), process=False
    )

    sphere_m = m3d.Manifold.sphere(10.0, 32).translate([45.0, 0.0, 20.0])
    sphere_vol_orig = float(sphere_m.volume())
    sphere = _m3d_to_trimesh(sphere_m)
    combined = trimesh.util.concatenate([broken_ped, sphere])

    in_stl = _write_raw_stl(combined, tmp_path / "broken_reorient.stl")

    # 1. meshing_re_orient_faces_coherently raises PyMeshLabException
    class _ReorientFailMeshSet(real_meshset):
        def meshing_re_orient_faces_coherently(self, *args: object, **kwargs: object) -> None:
            raise pml.PyMeshLabException(
                "Failed to apply filter: meshing_re_orient_faces_coherently\n"
                "Details: Mesh has some not 2-manifold faces, Orientability requires manifoldness"
            )

    monkeypatch.setattr(pml, "MeshSet", _ReorientFailMeshSet)

    out_auto = tmp_path / "reorient_auto.stl"
    rep_auto = tmp_path / "reorient_auto.json"
    rc_auto = hp.main(
        [
            str(in_stl),
            "-o",
            str(out_auto),
            "--shell-thickness",
            "2.5",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--repair-mode",
            "auto",
            "--no-progress",
            "--report-json",
            str(rep_auto),
        ]
    )
    cap_auto = capsys.readouterr()
    assert rc_auto == 0, f"stderr:\n{cap_auto.err}"
    assert "UNEXPECTED ERROR" not in cap_auto.err
    assert "meshing_re_orient_faces_coherently" in cap_auto.err
    assert "Tier 2" in cap_auto.err
    rep = json.loads(rep_auto.read_text())
    assert rep["repair"]["tier_used"] == "tier2_alpha_wrap"
    assert rep["repair"]["repaired_health"]["is_clean"] is True
    assert rep["punched_shell_count"] == 1
    assert rep["preserved_parts_count"] == 1
    out_mesh = trimesh.load_mesh(str(out_auto), process=True)
    assert out_mesh.is_watertight
    assert math.isclose(float(out_mesh.bounds[0, 2]), 0.0, abs_tol=1e-3)
    parts = list(out_mesh.split(only_watertight=False))
    assert len(parts) == 2
    floating = max(parts, key=lambda p: float(p.centroid[0]))
    assert math.isclose(float(floating.volume), sphere_vol_orig, rel_tol=1e-4)

    out_local = tmp_path / "reorient_local.stl"
    rc_local = hp.main(
        [
            str(in_stl),
            "-o",
            str(out_local),
            "--shell-thickness",
            "2.5",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--repair-mode",
            "local",
            "--no-progress",
        ]
    )
    cap_local = capsys.readouterr()
    assert rc_local == 1
    assert "UNEXPECTED ERROR" not in cap_local.err
    assert "meshing_re_orient_faces_coherently" in cap_local.err
    assert "not 2-manifold" in cap_local.err
    assert "non_manifold_edges=" in cap_local.err
    assert "boundary_edges=" in cap_local.err
    assert "--repair-mode auto" in cap_local.err
    assert not out_local.exists()

    # 2. meshing_close_holes raises PyMeshLabException
    class _CloseHolesFailMeshSet(real_meshset):
        def meshing_close_holes(self, *args: object, **kwargs: object) -> None:
            raise pml.PyMeshLabException(
                "Failed to apply filter: meshing_close_holes\n"
                "Details: Mesh has some not 2-manifold faces, Orientability requires manifoldness"
            )

    monkeypatch.setattr(pml, "MeshSet", _CloseHolesFailMeshSet)

    out_close_auto = tmp_path / "close_auto.stl"
    rep_close_auto = tmp_path / "close_auto.json"
    rc_close_auto = hp.main(
        [
            str(in_stl),
            "-o",
            str(out_close_auto),
            "--shell-thickness",
            "2.5",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--repair-mode",
            "auto",
            "--no-progress",
            "--report-json",
            str(rep_close_auto),
        ]
    )
    cap_close_auto = capsys.readouterr()
    assert rc_close_auto == 0, f"stderr:\n{cap_close_auto.err}"
    assert "UNEXPECTED ERROR" not in cap_close_auto.err
    assert "meshing_close_holes" in cap_close_auto.err
    assert "Tier 2" in cap_close_auto.err
    rep_close = json.loads(rep_close_auto.read_text())
    assert rep_close["repair"]["tier_used"] == "tier2_alpha_wrap"
    assert rep_close["repair"]["repaired_health"]["is_clean"] is True
    assert trimesh.load_mesh(str(out_close_auto), process=True).is_watertight

    out_close_local = tmp_path / "close_local.stl"
    rc_close_local = hp.main(
        [
            str(in_stl),
            "-o",
            str(out_close_local),
            "--shell-thickness",
            "2.5",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--repair-mode",
            "local",
            "--no-progress",
        ]
    )
    cap_close_local = capsys.readouterr()
    assert rc_close_local == 1
    assert "UNEXPECTED ERROR" not in cap_close_local.err
    assert "meshing_close_holes" in cap_close_local.err
    assert "--repair-mode auto" in cap_close_local.err
    assert not out_close_local.exists()

    # 3. Tier 2 generate_alpha_wrap failing all backoff attempts exits 1 cleanly
    wrap_calls = 0

    class _WrapFailMeshSet(_ReorientFailMeshSet):
        def generate_alpha_wrap(self, *args: object, **kwargs: object) -> None:
            nonlocal wrap_calls
            wrap_calls += 1
            raise pml.PyMeshLabException("Simulated CGAL alpha wrap failure")

    monkeypatch.setattr(pml, "MeshSet", _WrapFailMeshSet)

    out_wrap_fail = tmp_path / "wrap_fail.stl"
    rc_wrap_fail = hp.main(
        [
            str(in_stl),
            "-o",
            str(out_wrap_fail),
            "--shell-thickness",
            "2.5",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--repair-mode",
            "auto",
            "--no-progress",
        ]
    )
    cap_wrap_fail = capsys.readouterr()
    assert rc_wrap_fail == 1
    assert wrap_calls >= 2
    assert "UNEXPECTED ERROR" not in cap_wrap_fail.err
    assert "Alpha Wrap failed" in cap_wrap_fail.err
    assert not out_wrap_fail.exists()


def test_repair_post_close_holes_non_manifold_cleanup_and_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup re-runs after meshing_close_holes and get_topological_measures guards orientation."""
    import pymeshlab as pml

    real_meshset = pml.MeshSet

    # Create a pedestal mesh with 2 non-adjacent deleted faces (open boundary loops)
    mesh = _m3d_to_trimesh(_make_standard_pedestal_model())
    faces = np.asarray(mesh.faces, dtype=np.int64)
    drop = {0}
    used_v = set(faces[0].tolist())
    for i in range(1, len(faces)):
        fv = set(faces[i].tolist())
        if not (fv & used_v):
            drop.add(i)
            break
    keep = np.array([i for i in range(len(faces)) if i not in drop], dtype=np.int64)
    broken = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces[keep], process=False)

    # Part A: Inject a non-manifold fin right after the first meshing_close_holes call
    calls: list[str] = []
    injected = False

    class _PostCloseInjectMeshSet(real_meshset):
        def meshing_remove_duplicate_faces(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_remove_duplicate_faces")
            return super().meshing_remove_duplicate_faces(*args, **kwargs)

        def meshing_remove_null_faces(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_remove_null_faces")
            return super().meshing_remove_null_faces(*args, **kwargs)

        def meshing_repair_non_manifold_edges(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_repair_non_manifold_edges")
            return super().meshing_repair_non_manifold_edges(*args, **kwargs)

        def meshing_repair_non_manifold_vertices(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_repair_non_manifold_vertices")
            return super().meshing_repair_non_manifold_vertices(*args, **kwargs)

        def meshing_remove_unreferenced_vertices(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_remove_unreferenced_vertices")
            return super().meshing_remove_unreferenced_vertices(*args, **kwargs)

        def get_topological_measures(self) -> dict[str, object]:
            calls.append("get_topological_measures")
            return super().get_topological_measures()

        def meshing_close_holes(self, *args: object, **kwargs: object) -> object:
            nonlocal injected
            calls.append("meshing_close_holes")
            res = super().meshing_close_holes(*args, **kwargs)
            if not injected:
                injected = True
                cur = self.current_mesh()
                cv = np.asarray(cur.vertex_matrix(), dtype=np.float64)
                cf = np.asarray(cur.face_matrix(), dtype=np.int32)
                ea, eb = int(cf[0, 0]), int(cf[0, 1])
                mid = 0.5 * (cv[ea] + cv[eb])
                tip = len(cv)
                new_v = np.vstack([cv, mid + np.array([0.0, 0.0, 2.0])])
                new_f = np.vstack([cf, np.array([[ea, eb, tip]], dtype=np.int32)])
                self.clear()
                self.add_mesh(pml.Mesh(vertex_matrix=new_v, face_matrix=new_f), "injected")
            return res

        def meshing_re_orient_faces_coherently(self, *args: object, **kwargs: object) -> object:
            calls.append("meshing_re_orient_faces_coherently")
            return super().meshing_re_orient_faces_coherently(*args, **kwargs)

    monkeypatch.setattr(pml, "MeshSet", _PostCloseInjectMeshSet)

    fixed_mesh, fixed_health, err = hp._repair_component_pymeshlab_local(broken)
    assert injected is True
    assert err is None
    assert fixed_health.is_clean is True
    assert len(fixed_mesh.faces) > 0

    close_idx = calls.index("meshing_close_holes")
    reorient_idx = calls.index("meshing_re_orient_faces_coherently")
    assert "get_topological_measures" in calls[:close_idx]
    between = calls[close_idx + 1 : reorient_idx]
    for required in (
        "meshing_remove_duplicate_faces",
        "meshing_remove_null_faces",
        "meshing_repair_non_manifold_edges",
        "meshing_repair_non_manifold_vertices",
        "meshing_remove_unreferenced_vertices",
        "get_topological_measures",
    ):
        assert required in between, f"Expected {required} between close_holes and reorient: {between}"

    # Part B: Persistent non-manifold measures skip close_holes & reorient and stop early
    guard_calls: list[str] = []

    class _AlwaysNonManifoldMeshSet(real_meshset):
        def meshing_remove_duplicate_faces(self, *args: object, **kwargs: object) -> object:
            guard_calls.append("meshing_remove_duplicate_faces")
            return super().meshing_remove_duplicate_faces(*args, **kwargs)

        def get_topological_measures(self) -> dict[str, object]:
            guard_calls.append("get_topological_measures")
            return {
                "boundary_edges": 3,
                "connected_components_number": 1,
                "edges_number": 100,
                "faces_number": int(self.current_mesh().face_number()),
                "genus": -1,
                "incident_faces_on_non_two_manifold_edges": 6,
                "incident_faces_on_non_two_manifold_vertices": 5,
                "is_mesh_two_manifold": False,
                "non_two_manifold_edges": 2,
                "non_two_manifold_vertices": 1,
                "number_holes": -1,
                "unreferenced_vertices": 0,
                "vertices_number": int(self.current_mesh().vertex_number()),
            }

        def meshing_close_holes(self, *args: object, **kwargs: object) -> object:
            guard_calls.append("meshing_close_holes")
            return super().meshing_close_holes(*args, **kwargs)

        def meshing_re_orient_faces_coherently(self, *args: object, **kwargs: object) -> object:
            guard_calls.append("meshing_re_orient_faces_coherently")
            return super().meshing_re_orient_faces_coherently(*args, **kwargs)

    monkeypatch.setattr(pml, "MeshSet", _AlwaysNonManifoldMeshSet)

    _, _, guard_err = hp._repair_component_pymeshlab_local(broken)
    assert "meshing_close_holes" not in guard_calls
    assert "meshing_re_orient_faces_coherently" not in guard_calls
    # Counts stop decreasing on iteration 2, so <= 2 inner cleanup iterations per pass (<= 6 across 3 passes)
    assert guard_calls.count("meshing_remove_duplicate_faces") <= 6
    assert guard_err is not None
    assert "non-manifold" in guard_err.lower()


# ---------------------------------------------------------------------------
# 9. Tier 4: --explore-body Inconspicuous Body Drain-Hole Placement
# ---------------------------------------------------------------------------


def _make_stilt_isolated_torso() -> m3d.Manifold:
    """Wide thin pedestal + two thin solid stilts (d=2.4mm < hole_d=3.5mm) + large hollow torso."""
    pedestal = m3d.Manifold.cylinder(4.0, 22.0, 22.0, 48, False)
    leg_l = m3d.Manifold.cylinder(15.0, 1.2, 1.2, 24, False).translate([-8.0, 0.0, 4.0])
    leg_r = m3d.Manifold.cylinder(15.0, 1.2, 1.2, 24, False).translate([8.0, 0.0, 4.0])
    torso = m3d.Manifold.cube([30.0, 22.0, 24.0]).translate([-15.0, -11.0, 18.0])
    return pedestal + leg_l + leg_r + torso


def test_explore_body_stilt_isolated_torso(tmp_path: Path) -> None:
    """Default & --allow-angled-fallback exit 2; --explore-body succeeds on underside."""
    in_stl = _write_stl(_make_stilt_isolated_torso(), tmp_path / "stilt_torso.stl")

    out_default = tmp_path / "default.stl"
    res_def = _run_cli(
        str(in_stl),
        "-o",
        str(out_default),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
    )
    assert res_def.returncode == 2
    assert not out_default.exists()
    assert "--allow-angled-fallback" in res_def.stderr

    out_fb = tmp_path / "fb.stl"
    res_fb = _run_cli(
        str(in_stl),
        "-o",
        str(out_fb),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--allow-angled-fallback",
    )
    assert res_fb.returncode == 2
    assert not out_fb.exists()
    assert "--explore-body" in res_fb.stderr

    out_body = tmp_path / "body.stl"
    rep_path = tmp_path / "body.json"
    res_body = _run_cli(
        str(in_stl),
        "-o",
        str(out_body),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--report-json",
        str(rep_path),
    )
    assert res_body.returncode == 0, f"stderr:\n{res_body.stderr}"
    assert out_body.exists()

    rep = json.loads(rep_path.read_text())
    assert rep["explore_body"] is True
    assert rep["allow_angled_fallback"] is True
    assert rep["punched_shell_count"] == 1
    assert rep["tier_counts"]["body_inconspicuous"] == 1
    assert all(v > 0.0 for v in rep["per_hole_breach_intersection_mm3"])
    h = rep["holes"][0]
    assert h["kind"] == "body_inconspicuous"
    assert h["entry_xyz"][2] < 24.0, f"Expected lower underside placement, got {h['entry_xyz']}"
    sb = h["score_breakdown"]
    assert set(sb.keys()) == {"elev", "down", "occ", "smooth", "tilt", "rear", "total"}
    assert 0.0 <= sb["total"] <= 1.0
    assert sb["rear"] is None

    out_mesh = trimesh.load_mesh(str(out_body), process=True)
    assert out_mesh.is_watertight
    assert len(out_mesh.split(only_watertight=False, repair=False)) == 1


def test_explore_body_inconspicuous_and_front_axis(tmp_path: Path) -> None:
    """Prefers smooth underside over spiky top, and --front-axis pushes hole to rear."""
    # 1. Spiky top vs smooth underside on stilt-isolated torso
    base = _make_stilt_isolated_torso()
    spikes = []
    for sx in (-9.0, -3.0, 3.0, 9.0):
        for sy in (-5.0, 5.0):
            cone = m3d.Manifold.cylinder(6.0, 2.2, 0.2, 12, False).translate([sx, sy, 42.0])
            spikes.append(cone)
    spiky = base
    for sp_m in spikes:
        spiky = spiky + sp_m
    in_spiky = _write_stl(spiky, tmp_path / "spiky.stl")
    out_spiky = tmp_path / "spiky_out.stl"
    rep_spiky = tmp_path / "spiky.json"

    res_spiky = _run_cli(
        str(in_spiky),
        "-o",
        str(out_spiky),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--report-json",
        str(rep_spiky),
    )
    assert res_spiky.returncode == 0, res_spiky.stderr
    r_sp = json.loads(rep_spiky.read_text())
    hs = r_sp["holes"][0]
    assert hs["entry_xyz"][2] < 24.0
    assert hs["score_breakdown"]["smooth"] > 0.7

    # 2. Symmetric torso (with flat bottom blocked by pedestal/stilts + hovering shield
    #    underneath so Tier 4 must choose a vertical side wall!) tests --front-axis cleanly.
    torso_base = _make_stilt_isolated_torso()
    # Attach a thin blocker slab 1.5 mm beneath the torso underside (disconnected preserved part)
    # so the horizontal underside is blocked, forcing selection between +Y and -Y side walls.
    stilt_clear = (
        m3d.Manifold.cylinder(4.0, 1.8, 1.8, 24, False).translate([-8.0, 0.0, 14.0])
        + m3d.Manifold.cylinder(4.0, 1.8, 1.8, 24, False).translate([8.0, 0.0, 14.0])
    )
    blocker = m3d.Manifold.cube([34.0, 26.0, 1.5]).translate([-17.0, -13.0, 15.0]) - stilt_clear
    # Slightly raise bottom of stilts/pedestal blocker clearance via single pedestal with side-blocked bottom
    sym_mesh = trimesh.util.concatenate([_m3d_to_trimesh(torso_base), _m3d_to_trimesh(blocker)])
    in_sym = _write_stl(sym_mesh, tmp_path / "sym_front.stl")

    out_neg_y = tmp_path / "neg_y.stl"
    rep_neg_y = tmp_path / "neg_y.json"
    out_pos_y = tmp_path / "pos_y.stl"
    rep_pos_y = tmp_path / "pos_y.json"

    r_neg = _run_cli(
        str(in_sym),
        "-o",
        str(out_neg_y),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--front-axis",
        "-y",
        "--report-json",
        str(rep_neg_y),
    )
    r_pos = _run_cli(
        str(in_sym),
        "-o",
        str(out_pos_y),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--front-axis",
        "+y",
        "--report-json",
        str(rep_pos_y),
    )
    assert r_neg.returncode == 0, r_neg.stderr
    assert r_pos.returncode == 0, r_pos.stderr
    hn = json.loads(rep_neg_y.read_text())["holes"][0]
    hp_info = json.loads(rep_pos_y.read_text())["holes"][0]
    assert hn["score_breakdown"]["rear"] is not None
    assert hn["entry_xyz"][1] > 1.0, f"With --front-axis -y, expected +Y rear, got {hn['entry_xyz']}"
    assert hp_info["entry_xyz"][1] < -1.0, (
        f"With --front-axis +y, expected -Y rear, got {hp_info['entry_xyz']}"
    )


def test_explore_body_no_collateral_piercing(tmp_path: Path) -> None:
    """Hovering shield 1.5 mm beneath torso underside blocks holes & stays unpierced."""
    torso_base = _make_stilt_isolated_torso()
    # Shield sits 1.5 mm below torso bottom (Z=18.0 -> shield top at Z=16.5, bottom Z=15.0)
    stilt_clear = (
        m3d.Manifold.cylinder(4.0, 1.8, 1.8, 24, False).translate([-8.0, 0.0, 14.0])
        + m3d.Manifold.cylinder(4.0, 1.8, 1.8, 24, False).translate([8.0, 0.0, 14.0])
    )
    shield_m = m3d.Manifold.cube([34.0, 26.0, 1.5]).translate([-17.0, -13.0, 15.0]) - stilt_clear
    shield_vol = float(shield_m.volume())
    combined = trimesh.util.concatenate([_m3d_to_trimesh(torso_base), _m3d_to_trimesh(shield_m)])

    in_stl = _write_stl(combined, tmp_path / "with_shield.stl")
    out_stl = tmp_path / "out.stl"
    rep_path = tmp_path / "rep.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--body-min-clearance",
        "2.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    h = rep["holes"][0]
    assert h["kind"] == "body_inconspicuous"
    # Must NOT sit on the blocked underside pointing straight down into the shield
    assert not (h["entry_xyz"][2] <= 18.2 and h["surface_normal_xyz"][2] > 0.7), (
        f"Hole pierced toward blocked shield: {h}"
    )

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    parts = list(out_mesh.split(only_watertight=False, repair=False))
    assert len(parts) == 2
    shield_out = min(parts, key=lambda p: abs(float(p.volume) - shield_vol))
    assert math.isclose(float(shield_out.volume), shield_vol, rel_tol=1e-4)


@pytest.mark.parametrize("num_holes", [2, 3])
def test_explore_body_multi_hole_packing(tmp_path: Path, num_holes: int) -> None:
    """Multi-hole Tier 4 placement honors exact 3D min_hole_spacing and breaches cavity."""
    in_stl = _write_stl(_make_stilt_isolated_torso(), tmp_path / f"multi_{num_holes}.stl")
    out_stl = tmp_path / f"multi_out_{num_holes}.stl"
    rep_path = tmp_path / f"multi_{num_holes}.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        str(num_holes),
        "--hole-diameter",
        "3.5",
        "--explore-body",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    rep = json.loads(rep_path.read_text())
    assert rep["punched_shell_count"] == 1
    assert rep["tier_counts"]["body_inconspicuous"] == num_holes
    assert len(rep["holes"]) == num_holes
    assert all(v > 0.0 for v in rep["per_hole_breach_intersection_mm3"])
    _assert_pairwise_3d_spacing(rep["holes"], rep["min_hole_spacing_mm"])
    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    assert len(out_mesh.split(only_watertight=False, repair=False)) == 1


# ---------------------------------------------------------------------------
# 10. Hollowing Necessity Assessment (Auto-Exit 3 & --override-check)
# ---------------------------------------------------------------------------


def _make_small_miniature() -> m3d.Manifold:
    """32 mm tabletop miniature: 25 mm x 3 mm base + 14 mm x 29 mm body (~5.9 mL solid)."""
    base = m3d.Manifold.cylinder(3.0, 12.5, 12.5, 48, False)
    body = m3d.Manifold.cylinder(29.0, 7.0, 7.0, 48, False).translate([0.0, 0.0, 3.0])
    return base + body


def test_check_model_small_miniature_skip_and_warn(tmp_path: Path) -> None:
    in_stl = _write_stl(_make_small_miniature(), tmp_path / "miniature.stl")

    # Default (no flag): automatically skips hollowing and exits 3
    out_skip = tmp_path / "should_skip.stl"
    rep_skip = tmp_path / "skip.json"
    res_skip = _run_cli(
        str(in_stl),
        "-o",
        str(out_skip),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--report-json",
        str(rep_skip),
    )
    assert res_skip.returncode == 3, f"stderr:\n{res_skip.stderr}"
    assert not out_skip.exists()
    assert rep_skip.exists()
    j_skip = json.loads(rep_skip.read_text())
    hc = j_skip["hollow_check"]
    assert hc["needs_hollowing"] is False
    assert hc["override_check"] is False
    assert hc["skipped"] is True
    assert hc["cavity_volume_ml"] > 0.0
    assert hc["triggers_fired"] == []
    assert "SKIPPED:" in res_skip.stderr
    assert "--override-check" in res_skip.stderr

    # With --override-check: warns clearly on stderr and proceeds normally
    out_warn = tmp_path / "proceed.stl"
    rep_warn = tmp_path / "proceed.json"
    res_warn = _run_cli(
        str(in_stl),
        "-o",
        str(out_warn),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--override-check",
        "--report-json",
        str(rep_warn),
    )
    assert res_warn.returncode == 0, f"stderr:\n{res_warn.stderr}"
    assert out_warn.exists()
    assert "WARNING:" in res_warn.stderr
    assert "printing solid is recommended" in res_warn.stderr
    j_warn = json.loads(rep_warn.read_text())
    assert j_warn["hollow_check"]["needs_hollowing"] is False
    assert j_warn["hollow_check"]["override_check"] is True
    assert j_warn["hollow_check"]["skipped"] is False
    assert trimesh.load_mesh(str(out_warn), process=True).is_watertight


def test_check_model_empty_cavity_exit_3_vs_exit_1(tmp_path: Path) -> None:
    slender = m3d.Manifold.cylinder(40.0, 3.0, 3.0, 32, False)
    in_stl = _write_stl(slender, tmp_path / "slender.stl")

    # Default (no flag): clean early exit 3
    out_skip = tmp_path / "slender_skip.stl"
    rep_skip = tmp_path / "slender_skip.json"
    res_skip = _run_cli(
        str(in_stl),
        "-o",
        str(out_skip),
        "--shell-thickness",
        "3.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--report-json",
        str(rep_skip),
    )
    assert res_skip.returncode == 3, f"stderr:\n{res_skip.stderr}"
    assert not out_skip.exists()
    hc = json.loads(rep_skip.read_text())["hollow_check"]
    assert hc["needs_hollowing"] is False
    assert hc["override_check"] is False
    assert hc["skipped"] is True
    assert hc["cavity_volume_ml"] == 0.0

    # With --override-check: empty cavity still fails with exit 1
    out_err = tmp_path / "slender_err.stl"
    res_err = _run_cli(
        str(in_stl),
        "-o",
        str(out_err),
        "--shell-thickness",
        "3.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--override-check",
    )
    assert res_err.returncode == 1
    assert not out_err.exists()


def test_check_model_tall_spindly_on_wide_pedestal(tmp_path: Path) -> None:
    """80 mm tall thin pillar (d=10 mm) on wide 50 mm x 4 mm base -> still exit 3."""
    base = m3d.Manifold.cylinder(4.0, 25.0, 25.0, 48, False)
    pillar = m3d.Manifold.cylinder(76.0, 5.0, 5.0, 32, False).translate([0.0, 0.0, 4.0])
    in_stl = _write_stl(base + pillar, tmp_path / "spindly_tall.stl")

    out_stl = tmp_path / "should_not_exist.stl"
    rep_path = tmp_path / "spindly.json"
    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 3, f"stderr:\n{res.stderr}"
    assert not out_stl.exists()
    hc = json.loads(rep_path.read_text())["hollow_check"]
    assert hc["max_slice_area_cm2"] >= 15.0
    assert hc["needs_hollowing"] is False
    assert hc["skipped"] is True


def test_check_model_large_bulky_proceeds(tmp_path: Path) -> None:
    """Large bulky model passes necessity check and triggers resin_savings + thick_solid_core."""
    ped = m3d.Manifold.cylinder(8.0, 25.0, 25.0, 48, False)
    torso = m3d.Manifold.cylinder(42.0, 22.0, 22.0, 48, False).translate([0.0, 0.0, 8.0])
    in_stl = _write_stl(ped + torso, tmp_path / "bulky.stl")
    out_stl = tmp_path / "bulky_out.stl"
    rep_path = tmp_path / "bulky.json"

    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--report-json",
        str(rep_path),
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    assert out_stl.exists()
    hc = json.loads(rep_path.read_text())["hollow_check"]
    assert hc["needs_hollowing"] is True
    assert hc["override_check"] is False
    assert hc["skipped"] is False
    assert "resin_savings" in hc["triggers_fired"]
    assert "thick_solid_core" in hc["triggers_fired"]
    assert trimesh.load_mesh(str(out_stl), process=True).is_watertight


def test_check_model_custom_threshold_overrides(tmp_path: Path) -> None:
    """Overriding threshold flags cleanly flips a borderline model's decision."""
    borderline = m3d.Manifold.cylinder(36.0, 10.5, 10.5, 48, False)
    in_stl = _write_stl(borderline, tmp_path / "borderline.stl")

    # With default thresholds (solid dia ~21 < 22, cavity ~5.5-6.5 < 15 mL) -> exit 3
    out_def = tmp_path / "def_skip.stl"
    rep_def = tmp_path / "def_skip.json"
    res_def = _run_cli(
        str(in_stl),
        "-o",
        str(out_def),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--report-json",
        str(rep_def),
    )
    assert res_def.returncode == 3, f"stderr:\n{res_def.stderr}"
    assert not out_def.exists()
    hc_def = json.loads(rep_def.read_text())["hollow_check"]
    assert hc_def["needs_hollowing"] is False

    # Lowering thresholds flips decision to proceed -> exit 0
    out_ovr = tmp_path / "ovr_ok.stl"
    rep_ovr = tmp_path / "ovr_ok.json"
    res_ovr = _run_cli(
        str(in_stl),
        "-o",
        str(out_ovr),
        "--shell-thickness",
        "2.0",
        "--num-holes",
        "1",
        "--hole-diameter",
        "3.0",
        "--min-savings-ml",
        "4.0",
        "--min-solid-diameter-mm",
        "18.0",
        "--report-json",
        str(rep_ovr),
    )
    assert res_ovr.returncode == 0, f"stderr:\n{res_ovr.stderr}"
    assert out_ovr.exists()
    hc_ovr = json.loads(rep_ovr.read_text())["hollow_check"]
    assert hc_ovr["needs_hollowing"] is True
    assert hc_ovr["thresholds"]["min_savings_ml"] == 4.0
    assert hc_ovr["thresholds"]["min_solid_diameter_mm"] == 18.0


# ---------------------------------------------------------------------------
# 11. Guaranteed Termination, Impossibility Diagnostics & CLI Progress
# ---------------------------------------------------------------------------


def _make_elevated_torso(
    size_xyz: tuple[float, float, float],
    *,
    torso_z_min: float = 18.0,
    stilt_radius: float = 1.0,
    pedestal_radius: float = 20.0,
    pedestal_height: float = 4.0,
) -> m3d.Manifold:
    """Create a wide thin pedestal supporting an elevated rectangular torso on thin stilts."""
    sx, sy, sz = size_xyz
    pedestal = m3d.Manifold.cylinder(pedestal_height, pedestal_radius, pedestal_radius, 48, False)
    stilt_x = max(0.0, min(0.28 * sx, pedestal_radius - stilt_radius - 2.0))
    stilt_h = torso_z_min - pedestal_height + 1.0
    leg_l = m3d.Manifold.cylinder(stilt_h, stilt_radius, stilt_radius, 20, False).translate(
        [-stilt_x, 0.0, pedestal_height]
    )
    leg_r = m3d.Manifold.cylinder(stilt_h, stilt_radius, stilt_radius, 20, False).translate(
        [stilt_x, 0.0, pedestal_height]
    )
    torso = m3d.Manifold.cube([sx, sy, sz]).translate([-0.5 * sx, -0.5 * sy, torso_z_min])
    return pedestal + leg_l + leg_r + torso


def _make_bar_cage_around_box(
    size_xyz: tuple[float, float, float],
    *,
    z_min: float,
    gap: float = 1.0,
    bar_thickness: float = 0.8,
    spacing: float = 4.0,
) -> m3d.Manifold:
    """Build a dense lattice cage surrounding a box on all 6 faces with ``gap`` clearance."""
    sx, sy, sz = size_xyz
    x0, x1 = -0.5 * sx - gap - bar_thickness, 0.5 * sx + gap + bar_thickness
    y0, y1 = -0.5 * sy - gap - bar_thickness, 0.5 * sy + gap + bar_thickness
    z0, z1 = z_min - gap - bar_thickness, z_min + sz + gap + bar_thickness
    lx, ly, lz = x1 - x0, y1 - y0, z1 - z0
    bars: list[m3d.Manifold] = []

    xs = np.arange(x0, x1 + 1e-6, spacing)
    ys = np.arange(y0, y1 + 1e-6, spacing)
    zs = np.arange(z0, z1 + 1e-6, spacing)

    # Bottom and top faces: bars running along Y and X
    for z_face in (z0, z1 - bar_thickness):
        for xv in xs:
            bars.append(m3d.Manifold.cube([bar_thickness, ly, bar_thickness]).translate([float(xv), y0, z_face]))
    # +X / -X faces: bars running along Z
    for x_face in (x0, x1 - bar_thickness):
        for yv in ys:
            bars.append(m3d.Manifold.cube([bar_thickness, bar_thickness, lz]).translate([x_face, float(yv), z0]))
    # +Y / -Y faces: bars running along Z
    for y_face in (y0, y1 - bar_thickness):
        for xv in xs:
            bars.append(m3d.Manifold.cube([bar_thickness, bar_thickness, lz]).translate([float(xv), y_face, z0]))
    # Wrap horizontal bands on all 4 vertical sides to connect every bar into one manifold
    for zv in zs:
        bars.append(m3d.Manifold.cube([lx, bar_thickness, bar_thickness]).translate([x0, y0, float(zv)]))
        bars.append(m3d.Manifold.cube([lx, bar_thickness, bar_thickness]).translate([x0, y1 - bar_thickness, float(zv)]))
        bars.append(m3d.Manifold.cube([bar_thickness, ly, bar_thickness]).translate([x0, y0, float(zv)]))
        bars.append(m3d.Manifold.cube([bar_thickness, ly, bar_thickness]).translate([x1 - bar_thickness, y0, float(zv)]))

    return m3d.Manifold.batch_boolean(bars, m3d.OpType.Add)


def test_explore_body_impossible_cavity_too_narrow(tmp_path: Path) -> None:
    """Fast-fail exit 2 when max inscribed cavity diameter < requested --hole-diameter."""
    # Torso Y width = 7.5 mm with shell_thickness=2.0 -> cavity width ~3.5 mm (< 6.0 mm hole).
    model = _make_elevated_torso((30.0, 7.5, 20.0), torso_z_min=18.0, stilt_radius=1.2)
    in_stl = _write_stl(model, tmp_path / "narrow_cavity.stl")
    out_stl = tmp_path / "should_not_exist.stl"
    rep_path = tmp_path / "narrow_report.json"

    t0 = time.perf_counter()
    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.0",
        "--voxel-size",
        "0.5",
        "--closing-radius",
        "1.0",
        "--hole-diameter",
        "6.0",
        "--num-holes",
        "1",
        "--explore-body",
        "--override-check",
        "--report-json",
        str(rep_path),
        timeout=10.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"Took too long: {elapsed:.2f}s"
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}: {res.stderr}"
    assert not out_stl.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    assert "cavity_too_narrow" in res.stderr
    assert "--hole-diameter" in res.stderr

    rep = json.loads(rep_path.read_text())
    assert rep["rejection_stats"]["cavity_too_narrow"] >= 1
    assert rep["max_cavity_inscribed_diameter_mm"] < 6.0
    assert rep["placed_holes_count"] == 0
    assert rep["requested_holes_count"] == 1
    assert any("--hole-diameter" in r for r in rep["recommendations"])


def test_explore_body_impossible_externally_blocked_cage(tmp_path: Path) -> None:
    """Cage-enclosed elevated torso terminates cleanly with exit 2 and clearance diagnostics."""
    size_xyz = (20.0, 20.0, 20.0)
    torso_z_min = 18.0
    base = _make_elevated_torso(
        size_xyz, torso_z_min=torso_z_min, stilt_radius=1.0, pedestal_radius=18.0
    )

    # Subcase A: Bar cage connected to primary body by thin corner posts.
    # gap=2.0 sits outside Phase B's patch_r (1.6 + 0.2 = 1.8) so flat torso patches
    # pass smoothness checks, then collide with the cage bars inside body_min_clearance=4.0.
    cage_conn = _make_bar_cage_around_box(
        size_xyz, z_min=torso_z_min, gap=2.0, bar_thickness=1.2, spacing=2.6
    )
    post_pts = [(-12.6, -12.6), (12.6, -12.6), (-12.6, 12.6), (12.6, 12.6)]
    posts = [
        m3d.Manifold.cylinder(torso_z_min - 4.0 + 0.5, 0.8, 0.8, 12, False).translate([px, py, 4.0])
        for px, py in post_pts
    ]
    connected = m3d.Manifold.batch_boolean([base, cage_conn, *posts], m3d.OpType.Add)
    in_conn = _write_stl(connected, tmp_path / "cage_connected.stl")
    out_conn = tmp_path / "cage_connected_out.stl"
    rep_conn = tmp_path / "cage_connected.json"

    t0 = time.perf_counter()
    res_conn = _run_cli(
        str(in_conn),
        "-o",
        str(out_conn),
        "--shell-thickness",
        "2.0",
        "--voxel-size",
        "0.5",
        "--hole-diameter",
        "3.2",
        "--edge-margin",
        "0.2",
        "--body-min-clearance",
        "4.0",
        "--explore-body",
        "--override-check",
        "--report-json",
        str(rep_conn),
        timeout=15.0,
    )
    elapsed_conn = time.perf_counter() - t0
    assert elapsed_conn < 15.0, f"Connected cage took too long: {elapsed_conn:.2f}s"
    assert res_conn.returncode == 2, f"Expected exit 2, got {res_conn.returncode}: {res_conn.stderr}"
    assert not out_conn.exists()
    rep_a = json.loads(rep_conn.read_text())
    assert rep_a["rejection_stats"]["external_clearance_blocked"] > 0
    assert rep_a["recommendations"]

    # Subcase B: Disconnected outer cage shell at 1.0 mm gap -> preserved_part_collision
    stilt_clear_c = (
        m3d.Manifold.cylinder(6.0, 1.6, 1.6, 24, False).translate([-5.6, 0.0, 14.0])
        + m3d.Manifold.cylinder(6.0, 1.6, 1.6, 24, False).translate([5.6, 0.0, 14.0])
    )
    cage_disc = (
        _make_bar_cage_around_box(
            size_xyz, z_min=torso_z_min, gap=1.0, bar_thickness=1.2, spacing=2.8
        )
        - stilt_clear_c
    )
    disconnected = trimesh.util.concatenate([_m3d_to_trimesh(base), _m3d_to_trimesh(cage_disc)])
    in_disc = _write_stl(disconnected, tmp_path / "cage_disconnected.stl")
    out_disc = tmp_path / "cage_disconnected_out.stl"
    rep_disc = tmp_path / "cage_disconnected.json"

    t1 = time.perf_counter()
    res_disc = _run_cli(
        str(in_disc),
        "-o",
        str(out_disc),
        "--shell-thickness",
        "2.0",
        "--voxel-size",
        "0.5",
        "--hole-diameter",
        "5.0",
        "--body-min-clearance",
        "3.0",
        "--explore-body",
        "--override-check",
        "--report-json",
        str(rep_disc),
        timeout=15.0,
    )
    elapsed_disc = time.perf_counter() - t1
    assert elapsed_disc < 15.0, f"Disconnected cage took too long: {elapsed_disc:.2f}s"
    assert res_disc.returncode == 2, f"Expected exit 2, got {res_disc.returncode}: {res_disc.stderr}"
    assert not out_disc.exists()
    rep_b = json.loads(rep_disc.read_text())
    assert rep_b["rejection_stats"]["preserved_part_collision"] > 0
    assert rep_b["recommendations"]


def test_explore_body_impossible_spiky_body(tmp_path: Path) -> None:
    """Densely spiked elevated torso fails smoothness checks promptly with exit 2."""
    sx, sy, sz = 18.0, 18.0, 18.0
    z_min = 18.0
    base = _make_elevated_torso((sx, sy, sz), torso_z_min=z_min, stilt_radius=1.0, pedestal_radius=18.0)

    offsets = np.arange(-7.0, 7.1, 3.2)
    parts: list[m3d.Manifold] = [base]

    def _add_cone(pos: tuple[float, float, float], direction: tuple[float, float, float]) -> None:
        cone = m3d.Manifold.cylinder(4.0, 1.8, 0.15, 10, False)
        rot = hp._rotation_matrix_from_z(np.asarray(direction, dtype=np.float64))
        mat = np.zeros((3, 4), dtype=np.float64)
        mat[:, :3] = rot
        mat[:, 3] = np.asarray(pos, dtype=np.float64)
        parts.append(cone.transform(mat))

    zc = z_min + 0.5 * sz
    for a in offsets:
        for b in offsets:
            af, bf = float(a), float(b)
            _add_cone((af, bf, z_min + sz - 0.1), (0.0, 0.0, 1.0))
            _add_cone((af, bf, z_min + 0.1), (0.0, 0.0, -1.0))
            _add_cone((0.5 * sx - 0.1, af, zc + bf), (1.0, 0.0, 0.0))
            _add_cone((-0.5 * sx + 0.1, af, zc + bf), (-1.0, 0.0, 0.0))
            _add_cone((af, 0.5 * sy - 0.1, zc + bf), (0.0, 1.0, 0.0))
            _add_cone((af, -0.5 * sy + 0.1, zc + bf), (0.0, -1.0, 0.0))

    spiky = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    in_stl = _write_stl(spiky, tmp_path / "spiky_impossible.stl")
    out_stl = tmp_path / "spiky_out.stl"
    rep_path = tmp_path / "spiky_rep.json"

    t0 = time.perf_counter()
    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.0",
        "--voxel-size",
        "0.5",
        "--hole-diameter",
        "3.5",
        "--edge-margin",
        "2.5",
        "--explore-body",
        "--override-check",
        "--report-json",
        str(rep_path),
        timeout=15.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Spiky body took too long: {elapsed:.2f}s"
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}: {res.stderr}"
    assert not out_stl.exists()
    rep = json.loads(rep_path.read_text())
    assert rep["rejection_stats"]["ridge_or_curvature_rejected"] > 0
    assert "--hole-diameter" in res.stderr


def test_explore_body_impossible_multi_hole_spacing(tmp_path: Path) -> None:
    """Small elevated cavity fits 1 hole; requesting 4 exits 2 with spacing_conflict."""
    model = _make_elevated_torso((11.0, 11.0, 11.0), torso_z_min=18.0, stilt_radius=1.0, pedestal_radius=15.0)
    in_stl = _write_stl(model, tmp_path / "small_elevated.stl")
    out_stl = tmp_path / "small_elevated_out.stl"
    rep_path = tmp_path / "spacing_rep.json"

    t0 = time.perf_counter()
    res = _run_cli(
        str(in_stl),
        "-o",
        str(out_stl),
        "--shell-thickness",
        "2.0",
        "--voxel-size",
        "0.5",
        "--closing-radius",
        "1.0",
        "--hole-diameter",
        "3.5",
        "--edge-margin",
        "1.5",
        "--min-hole-spacing",
        "5.0",
        "--num-holes",
        "4",
        "--explore-body",
        "--override-check",
        "--report-json",
        str(rep_path),
        timeout=15.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Multi-hole spacing test took too long: {elapsed:.2f}s"
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}: {res.stderr}"
    assert not out_stl.exists()
    assert "1/4" in res.stderr
    assert "--num-holes" in res.stderr or "--min-hole-spacing" in res.stderr

    rep = json.loads(rep_path.read_text())
    assert rep["placed_holes_count"] == 1
    assert rep["requested_holes_count"] == 4
    assert rep["rejection_stats"]["spacing_conflict"] > 0


def test_progress_reporter_unit_and_cli(tmp_path: Path) -> None:
    """Unit-test ProgressReporter (TTY, non-TTY, disabled, total=0) and CLI stderr output."""
    # 1. TTY mode: uses \r updates, bar, %, status, elapsed, ETA, ends with \n
    tty_buf = io.StringIO()
    pr_tty = hp.ProgressReporter(
        enabled=True, stream=tty_buf, is_tty=True, tty_interval_s=0.0
    )
    pr_tty.stage_start(2, "Voxelizing slices", total=10)
    pr_tty.update(5, status="valid: 3", force=True)
    pr_tty.stage_done()
    tty_out = tty_buf.getvalue()
    assert "\r" in tty_out
    assert "[Stage 2/7]" in tty_out
    assert "50.0% (5/10)" in tty_out
    assert "valid: 3" in tty_out
    assert "100.0% (10/10)" in tty_out
    assert "elapsed " in tty_out
    assert tty_out.endswith("\n")

    # 2. Non-TTY mode: newline-only, never \r, throttled between updates
    log_buf = io.StringIO()
    pr_log = hp.ProgressReporter(
        enabled=True, stream=log_buf, is_tty=False, non_tty_interval_s=10.0
    )
    pr_log.stage_start(5, "Tier 4: Drill check", total=100)
    pr_log.update(10, status="valid: 2")  # throttled
    pr_log.update(50, status="valid: 9")  # throttled
    pr_log.stage_done("valid: 12")
    log_out = log_buf.getvalue()
    assert "\r" not in log_out
    log_lines = [ln for ln in log_out.splitlines() if ln.strip()]
    assert len(log_lines) == 2
    assert "0.0% (0/100)" in log_lines[0]
    assert "100.0% (100/100)" in log_lines[1]
    assert "valid: 12" in log_lines[1]

    # 3. total == 0 does not divide by zero
    zero_buf = io.StringIO()
    pr_zero = hp.ProgressReporter(enabled=True, stream=zero_buf, is_tty=False)
    pr_zero.stage_start(1, "Load & health audit", total=0)
    pr_zero.update(0, force=True)
    pr_zero.stage_done("ok")
    assert "done" in zero_buf.getvalue()

    # 4. Disabled (--no-progress) produces empty output
    off_buf = io.StringIO()
    pr_off = hp.ProgressReporter(enabled=False, stream=off_buf, is_tty=True)
    pr_off.stage_start(1, "Load", total=5)
    pr_off.update(3, force=True)
    pr_off.stage_done()
    assert off_buf.getvalue() == ""

    # 5. Real CLI run: progress on stderr only; --no-progress silences it
    in_stl = _write_stl(_make_standard_pedestal_model(), tmp_path / "prog_model.stl")
    out_prog = tmp_path / "prog_out.stl"
    res_on = _run_cli(
        str(in_stl),
        "-o",
        str(out_prog),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        timeout=20.0,
    )
    assert res_on.returncode == 0, res_on.stderr
    assert "[Stage 2/7]" in res_on.stderr
    assert "[Stage 5/7]" in res_on.stderr
    assert "100.0%" in res_on.stderr
    assert "[Stage " not in res_on.stdout

    out_quiet = tmp_path / "quiet_out.stl"
    res_off = _run_cli(
        str(in_stl),
        "-o",
        str(out_quiet),
        "--shell-thickness",
        "2.5",
        "--num-holes",
        "2",
        "--hole-diameter",
        "4.0",
        "--no-progress",
        timeout=20.0,
    )
    assert res_off.returncode == 0, res_off.stderr
    assert "[Stage " not in res_off.stderr
    assert "[Stage " not in res_off.stdout


def _vertical_ray_hit_zs(mesh: trimesh.Trimesh, x: float, y: float) -> list[float]:
    """Return sorted Z coordinates where a +Z vertical ray through (x, y) intersects `mesh`."""
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
    mask = (xmin <= x) & (xmax >= x) & (ymin <= y) & (ymax >= y)
    if not np.any(mask):
        return []

    sub = tris[mask]
    origin = np.array([x, y, float(mesh.bounds[0, 2]) - 1.0], dtype=np.float64)
    direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = sub[:, 1] - sub[:, 0]
    e2 = sub[:, 2] - sub[:, 0]
    h = np.cross(direction, e2)
    a = np.sum(e1 * h, axis=1)
    valid = np.abs(a) > 1e-12
    if not np.any(valid):
        return []

    sub, e1, e2, h, a = sub[valid], e1[valid], e2[valid], h[valid], a[valid]
    f = 1.0 / a
    s = origin - sub[:, 0]
    u = f * np.sum(s * h, axis=1)
    q = np.cross(s, e1)
    v = f * np.sum(direction * q, axis=1)
    t = f * np.sum(e2 * q, axis=1)
    hits = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 0.0)
    if not np.any(hits):
        return []
    return sorted((origin[2] + t[hits]).tolist())


def test_intersecting_and_flush_figure_on_pedestal_holes_open_through_pedestal(
    tmp_path: Path,
) -> None:
    """Intersecting (Jabba-like & Wraith-like) and flush figure+pedestal shells merge so drain holes pierce pedestal."""
    cases = [
        ("jabba_like", -0.49),
        ("wraith_like", 0.35),
        ("flush", 0.5),
    ]
    for name, fig_zmin in cases:
        pedestal = m3d.Manifold.cylinder(1.0, 20.0, 20.0, 48, False).translate([0.0, 0.0, -0.5])
        figure = m3d.Manifold.cylinder(30.0, 14.0, 14.0, 48, False).translate([0.0, 0.0, fig_zmin])
        combined = trimesh.util.concatenate([_m3d_to_trimesh(pedestal), _m3d_to_trimesh(figure)])

        in_stl = _write_raw_stl(combined, tmp_path / f"{name}.stl")
        out_stl = tmp_path / f"{name}_out.stl"
        rep_path = tmp_path / f"{name}_report.json"

        res = _run_cli(
            str(in_stl),
            "-o",
            str(out_stl),
            "--shell-thickness",
            "2.0",
            "--num-holes",
            "2",
            "--hole-diameter",
            "4.0",
            "--override-check",
            "--no-progress",
            "--report-json",
            str(rep_path),
        )
        assert res.returncode == 0, f"{name} stderr:\n{res.stderr}"

        rep = json.loads(rep_path.read_text())
        assert rep["input_components"] == 1, name
        assert rep["preserved_parts_count"] == 0, name
        assert rep["punched_shell_count"] == 1, name
        assert len(rep["holes"]) == 2, name

        out_mesh = trimesh.load_mesh(str(out_stl), process=True)
        assert out_mesh.is_watertight, name
        assert len(out_mesh.split(only_watertight=False)) == 1, name

        for hole in rep["holes"]:
            hx, hy, hz = hole["entry_xyz"]
            assert abs(hz - (-0.5)) < 0.05, f"{name} hole entry z={hz}"
            hit_zs = _vertical_ray_hit_zs(out_mesh, hx, hy)
            assert hit_zs, f"{name} ray missed mesh at ({hx}, {hy})"
            assert min(hit_zs) > 5.0, f"{name} hole blocked below cavity: hit_zs={hit_zs}"


def test_real_fixture_jabba_stl_holes_open_through_pedestal(tmp_path: Path) -> None:
    """Real jabba.stl fixture unions figure+pedestal and leaves every punched hole open from Z=-0.5."""
    jabba_path = Path(__file__).resolve().parents[2] / "printguard" / "tests" / "fixtures" / "jabba.stl"
    if not jabba_path.is_file():
        pytest.skip("Real STL fixture jabba.stl not available.")

    out_stl = tmp_path / "jabba_hollowed.stl"
    rep_path = tmp_path / "jabba_report.json"

    rc = hp.main(
        [
            str(jabba_path),
            "-o",
            str(out_stl),
            "--no-progress",
            "--report-json",
            str(rep_path),
        ]
    )
    assert rc == 0, f"hp.main returned {rc}"
    assert out_stl.is_file()

    rep = json.loads(rep_path.read_text())
    assert rep["punched_shell_count"] == 1
    assert len(rep["holes"]) == 2

    out_mesh = trimesh.load_mesh(str(out_stl), process=True)
    assert out_mesh.is_watertight
    for hole in rep["holes"]:
        hx, hy, hz = hole["entry_xyz"]
        assert abs(hz - (-0.5)) < 0.05, f"Unexpected hole entry z={hz}"
        hit_zs = _vertical_ray_hit_zs(out_mesh, hx, hy)
        assert hit_zs, f"Ray missed output mesh at ({hx}, {hy})"
        assert min(hit_zs) > 5.0, f"Hole blocked below cavity at ({hx}, {hy}): hit_zs={hit_zs}"
