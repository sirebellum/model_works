"""Unit tests for highlighted region deletion, watertight hole capping, and seed remapping."""

from __future__ import annotations

import numpy as np
import pytest

from printguard.core.finalize import audit_manifold_from_arrays
from printguard.core.mesh_edit import delete_vertices_and_cap_holes, remap_region_seeds


def _make_closed_box(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: tuple[float, float, float] = (10.0, 10.0, 10.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Return a watertight 8-vert, 12-tri axis-aligned box with outward normals."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _make_tapered_tower(
    *,
    sides: int = 4,
    include_bottom_cap: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a conformal 3-ring closed frustum+protrusion with outward normals."""
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    radii = (5.0, 3.0, 1.0)
    zs = (0.0, 10.0, 18.0)

    verts_list: list[list[float]] = []
    for r, z in zip(radii, zs, strict=True):
        for a in angles:
            verts_list.append([float(r * np.cos(a)), float(r * np.sin(a)), float(z)])
    verts = np.array(verts_list, dtype=np.float32)

    tris: list[list[int]] = []
    # Side quads between consecutive rings
    for ring_idx in range(2):
        b0 = ring_idx * sides
        b1 = (ring_idx + 1) * sides
        for i in range(sides):
            j = (i + 1) % sides
            tris.append([b0 + i, b0 + j, b1 + j])
            tris.append([b0 + i, b1 + j, b1 + i])

    # Top cap at z = zs[-1]
    top_off = 2 * sides
    for i in range(1, sides - 1):
        tris.append([top_off, top_off + i, top_off + i + 1])

    # Optional bottom cap at z = zs[0]
    if include_bottom_cap:
        for i in range(1, sides - 1):
            tris.append([0, i + 1, i])

    return verts, np.array(tris, dtype=np.int32)


def test_delete_attached_protrusion_caps_watertight_4gon() -> None:
    verts, tris = _make_tapered_tower(sides=4, include_bottom_cap=True)
    pre_audit = audit_manifold_from_arrays(verts, tris, edges=None, local_to_mm=1.0)
    assert pre_audit.is_watertight

    # Mark top protrusion ring (z == 18) for deletion
    delete_mask = verts[:, 2] > 14.0
    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=True)

    assert res.deleted_vert_count == 4
    assert res.deleted_tri_count == 10
    assert res.holes_capped == 1
    assert len(res.cap_vert_indices) == 1
    assert len(res.boundary_vert_indices) == 4
    assert np.max(res.verts[:, 2]) <= 10.0 + 1e-5

    post_audit = audit_manifold_from_arrays(res.verts, res.tris, edges=None, local_to_mm=1.0)
    assert post_audit.is_watertight
    assert post_audit.non_manifold_edges == 0
    assert post_audit.boundary_edges == 0
    assert post_audit.loose_verts == 0
    assert post_audit.volume_mm3 > 0.0
    assert not post_audit.inverted_normals


def test_delete_attached_protrusion_caps_watertight_3gon() -> None:
    verts, tris = _make_tapered_tower(sides=3, include_bottom_cap=True)
    pre_audit = audit_manifold_from_arrays(verts, tris, edges=None, local_to_mm=1.0)
    assert pre_audit.is_watertight

    delete_mask = verts[:, 2] > 14.0
    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=True)

    assert res.holes_capped == 1
    # 3-gon loop closes with a single triangle without adding a center vertex
    assert len(res.cap_vert_indices) == 0
    assert len(res.boundary_vert_indices) == 3

    post_audit = audit_manifold_from_arrays(res.verts, res.tris, edges=None, local_to_mm=1.0)
    assert post_audit.is_watertight
    assert post_audit.non_manifold_edges == 0
    assert post_audit.boundary_edges == 0
    assert post_audit.volume_mm3 > 0.0
    assert not post_audit.inverted_normals


def test_delete_disconnected_floating_island_no_caps_needed() -> None:
    v_a, t_a = _make_closed_box(center=(0.0, 0.0, 0.0), size=(10.0, 10.0, 10.0))
    v_b, t_b = _make_closed_box(center=(20.0, 0.0, 0.0), size=(2.0, 2.0, 6.0))
    verts = np.vstack([v_a, v_b])
    tris = np.vstack([t_a, t_b + v_a.shape[0]])

    delete_mask = np.zeros(verts.shape[0], dtype=bool)
    delete_mask[v_a.shape[0] :] = True

    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=True)

    assert res.deleted_vert_count == 8
    assert res.deleted_tri_count == 12
    assert res.holes_capped == 0
    assert len(res.cap_vert_indices) == 0
    assert len(res.boundary_vert_indices) == 0
    assert res.verts.shape[0] == 8
    assert res.tris.shape[0] == 12

    post_audit = audit_manifold_from_arrays(res.verts, res.tris, edges=None, local_to_mm=1.0)
    assert post_audit.is_watertight
    assert post_audit.loose_verts == 0
    assert post_audit.loose_islands == 0


def test_remap_region_seeds_preserves_surviving_coordinates() -> None:
    v_a, t_a = _make_closed_box(center=(0.0, 0.0, 0.0), size=(10.0, 10.0, 10.0))
    v_b, t_b = _make_closed_box(center=(20.0, 0.0, 0.0), size=(2.0, 2.0, 6.0))
    verts = np.vstack([v_a, v_b])
    tris = np.vstack([t_a, t_b + v_a.shape[0]])

    # Delete cube A so cube B's vertices shift from [8..15] down to [0..7]
    delete_mask = np.zeros(verts.shape[0], dtype=bool)
    delete_mask[: v_a.shape[0]] = True

    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=True)
    remapped = remap_region_seeds([0, 3, 8, 10, 15, 999], res.old_to_new)

    assert len(remapped) == 3
    for old_idx in (8, 10, 15):
        new_idx = int(res.old_to_new[old_idx])
        assert new_idx in remapped
        assert np.allclose(res.verts[new_idx], verts[old_idx])


def test_delete_entire_mesh_raises_value_error() -> None:
    verts, tris = _make_closed_box()
    delete_mask = np.ones(verts.shape[0], dtype=bool)
    with pytest.raises(ValueError, match="Cannot delete the entire mesh"):
        delete_vertices_and_cap_holes(verts, tris, delete_mask)


def test_delete_uncapped_leaves_open_boundary() -> None:
    verts, tris = _make_tapered_tower(sides=4, include_bottom_cap=True)
    delete_mask = verts[:, 2] > 14.0
    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=False)

    assert res.holes_capped == 0
    assert len(res.cap_vert_indices) == 0
    assert len(res.boundary_vert_indices) == 4

    post_audit = audit_manifold_from_arrays(res.verts, res.tris, edges=None, local_to_mm=1.0)
    assert not post_audit.is_watertight
    assert post_audit.boundary_edges == 4
    assert post_audit.non_manifold_edges == 0


def test_preexisting_open_boundary_is_not_capped() -> None:
    verts, tris = _make_tapered_tower(sides=4, include_bottom_cap=False)
    pre_audit = audit_manifold_from_arrays(verts, tris, edges=None, local_to_mm=1.0)
    assert pre_audit.boundary_edges == 4

    # Deleting z == 18 opening should cap ONLY the z == 10 cut and leave z == 0 open
    delete_mask = verts[:, 2] > 14.0
    res = delete_vertices_and_cap_holes(verts, tris, delete_mask, cap_holes=True)

    assert res.holes_capped == 1
    post_audit = audit_manifold_from_arrays(res.verts, res.tris, edges=None, local_to_mm=1.0)
    assert post_audit.boundary_edges == 4
    assert post_audit.non_manifold_edges == 0
