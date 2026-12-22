#!/usr/bin/env python3
"""Automated unit tests for cleanup.py."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import cleanup

try:
    import exhibit
except ImportError:
    exhibit = None


def _stl_bounds_and_cell_count(stl_path: Path) -> tuple[tuple[float, float, float, float, float, float], int]:
    """Return `((xmin, xmax, ymin, ymax, zmin, zmax), cell_count)` for an STL file."""
    if exhibit is not None:
        pv_mesh = exhibit._load_and_normalize_mesh(stl_path, up_axis="z")
        b = pv_mesh.bounds
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])), int(pv_mesh.n_cells)
    parsed = cleanup._parse_stl(stl_path.read_bytes())
    pts = parsed.tris.reshape((-1, 3))
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    return (
        (float(bmin[0]), float(bmax[0]), float(bmin[1]), float(bmax[1]), float(bmin[2]), float(bmax[2])),
        int(parsed.tris.shape[0]),
    )


def _box_mesh(
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    *,
    split_faces: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a 3D box mesh centered at (cx, cy, cz) with half-extents (sx, sy, sz).

    Returns `(positions, normals, uvs, indices)`.
    If `split_faces=True`, returns 24 vertices (4 per face, disconnected across UV seams).
    If `split_faces=False`, returns 8 shared vertices.
    """
    hx, hy, hz = sx, sy, sz
    if not split_faces:
        verts = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float32,
        )
        norms = verts - np.array([cx, cy, cz], dtype=np.float32)
        norms /= np.linalg.norm(norms, axis=1, keepdims=True)
        uvs = np.zeros((8, 2), dtype=np.float32)
        indices = np.array(
            [
                0, 2, 1, 0, 3, 2,  # -Z
                4, 5, 6, 4, 6, 7,  # +Z
                0, 1, 5, 0, 5, 4,  # -Y
                2, 3, 7, 2, 7, 6,  # +Y
                0, 4, 7, 0, 7, 3,  # -X
                1, 2, 6, 1, 6, 5,  # +X
            ],
            dtype=np.uint16,
        )
        return verts, norms, uvs, indices

    # 6 disconnected faces (24 vertices, unique UVs per face)
    faces = [
        # (corners, normal)
        (([cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]), [0.0, 0.0, 1.0]),
        (([cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz]), [0.0, 0.0, -1.0]),
        (([cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]), [0.0, -1.0, 0.0]),
        (([cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz]), [0.0, 1.0, 0.0]),
        (([cx - hx, cy + hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz]), [-1.0, 0.0, 0.0]),
        (([cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy - hy, cz + hz]), [1.0, 0.0, 0.0]),
    ]
    pos_list: list[list[float]] = []
    norm_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    idx_list: list[int] = []
    for f_idx, (corners, nrm) in enumerate(faces):
        base = f_idx * 4
        for corner in corners:
            pos_list.append(corner)
            norm_list.append(nrm)
        uv_list.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        idx_list.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return (
        np.array(pos_list, dtype=np.float32),
        np.array(norm_list, dtype=np.float32),
        np.array(uv_list, dtype=np.float32),
        np.array(idx_list, dtype=np.uint16),
    )


def _merge_geometry_parts(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate multiple (pos, norm, uv, idx) parts into one mesh primitive."""
    pos_all: list[np.ndarray] = []
    norm_all: list[np.ndarray] = []
    uv_all: list[np.ndarray] = []
    idx_all: list[np.ndarray] = []
    offset = 0
    for pos, norm, uv, idx in parts:
        pos_all.append(pos)
        norm_all.append(norm)
        uv_all.append(uv)
        idx_all.append(idx.astype(np.uint32) + offset)
        offset += pos.shape[0]
    return (
        np.concatenate(pos_all, axis=0),
        np.concatenate(norm_all, axis=0),
        np.concatenate(uv_all, axis=0),
        np.concatenate(idx_all, axis=0).astype(np.uint16),
    )


def _build_simple_glb(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    png_bytes: bytes | None = None,
    interleaved: bool = False,
    vertex_colors: np.ndarray | None = None,
) -> bytes:
    """Build a valid GLB 2.0 byte buffer from merged geometry parts."""
    pos, norm, uv, idx = _merge_geometry_parts(parts)
    bin_buf = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def _append_bv(payload: bytes, target: int | None = None, byte_stride: int | None = None) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(payload)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        if target is not None:
            bv["target"] = target
        if byte_stride is not None:
            bv["byteStride"] = byte_stride
        buffer_views.append(bv)
        return len(buffer_views) - 1

    # Indices
    idx_bv = _append_bv(idx.astype("<u2").tobytes(), target=cleanup.ELEMENT_ARRAY_BUFFER_TARGET)
    idx_acc = len(accessors)
    accessors.append(
        {
            "bufferView": idx_bv,
            "componentType": 5123,
            "count": int(idx.size),
            "type": "SCALAR",
        }
    )

    attrs: dict[str, int] = {}
    if interleaved:
        # Interleave POSITION (12B) + NORMAL (12B) + TEXCOORD_0 (8B) = 32B stride
        stride = 32
        interleaved_raw = bytearray(pos.shape[0] * stride)
        pos_b = np.ascontiguousarray(pos, dtype="<f4").tobytes()
        norm_b = np.ascontiguousarray(norm, dtype="<f4").tobytes()
        uv_b = np.ascontiguousarray(uv, dtype="<f4").tobytes()
        for v_i in range(pos.shape[0]):
            dst = v_i * stride
            interleaved_raw[dst : dst + 12] = pos_b[v_i * 12 : (v_i + 1) * 12]
            interleaved_raw[dst + 12 : dst + 24] = norm_b[v_i * 12 : (v_i + 1) * 12]
            interleaved_raw[dst + 24 : dst + 32] = uv_b[v_i * 8 : (v_i + 1) * 8]
        shared_bv = _append_bv(bytes(interleaved_raw), target=cleanup.ARRAY_BUFFER_TARGET, byte_stride=stride)

        attrs["POSITION"] = len(accessors)
        accessors.append(
            {
                "bufferView": shared_bv,
                "byteOffset": 0,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            }
        )
        attrs["NORMAL"] = len(accessors)
        accessors.append(
            {
                "bufferView": shared_bv,
                "byteOffset": 12,
                "componentType": 5126,
                "count": int(norm.shape[0]),
                "type": "VEC3",
            }
        )
        attrs["TEXCOORD_0"] = len(accessors)
        accessors.append(
            {
                "bufferView": shared_bv,
                "byteOffset": 24,
                "componentType": 5126,
                "count": int(uv.shape[0]),
                "type": "VEC2",
            }
        )
    else:
        pos_bv = _append_bv(np.ascontiguousarray(pos, dtype="<f4").tobytes(), target=cleanup.ARRAY_BUFFER_TARGET)
        attrs["POSITION"] = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            }
        )
        norm_bv = _append_bv(np.ascontiguousarray(norm, dtype="<f4").tobytes(), target=cleanup.ARRAY_BUFFER_TARGET)
        attrs["NORMAL"] = len(accessors)
        accessors.append(
            {
                "bufferView": norm_bv,
                "componentType": 5126,
                "count": int(norm.shape[0]),
                "type": "VEC3",
            }
        )
        uv_bv = _append_bv(np.ascontiguousarray(uv, dtype="<f4").tobytes(), target=cleanup.ARRAY_BUFFER_TARGET)
        attrs["TEXCOORD_0"] = len(accessors)
        accessors.append(
            {
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": int(uv.shape[0]),
                "type": "VEC2",
            }
        )

    if vertex_colors is not None:
        col_bv = _append_bv(np.ascontiguousarray(vertex_colors, dtype="<u1").tobytes(), target=cleanup.ARRAY_BUFFER_TARGET)
        attrs["COLOR_0"] = len(accessors)
        accessors.append(
            {
                "bufferView": col_bv,
                "componentType": 5121,
                "normalized": True,
                "count": int(vertex_colors.shape[0]),
                "type": "VEC4",
            }
        )

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "test_cleanup"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc, "mode": 4}]}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    if png_bytes is not None:
        img_bv = _append_bv(png_bytes)
        gltf["images"] = [{"bufferView": img_bv, "mimeType": "image/png", "name": "albedo"}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987}]
        gltf["textures"] = [{"sampler": 0, "source": 0}]
        gltf["materials"] = [
            {
                "name": "PBRMat",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.75,
                },
            }
        ]
        gltf["meshes"][0]["primitives"][0]["material"] = 0
        gltf["buffers"][0]["byteLength"] = len(bin_buf)

    return cleanup._build_glb(gltf, bytes(bin_buf))


def _build_binary_stl(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    header: bytes = b"Test Binary STL",
    attrs: np.ndarray | None = None,
) -> bytes:
    """Build a valid Binary STL byte buffer from geometry parts."""
    tri_chunks: list[np.ndarray] = []
    for pos, _norm, _uv, idx in parts:
        faces = idx.reshape((-1, 3))
        tri_chunks.append(pos[faces].astype("<f4"))
    all_tris = np.concatenate(tri_chunks, axis=0) if tri_chunks else np.zeros((0, 3, 3), dtype="<f4")
    v0 = all_tris[:, 0, :]
    v1 = all_tris[:, 1, :]
    v2 = all_tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    unit_normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0.0)

    records = np.empty(all_tris.shape[0], dtype=cleanup.STL_RECORD_DTYPE)
    records["normal"] = unit_normals.astype("<f4")
    records["v0"] = v0
    records["v1"] = v1
    records["v2"] = v2
    if attrs is not None:
        records["attr"] = attrs
    else:
        records["attr"] = 0

    header_bytes = header[:80].ljust(80, b"\x00")
    return header_bytes + struct.pack("<I", all_tris.shape[0]) + records.tobytes()


def _build_ascii_stl(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    solid_name: str = "test_solid",
    multi_solid: bool = False,
    crlf: bool = False,
) -> bytes:
    """Build a valid ASCII STL byte buffer from geometry parts."""
    newline = "\r\n" if crlf else "\n"
    lines: list[str] = []

    def _append_part_facets(pos: np.ndarray, idx: np.ndarray) -> None:
        tris = pos[idx.reshape((-1, 3))].astype(np.float64)
        for tri in tris:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm = float(np.linalg.norm(n))
            if norm > 0.0:
                n = n / norm
            else:
                n = np.zeros(3, dtype=np.float64)
            n_list = n.tolist()
            t_list = tri.tolist()
            lines.append(f"  facet normal {n_list[0]!r} {n_list[1]!r} {n_list[2]!r}")
            lines.append("    outer loop")
            lines.append(f"      vertex {t_list[0][0]!r} {t_list[0][1]!r} {t_list[0][2]!r}")
            lines.append(f"      vertex {t_list[1][0]!r} {t_list[1][1]!r} {t_list[1][2]!r}")
            lines.append(f"      vertex {t_list[2][0]!r} {t_list[2][1]!r} {t_list[2][2]!r}")
            lines.append("    endloop")
            lines.append("  endfacet")

    if multi_solid:
        for p_idx, (pos, _norm, _uv, idx) in enumerate(parts):
            name = f"{solid_name}_{p_idx}"
            lines.append(f"solid {name}")
            _append_part_facets(pos, idx)
            lines.append(f"endsolid {name}")
    else:
        lines.append(f"solid {solid_name}")
        for pos, _norm, _uv, idx in parts:
            _append_part_facets(pos, idx)
        lines.append(f"endsolid {solid_name}")

    return (newline.join(lines) + newline).encode("utf-8")


class TestCleanup(unittest.TestCase):
    def test_basic_floater_removal_and_bounds(self) -> None:
        main_box = _box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)
        crumb1 = _box_mesh(8.0, 0.0, 0.0, 0.2, 0.2, 0.2)
        crumb2 = _box_mesh(-6.0, 4.0, 1.0, 0.1, 0.1, 0.1)
        crumb3 = _box_mesh(0.0, 9.0, -5.0, 0.15, 0.15, 0.15)
        glb_bytes = _build_simple_glb([main_box, crumb1, crumb2, crumb3])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "model.glb"
            src.write_bytes(glb_bytes)

            stats = cleanup.clean_glb_file(src)
            self.assertEqual(stats.output_path, Path(tmp) / "model_clean.glb")
            self.assertTrue(stats.modified)
            self.assertEqual(stats.total_components, 4)
            self.assertEqual(stats.kept_components, 1)
            self.assertEqual(stats.removed_components, 3)
            self.assertEqual(stats.total_faces, 48)
            self.assertEqual(stats.kept_faces, 12)
            self.assertEqual(stats.removed_faces, 36)

            out_bytes = stats.output_path.read_bytes()
            self.assertEqual(len(out_bytes) % 4, 0)
            out_gltf, out_bin, _ = cleanup._parse_glb(out_bytes)
            out_buffers = cleanup._load_buffers(out_gltf, out_bin)
            pos_acc = out_gltf["accessors"][out_gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
            self.assertEqual(pos_acc["count"], 8)
            self.assertEqual(pos_acc["min"], [-2.0, -2.0, -2.0])
            self.assertEqual(pos_acc["max"], [2.0, 2.0, 2.0])

            # Verify cleaned GLB re-analyzes to 1 clean component
            re_stats = cleanup.clean_glb_file(stats.output_path, dry_run=True)
            self.assertEqual(re_stats.total_components, 1)
            self.assertEqual(re_stats.kept_faces, 12)
            self.assertEqual(len(out_buffers[0]), out_gltf["buffers"][0]["byteLength"])

    def test_uv_seam_spatial_welding_preserves_distinct_uvs(self) -> None:
        # Main box has 6 UV-disconnected faces (24 vertices, 12 faces)
        main_uv_split = _box_mesh(0.0, 0.0, 0.0, 1.5, 1.5, 1.5, split_faces=True)
        floater = _box_mesh(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, split_faces=True)
        glb_bytes = _build_simple_glb([main_uv_split, floater])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "uv_model.glb"
            src.write_bytes(glb_bytes)

            stats = cleanup.clean_glb_file(src)
            self.assertEqual(stats.total_components, 2)
            self.assertEqual(stats.kept_components, 1)
            self.assertEqual(stats.kept_faces, 12)

            out_gltf, out_bin, _ = cleanup._parse_glb(stats.output_path.read_bytes())
            prim = out_gltf["meshes"][0]["primitives"][0]
            # Seam vertices must remain 24 unmerged vertices so UVs are never collapsed
            pos_acc = out_gltf["accessors"][prim["attributes"]["POSITION"]]
            uv_acc = out_gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]
            self.assertEqual(pos_acc["count"], 24)
            self.assertEqual(uv_acc["count"], 24)

            out_bufs = cleanup._load_buffers(out_gltf, out_bin)
            uvs = cleanup._decode_accessor_array(out_gltf, out_bufs, prim["attributes"]["TEXCOORD_0"])
            self.assertEqual(uvs.shape, (24, 2))

    def test_lossless_pbr_texture_material_colors_and_interleaved_stride(self) -> None:
        main_box = _box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, split_faces=True)
        crumb = _box_mesh(10.0, 0.0, 0.0, 0.1, 0.1, 0.1, split_faces=False)
        fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR_TEST_PAYLOAD_1234567890"
        total_verts = main_box[0].shape[0] + crumb[0].shape[0]
        colors = np.zeros((total_verts, 4), dtype=np.uint8)
        colors[: main_box[0].shape[0]] = [200, 100, 50, 255]
        colors[main_box[0].shape[0] :] = [10, 20, 30, 255]

        glb_bytes = _build_simple_glb(
            [main_box, crumb],
            png_bytes=fake_png,
            interleaved=True,
            vertex_colors=colors,
        )

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "textured.glb"
            src.write_bytes(glb_bytes)
            stats = cleanup.clean_glb_file(src)

            out_gltf, out_bin, _ = cleanup._parse_glb(stats.output_path.read_bytes())
            out_bufs = cleanup._load_buffers(out_gltf, out_bin)

            # Embedded PNG bytes must survive 100% byte-for-byte intact
            img_bv = out_gltf["bufferViews"][out_gltf["images"][0]["bufferView"]]
            extracted_png = out_bufs[0][img_bv["byteOffset"] : img_bv["byteOffset"] + img_bv["byteLength"]]
            self.assertEqual(extracted_png, fake_png)

            # Material and texture metadata preserved
            self.assertEqual(out_gltf["materials"][0]["name"], "PBRMat")
            self.assertEqual(
                out_gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"],
                {"index": 0, "texCoord": 0},
            )

            # Vertex colors preserved for kept vertices
            prim = out_gltf["meshes"][0]["primitives"][0]
            col_arr = cleanup._decode_accessor_array(out_gltf, out_bufs, prim["attributes"]["COLOR_0"])
            self.assertEqual(col_arr.shape, (24, 4))
            self.assertTrue(np.allclose(col_arr[0], [200 / 255, 100 / 255, 50 / 255, 1.0], atol=1e-3))

    def test_multi_node_world_stitching_and_empty_node_pruning(self) -> None:
        # Node 0: box at [0..2] on X; Node 1: touching box at [2..4] on X; Node 2: floating box at [10..11]
        box0 = _box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        box1 = _box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        floater = _box_mesh(0.0, 0.0, 0.0, 0.2, 0.2, 0.2)

        bin_buf = bytearray()
        bvs: list[dict] = []
        accs: list[dict] = []
        meshes: list[dict] = []

        for pos, norm, uv, idx in (box0, box1, floater):
            off_i = len(bin_buf)
            bin_buf.extend(idx.astype("<u2").tobytes())
            while len(bin_buf) % 4 != 0:
                bin_buf.append(0)
            bvs.append({"buffer": 0, "byteOffset": off_i, "byteLength": idx.nbytes, "target": 34963})
            i_acc = len(accs)
            accs.append({"bufferView": len(bvs) - 1, "componentType": 5123, "count": int(idx.size), "type": "SCALAR"})

            off_p = len(bin_buf)
            bin_buf.extend(pos.astype("<f4").tobytes())
            bvs.append({"buffer": 0, "byteOffset": off_p, "byteLength": pos.nbytes, "target": 34962})
            p_acc = len(accs)
            accs.append(
                {
                    "bufferView": len(bvs) - 1,
                    "componentType": 5126,
                    "count": int(pos.shape[0]),
                    "type": "VEC3",
                    "min": [float(x) for x in pos.min(axis=0)],
                    "max": [float(x) for x in pos.max(axis=0)],
                }
            )
            meshes.append({"primitives": [{"attributes": {"POSITION": p_acc}, "indices": i_acc, "mode": 4}]})

        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"mesh": 0, "translation": [1.0, 0.0, 0.0], "children": [1, 2]},
                {"mesh": 1, "translation": [2.0, 0.0, 0.0]},  # world X = 3.0 -> touches box0 at X = 2.0
                {"mesh": 2, "translation": [15.0, 0.0, 0.0]},
            ],
            "meshes": meshes,
            "accessors": accs,
            "bufferViews": bvs,
            "buffers": [{"byteLength": len(bin_buf)}],
        }
        glb_bytes = cleanup._build_glb(gltf, bytes(bin_buf))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "hierarchy.glb"
            src.write_bytes(glb_bytes)
            stats = cleanup.clean_glb_file(src)

            self.assertEqual(stats.total_components, 2)
            self.assertEqual(stats.kept_components, 1)
            self.assertEqual(stats.kept_faces, 24)

            out_gltf, _, _ = cleanup._parse_glb(stats.output_path.read_bytes())
            self.assertEqual(len(out_gltf["meshes"]), 2)
            self.assertEqual(out_gltf["nodes"][0]["mesh"], 0)
            self.assertEqual(out_gltf["nodes"][1]["mesh"], 1)
            self.assertNotIn("mesh", out_gltf["nodes"][2])

    def test_triangle_strip_edge_connectivity_and_min_ratio(self) -> None:
        # Bowtie: two large triangles touching at a single pinch vertex (0,0,0) + detached small triangle
        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [-2.0, 2.0, 0.0],
                [-2.0, -2.0, 0.0],
                [2.0, 2.0, 0.0],
                [2.0, -2.0, 0.0],
                # Small strip/separate piece
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [10.0, 1.0, 0.0],
                [11.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Unindexed mode=4 for bowtie + strip in second primitive
        bin_buf = bytearray()
        bvs: list[dict] = []
        accs: list[dict] = []

        p0 = pos[[0, 2, 1, 0, 3, 4]]  # 2 triangles meeting only at vertex (0,0,0)
        bin_buf.extend(p0.tobytes())
        bvs.append({"buffer": 0, "byteOffset": 0, "byteLength": p0.nbytes, "target": 34962})
        accs.append({"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3"})

        p1 = pos[5:9]  # triangle strip (2 triangles)
        off1 = len(bin_buf)
        bin_buf.extend(p1.tobytes())
        bvs.append({"buffer": 0, "byteOffset": off1, "byteLength": p1.nbytes, "target": 34962})
        accs.append({"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"})

        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [
                {
                    "primitives": [
                        {"attributes": {"POSITION": 0}, "mode": 4},  # unindexed TRIANGLES
                        {"attributes": {"POSITION": 1}, "mode": 5},  # unindexed TRIANGLE_STRIP
                    ]
                }
            ],
            "accessors": accs,
            "bufferViews": bvs,
            "buffers": [{"byteLength": len(bin_buf)}],
        }
        glb_bytes = cleanup._build_glb(gltf, bytes(bin_buf))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bowtie.glb"
            src.write_bytes(glb_bytes)

            # vertex connectivity joins the two bowtie wings (2 components total)
            s_vert = cleanup.clean_glb_file(src, output_path=Path(tmp) / "v.glb", connectivity="vertex")
            self.assertEqual(s_vert.total_components, 2)
            self.assertEqual(s_vert.kept_faces, 2)

            # edge connectivity splits the single-vertex pinch (3 components total)
            s_edge = cleanup.clean_glb_file(src, output_path=Path(tmp) / "e.glb", connectivity="edge")
            self.assertEqual(s_edge.total_components, 3)
            self.assertEqual(s_edge.kept_faces, 1)

            # min_ratio=0.5 with keep_components=0 keeps both wings (area 4.0 each) and drops strip (area 1.0)
            s_ratio = cleanup.clean_glb_file(
                src,
                output_path=Path(tmp) / "r.glb",
                connectivity="edge",
                keep_components=0,
                min_ratio=0.5,
            )
            self.assertEqual(s_ratio.kept_components, 2)
            self.assertEqual(s_ratio.kept_faces, 2)

    def test_already_clean_fast_path_byte_identical(self) -> None:
        glb_bytes = _build_simple_glb([_box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clean_input.glb"
            src.write_bytes(glb_bytes)
            stats = cleanup.clean_glb_file(src)
            self.assertFalse(stats.modified)
            self.assertEqual(stats.removed_components, 0)
            self.assertEqual(stats.output_path.read_bytes(), glb_bytes)

    def test_recursive_directory_batch_modes(self) -> None:
        dirty_glb = _build_simple_glb(
            [_box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0), _box_mesh(9.0, 0.0, 0.0, 0.1, 0.1, 0.1)]
        )
        clean_glb = _build_simple_glb([_box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models"
            (root / "a").mkdir(parents=True)
            (root / "a" / "b").mkdir(parents=True)
            (root / ".hidden").mkdir(parents=True)

            f1 = root / "a" / "model1.glb"
            f2 = root / "a" / "b" / "MODEL2.GLB"
            f_hidden = root / ".hidden" / "skip.glb"
            f_already_clean_name = root / "a" / "existing_clean.glb"
            f1.write_bytes(dirty_glb)
            f2.write_bytes(clean_glb)
            f_hidden.write_bytes(dirty_glb)
            f_already_clean_name.write_bytes(dirty_glb)

            # 1. Default recursive sibling mode
            res1 = cleanup.clean_glbs_from_directory(root)
            self.assertEqual(len(res1.succeeded), 2)
            self.assertEqual(len(res1.failed), 0)
            self.assertTrue((root / "a" / "model1_clean.glb").is_file())
            self.assertTrue((root / "a" / "b" / "MODEL2_clean.GLB").is_file())
            self.assertFalse((root / ".hidden" / "skip_clean.glb").exists())
            self.assertFalse((root / "a" / "existing_clean_clean.glb").exists())

            # 2. Idempotent re-run with skip_existing
            res2 = cleanup.clean_glbs_from_directory(root, skip_existing=True)
            self.assertEqual(len(res2.succeeded), 0)
            self.assertEqual(len(res2.skipped), 2)

            # 3. Mirrored -o output directory nested inside root (must not re-scan itself!)
            nested_out = root / "cleaned_out"
            res3 = cleanup.clean_glbs_from_directory(root, output_dir=nested_out)
            self.assertGreaterEqual(len(res3.succeeded), 3)
            self.assertTrue((nested_out / "a" / "model1.glb").is_file())
            self.assertTrue((nested_out / "a" / "b" / "MODEL2.GLB").is_file())

            # 4. In-place mode on clean copy directory
            inplace_root = Path(tmp) / "inplace"
            (inplace_root / "sub").mkdir(parents=True)
            ip_file = inplace_root / "sub" / "hero.glb"
            ip_file.write_bytes(dirty_glb)
            res_dry = cleanup.clean_glbs_from_directory(inplace_root, in_place=True, dry_run=True)
            self.assertEqual(len(res_dry.succeeded), 1)
            self.assertEqual(ip_file.read_bytes(), dirty_glb)

            res_ip = cleanup.clean_glbs_from_directory(inplace_root, in_place=True)
            self.assertEqual(len(res_ip.succeeded), 1)
            self.assertNotEqual(ip_file.read_bytes(), dirty_glb)
            re_check = cleanup.clean_glb_file(ip_file, dry_run=True)
            self.assertEqual(re_check.total_components, 1)

    def test_export_stl_and_exhibit_interop(self) -> None:
        # Tall Y-up box in glTF: Y in [-2, 2], X in [-0.5, 0.5], Z in [-0.5, 0.5]
        main_tall = _box_mesh(0.0, 0.0, 0.0, 0.5, 2.0, 0.5)
        floater = _box_mesh(5.0, 5.0, 5.0, 0.1, 0.1, 0.1)
        glb_bytes = _build_simple_glb([main_tall, floater])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tall.glb"
            src.write_bytes(glb_bytes)

            stats_z = cleanup.clean_glb_file(src, export_stl=True, stl_up_axis="z")
            self.assertIsNotNone(stats_z.stl_path)
            self.assertTrue(stats_z.stl_path.is_file())

            # Verify binary STL header + triangle count + Z-up bounds
            stl_data = stats_z.stl_path.read_bytes()
            tri_count = struct.unpack_from("<I", stl_data, 80)[0]
            self.assertEqual(tri_count, 12)
            self.assertEqual(len(stl_data), 84 + 12 * 50)

            bounds, _ = _stl_bounds_and_cell_count(stats_z.stl_path)  # (xmin, xmax, ymin, ymax, zmin, zmax)
            z_extent = bounds[5] - bounds[4]
            x_extent = bounds[1] - bounds[0]
            self.assertGreater(z_extent, x_extent * 3.0)

            # Verify stl_up_axis='y' preserves glTF Y-up
            stats_y = cleanup.clean_glb_file(
                src,
                output_path=Path(tmp) / "tall_y.glb",
                export_stl=True,
                stl_up_axis="y",
            )
            bounds_y, _ = _stl_bounds_and_cell_count(stats_y.stl_path)
            y_extent = bounds_y[3] - bounds_y[2]
            z_extent_y = bounds_y[5] - bounds_y[4]
            self.assertGreater(y_extent, z_extent_y * 3.0)

    def test_negative_scale_stl_winding(self) -> None:
        box = _box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        raw_glb = _build_simple_glb([box])
        gltf, bin_chunk, _ = cleanup._parse_glb(raw_glb)
        gltf["nodes"][0]["scale"] = [-1.0, 1.0, 1.0]
        mirrored_glb = cleanup._build_glb(gltf, bin_chunk)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mirrored.glb"
            src.write_bytes(mirrored_glb)
            stats = cleanup.clean_glb_file(src, export_stl=True, stl_up_axis="z")
            stl_data = stats.stl_path.read_bytes()
            records = np.frombuffer(stl_data[84:], dtype=cleanup.STL_RECORD_DTYPE)
            # Outward normals for a box centered at origin must have dot(normal, centroid) > 0
            centroids = (records["v0"] + records["v1"] + records["v2"]) / 3.0
            dots = np.sum(records["normal"] * centroids, axis=1)
            self.assertTrue(np.all(dots > 0.0))

    def test_error_handling_and_cli_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Draco extension rejected
            draco_gltf = {
                "asset": {"version": "2.0"},
                "extensionsRequired": ["KHR_draco_mesh_compression"],
                "meshes": [],
            }
            draco_path = Path(tmp) / "draco.glb"
            draco_path.write_bytes(cleanup._build_glb(draco_gltf, b""))
            with self.assertRaises(ValueError):
                cleanup.clean_glb_file(draco_path)

            # 2. All-NaN mesh rejected
            nan_pos = np.full((3, 3), np.nan, dtype=np.float32)
            nan_norm = np.zeros((3, 3), dtype=np.float32)
            nan_uv = np.zeros((3, 2), dtype=np.float32)
            nan_idx = np.array([0, 1, 2], dtype=np.uint16)
            nan_glb = _build_simple_glb([(nan_pos, nan_norm, nan_uv, nan_idx)])
            nan_path = Path(tmp) / "nan.glb"
            nan_path.write_bytes(nan_glb)
            with self.assertRaises(ValueError):
                cleanup.clean_glb_file(nan_path)

            # 3. Empty mesh rejected
            empty_gltf = {"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "nodes": [], "meshes": []}
            empty_path = Path(tmp) / "empty.glb"
            empty_path.write_bytes(cleanup._build_glb(empty_gltf, b""))
            with self.assertRaises(ValueError):
                cleanup.clean_glb_file(empty_path)

            # 4. Mutually exclusive CLI flags --in-place and -o
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent.parent / "cleanup.py"), str(empty_path), "--in-place", "-o", str(Path(tmp) / "out.glb")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_stl_binary_floater_removal_preserves_header_attr_and_axes(self) -> None:
        # Tall Y-extent box so we also verify axes are NOT rotated when cleaning an STL
        main_box = _box_mesh(0.0, 0.0, 0.0, 0.5, 2.0, 0.5)
        crumb1 = _box_mesh(8.0, 0.0, 0.0, 0.2, 0.2, 0.2)
        crumb2 = _box_mesh(-6.0, 4.0, 1.0, 0.1, 0.1, 0.1)
        attrs = np.array([100 + i for i in range(36)], dtype="<u2")
        header = b"Custom Binary Header 12345"
        stl_bytes = _build_binary_stl([main_box, crumb1, crumb2], header=header, attrs=attrs)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mesh.stl"
            src.write_bytes(stl_bytes)

            stats = cleanup.clean_stl_file(src)
            self.assertEqual(stats.output_path, Path(tmp) / "mesh_clean.stl")
            self.assertIsNone(stats.stl_path)
            self.assertTrue(stats.modified)
            self.assertEqual(stats.total_components, 3)
            self.assertEqual(stats.kept_components, 1)
            self.assertEqual(stats.removed_components, 2)
            self.assertEqual(stats.total_faces, 36)
            self.assertEqual(stats.kept_faces, 12)
            self.assertEqual(stats.removed_faces, 24)

            out_bytes = stats.output_path.read_bytes()
            self.assertEqual(out_bytes[:80], header.ljust(80, b"\x00"))
            tri_count = struct.unpack_from("<I", out_bytes, 80)[0]
            self.assertEqual(tri_count, 12)
            self.assertEqual(len(out_bytes), 84 + 12 * 50)
            records = np.frombuffer(out_bytes[84:], dtype=cleanup.STL_RECORD_DTYPE)
            self.assertTrue(np.array_equal(records["attr"], attrs[:12]))

            # Verify axes untouched (Y remains tall axis)
            bounds, _ = _stl_bounds_and_cell_count(stats.output_path)
            self.assertGreater(bounds[3] - bounds[2], (bounds[5] - bounds[4]) * 3.0)

            re_stats = cleanup.clean_stl_file(stats.output_path, dry_run=True)
            self.assertEqual(re_stats.total_components, 1)
            self.assertEqual(re_stats.kept_faces, 12)

    def test_stl_binary_with_solid_prefix_header(self) -> None:
        main_box = _box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)
        crumb = _box_mesh(10.0, 0.0, 0.0, 0.2, 0.2, 0.2)
        stl_bytes = _build_binary_stl([main_box, crumb], header=b"solid exported_from_cad_tool")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "solid_hdr.stl"
            src.write_bytes(stl_bytes)

            stats = cleanup.clean_stl_file(src)
            self.assertTrue(stats.modified)
            self.assertEqual(stats.kept_faces, 12)
            out_bytes = stats.output_path.read_bytes()
            self.assertTrue(out_bytes[:80].startswith(b"solid exported_from_cad_tool"))
            self.assertEqual(struct.unpack_from("<I", out_bytes, 80)[0], 12)

    def test_stl_ascii_floater_removal_and_multisolid(self) -> None:
        main_box = _box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)
        crumb = _box_mesh(12.0, 0.0, 0.0, 0.1, 0.1, 0.1)
        ascii_bytes = _build_ascii_stl([main_box, crumb], solid_name="hero", multi_solid=True, crlf=True)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ascii_hero.stl"
            src.write_bytes(ascii_bytes)

            stats = cleanup.clean_stl_file(src)
            self.assertTrue(stats.modified)
            self.assertEqual(stats.total_components, 2)
            self.assertEqual(stats.kept_components, 1)
            self.assertEqual(stats.kept_faces, 12)

            out_text = stats.output_path.read_text(encoding="utf-8")
            self.assertTrue(out_text.startswith("solid hero_0\n"))
            self.assertTrue(out_text.rstrip().endswith("endsolid hero_0"))
            self.assertEqual(out_text.count("endfacet"), 12)

            _, n_cells = _stl_bounds_and_cell_count(stats.output_path)
            self.assertEqual(n_cells, 12)

            re_stats = cleanup.clean_stl_file(stats.output_path, dry_run=True)
            self.assertEqual(re_stats.total_components, 1)
            self.assertEqual(re_stats.kept_faces, 12)

    def test_stl_already_clean_fast_path_binary_and_ascii(self) -> None:
        box = _box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        bin_bytes = _build_binary_stl([box], header=b"Clean Binary")
        ascii_bytes = _build_ascii_stl([box], solid_name="clean_ascii", crlf=True)

        with tempfile.TemporaryDirectory() as tmp:
            bin_src = Path(tmp) / "clean_bin.stl"
            bin_src.write_bytes(bin_bytes)
            bin_stats = cleanup.clean_stl_file(bin_src)
            self.assertFalse(bin_stats.modified)
            self.assertEqual(bin_stats.output_path.read_bytes(), bin_bytes)

            ascii_src = Path(tmp) / "clean_ascii.stl"
            ascii_src.write_bytes(ascii_bytes)
            ascii_stats = cleanup.clean_stl_file(ascii_src)
            self.assertFalse(ascii_stats.modified)
            self.assertEqual(ascii_stats.output_path.read_bytes(), ascii_bytes)

    def test_stl_connectivity_min_ratio_and_in_place(self) -> None:
        # Bowtie meeting at single vertex (0,0,0) + detached small triangle
        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [-2.0, 2.0, 0.0],
                [-2.0, -2.0, 0.0],
                [2.0, 2.0, 0.0],
                [2.0, -2.0, 0.0],
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [10.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        idx = np.array([0, 2, 1, 0, 3, 4, 5, 6, 7], dtype=np.uint16)
        norm = np.zeros_like(pos)
        uv = np.zeros((pos.shape[0], 2), dtype=np.float32)
        stl_bytes = _build_binary_stl([(pos, norm, uv, idx)])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bowtie.stl"
            src.write_bytes(stl_bytes)

            s_vert = cleanup.clean_file(src, output_path=Path(tmp) / "v.stl", connectivity="vertex")
            self.assertEqual(s_vert.total_components, 2)
            self.assertEqual(s_vert.kept_faces, 2)

            s_edge = cleanup.clean_file(src, output_path=Path(tmp) / "e.stl", connectivity="edge")
            self.assertEqual(s_edge.total_components, 3)
            self.assertEqual(s_edge.kept_faces, 1)

            s_ratio = cleanup.clean_file(
                src,
                output_path=Path(tmp) / "r.stl",
                connectivity="edge",
                keep_components=0,
                min_ratio=0.5,
            )
            self.assertEqual(s_ratio.kept_components, 2)
            self.assertEqual(s_ratio.kept_faces, 2)

            # export_stl=True is ignored for .stl inputs (stl_path=None)
            s_exp = cleanup.clean_file(src, output_path=Path(tmp) / "exp.stl", export_stl=True, stl_up_axis="z")
            self.assertIsNone(s_exp.stl_path)

            # dry_run leaves no output
            dry_out = Path(tmp) / "dry.stl"
            s_dry = cleanup.clean_file(src, output_path=dry_out, dry_run=True)
            self.assertIsNone(s_dry.output_path)
            self.assertFalse(dry_out.exists())

            # in_place overwrites source
            s_ip = cleanup.clean_file(src, in_place=True)
            self.assertEqual(s_ip.output_path, src)
            self.assertEqual(s_ip.kept_faces, 2)
            self.assertEqual(cleanup.clean_file(src, dry_run=True).total_components, 1)

    def test_mixed_glb_and_stl_directory_batch(self) -> None:
        dirty_parts = [_box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0), _box_mesh(9.0, 0.0, 0.0, 0.1, 0.1, 0.1)]
        clean_parts = [_box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]
        dirty_glb = _build_simple_glb(dirty_parts)
        dirty_bin_stl = _build_binary_stl(dirty_parts)
        clean_ascii_stl = _build_ascii_stl(clean_parts)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mixed"
            (root / "a").mkdir(parents=True)
            (root / "a" / "b").mkdir(parents=True)
            (root / ".hidden").mkdir(parents=True)

            (root / "a" / "model1.glb").write_bytes(dirty_glb)
            (root / "a" / "mesh1.stl").write_bytes(dirty_bin_stl)
            (root / "a" / "b" / "MESH2.STL").write_bytes(clean_ascii_stl)
            (root / ".hidden" / "skip.stl").write_bytes(dirty_bin_stl)
            (root / "a" / "existing_clean.stl").write_bytes(dirty_bin_stl)

            # 1. Default recursive sibling mode
            res1 = cleanup.clean_directory(root)
            self.assertEqual(len(res1.succeeded), 3)
            self.assertEqual(len(res1.failed), 0)
            self.assertTrue((root / "a" / "model1_clean.glb").is_file())
            self.assertTrue((root / "a" / "mesh1_clean.stl").is_file())
            self.assertTrue((root / "a" / "b" / "MESH2_clean.STL").is_file())
            self.assertFalse((root / ".hidden" / "skip_clean.stl").exists())
            self.assertFalse((root / "a" / "existing_clean_clean.stl").exists())

            # 2. skip_existing=True
            res2 = cleanup.clean_directory(root, skip_existing=True)
            self.assertEqual(len(res2.succeeded), 0)
            self.assertEqual(len(res2.skipped), 3)

            # 3. Mirrored nested output_dir with export_stl=True (only GLBs produce companion .stl)
            nested_out = root / "cleaned_out"
            res3 = cleanup.clean_directory(root, output_dir=nested_out, export_stl=True)
            self.assertGreaterEqual(len(res3.succeeded), 4)
            self.assertTrue((nested_out / "a" / "model1.glb").is_file())
            self.assertTrue((nested_out / "a" / "model1.stl").is_file())
            self.assertTrue((nested_out / "a" / "mesh1.stl").is_file())
            self.assertTrue((nested_out / "a" / "b" / "MESH2.STL").is_file())

            # 4. In-place mode
            ip_root = Path(tmp) / "inplace_mixed"
            (ip_root / "sub").mkdir(parents=True)
            ip_stl = ip_root / "sub" / "hero.stl"
            ip_stl.write_bytes(dirty_bin_stl)
            res_ip = cleanup.clean_directory(ip_root, in_place=True)
            self.assertEqual(len(res_ip.succeeded), 1)
            self.assertEqual(cleanup.clean_file(ip_stl, dry_run=True).total_components, 1)

    def test_stl_error_handling_and_cli(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "cleanup.py"
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Truncated binary STL
            trunc_path = Path(tmp) / "trunc.stl"
            trunc_path.write_bytes(b"short" * 4)
            with self.assertRaises(ValueError):
                cleanup.clean_stl_file(trunc_path)

            # 2. 0-triangle binary STL
            zero_path = Path(tmp) / "zero.stl"
            zero_path.write_bytes(_build_binary_stl([]))
            with self.assertRaises(ValueError):
                cleanup.clean_stl_file(zero_path)

            # 3. Malformed and empty ASCII STLs
            bad_ascii = Path(tmp) / "bad_ascii.stl"
            bad_ascii.write_text("solid broken\n  facet normal 0 0 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cleanup.clean_stl_file(bad_ascii)

            empty_ascii = Path(tmp) / "empty_ascii.stl"
            empty_ascii.write_text("solid empty\nendsolid empty\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cleanup.clean_stl_file(empty_ascii)

            # 4. All-NaN STL
            nan_pos = np.full((3, 3), np.nan, dtype=np.float32)
            nan_norm = np.zeros((3, 3), dtype=np.float32)
            nan_uv = np.zeros((3, 2), dtype=np.float32)
            nan_idx = np.array([0, 1, 2], dtype=np.uint16)
            nan_path = Path(tmp) / "nan.stl"
            nan_path.write_bytes(_build_binary_stl([(nan_pos, nan_norm, nan_uv, nan_idx)]))
            with self.assertRaises(ValueError):
                cleanup.clean_stl_file(nan_path)

            # 5. Unsupported extension in clean_file
            obj_path = Path(tmp) / "model.obj"
            obj_path.write_text("v 0 0 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cleanup.clean_file(obj_path)

            # 6. CLI single .stl file
            cli_dir = Path(tmp) / "cli_stls"
            cli_dir.mkdir()
            dirty_stl = _build_binary_stl(
                [_box_mesh(0.0, 0.0, 0.0, 2.0, 2.0, 2.0), _box_mesh(10.0, 0.0, 0.0, 0.1, 0.1, 0.1)]
            )
            single_stl = cli_dir / "part.stl"
            single_stl.write_bytes(dirty_stl)
            proc_single = subprocess.run(
                [sys.executable, str(script_path), str(single_stl)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_single.returncode, 0, msg=proc_single.stderr)
            self.assertTrue((cli_dir / "part_clean.stl").is_file())

            # 7. CLI directory of .stl files
            proc_dir = subprocess.run(
                [sys.executable, str(script_path), str(cli_dir), "-o", str(Path(tmp) / "cli_out")],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_dir.returncode, 0, msg=proc_dir.stderr)
            self.assertTrue((Path(tmp) / "cli_out" / "part.stl").is_file())

    def test_intersecting_figure_on_wider_pedestal_stl_and_glb(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "cleanup.py"
        # Wide flat pedestal: [-10, 10] x [-10, 10] x [-0.5, 0.5], area = 880
        pedestal = _box_mesh(0.0, 0.0, 0.0, 10.0, 10.0, 0.5)
        # Narrower taller figure box: [-2, 2] x [-2, 2] x [0.0, 15.0], penetrates pedestal, area = 272 < 880
        figure = _box_mesh(0.0, 0.0, 7.5, 2.0, 2.0, 7.5)
        crumb = _box_mesh(25.0, 0.0, 0.0, 0.5, 0.5, 0.5)

        stl_bytes = _build_binary_stl([pedestal, figure, crumb])
        glb_bytes = _build_simple_glb([pedestal, figure, crumb])

        with tempfile.TemporaryDirectory() as tmp:
            stl_src = Path(tmp) / "statue.stl"
            glb_src = Path(tmp) / "statue.glb"
            stl_src.write_bytes(stl_bytes)
            glb_src.write_bytes(glb_bytes)

            for src, ext in ((stl_src, ".stl"), (glb_src, ".glb")):
                s_vert = cleanup.clean_file(src, output_path=Path(tmp) / f"merged_v{ext}", connectivity="vertex")
                self.assertEqual(s_vert.total_components, 2)
                self.assertEqual(s_vert.kept_components, 1)
                self.assertEqual(s_vert.kept_faces, 24)
                kept_comp = s_vert.components[0]
                self.assertAlmostEqual(kept_comp.bbox_min[2], -0.5, places=4)
                self.assertAlmostEqual(kept_comp.bbox_max[2], 15.0, places=4)

                s_edge = cleanup.clean_file(src, output_path=Path(tmp) / f"merged_e{ext}", connectivity="edge")
                self.assertEqual(s_edge.total_components, 2)
                self.assertEqual(s_edge.kept_components, 1)
                self.assertEqual(s_edge.kept_faces, 24)

                s_off = cleanup.clean_file(
                    src,
                    output_path=Path(tmp) / f"no_merge{ext}",
                    merge_intersecting=False,
                )
                self.assertEqual(s_off.total_components, 3)
                self.assertEqual(s_off.kept_components, 1)
                self.assertEqual(s_off.kept_faces, 12)
                self.assertAlmostEqual(s_off.components[0].bbox_max[2], 0.5, places=4)

            # Verify CLI --no-merge-intersecting flag
            cli_out = Path(tmp) / "cli_nomerge.stl"
            proc = subprocess.run(
                [sys.executable, str(script_path), str(stl_src), "-o", str(cli_out), "--no-merge-intersecting"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            _, n_cells = _stl_bounds_and_cell_count(cli_out)
            self.assertEqual(n_cells, 12)

    def test_flush_touching_and_hovering_figure_on_pedestal(self) -> None:
        pedestal = _box_mesh(0.0, 0.0, 0.0, 10.0, 10.0, 0.5)  # top at z = 0.5
        figure_exact = _box_mesh(0.0, 0.0, 8.0, 2.0, 2.0, 7.5)  # bottom at z = 0.5
        figure_near = _box_mesh(0.0, 0.0, 8.0 + 1e-6, 2.0, 2.0, 7.5)  # bottom at z = 0.5 + 1e-6
        figure_hover = _box_mesh(0.0, 0.0, 8.05, 2.0, 2.0, 7.5)  # bottom at z = 0.55

        # Open vertical wall resting flush on pedestal top z = 0.5 (no bottom cap)
        wall_pos = np.array([[1.0, 1.0, 0.5], [5.0, 1.0, 0.5], [3.0, 1.0, 6.0]], dtype=np.float32)
        wall_norm = np.zeros_like(wall_pos)
        wall_uv = np.zeros((3, 2), dtype=np.float32)
        wall_idx = np.array([0, 1, 2], dtype=np.uint16)
        wall = (wall_pos, wall_norm, wall_uv, wall_idx)

        with tempfile.TemporaryDirectory() as tmp:
            for name, parts, expected_comps, expected_faces in (
                ("exact", [pedestal, figure_exact], 1, 24),
                ("near", [pedestal, figure_near], 1, 24),
                ("wall", [pedestal, wall], 1, 13),
                ("hover", [pedestal, figure_hover], 2, 12),
            ):
                src = Path(tmp) / f"{name}.stl"
                src.write_bytes(_build_binary_stl(parts))
                for conn in ("vertex", "edge"):
                    stats = cleanup.clean_stl_file(src, dry_run=True, connectivity=conn)
                    self.assertEqual(stats.total_components, expected_comps, msg=f"{name}/{conn}")
                    self.assertEqual(stats.kept_faces, expected_faces, msg=f"{name}/{conn}")

    def test_transitive_intersecting_chain_and_coplanar_star(self) -> None:
        pedestal = _box_mesh(0.0, 0.0, 0.0, 10.0, 10.0, 0.5)
        torso = _box_mesh(0.0, 0.0, 3.0, 1.5, 1.5, 2.8)  # penetrates pedestal
        weapon = _box_mesh(3.0, 0.0, 4.0, 2.0, 0.4, 0.4)  # penetrates torso, not pedestal
        crumb = _box_mesh(25.0, 0.0, 0.0, 0.2, 0.2, 0.2)

        # Coplanar Star-of-David overlapping triangles (no vertex of either inside the other)
        s1_pos = np.array([[0.0, 2.0, 0.0], [-1.732, -1.0, 0.0], [1.732, -1.0, 0.0]], dtype=np.float32)
        s2_pos = np.array([[0.0, -2.0, 0.0], [1.732, 1.0, 0.0], [-1.732, 1.0, 0.0]], dtype=np.float32)
        s_norm = np.zeros_like(s1_pos)
        s_uv = np.zeros((3, 2), dtype=np.float32)
        s_idx = np.array([0, 1, 2], dtype=np.uint16)

        with tempfile.TemporaryDirectory() as tmp:
            chain_src = Path(tmp) / "chain.stl"
            chain_src.write_bytes(_build_binary_stl([pedestal, torso, weapon, crumb]))
            s_chain = cleanup.clean_stl_file(chain_src, dry_run=True)
            self.assertEqual(s_chain.total_components, 2)
            self.assertEqual(s_chain.kept_components, 1)
            self.assertEqual(s_chain.kept_faces, 36)

            star_src = Path(tmp) / "star.stl"
            star_src.write_bytes(_build_binary_stl([(s1_pos, s_norm, s_uv, s_idx), (s2_pos, s_norm, s_uv, s_idx)]))
            s_star = cleanup.clean_stl_file(star_src, dry_run=True, connectivity="edge")
            self.assertEqual(s_star.total_components, 1)
            self.assertEqual(s_star.kept_faces, 2)

    def test_real_fixtures_jabba_and_wraith_preserve_figure_and_pedestal(self) -> None:
        fixtures_dir = Path(__file__).resolve().parents[2] / "printguard" / "tests" / "fixtures"
        jabba_path = fixtures_dir / "jabba.stl"
        wraith_path = fixtures_dir / "wraith.stl"
        if not jabba_path.is_file() or not wraith_path.is_file():
            self.skipTest("Real STL fixtures (jabba.stl / wraith.stl) not available.")

        with tempfile.TemporaryDirectory() as tmp:
            jabba_out = Path(tmp) / "jabba_clean.stl"
            j_stats = cleanup.clean_stl_file(jabba_path, output_path=jabba_out)
            self.assertTrue(j_stats.modified)
            self.assertEqual(j_stats.total_components, 5)
            self.assertEqual(j_stats.kept_components, 1)
            self.assertEqual(j_stats.kept_faces, 1998632)
            self.assertEqual(j_stats.removed_faces, 1492)
            j_kept = j_stats.components[0]
            self.assertLessEqual(j_kept.bbox_min[2], -0.49)
            self.assertGreaterEqual(j_kept.bbox_max[2], 32.0)
            self.assertLessEqual(j_kept.bbox_min[0], -24.9)
            self.assertGreaterEqual(j_kept.bbox_max[0], 24.9)

            j_recheck = cleanup.clean_stl_file(jabba_out, dry_run=True)
            self.assertEqual(j_recheck.total_components, 1)
            self.assertFalse(j_recheck.modified)

        w_stats = cleanup.clean_stl_file(wraith_path, dry_run=True)
        self.assertEqual(w_stats.total_components, 5)
        self.assertEqual(w_stats.kept_components, 1)
        self.assertEqual(w_stats.kept_faces, 1996354)
        self.assertEqual(w_stats.removed_faces, 3770)
        w_kept = w_stats.components[0]
        self.assertLessEqual(w_kept.bbox_min[2], -0.74)
        self.assertGreaterEqual(w_kept.bbox_max[2], 50.0)


if __name__ == "__main__":
    unittest.main()
