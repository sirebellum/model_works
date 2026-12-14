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
import exhibit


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

            pv_mesh = exhibit._load_and_normalize_mesh(stats_z.stl_path, up_axis="z")
            bounds = pv_mesh.bounds  # (xmin, xmax, ymin, ymax, zmin, zmax)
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
            pv_mesh_y = exhibit._load_and_normalize_mesh(stats_y.stl_path, up_axis="z")
            bounds_y = pv_mesh_y.bounds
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


if __name__ == "__main__":
    unittest.main()
