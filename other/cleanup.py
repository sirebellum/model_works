#!/usr/bin/env python3
"""Remove disconnected floating pieces and crumbs from 3D .glb and .stl files."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
import struct
import sys
import tempfile
import urllib.parse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

GLB_MAGIC = 0x46546C67  # "glTF"
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # "JSON"
CHUNK_TYPE_BIN = 0x004E4942  # "BIN\0"

ARRAY_BUFFER_TARGET = 34962
ELEMENT_ARRAY_BUFFER_TARGET = 34963

PRIMITIVE_MODE_POINTS = 0
PRIMITIVE_MODE_LINES = 1
PRIMITIVE_MODE_LINE_LOOP = 2
PRIMITIVE_MODE_LINE_STRIP = 3
PRIMITIVE_MODE_TRIANGLES = 4
PRIMITIVE_MODE_TRIANGLE_STRIP = 5
PRIMITIVE_MODE_TRIANGLE_FAN = 6

TRIANGLE_PRIMITIVE_MODES = frozenset(
    {PRIMITIVE_MODE_TRIANGLES, PRIMITIVE_MODE_TRIANGLE_STRIP, PRIMITIVE_MODE_TRIANGLE_FAN}
)

UNSUPPORTED_MESH_EXTENSIONS = frozenset({"KHR_draco_mesh_compression", "EXT_meshopt_compression"})

COMPONENT_DTYPE_MAP: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}

SIGNED_INT_NORMALIZATION_DIVISOR: dict[int, float] = {
    5120: 127.0,
    5122: 32767.0,
}

UNSIGNED_INT_NORMALIZATION_DIVISOR: dict[int, float] = {
    5121: 255.0,
    5123: 65535.0,
}

ACCESSOR_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

SUPPORTED_EXTENSIONS = frozenset({".glb", ".stl"})

STL_RECORD_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


@dataclass
class ComponentInfo:
    """Metrics for a single 3D connected component in world space."""

    component_id: int
    face_count: int
    surface_area: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    kept: bool


@dataclass
class CleanupStats:
    """Summary of a single .glb or .stl cleanup operation."""

    input_path: Path
    output_path: Path | None
    stl_path: Path | None
    total_components: int
    kept_components: int
    removed_components: int
    total_faces: int
    kept_faces: int
    removed_faces: int
    total_area: float
    kept_area: float
    modified: bool
    components: list[ComponentInfo] = field(default_factory=list)


@dataclass
class BatchCleanupResult:
    """Summary of a recursive directory cleanup run."""

    succeeded: list[CleanupStats] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)


@dataclass
class _PrimitiveInstance:
    """Extracted world-space geometry for one traversed (node, mesh, primitive) instance."""

    node_idx: int
    mesh_idx: int
    prim_idx: int
    orig_prim_count: int
    pos_world: np.ndarray  # (V_prim, 3) float64
    faces_local: np.ndarray  # (F_prim, 3) int64
    neg_det: bool
    mode: int


class _UnionFind:
    """Iterative Union-Find with path halving and union by rank."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1


def _pad_bytes(data: bytes, alignment: int, pad_byte: bytes) -> bytes:
    """Pad `data` to a multiple of `alignment` bytes using `pad_byte`."""
    rem = len(data) % alignment
    if rem == 0:
        return data
    return data + pad_byte * (alignment - rem)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write `data` to `dest` via a sibling temporary file and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_glb(data: bytes) -> tuple[dict[str, Any], bytes, list[tuple[int, bytes]]]:
    """Parse a GLB 2.0 binary container into (gltf_dict, bin_chunk, extra_chunks)."""
    if len(data) < 12:
        raise ValueError("File is too small to be a valid GLB 2.0 container.")
    magic, version, total_length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic header: 0x{magic:08x} (expected 0x{GLB_MAGIC:08x}).")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version: {version} (expected {GLB_VERSION}).")
    if total_length > len(data) or total_length < 12:
        raise ValueError(f"Truncated GLB container: header declares {total_length} bytes, got {len(data)}.")

    offset = 12
    json_chunk: bytes | None = None
    bin_chunk = b""
    has_bin = False
    extra_chunks: list[tuple[int, bytes]] = []

    while offset < total_length:
        if offset + 8 > total_length:
            raise ValueError("Truncated GLB chunk header.")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > total_length:
            raise ValueError(f"Truncated GLB chunk payload (type 0x{chunk_type:08x}).")
        payload = data[offset : offset + chunk_len]
        offset += chunk_len

        if json_chunk is None:
            if chunk_type != CHUNK_TYPE_JSON:
                raise ValueError(f"First GLB chunk must be JSON (0x{CHUNK_TYPE_JSON:08x}), got 0x{chunk_type:08x}.")
            json_chunk = payload
        elif chunk_type == CHUNK_TYPE_BIN and not has_bin:
            bin_chunk = payload
            has_bin = True
        else:
            extra_chunks.append((chunk_type, payload))

    if json_chunk is None:
        raise ValueError("GLB container is missing the required JSON chunk.")

    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to decode GLB JSON chunk: {exc}") from exc
    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON root must be a JSON object.")

    return gltf, bin_chunk, extra_chunks


def _build_glb(
    gltf: dict[str, Any],
    bin_data: bytes,
    extra_chunks: Sequence[tuple[int, bytes]] = (),
) -> bytes:
    """Serialize a glTF dict, binary buffer, and optional trailing chunks into GLB 2.0 bytes."""
    json_raw = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_padded = _pad_bytes(json_raw, 4, b" ")

    chunks: list[tuple[int, bytes]] = [(CHUNK_TYPE_JSON, json_padded)]
    has_buffers = bool(gltf.get("buffers"))
    if bin_data or has_buffers:
        chunks.append((CHUNK_TYPE_BIN, _pad_bytes(bin_data, 4, b"\x00")))

    for chunk_type, payload in extra_chunks:
        chunks.append((chunk_type, _pad_bytes(payload, 4, b"\x00")))

    total_length = 12 + sum(8 + len(payload) for _, payload in chunks)
    parts = [struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_length)]
    for chunk_type, payload in chunks:
        parts.append(struct.pack("<II", len(payload), chunk_type))
        parts.append(payload)
    return b"".join(parts)


def _decode_data_uri(uri: str) -> bytes:
    """Decode a glTF RFC 2397 data: URI into raw bytes."""
    header, sep, payload = uri[5:].partition(",")
    if not sep:
        raise ValueError("Malformed data: URI in glTF buffer.")
    if ";base64" in header.lower():
        return base64.b64decode(payload)
    return urllib.parse.unquote_to_bytes(payload)


def _load_buffers(gltf: dict[str, Any], bin_chunk: bytes) -> list[bytes]:
    """Resolve GLB buffers (BIN chunk and embedded data: URIs)."""
    buffer_defs = gltf.get("buffers", [])
    resolved: list[bytes] = []
    for idx, buf_def in enumerate(buffer_defs):
        uri = buf_def.get("uri")
        if uri is None:
            if idx != 0:
                raise ValueError(f"glTF buffer[{idx}] omits 'uri' but only buffer[0] can reference the GLB BIN chunk.")
            resolved.append(bin_chunk)
        elif isinstance(uri, str) and uri.startswith("data:"):
            resolved.append(_decode_data_uri(uri))
        else:
            raise ValueError(f"External buffer URI is not supported in standalone GLB cleanup: {uri!r}")
    return resolved


def _check_supported_extensions(gltf: dict[str, Any]) -> None:
    """Raise ValueError if unsupported mesh/buffer compression extensions are present."""
    for ext in gltf.get("extensionsRequired", []):
        if ext in UNSUPPORTED_MESH_EXTENSIONS:
            raise ValueError(f"Unsupported glTF compression extension required: {ext}")

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prim_exts = prim.get("extensions", {})
            for ext in prim_exts:
                if ext in UNSUPPORTED_MESH_EXTENSIONS:
                    raise ValueError(f"Unsupported glTF primitive compression extension: {ext}")

    for bv in gltf.get("bufferViews", []):
        bv_exts = bv.get("extensions", {})
        for ext in bv_exts:
            if ext in UNSUPPORTED_MESH_EXTENSIONS:
                raise ValueError(f"Unsupported glTF bufferView compression extension: {ext}")


def _accessor_layout(acc: dict[str, Any]) -> tuple[np.dtype[Any], int, int]:
    """Return (numpy_dtype, components_per_element, element_byte_size) for a glTF accessor."""
    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    if comp_type not in COMPONENT_DTYPE_MAP:
        raise ValueError(f"Unsupported glTF accessor componentType: {comp_type!r}")
    if acc_type not in ACCESSOR_TYPE_COUNTS:
        raise ValueError(f"Unsupported glTF accessor type: {acc_type!r}")
    dtype = COMPONENT_DTYPE_MAP[comp_type]
    comp_count = ACCESSOR_TYPE_COUNTS[acc_type]
    return dtype, comp_count, comp_count * dtype.itemsize


def _read_strided_bytes(
    buf: bytes,
    start_offset: int,
    count: int,
    elem_size: int,
    stride: int,
) -> np.ndarray:
    """Read `(count, elem_size)` uint8 rows from `buf` supporting arbitrary byteStride."""
    if count == 0:
        return np.zeros((0, elem_size), dtype=np.uint8)
    if stride < elem_size:
        raise ValueError(f"Invalid bufferView byteStride ({stride}) smaller than element size ({elem_size}).")
    needed_end = start_offset + (count - 1) * stride + elem_size
    if start_offset < 0 or needed_end > len(buf):
        raise ValueError(
            f"glTF accessor slice [{start_offset}:{needed_end}] exceeds buffer length ({len(buf)})."
        )
    if stride == elem_size:
        arr = np.frombuffer(buf, dtype=np.uint8, count=count * elem_size, offset=start_offset)
        return arr.reshape((count, elem_size)).copy()

    raw_span = np.frombuffer(buf, dtype=np.uint8, count=needed_end - start_offset, offset=start_offset)
    row_offsets = np.arange(count, dtype=np.int64)[:, None] * stride
    col_offsets = np.arange(elem_size, dtype=np.int64)[None, :]
    return raw_span[row_offsets + col_offsets].copy()


def _read_accessor_raw_rows(
    gltf: dict[str, Any],
    buffers: Sequence[bytes],
    acc_idx: int,
) -> np.ndarray:
    """Return `(count, elem_byte_size)` uint8 array for an accessor, applying sparse overrides."""
    accessors = gltf.get("accessors", [])
    if acc_idx < 0 or acc_idx >= len(accessors):
        raise ValueError(f"Accessor index out of range: {acc_idx}")
    acc = accessors[acc_idx]
    count = int(acc["count"])
    _, _, elem_size = _accessor_layout(acc)

    if "bufferView" in acc:
        bv_idx = int(acc["bufferView"])
        buffer_views = gltf.get("bufferViews", [])
        if bv_idx < 0 or bv_idx >= len(buffer_views):
            raise ValueError(f"BufferView index out of range: {bv_idx}")
        bv = buffer_views[bv_idx]
        buf = buffers[int(bv.get("buffer", 0))]
        start_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or elem_size)
        rows = _read_strided_bytes(buf, start_offset, count, elem_size, stride)
    else:
        rows = np.zeros((count, elem_size), dtype=np.uint8)

    sparse = acc.get("sparse")
    if sparse is not None:
        s_count = int(sparse["count"])
        if s_count > 0:
            buffer_views = gltf.get("bufferViews", [])
            s_idx_def = sparse["indices"]
            s_idx_bv = buffer_views[int(s_idx_def["bufferView"])]
            s_idx_comp = int(s_idx_def["componentType"])
            if s_idx_comp not in (5121, 5123, 5125):
                raise ValueError(f"Unsupported sparse index componentType: {s_idx_comp}")
            idx_dtype = COMPONENT_DTYPE_MAP[s_idx_comp]
            idx_start = int(s_idx_bv.get("byteOffset", 0)) + int(s_idx_def.get("byteOffset", 0))
            idx_rows = _read_strided_bytes(
                buffers[int(s_idx_bv.get("buffer", 0))],
                idx_start,
                s_count,
                idx_dtype.itemsize,
                idx_dtype.itemsize,
            )
            sparse_indices = idx_rows.view(idx_dtype).reshape(-1).astype(np.int64)

            s_val_def = sparse["values"]
            s_val_bv = buffer_views[int(s_val_def["bufferView"])]
            val_start = int(s_val_bv.get("byteOffset", 0)) + int(s_val_def.get("byteOffset", 0))
            sparse_values = _read_strided_bytes(
                buffers[int(s_val_bv.get("buffer", 0))],
                val_start,
                s_count,
                elem_size,
                elem_size,
            )
            rows[sparse_indices] = sparse_values

    return rows


def _decode_raw_rows_to_values(rows: np.ndarray, acc: dict[str, Any], apply_norm: bool = True) -> np.ndarray:
    """View `(count, elem_byte_size)` uint8 rows as typed numeric values."""
    dtype, comp_count, _ = _accessor_layout(acc)
    count = rows.shape[0]
    contiguous = np.ascontiguousarray(rows)
    arr = contiguous.view(dtype)
    arr = arr.reshape((count,)) if comp_count == 1 else arr.reshape((count, comp_count))

    if apply_norm and acc.get("normalized", False):
        comp_type = int(acc["componentType"])
        if comp_type in UNSIGNED_INT_NORMALIZATION_DIVISOR:
            return arr.astype(np.float64) / UNSIGNED_INT_NORMALIZATION_DIVISOR[comp_type]
        if comp_type in SIGNED_INT_NORMALIZATION_DIVISOR:
            return np.maximum(arr.astype(np.float64) / SIGNED_INT_NORMALIZATION_DIVISOR[comp_type], -1.0)
    return arr


def _decode_accessor_array(
    gltf: dict[str, Any],
    buffers: Sequence[bytes],
    acc_idx: int,
    apply_norm: bool = True,
) -> np.ndarray:
    """Decode a glTF accessor into a numeric NumPy array."""
    acc = gltf["accessors"][acc_idx]
    rows = _read_accessor_raw_rows(gltf, buffers, acc_idx)
    return _decode_raw_rows_to_values(rows, acc, apply_norm=apply_norm)


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Compute a glTF node's 4x4 float64 local transformation matrix."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")

    tx, ty, tz = (float(v) for v in node.get("translation", (0.0, 0.0, 0.0)))
    qx, qy, qz, qw = (float(v) for v in node.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    sx, sy, sz = (float(v) for v in node.get("scale", (1.0, 1.0, 1.0)))

    q_norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if q_norm > 0.0:
        qx, qy, qz, qw = qx / q_norm, qy / q_norm, qz / q_norm, qw / q_norm
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    mat = np.array(
        [
            [(1.0 - 2.0 * (yy + zz)) * sx, 2.0 * (xy - wz) * sy, 2.0 * (xz + wy) * sz, tx],
            [2.0 * (xy + wz) * sx, (1.0 - 2.0 * (xx + zz)) * sy, 2.0 * (yz - wx) * sz, ty],
            [2.0 * (xz - wy) * sx, 2.0 * (yz + wx) * sy, (1.0 - 2.0 * (xx + yy)) * sz, tz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return mat


def _iter_scene_nodes(gltf: dict[str, Any]) -> list[tuple[int, np.ndarray]]:
    """Traverse scene graph and return ordered (node_idx, world_matrix) pairs."""
    nodes = gltf.get("nodes", [])
    if not nodes:
        return []

    scenes = gltf.get("scenes", [])
    root_indices: list[int] = []
    if scenes:
        active_idx = int(gltf.get("scene", 0))
        scene_order = [active_idx] + [i for i in range(len(scenes)) if i != active_idx]
        seen_roots: set[int] = set()
        for s_idx in scene_order:
            if 0 <= s_idx < len(scenes):
                for n_idx in scenes[s_idx].get("nodes", []):
                    if n_idx not in seen_roots:
                        seen_roots.add(n_idx)
                        root_indices.append(int(n_idx))
    else:
        child_nodes: set[int] = set()
        for n in nodes:
            child_nodes.update(int(c) for c in n.get("children", []))
        root_indices = [i for i in range(len(nodes)) if i not in child_nodes]

    visited: set[int] = set()
    traversed: list[tuple[int, np.ndarray]] = []
    stack: list[tuple[int, np.ndarray]] = [
        (r_idx, np.eye(4, dtype=np.float64)) for r_idx in reversed(root_indices)
    ]

    while stack:
        node_idx, parent_mat = stack.pop()
        if node_idx in visited or node_idx < 0 or node_idx >= len(nodes):
            continue
        visited.add(node_idx)
        node = nodes[node_idx]
        world_mat = parent_mat @ _node_local_matrix(node)
        traversed.append((node_idx, world_mat))
        children = node.get("children", [])
        for c_idx in reversed(children):
            stack.append((int(c_idx), world_mat))

    return traversed


def _primitive_to_triangles(indices: np.ndarray, mode: int) -> np.ndarray:
    """Convert TRIANGLES / TRIANGLE_STRIP / TRIANGLE_FAN index array into `(F, 3)` int64 triangles."""
    n = len(indices)
    if mode == PRIMITIVE_MODE_TRIANGLES:
        usable = (n // 3) * 3
        if usable == 0:
            return np.zeros((0, 3), dtype=np.int64)
        return indices[:usable].reshape((-1, 3)).astype(np.int64, copy=False)

    if mode == PRIMITIVE_MODE_TRIANGLE_STRIP:
        if n < 3:
            return np.zeros((0, 3), dtype=np.int64)
        i0 = indices[:-2]
        i1 = indices[1:-1]
        i2 = indices[2:]
        tris = np.stack([i0, i1, i2], axis=1).astype(np.int64, copy=False)
        odd = np.arange(len(tris)) % 2 == 1
        tris[odd, 1], tris[odd, 2] = tris[odd, 2], tris[odd, 1].copy()
        return tris

    if mode == PRIMITIVE_MODE_TRIANGLE_FAN:
        if n < 3:
            return np.zeros((0, 3), dtype=np.int64)
        root = np.full(n - 2, indices[0], dtype=np.int64)
        i1 = indices[1:-1].astype(np.int64, copy=False)
        i2 = indices[2:].astype(np.int64, copy=False)
        return np.stack([root, i1, i2], axis=1)

    raise ValueError(f"Unsupported triangle primitive mode: {mode}")


def _extract_scene_primitives(
    gltf: dict[str, Any],
    buffers: Sequence[bytes],
) -> tuple[list[_PrimitiveInstance], list[tuple[int, int, int]]]:
    """Extract all triangle primitive instances in world space, plus non-triangle primitives encountered."""
    meshes = gltf.get("meshes", [])
    traversed_nodes = _iter_scene_nodes(gltf)

    instances: list[_PrimitiveInstance] = []
    non_triangle_prims: list[tuple[int, int, int]] = []

    if not traversed_nodes and meshes:
        # Fallback if a GLB defines meshes without any scene/nodes array
        traversed_nodes = []

    for node_idx, world_mat in traversed_nodes:
        node = gltf["nodes"][node_idx]
        if "mesh" not in node:
            continue
        mesh_idx = int(node["mesh"])
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            continue
        mesh = meshes[mesh_idx]
        neg_det = bool(np.linalg.det(world_mat[:3, :3]) < 0.0)
        lin_t = world_mat[:3, :3].T
        trans = world_mat[:3, 3]

        for prim_idx, prim in enumerate(mesh.get("primitives", [])):
            mode = int(prim.get("mode", PRIMITIVE_MODE_TRIANGLES))
            if mode not in TRIANGLE_PRIMITIVE_MODES:
                non_triangle_prims.append((node_idx, mesh_idx, prim_idx))
                continue

            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue

            pos_local = _decode_accessor_array(gltf, buffers, int(attrs["POSITION"]), apply_norm=True)
            pos_local = np.asarray(pos_local, dtype=np.float64)
            if pos_local.ndim != 2 or pos_local.shape[1] != 3 or pos_local.shape[0] == 0:
                continue

            pos_world = pos_local @ lin_t + trans
            if "indices" in prim:
                raw_indices = _decode_accessor_array(gltf, buffers, int(prim["indices"]), apply_norm=False)
                raw_indices = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
            else:
                raw_indices = np.arange(pos_world.shape[0], dtype=np.int64)

            faces_local = _primitive_to_triangles(raw_indices, mode)
            if faces_local.shape[0] == 0:
                continue

            # Guard against out-of-range indices
            if faces_local.min() < 0 or faces_local.max() >= pos_world.shape[0]:
                raise ValueError(
                    f"Primitive index out of vertex bounds in mesh {mesh_idx}, primitive {prim_idx}."
                )

            instances.append(
                _PrimitiveInstance(
                    node_idx=node_idx,
                    mesh_idx=mesh_idx,
                    prim_idx=prim_idx,
                    orig_prim_count=len(mesh.get("primitives", [])),
                    pos_world=pos_world,
                    faces_local=faces_local,
                    neg_det=neg_det,
                    mode=mode,
                )
            )

    return instances, non_triangle_prims


def _group_equal_rows_union(keys_contiguous: np.ndarray, uf: _UnionFind, elem_ids: np.ndarray) -> None:
    """Sort rows by exact byte representation and union all elements sharing identical keys."""
    n = keys_contiguous.shape[0]
    if n <= 1:
        return
    byte_width = keys_contiguous.shape[1] * keys_contiguous.dtype.itemsize
    key_view = keys_contiguous.view(np.dtype((np.void, byte_width))).reshape(-1)
    order = np.argsort(key_view, kind="mergesort")
    sorted_keys = key_view[order]
    sorted_ids = elem_ids[order]
    diff = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.concatenate(([0], diff))
    ends = np.concatenate((diff, [n]))
    multi = np.flatnonzero((ends - starts) > 1)
    for s, e in zip(starts[multi].tolist(), ends[multi].tolist()):
        root = int(sorted_ids[s])
        for k in range(s + 1, e):
            uf.union(root, int(sorted_ids[k]))


def _weld_vertices_spatial(positions: np.ndarray, weld_tol: float) -> tuple[np.ndarray, int]:
    """
    Weld 3D positions within `weld_tol * bbox_diagonal` using 8-shift grid hashing + Union-Find.

    Returns `(welded_ids_per_vertex, num_unique_welded_ids)`.
    """
    n = positions.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0

    pos = np.ascontiguousarray(positions, dtype=np.float64) + 0.0  # Canonicalize -0.0 -> +0.0
    byte_width = pos.shape[1] * pos.dtype.itemsize
    pos_view = pos.view(np.dtype((np.void, byte_width))).reshape(-1)
    _, first_idx, inv = np.unique(pos_view, return_index=True, return_inverse=True)
    uniq_pos = np.ascontiguousarray(pos[first_idx])
    num_uniq = uniq_pos.shape[0]

    vmin = uniq_pos.min(axis=0)
    vmax = uniq_pos.max(axis=0)
    diag = float(np.linalg.norm(vmax - vmin))

    if weld_tol <= 0.0 or diag <= 0.0 or num_uniq <= 1:
        return inv.astype(np.int64), num_uniq

    uf = _UnionFind(num_uniq)
    elem_ids = np.arange(num_uniq, dtype=np.int64)
    delta = weld_tol * diag
    cell_size = 2.0 * delta
    for sx in (0.0, delta):
        for sy in (0.0, delta):
            for sz in (0.0, delta):
                shift = np.array((sx, sy, sz), dtype=np.float64)
                coords = np.floor((uniq_pos - vmin + shift) / cell_size).astype(np.int64)
                _group_equal_rows_union(np.ascontiguousarray(coords), uf, elem_ids)

    roots = np.array([uf.find(i) for i in range(num_uniq)], dtype=np.int64)
    _, uniq_dense = np.unique(roots, return_inverse=True)
    num_welded = int(uniq_dense.max()) + 1 if uniq_dense.size > 0 else 0
    return uniq_dense[inv].astype(np.int64), num_welded


def _clip_segments_2d_to_tris_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    tol_2d: float,
    require_positive_dim: bool,
) -> bool:
    """Vectorized Cyrus-Beck 2D segment-vs-triangle clipping on `(N, 2)` arrays."""
    area2 = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    flip = area2 < 0.0
    if flip.any():
        v1 = v1.copy()
        v2 = v2.copy()
        tmp = v1[flip].copy()
        v1[flip] = v2[flip]
        v2[flip] = tmp
    valid = np.abs(area2) > 1e-24
    if not valid.any():
        return False

    d = p1 - p0
    s_min = np.zeros(p0.shape[0], dtype=np.float64)
    s_max = np.ones(p0.shape[0], dtype=np.float64)
    alive = valid.copy()
    d_len = np.hypot(d[:, 0], d[:, 1])
    d_scale = np.maximum(d_len, 1.0)

    for va, vb in ((v0, v1), (v1, v2), (v2, v0)):
        e = vb - va
        nx = -e[:, 1]
        ny = e[:, 0]
        elen = np.hypot(nx, ny)
        num = (p0[:, 0] - va[:, 0]) * nx + (p0[:, 1] - va[:, 1]) * ny
        denom = d[:, 0] * nx + d[:, 1] * ny
        rhs = -tol_2d * elen

        par = np.abs(denom) <= 1e-15 * elen * d_scale
        alive &= ~(par & (num < rhs))

        pos = (~par) & (denom > 0.0)
        if pos.any():
            s_min[pos] = np.maximum(s_min[pos], (rhs[pos] - num[pos]) / denom[pos])

        neg = (~par) & (denom < 0.0)
        if neg.any():
            s_max[neg] = np.minimum(s_max[neg], (rhs[neg] - num[neg]) / denom[neg])

        alive &= s_min <= s_max + 1e-12
        if not alive.any():
            return False

    if require_positive_dim:
        overlap_len = (s_max - s_min) * d_len
        return bool(np.any(alive & (overlap_len > np.maximum(1e-6 * d_len, 1e-12))))
    return bool(np.any(alive & (s_min <= s_max + 1e-12)))


def _coplanar_tri_batch_intersects(
    ta: np.ndarray,
    tb_batch: np.ndarray,
    drop_axis: int,
    tol_2d: float,
    require_positive_dim: bool,
) -> bool:
    """Test if triangle `ta` overlaps any triangle in `tb_batch` projected along `drop_axis`."""
    axes = [ax for ax in range(3) if ax != drop_axis]
    a2 = ta[:, axes]
    b2 = tb_batch[:, :, axes]
    k = tb_batch.shape[0]

    for i, j in ((0, 1), (1, 2), (2, 0)):
        p0 = np.broadcast_to(a2[i], (k, 2))
        p1 = np.broadcast_to(a2[j], (k, 2))
        if _clip_segments_2d_to_tris_2d(p0, p1, b2[:, 0], b2[:, 1], b2[:, 2], tol_2d, require_positive_dim):
            return True

    va = np.broadcast_to(a2[0], (k, 2))
    vb = np.broadcast_to(a2[1], (k, 2))
    vc = np.broadcast_to(a2[2], (k, 2))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        if _clip_segments_2d_to_tris_2d(b2[:, i], b2[:, j], va, vb, vc, tol_2d, require_positive_dim):
            return True
    return False


def _moller_interval(pts_1d: np.ndarray, d: np.ndarray, eps_d: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute projected intersection-line `[tmin, tmax]` intervals for a batch of triangles."""
    m = d.shape[0]
    tmin = np.full(m, np.inf, dtype=np.float64)
    tmax = np.full(m, -np.inf, dtype=np.float64)
    for k in range(3):
        on = np.abs(d[:, k]) <= eps_d
        if on.any():
            tmin[on] = np.minimum(tmin[on], pts_1d[on, k])
            tmax[on] = np.maximum(tmax[on], pts_1d[on, k])
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = (d[:, i] * d[:, j]) < 0.0
        if cross.any():
            di = d[cross, i]
            dj = d[cross, j]
            p = pts_1d[cross, i] + (pts_1d[cross, j] - pts_1d[cross, i]) * (di / (di - dj))
            tmin[cross] = np.minimum(tmin[cross], p)
            tmax[cross] = np.maximum(tmax[cross], p)
    return tmin, tmax


def _single_tri_vs_batch_intersects(
    ta: np.ndarray,
    tb: np.ndarray,
    contact_tol: float,
    num_eps: float,
    require_positive_dim: bool,
) -> bool:
    """Test whether a single triangle `ta` `(3, 3)` touches or intersects any triangle in `tb` `(M, 3, 3)`."""
    if tb.shape[0] == 0:
        return False
    na = np.cross(ta[1] - ta[0], ta[2] - ta[0])
    na_len = float(np.linalg.norm(na))
    if na_len <= 1e-30:
        return False
    na_u = na / na_len

    nb = np.cross(tb[:, 1] - tb[:, 0], tb[:, 2] - tb[:, 0])
    nb_len = np.linalg.norm(nb, axis=1)
    valid_b = nb_len > 1e-30
    if not valid_b.any():
        return False
    tb = tb[valid_b]
    nb_u = nb[valid_b] / nb_len[valid_b, None]

    plane_tol = max(contact_tol, num_eps)

    db = np.einsum("ijk,k->ij", tb - ta[0], na_u)
    keep = ~(np.all(db > plane_tol, axis=1) | np.all(db < -plane_tol, axis=1))
    if not keep.any():
        return False
    tb = tb[keep]
    nb_u = nb_u[keep]
    db = db[keep]

    da = np.einsum("ijk,ik->ij", ta[None, :, :] - tb[:, 0:1, :], nb_u)
    keep2 = ~(np.all(da > plane_tol, axis=1) | np.all(da < -plane_tol, axis=1))
    if not keep2.any():
        return False
    tb = tb[keep2]
    nb_u = nb_u[keep2]
    db = db[keep2]
    da = da[keep2]

    d_line = np.cross(na_u[None, :], nb_u)
    d_len = np.linalg.norm(d_line, axis=1)
    tol_2d = num_eps if require_positive_dim else plane_tol

    near_plane_a = (d_len < 1e-7) | np.all(np.abs(db) <= plane_tol, axis=1)
    if near_plane_a.any():
        drop_a = int(np.argmax(np.abs(na_u)))
        if _coplanar_tri_batch_intersects(ta, tb[near_plane_a], drop_a, tol_2d, require_positive_dim):
            return True

    near_plane_b = (~near_plane_a) & np.all(np.abs(da) <= plane_tol, axis=1)
    if near_plane_b.any():
        tb_b = tb[near_plane_b]
        drop_axes = np.argmax(np.abs(nb_u[near_plane_b]), axis=1)
        for ax in (0, 1, 2):
            sub_mask = drop_axes == ax
            if sub_mask.any():
                if _coplanar_tri_batch_intersects(ta, tb_b[sub_mask], ax, tol_2d, require_positive_dim):
                    return True

    non_cop = ~(near_plane_a | near_plane_b)
    if non_cop.any():
        tb_nc = tb[non_cop]
        db_nc = db[non_cop]
        da_nc = da[non_cop]
        d_nc = d_line[non_cop]
        dom = np.argmax(np.abs(d_nc), axis=1)
        idx_k = np.arange(tb_nc.shape[0])
        pa_1d = ta[:, dom].T
        pb_1d = tb_nc[idx_k, :, dom]

        a_min, a_max = _moller_interval(pa_1d, da_nc, plane_tol)
        b_min, b_max = _moller_interval(pb_1d, db_nc, plane_tol)

        lo = np.maximum(a_min, b_min)
        hi = np.minimum(a_max, b_max)
        valid_iv = np.isfinite(lo) & np.isfinite(hi)
        if require_positive_dim:
            span = np.maximum(a_max - a_min, b_max - b_min)
            if np.any(valid_iv & ((hi - lo) > np.maximum(1e-6 * span, num_eps * 10.0))):
                return True
        else:
            if np.any(valid_iv & (lo <= hi + plane_tol)):
                return True

    return False


def _tri_sets_intersect(
    ta: np.ndarray,
    mins_a: np.ndarray,
    maxs_a: np.ndarray,
    tb: np.ndarray,
    mins_b: np.ndarray,
    maxs_b: np.ndarray,
    contact_tol: float,
    num_eps: float,
    require_positive_dim: bool,
    depth: int = 0,
) -> bool:
    """Recursively test whether any triangle in set A touches or intersects any triangle in set B."""
    na_cnt = ta.shape[0]
    nb_cnt = tb.shape[0]
    if na_cnt == 0 or nb_cnt == 0:
        return False
    if na_cnt > nb_cnt:
        ta, mins_a, maxs_a, tb, mins_b, maxs_b = tb, mins_b, maxs_b, ta, mins_a, maxs_a
        na_cnt, nb_cnt = nb_cnt, na_cnt
    pad = contact_tol + num_eps

    if na_cnt <= 128 or depth >= 12 or na_cnt * nb_cnt <= 65536:
        for i in range(na_cnt):
            m = np.all(mins_b <= maxs_a[i] + pad, axis=1) & np.all(maxs_b >= mins_a[i] - pad, axis=1)
            if m.any() and _single_tri_vs_batch_intersects(ta[i], tb[m], contact_tol, num_eps, require_positive_dim):
                return True
        return False

    centroids_a = 0.5 * (mins_a + maxs_a)
    spread = centroids_a.max(axis=0) - centroids_a.min(axis=0)
    ax = int(np.argmax(spread))
    if spread[ax] <= 0.0:
        for i in range(na_cnt):
            m = np.all(mins_b <= maxs_a[i] + pad, axis=1) & np.all(maxs_b >= mins_a[i] - pad, axis=1)
            if m.any() and _single_tri_vs_batch_intersects(ta[i], tb[m], contact_tol, num_eps, require_positive_dim):
                return True
        return False

    mid = float(np.median(centroids_a[:, ax]))
    left_a = centroids_a[:, ax] <= mid
    if left_a.all() or (~left_a).all():
        left_a = centroids_a[:, ax] < mid
        if left_a.all() or (~left_a).all():
            for i in range(na_cnt):
                m = np.all(mins_b <= maxs_a[i] + pad, axis=1) & np.all(maxs_b >= mins_a[i] - pad, axis=1)
                if m.any() and _single_tri_vs_batch_intersects(
                    ta[i], tb[m], contact_tol, num_eps, require_positive_dim
                ):
                    return True
            return False

    for mask_side in (left_a, ~left_a):
        sub_mins_a = mins_a[mask_side]
        sub_maxs_a = maxs_a[mask_side]
        bmin = sub_mins_a.min(axis=0) - pad
        bmax = sub_maxs_a.max(axis=0) + pad
        mb = np.all(mins_b <= bmax, axis=1) & np.all(maxs_b >= bmin, axis=1)
        if mb.any() and _tri_sets_intersect(
            ta[mask_side],
            sub_mins_a,
            sub_maxs_a,
            tb[mb],
            mins_b[mb],
            maxs_b[mb],
            contact_tol,
            num_eps,
            require_positive_dim,
            depth + 1,
        ):
            return True
    return False


def _merge_intersecting_components(
    all_used_pos: np.ndarray,
    all_tris: np.ndarray,
    tri_mins: np.ndarray,
    tri_maxs: np.ndarray,
    raw_comp_ids: np.ndarray,
    num_comps: int,
    weld_tol: float,
    connectivity: str,
) -> tuple[np.ndarray, int]:
    """Merge topologically separate components whose triangles physically touch or intersect in 3D."""
    if num_comps <= 1:
        return raw_comp_ids, num_comps

    scene_min = tri_mins.min(axis=0)
    scene_max = tri_maxs.max(axis=0)
    scene_diag = float(np.linalg.norm(scene_max - scene_min))
    contact_tol = weld_tol * scene_diag
    num_eps = 1e-12 * max(scene_diag, 1.0)
    pad = contact_tol + num_eps
    require_positive_dim = connectivity == "edge"

    order = np.argsort(raw_comp_ids, kind="mergesort")
    sorted_cids = raw_comp_ids[order]
    diff = np.flatnonzero(sorted_cids[1:] != sorted_cids[:-1]) + 1
    starts = np.concatenate(([0], diff))
    ends = np.concatenate((diff, [raw_comp_ids.shape[0]]))

    comp_slices: list[np.ndarray] = []
    comp_bmins = np.empty((num_comps, 3), dtype=np.float64)
    comp_bmaxs = np.empty((num_comps, 3), dtype=np.float64)
    for cid, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        sl = order[s:e]
        comp_slices.append(sl)
        comp_bmins[cid] = tri_mins[sl].min(axis=0)
        comp_bmaxs[cid] = tri_maxs[sl].max(axis=0)

    # Sweep-and-prune along the axis with widest component min-bound spread
    spread = comp_bmins.max(axis=0) - comp_bmins.min(axis=0)
    sweep_ax = int(np.argmax(spread))
    other_axes = [ax for ax in range(3) if ax != sweep_ax]
    ax1, ax2 = other_axes[0], other_axes[1]

    s_order = np.argsort(comp_bmins[:, sweep_ax], kind="mergesort")
    sorted_bmins = comp_bmins[s_order]
    sorted_bmaxs = comp_bmaxs[s_order]

    candidate_pairs: list[tuple[int, int]] = []
    min_sweep = sorted_bmins[:, sweep_ax]
    for a_idx in range(num_comps - 1):
        hi = int(np.searchsorted(min_sweep, sorted_bmaxs[a_idx, sweep_ax] + pad, side="right"))
        if hi <= a_idx + 1:
            continue
        sl_min1 = sorted_bmins[a_idx + 1 : hi, ax1]
        sl_max1 = sorted_bmaxs[a_idx + 1 : hi, ax1]
        sl_min2 = sorted_bmins[a_idx + 1 : hi, ax2]
        sl_max2 = sorted_bmaxs[a_idx + 1 : hi, ax2]
        ov = (
            (sl_min1 <= sorted_bmaxs[a_idx, ax1] + pad)
            & (sl_max1 >= sorted_bmins[a_idx, ax1] - pad)
            & (sl_min2 <= sorted_bmaxs[a_idx, ax2] + pad)
            & (sl_max2 >= sorted_bmins[a_idx, ax2] - pad)
        )
        if ov.any():
            ci = int(s_order[a_idx])
            for b_rel in np.flatnonzero(ov).tolist():
                cj = int(s_order[a_idx + 1 + b_rel])
                candidate_pairs.append((ci, cj))

    if not candidate_pairs:
        return raw_comp_ids, num_comps

    # Test smallest component pairs first so small shells merge cheaply
    candidate_pairs.sort(key=lambda pair: min(comp_slices[pair[0]].shape[0], comp_slices[pair[1]].shape[0]))

    comp_uf = _UnionFind(num_comps)
    merged_any = False
    for ci, cj in candidate_pairs:
        if comp_uf.find(ci) == comp_uf.find(cj):
            continue
        si = comp_slices[ci]
        sj = comp_slices[cj]

        # 3-step reciprocal AABB tightening
        mi = np.all(tri_mins[si] <= comp_bmaxs[cj] + pad, axis=1) & np.all(
            tri_maxs[si] >= comp_bmins[cj] - pad, axis=1
        )
        if not mi.any():
            continue
        si_sub = si[mi]
        sub_i_min = tri_mins[si_sub].min(axis=0)
        sub_i_max = tri_maxs[si_sub].max(axis=0)

        mj = np.all(tri_mins[sj] <= sub_i_max + pad, axis=1) & np.all(tri_maxs[sj] >= sub_i_min - pad, axis=1)
        if not mj.any():
            continue
        sj_sub = sj[mj]
        sub_j_min = tri_mins[sj_sub].min(axis=0)
        sub_j_max = tri_maxs[sj_sub].max(axis=0)

        mi2 = np.all(tri_mins[si_sub] <= sub_j_max + pad, axis=1) & np.all(
            tri_maxs[si_sub] >= sub_j_min - pad, axis=1
        )
        if not mi2.any():
            continue
        si_sub = si_sub[mi2]

        ta = all_used_pos[all_tris[si_sub]]
        tb = all_used_pos[all_tris[sj_sub]]
        if _tri_sets_intersect(
            ta,
            tri_mins[si_sub],
            tri_maxs[si_sub],
            tb,
            tri_mins[sj_sub],
            tri_maxs[sj_sub],
            contact_tol,
            num_eps,
            require_positive_dim,
        ):
            comp_uf.union(ci, cj)
            merged_any = True

    if not merged_any:
        return raw_comp_ids, num_comps

    comp_roots = np.array([comp_uf.find(c) for c in range(num_comps)], dtype=np.int64)
    _, dense_comp = np.unique(comp_roots, return_inverse=True)
    new_comp_ids = dense_comp[raw_comp_ids]
    return new_comp_ids.astype(np.int64), int(dense_comp.max()) + 1


def _analyze_components(
    instances: Sequence[_PrimitiveInstance],
    weld_tol: float,
    connectivity: str,
    metric: str,
    keep_components: int,
    min_ratio: float,
    merge_intersecting: bool = True,
) -> tuple[
    list[np.ndarray],  # per-instance boolean keep mask over faces_local
    list[ComponentInfo],
    int,  # total_faces (including any non-finite dropped faces)
    int,  # kept_faces
    float,  # total_area
    float,  # kept_area
    bool,  # any_dropped
]:
    """Build 3D connected components in world space and determine kept triangles."""
    total_raw_faces = sum(inst.faces_local.shape[0] for inst in instances)
    valid_masks: list[np.ndarray] = []
    valid_face_counts: list[int] = []

    used_positions_chunks: list[np.ndarray] = []
    used_tri_local_chunks: list[np.ndarray] = []
    tri_inst_indices: list[np.ndarray] = []
    tri_local_indices: list[np.ndarray] = []

    vert_offset = 0
    for inst_idx, inst in enumerate(instances):
        finite_verts = np.isfinite(inst.pos_world).all(axis=1)
        valid_faces_mask = finite_verts[inst.faces_local].all(axis=1)
        valid_masks.append(valid_faces_mask)

        valid_indices = np.flatnonzero(valid_faces_mask)
        valid_face_counts.append(int(valid_indices.size))
        if valid_indices.size == 0:
            continue

        valid_faces = inst.faces_local[valid_indices]
        used_verts, remapped_faces = np.unique(valid_faces.ravel(), return_inverse=True)
        remapped_tris = remapped_faces.reshape((-1, 3)) + vert_offset

        used_positions_chunks.append(inst.pos_world[used_verts])
        used_tri_local_chunks.append(remapped_tris)
        tri_inst_indices.append(np.full(valid_indices.size, inst_idx, dtype=np.int64))
        tri_local_indices.append(valid_indices)
        vert_offset += int(used_verts.size)

    if not used_tri_local_chunks:
        raise ValueError("Model contains no valid finite triangle geometry.")

    all_used_pos = np.concatenate(used_positions_chunks, axis=0)
    all_tris = np.concatenate(used_tri_local_chunks, axis=0)
    all_tri_inst = np.concatenate(tri_inst_indices, axis=0)
    all_tri_local = np.concatenate(tri_local_indices, axis=0)
    num_valid_tris = all_tris.shape[0]

    welded_vid, num_welded = _weld_vertices_spatial(all_used_pos, weld_tol=weld_tol)
    tri_welded = welded_vid[all_tris]  # (F_valid, 3)

    if connectivity == "vertex":
        comp_uf = _UnionFind(num_welded)
        a_col = tri_welded[:, 0]
        b_col = tri_welded[:, 1]
        c_col = tri_welded[:, 2]
        for a, b, c in zip(a_col.tolist(), b_col.tolist(), c_col.tolist()):
            if a != b:
                comp_uf.union(a, b)
            if b != c:
                comp_uf.union(b, c)
        tri_roots = np.array([comp_uf.find(int(a)) for a in a_col.tolist()], dtype=np.int64)
    elif connectivity == "edge":
        edge_uf = _UnionFind(num_valid_tris)
        e0 = np.stack([tri_welded[:, 0], tri_welded[:, 1]], axis=1)
        e1 = np.stack([tri_welded[:, 1], tri_welded[:, 2]], axis=1)
        e2 = np.stack([tri_welded[:, 2], tri_welded[:, 0]], axis=1)
        edges = np.concatenate([e0, e1, e2], axis=0)
        edge_tris = np.tile(np.arange(num_valid_tris, dtype=np.int64), 3)
        non_collapsed = edges[:, 0] != edges[:, 1]
        edges = edges[non_collapsed]
        edge_tris = edge_tris[non_collapsed]
        if edges.shape[0] > 1:
            edges_sorted = np.ascontiguousarray(np.sort(edges, axis=1), dtype=np.int64)
            _group_equal_rows_union(edges_sorted, edge_uf, edge_tris)
        tri_roots = np.array([edge_uf.find(i) for i in range(num_valid_tris)], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported connectivity mode: {connectivity!r}")

    _, raw_comp_ids = np.unique(tri_roots, return_inverse=True)
    num_comps = int(raw_comp_ids.max()) + 1

    # World-space triangle areas and vertex bounds per component
    v0 = all_used_pos[all_tris[:, 0]]
    v1 = all_used_pos[all_tris[:, 1]]
    v2 = all_used_pos[all_tris[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    tri_mins = np.minimum(np.minimum(v0, v1), v2)
    tri_maxs = np.maximum(np.maximum(v0, v1), v2)

    if merge_intersecting and num_comps > 1:
        raw_comp_ids, num_comps = _merge_intersecting_components(
            all_used_pos=all_used_pos,
            all_tris=all_tris,
            tri_mins=tri_mins,
            tri_maxs=tri_maxs,
            raw_comp_ids=raw_comp_ids,
            num_comps=num_comps,
            weld_tol=weld_tol,
            connectivity=connectivity,
        )

    order = np.argsort(raw_comp_ids, kind="mergesort")
    sorted_cids = raw_comp_ids[order]
    diff = np.flatnonzero(sorted_cids[1:] != sorted_cids[:-1]) + 1
    starts = np.concatenate(([0], diff))
    ends = np.concatenate((diff, [num_valid_tris]))

    raw_metrics: list[tuple[float, float, int, int, tuple[float, float, float], tuple[float, float, float]]] = []
    for cid, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        idx_slice = order[s:e]
        f_count = int(e - s)
        s_area = float(tri_areas[idx_slice].sum())
        b_min_arr = tri_mins[idx_slice].min(axis=0)
        b_max_arr = tri_maxs[idx_slice].max(axis=0)
        b_min = (float(b_min_arr[0]), float(b_min_arr[1]), float(b_min_arr[2]))
        b_max = (float(b_max_arr[0]), float(b_max_arr[1]), float(b_max_arr[2]))
        extents = np.maximum(b_max_arr - b_min_arr, 0.0)
        bbox_vol = float(extents[0] * extents[1] * extents[2])

        if metric == "area":
            primary = s_area
        elif metric == "faces":
            primary = float(f_count)
        elif metric == "bbox":
            primary = bbox_vol
        else:
            raise ValueError(f"Unsupported component metric: {metric!r}")

        raw_metrics.append((primary, s_area, f_count, cid, b_min, b_max))

    # Deterministic descending rank
    raw_metrics.sort(key=lambda item: (item[0], item[1], item[2], -item[3]), reverse=True)
    largest_primary = raw_metrics[0][0]

    kept_raw_cids: set[int] = set()
    component_infos: list[ComponentInfo] = []
    kept_faces_count = 0
    kept_area_total = 0.0
    total_area_all = sum(item[1] for item in raw_metrics)

    for rank_idx, (primary, s_area, f_count, orig_cid, b_min, b_max) in enumerate(raw_metrics):
        keep = False
        if keep_components > 0 and rank_idx < keep_components:
            keep = True
        if min_ratio > 0.0:
            if largest_primary > 0.0 and primary >= min_ratio * largest_primary:
                keep = True
            elif largest_primary == 0.0 and rank_idx == 0:
                keep = True

        if keep:
            kept_raw_cids.add(orig_cid)
            kept_faces_count += f_count
            kept_area_total += s_area

        component_infos.append(
            ComponentInfo(
                component_id=rank_idx,
                face_count=f_count,
                surface_area=s_area,
                bbox_min=b_min,
                bbox_max=b_max,
                kept=keep,
            )
        )

    keep_tri_flags = np.isin(raw_comp_ids, list(kept_raw_cids))

    per_inst_keep_masks = [np.zeros(inst.faces_local.shape[0], dtype=bool) for inst in instances]
    kept_tri_positions = np.flatnonzero(keep_tri_flags)
    for g_tri_idx in kept_tri_positions.tolist():
        inst_i = int(all_tri_inst[g_tri_idx])
        loc_t = int(all_tri_local[g_tri_idx])
        per_inst_keep_masks[inst_i][loc_t] = True

    any_dropped = (kept_faces_count < total_raw_faces) or any(not m.all() for m in valid_masks)
    return (
        per_inst_keep_masks,
        component_infos,
        total_raw_faces,
        kept_faces_count,
        total_area_all,
        kept_area_total,
        any_dropped,
    )


def _compute_native_min_max(values: np.ndarray, comp_type: int) -> tuple[list[Any], list[Any]]:
    """Compute glTF accessor min/max arrays in the accessor's native JSON numeric type."""
    if values.ndim == 1:
        values = values[:, None]
    mins = values.min(axis=0)
    maxs = values.max(axis=0)
    if comp_type == 5126:
        return [float(x) for x in mins.tolist()], [float(x) for x in maxs.tolist()]
    return [int(x) for x in mins.tolist()], [int(x) for x in maxs.tolist()]


def _collect_extension_refs(obj: Any, acc_refs: set[int], bv_refs: set[int], in_ext: bool = False) -> None:
    """Recursively collect accessor and bufferView indices inside glTF `extensions` blocks."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if in_ext:
                if key == "accessor" and isinstance(val, int):
                    acc_refs.add(val)
                elif key == "accessors" and isinstance(val, list):
                    for item in val:
                        if isinstance(item, int):
                            acc_refs.add(item)
                elif key == "bufferView" and isinstance(val, int):
                    bv_refs.add(val)
                elif key == "bufferViews" and isinstance(val, list):
                    for item in val:
                        if isinstance(item, int):
                            bv_refs.add(item)
                _collect_extension_refs(val, acc_refs, bv_refs, in_ext=True)
            else:
                _collect_extension_refs(val, acc_refs, bv_refs, in_ext=(key == "extensions"))
    elif isinstance(obj, list):
        for item in obj:
            _collect_extension_refs(item, acc_refs, bv_refs, in_ext=in_ext)


def _remap_extension_refs(
    obj: Any,
    acc_map: dict[int, int],
    bv_map: dict[int, int],
    in_ext: bool = False,
) -> None:
    """Recursively remap compacted accessor and bufferView indices inside glTF `extensions` blocks."""
    if isinstance(obj, dict):
        for key, val in list(obj.items()):
            if in_ext:
                if key == "accessor" and isinstance(val, int) and val in acc_map:
                    obj[key] = acc_map[val]
                elif key == "accessors" and isinstance(val, list):
                    obj[key] = [acc_map[x] if isinstance(x, int) and x in acc_map else x for x in val]
                elif key == "bufferView" and isinstance(val, int) and val in bv_map:
                    obj[key] = bv_map[val]
                elif key == "bufferViews" and isinstance(val, list):
                    obj[key] = [bv_map[x] if isinstance(x, int) and x in bv_map else x for x in val]
                _remap_extension_refs(val, acc_map, bv_map, in_ext=True)
            else:
                _remap_extension_refs(val, acc_map, bv_map, in_ext=(key == "extensions"))
    elif isinstance(obj, list):
        for item in obj:
            _remap_extension_refs(item, acc_map, bv_map, in_ext=in_ext)


def _compact_gltf_geometry(
    gltf: dict[str, Any],
    buffers: Sequence[bytes],
    instances: Sequence[_PrimitiveInstance],
    per_inst_keep_masks: Sequence[np.ndarray],
) -> tuple[dict[str, Any], bytes]:
    """
    Filter triangles in modified primitives, preserve all attributes & textures losslessly,
    handle shared-mesh instancing, remove empty meshes, and GC unused accessors/bufferViews.
    """
    out_gltf = copy.deepcopy(gltf)
    accessors: list[dict[str, Any]] = out_gltf.setdefault("accessors", [])
    buffer_views: list[dict[str, Any]] = out_gltf.setdefault("bufferViews", [])

    # New binary payloads created for compacted primitives are appended to a working list
    extra_bv_payloads: dict[int, bytes] = {}

    def _add_new_buffer_view(raw_bytes: bytes, target: int) -> int:
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": len(raw_bytes),
                "target": target,
            }
        )
        extra_bv_payloads[bv_idx] = raw_bytes
        return bv_idx

    def _compact_primitive(prim: dict[str, Any], inst: _PrimitiveInstance, keep_mask: np.ndarray) -> bool:
        """Compact `prim` in-place to kept triangles. Return False if primitive becomes empty."""
        if not keep_mask.any():
            return False

        # If all faces of an already-TRIANGLES primitive are kept, keep it untouched
        if keep_mask.all() and inst.mode == PRIMITIVE_MODE_TRIANGLES:
            return True

        kept_faces = inst.faces_local[keep_mask]
        unique_old_verts, remapped = np.unique(kept_faces.ravel(), return_inverse=True)
        new_indices = remapped.reshape(-1)
        num_new_verts = int(unique_old_verts.size)

        # Strictly < 65535 avoids WebGL primitive-restart 0xFFFF collision
        if num_new_verts < 65535:
            idx_comp_type = 5123
            idx_arr = new_indices.astype("<u2")
        else:
            idx_comp_type = 5125
            idx_arr = new_indices.astype("<u4")

        idx_bv = _add_new_buffer_view(idx_arr.tobytes(), ELEMENT_ARRAY_BUFFER_TARGET)
        idx_acc_idx = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": idx_comp_type,
                "count": int(idx_arr.size),
                "type": "SCALAR",
            }
        )
        prim["indices"] = idx_acc_idx
        prim["mode"] = PRIMITIVE_MODE_TRIANGLES

        def _slice_attribute_accessor(old_acc_idx: int, is_position: bool) -> int:
            old_acc = accessors[old_acc_idx]
            raw_rows = _read_accessor_raw_rows(out_gltf, buffers, old_acc_idx)
            sliced_rows = np.ascontiguousarray(raw_rows[unique_old_verts])
            attr_bv = _add_new_buffer_view(sliced_rows.tobytes(), ARRAY_BUFFER_TARGET)

            new_acc: dict[str, Any] = {
                "bufferView": attr_bv,
                "componentType": old_acc["componentType"],
                "count": num_new_verts,
                "type": old_acc["type"],
            }
            if old_acc.get("normalized", False):
                new_acc["normalized"] = True
            if "name" in old_acc:
                new_acc["name"] = old_acc["name"]
            if "extensions" in old_acc:
                new_acc["extensions"] = copy.deepcopy(old_acc["extensions"])
            if "extras" in old_acc:
                new_acc["extras"] = copy.deepcopy(old_acc["extras"])

            if is_position or "min" in old_acc or "max" in old_acc:
                native_vals = _decode_raw_rows_to_values(sliced_rows, new_acc, apply_norm=False)
                mins, maxs = _compute_native_min_max(native_vals, int(new_acc["componentType"]))
                new_acc["min"] = mins
                new_acc["max"] = maxs

            new_acc_idx = len(accessors)
            accessors.append(new_acc)
            return new_acc_idx

        attrs = prim.get("attributes", {})
        for attr_name, old_acc_idx in list(attrs.items()):
            attrs[attr_name] = _slice_attribute_accessor(int(old_acc_idx), is_position=(attr_name == "POSITION"))

        for target in prim.get("targets", []):
            for attr_name, old_acc_idx in list(target.items()):
                target[attr_name] = _slice_attribute_accessor(int(old_acc_idx), is_position=False)

        return True

    # Group traversed primitive instances by mesh_idx -> node_idx -> prim_idx
    by_mesh: dict[int, dict[int, dict[int, tuple[_PrimitiveInstance, np.ndarray]]]] = {}
    for inst, mask in zip(instances, per_inst_keep_masks):
        by_mesh.setdefault(inst.mesh_idx, {}).setdefault(inst.node_idx, {})[inst.prim_idx] = (inst, mask)

    nodes = out_gltf.get("nodes", [])
    meshes = out_gltf.get("meshes", [])

    def _signature_for_node(node_prims: dict[int, tuple[_PrimitiveInstance, np.ndarray]]) -> tuple[Any, ...]:
        sig_parts: list[Any] = []
        for p_idx in sorted(node_prims):
            _, mask = node_prims[p_idx]
            sig_parts.append((p_idx, mask.tobytes()))
        return tuple(sig_parts)

    # Track per-mesh updates
    mesh_updates: list[tuple[int, dict[int, tuple[_PrimitiveInstance, np.ndarray]]]] = []
    for mesh_idx, node_map in by_mesh.items():
        non_empty_groups: dict[tuple[Any, ...], list[int]] = {}
        for node_idx, node_prims in node_map.items():
            has_kept = any(mask.any() for _, mask in node_prims.values())
            if not has_kept:
                # Check if this mesh also has non-triangle primitives we shouldn't detach blindly
                mesh_prims = meshes[mesh_idx].get("primitives", [])
                has_non_tri = any(int(p.get("mode", PRIMITIVE_MODE_TRIANGLES)) not in TRIANGLE_PRIMITIVE_MODES for p in mesh_prims)
                if not has_non_tri:
                    nodes[node_idx].pop("mesh", None)
                    continue
            sig = _signature_for_node(node_prims)
            non_empty_groups.setdefault(sig, []).append(node_idx)

        if not non_empty_groups:
            # All nodes detached -> clear mesh primitives so mesh gets GC'd
            meshes[mesh_idx]["primitives"] = []
            continue

        group_items = list(non_empty_groups.values())
        first_node = group_items[0][0]
        mesh_updates.append((mesh_idx, node_map[first_node]))

        for extra_nodes in group_items[1:]:
            cloned_mesh = copy.deepcopy(meshes[mesh_idx])
            new_mesh_idx = len(meshes)
            meshes.append(cloned_mesh)
            for n_idx in extra_nodes:
                nodes[n_idx]["mesh"] = new_mesh_idx
            mesh_updates.append((new_mesh_idx, node_map[extra_nodes[0]]))

    for mesh_idx, prim_map in mesh_updates:
        orig_prims = meshes[mesh_idx].get("primitives", [])
        new_prims: list[dict[str, Any]] = []
        for p_idx, prim in enumerate(orig_prims):
            if p_idx not in prim_map:
                new_prims.append(prim)
                continue
            inst, mask = prim_map[p_idx]
            if _compact_primitive(prim, inst, mask):
                new_prims.append(prim)
        meshes[mesh_idx]["primitives"] = new_prims

    # Remove empty meshes and remap node["mesh"] indices
    live_mesh_map: dict[int, int] = {}
    kept_meshes: list[dict[str, Any]] = []
    for old_m_idx, mesh in enumerate(meshes):
        if mesh.get("primitives"):
            live_mesh_map[old_m_idx] = len(kept_meshes)
            kept_meshes.append(mesh)
    if kept_meshes or "meshes" in out_gltf:
        out_gltf["meshes"] = kept_meshes

    for node in nodes:
        if "mesh" in node:
            old_m = int(node["mesh"])
            if old_m in live_mesh_map:
                node["mesh"] = live_mesh_map[old_m]
            else:
                node.pop("mesh", None)

    # Garbage-collect unreferenced accessors and bufferViews
    live_accs: set[int] = set()
    live_bvs: set[int] = set()

    for mesh in out_gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                live_accs.add(int(prim["indices"]))
            for acc_idx in prim.get("attributes", {}).values():
                live_accs.add(int(acc_idx))
            for target in prim.get("targets", []):
                for acc_idx in target.values():
                    live_accs.add(int(acc_idx))

    for skin in out_gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            live_accs.add(int(skin["inverseBindMatrices"]))

    for anim in out_gltf.get("animations", []):
        for sampler in anim.get("samplers", []):
            if "input" in sampler:
                live_accs.add(int(sampler["input"]))
            if "output" in sampler:
                live_accs.add(int(sampler["output"]))

    for image in out_gltf.get("images", []):
        if "bufferView" in image:
            live_bvs.add(int(image["bufferView"]))

    _collect_extension_refs(out_gltf, live_accs, live_bvs, in_ext=False)

    for acc_idx in list(live_accs):
        if 0 <= acc_idx < len(accessors):
            acc = accessors[acc_idx]
            if "bufferView" in acc:
                live_bvs.add(int(acc["bufferView"]))
            sparse = acc.get("sparse")
            if sparse is not None:
                if "indices" in sparse and "bufferView" in sparse["indices"]:
                    live_bvs.add(int(sparse["indices"]["bufferView"]))
                if "values" in sparse and "bufferView" in sparse["values"]:
                    live_bvs.add(int(sparse["values"]["bufferView"]))

    # Compact accessors
    acc_map: dict[int, int] = {}
    new_accessors: list[dict[str, Any]] = []
    for old_idx in sorted(live_accs):
        if 0 <= old_idx < len(accessors):
            acc_map[old_idx] = len(new_accessors)
            new_accessors.append(accessors[old_idx])

    # Compact bufferViews and pack into single BIN buffer
    bv_map: dict[int, int] = {}
    new_buffer_views: list[dict[str, Any]] = []
    bin_chunks: list[bytes] = []
    cursor = 0

    for old_bv_idx in sorted(live_bvs):
        if old_bv_idx < 0 or old_bv_idx >= len(buffer_views):
            continue
        bv = copy.deepcopy(buffer_views[old_bv_idx])
        if old_bv_idx in extra_bv_payloads:
            raw_bytes = extra_bv_payloads[old_bv_idx]
        else:
            src_buf_idx = int(bv.get("buffer", 0))
            src_offset = int(bv.get("byteOffset", 0))
            src_len = int(bv["byteLength"])
            raw_bytes = buffers[src_buf_idx][src_offset : src_offset + src_len]

        pad_len = (-cursor) % 4
        if pad_len:
            bin_chunks.append(b"\x00" * pad_len)
            cursor += pad_len

        bv["buffer"] = 0
        bv["byteOffset"] = cursor
        bv["byteLength"] = len(raw_bytes)
        bv_map[old_bv_idx] = len(new_buffer_views)
        new_buffer_views.append(bv)
        bin_chunks.append(raw_bytes)
        cursor += len(raw_bytes)

    # Remap all accessor references
    for mesh in out_gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = acc_map[int(prim["indices"])]
            for attr_name, acc_idx in list(prim.get("attributes", {}).items()):
                prim["attributes"][attr_name] = acc_map[int(acc_idx)]
            for target in prim.get("targets", []):
                for attr_name, acc_idx in list(target.items()):
                    target[attr_name] = acc_map[int(acc_idx)]

    for skin in out_gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = acc_map[int(skin["inverseBindMatrices"])]

    for anim in out_gltf.get("animations", []):
        for sampler in anim.get("samplers", []):
            if "input" in sampler:
                sampler["input"] = acc_map[int(sampler["input"])]
            if "output" in sampler:
                sampler["output"] = acc_map[int(sampler["output"])]

    # Remap bufferView references
    for acc in new_accessors:
        if "bufferView" in acc:
            acc["bufferView"] = bv_map[int(acc["bufferView"])]
        sparse = acc.get("sparse")
        if sparse is not None:
            if "indices" in sparse and "bufferView" in sparse["indices"]:
                sparse["indices"]["bufferView"] = bv_map[int(sparse["indices"]["bufferView"])]
            if "values" in sparse and "bufferView" in sparse["values"]:
                sparse["values"]["bufferView"] = bv_map[int(sparse["values"]["bufferView"])]

    for image in out_gltf.get("images", []):
        if "bufferView" in image:
            image["bufferView"] = bv_map[int(image["bufferView"])]

    _remap_extension_refs(out_gltf, acc_map, bv_map, in_ext=False)

    if new_accessors or "accessors" in out_gltf:
        out_gltf["accessors"] = new_accessors
    if new_buffer_views or "bufferViews" in out_gltf:
        out_gltf["bufferViews"] = new_buffer_views

    new_bin_bytes = b"".join(bin_chunks)
    if new_bin_bytes or out_gltf.get("buffers"):
        out_gltf["buffers"] = [{"byteLength": len(new_bin_bytes)}]

    return out_gltf, new_bin_bytes


def _write_binary_stl(
    dest: Path,
    instances: Sequence[_PrimitiveInstance],
    per_inst_keep_masks: Sequence[np.ndarray],
    stl_up_axis: str = "z",
) -> None:
    """Write kept world-space triangles as a Binary STL file (optionally rotated +90 deg X to Z-up)."""
    if stl_up_axis not in ("z", "y"):
        raise ValueError(f"Unsupported stl_up_axis: {stl_up_axis!r} (expected 'z' or 'y').")

    tri_chunks: list[np.ndarray] = []
    for inst, mask in zip(instances, per_inst_keep_masks):
        if not mask.any():
            continue
        kept_faces = inst.faces_local[mask]
        tris = inst.pos_world[kept_faces]  # (K, 3, 3) float64
        if inst.neg_det:
            tris = tris[:, [0, 2, 1], :]
        tri_chunks.append(tris)

    if not tri_chunks:
        raise ValueError("Cannot export STL: no kept triangles remain after cleanup.")

    all_tris = np.concatenate(tri_chunks, axis=0)
    if stl_up_axis == "z":
        # Rotate +90 deg around +X: (x, y, z) -> (x, -z, y)
        rotated = np.empty_like(all_tris)
        rotated[:, :, 0] = all_tris[:, :, 0]
        rotated[:, :, 1] = -all_tris[:, :, 2]
        rotated[:, :, 2] = all_tris[:, :, 1]
        all_tris = rotated

    v0 = all_tris[:, 0, :]
    v1 = all_tris[:, 1, :]
    v2 = all_tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    unit_normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0.0)

    records = np.empty(all_tris.shape[0], dtype=STL_RECORD_DTYPE)
    records["normal"] = unit_normals.astype("<f4")
    records["v0"] = v0.astype("<f4")
    records["v1"] = v1.astype("<f4")
    records["v2"] = v2.astype("<f4")
    records["attr"] = 0

    header = b"Binary STL exported by cleanup.py".ljust(80, b"\x00")
    count_bytes = struct.pack("<I", all_tris.shape[0])
    _atomic_write_bytes(dest, header + count_bytes + records.tobytes())


@dataclass
class _ParsedSTL:
    """Parsed Binary or ASCII STL geometry and metadata."""

    is_binary: bool
    header: bytes
    records: np.ndarray | None
    solid_name: str
    normals: np.ndarray | None
    tris: np.ndarray


def _looks_like_ascii_stl(data: bytes) -> bool:
    """Return True if `data` appears to be an ASCII STL rather than a Binary STL."""
    stripped = data.lstrip()
    if stripped[:5].lower() != b"solid":
        return False

    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + tri_count * 50 == len(data):
            if b"\x00" in data:
                return False
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                return False
            return "endsolid" in text.lower()

    return True


def _parse_binary_stl(data: bytes) -> _ParsedSTL:
    """Parse a Binary STL buffer into `_ParsedSTL`."""
    if len(data) < 84:
        raise ValueError("File is too small to be a valid Binary STL container.")
    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected_len = 84 + tri_count * 50
    if len(data) != expected_len:
        raise ValueError(
            f"Invalid Binary STL length: expected {expected_len} bytes for {tri_count} triangles, got {len(data)}."
        )
    if tri_count == 0:
        raise ValueError("STL contains no valid triangle geometry.")

    records = np.frombuffer(data, dtype=STL_RECORD_DTYPE, count=tri_count, offset=84)
    tris = np.stack([records["v0"], records["v1"], records["v2"]], axis=1).astype(np.float64)
    return _ParsedSTL(
        is_binary=True,
        header=data[:80],
        records=records,
        solid_name="",
        normals=None,
        tris=tris,
    )


def _parse_ascii_stl(data: bytes) -> _ParsedSTL:
    """Parse an ASCII STL buffer (supporting multiple solid blocks) into `_ParsedSTL`."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Failed to decode ASCII STL as UTF-8: {exc}") from exc

    solid_name = ""
    has_solid_name = False
    in_solid = False
    in_facet = False
    in_loop = False
    current_normal: list[float] | None = None
    current_verts: list[list[float]] = []

    normals_list: list[list[float]] = []
    tris_list: list[list[list[float]]] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        kw = parts[0].lower()

        if not in_solid:
            if kw == "solid":
                in_solid = True
                if not has_solid_name:
                    solid_name = line[5:].strip()
                    has_solid_name = True
            else:
                raise ValueError(f"Malformed ASCII STL at line {line_no}: expected 'solid', got {parts[0]!r}.")
            continue

        if in_loop:
            if kw == "vertex":
                if len(parts) != 4:
                    raise ValueError(f"Malformed ASCII STL vertex at line {line_no}.")
                if len(current_verts) >= 3:
                    raise ValueError(f"Malformed ASCII STL at line {line_no}: more than 3 vertices in loop.")
                try:
                    current_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError as exc:
                    raise ValueError(f"Invalid float in ASCII STL vertex at line {line_no}: {exc}") from exc
            elif kw == "endloop" and len(parts) == 1:
                if len(current_verts) != 3:
                    raise ValueError(
                        f"Malformed ASCII STL at line {line_no}: expected 3 vertices before 'endloop', got {len(current_verts)}."
                    )
                in_loop = False
            else:
                raise ValueError(f"Malformed ASCII STL inside loop at line {line_no}: {raw_line!r}.")
            continue

        if in_facet:
            if kw == "outer" and len(parts) == 2 and parts[1].lower() == "loop":
                if current_verts:
                    raise ValueError(f"Malformed ASCII STL at line {line_no}: duplicate 'outer loop' in facet.")
                in_loop = True
            elif kw == "endfacet" and len(parts) == 1:
                if current_normal is None or len(current_verts) != 3:
                    raise ValueError(f"Malformed ASCII STL at line {line_no}: incomplete facet before 'endfacet'.")
                normals_list.append(current_normal)
                tris_list.append(current_verts)
                current_normal = None
                current_verts = []
                in_facet = False
            else:
                raise ValueError(f"Malformed ASCII STL inside facet at line {line_no}: {raw_line!r}.")
            continue

        if kw == "facet" and len(parts) == 5 and parts[1].lower() == "normal":
            try:
                current_normal = [float(parts[2]), float(parts[3]), float(parts[4])]
            except ValueError as exc:
                raise ValueError(f"Invalid float in ASCII STL facet normal at line {line_no}: {exc}") from exc
            current_verts = []
            in_facet = True
        elif kw == "endsolid":
            in_solid = False
        else:
            raise ValueError(f"Malformed ASCII STL inside solid at line {line_no}: {raw_line!r}.")

    if in_loop or in_facet or in_solid:
        raise ValueError("Malformed ASCII STL: unexpected end of file before closing block.")

    if not normals_list:
        raise ValueError("STL contains no valid triangle geometry.")

    return _ParsedSTL(
        is_binary=False,
        header=b"",
        records=None,
        solid_name=solid_name,
        normals=np.array(normals_list, dtype=np.float64),
        tris=np.array(tris_list, dtype=np.float64),
    )


def _parse_stl(data: bytes) -> _ParsedSTL:
    """Parse either an ASCII or Binary STL byte buffer."""
    if _looks_like_ascii_stl(data):
        return _parse_ascii_stl(data)
    return _parse_binary_stl(data)


def _build_stl_bytes(parsed: _ParsedSTL, keep_mask: np.ndarray) -> bytes:
    """Serialize kept facets of `_ParsedSTL` back to Binary or ASCII STL bytes."""
    if not keep_mask.any():
        raise ValueError("Cannot export STL: no kept triangles remain after cleanup.")

    if parsed.is_binary:
        assert parsed.records is not None
        kept = np.ascontiguousarray(parsed.records[keep_mask])
        count_bytes = struct.pack("<I", kept.shape[0])
        return parsed.header + count_bytes + kept.tobytes()

    assert parsed.normals is not None
    kept_normals = parsed.normals[keep_mask]
    kept_tris = parsed.tris[keep_mask]

    header_line = f"solid {parsed.solid_name}" if parsed.solid_name else "solid"
    footer_line = f"endsolid {parsed.solid_name}" if parsed.solid_name else "endsolid"
    lines: list[str] = [header_line]
    for n, tri in zip(kept_normals.tolist(), kept_tris.tolist()):
        lines.append(f"  facet normal {n[0]!r} {n[1]!r} {n[2]!r}")
        lines.append("    outer loop")
        lines.append(f"      vertex {tri[0][0]!r} {tri[0][1]!r} {tri[0][2]!r}")
        lines.append(f"      vertex {tri[1][0]!r} {tri[1][1]!r} {tri[1][2]!r}")
        lines.append(f"      vertex {tri[2][0]!r} {tri[2][1]!r} {tri[2][2]!r}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(footer_line)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _validate_cleanup_options(
    *,
    in_place: bool,
    output_path: str | Path | None,
    keep_components: int,
    min_ratio: float,
    metric: str,
    weld_tol: float,
    connectivity: str,
    stl_up_axis: str = "z",
) -> None:
    """Validate common cleanup options across GLB and STL cleaners."""
    if in_place and output_path is not None:
        raise ValueError("Cannot specify both output_path and in_place=True.")
    if keep_components < 0:
        raise ValueError(f"keep_components must be >= 0, got {keep_components}")
    if not (0.0 <= min_ratio <= 1.0):
        raise ValueError(f"min_ratio must be between 0.0 and 1.0 inclusive, got {min_ratio}")
    if keep_components == 0 and min_ratio == 0.0:
        raise ValueError("At least one of keep_components > 0 or min_ratio > 0.0 must be set.")
    if metric not in ("area", "faces", "bbox"):
        raise ValueError(f"metric must be 'area', 'faces', or 'bbox', got {metric!r}")
    if weld_tol < 0.0 or not math.isfinite(weld_tol):
        raise ValueError(f"weld_tol must be a finite non-negative number, got {weld_tol}")
    if connectivity not in ("vertex", "edge"):
        raise ValueError(f"connectivity must be 'vertex' or 'edge', got {connectivity!r}")
    if stl_up_axis not in ("z", "y"):
        raise ValueError(f"stl_up_axis must be 'z' or 'y', got {stl_up_axis!r}")


def _resolve_single_output_path(
    src: Path,
    output_path: str | Path | None,
    in_place: bool,
    suffix: str,
) -> Path:
    """Determine destination file path for single-file cleanup."""
    if in_place:
        return src
    if output_path is not None:
        dest = Path(output_path)
        if dest.exists() and dest.is_dir():
            raise IsADirectoryError(f"output_path is a directory, expected a file path: {dest}")
        return dest
    if not suffix:
        raise ValueError("suffix must be non-empty when output_path is omitted and in_place is False.")
    return src.with_name(f"{src.stem}{suffix}{src.suffix}")


def clean_glb_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    in_place: bool = False,
    suffix: str = "_clean",
    keep_components: int = 1,
    min_ratio: float = 0.0,
    metric: str = "area",
    weld_tol: float = 1e-5,
    connectivity: str = "vertex",
    merge_intersecting: bool = True,
    export_stl: bool = False,
    stl_up_axis: str = "z",
    dry_run: bool = False,
) -> CleanupStats:
    """
    Remove disconnected floating pieces from a single .glb file while preserving textures and materials.

    Args:
        input_path: Path to the input .glb file.
        output_path: Explicit destination .glb file path. Cannot be combined with `in_place=True`.
        in_place: Atomically overwrite `input_path`.
        suffix: Stem suffix used when `output_path` is None and `in_place` is False (default: "_clean").
        keep_components: Number of largest connected components to keep (0 relies solely on `min_ratio`).
        min_ratio: Fraction in [0.0, 1.0] of largest component's metric required to keep additional components.
        metric: Ranking metric for components: "area", "faces", or "bbox".
        weld_tol: Spatial welding tolerance as a fraction of scene bounding-box diagonal (>= 0.0).
        connectivity: Graph connectivity mode: "vertex" or "edge".
        merge_intersecting: Merge topologically separate shells whose surfaces touch or intersect in 3D.
        export_stl: Also write a binary .stl alongside the output .glb.
        stl_up_axis: Target vertical axis for exported .stl ("z" rotates glTF Y-up to Z-up, or "y").
        dry_run: Inspect and compute component stats without writing any output files.
    """
    _validate_cleanup_options(
        in_place=in_place,
        output_path=output_path,
        keep_components=keep_components,
        min_ratio=min_ratio,
        metric=metric,
        weld_tol=weld_tol,
        connectivity=connectivity,
        stl_up_axis=stl_up_axis,
    )

    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"GLB file not found: {src}")

    dest_glb = _resolve_single_output_path(src, output_path, in_place, suffix)
    dest_stl: Path | None = dest_glb.with_suffix(".stl") if export_stl else None

    raw_glb_bytes = src.read_bytes()
    gltf, bin_chunk, extra_chunks = _parse_glb(raw_glb_bytes)
    _check_supported_extensions(gltf)
    buffers = _load_buffers(gltf, bin_chunk)

    instances, non_triangle_prims = _extract_scene_primitives(gltf, buffers)
    if non_triangle_prims:
        warnings.warn(
            f"Preserving {len(non_triangle_prims)} non-triangle primitive(s) untouched in {src.name}.",
            UserWarning,
            stacklevel=2,
        )
    if not instances:
        raise ValueError(f"GLB contains no valid triangle geometry: {src}")

    (
        per_inst_keep_masks,
        component_infos,
        total_faces,
        kept_faces,
        total_area,
        kept_area,
        any_dropped,
    ) = _analyze_components(
        instances=instances,
        weld_tol=weld_tol,
        connectivity=connectivity,
        metric=metric,
        keep_components=keep_components,
        min_ratio=min_ratio,
        merge_intersecting=merge_intersecting,
    )

    kept_comp_count = sum(1 for c in component_infos if c.kept)
    removed_comp_count = len(component_infos) - kept_comp_count
    removed_faces = total_faces - kept_faces
    modified = any_dropped

    if not dry_run:
        assert dest_glb is not None
        if not modified:
            # Fast-path: already clean, write verbatim bytes (skip rewriting identical file on in-place)
            if not (in_place and dest_glb.resolve() == src.resolve()):
                _atomic_write_bytes(dest_glb, raw_glb_bytes)
        else:
            out_gltf, new_bin_bytes = _compact_gltf_geometry(
                gltf=gltf,
                buffers=buffers,
                instances=instances,
                per_inst_keep_masks=per_inst_keep_masks,
            )
            out_bytes = _build_glb(out_gltf, new_bin_bytes, extra_chunks)
            _atomic_write_bytes(dest_glb, out_bytes)

        if dest_stl is not None:
            _write_binary_stl(dest_stl, instances, per_inst_keep_masks, stl_up_axis=stl_up_axis)

    return CleanupStats(
        input_path=src,
        output_path=None if dry_run else dest_glb,
        stl_path=None if dry_run else dest_stl,
        total_components=len(component_infos),
        kept_components=kept_comp_count,
        removed_components=removed_comp_count,
        total_faces=total_faces,
        kept_faces=kept_faces,
        removed_faces=removed_faces,
        total_area=total_area,
        kept_area=kept_area,
        modified=modified,
        components=component_infos,
    )


def clean_stl_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    in_place: bool = False,
    suffix: str = "_clean",
    keep_components: int = 1,
    min_ratio: float = 0.0,
    metric: str = "area",
    weld_tol: float = 1e-5,
    connectivity: str = "vertex",
    merge_intersecting: bool = True,
    dry_run: bool = False,
) -> CleanupStats:
    """
    Remove disconnected floating pieces from a single .stl file (Binary or ASCII).

    Preserves the input STL format (Binary stays Binary with original header/attr bytes;
    ASCII stays ASCII with original solid name) and keeps original coordinate axes untouched.
    """
    _validate_cleanup_options(
        in_place=in_place,
        output_path=output_path,
        keep_components=keep_components,
        min_ratio=min_ratio,
        metric=metric,
        weld_tol=weld_tol,
        connectivity=connectivity,
    )

    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"STL file not found: {src}")

    dest_stl = _resolve_single_output_path(src, output_path, in_place, suffix)

    raw_stl_bytes = src.read_bytes()
    parsed = _parse_stl(raw_stl_bytes)
    tri_count = parsed.tris.shape[0]

    instance = _PrimitiveInstance(
        node_idx=0,
        mesh_idx=0,
        prim_idx=0,
        orig_prim_count=1,
        pos_world=parsed.tris.reshape((-1, 3)),
        faces_local=np.arange(tri_count * 3, dtype=np.int64).reshape((-1, 3)),
        neg_det=False,
        mode=PRIMITIVE_MODE_TRIANGLES,
    )

    (
        per_inst_keep_masks,
        component_infos,
        total_faces,
        kept_faces,
        total_area,
        kept_area,
        any_dropped,
    ) = _analyze_components(
        instances=[instance],
        weld_tol=weld_tol,
        connectivity=connectivity,
        metric=metric,
        keep_components=keep_components,
        min_ratio=min_ratio,
        merge_intersecting=merge_intersecting,
    )

    kept_comp_count = sum(1 for c in component_infos if c.kept)
    removed_comp_count = len(component_infos) - kept_comp_count
    removed_faces = total_faces - kept_faces
    modified = any_dropped

    if not dry_run:
        if not modified:
            if not (in_place and dest_stl.resolve() == src.resolve()):
                _atomic_write_bytes(dest_stl, raw_stl_bytes)
        else:
            out_bytes = _build_stl_bytes(parsed, per_inst_keep_masks[0])
            _atomic_write_bytes(dest_stl, out_bytes)

    return CleanupStats(
        input_path=src,
        output_path=None if dry_run else dest_stl,
        stl_path=None,
        total_components=len(component_infos),
        kept_components=kept_comp_count,
        removed_components=removed_comp_count,
        total_faces=total_faces,
        kept_faces=kept_faces,
        removed_faces=removed_faces,
        total_area=total_area,
        kept_area=kept_area,
        modified=modified,
        components=component_infos,
    )


def clean_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    in_place: bool = False,
    suffix: str = "_clean",
    keep_components: int = 1,
    min_ratio: float = 0.0,
    metric: str = "area",
    weld_tol: float = 1e-5,
    connectivity: str = "vertex",
    merge_intersecting: bool = True,
    export_stl: bool = False,
    stl_up_axis: str = "z",
    dry_run: bool = False,
) -> CleanupStats:
    """Clean a single .glb or .stl file, dispatching by file extension."""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Model file not found: {src}")

    ext = src.suffix.lower()
    if ext == ".glb":
        return clean_glb_file(
            input_path=src,
            output_path=output_path,
            in_place=in_place,
            suffix=suffix,
            keep_components=keep_components,
            min_ratio=min_ratio,
            metric=metric,
            weld_tol=weld_tol,
            connectivity=connectivity,
            merge_intersecting=merge_intersecting,
            export_stl=export_stl,
            stl_up_axis=stl_up_axis,
            dry_run=dry_run,
        )
    if ext == ".stl":
        return clean_stl_file(
            input_path=src,
            output_path=output_path,
            in_place=in_place,
            suffix=suffix,
            keep_components=keep_components,
            min_ratio=min_ratio,
            metric=metric,
            weld_tol=weld_tol,
            connectivity=connectivity,
            merge_intersecting=merge_intersecting,
            dry_run=dry_run,
        )
    raise ValueError(f"Unsupported file format: {src.suffix!r} (expected .glb or .stl)")


def discover_models_recursive(
    root_dir: Path,
    exclude_suffix: str | None = None,
    exclude_dir: Path | None = None,
    extensions: Sequence[str] | frozenset[str] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    """Recursively find all matching model files (case-insensitive) in deterministic sorted order."""
    ext_set = {e.lower() for e in extensions}
    model_files: list[Path] = []
    resolved_exclude_dir = exclude_dir.resolve() if exclude_dir is not None else None
    suffix_cf = exclude_suffix.casefold() if exclude_suffix else None

    def _on_walk_error(err: OSError) -> None:
        warnings.warn(f"Skipping unreadable directory during scan: {err}", UserWarning, stacklevel=2)

    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, onerror=_on_walk_error, followlinks=False):
        current_dir = Path(dirpath)
        pruned_dirs: list[str] = []
        for d in sorted(dirnames, key=str.casefold):
            if d.startswith("."):
                continue
            if resolved_exclude_dir is not None and (current_dir / d).resolve() == resolved_exclude_dir:
                continue
            pruned_dirs.append(d)
        dirnames[:] = pruned_dirs

        for name in sorted(filenames, key=str.casefold):
            if name.startswith("."):
                continue
            candidate = current_dir / name
            if candidate.suffix.lower() not in ext_set or not candidate.is_file():
                continue
            if suffix_cf and candidate.stem.casefold().endswith(suffix_cf):
                continue
            model_files.append(candidate)

    return model_files


def discover_glbs_recursive(
    root_dir: Path,
    exclude_suffix: str | None = None,
    exclude_dir: Path | None = None,
) -> list[Path]:
    """Recursively find all .glb files (case-insensitive) in deterministic sorted order."""
    return discover_models_recursive(
        root_dir,
        exclude_suffix=exclude_suffix,
        exclude_dir=exclude_dir,
        extensions=(".glb",),
    )


def clean_directory(
    root_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    in_place: bool = False,
    suffix: str = "_clean",
    skip_existing: bool = False,
    fail_fast: bool = False,
    keep_components: int = 1,
    min_ratio: float = 0.0,
    metric: str = "area",
    weld_tol: float = 1e-5,
    connectivity: str = "vertex",
    merge_intersecting: bool = True,
    export_stl: bool = False,
    stl_up_axis: str = "z",
    dry_run: bool = False,
    extensions: Sequence[str] | frozenset[str] = SUPPORTED_EXTENSIONS,
) -> BatchCleanupResult:
    """
    Recursively scan `root_dir` for .glb and/or .stl files and clean floating pieces from each.

    If `output_dir` is None and `in_place` is False, writes `<stem><suffix><ext>` alongside each source file
    (automatically skipping files already ending in `<suffix><ext>`).
    If `output_dir` is provided, mirrors the relative directory structure under `output_dir`.
    """
    if in_place and output_dir is not None:
        raise ValueError("Cannot specify both output_dir and in_place=True.")

    root = Path(root_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got file: {root}")

    resolved_out_dir: Path | None = None
    if output_dir is not None:
        resolved_out_dir = Path(output_dir).resolve()
        if resolved_out_dir.exists() and not resolved_out_dir.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {resolved_out_dir}")
        if resolved_out_dir == root:
            raise ValueError(
                "output_dir cannot be identical to root_dir; omit -o to write *_clean files or use --in-place."
            )

    ext_set = {e.lower() for e in extensions}
    exclude_suffix = suffix if (not in_place and resolved_out_dir is None) else None
    model_files = discover_models_recursive(
        root,
        exclude_suffix=exclude_suffix,
        exclude_dir=resolved_out_dir,
        extensions=ext_set,
    )
    result = BatchCleanupResult()
    total = len(model_files)

    if total == 0:
        ext_label = "/".join(sorted(ext_set))
        print(f"No {ext_label} files found under {root}")
        return result

    for idx, src_file in enumerate(model_files, start=1):
        rel_path = src_file.relative_to(root)
        if in_place:
            dst_file = src_file
        elif resolved_out_dir is not None:
            dst_file = resolved_out_dir / rel_path
        else:
            dst_file = src_file.with_name(f"{src_file.stem}{suffix}{src_file.suffix}")

        dst_stl = dst_file.with_suffix(".stl") if (export_stl and src_file.suffix.lower() == ".glb") else None

        if skip_existing and not in_place and not dry_run:
            out_exists = dst_file.exists()
            stl_ready = (dst_stl is None) or dst_stl.exists()
            if out_exists and stl_ready:
                print(f"[{idx}/{total}] Skipping existing: {dst_file}")
                result.skipped.append(dst_file)
                continue

        try:
            stats = clean_file(
                input_path=src_file,
                output_path=None if in_place else dst_file,
                in_place=in_place,
                suffix=suffix,
                keep_components=keep_components,
                min_ratio=min_ratio,
                metric=metric,
                weld_tol=weld_tol,
                connectivity=connectivity,
                merge_intersecting=merge_intersecting,
                export_stl=export_stl,
                stl_up_axis=stl_up_axis,
                dry_run=dry_run,
            )
            result.succeeded.append(stats)
            action = "Would clean" if dry_run else ("Cleaned" if stats.modified else "Already clean")
            extra_stl = f" (+ {stats.stl_path.name})" if stats.stl_path is not None else ""
            print(
                f"[{idx}/{total}] {action} {rel_path}: "
                f"components {stats.kept_components}/{stats.total_components} kept, "
                f"faces {stats.kept_faces}/{stats.total_faces} kept "
                f"({stats.removed_faces} removed){extra_stl}"
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[{idx}/{total}] ERROR on {rel_path}: {err_msg}", file=sys.stderr)
            result.failed.append((src_file, err_msg))
            if fail_fast:
                break

    return result


def clean_glbs_from_directory(
    root_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    in_place: bool = False,
    suffix: str = "_clean",
    skip_existing: bool = False,
    fail_fast: bool = False,
    keep_components: int = 1,
    min_ratio: float = 0.0,
    metric: str = "area",
    weld_tol: float = 1e-5,
    connectivity: str = "vertex",
    merge_intersecting: bool = True,
    export_stl: bool = False,
    stl_up_axis: str = "z",
    dry_run: bool = False,
) -> BatchCleanupResult:
    """Recursively scan `root_dir` for .glb files and clean floating pieces from each."""
    return clean_directory(
        root_dir=root_dir,
        output_dir=output_dir,
        in_place=in_place,
        suffix=suffix,
        skip_existing=skip_existing,
        fail_fast=fail_fast,
        keep_components=keep_components,
        min_ratio=min_ratio,
        metric=metric,
        weld_tol=weld_tol,
        connectivity=connectivity,
        merge_intersecting=merge_intersecting,
        export_stl=export_stl,
        stl_up_axis=stl_up_axis,
        dry_run=dry_run,
        extensions=(".glb",),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove disconnected floating pieces and artifacts from a single .glb or .stl file, "
            "or recursively from all .glb and .stl files inside a directory."
        )
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to a single .glb/.stl file OR a root directory to scan recursively",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path: file path in single-file mode (default: <stem>_clean<ext>), or mirrored root "
            "output directory in directory mode (default: save <stem>_clean<ext> alongside each file)."
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Atomically overwrite source file(s) in-place (cannot be combined with -o/--output)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_clean",
        help="Filename stem suffix when writing alongside source without -o or --in-place (default: _clean)",
    )
    parser.add_argument(
        "--keep-components",
        type=int,
        default=1,
        help="Number of largest connected components to keep (default: 1; set 0 to use --min-ratio alone)",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.0,
        help="Fraction [0.0, 1.0] of largest component's metric to also keep smaller parts (default: 0.0)",
    )
    parser.add_argument(
        "--metric",
        choices=["area", "faces", "bbox"],
        default="area",
        help="Component size ranking metric (default: area)",
    )
    parser.add_argument(
        "--weld-tol",
        type=float,
        default=1e-5,
        help="Spatial welding tolerance as a fraction of scene bbox diagonal (default: 1e-5; 0 for exact match)",
    )
    parser.add_argument(
        "--connectivity",
        choices=["vertex", "edge"],
        default="vertex",
        help="Component connectivity: 'vertex' (shared 3D point) or 'edge' (shared 3D edge)",
    )
    parser.add_argument(
        "--no-merge-intersecting",
        action="store_true",
        help="Disable merging topologically separate shells whose surfaces touch or intersect in 3D space",
    )
    parser.add_argument(
        "--export-stl",
        action="store_true",
        help="Also export cleaned geometry as a binary .stl alongside each output .glb (ignored for .stl inputs)",
    )
    parser.add_argument(
        "--stl-up-axis",
        choices=["z", "y"],
        default="z",
        help="Target vertical axis for --export-stl on .glb inputs: 'z' (rotates glTF Y-up to Z-up) or 'y' (default: z)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report component statistics without writing any files",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Directory mode: skip files whose destination file (and .stl if --export-stl on .glb) already exists",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Directory mode: abort immediately if any file fails to process",
    )
    args = parser.parse_args(argv)
    if args.in_place and args.output is not None:
        parser.error("--in-place cannot be combined with -o/--output.")
    return args


def _print_single_report(stats: CleanupStats, dry_run: bool) -> None:
    prefix = "[DRY RUN] " if dry_run else ""
    dest_note = f" -> {stats.output_path}" if stats.output_path is not None else ""
    print(
        f"{prefix}{stats.input_path.name}{dest_note}: "
        f"{stats.kept_components}/{stats.total_components} component(s) kept, "
        f"{stats.kept_faces}/{stats.total_faces} faces kept ({stats.removed_faces} removed)"
    )
    if stats.stl_path is not None:
        print(f"Exported STL: {stats.stl_path}")


if __name__ == "__main__":
    cli_args = parse_args()

    if cli_args.target.is_dir():
        batch = clean_directory(
            root_dir=cli_args.target,
            output_dir=cli_args.output,
            in_place=cli_args.in_place,
            suffix=cli_args.suffix,
            skip_existing=cli_args.skip_existing,
            fail_fast=cli_args.fail_fast,
            keep_components=cli_args.keep_components,
            min_ratio=cli_args.min_ratio,
            metric=cli_args.metric,
            weld_tol=cli_args.weld_tol,
            connectivity=cli_args.connectivity,
            merge_intersecting=not cli_args.no_merge_intersecting,
            export_stl=cli_args.export_stl,
            stl_up_axis=cli_args.stl_up_axis,
            dry_run=cli_args.dry_run,
        )
        print(
            f"Done: {len(batch.succeeded)} processed, {len(batch.skipped)} skipped, {len(batch.failed)} failed."
        )
        if batch.failed:
            sys.exit(1)
    else:
        single_stats = clean_file(
            input_path=cli_args.target,
            output_path=cli_args.output,
            in_place=cli_args.in_place,
            suffix=cli_args.suffix,
            keep_components=cli_args.keep_components,
            min_ratio=cli_args.min_ratio,
            metric=cli_args.metric,
            weld_tol=cli_args.weld_tol,
            connectivity=cli_args.connectivity,
            merge_intersecting=not cli_args.no_merge_intersecting,
            export_stl=cli_args.export_stl,
            stl_up_axis=cli_args.stl_up_axis,
            dry_run=cli_args.dry_run,
        )
        _print_single_report(single_stats, dry_run=cli_args.dry_run)
