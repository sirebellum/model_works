"""Watertight commit (OpenVDB Voxel Remesh), manifold audit, and STL/3MF export."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np

from .async_jobs import JobCancelled, yield_to_main_thread
from .diagnostics import FinalizeExportReport, get_diagnostics_manager
from .units import get_object_local_to_mm, get_scene_scale_length

try:
    import bmesh
    import bpy
except ImportError:
    bmesh = None  # type: ignore[assignment]
    bpy = None  # type: ignore[assignment]


@dataclass
class ManifoldReport:
    """Mesh watertightness and print-readiness audit summary."""

    is_watertight: bool
    non_manifold_edges: int
    boundary_edges: int
    loose_verts: int
    loose_edges: int
    zero_area_faces: int
    volume_mm3: float
    inverted_normals: bool
    vert_count: int
    face_count: int
    loose_islands: int = 0


def write_3mf_file(
    filepath: str,
    verts_mm: np.ndarray,
    tris: np.ndarray,
    model_name: str = "PrintGuardModel",
) -> None:
    """Write a valid 3MF Core Specification 1.2.3 archive with millimeter units."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    rel_ct = "application/vnd.openxmlformats-package.relationships+xml"
    model_ct = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        f'  <Default Extension="rels" ContentType="{rel_ct}" />\n'
        f'  <Default Extension="model" ContentType="{model_ct}" />\n'
        "</Types>\n"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />\n'
        "</Relationships>\n"
    )

    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    safe_name = quoteattr(str(model_name))
    verts_arr = np.asarray(verts_mm, dtype=np.float64)
    tris_arr = np.asarray(tris, dtype=np.int64)
    vert_lines = (
        f'<vertex x="{float(vx):.6f}" y="{float(vy):.6f}" z="{float(vz):.6f}"/>'
        for vx, vy, vz in verts_arr
    )
    tri_lines = (
        f'<triangle v1="{int(i0)}" v2="{int(i1)}" v3="{int(i2)}"/>' for i0, i1, i2 in tris_arr
    )
    model_xml_str = "".join(
        [
            '<?xml version="1.0" encoding="utf-8"?>\n',
            f'<model xmlns="{ns}" unit="millimeter" xml:lang="en-US">',
            "<resources>",
            f'<object id="1" type="model" name={safe_name}>',
            "<mesh>",
            "<vertices>",
            *vert_lines,
            "</vertices>",
            "<triangles>",
            *tri_lines,
            "</triangles>",
            "</mesh>",
            "</object>",
            "</resources>",
            '<build><item objectid="1"/></build>',
            "</model>",
        ]
    )
    model_xml = model_xml_str.encode("utf-8")

    with zipfile.ZipFile(filepath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)


def write_binary_stl_file(
    filepath: str,
    verts_mm: np.ndarray,
    tris: np.ndarray,
    header_text: str = "Exported by PrintGuard",
) -> None:
    """Write a binary STL file directly from millimeter NumPy arrays (thread-safe)."""
    out_path = os.path.abspath(filepath)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    header = header_text.encode("ascii", errors="replace")[:80].ljust(80, b"\0")
    verts_arr = np.asarray(verts_mm, dtype=np.float32)
    tris_arr = np.asarray(tris, dtype=np.int32)
    n_tris = int(tris_arr.shape[0])

    with open(out_path, "wb") as fh:
        fh.write(header)
        np.uint32(n_tris).tofile(fh)
        if n_tris > 0 and verts_arr.shape[0] > 0:
            v0 = verts_arr[tris_arr[:, 0]]
            v1 = verts_arr[tris_arr[:, 1]]
            v2 = verts_arr[tris_arr[:, 2]]
            cross = np.cross(
                v1.astype(np.float64) - v0.astype(np.float64),
                v2.astype(np.float64) - v0.astype(np.float64),
            )
            norms = np.linalg.norm(cross, axis=1, keepdims=True)
            safe = norms[:, 0] > 1e-12
            tri_n = np.zeros((n_tris, 3), dtype=np.float32)
            if np.any(safe):
                tri_n[safe] = (cross[safe] / norms[safe]).astype(np.float32)

            stl_dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ]
            )
            records = np.empty(n_tris, dtype=stl_dtype)
            records["normal"] = tri_n
            records["v0"] = v0
            records["v1"] = v1
            records["v2"] = v2
            records["attr"] = 0
            records.tofile(fh)


@dataclass
class ManifoldSnapshot:
    """Main-thread evaluated mesh snapshot for background manifold auditing."""

    obj_name: str
    obj_key: int
    verts: np.ndarray
    tris: np.ndarray
    edges: np.ndarray
    face_count: int
    local_to_mm: float
    voxel_size_mm: float
    volume_scale_mm3: float | None = None


def capture_manifold_snapshot(obj, scene) -> ManifoldSnapshot:
    """Extract evaluated mesh arrays on the main thread for ``audit_manifold_from_arrays``."""
    if bpy is None:
        raise RuntimeError("capture_manifold_snapshot requires Blender bpy")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh_eval = eval_obj.to_mesh()
    try:
        n_verts = len(mesh_eval.vertices)
        verts = np.empty(n_verts * 3, dtype=np.float32)
        if n_verts > 0:
            mesh_eval.vertices.foreach_get("co", verts)
        verts_3d = verts.reshape((n_verts, 3))

        n_edges = len(mesh_eval.edges)
        edges = np.empty(n_edges * 2, dtype=np.int32)
        if n_edges > 0:
            mesh_eval.edges.foreach_get("vertices", edges)
        edges_2d = edges.reshape((n_edges, 2))

        mesh_eval.calc_loop_triangles()
        n_tris = len(mesh_eval.loop_triangles)
        tris = np.empty(n_tris * 3, dtype=np.int32)
        if n_tris > 0:
            mesh_eval.loop_triangles.foreach_get("vertices", tris)
        tris_2d = tris.reshape((n_tris, 3))

        face_count = len(mesh_eval.polygons)
    finally:
        eval_obj.to_mesh_clear()

    local_to_mm, _ = get_object_local_to_mm(obj, scene)
    scene_scale = get_scene_scale_length(scene)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    vol_scale_mm3 = abs(float(np.linalg.det(mw[:3, :3]))) * ((scene_scale * 1000.0) ** 3)
    pg_scene = getattr(scene, "printguard", None)
    voxel_mm = float(getattr(pg_scene, "voxel_size_mm", 0.025)) if pg_scene is not None else 0.025
    return ManifoldSnapshot(
        obj_name=str(obj.name),
        obj_key=obj.data.as_pointer(),
        verts=verts_3d,
        tris=tris_2d,
        edges=edges_2d,
        face_count=int(face_count),
        local_to_mm=float(local_to_mm),
        voxel_size_mm=voxel_mm,
        volume_scale_mm3=float(vol_scale_mm3),
    )


def audit_manifold_from_arrays(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: np.ndarray | None,
    local_to_mm: float = 1.0,
    *,
    face_count: int | None = None,
    volume_scale_mm3: float | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ManifoldReport:
    """Pure-NumPy watertightness and manifold audit safe to run on a background thread."""

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Manifold audit cancelled")

    verts_arr = np.asarray(verts, dtype=np.float64)
    tris_arr = np.asarray(tris, dtype=np.int32)
    n_verts = int(verts_arr.shape[0])
    n_tris = int(tris_arr.shape[0])
    eff_face_count = int(face_count) if face_count is not None else n_tris

    if n_verts == 0:
        return ManifoldReport(
            is_watertight=False,
            non_manifold_edges=0,
            boundary_edges=0,
            loose_verts=0,
            loose_edges=0,
            zero_area_faces=0,
            volume_mm3=0.0,
            inverted_normals=False,
            vert_count=0,
            face_count=0,
            loose_islands=0,
        )

    _check_cancel()
    _report(0.15, "Checking triangle areas and signed volume...")
    if n_tris > 0:
        v0 = verts_arr[tris_arr[:, 0]]
        v1 = verts_arr[tris_arr[:, 1]]
        v2 = verts_arr[tris_arr[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        zero_area_faces = int(np.sum(areas <= 1e-12))
        raw_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    else:
        zero_area_faces = 0
        raw_vol = 0.0

    eff_vol_scale = (
        float(volume_scale_mm3) if volume_scale_mm3 is not None else (float(local_to_mm) ** 3)
    )
    vol_mm3 = raw_vol * eff_vol_scale
    inverted = raw_vol < 0.0

    _check_cancel()
    _report(0.45, "Checking manifold and boundary edges...")
    boundary_edges = 0
    non_manifold_edges = 0
    loose_edges = 0

    if n_tris > 0:
        e_dir_u = np.concatenate([tris_arr[:, 0], tris_arr[:, 1], tris_arr[:, 2]])
        e_dir_v = np.concatenate([tris_arr[:, 1], tris_arr[:, 2], tris_arr[:, 0]])
        valid_he = e_dir_u != e_dir_v
        e_dir_u = e_dir_u[valid_he]
        e_dir_v = e_dir_v[valid_he]

        if e_dir_u.size > 0:
            u = np.minimum(e_dir_u, e_dir_v).astype(np.int64)
            v = np.maximum(e_dir_u, e_dir_v).astype(np.int64)
            is_forward = (e_dir_u < e_dir_v).astype(np.int32)
            keys = u * np.int64(n_verts) + v

            order = np.argsort(keys, kind="mergesort")
            keys_s = keys[order]
            fwd_s = is_forward[order]

            first_mask = np.empty(len(keys_s), dtype=bool)
            first_mask[0] = True
            first_mask[1:] = keys_s[1:] != keys_s[:-1]
            group_ids = np.cumsum(first_mask) - 1
            n_tri_edges = int(group_ids[-1]) + 1

            counts = np.bincount(group_ids, minlength=n_tri_edges)
            fwd_counts = np.bincount(group_ids, weights=fwd_s, minlength=n_tri_edges)

            boundary_edges = int(np.sum(counts == 1))
            # Edge is non-manifold if >2 incident faces or 2 faces have identical half-edge
            non_manifold_edges = int(np.sum((counts > 2) | ((counts == 2) & (fwd_counts != 1))))
            tri_edge_keys = keys_s[first_mask]
        else:
            tri_edge_keys = np.zeros((0,), dtype=np.int64)
    else:
        tri_edge_keys = np.zeros((0,), dtype=np.int64)

    edges_arr = (
        np.asarray(edges, dtype=np.int32)
        if edges is not None and len(edges) > 0
        else np.zeros((0, 2), dtype=np.int32)
    )
    if edges_arr.shape[0] > 0:
        eu = np.minimum(edges_arr[:, 0], edges_arr[:, 1]).astype(np.int64)
        ev = np.maximum(edges_arr[:, 0], edges_arr[:, 1]).astype(np.int64)
        valid_me = eu != ev
        eu = eu[valid_me]
        ev = ev[valid_me]
        mesh_edge_keys = eu * np.int64(n_verts) + ev
        if tri_edge_keys.size > 0:
            in_tri = np.isin(mesh_edge_keys, tri_edge_keys)
            loose_edges = int(np.sum(~in_tri))
        else:
            loose_edges = int(mesh_edge_keys.size)
    else:
        eu = np.zeros((0,), dtype=np.int64)
        ev = np.zeros((0,), dtype=np.int64)

    _check_cancel()
    _report(0.70, "Counting connected components...")
    # Combine triangle edges + mesh edges for vertex connectivity & loose-vertex count
    if tri_edge_keys.size > 0 and eu.size > 0:
        tri_u = tri_edge_keys // np.int64(n_verts)
        tri_v = tri_edge_keys % np.int64(n_verts)
        all_u = np.concatenate([tri_u, eu]).astype(np.int32)
        all_v = np.concatenate([tri_v, ev]).astype(np.int32)
    elif tri_edge_keys.size > 0:
        all_u = (tri_edge_keys // np.int64(n_verts)).astype(np.int32)
        all_v = (tri_edge_keys % np.int64(n_verts)).astype(np.int32)
    else:
        all_u = eu.astype(np.int32)
        all_v = ev.astype(np.int32)

    dir_src = np.concatenate([all_u, all_v])
    dir_dst = np.concatenate([all_v, all_u])
    deg = np.bincount(dir_src, minlength=n_verts)
    loose_verts = int(np.sum(deg == 0))

    order_adj = np.argsort(dir_src, kind="mergesort")
    adj_list = dir_dst[order_adj].tolist()
    indptr = np.zeros(n_verts + 1, dtype=np.int32)
    np.cumsum(deg, out=indptr[1:])
    indptr_list = indptr.tolist()

    visited = [False] * n_verts
    components = 0
    bfs_pops = 0
    last_yield = time.perf_counter()
    for start in range(n_verts):
        if visited[start]:
            continue
        if (start & 16383) == 0:
            _check_cancel()
            last_yield = yield_to_main_thread(last_yield)
        components += 1
        visited[start] = True
        q: deque[int] = deque([start])
        while q:
            bfs_pops += 1
            if (bfs_pops & 8191) == 0:
                _check_cancel()
                last_yield = yield_to_main_thread(last_yield)
            u_node = q.popleft()
            for nb_i in adj_list[indptr_list[u_node] : indptr_list[u_node + 1]]:
                if not visited[nb_i]:
                    visited[nb_i] = True
                    q.append(nb_i)
    loose_islands = max(0, components - 1)

    is_watertight = (
        n_verts > 0
        and eff_face_count > 0
        and non_manifold_edges == 0
        and boundary_edges == 0
        and loose_verts == 0
        and loose_edges == 0
        and abs(vol_mm3) > 1e-6
    )

    _report(1.0, "Manifold audit complete")
    return ManifoldReport(
        is_watertight=is_watertight,
        non_manifold_edges=non_manifold_edges,
        boundary_edges=boundary_edges,
        loose_verts=loose_verts,
        loose_edges=loose_edges,
        zero_area_faces=zero_area_faces,
        volume_mm3=abs(vol_mm3),
        inverted_normals=inverted,
        vert_count=n_verts,
        face_count=eff_face_count,
        loose_islands=loose_islands,
    )


def audit_manifold(obj, scene) -> ManifoldReport:
    """Inspect a Blender mesh object for non-manifold edges, open boundaries, and volume."""
    if bpy is None or bmesh is None:
        raise RuntimeError("audit_manifold requires Blender bpy/bmesh")
    snap = capture_manifold_snapshot(obj, scene)
    return audit_manifold_from_arrays(
        snap.verts,
        snap.tris,
        snap.edges,
        local_to_mm=snap.local_to_mm,
        face_count=snap.face_count,
        volume_scale_mm3=snap.volume_scale_mm3,
    )


def _bake_printguard_shape_keys(obj) -> None:
    """Bake active PrintGuard shape key directly into mesh vertices and remove shape keys."""
    mesh = obj.data
    sk = mesh.shape_keys
    if sk is None:
        return

    n_verts = len(mesh.vertices)
    if n_verts > 0:
        pg_sk = sk.key_blocks.get("PrintGuard")
        ref_sk = sk.key_blocks.get("Basis") or sk.reference_key
        if pg_sk is not None:
            factor = 0.0 if pg_sk.mute else float(np.clip(pg_sk.value, 0.0, 1.0))
            if factor <= 1e-6 and ref_sk is not None:
                coords = np.empty(n_verts * 3, dtype=np.float32)
                ref_sk.data.foreach_get("co", coords)
                mesh.vertices.foreach_set("co", coords)
            elif factor < 1.0 - 1e-6 and ref_sk is not None:
                base_co = np.empty(n_verts * 3, dtype=np.float32)
                pg_co = np.empty(n_verts * 3, dtype=np.float32)
                ref_sk.data.foreach_get("co", base_co)
                pg_sk.data.foreach_get("co", pg_co)
                blended = base_co + np.float32(factor) * (pg_co - base_co)
                mesh.vertices.foreach_set("co", blended)
            else:
                coords = np.empty(n_verts * 3, dtype=np.float32)
                pg_sk.data.foreach_get("co", coords)
                mesh.vertices.foreach_set("co", coords)
        elif ref_sk is not None:
            coords = np.empty(n_verts * 3, dtype=np.float32)
            ref_sk.data.foreach_get("co", coords)
            mesh.vertices.foreach_set("co", coords)

    for kb in list(sk.key_blocks)[::-1]:
        obj.shape_key_remove(kb)
    mesh.update()


def _extract_mesh_topology_arrays(
    mesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return ``(verts, tris, edges, face_count)`` directly from a Blender Mesh datablock."""
    n_verts = len(mesh.vertices)
    verts = np.empty(n_verts * 3, dtype=np.float32)
    if n_verts > 0:
        mesh.vertices.foreach_get("co", verts)
    verts_3d = verts.reshape((n_verts, 3))

    n_edges = len(mesh.edges)
    edges = np.empty(n_edges * 2, dtype=np.int32)
    if n_edges > 0:
        mesh.edges.foreach_get("vertices", edges)
    edges_2d = edges.reshape((n_edges, 2))

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    tris = np.empty(n_tris * 3, dtype=np.int32)
    if n_tris > 0:
        mesh.loop_triangles.foreach_get("vertices", tris)
    tris_2d = tris.reshape((n_tris, 3))

    return verts_3d, tris_2d, edges_2d, int(len(mesh.polygons))


def _compute_mesh_signed_volume_raw(verts: np.ndarray, tris: np.ndarray) -> float:
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return 0.0
    v64 = verts.astype(np.float64, copy=False)
    v0 = v64[tris[:, 0]]
    v1 = v64[tris[:, 1]]
    v2 = v64[tris[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _compute_mesh_pre_metrics(
    mesh, local_to_mm: float, volume_scale_mm3: float | None = None
) -> tuple[int, int, float]:
    """Compute ``(vert_count, face_count, abs_volume_mm3)`` via fast vectorized NumPy."""
    n_verts = len(mesh.vertices)
    face_count = len(mesh.polygons)
    if n_verts == 0 or face_count == 0:
        return int(n_verts), int(face_count), 0.0

    verts = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    verts_3d = verts.reshape((n_verts, 3))

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    if n_tris == 0:
        return int(n_verts), int(face_count), 0.0
    tris = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris_2d = tris.reshape((n_tris, 3))

    raw_vol = _compute_mesh_signed_volume_raw(verts_3d, tris_2d)
    eff_vol_scale = (
        float(volume_scale_mm3) if volume_scale_mm3 is not None else (float(local_to_mm) ** 3)
    )
    return int(n_verts), int(face_count), abs(raw_vol) * eff_vol_scale


@dataclass
class FinalizeSnapshot:
    """Main-thread snapshot prepared for background Commit & Repair execution."""

    obj_name: str
    obj_key: int
    scene_name: str
    temp_dir: str
    in_blend: str
    out_blend: str
    out_arrays_npz: str
    params_json: str
    out_meta_json: str
    blender_bin: str
    worker_script: str
    keep_backup: bool
    voxel_remesh: bool
    voxel_size_mm: float
    adaptivity: float
    decimate_ratio: float
    local_to_mm: float
    scene_scale: float
    matrix_world: np.ndarray
    pre_vert_count: int
    pre_face_count: int
    pre_vol_mm3: float
    verts: np.ndarray | None = None
    tris: np.ndarray | None = None
    edges: np.ndarray | None = None
    export_filepath: str | None = None
    export_format: str = "STL"
    target_hint_name: str = ""
    volume_scale_mm3: float | None = None
    extra_cleanup_paths: list[str] = field(default_factory=list)


@dataclass
class FinalizeResult:
    """Worker output returned from ``run_finalize_worker``."""

    out_blend: str | None
    verts: np.ndarray | None
    tris: np.ndarray | None
    flipped_winding: bool
    report: ManifoldReport
    finalize_report: FinalizeExportReport
    remesh_time_ms: float
    export_path: str | None = None


def cleanup_finalize_snapshot(snapshot: FinalizeSnapshot | None) -> None:
    """Safely remove temporary finalize transfer files and directory."""
    if snapshot is None:
        return
    if snapshot.temp_dir:
        shutil.rmtree(snapshot.temp_dir, ignore_errors=True)
    for extra in snapshot.extra_cleanup_paths:
        shutil.rmtree(extra, ignore_errors=True)


def capture_finalize_snapshot(
    obj,
    scene,
    *,
    keep_backup: bool = True,
    voxel_remesh: bool = False,
    voxel_size_mm: float = 0.025,
    adaptivity: float = 0.0,
    decimate_ratio: float = 1.0,
    export_filepath: str | None = None,
    export_format: str = "STL",
) -> FinalizeSnapshot:
    """Snapshot baked mesh & parameters on main thread for background finalize worker."""
    if bpy is None:
        raise RuntimeError("capture_finalize_snapshot requires Blender bpy")
    if obj is None or obj.type != "MESH" or scene is None:
        raise ValueError("capture_finalize_snapshot requires a valid MESH object and Scene")

    local_to_mm, _ = get_object_local_to_mm(obj, scene)
    scene_scale = get_scene_scale_length(scene)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    vol_scale_mm3 = abs(float(np.linalg.det(mw[:3, :3]))) * ((scene_scale * 1000.0) ** 3)
    needs_subprocess = bool(voxel_remesh or float(decimate_ratio) < 0.999)

    temp_dir = tempfile.mkdtemp(prefix="pg_finalize_")
    tmp_m = None
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        tmp_m = bpy.data.meshes.new_from_object(eval_obj)
        if "PG_ThicknessHeatmap" in tmp_m.color_attributes:
            tmp_m.color_attributes.remove(tmp_m.color_attributes["PG_ThicknessHeatmap"])

        pre_vert_count, pre_face_count, pre_vol_mm3 = _compute_mesh_pre_metrics(
            tmp_m, local_to_mm, volume_scale_mm3=vol_scale_mm3
        )

        in_blend = os.path.join(temp_dir, "in_mesh.blend")
        out_blend = os.path.join(temp_dir, "out_mesh.blend")
        out_arrays_npz = os.path.join(temp_dir, "out_arrays.npz")
        params_json = os.path.join(temp_dir, "params.json")
        out_meta_json = os.path.join(temp_dir, "out_meta.json")
        worker_script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "finalize_worker.py"
        )

        verts = tris = edges = None
        if needs_subprocess and len(tmp_m.vertices) > 0:
            params_payload = {
                "scene_scale": float(scene_scale),
                "local_to_mm": float(local_to_mm),
                "voxel_remesh": bool(voxel_remesh),
                "voxel_size_mm": float(voxel_size_mm),
                "adaptivity": float(adaptivity),
                "decimate_ratio": float(decimate_ratio),
                "matrix_world": mw.tolist(),
            }
            with open(params_json, "w", encoding="utf-8") as fh:
                json.dump(params_payload, fh)
            bpy.data.libraries.write(in_blend, {tmp_m}, compress=False)
        else:
            verts, tris, edges, pre_face_count = _extract_mesh_topology_arrays(tmp_m)

        return FinalizeSnapshot(
            obj_name=str(obj.name),
            obj_key=obj.data.as_pointer(),
            scene_name=str(scene.name),
            temp_dir=temp_dir,
            in_blend=in_blend,
            out_blend=out_blend,
            out_arrays_npz=out_arrays_npz,
            params_json=params_json,
            out_meta_json=out_meta_json,
            blender_bin=str(getattr(bpy.app, "binary_path", "") or ""),
            worker_script=worker_script,
            keep_backup=bool(keep_backup),
            voxel_remesh=bool(voxel_remesh),
            voxel_size_mm=float(voxel_size_mm),
            adaptivity=float(adaptivity),
            decimate_ratio=float(decimate_ratio),
            local_to_mm=float(local_to_mm),
            scene_scale=float(scene_scale),
            matrix_world=mw,
            pre_vert_count=int(pre_vert_count),
            pre_face_count=int(pre_face_count),
            pre_vol_mm3=float(pre_vol_mm3),
            verts=verts,
            tris=tris,
            edges=edges,
            export_filepath=export_filepath,
            export_format=str(export_format).upper(),
            target_hint_name=f"{obj.name}_PrintReady" if keep_backup else str(obj.name),
            volume_scale_mm3=float(vol_scale_mm3),
        )
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        if tmp_m is not None:
            bpy.data.meshes.remove(tmp_m)


def run_finalize_worker(
    snapshot: FinalizeSnapshot,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> FinalizeResult:
    """Execute background remesh/decimate subprocess, manifold audit, and optional export."""

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Commit & Repair cancelled")

    _check_cancel()
    needs_subprocess = bool(snapshot.voxel_remesh or snapshot.decimate_ratio < 0.999)
    flipped_winding = False
    out_blend: str | None = None
    remesh_time_ms = 0.0

    if needs_subprocess and snapshot.pre_vert_count > 0:
        if not snapshot.blender_bin:
            raise RuntimeError("Blender binary path is unavailable for background remesh worker")
        if not os.path.isfile(snapshot.worker_script):
            raise RuntimeError(f"Missing finalize worker script: {snapshot.worker_script}")

        _report(0.08, "Launching background remesh worker...")
        cmd = [
            snapshot.blender_bin,
            "--background",
            "--factory-startup",
            "-noaudio",
            "--python-exit-code",
            "1",
            "--python",
            snapshot.worker_script,
            "--",
            snapshot.in_blend,
            snapshot.out_blend,
            snapshot.out_arrays_npz,
            snapshot.params_json,
            snapshot.out_meta_json,
        ]
        stderr_log_path = os.path.join(snapshot.temp_dir, "worker_stderr.log")
        stderr_fh = open(stderr_log_path, "w+", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=stderr_fh,
                text=True,
                bufsize=1,
            )

            line_q: queue.Queue[str | None] = queue.Queue()

            def _pump_stdout() -> None:
                try:
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        line_q.put(raw.rstrip("\r\n"))
                finally:
                    line_q.put(None)

            reader = threading.Thread(target=_pump_stdout, name="PG_FinalizeStdout", daemon=True)
            reader.start()

            eof_seen = False
            try:
                while not eof_seen:
                    _check_cancel()
                    try:
                        line = line_q.get(timeout=0.05)
                    except queue.Empty:
                        if proc.poll() is not None and eof_seen:
                            break
                        continue
                    if line is None:
                        eof_seen = True
                        break
                    if line.startswith("PG_PROGRESS:"):
                        parts = line.split(":", 2)
                        if len(parts) == 3:
                            try:
                                _report(float(parts[1]), parts[2])
                            except ValueError:
                                pass
            except JobCancelled:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.5)
                raise
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
                reader.join(timeout=0.5)

            rc = proc.wait()
            _check_cancel()
            if rc != 0:
                stderr_fh.flush()
                stderr_fh.seek(0)
                stderr_txt = stderr_fh.read()
                err_tail = (stderr_txt or "").strip()[-600:]
                raise RuntimeError(f"Background remesh exited with code {rc}: {err_tail}")
        finally:
            stderr_fh.close()

        with open(snapshot.out_meta_json, encoding="utf-8") as fh:
            meta = json.load(fh)
        remesh_time_ms = float(meta.get("remesh_time_ms", 0.0))
        face_count = int(meta.get("face_count", 0))
        with np.load(snapshot.out_arrays_npz) as npz:
            verts = npz["verts"].copy()
            tris = npz["tris"].copy()
            edges = npz["edges"].copy()
        out_blend = snapshot.out_blend
    else:
        verts = snapshot.verts if snapshot.verts is not None else np.zeros((0, 3), dtype=np.float32)
        tris = snapshot.tris if snapshot.tris is not None else np.zeros((0, 3), dtype=np.int32)
        edges = snapshot.edges if snapshot.edges is not None else np.zeros((0, 2), dtype=np.int32)
        face_count = int(snapshot.pre_face_count)
        if _compute_mesh_signed_volume_raw(verts, tris) < 0.0 and tris.shape[0] > 0:
            tris = tris[:, [0, 2, 1]].copy()
            flipped_winding = True

    _check_cancel()
    _report(0.78, "Running manifold & watertight audit...")
    report = audit_manifold_from_arrays(
        verts,
        tris,
        edges,
        local_to_mm=snapshot.local_to_mm,
        face_count=face_count,
        volume_scale_mm3=snapshot.volume_scale_mm3,
        progress_cb=lambda f, s: _report(0.78 + 0.14 * f, s),
        cancel_event=cancel_event,
    )

    export_path: str | None = None
    file_size_bytes = 0
    fmt = snapshot.export_format.upper()
    if snapshot.export_filepath:
        _check_cancel()
        _report(0.93, f"Exporting {fmt} file...")
        raw_fp = str(snapshot.export_filepath)
        if fmt == "STL":
            export_path = raw_fp if raw_fp.lower().endswith(".stl") else f"{raw_fp}.stl"
        elif fmt == "3MF":
            export_path = raw_fp if raw_fp.lower().endswith(".3mf") else f"{raw_fp}.3mf"
        else:
            raise ValueError(f"Unsupported export format: {snapshot.export_format}")

        mm_global_scale = 1000.0 * float(snapshot.scene_scale)
        if verts.shape[0] > 0:
            ones = np.ones((verts.shape[0], 1), dtype=np.float64)
            verts_h = np.hstack([verts.astype(np.float64), ones])
            verts_world_mm = (verts_h @ snapshot.matrix_world.T)[:, :3] * mm_global_scale
        else:
            verts_world_mm = np.zeros((0, 3), dtype=np.float64)

        det3 = float(np.linalg.det(snapshot.matrix_world[:3, :3]))
        export_tris = tris[:, [0, 2, 1]] if (det3 < 0.0 and tris.shape[0] > 0) else tris

        if fmt == "STL":
            write_binary_stl_file(export_path, verts_world_mm, export_tris)
        else:
            write_3mf_file(
                export_path, verts_world_mm, export_tris, model_name=snapshot.target_hint_name
            )
        file_size_bytes = os.path.getsize(export_path) if os.path.isfile(export_path) else 0

    vol_delta_pct = (
        100.0 * (report.volume_mm3 - snapshot.pre_vol_mm3) / snapshot.pre_vol_mm3
        if snapshot.pre_vol_mm3 > 1e-6
        else 0.0
    )
    fin_rep = FinalizeExportReport(
        object_name=str(snapshot.target_hint_name or snapshot.obj_name),
        pre_vert_count=int(snapshot.pre_vert_count),
        pre_face_count=int(snapshot.pre_face_count),
        post_vert_count=int(report.vert_count),
        post_face_count=int(report.face_count),
        voxel_remesh_enabled=bool(snapshot.voxel_remesh),
        voxel_size_mm=float(snapshot.voxel_size_mm),
        remesh_time_ms=float(remesh_time_ms),
        decimate_ratio=float(snapshot.decimate_ratio),
        is_watertight=bool(report.is_watertight),
        non_manifold_edges=int(report.non_manifold_edges),
        boundary_edges=int(report.boundary_edges),
        degenerate_faces=int(report.zero_area_faces),
        loose_verts=int(report.loose_verts),
        loose_edges=int(report.loose_edges),
        loose_islands=int(report.loose_islands),
        inverted_normals=bool(report.inverted_normals),
        volume_before_mm3=float(snapshot.pre_vol_mm3),
        volume_after_mm3=float(report.volume_mm3),
        volume_delta_pct=float(vol_delta_pct),
        export_format=fmt if export_path is not None else "",
        export_path=export_path or "",
        file_size_bytes=int(file_size_bytes),
    )
    _report(1.0, "Commit & Repair ready")
    return FinalizeResult(
        out_blend=out_blend,
        verts=verts if out_blend is None else None,
        tris=tris if out_blend is None else None,
        flipped_winding=flipped_winding,
        report=report,
        finalize_report=fin_rep,
        remesh_time_ms=remesh_time_ms,
        export_path=export_path,
    )


def _strip_highlight_attributes(mesh) -> None:
    """Remove PrintGuard heatmap visualization attributes from a committed mesh."""
    if mesh is None:
        return
    color_attrs = getattr(mesh, "color_attributes", None)
    if color_attrs is not None and "PG_ThicknessHeatmap" in color_attrs:
        color_attrs.remove(color_attrs["PG_ThicknessHeatmap"])
        mesh.update()


def commit_finalize_result(
    obj,
    scene,
    snapshot: FinalizeSnapshot,
    result: FinalizeResult,
) -> tuple[object, ManifoldReport]:
    """Commit background ``FinalizeResult`` to the Blender scene on the main thread."""
    if bpy is None or bmesh is None:
        raise RuntimeError("commit_finalize_result requires Blender bpy/bmesh")
    from .mesh_cache import get_mesh_cache

    try:
        if result.out_blend is not None and os.path.isfile(result.out_blend):
            with bpy.data.libraries.load(result.out_blend, link=False) as (data_from, data_to):
                data_to.meshes = list(data_from.meshes)
            if not data_to.meshes:
                raise RuntimeError("No finalized mesh returned from background worker")
            finalized_mesh = data_to.meshes[0]

            if snapshot.keep_backup:
                target = obj.copy()
                target.data = finalized_mesh
                target.name = f"{obj.name}_PrintReady"
                finalized_mesh.name = f"{obj.data.name}_PrintReady"
                for col in obj.users_collection:
                    col.objects.link(target)
                if not target.users_collection:
                    scene.collection.objects.link(target)
                if hasattr(target, "printguard"):
                    target.printguard.regions.clear()
                    target.printguard.active_region_index = 0
                    target.printguard.has_analysis = False
            else:
                get_mesh_cache().invalidate(obj)
                old_mesh = obj.data
                obj.data = finalized_mesh
                if hasattr(obj, "printguard"):
                    obj.printguard.regions.clear()
                    obj.printguard.active_region_index = 0
                    obj.printguard.has_analysis = False
                if old_mesh is not None and old_mesh.users == 0:
                    bpy.data.meshes.remove(old_mesh)
                target = obj
        else:
            if snapshot.keep_backup:
                target = obj.copy()
                target.data = obj.data.copy()
                target.name = f"{obj.name}_PrintReady"
                target.data.name = f"{obj.data.name}_PrintReady"
                for col in obj.users_collection:
                    col.objects.link(target)
                if not target.users_collection:
                    scene.collection.objects.link(target)
            else:
                get_mesh_cache().invalidate(obj)
                target = obj
            if hasattr(target, "printguard"):
                target.printguard.regions.clear()
                target.printguard.active_region_index = 0
                target.printguard.has_analysis = False
            _bake_printguard_shape_keys(target)
            if result.flipped_winding and len(target.data.polygons) > 0:
                bm = bmesh.new()
                bm.from_mesh(target.data)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(target.data)
                target.data.update()
                bm.free()

        _strip_highlight_attributes(target.data)

        view_layer = (
            scene.view_layers[0] if getattr(scene, "view_layers", None) else bpy.context.view_layer
        )
        view_layer.objects.active = target
        for o in list(view_layer.objects):
            if o.select_get(view_layer=view_layer):
                o.select_set(False, view_layer=view_layer)
        target.select_set(True, view_layer=view_layer)

        result.finalize_report.object_name = str(target.name)
        dm = get_diagnostics_manager()
        dm.record_finalize(snapshot.obj_key, result.finalize_report)
        dm.record_finalize(target.data.as_pointer(), result.finalize_report)
        return target, result.report
    finally:
        cleanup_finalize_snapshot(snapshot)


def finalize_object(
    obj,
    scene,
    keep_backup: bool = True,
    voxel_remesh: bool = False,
    voxel_size_mm: float = 0.025,
    adaptivity: float = 0.0,
    decimate_ratio: float = 1.0,
    diag_out: dict[str, Any] | None = None,
) -> tuple[object, ManifoldReport]:
    """Commit PrintGuard deformations, optionally voxel-remesh, and audit manifoldness."""
    if bpy is None or bmesh is None:
        raise RuntimeError("finalize_object requires Blender bpy/bmesh")
    from .mesh_cache import get_mesh_cache

    src_key = obj.data.as_pointer()

    if keep_backup:
        target = obj.copy()
        target.data = obj.data.copy()
        target.name = f"{obj.name}_PrintReady"
        target.data.name = f"{obj.data.name}_PrintReady"
        for col in obj.users_collection:
            col.objects.link(target)
        if not target.users_collection:
            scene.collection.objects.link(target)
    else:
        get_mesh_cache().invalidate(obj)
        target = obj

    if hasattr(target, "printguard"):
        target.printguard.regions.clear()
        target.printguard.active_region_index = 0
        target.printguard.has_analysis = False

    _bake_printguard_shape_keys(target)
    _strip_highlight_attributes(target.data)

    local_to_mm, _ = get_object_local_to_mm(target, scene)
    scene_scale = get_scene_scale_length(scene)
    mw = np.array(target.matrix_world, dtype=np.float64)
    vol_scale_mm3 = abs(float(np.linalg.det(mw[:3, :3]))) * ((scene_scale * 1000.0) ** 3)
    safe_scale = max(local_to_mm, 1e-6)
    pre_vert_count, pre_face_count, pre_vol_mm3 = _compute_mesh_pre_metrics(
        target.data, local_to_mm, volume_scale_mm3=vol_scale_mm3
    )

    view_layer = (
        scene.view_layers[0] if getattr(scene, "view_layers", None) else bpy.context.view_layer
    )
    view_layer.objects.active = target
    for o in list(view_layer.objects):
        if o.select_get(view_layer=view_layer):
            o.select_set(False, view_layer=view_layer)
    target.select_set(True, view_layer=view_layer)

    override_ctx = {
        "object": target,
        "active_object": target,
        "selected_objects": [target],
        "selected_editable_objects": [target],
    }

    remesh_time_ms = 0.0
    if voxel_remesh and len(target.data.vertices) > 0:
        t_rem0 = time.perf_counter()
        voxel_local = max(float(voxel_size_mm) / safe_scale, 1e-6)
        target.data.remesh_voxel_size = voxel_local
        target.data.remesh_voxel_adaptivity = float(np.clip(adaptivity, 0.0, 1.0))
        target.data.use_remesh_preserve_volume = True
        with bpy.context.temp_override(**override_ctx):
            bpy.ops.object.voxel_remesh()
        remesh_time_ms = (time.perf_counter() - t_rem0) * 1000.0

    if decimate_ratio < 0.999 and len(target.data.polygons) > 4:
        mod = target.modifiers.new(name="PG_Decimate", type="DECIMATE")
        mod.ratio = float(np.clip(decimate_ratio, 0.05, 1.0))
        with bpy.context.temp_override(**override_ctx):
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # Ensure outward-consistent normals using fast NumPy check before touching bmesh
    if len(target.data.polygons) > 0:
        verts_chk, tris_chk, _, _ = _extract_mesh_topology_arrays(target.data)
        if _compute_mesh_signed_volume_raw(verts_chk, tris_chk) < 0.0:
            bm = bmesh.new()
            bm.from_mesh(target.data)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(target.data)
            target.data.update()
            bm.free()

    _strip_highlight_attributes(target.data)
    report = audit_manifold(target, scene)
    vol_delta_pct = (
        100.0 * (report.volume_mm3 - pre_vol_mm3) / pre_vol_mm3 if pre_vol_mm3 > 1e-6 else 0.0
    )
    fin_rep = FinalizeExportReport(
        object_name=str(target.name),
        pre_vert_count=pre_vert_count,
        pre_face_count=pre_face_count,
        post_vert_count=report.vert_count,
        post_face_count=report.face_count,
        voxel_remesh_enabled=bool(voxel_remesh),
        voxel_size_mm=float(voxel_size_mm),
        remesh_time_ms=float(remesh_time_ms),
        decimate_ratio=float(decimate_ratio),
        is_watertight=bool(report.is_watertight),
        non_manifold_edges=int(report.non_manifold_edges),
        boundary_edges=int(report.boundary_edges),
        degenerate_faces=int(report.zero_area_faces),
        loose_verts=int(report.loose_verts),
        loose_edges=int(report.loose_edges),
        loose_islands=int(report.loose_islands),
        inverted_normals=bool(report.inverted_normals),
        volume_before_mm3=float(pre_vol_mm3),
        volume_after_mm3=float(report.volume_mm3),
        volume_delta_pct=float(vol_delta_pct),
    )
    dm = get_diagnostics_manager()
    dm.record_finalize(src_key, fin_rep)
    dm.record_finalize(target.data.as_pointer(), fin_rep)
    if diag_out is not None:
        diag_out["finalize_report"] = fin_rep
    return target, report


def _update_export_telemetry(obj, out_path: str, fmt: str) -> None:
    dm = get_diagnostics_manager()
    size_bytes = os.path.getsize(out_path) if os.path.isfile(out_path) else 0
    key = obj.data.as_pointer()
    store = dm.get_store(key)
    if store.finalize is not None:
        store.finalize.export_format = fmt
        store.finalize.export_path = out_path
        store.finalize.file_size_bytes = int(size_bytes)


def _with_isolated_selection(obj, scene, fn):
    """Temporarily isolate view-layer selection to ``obj`` for Blender exporter operators."""
    view_layer = (
        scene.view_layers[0] if getattr(scene, "view_layers", None) else bpy.context.view_layer
    )
    prev_active = view_layer.objects.active
    prev_selected = [o for o in view_layer.objects if o.select_get(view_layer=view_layer)]
    linked_temp = False
    if obj.name not in view_layer.objects:
        scene.collection.objects.link(obj)
        linked_temp = True
    try:
        for o in prev_selected:
            o.select_set(False, view_layer=view_layer)
        obj.select_set(True, view_layer=view_layer)
        view_layer.objects.active = obj
        override_ctx = {
            "object": obj,
            "active_object": obj,
            "selected_objects": [obj],
            "selected_editable_objects": [obj],
        }
        with bpy.context.temp_override(**override_ctx):
            return fn()
    finally:
        if obj.name in view_layer.objects:
            obj.select_set(False, view_layer=view_layer)
        for o in prev_selected:
            if o.name in view_layer.objects:
                o.select_set(True, view_layer=view_layer)
        if prev_active is not None and prev_active.name in view_layer.objects:
            view_layer.objects.active = prev_active
        if linked_temp:
            scene.collection.objects.unlink(obj)


def export_for_print(
    obj,
    scene,
    filepath: str,
    file_format: str = "STL",
) -> str:
    """Export ``obj`` in millimeter scale as STL or 3MF."""
    if bpy is None:
        raise RuntimeError("export_for_print requires Blender bpy")

    fmt = file_format.upper()
    scene_scale = get_scene_scale_length(scene)
    mm_global_scale = 1000.0 * scene_scale

    if fmt == "STL":
        if not filepath.lower().endswith(".stl"):
            filepath = f"{filepath}.stl"
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        _with_isolated_selection(
            obj,
            scene,
            lambda: bpy.ops.wm.stl_export(
                filepath=filepath,
                export_selected_objects=True,
                use_scene_unit=False,
                global_scale=mm_global_scale,
                apply_modifiers=True,
            ),
        )
        _update_export_telemetry(obj, filepath, fmt)
        return filepath

    if fmt == "3MF":
        if not filepath.lower().endswith(".3mf"):
            filepath = f"{filepath}.3mf"
        if hasattr(bpy.types, "EXPORT_MESH_OT_threemf"):
            _with_isolated_selection(
                obj,
                scene,
                lambda: bpy.ops.export_mesh.threemf(
                    filepath=filepath,
                    use_selection=True,
                    global_scale=mm_global_scale,
                ),
            )
            _update_export_telemetry(obj, filepath, fmt)
            return filepath

        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh_eval = eval_obj.to_mesh()
        try:
            mesh_eval.calc_loop_triangles()

            n_verts = len(mesh_eval.vertices)
            verts_local = np.empty(n_verts * 3, dtype=np.float32)
            if n_verts > 0:
                mesh_eval.vertices.foreach_get("co", verts_local)
            verts_3d = verts_local.reshape((n_verts, 3))

            # Transform to world-space millimeters
            mw = np.array(obj.matrix_world, dtype=np.float64)
            if n_verts > 0:
                ones = np.ones((n_verts, 1), dtype=np.float64)
                verts_h = np.hstack([verts_3d.astype(np.float64), ones])
                verts_world_mm = (verts_h @ mw.T)[:, :3] * mm_global_scale
            else:
                verts_world_mm = np.zeros((0, 3), dtype=np.float64)

            n_tris = len(mesh_eval.loop_triangles)
            tris = np.empty(n_tris * 3, dtype=np.int32)
            if n_tris > 0:
                mesh_eval.loop_triangles.foreach_get("vertices", tris)
            tris_2d = tris.reshape((n_tris, 3))
        finally:
            eval_obj.to_mesh_clear()

        det3 = float(np.linalg.det(mw[:3, :3]))
        if det3 < 0.0 and tris_2d.shape[0] > 0:
            tris_2d = tris_2d[:, [0, 2, 1]]
        write_3mf_file(filepath, verts_world_mm, tris_2d, model_name=obj.name)
        _update_export_telemetry(obj, filepath, fmt)
        return filepath

    raise ValueError(f"Unsupported export format: {file_format}")
