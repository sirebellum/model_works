"""Fast numpy vertex/normal/CSR adjacency graph and BVHTree caching."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .diagnostics import ScaleMeshReport
from .units import get_object_bbox_mm, get_object_local_to_mm

try:
    import bpy
    from mathutils.bvhtree import BVHTree
except ImportError:
    bpy = None  # type: ignore[assignment]
    BVHTree = None  # type: ignore[assignment]


@dataclass
class MeshGraph:
    """Pure-numpy CSR vertex adjacency graph and geometric attributes."""

    verts: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32 unit normals
    tris: np.ndarray  # (T, 3) int32
    indptr: np.ndarray  # (V + 1,) int32
    indices: np.ndarray  # (2*E_unique,) int32
    edge_src: np.ndarray  # (2*E_unique,) int32
    edge_lengths_mm: np.ndarray  # (2*E_unique,) float32
    edge_dihedral_deg: np.ndarray  # (2*E_unique,) float32
    vertex_max_dihedral_deg: np.ndarray  # (V,) float32
    local_to_mm: float = 1.0
    face_normals: np.ndarray | None = None  # (T, 3) float32
    open_boundary_edge_count: int = 0
    non_manifold_edge_count: int = 0


def _normalize_rows(
    arr: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)
) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-12
    out = np.empty_like(arr, dtype=np.float32)
    out[safe] = (arr[safe] / norms[safe]).astype(np.float32)
    if not np.all(safe):
        out[~safe] = np.asarray(fallback, dtype=np.float32)
    return out


def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals ``(V, 3)`` from ``verts`` and ``tris``."""
    verts_arr = np.asarray(verts, dtype=np.float32)
    tris_arr = np.asarray(tris, dtype=np.int32)
    num_verts = int(verts_arr.shape[0])
    if num_verts == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if tris_arr.shape[0] == 0:
        out = np.zeros((num_verts, 3), dtype=np.float32)
        out[:, 2] = 1.0
        return out

    v0 = verts_arr[tris_arr[:, 0]]
    v1 = verts_arr[tris_arr[:, 1]]
    v2 = verts_arr[tris_arr[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0)
    accum = np.zeros((num_verts, 3), dtype=np.float64)
    np.add.at(accum, tris_arr[:, 0], face_cross)
    np.add.at(accum, tris_arr[:, 1], face_cross)
    np.add.at(accum, tris_arr[:, 2], face_cross)
    return _normalize_rows(accum.astype(np.float32))


def compute_vertex_normals_partial(
    base_verts: np.ndarray,
    deformed_verts: np.ndarray,
    tris: np.ndarray,
    base_normals: np.ndarray,
) -> np.ndarray:
    """Recompute area-weighted vertex normals only near moved vertices."""
    num_verts = int(base_verts.shape[0])
    num_tris = int(tris.shape[0])
    if num_verts == 0 or num_tris == 0:
        return base_normals.copy()

    moved = np.any(np.abs(deformed_verts - base_verts) > 1e-7, axis=1)
    if not np.any(moved):
        return base_normals.copy()

    t0 = tris[:, 0]
    t1 = tris[:, 1]
    t2 = tris[:, 2]
    tri_mask = moved[t0] | moved[t1] | moved[t2]
    if not np.any(tri_mask):
        return base_normals.copy()

    affected_v = np.unique(tris[tri_mask])
    aff_mask = np.zeros(num_verts, dtype=bool)
    aff_mask[affected_v] = True
    inc_mask = aff_mask[t0] | aff_mask[t1] | aff_mask[t2]
    if int(np.sum(inc_mask)) > num_tris // 2:
        return compute_vertex_normals(deformed_verts, tris)

    inc_tris = tris[inc_mask]
    def_arr = np.asarray(deformed_verts, dtype=np.float32)
    face_cross = np.cross(
        def_arr[inc_tris[:, 1]] - def_arr[inc_tris[:, 0]],
        def_arr[inc_tris[:, 2]] - def_arr[inc_tris[:, 0]],
    )
    local_accum = np.zeros((len(affected_v), 3), dtype=np.float64)
    for col in range(3):
        col_idx = inc_tris[:, col]
        mask = aff_mask[col_idx]
        if np.any(mask):
            local_idx = np.searchsorted(affected_v, col_idx[mask])
            np.add.at(local_accum, local_idx, face_cross[mask])

    out = np.asarray(base_normals, dtype=np.float32).copy()
    norms = np.linalg.norm(local_accum, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-12
    if np.any(safe):
        out[affected_v[safe]] = (local_accum[safe] / norms[safe]).astype(np.float32)
    return out


def build_mesh_graph(
    verts: np.ndarray,
    tris: np.ndarray,
    local_to_mm: float = 1.0,
    normals: np.ndarray | None = None,
) -> MeshGraph:
    """Build a vectorized CSR vertex adjacency graph with edge lengths (mm) and dihedral angles."""
    verts_arr = np.ascontiguousarray(verts, dtype=np.float32)
    tris_arr = np.ascontiguousarray(tris, dtype=np.int32)
    num_verts = int(verts_arr.shape[0])
    num_tris = int(tris_arr.shape[0])

    if num_verts == 0 or num_tris == 0:
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int32)
        if normals is not None:
            v_norms = _normalize_rows(np.ascontiguousarray(normals, dtype=np.float32))
        else:
            v_norms = np.zeros((num_verts, 3), dtype=np.float32)
            if num_verts > 0:
                v_norms[:, 2] = 1.0
        return MeshGraph(
            verts=verts_arr,
            normals=v_norms,
            tris=tris_arr,
            indptr=np.zeros((num_verts + 1,), dtype=np.int32),
            indices=empty_i,
            edge_src=empty_i,
            edge_lengths_mm=empty_f,
            edge_dihedral_deg=empty_f,
            vertex_max_dihedral_deg=np.zeros((num_verts,), dtype=np.float32),
            local_to_mm=float(local_to_mm),
            face_normals=np.zeros((num_tris, 3), dtype=np.float32),
            open_boundary_edge_count=0,
            non_manifold_edge_count=0,
        )

    v0 = verts_arr[tris_arr[:, 0]]
    v1 = verts_arr[tris_arr[:, 1]]
    v2 = verts_arr[tris_arr[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0)
    face_len = np.linalg.norm(face_cross, axis=1, keepdims=True)
    valid_face = face_len[:, 0] > 1e-12
    face_normals = np.zeros_like(face_cross, dtype=np.float32)
    if np.any(valid_face):
        face_normals[valid_face] = (face_cross[valid_face] / face_len[valid_face]).astype(
            np.float32
        )

    if normals is not None:
        v_normals = _normalize_rows(np.ascontiguousarray(normals, dtype=np.float32))
    else:
        accum = np.zeros((num_verts, 3), dtype=np.float64)
        np.add.at(accum, tris_arr[:, 0], face_cross)
        np.add.at(accum, tris_arr[:, 1], face_cross)
        np.add.at(accum, tris_arr[:, 2], face_cross)
        v_normals = _normalize_rows(accum.astype(np.float32))

    # Extract undirected edges from triangles
    raw_edges = np.vstack(
        [
            tris_arr[:, [0, 1]],
            tris_arr[:, [1, 2]],
            tris_arr[:, [2, 0]],
        ]
    )
    tri_idx = np.tile(np.arange(num_tris, dtype=np.int32), 3)

    u = np.minimum(raw_edges[:, 0], raw_edges[:, 1])
    v = np.maximum(raw_edges[:, 0], raw_edges[:, 1])
    valid_edge = u != v
    u = u[valid_edge]
    v = v[valid_edge]
    tri_idx = tri_idx[valid_edge]

    if len(u) == 0:
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int32)
        return MeshGraph(
            verts=verts_arr,
            normals=v_normals,
            tris=tris_arr,
            indptr=np.zeros((num_verts + 1,), dtype=np.int32),
            indices=empty_i,
            edge_src=empty_i,
            edge_lengths_mm=empty_f,
            edge_dihedral_deg=empty_f,
            vertex_max_dihedral_deg=np.zeros((num_verts,), dtype=np.float32),
            local_to_mm=float(local_to_mm),
            face_normals=face_normals,
            open_boundary_edge_count=0,
            non_manifold_edge_count=0,
        )

    keys = u.astype(np.int64) * np.int64(num_verts) + v.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    u_s = u[order]
    v_s = v[order]
    tri_s = tri_idx[order]

    first_mask = np.empty(len(keys_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = keys_s[1:] != keys_s[:-1]

    u_uniq = u_s[first_mask]
    v_uniq = v_s[first_mask]
    num_unique = len(u_uniq)

    group_ids = np.cumsum(first_mask) - 1
    edge_face_counts = np.bincount(group_ids, minlength=num_unique)
    open_boundary_edges = int(np.sum(edge_face_counts == 1))
    non_manifold_edges = int(np.sum(edge_face_counts > 2))

    unique_dihedral = np.zeros(num_unique, dtype=np.float32)
    tri_valid_s = valid_face[tri_s]
    if np.any(tri_valid_s):
        v_groups = group_ids[tri_valid_s]
        v_tris = tri_s[tri_valid_s]
        v_first = np.empty(len(v_groups), dtype=bool)
        v_first[0] = True
        v_first[1:] = v_groups[1:] != v_groups[:-1]
        ref_tri_per_group = np.zeros(num_unique, dtype=np.int32)
        ref_tri_per_group[v_groups[v_first]] = v_tris[v_first]
        dots = np.sum(face_normals[v_tris] * face_normals[ref_tri_per_group[v_groups]], axis=1)
        v_angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0))).astype(np.float32)
        v_angles[v_first] = 0.0
        np.maximum.at(unique_dihedral, v_groups, v_angles)

        # For non-manifold edges with >2 valid faces, take the true max pairwise dihedral angle
        v_counts = np.bincount(v_groups, minlength=num_unique)
        nm_groups = np.flatnonzero(v_counts > 2)
        if nm_groups.size > 0:
            v_starts = np.searchsorted(v_groups, nm_groups, side="left")
            v_ends = np.searchsorted(v_groups, nm_groups, side="right")
            for gid, s_i, e_i in zip(
                nm_groups.tolist(), v_starts.tolist(), v_ends.tolist(), strict=False
            ):
                fn = face_normals[v_tris[s_i:e_i]]
                pair_dots = fn @ fn.T
                max_ang = float(np.degrees(np.arccos(np.clip(np.min(pair_dots), -1.0, 1.0))))
                unique_dihedral[gid] = np.float32(max_ang)

    lengths_mm = (
        np.linalg.norm(verts_arr[v_uniq] - verts_arr[u_uniq], axis=1) * np.float32(local_to_mm)
    ).astype(np.float32)

    dir_src = np.concatenate([u_uniq, v_uniq]).astype(np.int32)
    dir_dst = np.concatenate([v_uniq, u_uniq]).astype(np.int32)
    dir_len = np.concatenate([lengths_mm, lengths_mm]).astype(np.float32)
    dir_dih = np.concatenate([unique_dihedral, unique_dihedral]).astype(np.float32)

    dir_order = np.lexsort((dir_dst, dir_src))
    dir_src = dir_src[dir_order]
    dir_dst = dir_dst[dir_order]
    dir_len = dir_len[dir_order]
    dir_dih = dir_dih[dir_order]

    counts = np.bincount(dir_src, minlength=num_verts)
    indptr = np.zeros(num_verts + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])

    v_max_dih = np.zeros(num_verts, dtype=np.float32)
    np.maximum.at(v_max_dih, dir_src, dir_dih)

    return MeshGraph(
        verts=verts_arr,
        normals=v_normals,
        tris=tris_arr,
        indptr=indptr,
        indices=dir_dst,
        edge_src=dir_src,
        edge_lengths_mm=dir_len,
        edge_dihedral_deg=dir_dih,
        vertex_max_dihedral_deg=v_max_dih,
        local_to_mm=float(local_to_mm),
        face_normals=face_normals,
        open_boundary_edge_count=open_boundary_edges,
        non_manifold_edge_count=non_manifold_edges,
    )


@dataclass
class CachedMeshEntry:
    """Cached graph, BVHTree, analysis arrays, and per-region geodesic distances."""

    topology_sig: tuple[Any, ...]
    graph: MeshGraph
    bvh_tree: Any
    thickness_mm: np.ndarray | None = None
    support_risk: np.ndarray | None = None
    overhang_factor: np.ndarray | None = None
    outward_hit_mask: np.ndarray | None = None
    ao_openness: np.ndarray | None = None
    world_normal_mat3: np.ndarray | None = None
    deformed_thickness_mm: np.ndarray | None = None
    deformed_support_risk: np.ndarray | None = None
    deformed_overhang_factor: np.ndarray | None = None
    deformed_normals: np.ndarray | None = None
    last_selection_weights: np.ndarray | None = None
    last_seed_indices: list[int] | None = None
    last_pg_sk_state: tuple[float, bool] = (1.0, False)
    last_cache_hit: bool = False
    last_cache_build_ms: float = 0.0
    region_geodesic_cache: dict[str, tuple[tuple[Any, ...], np.ndarray, int]] = field(
        default_factory=dict
    )


def _sample_basis_geom_sig(mesh) -> tuple[float, ...]:
    """Return a fast O(1) rounded Basis coordinate sample for detecting vertex-only edits."""
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return ()
    sk = getattr(mesh, "shape_keys", None)
    basis = sk.key_blocks.get("Basis") if sk is not None else None
    src = basis.data if (basis is not None and len(basis.data) == n_verts) else mesh.vertices
    step = max(1, n_verts // 16)
    indices = list(range(0, n_verts, step))
    if indices[-1] != n_verts - 1:
        indices.append(n_verts - 1)
    coords: list[float] = []
    for idx in indices:
        co = src[idx].co
        coords.append(round(float(co[0]), 5))
        coords.append(round(float(co[1]), 5))
        coords.append(round(float(co[2]), 5))
    return tuple(coords)


def _compute_topology_sig(mesh, local_to_mm: float) -> tuple[Any, ...]:
    return (
        len(mesh.vertices),
        len(mesh.edges),
        len(mesh.polygons),
        len(mesh.loops),
        round(float(local_to_mm), 5),
        _sample_basis_geom_sig(mesh),
    )


def extract_blender_mesh_arrays(
    obj,
    use_basis: bool = True,
    use_deformed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract vertex coordinates, vertex normals, and loop triangles from a Blender mesh."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    verts = np.empty(n_verts * 3, dtype=np.float32)

    sk = mesh.shape_keys
    if use_deformed and sk is not None and "PrintGuard" in sk.key_blocks:
        sk.key_blocks["PrintGuard"].data.foreach_get("co", verts)
    elif use_basis and sk is not None and "Basis" in sk.key_blocks:
        sk.key_blocks["Basis"].data.foreach_get("co", verts)
    else:
        mesh.vertices.foreach_get("co", verts)
    verts_3d = verts.reshape((n_verts, 3))

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    tris = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris_2d = tris.reshape((n_tris, 3))

    normals = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("normal", normals)
    normals_3d = normals.reshape((n_verts, 3))

    return verts_3d, tris_2d, normals_3d


def build_bvh_from_arrays(verts: np.ndarray, tris: np.ndarray):
    """Build a mathutils BVHTree from local-space numpy vertex/triangle arrays."""
    if BVHTree is None:
        return None
    return BVHTree.FromPolygons(verts.tolist(), tris.tolist(), all_triangles=True)


class MeshCacheManager:
    """In-memory per-mesh cache invalidated automatically on topology/scale changes."""

    def __init__(self) -> None:
        self._entries: dict[int, CachedMeshEntry] = {}

    def clear(self) -> None:
        """Clear all cached entries."""
        self._entries.clear()

    def prune_dead_entries(self) -> None:
        """Remove cached entries whose Mesh datablock pointer no longer exists."""
        if bpy is None or not self._entries:
            return
        meshes = getattr(bpy.data, "meshes", None)
        if meshes is None:
            return
        live_ptrs = {m.as_pointer() for m in meshes}
        dead = [k for k in self._entries if k not in live_ptrs]
        for k in dead:
            self._entries.pop(k, None)

    def invalidate(self, obj) -> None:
        """Invalidate cached data for ``obj``."""
        if obj is None or getattr(obj, "data", None) is None:
            return
        self._entries.pop(obj.data.as_pointer(), None)
        if bpy is not None:
            from ..viewport.overlay import get_ghost_manager

            get_ghost_manager().invalidate()

    def get(self, obj) -> CachedMeshEntry | None:
        """Return existing cache entry without building (may be stale if topology/scale changed)."""
        if obj is None or getattr(obj, "data", None) is None:
            return None
        return self._entries.get(obj.data.as_pointer())

    def get_valid(self, obj, scene) -> CachedMeshEntry | None:
        """Return cached entry only if its topology & scale signature matches ``obj``."""
        if obj is None or getattr(obj, "data", None) is None or scene is None:
            return None
        mesh = obj.data
        entry = self._entries.get(mesh.as_pointer())
        if entry is None:
            return None
        local_to_mm, _ = get_object_local_to_mm(obj, scene)
        sig = _compute_topology_sig(mesh, local_to_mm)
        if entry.topology_sig != sig:
            return None
        return entry

    def put(self, obj, entry: CachedMeshEntry) -> None:
        """Store a prebuilt ``CachedMeshEntry`` for ``obj`` (e.g. from a background worker)."""
        if obj is None or getattr(obj, "data", None) is None:
            return
        self._entries[obj.data.as_pointer()] = entry
        if len(self._entries) > 8:
            self.prune_dead_entries()

    def get_or_build(self, obj, scene) -> CachedMeshEntry:
        """Return cached mesh entry or rebuild it if missing or stale."""
        mesh = obj.data
        key = mesh.as_pointer()
        local_to_mm, _ = get_object_local_to_mm(obj, scene)
        sig = _compute_topology_sig(mesh, local_to_mm)

        entry = self._entries.get(key)
        if entry is not None and entry.topology_sig == sig:
            entry.last_cache_hit = True
            return entry

        t0 = time.perf_counter()
        verts, tris, _ = extract_blender_mesh_arrays(obj, use_basis=True, use_deformed=False)
        # Compute accurate vertex normals from Basis geometry
        graph = build_mesh_graph(verts, tris, local_to_mm=local_to_mm, normals=None)
        bvh = build_bvh_from_arrays(graph.verts, graph.tris)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entry = CachedMeshEntry(
            topology_sig=sig,
            graph=graph,
            bvh_tree=bvh,
            last_cache_hit=False,
            last_cache_build_ms=elapsed_ms,
        )
        self._entries[key] = entry
        if len(self._entries) > 8:
            self.prune_dead_entries()
        return entry


def build_scale_mesh_report(
    obj,
    scene,
    entry: CachedMeshEntry | None = None,
) -> ScaleMeshReport:
    """Build a ScaleMeshReport for a Blender mesh object and optional cached entry."""
    mesh = obj.data
    local_to_mm, non_uniform = get_object_local_to_mm(obj, scene)
    bbox_mm = get_object_bbox_mm(obj, scene)
    return ScaleMeshReport(
        object_name=str(obj.name),
        vert_count=len(mesh.vertices),
        edge_count=len(mesh.edges),
        face_count=len(mesh.polygons),
        local_to_mm=float(local_to_mm),
        bbox_mm=bbox_mm,
        non_uniform_scale=bool(non_uniform),
        open_boundary_edges=int(entry.graph.open_boundary_edge_count) if entry is not None else 0,
        non_manifold_edges=int(entry.graph.non_manifold_edge_count) if entry is not None else 0,
        cache_hit=bool(entry.last_cache_hit) if entry is not None else False,
        cache_build_ms=float(entry.last_cache_build_ms) if entry is not None else 0.0,
    )


_CACHE_INSTANCE = MeshCacheManager()


def get_mesh_cache() -> MeshCacheManager:
    """Return the global MeshCacheManager singleton."""
    return _CACHE_INSTANCE
