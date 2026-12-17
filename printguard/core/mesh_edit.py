"""Pure-NumPy mesh region deletion, watertight hole capping, and incremental cache updates."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .async_jobs import JobCancelled, ProgressCallback
from .deform import compute_thickness_eligibility
from .geodesic import compute_falloff_weights, compute_geodesic_distances
from .mesh_cache import (
    CachedMeshEntry,
    MeshGraph,
    build_bvh_from_arrays,
    build_mesh_graph,
)
from .thickness import (
    _local_normals_to_world_mat3,
    compute_outward_openness,
    compute_support_risk,
    estimate_wall_thickness,
    raycast_bvh_blender,
)


@dataclass
class DeleteRegionResult:
    """Result of deleting vertices and optionally capping newly opened holes."""

    verts: np.ndarray  # (V_new, 3) float32
    tris: np.ndarray  # (T_new, 3) int32
    old_to_new: np.ndarray  # (V_old,) int32, -1 for removed/unused vertices
    deleted_vert_count: int
    deleted_tri_count: int
    holes_capped: int
    cap_vert_indices: np.ndarray  # (K,) int32 in new mesh indexing
    boundary_vert_indices: np.ndarray  # (B,) int32 in new mesh indexing


@dataclass
class DeleteHighlightedPayload:
    """Main-thread read-only snapshot for background highlighted-area deletion."""

    obj_name: str
    region_index: int
    local_to_mm: float
    world_normal_mat3: np.ndarray
    verts: np.ndarray
    tris: np.ndarray
    graph: MeshGraph | None
    seeds: list[int]
    spread_mm: float
    falloff_mm: float
    crease_stop_enabled: bool
    crease_angle_deg: float
    cap_holes: bool
    danger_mm: float
    safe_mm: float
    overhang_angle_deg: float
    old_thickness_mm: np.ndarray | None
    old_ao_openness: np.ndarray | None
    old_outward_hit_mask: np.ndarray | None
    thicken_threshold_enabled: bool = False
    thicken_threshold_mm: float = 0.7


@dataclass
class DeleteHighlightedOutput:
    """Worker output containing repaired geometry and prebuilt cache entry."""

    delete_result: DeleteRegionResult
    cache_entry: CachedMeshEntry


def _find_new_boundary_half_edges(
    kept_tris: np.ndarray,
    deleted_tris: np.ndarray,
    n_verts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return directed half-edges ``(u, v)`` on kept tris newly opened by ``deleted_tris``."""
    empty = np.zeros((0,), dtype=np.int32)
    if kept_tris.shape[0] == 0 or deleted_tris.shape[0] == 0 or n_verts <= 0:
        return empty, empty

    k_u = np.concatenate([kept_tris[:, 0], kept_tris[:, 1], kept_tris[:, 2]])
    k_v = np.concatenate([kept_tris[:, 1], kept_tris[:, 2], kept_tris[:, 0]])
    k_valid = k_u != k_v
    k_u = k_u[k_valid]
    k_v = k_v[k_valid]
    if len(k_u) == 0:
        return empty, empty

    d_u = np.concatenate([deleted_tris[:, 0], deleted_tris[:, 1], deleted_tris[:, 2]])
    d_v = np.concatenate([deleted_tris[:, 1], deleted_tris[:, 2], deleted_tris[:, 0]])
    d_valid = d_u != d_v
    d_u = d_u[d_valid]
    d_v = d_v[d_valid]
    if len(d_u) == 0:
        return empty, empty

    base = np.int64(n_verts)
    k_keys_sorted = np.unique(k_u.astype(np.int64) * base + k_v.astype(np.int64))
    d_keys_sorted = np.unique(d_u.astype(np.int64) * base + d_v.astype(np.int64))

    # Reverse twin (v -> u) for each kept half-edge (u -> v)
    k_rev_keys = k_v.astype(np.int64) * base + k_u.astype(np.int64)

    k_pos = np.searchsorted(k_keys_sorted, k_rev_keys)
    k_clamped = np.minimum(k_pos, len(k_keys_sorted) - 1)
    has_kept_twin = (k_pos < len(k_keys_sorted)) & (k_keys_sorted[k_clamped] == k_rev_keys)

    d_pos = np.searchsorted(d_keys_sorted, k_rev_keys)
    d_clamped = np.minimum(d_pos, len(d_keys_sorted) - 1)
    had_deleted_twin = (d_pos < len(d_keys_sorted)) & (d_keys_sorted[d_clamped] == k_rev_keys)

    bnd_mask = (~has_kept_twin) & had_deleted_twin
    if not np.any(bnd_mask):
        return empty, empty

    # Deduplicate directed half-edges while preserving deterministic order
    raw_bnd_keys = (k_u[bnd_mask].astype(np.int64) * base) + k_v[bnd_mask].astype(np.int64)
    uniq_keys = np.unique(raw_bnd_keys)
    out_u = (uniq_keys // base).astype(np.int32)
    out_v = (uniq_keys % base).astype(np.int32)
    return out_u, out_v


def _trace_closed_boundary_loops(
    boundary_u: np.ndarray,
    boundary_v: np.ndarray,
) -> list[list[int]]:
    """Trace simple closed directed cycles from boundary half-edges ``(u -> v)``."""
    n_edges = int(len(boundary_u))
    if n_edges < 3:
        return []

    outgoing: dict[int, list[tuple[int, int]]] = {}
    u_list = boundary_u.tolist()
    v_list = boundary_v.tolist()
    for e_idx, (u, v) in enumerate(zip(u_list, v_list, strict=True)):
        outgoing.setdefault(u, []).append((v, e_idx))

    used_edges: set[int] = set()
    loops: list[list[int]] = []

    for start_edge in range(n_edges):
        if start_edge in used_edges:
            continue
        used_edges.add(start_edge)
        u0 = u_list[start_edge]
        v0 = v_list[start_edge]
        path = [u0, v0]
        pos_in_path = {u0: 0, v0: 1}
        cur = v0

        while True:
            nxt_edge = None
            nxt_vert = -1
            for cand_v, cand_e in outgoing.get(cur, ()):
                if cand_e not in used_edges:
                    nxt_edge = cand_e
                    nxt_vert = cand_v
                    break
            if nxt_edge is None:
                break

            used_edges.add(nxt_edge)
            if nxt_vert in pos_in_path:
                cycle_start = pos_in_path[nxt_vert]
                cycle = path[cycle_start:]
                if len(cycle) >= 3:
                    loops.append(cycle)
                # Pop back to cycle_start so figure-8 pinch vertices can emit remaining loops
                while len(path) > cycle_start + 1:
                    removed_v = path.pop()
                    pos_in_path.pop(removed_v, None)
                cur = path[-1]
            else:
                pos_in_path[nxt_vert] = len(path)
                path.append(nxt_vert)
                cur = nxt_vert

    return loops


def delete_vertices_and_cap_holes(
    verts: np.ndarray,
    tris: np.ndarray,
    delete_mask: np.ndarray,
    *,
    cap_holes: bool = True,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCallback | None = None,
) -> DeleteRegionResult:
    """Remove vertices marked in ``delete_mask`` and optionally cap newly opened boundaries."""

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Mesh deletion cancelled")

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    verts_arr = np.ascontiguousarray(verts, dtype=np.float32)
    tris_arr = np.ascontiguousarray(tris, dtype=np.int32)
    mask_arr = np.asarray(delete_mask, dtype=bool)
    n_verts = int(verts_arr.shape[0])
    if mask_arr.shape != (n_verts,):
        raise ValueError(
            f"delete_mask shape {mask_arr.shape} does not match vertex count {n_verts}"
        )

    _check_cancel()
    _report(0.05, "Filtering mesh triangles...")
    keep_tri = ~np.any(mask_arr[tris_arr], axis=1)
    if not np.any(keep_tri):
        raise ValueError(
            "Cannot delete the entire mesh. Reduce Spread Selection or pick a smaller area."
        )

    kept_tris = tris_arr[keep_tri]
    deleted_tris = tris_arr[~keep_tri]

    _check_cancel()
    _report(0.25, "Detecting newly opened boundary loops...")
    bnd_u, bnd_v = _find_new_boundary_half_edges(kept_tris, deleted_tris, n_verts)
    raw_boundary_verts = (
        np.unique(np.concatenate([bnd_u, bnd_v])).astype(np.int32)
        if len(bnd_u) > 0
        else np.zeros((0,), dtype=np.int32)
    )

    extra_verts: list[np.ndarray] = []
    cap_tris_list: list[tuple[int, int, int]] = []
    raw_cap_verts: list[int] = []
    holes_capped = 0

    if cap_holes and len(bnd_u) > 0:
        _check_cancel()
        _report(0.50, "Capping cut openings for watertightness...")
        loops = _trace_closed_boundary_loops(bnd_u, bnd_v)
        for loop in loops:
            k = len(loop)
            if k < 3:
                continue
            if k == 3:
                # Reverse kept boundary edge winding L[0]->L[1]->L[2] so cap is manifold & outward
                cap_tris_list.append((loop[2], loop[1], loop[0]))
                holes_capped += 1
            else:
                center = np.mean(verts_arr[loop], axis=0, dtype=np.float64).astype(np.float32)
                c_idx = n_verts + len(extra_verts)
                extra_verts.append(center)
                raw_cap_verts.append(c_idx)
                for i in range(k):
                    a = loop[i]
                    b = loop[(i + 1) % k]
                    # Cap edge (b -> a) pairs with kept boundary edge (a -> b)
                    cap_tris_list.append((c_idx, b, a))
                holes_capped += 1

    _check_cancel()
    _report(0.75, "Compacting surviving vertices...")
    if extra_verts:
        all_verts = np.vstack([verts_arr, np.asarray(extra_verts, dtype=np.float32)])
    else:
        all_verts = verts_arr

    if cap_tris_list:
        all_tris = np.vstack([kept_tris, np.asarray(cap_tris_list, dtype=np.int32)])
    else:
        all_tris = kept_tris

    used_verts = np.unique(all_tris)
    compact_map = np.full(all_verts.shape[0], -1, dtype=np.int32)
    compact_map[used_verts] = np.arange(len(used_verts), dtype=np.int32)

    new_verts = np.ascontiguousarray(all_verts[used_verts], dtype=np.float32)
    new_tris = np.ascontiguousarray(compact_map[all_tris], dtype=np.int32)
    old_to_new = compact_map[:n_verts].copy()

    if raw_cap_verts:
        mapped_caps = compact_map[np.asarray(raw_cap_verts, dtype=np.int32)]
        cap_vert_indices = np.ascontiguousarray(mapped_caps[mapped_caps >= 0], dtype=np.int32)
    else:
        cap_vert_indices = np.zeros((0,), dtype=np.int32)

    if len(raw_boundary_verts) > 0:
        mapped_bnd = compact_map[raw_boundary_verts]
        boundary_vert_indices = np.ascontiguousarray(mapped_bnd[mapped_bnd >= 0], dtype=np.int32)
    else:
        boundary_vert_indices = np.zeros((0,), dtype=np.int32)

    _report(1.0, "Deletion complete")
    return DeleteRegionResult(
        verts=new_verts,
        tris=new_tris,
        old_to_new=old_to_new,
        deleted_vert_count=int(np.sum(old_to_new < 0)),
        deleted_tri_count=int(np.sum(~keep_tri)),
        holes_capped=int(holes_capped),
        cap_vert_indices=cap_vert_indices,
        boundary_vert_indices=boundary_vert_indices,
    )


def remap_region_seeds(seeds: list[int], old_to_new: np.ndarray) -> list[int]:
    """Remap seed vertex indices through ``old_to_new``, dropping removed vertices."""
    if not seeds or old_to_new.shape[0] == 0:
        return []
    n_old = int(old_to_new.shape[0])
    mapped: set[int] = set()
    for s in seeds:
        idx = int(s)
        if 0 <= idx < n_old:
            new_idx = int(old_to_new[idx])
            if new_idx >= 0:
                mapped.add(new_idx)
    return sorted(mapped)


def remap_selection_history(
    history: list[dict[str, object]],
    old_to_new: np.ndarray,
) -> list[dict[str, object]]:
    """Remap click/seed selection history vertex indices through ``old_to_new``."""
    if not history or old_to_new.shape[0] == 0:
        return []
    n_old = int(old_to_new.shape[0])
    remapped: list[dict[str, object]] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        op = str(entry.get("op", "")).upper().strip()
        if op == "SEED_SET":
            verts = remap_region_seeds(
                [int(v) for v in entry.get("vertices", ())],  # type: ignore[union-attr]
                old_to_new,
            )
            if verts:
                remapped.append({"op": "SEED_SET", "vertices": verts})
        elif op in {"ADD", "REMOVE"}:
            v = int(entry.get("vertex", -1))  # type: ignore[arg-type]
            if 0 <= v < n_old:
                new_v = int(old_to_new[v])
                if new_v >= 0:
                    updated = dict(entry)
                    updated["vertex"] = new_v
                    remapped.append(updated)
    return remapped


def apply_mesh_arrays_to_object(obj, verts: np.ndarray, tris: np.ndarray) -> None:
    """Replace ``obj.data`` geometry cleanly from ``(verts, tris)`` arrays on main thread."""
    if obj.data.shape_keys is not None:
        obj.shape_key_clear()

    mesh = obj.data
    ca = mesh.color_attributes.get("PG_ThicknessHeatmap")
    if ca is not None:
        mesh.color_attributes.remove(ca)
    mesh.clear_geometry()

    n_verts = int(verts.shape[0])
    n_tris = int(tris.shape[0])
    if n_verts > 0:
        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set(
            "co", np.ascontiguousarray(verts, dtype=np.float32).ravel()
        )
    if n_tris > 0:
        n_loops = n_tris * 3
        mesh.loops.add(n_loops)
        mesh.loops.foreach_set(
            "vertex_index", np.ascontiguousarray(tris, dtype=np.int32).ravel()
        )
        mesh.polygons.add(n_tris)
        mesh.polygons.foreach_set(
            "loop_start", np.arange(0, n_loops, 3, dtype=np.int32)
        )
        mesh.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))

    mesh.update(calc_edges=True)


def run_delete_highlighted_worker(
    payload: DeleteHighlightedPayload,
    *,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> DeleteHighlightedOutput:
    """Compute deleted mesh, cap holes, rebuild BVH, and incrementally update analysis."""

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Deletion cancelled")

    _check_cancel()
    if payload.graph is not None:
        graph = payload.graph
        _report(0.15, "Using cached mesh graph...")
    else:
        _report(0.02, "Building mesh adjacency graph...")
        graph = build_mesh_graph(
            payload.verts, payload.tris, local_to_mm=payload.local_to_mm, normals=None
        )
        _report(0.15, "Mesh graph built")

    _check_cancel()
    _report(0.18, "Resolving highlighted region...")
    n_old_verts = int(graph.verts.shape[0])
    max_radius = float(payload.spread_mm) + float(payload.falloff_mm)
    dists = compute_geodesic_distances(
        graph,
        payload.seeds,
        max_radius_mm=max_radius,
        crease_stop_enabled=payload.crease_stop_enabled,
        crease_angle_deg=payload.crease_angle_deg,
        cancel_event=cancel_event,
    )
    weights = compute_falloff_weights(dists, payload.spread_mm, payload.falloff_mm)
    if payload.thicken_threshold_enabled and payload.old_thickness_mm is not None:
        elig = compute_thickness_eligibility(
            payload.old_thickness_mm,
            float(payload.thicken_threshold_mm),
            True,
        )
        delete_mask = (weights * elig) >= 0.5
        if not np.any(delete_mask):
            raise ValueError(
                "No highlighted vertices fall below the current Max Thickness threshold."
            )
    else:
        delete_mask = weights >= 0.5
        for s in payload.seeds:
            idx = int(s)
            if 0 <= idx < n_old_verts:
                delete_mask[idx] = True

    _check_cancel()
    del_res = delete_vertices_and_cap_holes(
        graph.verts,
        graph.tris,
        delete_mask,
        cap_holes=payload.cap_holes,
        cancel_event=cancel_event,
        progress_cb=(
            (lambda f, m: _report(0.30 + 0.25 * f, m)) if progress_cb is not None else None
        ),
    )

    _check_cancel()
    _report(0.58, "Rebuilding adjacency graph after deletion...")
    new_graph = build_mesh_graph(
        del_res.verts, del_res.tris, local_to_mm=payload.local_to_mm, normals=None
    )

    _check_cancel()
    _report(0.72, "Rebuilding BVH acceleration tree...")
    new_bvh = build_bvh_from_arrays(new_graph.verts, new_graph.tris)

    new_thickness: np.ndarray | None = None
    new_support_risk: np.ndarray | None = None
    new_overhang: np.ndarray | None = None
    new_ao: np.ndarray | None = None
    new_outward_mask: np.ndarray | None = None

    if payload.old_thickness_mm is not None:
        _check_cancel()
        _report(0.84, "Updating local wall-thickness near cut...")
        n_new = int(new_graph.verts.shape[0])
        new_thickness = np.full(
            n_new, max(float(payload.safe_mm) * 2.0, 2.0), dtype=np.float32
        )
        kept_old_mask = del_res.old_to_new >= 0
        kept_new_idx = del_res.old_to_new[kept_old_mask]
        new_thickness[kept_new_idx] = payload.old_thickness_mm[kept_old_mask]

        if payload.old_ao_openness is not None:
            new_ao = np.ones(n_new, dtype=np.float32)
            new_ao[kept_new_idx] = payload.old_ao_openness[kept_old_mask]
        if payload.old_outward_hit_mask is not None:
            new_outward_mask = np.zeros(n_new, dtype=bool)
            new_outward_mask[kept_new_idx] = payload.old_outward_hit_mask[kept_old_mask]

        recast_parts: list[np.ndarray] = []
        if len(del_res.cap_vert_indices) > 0:
            recast_parts.append(del_res.cap_vert_indices)
        if len(del_res.boundary_vert_indices) > 0:
            recast_parts.append(del_res.boundary_vert_indices)
        if recast_parts and new_bvh is not None:
            recast_idx = np.unique(np.concatenate(recast_parts))
            max_dist_mm = max(float(payload.safe_mm) * 5.0, 5.0)
            recast_thick = estimate_wall_thickness(
                new_graph.verts[recast_idx],
                new_graph.normals[recast_idx],
                local_to_mm=new_graph.local_to_mm,
                max_dist_mm=max_dist_mm,
                raycast_fn=lambda ro, rd, md, **kw: raycast_bvh_blender(
                    new_bvh, ro, rd, md, **kw
                ),
                cancel_event=cancel_event,
            )
            new_thickness[recast_idx] = recast_thick

            if new_ao is not None:
                recast_ao = compute_outward_openness(
                    new_graph.verts[recast_idx],
                    new_graph.normals[recast_idx],
                    local_to_mm=new_graph.local_to_mm,
                    max_dist_mm=max(float(payload.safe_mm) * 10.0, 15.0),
                    raycast_fn=lambda ro, rd, md, **kw: raycast_bvh_blender(
                        new_bvh, ro, rd, md, **kw
                    ),
                    cancel_event=cancel_event,
                )
                new_ao[recast_idx] = recast_ao
                if new_outward_mask is not None:
                    new_outward_mask[recast_idx] = recast_ao < 0.6

        world_normals = _local_normals_to_world_mat3(
            payload.world_normal_mat3, new_graph.normals
        )
        new_support_risk, new_overhang = compute_support_risk(
            new_thickness,
            world_normals,
            danger_mm=payload.danger_mm,
            safe_mm=payload.safe_mm,
            overhang_angle_deg=payload.overhang_angle_deg,
        )

    cache_entry = CachedMeshEntry(
        topology_sig=(0, 0, 0, 0, 0.0),
        graph=new_graph,
        bvh_tree=new_bvh,
        thickness_mm=new_thickness,
        support_risk=new_support_risk,
        overhang_factor=new_overhang,
        outward_hit_mask=new_outward_mask,
        ao_openness=new_ao,
        world_normal_mat3=payload.world_normal_mat3.copy(),
    )
    _report(1.0, "Deleted highlighted area")
    return DeleteHighlightedOutput(delete_result=del_res, cache_entry=cache_entry)


__all__: list[str] = [
    "DeleteHighlightedOutput",
    "DeleteHighlightedPayload",
    "DeleteRegionResult",
    "apply_mesh_arrays_to_object",
    "delete_vertices_and_cap_holes",
    "remap_region_seeds",
    "run_delete_highlighted_worker",
]
