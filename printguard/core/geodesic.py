"""Surface-crawling geodesic distance, crease-aware flood fill, and smoothstep falloff."""

from __future__ import annotations

import heapq
import threading
import time
from collections import deque
from collections.abc import Iterable
from typing import Any

import numpy as np

from .async_jobs import JobCancelled
from .diagnostics import SelectionGeodesicReport
from .mesh_cache import MeshGraph

DEFAULT_FLOOD_MAX_VERTS = 20000


def compute_geodesic_distances(
    graph: MeshGraph,
    seed_vertices: Iterable[int],
    max_radius_mm: float,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 45.0,
    stats_out: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Compute shortest surface-crawling geodesic distances (mm) from ``seed_vertices``.

    Uses Dijkstra over the CSR mesh adjacency graph up to ``max_radius_mm`` so
    disconnected nearby parts (e.g., an arm or cape behind a sword) are never
    crossed. When ``crease_stop_enabled`` is True, propagation blocks across edges
    and vertices exceeding ``crease_angle_deg`` while permitting smooth curves.
    """
    t0 = time.perf_counter()
    n_verts = graph.verts.shape[0]
    dists = np.full(n_verts, np.inf, dtype=np.float32)

    valid_seeds = [int(s) for s in seed_vertices if 0 <= int(s) < n_verts]
    if n_verts == 0 or not valid_seeds:
        if stats_out is not None:
            stats_out["blocked_edges"] = 0
            stats_out["exec_time_ms"] = (time.perf_counter() - t0) * 1000.0
        return dists

    max_rad = max(float(max_radius_mm), 0.0)
    indptr = graph.indptr
    indices = graph.indices
    edge_lens = graph.edge_lengths_mm
    edge_dih = graph.edge_dihedral_deg
    normals = graph.normals
    is_crease = graph.vertex_max_dihedral_deg >= float(crease_angle_deg)
    cos_thresh = float(np.cos(np.deg2rad(float(crease_angle_deg))))

    seed_set = set(valid_seeds)
    heap: list[tuple[float, int]] = []
    arrival_normals = np.zeros((n_verts, 3), dtype=np.float32)
    crease_guarded_seeds: set[int] = set()
    crease_lim_deg = float(crease_angle_deg)

    for s in seed_set:
        dists[s] = 0.0
        an = normals[s]
        if crease_stop_enabled and bool(is_crease[s]):
            sx = 0.0
            sy = 0.0
            sz = 0.0
            for ei in range(int(indptr[s]), int(indptr[s + 1])):
                if float(edge_dih[ei]) >= crease_lim_deg:
                    continue
                nbr = int(indices[ei])
                if nbr in seed_set and not bool(is_crease[nbr]):
                    sx += float(normals[nbr, 0])
                    sy += float(normals[nbr, 1])
                    sz += float(normals[nbr, 2])
            n_len = float(np.sqrt(sx * sx + sy * sy + sz * sz))
            if n_len > 1e-4:
                an = np.array([sx / n_len, sy / n_len, sz / n_len], dtype=np.float32)
                crease_guarded_seeds.add(s)
        arrival_normals[s] = an
        heapq.heappush(heap, (0.0, s))

    blocked_pairs: set[tuple[int, int]] = set()

    if max_rad <= 0.0:
        if stats_out is not None:
            stats_out["blocked_edges"] = 0
            stats_out["exec_time_ms"] = (time.perf_counter() - t0) * 1000.0
        return dists

    pops = 0
    while heap:
        pops += 1
        if cancel_event is not None and (pops & 4095) == 0:
            if cancel_event.is_set():
                raise JobCancelled("Geodesic spread cancelled")
            time.sleep(0)
        d_u, u = heapq.heappop(heap)
        if d_u > float(dists[u]) + 1e-6:
            continue
        if d_u > max_rad:
            break

        u_is_crease = bool(is_crease[u]) and ((u not in seed_set) or (u in crease_guarded_seeds))
        an_x = float(arrival_normals[u, 0])
        an_y = float(arrival_normals[u, 1])
        an_z = float(arrival_normals[u, 2])
        u_nx = float(normals[u, 0])
        u_ny = float(normals[u, 1])
        u_nz = float(normals[u, 2])

        start = int(indptr[u])
        end = int(indptr[u + 1])
        for ei in range(start, end):
            v = int(indices[ei])
            if crease_stop_enabled and float(edge_dih[ei]) >= float(crease_angle_deg):
                blocked_pairs.add((u, v) if u < v else (v, u))
                continue

            if crease_stop_enabled and u_is_crease:
                dot_v = (
                    an_x * float(normals[v, 0])
                    + an_y * float(normals[v, 1])
                    + an_z * float(normals[v, 2])
                )
                if dot_v <= cos_thresh:
                    blocked_pairs.add((u, v) if u < v else (v, u))
                    continue

            nd = d_u + float(edge_lens[ei])
            if nd > max_rad:
                continue
            if nd < float(dists[v]):
                dists[v] = nd
                if crease_stop_enabled:
                    if u_is_crease:
                        arrival_normals[v, 0] = an_x
                        arrival_normals[v, 1] = an_y
                        arrival_normals[v, 2] = an_z
                    else:
                        arrival_normals[v, 0] = u_nx
                        arrival_normals[v, 1] = u_ny
                        arrival_normals[v, 2] = u_nz
                heapq.heappush(heap, (nd, v))

    if stats_out is not None:
        stats_out["blocked_edges"] = len(blocked_pairs)
        stats_out["exec_time_ms"] = (time.perf_counter() - t0) * 1000.0

    return dists


def compute_falloff_weights(
    distances_mm: np.ndarray,
    spread_mm: float,
    falloff_mm: float,
) -> np.ndarray:
    """Compute smoothstep feather weights in ``[0, 1]`` from geodesic distances."""
    if distances_mm.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    spread = max(float(spread_mm), 0.0)
    falloff = max(float(falloff_mm), 0.0)

    if falloff <= 1e-6:
        weights = np.where(distances_mm <= spread + 1e-6, 1.0, 0.0).astype(np.float32)
        return weights

    t = np.clip((spread + falloff - distances_mm) / falloff, 0.0, 1.0)
    weights = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    weights = np.where(distances_mm <= spread, 1.0, weights)
    weights = np.where(np.isfinite(distances_mm), weights, 0.0)
    return np.clip(weights, 0.0, 1.0).astype(np.float32)


def flood_thin_region(
    graph: MeshGraph,
    start_vertex: int,
    thickness_mm: np.ndarray,
    threshold_mm: float,
    max_radius_mm: float = 50.0,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 45.0,
    max_verts: int = DEFAULT_FLOOD_MAX_VERTS,
    stats_out: dict[str, int] | None = None,
) -> list[int]:
    """Flood-fill connected thin vertices (< ``threshold_mm``) from ``start_vertex``."""
    stop_thick = 0
    stop_crease = 0
    stop_cap = 0

    n_verts = graph.verts.shape[0]
    if n_verts == 0 or start_vertex < 0 or start_vertex >= n_verts:
        if stats_out is not None:
            stats_out.update(
                {
                    "flooded_count": 0,
                    "stop_thickness_exceeded": 0,
                    "stop_crease_blocked": 0,
                    "stop_cap_reached": 0,
                }
            )
        return []
    if float(thickness_mm[start_vertex]) >= float(threshold_mm):
        if stats_out is not None:
            stats_out.update(
                {
                    "flooded_count": 1,
                    "stop_thickness_exceeded": 1,
                    "stop_crease_blocked": 0,
                    "stop_cap_reached": 0,
                }
            )
        return [int(start_vertex)]

    indptr = graph.indptr
    indices = graph.indices
    edge_lens = graph.edge_lengths_mm
    edge_dih = graph.edge_dihedral_deg
    normals = graph.normals
    is_crease = graph.vertex_max_dihedral_deg >= float(crease_angle_deg)
    cos_thresh = float(np.cos(np.deg2rad(float(crease_angle_deg))))
    vert_cap = max(1, int(max_verts))

    visited = np.zeros(n_verts, dtype=bool)
    visited[start_vertex] = True
    dist_est = np.full(n_verts, np.inf, dtype=np.float32)
    dist_est[start_vertex] = 0.0

    arrival_normals = np.zeros((n_verts, 3), dtype=np.float32)
    arrival_normals[start_vertex] = normals[start_vertex]

    queue: deque[int] = deque([int(start_vertex)])
    result: list[int] = [int(start_vertex)]

    while queue:
        if len(result) >= vert_cap:
            stop_cap += 1
            break
        u = queue.popleft()
        d_u = float(dist_est[u])
        u_is_crease = bool(is_crease[u]) and (u != start_vertex)

        for ei in range(int(indptr[u]), int(indptr[u + 1])):
            v = int(indices[ei])
            if visited[v]:
                continue
            if crease_stop_enabled and float(edge_dih[ei]) >= float(crease_angle_deg):
                stop_crease += 1
                continue
            if float(thickness_mm[v]) >= float(threshold_mm):
                stop_thick += 1
                continue
            nd = d_u + float(edge_lens[ei])
            if nd > max_radius_mm:
                stop_cap += 1
                continue
            if crease_stop_enabled and u_is_crease:
                dot_v = float(np.dot(arrival_normals[u], normals[v]))
                if dot_v <= cos_thresh:
                    stop_crease += 1
                    continue

            if len(result) >= vert_cap:
                stop_cap += 1
                break

            visited[v] = True
            dist_est[v] = nd
            arrival_normals[v] = arrival_normals[u] if u_is_crease else normals[u]
            queue.append(v)
            result.append(v)

    if stats_out is not None:
        stats_out.update(
            {
                "flooded_count": len(result),
                "stop_thickness_exceeded": stop_thick,
                "stop_crease_blocked": stop_crease,
                "stop_cap_reached": stop_cap,
            }
        )

    return result


def evaluate_selection_history(
    graph: MeshGraph,
    thickness_mm: np.ndarray | None,
    history: list[dict[str, Any]],
    *,
    spread_mm: float,
    falloff_mm: float,
    crease_stop_enabled: bool = False,
    crease_angle_deg: float = 55.0,
    danger_mm: float = 0.7,
    safe_mm: float = 1.1,
    thicken_threshold_enabled: bool = False,
    thicken_threshold_mm: float = 0.7,
    stats_out: dict[str, int] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[int]:
    """Replay a region's ordered click/seed history under current Selection & Feather rules."""
    n_verts = graph.verts.shape[0]
    if n_verts == 0 or not history:
        if stats_out is not None:
            stats_out.update(
                {
                    "flooded_count": 0,
                    "stop_thickness_exceeded": 0,
                    "stop_crease_blocked": 0,
                    "stop_cap_reached": 0,
                }
            )
        return []

    flood_rad = max(float(spread_mm) * 3.0, 25.0)
    remove_rad = max(float(spread_mm) + float(falloff_mm), 1.0)
    safe_scale = float(graph.local_to_mm)
    agg_stats = {
        "flooded_count": 0,
        "stop_thickness_exceeded": 0,
        "stop_crease_blocked": 0,
        "stop_cap_reached": 0,
    }

    def _resolve_thresh(entry: dict[str, Any]) -> float:
        if thicken_threshold_enabled:
            return float(thicken_threshold_mm)
        lim = str(entry.get("flood_limit", "DANGER")).upper().strip()
        return float(safe_mm) if lim == "SAFE" else float(danger_mm)

    seeds: set[int] = set()
    for entry in history:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("Selection history evaluation cancelled")
        if not isinstance(entry, dict):
            continue
        op = str(entry.get("op", "")).upper().strip()

        if op == "SEED_SET":
            for raw_v in entry.get("vertices", ()):
                iv = int(raw_v)
                if 0 <= iv < n_verts:
                    seeds.add(iv)
            continue

        if op not in {"ADD", "REMOVE"}:
            continue

        v = int(entry.get("vertex", -1))
        if not (0 <= v < n_verts):
            continue

        use_smart = bool(entry.get("smart_click", False)) and thickness_mm is not None
        if op == "ADD":
            if use_smart:
                step_stats: dict[str, int] = {}
                flooded = flood_thin_region(
                    graph,
                    v,
                    thickness_mm,  # type: ignore[arg-type]
                    threshold_mm=_resolve_thresh(entry),
                    max_radius_mm=flood_rad,
                    crease_stop_enabled=bool(crease_stop_enabled),
                    crease_angle_deg=float(crease_angle_deg),
                    stats_out=step_stats,
                )
                seeds.update(int(x) for x in flooded)
                for k in agg_stats:
                    agg_stats[k] += int(step_stats.get(k, 0))
            else:
                seeds.add(v)
        else:
            if not seeds:
                continue
            to_remove: set[int] = {v}
            if use_smart:
                flooded = flood_thin_region(
                    graph,
                    v,
                    thickness_mm,  # type: ignore[arg-type]
                    threshold_mm=_resolve_thresh(entry),
                    max_radius_mm=flood_rad,
                    crease_stop_enabled=bool(crease_stop_enabled),
                    crease_angle_deg=float(crease_angle_deg),
                )
                to_remove.update(int(x) for x in flooded)

            if seeds - to_remove:
                dists = compute_geodesic_distances(
                    graph,
                    [v],
                    max_radius_mm=remove_rad,
                    crease_stop_enabled=bool(crease_stop_enabled),
                    crease_angle_deg=float(crease_angle_deg),
                    cancel_event=cancel_event,
                )
                to_remove.update(int(x) for x in np.flatnonzero(dists <= remove_rad).tolist())

            remaining = seeds - to_remove
            if len(remaining) == len(seeds):
                ordered_seeds = sorted(seeds)
                seed_pts = graph.verts[np.array(ordered_seeds, dtype=np.int32)]
                sq_dists = np.sum((seed_pts - graph.verts[v]) ** 2, axis=1)
                nearest_idx = int(np.argmin(sq_dists))
                nearest_mm = float(np.sqrt(sq_dists[nearest_idx])) * safe_scale
                if nearest_mm <= remove_rad:
                    remaining.discard(ordered_seeds[nearest_idx])
            seeds = remaining

    if stats_out is not None:
        stats_out.update(agg_stats)
    return sorted(seeds)


def build_selection_geodesic_report(
    graph: MeshGraph,
    region_name: str,
    seed_count: int,
    distances_mm: np.ndarray,
    weights: np.ndarray,
    *,
    spread_mm: float,
    falloff_mm: float,
    crease_stop_enabled: bool,
    crease_angle_deg: float,
    blocked_edges: int = 0,
    exec_time_ms: float = 0.0,
    smart_click_stats: dict[str, int] | None = None,
) -> SelectionGeodesicReport:
    """Build a structured SelectionGeodesicReport with boundary dihedral percentiles."""
    n_verts = int(graph.verts.shape[0])
    sel = weights > 1e-6
    core_verts = int(np.sum(weights >= 1.0 - 1e-5))
    falloff_verts = int(np.sum(sel & (weights < 1.0 - 1e-5)))
    total_affected = int(np.sum(sel))
    affected_pct = (100.0 * total_affected / float(n_verts)) if n_verts > 0 else 0.0

    sel_finite = sel & np.isfinite(distances_mm)
    max_geo = float(np.max(distances_mm[sel_finite])) if np.any(sel_finite) else 0.0

    if graph.edge_src.shape[0] > 0 and np.any(sel):
        boundary_mask = sel[graph.edge_src] & (~sel[graph.indices])
        if np.any(boundary_mask):
            edge_d = graph.edge_dihedral_deg[boundary_mask]
            vert_d = graph.vertex_max_dihedral_deg[graph.edge_src[boundary_mask]]
            b_dih = np.maximum(edge_d, vert_d)
            p50, p75, p90, b_max = (
                float(x) for x in np.percentile(b_dih, [50.0, 75.0, 90.0, 100.0])
            )
        else:
            p50 = p75 = p90 = b_max = 0.0
    else:
        p50 = p75 = p90 = b_max = 0.0

    sc = smart_click_stats or {}
    return SelectionGeodesicReport(
        region_name=str(region_name),
        seed_count=int(seed_count),
        smart_click_used=bool(sc),
        flooded_count=int(sc.get("flooded_count", 0)),
        stop_thickness_exceeded=int(sc.get("stop_thickness_exceeded", 0)),
        stop_crease_blocked=int(sc.get("stop_crease_blocked", 0)),
        stop_cap_reached=int(sc.get("stop_cap_reached", 0)),
        spread_mm=float(spread_mm),
        falloff_mm=float(falloff_mm),
        crease_stop_enabled=bool(crease_stop_enabled),
        crease_angle_deg=float(crease_angle_deg),
        exec_time_ms=float(exec_time_ms),
        core_verts=core_verts,
        falloff_verts=falloff_verts,
        total_affected_verts=total_affected,
        mesh_vert_count=n_verts,
        affected_pct=affected_pct,
        max_geodesic_mm=max_geo,
        blocked_edges=int(blocked_edges),
        boundary_dihedral_p50=p50,
        boundary_dihedral_p75=p75,
        boundary_dihedral_p90=p90,
        boundary_dihedral_max=b_max,
    )
