"""Pure-Python unit tests for BackgroundJob, JobRegistry, and cancellation hooks."""

from __future__ import annotations

import struct
import threading
import time

import numpy as np
import pytest

from printguard.core.async_jobs import BackgroundJob, JobCancelled, JobRegistry
from printguard.core.deform import RegionParams, evaluate_region_stack
from printguard.core.finalize import audit_manifold_from_arrays, write_binary_stl_file
from printguard.core.geodesic import compute_geodesic_distances
from printguard.core.mesh_cache import build_mesh_graph


def test_background_job_progress_and_result():
    """BackgroundJob executes off the main thread, tracks progress, and returns result."""
    seen_thread_ids: list[int] = []
    main_tid = threading.get_ident()

    def _worker(progress_cb, cancel_event):
        seen_thread_ids.append(threading.get_ident())
        progress_cb(0.25, "Quarter")
        time.sleep(0.01)
        progress_cb(0.75, "Three Quarters")
        assert not cancel_event.is_set()
        return {"answer": 42}

    job = BackgroundJob("TestWork", _worker).start()
    job.join(timeout=2.0)

    assert job.is_done()
    assert not job.is_cancelled
    assert job.error is None
    assert job.result == {"answer": 42}
    prog, _ = job.get_state()
    assert prog == 1.0
    assert seen_thread_ids and seen_thread_ids[0] != main_tid


def test_background_job_cancellation():
    """BackgroundJob.cancel() signals cancel_event and marks the job cancelled."""
    started = threading.Event()

    def _worker(progress_cb, cancel_event):
        started.set()
        for step in range(200):
            if cancel_event.is_set():
                raise JobCancelled("stopped")
            progress_cb(step / 200.0, "Looping")
            time.sleep(0.005)
        return "should_not_finish"

    job = BackgroundJob("CancelTest", _worker).start()
    assert started.wait(timeout=1.0)
    job.cancel()
    job.join(timeout=2.0)

    assert job.is_done()
    assert job.is_cancelled
    assert job.error is None
    assert job.result is None


def test_background_job_captures_error():
    """Worker exceptions are captured cleanly on job.error without crashing the thread."""

    def _worker(progress_cb, cancel_event):
        raise ValueError("boom")

    job = BackgroundJob("ErrTest", _worker).start()
    job.join(timeout=2.0)

    assert job.is_done()
    assert not job.is_cancelled
    assert isinstance(job.error, ValueError)
    assert "boom" in str(job.error)


def test_job_registry_modal_exclusion_and_stack_generation_cancel():
    """JobRegistry prevents concurrent modal jobs and cancels superseded stack jobs."""
    reg = JobRegistry()
    gate = threading.Event()

    j1 = BackgroundJob("Modal1", lambda pcb, cev: gate.wait(timeout=1.0)).start()
    assert reg.try_acquire_modal(j1)
    assert reg.has_active_modal()

    j2 = BackgroundJob("Modal2", lambda pcb, cev: None)
    assert not reg.try_acquire_modal(j2)

    busy, status, _ = reg.get_status_banner()
    assert busy and "Modal1" in status

    gate.set()
    j1.join(timeout=1.0)
    reg.release_modal(j1)
    assert not reg.has_active_modal()

    # Stack job generation tracking cancels older in-flight jobs
    s_gate = threading.Event()
    s1 = BackgroundJob("Stack1", lambda pcb, cev: s_gate.wait(timeout=1.0))
    g1 = reg.register_stack_job(101, s1)
    s1.start()

    s2 = BackgroundJob("Stack2", lambda pcb, cev: 99)
    g2 = reg.register_stack_job(101, s2)
    assert s1.is_cancelled
    assert not reg.is_latest_stack_gen(101, g1)
    assert reg.is_latest_stack_gen(101, g2)

    s2.start()
    s2.join(timeout=1.0)
    s_gate.set()
    s1.join(timeout=1.0)
    reg.cancel_all()


def test_geodesic_and_stack_respect_cancel_event():
    """Pre-set cancel_event aborts evaluate_region_stack cleanly via JobCancelled."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    graph = build_mesh_graph(verts, tris, local_to_mm=1.0)
    thickness = np.full(4, 0.4, dtype=np.float32)
    reg = RegionParams(name="R", seed_vertices=[0], spread_mm=5.0, falloff_mm=1.0)

    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCancelled):
        evaluate_region_stack(graph, thickness, [reg], cancel_event=ev)

    # Non-cancelled geodesic completes normally
    dists = compute_geodesic_distances(
        graph, [0], max_radius_mm=5.0, cancel_event=threading.Event()
    )
    assert np.all(np.isfinite(dists))


def test_job_registry_cancel_stack_job():
    """JobRegistry.cancel_stack_job cancels and removes an active stack job."""
    reg = JobRegistry()
    gate = threading.Event()
    job = BackgroundJob("Stack", lambda pcb, cev: gate.wait(timeout=1.0))
    reg.register_stack_job(555, job)
    job.start()

    reg.cancel_stack_job(555)
    assert job.is_cancelled
    gate.set()
    job.join(timeout=1.0)


def test_audit_manifold_from_arrays_watertight_open_and_cancel():
    """audit_manifold_from_arrays validates watertight cube, open sheet, and cancellation."""
    cube_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    cube_tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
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
    rep_ok = audit_manifold_from_arrays(cube_verts, cube_tris, None, local_to_mm=2.0)
    assert rep_ok.is_watertight
    assert rep_ok.non_manifold_edges == 0
    assert rep_ok.boundary_edges == 0
    assert rep_ok.loose_islands == 0
    assert np.isclose(rep_ok.volume_mm3, 8.0, atol=1e-4)

    # Open sheet has boundary edges and is not watertight
    sheet_rep = audit_manifold_from_arrays(cube_verts[:4], cube_tris[:2], None, local_to_mm=1.0)
    assert not sheet_rep.is_watertight
    assert sheet_rep.boundary_edges == 4

    # Inconsistent winding on one triangle creates a non-manifold edge
    bad_tris = cube_tris.copy()
    bad_tris[0] = [0, 1, 2]
    bad_rep = audit_manifold_from_arrays(cube_verts, bad_tris, None, local_to_mm=1.0)
    assert not bad_rep.is_watertight
    assert bad_rep.non_manifold_edges > 0

    # Pre-set cancel_event raises JobCancelled
    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCancelled):
        audit_manifold_from_arrays(cube_verts, cube_tris, None, cancel_event=ev)


def test_write_binary_stl_file_format_and_bounds(tmp_path):
    """write_binary_stl_file produces a valid binary STL with exact byte layout."""
    verts_mm = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    stl_path = tmp_path / "tetra.stl"
    write_binary_stl_file(str(stl_path), verts_mm, tris)

    data = stl_path.read_bytes()
    assert len(data) == 84 + 50 * len(tris)
    tri_count = struct.unpack("<I", data[80:84])[0]
    assert tri_count == len(tris)
    # First triangle vertices sit at bytes 96..132 (after 84-byte header + 12-byte normal)
    v0 = struct.unpack("<3f", data[96:108])
    v1 = struct.unpack("<3f", data[108:120])
    v2 = struct.unpack("<3f", data[120:132])
    assert np.allclose(v0, [0.0, 0.0, 0.0])
    assert np.allclose(v1, [0.0, 20.0, 0.0])
    assert np.allclose(v2, [10.0, 0.0, 0.0])


def test_audit_all_degenerate_triangles_volume_scale_and_3mf_xml(tmp_path):
    """All-degenerate tris don't crash, volume_scale_mm3 works, and 3MF XML escapes names."""
    import zipfile
    from xml.etree import ElementTree as ET

    from printguard.core.finalize import write_3mf_file

    # 1. All-degenerate (0, 0, 0) triangles
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    degen_tris = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    rep = audit_manifold_from_arrays(verts, degen_tris, None, local_to_mm=1.0)
    assert not rep.is_watertight
    assert rep.zero_area_faces == 2

    # 2. Explicit volume_scale_mm3 overrides isotropic local_to_mm**3
    cube_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    cube_tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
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
    rep_scaled = audit_manifold_from_arrays(
        cube_verts, cube_tris, None, local_to_mm=2.0, volume_scale_mm3=6.0
    )
    assert rep_scaled.is_watertight
    assert np.isclose(rep_scaled.volume_mm3, 6.0, atol=1e-4)

    # 3. 3MF XML serialization handles special XML characters and parses cleanly
    out_3mf = tmp_path / "special.3mf"
    verts_mm = cube_verts * 10.0
    write_3mf_file(str(out_3mf), verts_mm, cube_tris, model_name='Blade <"Test"> & Co')
    with zipfile.ZipFile(out_3mf, "r") as zf:
        model_bytes = zf.read("3D/3dmodel.model")
    root = ET.fromstring(model_bytes)
    assert root.attrib["unit"] == "millimeter"
    ns = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
    obj_el = root.find(f".//{ns}object")
    assert obj_el is not None
    assert obj_el.attrib["name"] == 'Blade <"Test"> & Co'
    v_els = root.findall(f".//{ns}vertex")
    t_els = root.findall(f".//{ns}triangle")
    assert len(v_els) == 8 and len(t_els) == 12


def test_yield_to_main_thread_and_bfs_cancellation():
    """yield_to_main_thread is a no-op on main thread, sleeps on workers, and BFS cancels."""
    from printguard.core.async_jobs import yield_to_main_thread

    # 1. On main thread: never sleeps and returns timestamp unchanged
    marker = 123.456
    assert yield_to_main_thread(marker, interval_sec=0.0, sleep_sec=0.01) == marker

    # 2. On background thread: advances timestamp after interval_sec
    bg_result: list[tuple[float, float]] = []

    def _bg():
        stale = time.perf_counter() - 1.0
        updated = yield_to_main_thread(stale, interval_sec=0.01, sleep_sec=0.005)
        bg_result.append((stale, updated))

    th = threading.Thread(target=_bg)
    th.start()
    th.join(timeout=2.0)
    assert len(bg_result) == 1
    assert bg_result[0][1] > bg_result[0][0]

    # 3. audit_manifold_from_arrays cancels mid-BFS when cancel_event triggers during component walk
    # Build >8192 vertices in one chain of triangles so BFS hits the (bfs_pops & 8191) check
    n_seg = 9000
    xs = np.repeat(np.arange(n_seg + 1, dtype=np.float32), 2)
    ys = np.tile(np.array([0.0, 1.0], dtype=np.float32), n_seg + 1)
    zs = np.zeros_like(xs)
    verts = np.column_stack([xs, ys, zs])
    tris = []
    for i in range(n_seg):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        tris.append([a, c, b])
        tris.append([b, c, d])
    tris_arr = np.asarray(tris, dtype=np.int32)

    ev = threading.Event()
    calls = [0]

    def _pcb(frac: float, _msg: str) -> None:
        calls[0] += 1
        if frac >= 0.70:
            ev.set()

    with pytest.raises(JobCancelled):
        audit_manifold_from_arrays(verts, tris_arr, None, progress_cb=_pcb, cancel_event=ev)
    assert ev.is_set() and calls[0] >= 1
