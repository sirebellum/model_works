"""Self-contained headless Blender subprocess worker for PrintGuard Commit & Repair.

Invoked via:
    blender --background --factory-startup -noaudio --python-exit-code 1 \\
      --python finalize_worker.py -- \\
      <in_blend> <out_blend> <out_arrays_npz> <params_json> <out_meta_json>

Must not import ``printguard.*`` because installed Blender extensions run inside
``bl_ext.<repo>.printguard``.
"""

from __future__ import annotations

import json
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix


def _emit_progress(frac: float, msg: str) -> None:
    clamped = max(0.0, min(1.0, float(frac)))
    print(f"PG_PROGRESS:{clamped:.4f}:{msg}", flush=True)


def _signed_volume_numpy(mesh) -> float:
    mesh.calc_loop_triangles()
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.loop_triangles)
    if n_verts == 0 or n_tris == 0:
        return 0.0
    v_flat = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v_flat)
    verts = v_flat.reshape((n_verts, 3)).astype(np.float64)

    t_flat = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", t_flat)
    tris = t_flat.reshape((n_tris, 3))

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def main() -> int:
    if "--" not in sys.argv:
        raise RuntimeError("finalize_worker.py requires '--' argument separator")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) != 5:
        raise RuntimeError(f"Expected 5 args after '--', got {len(args)}")
    in_blend, out_blend, out_arrays_npz, params_json, out_meta_json = args

    with open(params_json, encoding="utf-8") as fh:
        params = json.load(fh)

    _emit_progress(0.15, "Loading mesh into background worker...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = float(params.get("scene_scale", 1.0))

    with bpy.data.libraries.load(in_blend, link=False) as (data_from, data_to):
        data_to.meshes = list(data_from.meshes)
    if not data_to.meshes:
        raise RuntimeError("No mesh datablock found in input transfer file")

    mesh = data_to.meshes[0]
    target = bpy.data.objects.new("PG_FinalizeTarget", mesh)
    scene.collection.objects.link(target)
    if "matrix_world" in params:
        target.matrix_world = Matrix(params["matrix_world"])

    view_layer = bpy.context.view_layer
    view_layer.objects.active = target
    target.select_set(True)
    view_layer.update()

    override_ctx = {
        "object": target,
        "active_object": target,
        "selected_objects": [target],
        "selected_editable_objects": [target],
    }

    remesh_time_ms = 0.0
    local_to_mm = max(float(params.get("local_to_mm", 1000.0)), 1e-6)
    voxel_remesh = bool(params.get("voxel_remesh", True))
    voxel_size_mm = float(params.get("voxel_size_mm", 0.025))
    adaptivity = float(params.get("adaptivity", 0.0))
    decimate_ratio = float(params.get("decimate_ratio", 1.0))

    if voxel_remesh and len(target.data.vertices) > 0:
        _emit_progress(0.25, "Running OpenVDB voxel remesh...")
        t_rem0 = time.perf_counter()
        voxel_local = max(voxel_size_mm / local_to_mm, 1e-6)
        target.data.remesh_voxel_size = voxel_local
        target.data.remesh_voxel_adaptivity = float(np.clip(adaptivity, 0.0, 1.0))
        target.data.use_remesh_preserve_volume = True
        with bpy.context.temp_override(**override_ctx):
            bpy.ops.object.voxel_remesh()
        remesh_time_ms = (time.perf_counter() - t_rem0) * 1000.0

    if decimate_ratio < 0.999 and len(target.data.polygons) > 4:
        _emit_progress(0.55, "Applying decimation...")
        mod = target.modifiers.new(name="PG_Decimate", type="DECIMATE")
        mod.ratio = float(np.clip(decimate_ratio, 0.05, 1.0))
        with bpy.context.temp_override(**override_ctx):
            bpy.ops.object.modifier_apply(modifier=mod.name)

    _emit_progress(0.70, "Checking outward normals...")
    mesh_out = target.data
    if _signed_volume_numpy(mesh_out) < 0.0:
        bm = bmesh.new()
        bm.from_mesh(mesh_out)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_out)
        mesh_out.update()
        bm.free()

    _emit_progress(0.75, "Saving finalized mesh...")
    if "PG_ThicknessHeatmap" in mesh_out.color_attributes:
        mesh_out.color_attributes.remove(mesh_out.color_attributes["PG_ThicknessHeatmap"])
        mesh_out.update()
    mesh_out.calc_loop_triangles()
    nv = len(mesh_out.vertices)
    ne = len(mesh_out.edges)
    nt = len(mesh_out.loop_triangles)
    face_count = len(mesh_out.polygons)

    verts_arr = np.empty(nv * 3, dtype=np.float32)
    if nv > 0:
        mesh_out.vertices.foreach_get("co", verts_arr)
    verts_3d = verts_arr.reshape((nv, 3))

    edges_arr = np.empty(ne * 2, dtype=np.int32)
    if ne > 0:
        mesh_out.edges.foreach_get("vertices", edges_arr)
    edges_2d = edges_arr.reshape((ne, 2))

    tris_arr = np.empty(nt * 3, dtype=np.int32)
    if nt > 0:
        mesh_out.loop_triangles.foreach_get("vertices", tris_arr)
    tris_2d = tris_arr.reshape((nt, 3))

    bpy.data.libraries.write(out_blend, {mesh_out}, compress=False)
    np.savez(out_arrays_npz, verts=verts_3d, tris=tris_2d, edges=edges_2d)

    with open(out_meta_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "remesh_time_ms": float(remesh_time_ms),
                "vert_count": int(nv),
                "face_count": int(face_count),
            },
            fh,
        )

    _emit_progress(0.78, "Background remesh complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
