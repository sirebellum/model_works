"""World-space millimeter conversion, scale normalization, and printer presets."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import bpy
    import numpy as np
except ImportError:
    bpy = None  # type: ignore[assignment]
    import numpy as np


@dataclass(frozen=True)
class PrinterPreset:
    """Printability thresholds and default remesh resolution for a 3D printer profile."""

    id: str
    name: str
    danger_mm: float
    caution_mm: float
    safe_mm: float
    overhang_angle_deg: float
    default_voxel_mm: float


PRINTER_PRESETS: dict[str, PrinterPreset] = {
    "RESIN_SLA": PrinterPreset(
        id="RESIN_SLA",
        name="Resin (SLA/MSLA)",
        danger_mm=0.7,
        caution_mm=1.1,
        safe_mm=1.1,
        overhang_angle_deg=45.0,
        default_voxel_mm=0.025,
    ),
    "FDM_04": PrinterPreset(
        id="FDM_04",
        name="FDM (0.4 mm Nozzle)",
        danger_mm=1.2,
        caution_mm=1.8,
        safe_mm=1.8,
        overhang_angle_deg=50.0,
        default_voxel_mm=0.04,
    ),
    "FDM_02": PrinterPreset(
        id="FDM_02",
        name="FDM (0.2 mm Nozzle)",
        danger_mm=0.7,
        caution_mm=1.1,
        safe_mm=1.1,
        overhang_angle_deg=50.0,
        default_voxel_mm=0.03,
    ),
}


def compute_local_to_mm(
    scale_xyz: tuple[float, float, float],
    scene_scale_length: float = 1.0,
    tolerance: float = 0.005,
) -> tuple[float, bool]:
    """Compute local-space-to-millimeter factor and detect non-uniform scale.

    Blender's default unit system uses 1.0 Blender Unit = 1.0 meter when
    ``scene.unit_settings.scale_length == 1.0``.
    """
    sx, sy, sz = (abs(float(scale_xyz[0])), abs(float(scale_xyz[1])), abs(float(scale_xyz[2])))
    mean_scale = (sx + sy + sz) / 3.0
    if mean_scale <= 1e-12:
        return 1000.0 * float(scene_scale_length), True

    max_dev = max(abs(sx - mean_scale), abs(sy - mean_scale), abs(sz - mean_scale))
    is_non_uniform = (max_dev / mean_scale) > tolerance
    local_to_mm = mean_scale * float(scene_scale_length) * 1000.0
    return local_to_mm, is_non_uniform


def get_scene_scale_length(scene) -> float:
    """Return scene unit scale_length (defaults to 1.0)."""
    if scene is None:
        return 1.0
    return float(getattr(scene.unit_settings, "scale_length", 1.0))


def get_object_local_to_mm(obj, scene) -> tuple[float, bool]:
    """Compute local-to-mm factor for a Blender object and warn on non-uniform scale."""
    scale_xyz = tuple(obj.matrix_world.to_scale())
    return compute_local_to_mm(scale_xyz, get_scene_scale_length(scene))


def compute_world_normal_mat3(obj) -> np.ndarray:
    """Return the inverse-transpose 3x3 world normal matrix, safe for singular transforms."""
    if obj is None:
        return np.eye(3, dtype=np.float32)
    mat3 = obj.matrix_world.to_3x3()
    if hasattr(mat3, "inverted_safe"):
        inv_t = mat3.inverted_safe().transposed()
    elif mat3.is_invertible:
        inv_t = mat3.inverted().transposed()
    else:
        return np.eye(3, dtype=np.float32)
    return np.array(inv_t, dtype=np.float32)


def get_object_height_mm(obj, scene) -> float:
    """Compute world-space Z height of an object in millimeters."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
        return 0.0
    mw = obj.matrix_world
    zs = (
        [(mw @ v.co)[2] for v in obj.bound_box_corners]
        if hasattr(obj, "bound_box_corners")
        else None
    )
    if zs is None:
        from mathutils import Vector

        zs = [(mw @ Vector(corner))[2] for corner in obj.bound_box]
    height_bu = max(zs) - min(zs)
    return float(height_bu * get_scene_scale_length(scene) * 1000.0)


def get_object_bbox_mm(obj, scene) -> tuple[float, float, float]:
    """Compute world-space (X, Y, Z) bounding box dimensions in millimeters."""
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
        return (0.0, 0.0, 0.0)
    from mathutils import Vector

    mw = obj.matrix_world
    corners = [mw @ Vector(corner) for corner in obj.bound_box]
    xs = [float(c.x) for c in corners]
    ys = [float(c.y) for c in corners]
    zs = [float(c.z) for c in corners]
    bu_to_mm = get_scene_scale_length(scene) * 1000.0
    return (
        (max(xs) - min(xs)) * bu_to_mm,
        (max(ys) - min(ys)) * bu_to_mm,
        (max(zs) - min(zs)) * bu_to_mm,
    )


def apply_object_scale(obj) -> bool:
    """Bake object scale into mesh vertices and shape keys without touching rotation/location.

    Returns ``True`` if non-unit scale was baked, or ``False`` if already normalized.
    """
    if obj is None or obj.type != "MESH":
        return False
    sx, sy, sz = (float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2]))
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6 and abs(sz - 1.0) < 1e-6:
        return False

    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts > 0:
        scale_arr = np.array([sx, sy, sz], dtype=np.float32)
        coords = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        coords_3d = coords.reshape((n_verts, 3)) * scale_arr
        mesh.vertices.foreach_set("co", coords_3d.ravel())

        if mesh.shape_keys is not None:
            for kb in mesh.shape_keys.key_blocks:
                sk_coords = np.empty(n_verts * 3, dtype=np.float32)
                kb.data.foreach_get("co", sk_coords)
                sk_3d = sk_coords.reshape((n_verts, 3)) * scale_arr
                kb.data.foreach_set("co", sk_3d.ravel())

        mesh.update()

    obj.scale = (1.0, 1.0, 1.0)

    if sx * sy * sz < 0.0 and n_verts > 0:
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    if bpy is not None:
        ctx = getattr(bpy, "context", None)
        vl = getattr(ctx, "view_layer", None) if ctx is not None else None
        if vl is not None:
            vl.update()
    return True


def scale_object_to_height_mm(obj, scene, target_height_mm: float) -> float:
    """Uniformly scale object so its world Z height matches ``target_height_mm``."""
    if obj is None or obj.type != "MESH" or target_height_mm <= 0.0:
        return 0.0
    apply_object_scale(obj)
    current_mm = get_object_height_mm(obj, scene)
    if current_mm <= 1e-6:
        return 0.0
    factor = float(target_height_mm) / current_mm
    obj.scale = (obj.scale[0] * factor, obj.scale[1] * factor, obj.scale[2] * factor)
    apply_object_scale(obj)
    return get_object_height_mm(obj, scene)
