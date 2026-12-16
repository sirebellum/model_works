"""Headless Cycles CPU artifact renderer for PrintGuard real-STL testing."""

from __future__ import annotations

import os

import bpy
import numpy as np
from mathutils import Vector

from ...viewport.overlay import write_color_attribute

_CLAY_MAT_NAME = "PG_Artifact_Clay"
_ATTR_MAT_PREFIX = "PG_Artifact_Attr_"
_CAM_NAME = "PG_Artifact_Camera"
_WORLD_NAME = "PG_Artifact_StudioWorld"


def configure_cycles_cpu(
    scene,
    render_res: int = 800,
    samples: int = 16,
) -> None:
    """Configure headless-safe Cycles CPU studio rendering."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(4, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 2

    res = max(128, int(render_res))
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.get(_WORLD_NAME)
    if world is None:
        world = bpy.data.worlds.new(_WORLD_NAME)
    world.use_nodes = True
    nt = world.node_tree
    if nt is not None:
        bg = nt.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0.82, 0.84, 0.87, 1.0)
            bg.inputs["Strength"].default_value = 0.42
    scene.world = world


def _ensure_studio_light(
    scene,
    name: str,
    location: Vector,
    target: Vector,
    energy: float,
    size: float,
):
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "LIGHT":
        light_data = bpy.data.lights.new(name=f"{name}_Data", type="AREA")
        obj = bpy.data.objects.new(name, light_data)
        scene.collection.objects.link(obj)
    obj.data.type = "AREA"
    obj.data.energy = float(energy)
    obj.data.size = float(size)
    obj.location = location
    direction = target - location
    if direction.length > 1e-8:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def ensure_studio_rig(scene, center: Vector, radius: float) -> None:
    """Place a 3-point neutral studio light rig scaled to ``(center, radius)``."""
    r = max(float(radius), 0.005)
    # Cycles area light watts scale with distance^2 (~14.6 * r^2 at 2.2r..2.4r offset)
    base_e = 24.0 * (r * r)
    _ensure_studio_light(
        scene,
        "PG_Light_Key",
        center + Vector((2.2 * r, 2.0 * r, 2.4 * r)),
        center,
        energy=base_e * 1.4,
        size=1.8 * r,
    )
    _ensure_studio_light(
        scene,
        "PG_Light_Fill",
        center + Vector((-2.4 * r, 1.6 * r, 1.0 * r)),
        center,
        energy=base_e * 0.65,
        size=2.4 * r,
    )
    _ensure_studio_light(
        scene,
        "PG_Light_Rim",
        center + Vector((-0.6 * r, -2.6 * r, 2.0 * r)),
        center,
        energy=base_e * 0.9,
        size=1.6 * r,
    )


def get_or_create_clay_material():
    """Return a clean matte warm-gray studio clay Principled BSDF material."""
    mat = bpy.data.materials.get(_CLAY_MAT_NAME)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(_CLAY_MAT_NAME)
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.72, 0.70, 0.67, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.56
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return mat


def get_or_create_attribute_material(attr_name: str):
    """Return a Cycles material reading mesh color attribute ``attr_name``."""
    mat_name = f"{_ATTR_MAT_PREFIX}{attr_name}"
    mat = bpy.data.materials.get(mat_name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attr_name

    bsdf.inputs["Roughness"].default_value = 0.65
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.12

    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def write_delta_heatmap_attribute(
    obj,
    base_verts: np.ndarray,
    deformed_verts: np.ndarray,
    local_to_mm: float,
    attr_name: str = "PG_DeltaHeatmap",
) -> float:
    """Write displacement magnitude heatmap (blue 0 mm -> yellow/red max) onto ``obj``."""
    n_verts = len(obj.data.vertices)
    if n_verts == 0 or base_verts.shape[0] != n_verts or deformed_verts.shape[0] != n_verts:
        return 0.0

    disp_mm = (
        np.linalg.norm(deformed_verts - base_verts, axis=1) * max(float(local_to_mm), 1e-6)
    ).astype(np.float32)
    max_mm = float(np.max(disp_mm)) if disp_mm.size else 0.0
    scale_max = max(max_mm, 0.25)
    t = np.clip(disp_mm / scale_max, 0.0, 1.0)

    # 3-stop ramp: 0 -> deep blue (0.14, 0.26, 0.65), 0.5 -> yellow (0.98, 0.86, 0.16), 1.0 -> red
    rgba = np.empty((n_verts, 4), dtype=np.float32)
    rgba[:, 3] = 1.0
    low = t < 0.5
    u = np.where(low, t * 2.0, (t - 0.5) * 2.0)
    rgba[:, 0] = np.where(low, 0.14 * (1.0 - u) + 0.98 * u, 0.98 * (1.0 - u) + 0.94 * u)
    rgba[:, 1] = np.where(low, 0.26 * (1.0 - u) + 0.86 * u, 0.86 * (1.0 - u) + 0.12 * u)
    rgba[:, 2] = np.where(low, 0.65 * (1.0 - u) + 0.16 * u, 0.16 * (1.0 - u) + 0.10 * u)

    write_color_attribute(obj.data, attr_name, rgba, set_active=False)
    return max_mm


def _world_bbox_corners(obj) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ Vector(c) for c in obj.bound_box]


def compute_region_closeup_frame(
    obj,
    weights: np.ndarray,
    local_normals: np.ndarray,
) -> tuple[tuple[Vector, Vector], tuple[float, float, float]]:
    """Compute world-space focus bounds and outward view direction for an active region."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0 or weights.shape[0] != n_verts or not np.any(weights > 0.05):
        corners = _world_bbox_corners(obj)
        b_min = Vector(
            (min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))
        )
        b_max = Vector(
            (max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))
        )
        return (b_min, b_max), (0.65, 0.72, 0.32)

    sel = weights > 0.05
    coords = np.empty(n_verts * 3, dtype=np.float32)
    sk = mesh.shape_keys
    if sk is not None and "PrintGuard" in sk.key_blocks:
        sk.key_blocks["PrintGuard"].data.foreach_get("co", coords)
    else:
        mesh.vertices.foreach_get("co", coords)
    pts_local = coords.reshape((n_verts, 3))[sel]

    mw = np.array(obj.matrix_world, dtype=np.float64)
    ones = np.ones((pts_local.shape[0], 1), dtype=np.float64)
    pts_world = (np.hstack([pts_local.astype(np.float64), ones]) @ mw.T)[:, :3]

    w_min = np.min(pts_world, axis=0)
    w_max = np.max(pts_world, axis=0)
    center = 0.5 * (w_min + w_max)
    half = np.maximum(0.5 * (w_max - w_min), 0.0025)  # at least 5 mm box for tight closeup

    # Average outward normal weighted by selection weights
    mat3 = np.array(obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float64)
    sel_w = weights[sel][:, None].astype(np.float64)
    avg_n_local = np.sum(local_normals[sel].astype(np.float64) * sel_w, axis=0)
    avg_n_world = avg_n_local @ mat3.T
    n_len = float(np.linalg.norm(avg_n_world))
    if n_len > 1e-6:
        v_dir = avg_n_world / n_len
    else:
        v_dir = np.array([0.65, 0.72, 0.30], dtype=np.float64)
    # Add slight 3/4 lateral & upward tilt so surface relief reads cleanly
    tilt = np.array([0.32, 0.18, 0.35], dtype=np.float64)
    v_dir = v_dir + tilt
    v_dir /= max(float(np.linalg.norm(v_dir)), 1e-6)

    lo = center - half
    hi = center + half
    return (
        Vector((float(lo[0]), float(lo[1]), float(lo[2]))),
        Vector((float(hi[0]), float(hi[1]), float(hi[2]))),
    ), (float(v_dir[0]), float(v_dir[1]), float(v_dir[2]))


def render_object_view(
    scene,
    obj,
    filepath: str,
    *,
    view_dir: tuple[float, float, float] = (0.65, 0.72, 0.32),
    focus_bounds: tuple[Vector, Vector] | None = None,
    margin: float = 1.12,
    material_mode: str = "CLAY",
    attr_name: str = "PG_ThicknessHeatmap",
    render_res: int = 800,
    samples: int = 16,
) -> str:
    """Render ``obj`` cleanly from ``view_dir`` using headless Cycles CPU."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    configure_cycles_cpu(scene, render_res=render_res, samples=samples)

    if focus_bounds is not None:
        b_min, b_max = focus_bounds
    else:
        corners = _world_bbox_corners(obj)
        b_min = Vector(
            (min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))
        )
        b_max = Vector(
            (max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))
        )

    center = 0.5 * (b_min + b_max)
    span = b_max - b_min
    radius = max(0.5 * span.length, 0.002)

    cam_obj = bpy.data.objects.get(_CAM_NAME)
    if cam_obj is None or cam_obj.type != "CAMERA":
        cam_data = bpy.data.cameras.new(f"{_CAM_NAME}_Data")
        cam_obj = bpy.data.objects.new(_CAM_NAME, cam_data)
        scene.collection.objects.link(cam_obj)
    cam_data = cam_obj.data
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    fov = 2.0 * float(np.arctan(cam_data.sensor_width / (2.0 * cam_data.lens)))
    dist = max((radius * float(margin)) / max(float(np.tan(fov * 0.5)), 1e-4), radius * 1.6)

    v_dir = Vector(view_dir)
    if v_dir.length <= 1e-8:
        v_dir = Vector((0.65, 0.72, 0.32))
    v_dir.normalize()

    cam_obj.location = center + v_dir * dist
    cam_obj.rotation_euler = (-v_dir).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_start = min(0.0002, dist * 0.02)
    cam_data.clip_end = max(10.0, dist * 20.0)
    scene.camera = cam_obj

    ensure_studio_rig(scene, center, radius)

    mat = (
        get_or_create_attribute_material(attr_name)
        if material_mode.upper() == "ATTRIBUTE"
        else get_or_create_clay_material()
    )

    prev_mats = list(obj.data.materials)
    prev_hidden = {o.name: o.hide_render for o in scene.objects if o.type == "MESH"}
    try:
        for o in scene.objects:
            if o.type == "MESH":
                o.hide_render = o != obj
        obj.data.materials.clear()
        obj.data.materials.append(mat)

        scene.render.filepath = os.path.abspath(filepath)
        bpy.ops.render.render(write_still=True)
    finally:
        obj.data.materials.clear()
        for m in prev_mats:
            obj.data.materials.append(m)
        for o in scene.objects:
            if o.type == "MESH" and o.name in prev_hidden:
                o.hide_render = prev_hidden[o.name]

    return filepath
