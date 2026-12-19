"""Viewport color-attribute heatmap and GPU before/after wireframe ghost overlay."""

from __future__ import annotations

import json

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from ..core.mesh_cache import _sample_basis_geom_sig, get_mesh_cache
from ..core.thickness import compute_heatmap_colors

COLOR_ATTR_NAME = "PG_ThicknessHeatmap"
_ATTR_COLOR_TYPE = "VERTEX"  # Blender's View3DShading.color_type identifier for "Attribute"
_DEFAULT_SOLID_COLOR_TYPE = "MATERIAL"
_PREV_SHADING_BY_SPACE: dict[int, str] = {}


def clear_viewport_shading_cache() -> None:
    """Clear stored per-SpaceView3D shading restoration state."""
    _PREV_SHADING_BY_SPACE.clear()


def _iter_view3d_areas():
    """Yield unique VIEW_3D areas across active windows and screens."""
    seen: set[int] = set()
    wm_list = list(getattr(bpy.data, "window_managers", ()))
    ctx = getattr(bpy, "context", None)
    ctx_wm = getattr(ctx, "window_manager", None) if ctx is not None else None
    if ctx_wm is not None and ctx_wm not in wm_list:
        wm_list.insert(0, ctx_wm)
    for wm in wm_list:
        for win in getattr(wm, "windows", ()):
            screen = getattr(win, "screen", None)
            if screen is None:
                continue
            for area in getattr(screen, "areas", ()):
                if area.type == "VIEW_3D":
                    ptr = area.as_pointer()
                    if ptr not in seen:
                        seen.add(ptr)
                        yield area
    for screen in getattr(bpy.data, "screens", ()):
        for area in getattr(screen, "areas", ()):
            if area.type == "VIEW_3D":
                ptr = area.as_pointer()
                if ptr not in seen:
                    seen.add(ptr)
                    yield area


def _apply_viewport_shading_to_space(space, enable_attribute: bool) -> None:
    """Switch a single VIEW_3D space's solid shading color_type to Attribute (VERTEX) or restore."""
    shading = getattr(space, "shading", None)
    if shading is None:
        return
    space_key = space.as_pointer()
    if enable_attribute:
        if shading.color_type != _ATTR_COLOR_TYPE:
            _PREV_SHADING_BY_SPACE[space_key] = str(shading.color_type)
            shading.color_type = _ATTR_COLOR_TYPE
    else:
        prev = _PREV_SHADING_BY_SPACE.pop(space_key, None)
        if shading.color_type == _ATTR_COLOR_TYPE:
            shading.color_type = (
                prev if (prev and prev != _ATTR_COLOR_TYPE) else _DEFAULT_SOLID_COLOR_TYPE
            )


def _set_viewport_color_mode(enable_attribute: bool) -> None:
    """Switch 3D View solid shading color_type to Attribute (VERTEX) or restore previous mode."""
    if bpy.app.background:
        return
    for area in _iter_view3d_areas():
        for space in area.spaces:
            if space.type != "VIEW_3D":
                continue
            _apply_viewport_shading_to_space(space, enable_attribute)
        area.tag_redraw()


def tag_viewports_redraw() -> None:
    """Request redraw on all open 3D View areas."""
    if bpy.app.background:
        return
    for area in _iter_view3d_areas():
        area.tag_redraw()


def tag_ui_regions_redraw() -> None:
    """Request redraw only for 3D View UI/Header regions (progress banners, no 3D redraw)."""
    if bpy.app.background:
        return
    for area in _iter_view3d_areas():
        for region in getattr(area, "regions", ()):
            if region.type in {"UI", "HEADER"}:
                region.tag_redraw()


def write_color_attribute(
    mesh,
    attr_name: str,
    rgba: np.ndarray,
    *,
    set_active: bool = True,
):
    """Write ``(V, 4)`` float32 RGBA values into a ``POINT`` ``BYTE_COLOR`` mesh attribute.

    Safe to call in headless ``--background`` mode with zero OpenGL/GPU context.
    """
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return None
    ca = mesh.color_attributes.get(attr_name)
    if ca is None or ca.domain != "POINT" or ca.data_type != "BYTE_COLOR":
        if ca is not None:
            mesh.color_attributes.remove(ca)
        ca = mesh.color_attributes.new(
            name=attr_name,
            type="BYTE_COLOR",
            domain="POINT",
        )
    rgba_arr = np.ascontiguousarray(rgba, dtype=np.float32)
    ca.data.foreach_set("color", rgba_arr.ravel())
    if set_active:
        mesh.color_attributes.active_color = ca
        mesh.color_attributes.render_color_index = mesh.color_attributes.active_color_index
    mesh.update()
    mesh.update_tag()
    return ca


def extract_ghost_wireframe_buffers(obj) -> tuple[np.ndarray, np.ndarray]:
    """Extract unmodified Basis vertex coordinates ``(V, 3)`` and edge indices ``(E, 2)``.

    Pure data preparation runnable without a GPU or OpenGL context.
    """
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)

    mesh = obj.data
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    if n_verts == 0 or n_edges == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)

    coords = np.empty(n_verts * 3, dtype=np.float32)
    sk = mesh.shape_keys
    if sk is not None and "Basis" in sk.key_blocks:
        sk.key_blocks["Basis"].data.foreach_get("co", coords)
    else:
        mesh.vertices.foreach_get("co", coords)
    coords_3d = coords.reshape((n_verts, 3))

    edges = np.empty(n_edges * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges_2d = edges.reshape((n_edges, 2))
    return coords_3d, edges_2d


def _object_active_region_has_seeds(obj) -> bool:
    """Return True if ``obj`` currently has a valid active region with non-empty seeds."""
    pg_obj = getattr(obj, "printguard", None)
    if pg_obj is None:
        return False
    idx = int(getattr(pg_obj, "active_region_index", -1))
    regions = getattr(pg_obj, "regions", None)
    if regions is None or not (0 <= idx < len(regions)):
        return False
    raw = str(getattr(regions[idx], "seed_vertices_json", "") or "").strip()
    if not raw or raw == "[]":
        return False
    try:
        data = json.loads(raw)
        return isinstance(data, list) and len(data) > 0
    except (ValueError, TypeError):
        return False


def update_heatmap_overlay(
    obj,
    scene,
    selection_weights: np.ndarray | None = None,
    seed_indices: list[int] | None = None,
    *,
    use_baseline_metrics: bool = False,
) -> None:
    """Update the ``PG_ThicknessHeatmap`` Color Attribute and viewport shading mode."""
    if obj is None or obj.type != "MESH" or scene is None:
        return

    pg_scene = scene.printguard
    mode = pg_scene.heatmap_mode
    show_hl = bool(getattr(pg_scene, "show_highlighting", True))
    if not show_hl or mode == "NONE":
        _set_viewport_color_mode(False)
        tag_viewports_redraw()
        return

    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return

    entry = get_mesh_cache().get_valid(obj, scene)
    active_has_seeds = _object_active_region_has_seeds(obj)
    if not active_has_seeds or (
        selection_weights is not None and len(selection_weights) != n_verts
    ):
        selection_weights = None
        seed_indices = None
        cache_entry = entry if entry is not None else get_mesh_cache().get(obj)
        if cache_entry is not None:
            cache_entry.last_selection_weights = None
            cache_entry.last_seed_indices = None

    eff_thickness = (
        entry.deformed_thickness_mm
        if (
            not use_baseline_metrics
            and entry is not None
            and entry.deformed_thickness_mm is not None
        )
        else (entry.thickness_mm if entry is not None else None)
    )
    eff_support_risk = (
        entry.deformed_support_risk
        if (
            not use_baseline_metrics
            and entry is not None
            and entry.deformed_support_risk is not None
        )
        else (entry.support_risk if entry is not None else None)
    )
    if mode == "SELECTION_MASK" and not active_has_seeds:
        zero_w = np.zeros(n_verts, dtype=np.float32)
        rgba = compute_heatmap_colors(
            mode=mode,
            thickness_mm=eff_thickness,
            support_risk=eff_support_risk,
            selection_weights=zero_w,
            seed_indices=None,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            num_verts=n_verts,
            baseline_thickness_mm=(entry.thickness_mm if entry is not None else None),
        )
        write_color_attribute(mesh, COLOR_ATTR_NAME, rgba, set_active=True)
        obj.update_tag()
        _set_viewport_color_mode(False)
        tag_viewports_redraw()
        return

    rgba = compute_heatmap_colors(
        mode=mode,
        thickness_mm=eff_thickness,
        support_risk=eff_support_risk,
        selection_weights=selection_weights,
        seed_indices=seed_indices,
        danger_mm=pg_scene.danger_mm,
        safe_mm=pg_scene.safe_mm,
        num_verts=n_verts,
        baseline_thickness_mm=(entry.thickness_mm if entry is not None else None),
    )

    write_color_attribute(mesh, COLOR_ATTR_NAME, rgba, set_active=True)
    obj.update_tag()
    _set_viewport_color_mode(True)
    tag_viewports_redraw()


class GhostOverlayManager:
    """Manages ghost wireframe buffer prep and display-only SpaceView3D GPU drawing."""

    def __init__(self) -> None:
        self._enabled: bool = False
        self._handle = None
        self._cached_buffer_key: tuple[object, ...] | None = None
        self._cached_buffers: tuple[np.ndarray, np.ndarray] | None = None
        self._cached_gpu_key: tuple[object, ...] | None = None
        self._cached_batch = None
        self._shader = None

    def is_enabled(self) -> bool:
        """Return whether the ghost overlay logical toggle is enabled."""
        return self._enabled

    def is_active(self) -> bool:
        """Return whether a SpaceView3D GPU draw handler is currently registered."""
        return self._handle is not None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.invalidate()
        if bpy.app.background:
            return
        if self._enabled and self._handle is None:
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                self._draw_callback, (), "WINDOW", "POST_VIEW"
            )
            tag_viewports_redraw()
        elif not self._enabled and self._handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
            except ValueError:
                pass
            self._handle = None
            tag_viewports_redraw()

    def invalidate(self) -> None:
        self._cached_buffer_key = None
        self._cached_buffers = None
        self._cached_gpu_key = None
        self._cached_batch = None

    def prepare_buffers(self, obj) -> tuple[np.ndarray, np.ndarray]:
        """Prepare and cache headless-safe Basis wireframe buffers ``(coords_3d, edges_2d)``."""
        if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)
        mesh = obj.data
        key = (
            mesh.as_pointer(),
            len(mesh.vertices),
            len(mesh.edges),
            _sample_basis_geom_sig(mesh),
        )
        if self._cached_buffer_key == key and self._cached_buffers is not None:
            return self._cached_buffers
        buffers = extract_ghost_wireframe_buffers(obj)
        self._cached_buffer_key = key
        self._cached_buffers = buffers
        return buffers

    def _get_batch(self, obj):
        if bpy.app.background:
            return None
        mesh = obj.data
        n_verts = len(mesh.vertices)
        n_edges = len(mesh.edges)
        key = (mesh.as_pointer(), n_verts, n_edges, _sample_basis_geom_sig(mesh))
        if self._cached_gpu_key == key and self._cached_batch is not None:
            return self._cached_batch

        coords_3d, edges_2d = self.prepare_buffers(obj)
        if len(coords_3d) == 0 or len(edges_2d) == 0:
            return None

        if self._shader is None:
            self._shader = gpu.shader.from_builtin("UNIFORM_COLOR")

        batch = batch_for_shader(
            self._shader,
            "LINES",
            {"pos": coords_3d},
            indices=edges_2d,
        )
        self._cached_gpu_key = key
        self._cached_batch = batch
        return batch

    def _draw_callback(self) -> None:
        if bpy.app.background:
            return
        try:
            ctx = bpy.context
            if ctx is None or ctx.scene is None:
                return
            pg_scene = getattr(ctx.scene, "printguard", None)
            if pg_scene is None or not pg_scene.show_ghost:
                return
            obj = getattr(ctx, "active_object", None)
            if (
                obj is None
                or obj.name not in bpy.data.objects
                or obj.type != "MESH"
                or getattr(obj, "data", None) is None
            ):
                self.invalidate()
                return
            if len(obj.data.vertices) == 0 or len(obj.data.edges) == 0:
                return

            batch = self._get_batch(obj)
            if batch is None or self._shader is None:
                return

            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.line_width_set(1.2)
            gpu.matrix.push()
            try:
                gpu.matrix.multiply_matrix(obj.matrix_world)
                self._shader.bind()
                self._shader.uniform_float("color", (0.20, 0.85, 1.0, 0.35))
                batch.draw(self._shader)
            finally:
                gpu.matrix.pop()
                gpu.state.line_width_set(1.0)
                gpu.state.depth_test_set("NONE")
                gpu.state.blend_set("NONE")
        except ReferenceError:
            self.invalidate()


_GHOST_MANAGER = GhostOverlayManager()


def get_ghost_manager() -> GhostOverlayManager:
    """Return the singleton GhostOverlayManager."""
    return _GHOST_MANAGER
