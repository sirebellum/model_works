"""PrintGuard — Support-Safe 3D Print Reinforcer extension for Blender 4.2+."""

from __future__ import annotations

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]


def _get_modules():
    from .operators import analysis_ops, debug_ops, export_ops, region_ops, selection_ops
    from .state import properties
    from .ui import panels

    return (
        properties,
        analysis_ops,
        selection_ops,
        region_ops,
        export_ops,
        debug_ops,
        panels,
    )


def register() -> None:
    """Register PrintGuard properties, operators, and UI panels."""
    if bpy is None:
        return
    for mod in _get_modules():
        mod.register()


def unregister() -> None:
    """Unregister PrintGuard UI panels, operators, properties, and GPU overlays."""
    if bpy is None:
        return
    from .core.async_jobs import get_job_registry
    from .core.diagnostics import get_diagnostics_manager
    from .core.mesh_cache import get_mesh_cache
    from .operators.selection_ops import reset_pick_mode_state
    from .viewport.overlay import clear_viewport_shading_cache, get_ghost_manager

    reset_pick_mode_state()
    get_job_registry().cancel_all()
    get_ghost_manager().set_enabled(False)
    clear_viewport_shading_cache()
    get_mesh_cache().clear()
    get_diagnostics_manager().clear()
    for mod in reversed(_get_modules()):
        mod.unregister()
