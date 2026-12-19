"""Shared Blender operator context and mode-transition helpers."""

from __future__ import annotations

import bpy


def active_mesh_object(context):
    """Return the active (or context) MESH object if valid, else None."""
    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    if obj is None or obj.type != "MESH" or getattr(obj, "data", None) is None:
        return None
    return obj


def ensure_object_mode(obj) -> bool:
    """Switch ``obj`` to OBJECT mode if currently in Edit/Sculpt/etc. mode.

    Returns True if the object is in OBJECT mode after the call.
    """
    if obj is None or getattr(obj, "data", None) is None:
        return False
    cur_mode = getattr(obj, "mode", "OBJECT")
    if cur_mode == "OBJECT":
        return True
    try:
        with bpy.context.temp_override(
            object=obj,
            active_object=obj,
            selected_objects=[obj],
            selected_editable_objects=[obj],
        ):
            bpy.ops.object.mode_set(mode="OBJECT")
    except RuntimeError:
        return getattr(obj, "mode", "OBJECT") == "OBJECT"
    return getattr(obj, "mode", "OBJECT") == "OBJECT"
