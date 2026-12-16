# Workspace Rules — PrintGuard (`model_works`)

## Repository Layout
- Extension root: `printguard/` (`blender_manifest.toml`, `id = "printguard"`, Blender 4.2+ extension)
  - `printguard/core/` — Pure-NumPy & Blender geometry/analysis/picking/diagnostics/export modules
  - `printguard/operators/` — Thin Blender `Operator` wrappers
  - `printguard/state/` — `PropertyGroup` definitions and Region Layer Stack synchronization
  - `printguard/viewport/` — Color-attribute heatmap updates and GPU ghost wireframe overlay
  - `printguard/ui/` — 3D Viewport N-Panel UI
  - `printguard/tests/` — Pure-Python `pytest` unit tests (`tests/*.py`) and headless Blender integration suite (`tests/blender_integration/`)
  - `printguard/tests/fixtures/stls/` — Drop directory for real `.stl` miniature test fixtures (plus optional `<model>.stl.json` sidecars)
- Python virtual environment: `.venv/` (`.venv/bin/pytest`, `.venv/bin/ruff`)
- Generated STL test artifacts: `test_artifacts/` (git-ignored)

## Python Unit Tests & Lint
- Run pure-Python unit tests from `printguard/`:
  ```bash
  ../.venv/bin/pytest -v
  ```
- Run linter from `printguard/`:
  ```bash
  ../.venv/bin/ruff check .
  ```

---

## Blender CLI Testing & Headless Architecture Rules

1. **Standard Headless Invocation:** Always run Blender integration tests with:
   ```bash
   blender --background --factory-startup -noaudio --python-exit-code 1 \
     --python printguard/tests/blender_integration/run_blender_tests.py -- [args]
   ```
   *(When running from inside `printguard/`, pass `--python tests/blender_integration/run_blender_tests.py`. Never omit `--python-exit-code 1` or `--factory-startup`.)*

2. **Extension Packaging Gate:** Validate `blender_manifest.toml` and buildability whenever the manifest or package layout changes:
   ```bash
   blender --command extension validate printguard
   mkdir -p /tmp/pg_ext_build && blender --command extension build --source-dir printguard --output-dir /tmp/pg_ext_build
   ```

3. **Explicit `temp_override` in Headless Operator Calls:** Always invoke object/mesh operators in tests using:
   ```python
   with bpy.context.temp_override(
       object=obj,
       active_object=obj,
       selected_editable_objects=[obj],
   ):
       bpy.ops.printguard.<op>(...)
   ```
   so `poll()` and `execute()` never depend on GUI selection state.

4. **Decouple Viewport Interaction from Geometry/Picking Logic:** Modal operators (e.g. `PG_OT_pick_region`) must remain thin event wrappers converting 2D screen coordinates into a 3D ray `(origin, direction)` and delegating to a pure headless helper (`pick_seed_from_ray` / `pick_seed_from_world_ray` in `printguard/core/picking.py`). Never bury picking, Smart-Click flooding, or region mutation exclusively inside `modal()`/`invoke()`.

5. **Guard GPU & Viewport Draw Handlers:** Gate all `gpu` shader compilation, framebuffer/batch drawing, and `SpaceView3D` redraw or `draw_handler_add` calls behind `if bpy.app.background:` checks. Keep overlay state updates (`update_heatmap_overlay`, `PG_ThicknessHeatmap` color attribute writes) and base-mesh buffer preparation (`GhostOverlayManager.prepare_buffers`) runnable in headless mode without an OpenGL/Vulkan context.

6. **Cycles CPU for Headless Renders:** Never rely on `BLENDER_WORKBENCH`, `BLENDER_EEVEE`, or `BLENDER_EEVEE_NEXT` in display-less `--background` runs (they require an OpenGL/EGL context and can crash in headless shells). Use **Cycles CPU** (`scene.render.engine = 'CYCLES'`, `scene.cycles.device = 'CPU'`) for automated test renders.

7. **Autonomous Heuristic Tuning Loop:** After changing any geometry heuristic, run the Blender CLI test suite, read the heuristic debug printout (`stdout` / `PG_DebugLog`), and verify metrics (thickness lift, flat-to-edge ratio, back-to-front ratio, crease boundary angles, `0` flipped faces, `0` non-manifold edges) before concluding.
