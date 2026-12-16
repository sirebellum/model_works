# PrintGuard — Support-Safe 3D Print Reinforcer (Blender 4.2+ Extension)

**PrintGuard** is a dedicated print-prep Blender Extension designed to prevent delicate miniature and organic model features (sword blades, cape hems, hair strands, antennae, straps) from snapping during 3D print support removal.

## Features

- **Millimeter Wall-Thickness & Support-Risk Heatmap:** Raycast-based interior wall-thickness estimation combined with world `-Z` overhang detection, tailored to Resin (SLA/MSLA), FDM (0.4 mm), and FDM (0.2 mm) printer presets.
- **Surface-Crawling Geodesic Selection:** Click directly on fragile regions in the 3D Viewport (with optional Smart Click thin-feature flood fill) and smoothly spread selection along the mesh surface without bleeding across empty air onto adjacent parts. Optional dihedral **Crease Barrier** stops at sharp junctions.
- **Geometry-Aware Non-Destructive Thickening:**
  - `Min Thickness Floor`: Thickens razor-thin areas up to a target millimeter floor while leaving thick geometry untouched.
  - `Uniform Additive`: Symmetrical radial expansion along smoothed normals.
  - `Cloth / Backface-Weighted`: Biases added thickness toward the back/interior side to keep front sculpted folds crisp.
  - `Blade / Edge-Preserving`: Reinforces flat blade faces while preserving sharp cutting edges.
  - Includes Taubin volume-preserving transition smoothing and a **Before/After Ghost Wireframe** overlay.
- **Watertight Commit & Export:** Non-destructive Region Layer Stack backed by a `"Basis"` / `"PrintGuard"` Shape Key workflow, with one-click OpenVDB Voxel Remesh self-intersection cleanup, manifold audit, and millimeter-accurate `.stl` and `.3mf` export.

## Installation in Blender 4.2+

1. **Direct from Disk (Development / Local):**
   - Build the extension zip:
     ```bash
     blender --command extension build --source-dir /path/to/printguard --output-dir /path/to/dist
     ```
   - Or in Blender: **Edit > Preferences > Get Extensions > (top-right menu) Install from Disk...** and select the built `.zip` (or symlink/place `printguard` into your local extensions repository directory).
2. Enable **PrintGuard** in **Edit > Preferences > Add-ons**.
3. Open the **3D Viewport** sidebar (`N` key) and select the **PrintGuard** tab.

## Workflow

1. **Setup & Analysis:** Choose your printer profile (`Resin SLA/MSLA`, `FDM 0.4 mm`, or `FDM 0.2 mm`), verify object scale / physical height in mm, and click **Analyze Fragility**.
2. **Select Fragile Features:** Click **Pick Region on Model** and left-click a thin feature (`Shift+Click` adds seeds, `Alt+Click` removes seeds, `Right-Click` / `Esc` / `Enter` finishes), or click **Auto-Select Fragile**.
3. **Reinforce:** Adjust **Spread Selection (mm)**, **Falloff (mm)**, **Crease Barrier**, **Mode**, **Thickness (mm)**, and **Transition Smooth**. Toggle **Show Original Ghost** to compare against the unmodified silhouette.
4. **Commit & Export:** Enable **Watertight Voxel Remesh** if thickened folds or strands overlap, inspect the **Manifold Check**, and click **Commit & Export** (`.stl` or `.3mf`).

## Development & Testing

### Pure-NumPy Unit Tests (no Blender required)
```bash
pytest
```

### Headless Blender Integration Suite
```bash
blender --background --factory-startup -noaudio --python-exit-code 1 \
  --python tests/blender_integration/run_blender_tests.py -- --verbose --suite all
```

### Real-STL Artifact Runner
```bash
blender --background --factory-startup -noaudio --python-exit-code 1 \
  --python tests/blender_integration/run_blender_tests.py \
  -- --suite stl_artifacts --stl tests/fixtures/stls/my_model.stl --artifact-dir ../test_artifacts
```

### Extension Manifest Validation
```bash
blender --command extension validate .
```
