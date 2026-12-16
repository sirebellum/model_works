# PrintGuard Real-STL Test Fixtures

Drop real `.stl` miniature or 3D-print files into this directory (`printguard/tests/fixtures/stls/`) to test every PrintGuard tool and generate visual renders, modified 3D exports, and heuristic debug reports under `test_artifacts/<model_stem>/`.

## Usage

Run all `.stl` files in this folder (or the automatic synthetic miniature fallback if empty):

```bash
blender --background --factory-startup -noaudio --python-exit-code 1 \
  --python printguard/tests/blender_integration/run_blender_tests.py \
  -- --suite stl_artifacts --verbose
```

Run a specific `.stl` file:

```bash
blender --background --factory-startup -noaudio --python-exit-code 1 \
  --python printguard/tests/blender_integration/run_blender_tests.py \
  -- --suite stl_artifacts --stl path/to/miniature.stl --preset RESIN --target-height-mm 32.0
```

## Optional Per-STL Tuning Sidecar (`<model>.stl.json`)

Place a JSON file named `<model>.stl.json` next to any `.stl` file to override defaults for that model:

```json
{
  "preset": "RESIN_SLA",
  "target_height_mm": 32.0,
  "voxel_size_mm": 0.08,
  "spread_mm": 4.0,
  "falloff_mm": 1.5,
  "crease_stop_enabled": true,
  "crease_angle_deg": 55.0,
  "seeds": {
    "primary": {
      "ray_origin_local": [0.007, 0.010, 0.014],
      "ray_dir_local": [0.0, -1.0, 0.0]
    }
  }
}
```
