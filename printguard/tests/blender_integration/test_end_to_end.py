"""End-to-end Blender CLI integration tests covering every PrintGuard feature."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree as ET

import bmesh
import bpy
import numpy as np


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _op_override(obj):
    return bpy.context.temp_override(
        object=obj,
        active_object=obj,
        selected_objects=[obj],
        selected_editable_objects=[obj],
    )


def _create_subdivided_box_bm(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    cuts: int = 4,
    diamond_x_taper: bool = False,
) -> list[bmesh.types.BMVert]:
    """Create a watertight subdivided box inside ``bm`` and return its vertices."""
    tmp_bm = bmesh.new()
    bmesh.ops.create_cube(tmp_bm, size=1.0)
    if cuts > 0:
        bmesh.ops.subdivide_edges(
            tmp_bm, edges=list(tmp_bm.edges), cuts=cuts, use_grid_fill=True
        )
    sx, sy, sz = size
    cx, cy, cz = center
    for v in tmp_bm.verts:
        lx = v.co.x
        ly = v.co.y
        lz = v.co.z
        if diamond_x_taper:
            taper = max(0.08, 1.0 - 1.84 * abs(lx))
            ly = ly * taper
        v.co.x = lx * sx + cx
        v.co.y = ly * sy + cy
        v.co.z = lz * sz + cz

    tmp_mesh = bpy.data.meshes.new("_tmp_pg_box")
    tmp_bm.to_mesh(tmp_mesh)
    tmp_bm.free()

    bm.verts.ensure_lookup_table()
    before_count = len(bm.verts)
    bm.from_mesh(tmp_mesh)
    bpy.data.meshes.remove(tmp_mesh)
    bm.verts.ensure_lookup_table()
    return list(bm.verts)[before_count:]


def build_synthetic_miniature(
    name: str = "MiniAsset",
) -> tuple[bpy.types.Object, dict[str, list[int]]]:
    """Build a synthetic miniature in meters (1 BU = 1000 mm):

    - Torso: 10 x 8 x 18 mm centered at (0, 0, 9 mm)
    - Tapered diamond-profile sword blade: 0.35 mm spine x 2.4 mm wide x 15 mm long at x=7 mm
    - Curved/hovering cape: 0.4 mm thick x 8 mm wide x 14 mm tall, 0.5 mm behind torso
    - Thin hair strand: 0.35 x 0.35 x 8 mm at (-5 mm, 0, 16 mm)
    """
    bm = bmesh.new()

    torso_verts = _create_subdivided_box_bm(
        bm, center=(0.0, 0.0, 0.009), size=(0.010, 0.008, 0.018), cuts=3
    )

    blade_verts = _create_subdivided_box_bm(
        bm,
        center=(0.007, 0.0, 0.014),
        size=(0.0024, 0.00035, 0.015),
        cuts=5,
        diamond_x_taper=True,
    )

    cape_verts = _create_subdivided_box_bm(
        bm, center=(0.0, -0.0047, 0.008), size=(0.008, 0.0004, 0.014), cuts=4
    )
    for v in cape_verts:
        t = v.co.z / 0.014
        v.co.y -= 0.0004 * (t * t)

    hair_verts = _create_subdivided_box_bm(
        bm, center=(-0.005, 0.0, 0.016), size=(0.00035, 0.00035, 0.008), cuts=3
    )

    bm.verts.index_update()
    bm.normal_update()

    groups = {
        "torso": [v.index for v in torso_verts],
        "blade": [v.index for v in blade_verts],
        "cape": [v.index for v in cape_verts],
        "hair": [v.index for v in hair_verts],
    }

    mesh = bpy.data.meshes.new(f"{name}Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj, groups


def _build_connected_fin_block(name: str = "ConnectedFinBlock") -> bpy.types.Object:
    """Create a thick 10x10x10 mm block joined cleanly to a 0.33 mm thin fin."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.010)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=5, use_grid_fill=True)
    for v in bm.verts:
        v.co.x += 0.005
        v.co.z += 0.005

    bm.faces.ensure_lookup_table()
    bm.normal_update()
    seed_faces = [
        f
        for f in bm.faces
        if f.normal.x > 0.9
        and abs(f.calc_center_median().y) < 0.0018
        and f.calc_center_median().z > 0.002
    ]
    # Extrude 3 segments along +X and pinch Y to 0.33 mm thickness
    cur_faces = seed_faces
    for step_x in (0.002, 0.003, 0.003):
        ret = bmesh.ops.extrude_face_region(bm, geom=cur_faces)
        ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
        for v in ext_verts:
            v.co.x += step_x
            v.co.y *= 0.10
        cur_faces = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]

    bm.normal_update()
    mesh = bpy.data.meshes.new(f"{name}Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class TestPrintGuardBlenderCLI(unittest.TestCase):
    """Feature-by-feature headless CLI integration test suite for PrintGuard."""

    @classmethod
    def setUpClass(cls) -> None:
        import printguard

        cls._printguard = printguard
        cls._printguard.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._printguard.unregister()

    def setUp(self) -> None:
        from printguard.core.diagnostics import get_diagnostics_manager
        from printguard.core.mesh_cache import get_mesh_cache

        _clear_scene()
        get_mesh_cache().clear()
        get_diagnostics_manager().clear()
        scene = bpy.context.scene
        scene.printguard.debug_enabled = True
        scene.printguard.debug_to_console = False
        scene.printguard.debug_to_text_block = True

    def test_01_extension_build_and_lifecycle(self) -> None:
        """Validate manifest, build extension zip, and test clean register/unregister."""
        pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        blender_bin = bpy.app.binary_path

        res_val = subprocess.run(
            [blender_bin, "--command", "extension", "validate", pkg_root],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res_val.returncode,
            0,
            f"extension validate failed:\n{res_val.stdout}\n{res_val.stderr}",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            res_bld = subprocess.run(
                [
                    blender_bin,
                    "--command",
                    "extension",
                    "build",
                    "--source-dir",
                    pkg_root,
                    "--output-dir",
                    tmpdir,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res_bld.returncode,
                0,
                f"extension build failed:\n{res_bld.stdout}\n{res_bld.stderr}",
            )
            zips = [f for f in os.listdir(tmpdir) if f.endswith(".zip")]
            self.assertEqual(len(zips), 1, f"Expected 1 extension zip, got {zips}")
            zip_path = os.path.join(tmpdir, zips[0])
            self.assertGreater(os.path.getsize(zip_path), 1024)
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                self.assertIn("blender_manifest.toml", names)
                self.assertFalse(any(n.startswith("tests/") for n in names))

        # Test clean unregister / register lifecycle
        self._printguard.unregister()
        self.assertFalse(hasattr(bpy.types.Scene, "printguard"))
        self._printguard.register()
        self.assertTrue(hasattr(bpy.types.Scene, "printguard"))
        self.assertTrue(hasattr(bpy.types.Object, "printguard"))

        expected_ops = (
            "analyze_fragility",
            "normalize_scale",
            "set_target_height",
            "pick_region",
            "auto_select_fragile",
            "clear_seeds",
            "delete_highlighted",
            "invert_selection",
            "region_add",
            "region_remove",
            "region_duplicate",
            "region_move",
            "reset_mesh",
            "manifold_audit",
            "finalize_mesh",
            "export_print",
            "debug_snapshot",
            "debug_copy",
            "debug_clear",
        )
        for op_name in expected_ops:
            self.assertTrue(
                hasattr(bpy.ops.printguard, op_name),
                f"Missing registered operator printguard.{op_name}",
            )

    def test_02_scale_normalization_and_printer_presets(self) -> None:
        """Verify non-uniform scale warning, normalize_scale, set_target_height, and presets."""
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.core.units import (
            PRINTER_PRESETS,
            get_object_height_mm,
            get_object_local_to_mm,
        )

        obj, _ = build_synthetic_miniature("ScaleTestMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        # Deselect in view layer to prove temp_override works independently of GUI selection
        obj.select_set(False)
        bpy.context.view_layer.objects.active = None

        obj.scale = (1.0, 2.5, 1.0)
        bpy.context.view_layer.update()
        _, non_uniform = get_object_local_to_mm(obj, scene)
        self.assertTrue(non_uniform)

        with _op_override(obj):
            res_norm = bpy.ops.printguard.normalize_scale()
            self.assertEqual(res_norm, {"FINISHED"})
            _, non_uniform_after = get_object_local_to_mm(obj, scene)
            self.assertFalse(non_uniform_after)
            # normalize_scale must not trigger eager BVH build or raycast analysis
            self.assertIsNone(get_mesh_cache().get(obj))
            self.assertFalse(obj.printguard.has_analysis)

            pg_scene.target_height_mm = 32.0
            res_h = bpy.ops.printguard.set_target_height()
            self.assertEqual(res_h, {"FINISHED"})
            self.assertAlmostEqual(get_object_height_mm(obj, scene), 32.0, delta=0.05)
            self.assertIsNone(get_mesh_cache().get(obj))
            self.assertFalse(obj.printguard.has_analysis)

            for preset_id, spec in PRINTER_PRESETS.items():
                pg_scene.printer_preset = preset_id
                self.assertAlmostEqual(pg_scene.danger_mm, spec.danger_mm, places=4)
                self.assertAlmostEqual(pg_scene.caution_mm, spec.caution_mm, places=4)
                self.assertAlmostEqual(pg_scene.safe_mm, spec.safe_mm, places=4)
                self.assertAlmostEqual(
                    pg_scene.overhang_angle_deg, spec.overhang_angle_deg, places=3
                )
                self.assertAlmostEqual(pg_scene.voxel_size_mm, spec.default_voxel_mm, places=4)
                self.assertIsNone(get_mesh_cache().get(obj))

        # Millimeter scene (scale_length = 0.001) workflow must also stay instant
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.length_unit = "MILLIMETERS"
        scene.unit_settings.scale_length = 0.001
        bpy.ops.mesh.primitive_cube_add(size=20.0)
        mm_obj = bpy.context.active_object
        mm_obj.scale = (1.0, 2.0, 1.0)
        bpy.context.view_layer.update()

        with _op_override(mm_obj):
            self.assertEqual(bpy.ops.printguard.normalize_scale(), {"FINISHED"})
            local_to_mm, mm_non_uniform = get_object_local_to_mm(mm_obj, scene)
            self.assertFalse(mm_non_uniform)
            self.assertAlmostEqual(local_to_mm, 1.0, places=4)
            self.assertAlmostEqual(get_object_height_mm(mm_obj, scene), 20.0, delta=0.05)
            self.assertIsNone(get_mesh_cache().get(mm_obj))
            self.assertFalse(mm_obj.printguard.has_analysis)

            # Calling normalize_scale again when already (1, 1, 1) is a fast no-op
            self.assertEqual(bpy.ops.printguard.normalize_scale(), {"FINISHED"})
            self.assertIsNone(get_mesh_cache().get(mm_obj))

            pg_scene.target_height_mm = 32.0
            self.assertEqual(bpy.ops.printguard.set_target_height(), {"FINISHED"})
            self.assertAlmostEqual(get_object_height_mm(mm_obj, scene), 32.0, delta=0.05)
            self.assertIsNone(get_mesh_cache().get(mm_obj))

    def test_03_wall_thickness_and_support_risk_analysis(self) -> None:
        """Verify thickness estimation, PG_ThicknessHeatmap, and ThicknessAnalysisReport."""
        from printguard.core.diagnostics import get_diagnostics_manager
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.viewport.overlay import COLOR_ATTR_NAME

        obj, groups = build_synthetic_miniature("AnalysisMini")
        scene = bpy.context.scene

        with _op_override(obj):
            res = bpy.ops.printguard.analyze_fragility()
            self.assertEqual(res, {"FINISHED"})

        entry = get_mesh_cache().get(obj)
        self.assertIsNotNone(entry)
        assert entry is not None and entry.thickness_mm is not None
        self.assertIsNotNone(entry.support_risk)
        self.assertIsNotNone(entry.ao_openness)

        self.assertIn(COLOR_ATTR_NAME, obj.data.color_attributes)
        self.assertEqual(scene.printguard.heatmap_mode, "THICKNESS")
        self.assertTrue(obj.printguard.has_analysis)
        self.assertGreater(obj.printguard.last_fragile_count, 0)
        self.assertGreater(obj.printguard.last_support_risk_count, 0)

        blade_idx = np.array(groups["blade"], dtype=np.int32)
        cape_idx = np.array(groups["cape"], dtype=np.int32)
        hair_idx = np.array(groups["hair"], dtype=np.int32)
        torso_idx = np.array(groups["torso"], dtype=np.int32)

        self.assertLess(float(np.min(entry.thickness_mm[blade_idx])), 0.38)
        self.assertLessEqual(float(np.min(entry.thickness_mm[cape_idx])), 0.48)
        self.assertLess(float(np.median(entry.thickness_mm[hair_idx])), 0.45)
        self.assertGreater(float(np.median(entry.thickness_mm[torso_idx])), 4.0)

        dm = get_diagnostics_manager()
        rep_txt = dm.get_formatted_report(obj.data.as_pointer(), "thickness")
        self.assertIn("[PrintGuard Debug: Thickness & Support Risk]", rep_txt)
        self.assertNotIn("nan", rep_txt.lower())
        self.assertNotIn("inf", rep_txt.lower())

    def test_04_decoupled_ray_picking_and_smart_click(self) -> None:
        """Test headless 3D ray picking (NEW/ADD/REMOVE), Smart-Click flood, and region ops."""
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.core.picking import pick_seed_from_ray, pick_seed_from_world_ray
        from printguard.state.properties import get_region_seeds

        obj, groups = build_synthetic_miniature("PickMini")
        scene = bpy.context.scene

        with _op_override(obj):
            self.assertFalse(bpy.ops.printguard.pick_region.poll())
            bpy.ops.printguard.analyze_fragility()

        entry = get_mesh_cache().get_or_build(obj, scene)
        blade_idx = np.array(groups["blade"], dtype=np.int32)
        hair_idx = np.array(groups["hair"], dtype=np.int32)
        blade_center = np.mean(entry.graph.verts[blade_idx], axis=0)
        hair_center = np.mean(entry.graph.verts[hair_idx], axis=0)

        # Ray toward blade +Y face in local space (NEW with Smart Click)
        res_new = pick_seed_from_ray(
            obj,
            scene,
            (float(blade_center[0]), 0.010, float(blade_center[2])),
            (0.0, -1.0, 0.0),
            mode="NEW",
            smart_click=True,
        )
        self.assertTrue(res_new.hit)
        self.assertIn(res_new.hit_vertex, set(groups["blade"]))
        self.assertGreater(res_new.flooded_count, 5)
        self.assertEqual(len(obj.printguard.regions), 1)
        blade_seeds_after_new = set(get_region_seeds(obj.printguard.regions[0]))
        self.assertTrue(blade_seeds_after_new.issubset(set(groups["blade"])))

        # World-space ray ADD onto hair without Smart Click (shoot from -X toward hair)
        obj.location = (0.015, -0.010, 0.0)
        bpy.context.view_layer.update()
        from mathutils import Vector

        hair_world = obj.matrix_world @ Vector(
            (-0.012, float(hair_center[1]), float(hair_center[2]))
        )
        res_add = pick_seed_from_world_ray(
            obj,
            scene,
            (float(hair_world.x), float(hair_world.y), float(hair_world.z)),
            (1.0, 0.0, 0.0),
            mode="ADD",
            smart_click=False,
        )
        self.assertTrue(res_add.hit)
        self.assertIn(res_add.hit_vertex, set(groups["hair"]))
        seeds_after_add = set(get_region_seeds(obj.printguard.regions[0]))
        self.assertIn(res_add.hit_vertex, seeds_after_add)

        # REMOVE nearest seed to hair hit
        res_rem = pick_seed_from_world_ray(
            obj,
            scene,
            (float(hair_world.x), float(hair_world.y), float(hair_world.z)),
            (1.0, 0.0, 0.0),
            mode="REMOVE",
        )
        self.assertTrue(res_rem.hit)
        seeds_after_rem = set(get_region_seeds(obj.printguard.regions[0]))
        self.assertNotIn(res_add.hit_vertex, seeds_after_rem)

        # Connected fin-on-block: Smart Click stops at thick wall
        fin_obj = _build_connected_fin_block("FinBlock")
        with _op_override(fin_obj):
            bpy.ops.printguard.analyze_fragility()
        fin_entry = get_mesh_cache().get_or_build(fin_obj, scene)
        res_fin = pick_seed_from_ray(
            fin_obj,
            scene,
            (0.015, 0.005, 0.006),
            (0.0, -1.0, 0.0),
            mode="NEW",
            smart_click=True,
        )
        self.assertTrue(res_fin.hit)
        fin_seeds = get_region_seeds(fin_obj.printguard.regions[0])
        self.assertGreater(len(fin_seeds), 4)
        assert fin_entry.thickness_mm is not None
        self.assertTrue(
            all(fin_entry.thickness_mm[s] < scene.printguard.caution_mm for s in fin_seeds),
            "Smart Click should stop before thick torso vertices",
        )
        # Also confirm the thick block still has thick vertices excluded from flood
        self.assertGreater(int(np.sum(fin_entry.thickness_mm >= scene.printguard.caution_mm)), 50)

        # Test auto_select_fragile, duplicate, move, invert, clear, remove, reset
        with _op_override(obj):
            res_auto = bpy.ops.printguard.auto_select_fragile(use_support_risk=False)
            self.assertEqual(res_auto, {"FINISHED"})
            n_before = len(obj.printguard.regions)
            self.assertEqual(bpy.ops.printguard.region_duplicate(), {"FINISHED"})
            self.assertEqual(len(obj.printguard.regions), n_before + 1)
            self.assertEqual(bpy.ops.printguard.region_move(direction="UP"), {"FINISHED"})
            self.assertEqual(bpy.ops.printguard.invert_selection(), {"FINISHED"})
            active_reg = obj.printguard.regions[obj.printguard.active_region_index]
            self.assertGreater(len(get_region_seeds(active_reg)), 0)
            self.assertEqual(bpy.ops.printguard.clear_seeds(), {"FINISHED"})
            self.assertEqual(len(get_region_seeds(active_reg)), 0)
            self.assertEqual(bpy.ops.printguard.region_remove(), {"FINISHED"})
            self.assertEqual(bpy.ops.printguard.reset_mesh(), {"FINISHED"})
            self.assertEqual(len(obj.printguard.regions), 0)
            self.assertIsNone(obj.data.shape_keys)

        # Verify Pick mode toggle state and UI/canvas hit-testing helper
        from printguard.operators.selection_ops import (
            _find_3d_window_region_under_mouse,
            is_pick_mode_active,
            request_stop_pick_mode,
            reset_pick_mode_state,
        )

        reset_pick_mode_state()
        self.assertFalse(is_pick_mode_active())
        request_stop_pick_mode()
        self.assertFalse(is_pick_mode_active())

        bpy.ops.wm.read_factory_settings(use_empty=False)
        screen = next(
            (s for s in bpy.data.screens if any(a.type == "VIEW_3D" for a in s.areas)),
            None,
        )
        self.assertIsNotNone(screen)
        assert screen is not None
        v3d_area = next(a for a in screen.areas if a.type == "VIEW_3D")
        win_reg = next(r for r in v3d_area.regions if r.type == "WINDOW")
        dummy_ctx = type("_Ctx", (), {"screen": screen, "area": v3d_area})()
        found_area, found_reg, found_rv3d = _find_3d_window_region_under_mouse(
            dummy_ctx,
            win_reg.x + win_reg.width // 2,
            win_reg.y + win_reg.height // 2,
        )
        self.assertIsNotNone(found_area)
        self.assertIsNotNone(found_reg)
        assert found_area is not None and found_reg is not None
        self.assertEqual(found_area.as_pointer(), v3d_area.as_pointer())
        self.assertEqual(found_reg.as_pointer(), win_reg.as_pointer())
        self.assertIsNotNone(found_rv3d)
        # Coordinates outside all VIEW_3D areas must return None (pass through to UI)
        out_area, out_reg, _ = _find_3d_window_region_under_mouse(dummy_ctx, -100, -100)
        self.assertIsNone(out_area)
        self.assertIsNone(out_reg)

    def test_05_geodesic_spread_falloff_and_crease_barrier(self) -> None:
        """Mutate spread_mm, falloff_mm, and crease_angle_deg via live properties."""
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.state.properties import set_region_seeds

        obj, groups = build_synthetic_miniature("GeodesicMini")
        scene = bpy.context.scene
        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.region_add()

        entry = get_mesh_cache().get_or_build(obj, scene)
        cape_idx = np.array(groups["cape"], dtype=np.int32)
        torso_idx = np.array(groups["torso"], dtype=np.int32)
        cape_pts = entry.graph.verts[cape_idx]
        cape_center_v = int(
            cape_idx[int(np.argmin(np.linalg.norm(cape_pts - np.mean(cape_pts, axis=0), axis=1)))]
        )

        reg = obj.printguard.regions[0]
        set_region_seeds(reg, [cape_center_v])

        # Mutate properties via temp_override context (triggers Blender update= callbacks)
        with _op_override(obj):
            reg.spread_mm = 12.0
            reg.falloff_mm = 2.0
            reg.crease_stop_enabled = True
            reg.crease_angle_deg = 65.0

        sk = obj.data.shape_keys
        self.assertIsNotNone(sk)
        assert sk is not None and "PrintGuard" in sk.key_blocks
        n_verts = len(obj.data.vertices)
        co = np.empty(n_verts * 3, dtype=np.float32)
        sk.key_blocks["PrintGuard"].data.foreach_get("co", co)
        disp_mm = np.linalg.norm(co.reshape((n_verts, 3)) - entry.graph.verts, axis=1) * 1000.0
        # Zero bleed onto nearby torso 0.5 mm away
        self.assertLess(float(np.max(disp_mm[torso_idx])), 1e-4)

        # Verify crease barrier blocked edges on hair strand box
        with _op_override(obj):
            bpy.ops.printguard.region_add()
        reg_hair = obj.printguard.regions[1]
        hair_idx = np.array(groups["hair"], dtype=np.int32)
        set_region_seeds(reg_hair, [int(hair_idx[0])])
        with _op_override(obj):
            reg_hair.spread_mm = 8.0
            reg_hair.falloff_mm = 1.0
            reg_hair.crease_stop_enabled = True
            reg_hair.crease_angle_deg = 70.0

        from printguard.core.diagnostics import get_diagnostics_manager

        stack_rep = get_diagnostics_manager().get_store(obj.data.as_pointer()).stack
        self.assertIsNotNone(stack_rep)
        assert stack_rep is not None
        hair_rep = stack_rep.region_reports[1]
        self.assertIsNotNone(hair_rep.selection)
        assert hair_rep.selection is not None
        self.assertGreater(hair_rep.selection.blocked_edges, 0)

    def test_06_all_four_thickening_modes_smoothing_and_stack(self) -> None:
        """Test MIN_FLOOR, ADDITIVE, BACKFACE_WEIGHTED (+flip), EDGE_PRESERVING, and stack."""
        from printguard.core.diagnostics import get_diagnostics_manager
        from printguard.core.geodesic import flood_thin_region
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.core.thickness import analyze_blender_object
        from printguard.state.properties import apply_region_stack_to_object, set_region_seeds

        obj, groups = build_synthetic_miniature("ModesMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()

        entry = get_mesh_cache().get(obj)
        assert entry is not None and entry.thickness_mm is not None
        dm = get_diagnostics_manager()

        blade_idx = np.array(groups["blade"], dtype=np.int32)
        cape_idx = np.array(groups["cape"], dtype=np.int32)
        torso_idx = np.array(groups["torso"], dtype=np.int32)
        hair_idx = np.array(groups["hair"], dtype=np.int32)

        # 1. Hair -> MIN_FLOOR
        hair_pts = entry.graph.verts[hair_idx]
        hair_center_v = int(
            hair_idx[int(np.argmin(np.linalg.norm(hair_pts - np.mean(hair_pts, axis=0), axis=1)))]
        )
        sc_stats: dict[str, int] = {}
        hair_flood = flood_thin_region(
            entry.graph,
            hair_center_v,
            entry.thickness_mm,
            threshold_mm=pg_scene.caution_mm,
            max_radius_mm=20.0,
            stats_out=sc_stats,
        )
        with _op_override(obj):
            bpy.ops.printguard.region_add()
        r0 = obj.printguard.regions[0]
        r0.name = "Hair Strand"
        dm.record_smart_click(obj.data.as_pointer(), r0.name, sc_stats)
        set_region_seeds(r0, hair_flood)
        r0.spread_mm = 2.0
        r0.falloff_mm = 1.5
        r0.crease_stop_enabled = True
        r0.crease_angle_deg = 80.0
        r0.thickness_mode = "MIN_FLOOR"
        r0.target_thickness_mm = 1.0
        r0.smooth_iterations = 2

        # 2. Blade -> EDGE_PRESERVING
        with _op_override(obj):
            bpy.ops.printguard.region_add()
        r1 = obj.printguard.regions[1]
        r1.name = "Sword Blade"
        blade_pts = entry.graph.verts[blade_idx]
        blade_centroid = np.mean(blade_pts, axis=0)
        blade_center_v = int(
            blade_idx[int(np.argmin(np.linalg.norm(blade_pts - blade_centroid, axis=1)))]
        )
        set_region_seeds(r1, [blade_center_v])
        r1.spread_mm = 16.0
        r1.falloff_mm = 2.0
        r1.thickness_mode = "EDGE_PRESERVING"
        r1.target_thickness_mm = 1.05
        r1.sharp_edge_angle_deg = 35.0
        r1.edge_preserve_strength = 0.90
        r1.smooth_iterations = 2

        # 3. Cape -> BACKFACE_WEIGHTED (verify flip_backface_side too)
        with _op_override(obj):
            bpy.ops.printguard.region_add()
        r2 = obj.printguard.regions[2]
        r2.name = "Hovering Cape"
        cape_pts = entry.graph.verts[cape_idx]
        cape_center_v = int(
            cape_idx[int(np.argmin(np.linalg.norm(cape_pts - np.mean(cape_pts, axis=0), axis=1)))]
        )
        set_region_seeds(r2, [cape_center_v])
        r2.spread_mm = 15.0
        r2.falloff_mm = 2.0
        r2.thickness_mode = "BACKFACE_WEIGHTED"
        r2.target_thickness_mm = 1.15
        r2.direction_bias = "AUTO_INTERIOR"
        r2.backface_bias = 0.85
        r2.smooth_iterations = 2

        # Check flip_backface_side swaps which AO side is treated as back/interior
        r2.flip_backface_side = True
        apply_region_stack_to_object(obj, scene, refresh_heatmap=False, force_debug=True)
        rep_flipped = dm.get_store(obj.data.as_pointer()).stack
        assert rep_flipped is not None
        cape_flipped = next(
            r for r in rep_flipped.region_reports if r.region_name == "Hovering Cape"
        )
        self.assertTrue(cape_flipped.backface_flipped_override)
        self.assertGreater(cape_flipped.backface_ao_back, cape_flipped.backface_ao_front)
        r2.flip_backface_side = False

        # 4. Hair Tip -> ADDITIVE
        with _op_override(obj):
            bpy.ops.printguard.region_add()
        r3 = obj.printguard.regions[3]
        r3.name = "Hair Tip Additive"
        set_region_seeds(r3, [int(hair_idx[0])])
        r3.spread_mm = 3.0
        r3.falloff_mm = 1.0
        r3.thickness_mode = "ADDITIVE"
        r3.delta_thickness_mm = 0.25
        r3.smooth_iterations = 1

        apply_region_stack_to_object(obj, scene, refresh_heatmap=True, force_debug=True)

        sk = obj.data.shape_keys
        self.assertIsNotNone(sk)
        assert sk is not None and "PrintGuard" in sk.key_blocks
        n_verts = len(obj.data.vertices)
        deformed_co = np.empty(n_verts * 3, dtype=np.float32)
        sk.key_blocks["PrintGuard"].data.foreach_get("co", deformed_co)
        disp_mm = (
            np.linalg.norm(deformed_co.reshape((n_verts, 3)) - entry.graph.verts, axis=1) * 1000.0
        )

        self.assertLess(float(np.max(disp_mm[torso_idx])), 1e-4)
        self.assertGreater(float(np.mean(disp_mm[hair_idx])), 0.20)

        stack_rep = dm.get_store(obj.data.as_pointer()).stack
        assert stack_rep is not None
        self.assertEqual(stack_rep.enabled_region_count, 4)
        self.assertEqual(stack_rep.total_flipped_faces, 0)

        blade_rep = next(r for r in stack_rep.region_reports if r.region_name == "Sword Blade")
        self.assertGreater(blade_rep.edge_flat_to_edge_ratio, 2.0)

        cape_rep = next(r for r in stack_rep.region_reports if r.region_name == "Hovering Cape")
        self.assertGreater(cape_rep.backface_ratio, 1.2)

        flat_blade_idx = blade_idx[
            (disp_mm[blade_idx] > 0.20) & (entry.graph.vertex_max_dihedral_deg[blade_idx] < 35.0)
        ]
        self.assertGreaterEqual(len(flat_blade_idx), 10)
        deformed_thickness, _, _ = analyze_blender_object(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            use_deformed=True,
        )
        self.assertGreater(float(np.median(deformed_thickness[flat_blade_idx])), 0.75)

    def test_07_overlay_state_and_buffer_prep_headless(self) -> None:
        """Toggle ghost overlay, heatmap modes, and real SpaceView3D shading cleanly."""
        from printguard.viewport.overlay import (
            COLOR_ATTR_NAME,
            _apply_viewport_shading_to_space,
            clear_viewport_shading_cache,
            get_ghost_manager,
        )

        obj, _ = build_synthetic_miniature("OverlayMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()

        gm = get_ghost_manager()
        pg_scene.show_ghost = True
        self.assertTrue(gm.is_enabled())
        self.assertFalse(gm.is_active())  # GPU draw handler skipped in background
        coords, edges = gm.prepare_buffers(obj)
        self.assertEqual(coords.shape, (len(obj.data.vertices), 3))
        self.assertEqual(edges.shape, (len(obj.data.edges), 2))
        self.assertIsNone(gm._get_batch(obj))
        gm._draw_callback()  # must safely no-op

        for mode in ("THICKNESS", "SUPPORT_RISK", "SELECTION_MASK", "NONE"):
            with _op_override(obj):
                pg_scene.heatmap_mode = mode
            self.assertIn(COLOR_ATTR_NAME, obj.data.color_attributes)

        # Hide Highlighting preserves heatmap_mode while editing, stays hidden across edits
        with _op_override(obj):
            pg_scene.heatmap_mode = "THICKNESS"
            self.assertTrue(pg_scene.show_highlighting)
            pg_scene.show_highlighting = False
            self.assertEqual(pg_scene.heatmap_mode, "THICKNESS")
            bpy.ops.printguard.auto_select_fragile(use_support_risk=False)
            self.assertFalse(pg_scene.show_highlighting)
            obj.printguard.regions[0].spread_mm = 5.0
            self.assertFalse(pg_scene.show_highlighting)
            pg_scene.show_highlighting = True
            self.assertEqual(pg_scene.heatmap_mode, "THICKNESS")

        pg_scene.show_ghost = False
        self.assertFalse(gm.is_enabled())

        # Regression test: real SpaceView3D shading switch uses enum 'VERTEX' without ID props
        bpy.ops.wm.read_factory_settings(use_empty=False)
        spaces = [
            s
            for scr in bpy.data.screens
            for a in scr.areas
            if a.type == "VIEW_3D"
            for s in a.spaces
            if s.type == "VIEW_3D"
        ]
        self.assertGreater(len(spaces), 0)
        sp = spaces[0]
        orig_ct = str(sp.shading.color_type)
        clear_viewport_shading_cache()
        _apply_viewport_shading_to_space(sp, True)
        self.assertEqual(sp.shading.color_type, "VERTEX")
        _apply_viewport_shading_to_space(sp, False)
        self.assertEqual(sp.shading.color_type, orig_ct)

    def test_08_watertight_remesh_manifold_audit_and_export_roundtrip(self) -> None:
        """Commit voxel remesh, audit manifoldness, export STL/3MF, and re-import STL."""
        from printguard.core.units import get_object_bbox_mm

        obj, groups = build_synthetic_miniature("ExportMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.auto_select_fragile(use_support_risk=False)
            bpy.ops.printguard.manifold_audit()
            self.assertTrue(obj.printguard.audit_done)

        pg_scene.keep_original_backup = True
        pg_scene.voxel_remesh_enabled = True
        pg_scene.voxel_size_mm = 0.15

        # Intentionally deselect obj to verify export_for_print handles selection safely
        obj.select_set(False)
        bpy.context.view_layer.objects.active = None

        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "mini_test.stl")
            pg_scene.export_format = "STL"
            with _op_override(obj):
                res_exp_stl = bpy.ops.printguard.export_print(filepath=stl_path)
            self.assertEqual(res_exp_stl, {"FINISHED"})
            self.assertTrue(os.path.isfile(stl_path))
            self.assertGreater(os.path.getsize(stl_path), 1000)

            ready_obj = bpy.context.view_layer.objects.active
            self.assertIsNotNone(ready_obj)
            assert ready_obj is not None
            self.assertTrue(ready_obj.name.endswith("_PrintReady"))
            self.assertFalse(pg_scene.show_highlighting)
            self.assertNotIn("PG_ThicknessHeatmap", ready_obj.data.color_attributes)
            self.assertFalse(ready_obj.printguard.has_analysis)
            self.assertTrue(ready_obj.printguard.audit_watertight)
            self.assertEqual(ready_obj.printguard.audit_non_manifold, 0)
            self.assertEqual(ready_obj.printguard.audit_boundary, 0)
            self.assertGreater(ready_obj.printguard.audit_volume_mm3, 0.0)
            expected_bbox = get_object_bbox_mm(ready_obj, scene)

            # 3MF export from original editable object
            threemf_path = os.path.join(tmpdir, "mini_test.3mf")
            pg_scene.export_format = "3MF"
            with _op_override(obj):
                res_exp_3mf = bpy.ops.printguard.export_print(filepath=threemf_path)
            self.assertEqual(res_exp_3mf, {"FINISHED"})
            self.assertTrue(os.path.isfile(threemf_path))
            self.assertGreater(os.path.getsize(threemf_path), 500)
            with zipfile.ZipFile(threemf_path, "r") as zf:
                self.assertIn("3D/3dmodel.model", set(zf.namelist()))
                model_root = ET.fromstring(zf.read("3D/3dmodel.model"))
                self.assertEqual(model_root.attrib.get("unit"), "millimeter")

            # STL round-trip re-import into a fresh scene
            _clear_scene()
            res_imp = bpy.ops.wm.stl_import(filepath=stl_path, global_scale=0.001)
            self.assertEqual(res_imp, {"FINISHED"})
            imp_obj = bpy.context.active_object
            self.assertIsNotNone(imp_obj)
            assert imp_obj is not None
            self.assertGreater(len(imp_obj.data.vertices), 100)
            actual_bbox = get_object_bbox_mm(imp_obj, bpy.context.scene)
            for exp_dim, act_dim in zip(expected_bbox, actual_bbox, strict=True):
                self.assertAlmostEqual(exp_dim, act_dim, delta=0.15)

        self.assertGreater(len(groups["torso"]), 0)

    def test_09_heuristic_debug_printouts(self) -> None:
        """Verify PG_DebugLog and DiagnosticsManager.get_formatted_report across pipeline."""
        from printguard.core.diagnostics import (
            DEBUG_TEXT_BLOCK_NAME,
            get_diagnostics_manager,
        )

        obj, _ = build_synthetic_miniature("DebugMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard
        pg_scene.voxel_size_mm = 0.2

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.auto_select_fragile(use_support_risk=False)
            bpy.ops.printguard.finalize_mesh()

        with _op_override(obj):
            self.assertEqual(bpy.ops.printguard.debug_clear(), {"FINISHED"})
            self.assertEqual(bpy.ops.printguard.debug_snapshot(), {"FINISHED"})
            self.assertEqual(bpy.ops.printguard.debug_copy(), {"FINISHED"})

        self.assertIn(DEBUG_TEXT_BLOCK_NAME, bpy.data.texts)
        log_text = bpy.data.texts[DEBUG_TEXT_BLOCK_NAME].as_string()
        for header in (
            "[PrintGuard Debug: Scale & Mesh]",
            "[PrintGuard Debug: Thickness & Support Risk]",
            "[PrintGuard Debug: Thickening]",
            "[PrintGuard Debug: Region Stack Summary]",
            "[PrintGuard Debug: Finalize & Export]",
        ):
            self.assertIn(header, log_text)
        self.assertNotIn("nan", log_text.lower())
        self.assertNotIn("inf", log_text.lower())

        dm = get_diagnostics_manager()
        key = obj.data.as_pointer()
        for sec in ("scale", "thickness", "selection", "stack", "finalize", "full"):
            sec_txt = dm.get_formatted_report(key, section=sec)
            self.assertTrue(sec_txt.strip(), f"Expected non-empty report for section={sec}")

        with _op_override(obj):
            self.assertEqual(bpy.ops.printguard.debug_clear(), {"FINISHED"})
        self.assertEqual(bpy.data.texts[DEBUG_TEXT_BLOCK_NAME].as_string(), "")

    def test_10_background_thread_analysis_and_cancellation(self) -> None:
        """Verify background-thread raycast analysis matches sync results and supports cancel."""
        import threading
        import time

        from printguard.core.async_jobs import BackgroundJob
        from printguard.core.thickness import (
            analyze_blender_object,
            capture_analysis_snapshot,
            commit_analysis_result,
            run_analysis_worker,
        )

        obj, _ = build_synthetic_miniature("AsyncMini")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        # 1. Run synchronous baseline
        sync_thick, sync_risk, _ = analyze_blender_object(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )

        # 2. Run identical snapshot inside a BackgroundJob worker thread
        snapshot = capture_analysis_snapshot(
            obj,
            scene,
            danger_mm=pg_scene.danger_mm,
            safe_mm=pg_scene.safe_mm,
            overhang_angle_deg=pg_scene.overhang_angle_deg,
            caution_mm=pg_scene.caution_mm,
            force_rebuild=True,
        )
        progress_samples: list[float] = []

        def _worker(pcb, cev):
            def _wrapped(frac, msg):
                progress_samples.append(frac)
                pcb(frac, msg)

            return run_analysis_worker(snapshot, progress_cb=_wrapped, cancel_event=cev)

        job = BackgroundJob("AsyncAnalysisTest", _worker).start()
        job.join(timeout=10.0)
        self.assertTrue(job.is_done())
        self.assertFalse(job.is_cancelled)
        self.assertIsNone(job.error)
        self.assertGreater(len(progress_samples), 2)
        self.assertAlmostEqual(job.get_state()[0], 1.0, places=3)

        commit_analysis_result(obj, scene, job.result)
        self.assertTrue(np.allclose(job.result.thickness_mm, sync_thick, atol=1e-5))
        self.assertTrue(np.allclose(job.result.support_risk, sync_risk, atol=1e-5))

        # 3. Pre-cancelled job aborts immediately without mutating object
        ev = threading.Event()
        ev.set()
        cancel_job = BackgroundJob(
            "CancelledAnalysisTest",
            lambda pcb, cev: run_analysis_worker(snapshot, progress_cb=pcb, cancel_event=ev),
        ).start()
        t0 = time.perf_counter()
        cancel_job.join(timeout=2.0)
        self.assertTrue(cancel_job.is_done())
        self.assertTrue(cancel_job.is_cancelled)
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_11_all_heavy_operators_async_and_cache_validity(self) -> None:
        """Verify all heavy operators use PG_AsyncModalMixin and overlay/audit parity."""
        from printguard.core.finalize import (
            audit_manifold,
            audit_manifold_from_arrays,
            capture_manifold_snapshot,
        )
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.operators.analysis_ops import (
            PG_OT_analyze_fragility,
            PG_OT_normalize_scale,
            PG_OT_set_target_height,
        )
        from printguard.operators.async_modal import PG_AsyncModalMixin
        from printguard.operators.debug_ops import PG_OT_debug_copy, PG_OT_debug_snapshot
        from printguard.operators.export_ops import (
            PG_OT_export_print,
            PG_OT_finalize_mesh,
            PG_OT_manifold_audit,
        )
        from printguard.operators.selection_ops import (
            PG_OT_auto_select_fragile,
            PG_OT_delete_highlighted,
            PG_OT_invert_selection,
        )
        from printguard.viewport.overlay import update_heatmap_overlay

        for op_cls in (
            PG_OT_analyze_fragility,
            PG_OT_normalize_scale,
            PG_OT_set_target_height,
            PG_OT_auto_select_fragile,
            PG_OT_delete_highlighted,
            PG_OT_invert_selection,
            PG_OT_manifold_audit,
            PG_OT_finalize_mesh,
            PG_OT_export_print,
            PG_OT_debug_snapshot,
            PG_OT_debug_copy,
        ):
            self.assertTrue(
                issubclass(op_cls, PG_AsyncModalMixin),
                f"{op_cls.__name__} must subclass PG_AsyncModalMixin",
            )

        obj, _ = build_synthetic_miniature("AsyncAuditMini")
        scene = bpy.context.scene
        cache = get_mesh_cache()

        # update_heatmap_overlay on a cold cache must NOT trigger synchronous BVH/graph build
        scene.printguard.heatmap_mode = "THICKNESS"
        update_heatmap_overlay(obj, scene)
        self.assertIsNone(cache.get_valid(obj, scene))

        # get_valid must detect scale changes as stale
        cache.get_or_build(obj, scene)
        self.assertIsNotNone(cache.get_valid(obj, scene))
        obj.scale = (1.5, 1.5, 1.5)
        bpy.context.view_layer.update()
        self.assertIsNone(cache.get_valid(obj, scene))
        obj.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

        # Pure-NumPy manifold audit matches bmesh audit_manifold
        sync_rep = audit_manifold(obj, scene)
        snap = capture_manifold_snapshot(obj, scene)
        arr_rep = audit_manifold_from_arrays(
            snap.verts, snap.tris, snap.edges, snap.local_to_mm, face_count=snap.face_count
        )
        self.assertEqual(arr_rep.is_watertight, sync_rep.is_watertight)
        self.assertEqual(arr_rep.non_manifold_edges, sync_rep.non_manifold_edges)
        self.assertEqual(arr_rep.boundary_edges, sync_rep.boundary_edges)
        self.assertEqual(arr_rep.loose_islands, sync_rep.loose_islands)
        self.assertAlmostEqual(arr_rep.volume_mm3, sync_rep.volume_mm3, delta=0.05)

    def test_12_live_spread_thickening_and_model_change_highlights(self) -> None:
        """Verify live spread expansion, post-thickening heatmap colors, and model edits."""
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.core.picking import pick_seed_from_ray
        from printguard.state.properties import handle_external_object_update
        from printguard.viewport.overlay import COLOR_ATTR_NAME

        def _read_colors(mesh_obj) -> np.ndarray:
            ca = mesh_obj.data.color_attributes.get(COLOR_ATTR_NAME)
            self.assertIsNotNone(ca)
            assert ca is not None
            arr = np.empty(len(mesh_obj.data.vertices) * 4, dtype=np.float32)
            ca.data.foreach_get("color", arr)
            return arr.reshape((len(mesh_obj.data.vertices), 4))

        obj = _build_connected_fin_block("HighlightFin")
        scene = bpy.context.scene
        pg_scene = scene.printguard

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()

        entry = get_mesh_cache().get(obj)
        assert entry is not None and entry.thickness_mm is not None
        baseline_thickness = entry.thickness_mm.copy()
        baseline_fragile = int(obj.printguard.last_fragile_count)

        # Pick thin fin tip with Smart Click ON (>32 flooded seeds if connected or >=1 seed)
        verts_mm = entry.graph.verts * 1000.0
        fin_mask = verts_mm[:, 0] > 10.5
        fin_vert = int(np.flatnonzero(fin_mask & (entry.thickness_mm < pg_scene.danger_mm))[0])
        p = entry.graph.verts[fin_vert]
        n = entry.graph.normals[fin_vert]
        with _op_override(obj):
            res = pick_seed_from_ray(
                obj,
                scene,
                ray_origin_local=tuple((p + 0.002 * n).tolist()),
                ray_dir_local=tuple((-n).tolist()),
                mode="NEW",
                smart_click=False,
            )
        self.assertTrue(res.hit)
        reg = obj.printguard.regions[0]
        reg.falloff_mm = 1.5
        reg.target_thickness_mm = 1.6

        # 1. Increasing spread_mm expands both stat_vertex_count AND heatmap highlights in all modes
        for mode in ("SELECTION_MASK", "THICKNESS", "SUPPORT_RISK"):
            with _op_override(obj):
                pg_scene.heatmap_mode = mode
                reg.spread_mm = 1.5
            cnt_small = int(reg.stat_vertex_count)
            col_small = _read_colors(obj)

            with _op_override(obj):
                reg.spread_mm = 7.0
            cnt_large = int(reg.stat_vertex_count)
            col_large = _read_colors(obj)

            self.assertGreater(cnt_large, cnt_small)
            changed_verts = int(
                np.sum(np.linalg.norm(col_large[:, :3] - col_small[:, :3], axis=1) > 0.15)
            )
            self.assertGreater(
                changed_verts,
                10,
                f"Spread growth should visibly update {COLOR_ATTR_NAME} in {mode} mode",
            )

        # 2. Thickening updates deformed thickness & THICKNESS heatmap colors cleanly
        with _op_override(obj):
            pg_scene.heatmap_mode = "THICKNESS"
            reg.thickness_mode = "MIN_FLOOR"
            reg.target_thickness_mm = 0.35
        col_unthickened = _read_colors(obj)

        with _op_override(obj):
            reg.target_thickness_mm = 1.6
        col_thickened = _read_colors(obj)

        self.assertTrue(np.allclose(entry.thickness_mm, baseline_thickness, atol=1e-6))
        assert entry.deformed_thickness_mm is not None
        thin_fin_verts = np.flatnonzero(fin_mask & (baseline_thickness < pg_scene.danger_mm))
        other_fin = int(next(v for v in thin_fin_verts if int(v) != fin_vert))
        self.assertGreater(
            float(entry.deformed_thickness_mm[other_fin]),
            float(baseline_thickness[other_fin]) + 0.5,
        )
        self.assertLess(int(obj.printguard.last_fragile_count), baseline_fragile)
        # Thickened thin fin vertices transition from danger red (R>G) to safe green/teal (G>R)
        self.assertGreater(
            float(col_unthickened[other_fin, 0]), float(col_unthickened[other_fin, 1])
        )
        self.assertGreater(
            float(col_thickened[other_fin, 1]), float(col_thickened[other_fin, 0])
        )

        # Also verify ADDITIVE & BACKFACE_WEIGHTED update deformed_thickness_mm and heatmap
        with _op_override(obj):
            reg.thickness_mode = "ADDITIVE"
            reg.delta_thickness_mm = 1.2
        assert entry.deformed_thickness_mm is not None
        self.assertGreater(
            float(entry.deformed_thickness_mm[fin_vert]),
            float(baseline_thickness[fin_vert]) + 0.5,
        )

        with _op_override(obj):
            reg.thickness_mode = "BACKFACE_WEIGHTED"
            reg.target_thickness_mm = 1.6
        assert entry.deformed_thickness_mm is not None
        self.assertGreater(float(entry.deformed_thickness_mm[fin_vert]), 1.2)

        # Also verify thickening enlargement expands highlighted vertex coverage cleanly
        with _op_override(obj):
            pg_scene.heatmap_mode = "SELECTION_MASK"
            reg.spread_mm = 0.5
            reg.falloff_mm = 0.5
            reg.thickness_mode = "MIN_FLOOR"
            reg.target_thickness_mm = 0.8
        cnt_thin_tgt = int(reg.stat_vertex_count)

        with _op_override(obj):
            reg.target_thickness_mm = 3.0
        cnt_thick_tgt = int(reg.stat_vertex_count)
        self.assertGreater(cnt_thick_tgt, cnt_thin_tgt)
        self.assertEqual(int(obj.printguard.last_flipped_faces), 0)

        # Restore larger spread for threshold/external checks
        with _op_override(obj):
            pg_scene.heatmap_mode = "THICKNESS"
            reg.spread_mm = 7.0
            reg.falloff_mm = 1.5
            reg.target_thickness_mm = 1.6

        # 3. Threshold changes, region enable toggle, and clear_seeds update PG_ThicknessHeatmap
        col_before_thresh = _read_colors(obj)
        with _op_override(obj):
            pg_scene.danger_mm = 2.0
            pg_scene.safe_mm = 3.0
        col_after_thresh = _read_colors(obj)
        thresh_diff = float(
            np.max(np.linalg.norm(col_after_thresh[:, :3] - col_before_thresh[:, :3], axis=1))
        )
        self.assertGreater(thresh_diff, 0.2)

        with _op_override(obj):
            pg_scene.danger_mm = 0.7
            pg_scene.safe_mm = 1.1
            reg.thickness_mode = "MIN_FLOOR"
            reg.target_thickness_mm = 1.6
            reg.enabled = False
        col_disabled = _read_colors(obj)
        self.assertGreater(float(col_disabled[other_fin, 0]), float(col_disabled[other_fin, 1]))

        with _op_override(obj):
            reg.enabled = True
        col_reenabled = _read_colors(obj)
        self.assertGreater(
            float(col_reenabled[other_fin, 1]), float(col_reenabled[other_fin, 0])
        )

        # 4. External shape key mute, uniform scale, and rotation keep highlight in sync
        sk = obj.data.shape_keys
        assert sk is not None and "PrintGuard" in sk.key_blocks
        sk.key_blocks["PrintGuard"].mute = True
        bpy.context.view_layer.update()
        kind_sk = handle_external_object_update(
            obj, scene, is_geometry=True, is_transform=False, allow_async=False
        )
        self.assertEqual(kind_sk, "SHAPE_KEY")
        col_muted = _read_colors(obj)
        self.assertGreater(float(col_muted[other_fin, 0]), float(col_muted[other_fin, 1]))

        sk.key_blocks["PrintGuard"].mute = False
        bpy.context.view_layer.update()
        handle_external_object_update(
            obj, scene, is_geometry=True, is_transform=False, allow_async=False
        )
        col_unmuted = _read_colors(obj)
        self.assertGreater(float(col_unmuted[other_fin, 1]), float(col_unmuted[other_fin, 0]))

        # Uniform scale up changes thickness -> RESCALED
        obj.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        kind_scale = handle_external_object_update(
            obj, scene, is_geometry=False, is_transform=True, allow_async=False
        )
        self.assertEqual(kind_scale, "RESCALED")
        self.assertAlmostEqual(
            float(entry.thickness_mm[fin_vert]),
            float(baseline_thickness[fin_vert]) * 2.0,
            delta=0.05,
        )

        # Rotation updates world overhang normals -> ROTATED
        obj.rotation_euler = (np.pi / 2.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        kind_rot = handle_external_object_update(
            obj, scene, is_geometry=False, is_transform=True, allow_async=False
        )
        self.assertEqual(kind_rot, "ROTATED")

        # Clear seeds restores baseline heatmap colors
        with _op_override(obj):
            bpy.ops.printguard.clear_seeds()
        self.assertIsNone(entry.deformed_thickness_mm)

    def test_13_background_finalize_worker_and_cancellation(self) -> None:
        """Verify background subprocess Commit & Repair, STL export, in-place bake, and cancel."""
        import threading
        import time

        from printguard.core.async_jobs import BackgroundJob
        from printguard.core.finalize import (
            capture_finalize_snapshot,
            cleanup_finalize_snapshot,
            commit_finalize_result,
            run_finalize_worker,
        )

        obj, _ = build_synthetic_miniature("BgFinalizeMini")
        scene = bpy.context.scene

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.auto_select_fragile(use_support_risk=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "bg_export.stl")
            snap = capture_finalize_snapshot(
                obj,
                scene,
                keep_backup=True,
                voxel_remesh=True,
                voxel_size_mm=0.20,
                adaptivity=0.0,
                decimate_ratio=1.0,
                export_filepath=stl_path,
                export_format="STL",
            )
            worker_tids: list[int] = []

            def _worker(pcb, cev):
                worker_tids.append(threading.get_ident())
                return run_finalize_worker(snap, progress_cb=pcb, cancel_event=cev)

            job = BackgroundJob("BgFinalizeTest", _worker).start()
            job.join(timeout=30.0)
            self.assertTrue(job.is_done())
            self.assertIsNone(job.error, f"Background finalize error: {job.error}")
            self.assertNotEqual(worker_tids[0], threading.get_ident())

            target, rep = commit_finalize_result(obj, scene, snap, job.result)
            self.assertTrue(target.name.endswith("_PrintReady"))
            self.assertNotIn("PG_ThicknessHeatmap", target.data.color_attributes)
            self.assertFalse(target.printguard.has_analysis)
            self.assertTrue(rep.is_watertight)
            self.assertEqual(rep.non_manifold_edges, 0)
            self.assertEqual(rep.boundary_edges, 0)
            self.assertGreater(rep.volume_mm3, 0.0)
            self.assertTrue(os.path.isfile(stl_path))
            self.assertGreater(os.path.getsize(stl_path), 1000)
            self.assertFalse(os.path.exists(snap.temp_dir))

        # 2. keep_backup=False & voxel_remesh=False path strips heatmap & clears analysis
        snap_in_place = capture_finalize_snapshot(
            obj,
            scene,
            keep_backup=False,
            voxel_remesh=False,
            decimate_ratio=1.0,
        )
        res_in_place = run_finalize_worker(snap_in_place)
        baked_target, rep2 = commit_finalize_result(obj, scene, snap_in_place, res_in_place)
        self.assertEqual(baked_target.as_pointer(), obj.as_pointer())
        self.assertIsNone(obj.data.shape_keys)
        self.assertNotIn("PG_ThicknessHeatmap", obj.data.color_attributes)
        self.assertFalse(obj.printguard.has_analysis)
        self.assertGreater(rep2.face_count, 0)
        self.assertFalse(os.path.exists(snap_in_place.temp_dir))

        # 3. Pre-cancelled finalize aborts immediately and cleans temp_dir
        snap_cancel = capture_finalize_snapshot(
            obj,
            scene,
            keep_backup=True,
            voxel_remesh=True,
            voxel_size_mm=0.20,
        )
        ev = threading.Event()
        ev.set()
        cancel_job = BackgroundJob(
            "BgFinalizeCancel",
            lambda pcb, cev: run_finalize_worker(snap_cancel, progress_cb=pcb, cancel_event=cev),
        )
        cancel_job.cancel_event.set()
        cancel_job.start()
        t0 = time.perf_counter()
        cancel_job.join(timeout=2.0)
        cleanup_finalize_snapshot(snap_cancel)
        self.assertTrue(cancel_job.is_done())
        self.assertTrue(cancel_job.is_cancelled)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertFalse(os.path.exists(snap_cancel.temp_dir))

    def test_14_delete_highlighted_area_and_watertight_cap(self) -> None:
        """Delete attached protrusion & floating island, preserving watertightness and regions."""
        from printguard.core.async_jobs import BackgroundJob
        from printguard.core.finalize import audit_manifold
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.core.mesh_edit import (
            DeleteHighlightedPayload,
            run_delete_highlighted_worker,
        )
        from printguard.core.units import get_object_local_to_mm
        from printguard.state.properties import get_region_seeds, set_region_seeds
        from printguard.viewport.overlay import COLOR_ATTR_NAME

        scene = bpy.context.scene

        # Case A: Clean watertight manifold block with attached thin fin protrusion
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=0.010)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
        for v in bm.verts:
            v.co.x += 0.005
            v.co.z += 0.005
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        cap_faces = [
            f
            for f in bm.faces
            if f.normal.x > 0.9
            and abs(f.calc_center_median().y) < 0.0022
            and abs(f.calc_center_median().z - 0.005) < 0.0022
        ]
        geom = list(cap_faces) + list({e for f in cap_faces for e in f.edges})
        ret = bmesh.ops.extrude_face_region(bm, geom=geom)
        ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
        for v in ext_verts:
            v.co.x += 0.006
            v.co.y *= 0.15
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        fin_mesh = bpy.data.meshes.new("DeleteFinBlockMesh")
        bm.to_mesh(fin_mesh)
        bm.free()
        fin_obj = bpy.data.objects.new("DeleteFinBlock", fin_mesh)
        scene.collection.objects.link(fin_obj)

        pre_audit_fin = audit_manifold(fin_obj, scene)
        self.assertTrue(pre_audit_fin.is_watertight)

        with _op_override(fin_obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.region_add()

        pre_v_count = len(fin_obj.data.vertices)
        fin_verts = np.array([tuple(v.co) for v in fin_obj.data.vertices], dtype=np.float32)
        fin_seeds = [int(i) for i in np.flatnonzero(fin_verts[:, 0] > 0.0105)]
        self.assertGreater(len(fin_seeds), 0)

        reg_fin = fin_obj.printguard.regions[0]
        reg_fin.spread_mm = 0.0
        reg_fin.falloff_mm = 0.0
        set_region_seeds(reg_fin, fin_seeds)

        with _op_override(fin_obj):
            res = bpy.ops.printguard.delete_highlighted(cap_holes=True)
        self.assertEqual(res, {"FINISHED"})
        self.assertLess(len(fin_obj.data.vertices), pre_v_count)
        self.assertEqual(len(fin_obj.printguard.regions), 0)

        remaining_co = np.array([tuple(v.co) for v in fin_obj.data.vertices], dtype=np.float32)
        self.assertLess(float(np.max(remaining_co[:, 0])), 0.0115)

        rep_fin = audit_manifold(fin_obj, scene)
        self.assertTrue(rep_fin.is_watertight)
        self.assertEqual(rep_fin.non_manifold_edges, 0)
        self.assertEqual(rep_fin.boundary_edges, 0)
        self.assertEqual(rep_fin.loose_verts, 0)
        self.assertGreater(rep_fin.volume_mm3, 0.0)
        self.assertFalse(rep_fin.inverted_normals)

        cached_fin = get_mesh_cache().get_valid(fin_obj, scene)
        self.assertIsNotNone(cached_fin)
        assert cached_fin is not None
        self.assertIsNotNone(cached_fin.thickness_mm)
        assert cached_fin.thickness_mm is not None
        self.assertEqual(len(cached_fin.thickness_mm), len(fin_obj.data.vertices))
        self.assertTrue(np.all(np.isfinite(cached_fin.thickness_mm)))
        self.assertIn(COLOR_ATTR_NAME, fin_obj.data.color_attributes)
        self.assertEqual(
            len(fin_obj.data.color_attributes[COLOR_ATTR_NAME].data),
            len(fin_obj.data.vertices),
        )

        # Case B: Multi-region stack + disconnected hair removal + BackgroundJob parity
        mini_obj, groups = build_synthetic_miniature("DeleteHairMini")
        with _op_override(mini_obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.region_add()
            bpy.ops.printguard.region_add()

        cape_reg = mini_obj.printguard.regions[0]
        cape_reg.name = "Cape"
        cape_reg.spread_mm = 2.0
        cape_reg.target_thickness_mm = 1.2
        set_region_seeds(cape_reg, groups["cape"])

        hair_reg = mini_obj.printguard.regions[1]
        hair_reg.name = "StrayHair"
        hair_reg.spread_mm = 0.0
        hair_reg.falloff_mm = 0.0
        set_region_seeds(hair_reg, groups["hair"])
        mini_obj.printguard.active_region_index = 1

        entry_mini = get_mesh_cache().get_valid(mini_obj, scene)
        self.assertIsNotNone(entry_mini)
        assert entry_mini is not None
        local_to_mm, _ = get_object_local_to_mm(mini_obj, scene)
        mat3 = np.array(
            mini_obj.matrix_world.to_3x3().inverted().transposed(), dtype=np.float32
        )
        bg_payload = DeleteHighlightedPayload(
            obj_name=mini_obj.name,
            region_index=1,
            local_to_mm=float(local_to_mm),
            world_normal_mat3=mat3,
            verts=entry_mini.graph.verts,
            tris=entry_mini.graph.tris,
            graph=entry_mini.graph,
            seeds=list(groups["hair"]),
            spread_mm=0.0,
            falloff_mm=0.0,
            crease_stop_enabled=True,
            crease_angle_deg=70.0,
            cap_holes=True,
            danger_mm=float(scene.printguard.danger_mm),
            safe_mm=float(scene.printguard.safe_mm),
            overhang_angle_deg=float(scene.printguard.overhang_angle_deg),
            old_thickness_mm=entry_mini.thickness_mm,
            old_ao_openness=entry_mini.ao_openness,
            old_outward_hit_mask=entry_mini.outward_hit_mask,
        )
        bg_job = BackgroundJob(
            "BgDeleteTest",
            lambda pcb, cev: run_delete_highlighted_worker(
                bg_payload, progress_cb=pcb, cancel_event=cev
            ),
        ).start()
        bg_job.join(timeout=15.0)
        self.assertTrue(bg_job.is_done())
        self.assertIsNone(bg_job.error)
        self.assertIsNotNone(bg_job.result)

        with _op_override(mini_obj):
            res_hair = bpy.ops.printguard.delete_highlighted(cap_holes=True)
        self.assertEqual(res_hair, {"FINISHED"})
        self.assertEqual(len(mini_obj.data.vertices), len(bg_job.result.delete_result.verts))

        mini_co = np.array([tuple(v.co) for v in mini_obj.data.vertices], dtype=np.float32)
        # Verify exact hair group removal count matches worker result
        self.assertEqual(
            int(bg_job.result.delete_result.deleted_vert_count), len(groups["hair"])
        )
        self.assertEqual(len(mini_obj.printguard.regions), 1)
        surviving_cape = mini_obj.printguard.regions[0]
        cape_seeds_after = get_region_seeds(surviving_cape)
        self.assertGreater(len(cape_seeds_after), 0)
        self.assertLess(max(cape_seeds_after), len(mini_co))
        self.assertGreaterEqual(surviving_cape.stat_avg_after_mm, surviving_cape.stat_avg_before_mm)
        self.assertEqual(surviving_cape.stat_flipped_faces, 0)

        rep_mini = audit_manifold(mini_obj, scene)
        self.assertTrue(rep_mini.is_watertight)
        self.assertEqual(rep_mini.non_manifold_edges, 0)
        self.assertEqual(rep_mini.boundary_edges, 0)

        # Case C: Guard against deleting the entire mesh
        with _op_override(fin_obj):
            bpy.ops.printguard.region_add()
        guard_reg = fin_obj.printguard.regions[0]
        all_verts_before = len(fin_obj.data.vertices)
        set_region_seeds(guard_reg, list(range(all_verts_before)))
        with _op_override(fin_obj):
            res_all = bpy.ops.printguard.delete_highlighted()
        self.assertEqual(res_all, {"CANCELLED"})
        self.assertEqual(len(fin_obj.data.vertices), all_verts_before)

    def test_15_thickening_threshold_excludes_thicker_features(self) -> None:
        """Threshold filter thickens thin bowstring while leaving thicker bow untouched."""
        from printguard.core.mesh_cache import get_mesh_cache
        from printguard.state.properties import set_region_seeds
        from printguard.viewport.overlay import COLOR_ATTR_NAME

        scene = bpy.context.scene
        pg_scene = scene.printguard
        pg_scene.printer_preset = "RESIN_SLA"

        bm = bmesh.new()
        string_verts = _create_subdivided_box_bm(
            bm, center=(0.0, 0.0, 0.010), size=(0.00030, 0.00030, 0.010), cuts=3
        )
        bow_verts = _create_subdivided_box_bm(
            bm, center=(0.0, 0.003, 0.010), size=(0.00100, 0.00200, 0.010), cuts=3
        )
        bm.verts.index_update()
        bm.normal_update()
        string_idx = np.array([v.index for v in string_verts], dtype=np.int32)
        bow_idx = np.array([v.index for v in bow_verts], dtype=np.int32)

        mesh = bpy.data.meshes.new("BowAndStringMesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("BowAndString", mesh)
        scene.collection.objects.link(obj)

        with _op_override(obj):
            bpy.ops.printguard.analyze_fragility()
            bpy.ops.printguard.region_add()

        entry = get_mesh_cache().get_valid(obj, scene)
        self.assertIsNotNone(entry)
        assert entry is not None and entry.thickness_mm is not None
        # Confirm string (< 0.65 mm) and bow (>= 0.70 mm) separate cleanly at 0.68 mm
        self.assertLess(float(np.max(entry.thickness_mm[string_idx])), 0.65)
        self.assertGreater(float(np.min(entry.thickness_mm[bow_idx])), 0.70)

        reg = obj.printguard.regions[0]
        all_seeds = [int(i) for i in range(len(obj.data.vertices))]
        with _op_override(obj):
            set_region_seeds(reg, all_seeds)
            reg.spread_mm = 5.0
            reg.falloff_mm = 0.0
            reg.thickness_mode = "MIN_FLOOR"
            reg.target_thickness_mm = 1.2
            pg_scene.heatmap_mode = "SELECTION_MASK"

        base_co = entry.graph.verts

        # 1. Threshold OFF: both bowstring and bow limb thicken toward 1.2 mm
        sk_co = np.empty(len(base_co) * 3, dtype=np.float32)
        obj.data.shape_keys.key_blocks["PrintGuard"].data.foreach_get("co", sk_co)
        disp_off_mm = np.linalg.norm(sk_co.reshape((-1, 3)) - base_co, axis=1) * 1000.0
        self.assertGreater(float(np.mean(disp_off_mm[string_idx])), 0.25)
        self.assertGreater(float(np.max(disp_off_mm[bow_idx])), 0.05)

        # 2. Threshold ON (0.68 mm): bowstring thickens while bow limb stays at 0.000 mm
        with _op_override(obj):
            reg.thicken_threshold_enabled = True
            reg.thicken_threshold_mm = 0.68

        obj.data.shape_keys.key_blocks["PrintGuard"].data.foreach_get("co", sk_co)
        disp_on_mm = np.linalg.norm(sk_co.reshape((-1, 3)) - base_co, axis=1) * 1000.0
        self.assertGreater(float(np.mean(disp_on_mm[string_idx])), 0.25)
        self.assertLess(float(np.max(disp_on_mm[bow_idx])), 1e-4)
        self.assertEqual(int(reg.stat_vertex_count), len(string_idx))

        # Heatmap SELECTION_MASK removes excluded bow limb from active highlight
        ca = obj.data.color_attributes[COLOR_ATTR_NAME]
        cols = np.empty(len(base_co) * 4, dtype=np.float32)
        ca.data.foreach_get("color", cols)
        cols = cols.reshape((-1, 4))
        # String is highlighted cyan (B >> R), while excluded bow limb is neutral slate (B ~= R)
        self.assertGreater(float(np.mean(cols[string_idx, 2] - cols[string_idx, 0])), 0.50)
        self.assertLess(float(np.max(np.abs(cols[bow_idx, 2] - cols[bow_idx, 0]))), 0.15)
        self.assertLess(float(np.max(cols[bow_idx, 2])), 0.60)

        # 3. ADDITIVE mode also respects threshold
        with _op_override(obj):
            reg.thickness_mode = "ADDITIVE"
            reg.delta_thickness_mm = 0.5
        obj.data.shape_keys.key_blocks["PrintGuard"].data.foreach_get("co", sk_co)
        disp_add_mm = np.linalg.norm(sk_co.reshape((-1, 3)) - base_co, axis=1) * 1000.0
        self.assertGreater(float(np.mean(disp_add_mm[string_idx])), 0.15)
        self.assertLess(float(np.max(disp_add_mm[bow_idx])), 1e-4)


def run_all_integration_tests(verbosity: int = 2) -> bool:
    """Run TestPrintGuardBlenderCLI via unittest and return True iff all tests pass."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPrintGuardBlenderCLI)
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return result.wasSuccessful()
