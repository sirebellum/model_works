"""Automated tests for exhibit.py output defaults and sibling image discovery."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import exhibit
import numpy as np
import pyvista as pv
from PIL import Image


def _write_cube_stl(stl_path: Path) -> Path:
    """Create a small binary/ASCII STL cube file at `stl_path`."""
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    pv.Cube().triangulate().save(str(stl_path))
    return stl_path


def _write_solid_png(img_path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Path:
    """Create a solid-color PNG file at `img_path`."""
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, rgb).save(img_path, format="PNG")
    return img_path


def _bottom_strip_rgb(gif_path: Path, stl_ratio: float = 0.75) -> np.ndarray:
    """Return the RGB pixel array for the bottom strip of frame 0 of `gif_path`."""
    with Image.open(gif_path) as gif:
        gif.seek(0)
        rgb = np.asarray(gif.convert("RGB"), dtype=np.uint8)
    top_h = round(rgb.shape[0] * stl_ratio)
    return rgb[top_h:, :, :]


def _has_strong_red(pixels: np.ndarray) -> bool:
    """Return True if any pixel in `pixels` is predominantly bright red."""
    mask = (pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 60) & (pixels[:, :, 2] < 60)
    return bool(mask.any())


def _has_strong_green(pixels: np.ndarray) -> bool:
    """Return True if any pixel in `pixels` is predominantly bright green."""
    mask = (pixels[:, :, 1] > 200) & (pixels[:, :, 0] < 60) & (pixels[:, :, 2] < 60)
    return bool(mask.any())


class TestExhibitDefaults(unittest.TestCase):
    """Verify default output naming/location and sibling image auto-discovery."""

    def test_default_exhibit_output_path(self) -> None:
        self.assertEqual(
            exhibit.default_exhibit_output_path(Path("/models/sub/hero.stl")),
            Path("/models/sub/hero_exhibit.gif"),
        )
        self.assertEqual(
            exhibit.default_exhibit_output_path(Path("rel/dir/mini.stl")),
            Path("rel/dir/mini_exhibit.gif"),
        )
        self.assertEqual(
            exhibit.default_exhibit_output_path(Path("my.model.stl")),
            Path("my.model_exhibit.gif"),
        )

    def test_cli_single_stl_defaults_output_next_to_input_and_picks_up_sibling_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models" / "dragon"
            other_cwd = root / "cwd"
            other_cwd.mkdir(parents=True)

            stl_path = _write_cube_stl(model_dir / "dragon.stl")
            _write_solid_png(model_dir / "ref.png", (255, 0, 0))

            prev_cwd = Path.cwd()
            try:
                os.chdir(other_cwd)
                exit_code = exhibit.main([str(stl_path), "--width", "120", "--height", "160", "--frames", "2"])
            finally:
                os.chdir(prev_cwd)

            self.assertEqual(exit_code, 0)
            expected_gif = model_dir / "dragon_exhibit.gif"
            self.assertTrue(expected_gif.is_file())
            self.assertFalse((other_cwd / "exhibit.gif").exists())
            self.assertFalse((other_cwd / "dragon_exhibit.gif").exists())
            self.assertTrue(_has_strong_red(_bottom_strip_rgb(expected_gif)))

    def test_cli_single_stl_no_images_flags_ignore_sibling_images(self) -> None:
        for flag in ("--no-images", "--no-auto-images"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                model_dir = Path(tmp) / "models"
                stl_path = _write_cube_stl(model_dir / "bust.stl")
                _write_solid_png(model_dir / "ref.png", (255, 0, 0))

                exit_code = exhibit.main(
                    [str(stl_path), flag, "--width", "120", "--height", "160", "--frames", "2"]
                )
                self.assertEqual(exit_code, 0)

                expected_gif = model_dir / "bust_exhibit.gif"
                self.assertTrue(expected_gif.is_file())
                self.assertFalse(_has_strong_red(_bottom_strip_rgb(expected_gif)))

    def test_cli_single_stl_explicit_image_overrides_sibling_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            stl_path = _write_cube_stl(model_dir / "widget.stl")
            _write_solid_png(model_dir / "sibling_red.png", (255, 0, 0))
            explicit_green = _write_solid_png(root / "explicit_green.png", (0, 255, 0))

            exit_code = exhibit.main(
                [
                    str(stl_path),
                    str(explicit_green),
                    "--width",
                    "120",
                    "--height",
                    "160",
                    "--frames",
                    "2",
                ]
            )
            self.assertEqual(exit_code, 0)

            expected_gif = model_dir / "widget_exhibit.gif"
            self.assertTrue(expected_gif.is_file())
            bottom = _bottom_strip_rgb(expected_gif)
            self.assertTrue(_has_strong_green(bottom))
            self.assertFalse(_has_strong_red(bottom))

    def test_cli_single_stl_explicit_output_still_picks_up_sibling_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            stl_path = _write_cube_stl(model_dir / "mech.stl")
            _write_solid_png(model_dir / "ref.png", (255, 0, 0))
            custom_out = root / "out" / "custom.gif"

            exit_code = exhibit.main(
                [
                    str(stl_path),
                    "-o",
                    str(custom_out),
                    "--width",
                    "120",
                    "--height",
                    "160",
                    "--frames",
                    "2",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(custom_out.is_file())
            self.assertFalse((model_dir / "mech_exhibit.gif").exists())
            self.assertTrue(_has_strong_red(_bottom_strip_rgb(custom_out)))

    def test_python_api_defaults_and_empty_image_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "part"
            stl_path = _write_cube_stl(model_dir / "gear.stl")
            _write_solid_png(model_dir / "ref.png", (255, 0, 0))

            # 1. Default output & sibling discovery
            out_default = exhibit.create_exhibit_gif(stl_path, width=120, height=160, frames=2)
            self.assertEqual(out_default, model_dir / "gear_exhibit.gif")
            self.assertTrue(out_default.is_file())
            self.assertTrue(_has_strong_red(_bottom_strip_rgb(out_default)))

            # 2. auto_discover_images=False ignores sibling images
            out_no_auto = model_dir / "no_auto.gif"
            exhibit.create_exhibit_gif(
                stl_path,
                output_path=out_no_auto,
                width=120,
                height=160,
                frames=2,
                auto_discover_images=False,
                warn_if_no_images=False,
            )
            self.assertFalse(_has_strong_red(_bottom_strip_rgb(out_no_auto)))

            # 3. Explicit empty image_paths=[] does NOT trigger auto-discovery
            out_explicit_empty = model_dir / "explicit_empty.gif"
            exhibit.create_exhibit_gif(
                stl_path,
                image_paths=[],
                output_path=out_explicit_empty,
                width=120,
                height=160,
                frames=2,
                auto_discover_images=True,
                warn_if_no_images=False,
            )
            self.assertFalse(_has_strong_red(_bottom_strip_rgb(out_explicit_empty)))

    def test_directory_mode_naming_mirrored_output_and_no_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan_root = root / "library"
            sub_a = scan_root / "alpha"
            sub_b = scan_root / "nested" / "beta"

            _write_cube_stl(sub_a / "one.stl")
            _write_solid_png(sub_a / "ref.png", (255, 0, 0))
            _write_cube_stl(sub_b / "two.stl")

            # Default directory mode: saves <stem>_exhibit.gif alongside each STL
            exit_code = exhibit.main([str(scan_root), "--width", "120", "--height", "160", "--frames", "2"])
            self.assertEqual(exit_code, 0)
            gif_one = sub_a / "one_exhibit.gif"
            gif_two = sub_b / "two_exhibit.gif"
            self.assertTrue(gif_one.is_file())
            self.assertTrue(gif_two.is_file())
            self.assertTrue(_has_strong_red(_bottom_strip_rgb(gif_one)))

            # Mirrored output_dir with --no-images ignores sibling images
            mirrored_out = root / "mirrored"
            exit_code = exhibit.main(
                [
                    str(scan_root),
                    "-o",
                    str(mirrored_out),
                    "--no-images",
                    "--width",
                    "120",
                    "--height",
                    "160",
                    "--frames",
                    "2",
                ]
            )
            self.assertEqual(exit_code, 0)
            mirrored_one = mirrored_out / "alpha" / "one_exhibit.gif"
            mirrored_two = mirrored_out / "nested" / "beta" / "two_exhibit.gif"
            self.assertTrue(mirrored_one.is_file())
            self.assertTrue(mirrored_two.is_file())
            self.assertFalse(_has_strong_red(_bottom_strip_rgb(mirrored_one)))

            # Re-running with sibling discovery ignores previously generated *_exhibit.gif files
            discovered_b = exhibit.discover_sibling_images(sub_b)
            self.assertEqual(discovered_b, [])
            rerun = exhibit.create_exhibit_gifs_from_directory(
                scan_root,
                width=120,
                height=160,
                frames=2,
            )
            self.assertEqual(len(rerun.succeeded), 2)
            self.assertEqual(len(rerun.failed), 0)
            self.assertFalse(_has_strong_red(_bottom_strip_rgb(gif_two)))


if __name__ == "__main__":
    unittest.main()
