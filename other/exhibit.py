#!/usr/bin/env python3
"""Generate rotating turntable exhibit GIFs from single STLs or recursive directories."""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pyvista as pv
from PIL import Image, ImageColor, ImageDraw, ImageOps

try:
    from PIL import ImageCms
except ImportError:  # pragma: no cover
    ImageCms = None

STATIC_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass
class BatchResult:
    """Summary of a recursive directory exhibit generation run."""

    succeeded: list[tuple[Path, Path]] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)


def _normalize_color(color: str) -> tuple[tuple[int, int, int], str]:
    """Validate a CSS/hex color string and return ((r, g, b), '#rrggbb')."""
    try:
        rgba = ImageColor.getrgb(color)
    except ValueError as exc:
        raise ValueError(f"Invalid color value: {color!r}") from exc
    r, g, b = int(rgba[0]), int(rgba[1]), int(rgba[2])
    return (r, g, b), f"#{r:02x}{g:02x}{b:02x}"


def _contrast_rgb(rgb: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    """Shift an RGB color lighter on dark backgrounds or darker on light backgrounds."""
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    step = -delta if luminance >= 128.0 else delta
    return (
        max(0, min(255, rgb[0] + step)),
        max(0, min(255, rgb[1] + step)),
        max(0, min(255, rgb[2] + step)),
    )


def _convert_icc_to_srgb(img: Image.Image, icc_profile: bytes | None) -> Image.Image:
    """Convert an RGB or CMYK image with an embedded ICC profile (e.g., Display P3) to sRGB."""
    if not icc_profile or ImageCms is None:
        return img.convert("RGB") if img.mode != "RGB" else img
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        dst_profile = ImageCms.createProfile("sRGB")
        intent = getattr(getattr(ImageCms, "Intent", None), "PERCEPTUAL", 0)
        converted = ImageCms.profileToProfile(
            img,
            src_profile,
            dst_profile,
            renderingIntent=intent,
            outputMode="RGB",
        )
        return converted if converted is not None else img.convert("RGB")
    except Exception:
        return img.convert("RGB") if img.mode != "RGB" else img


def _load_image_rgb(img_path: Path, card_bg: tuple[int, int, int]) -> Image.Image:
    """Load an image with EXIF orientation, ICC-to-sRGB conversion, 16-bit scaling, and alpha compositing."""
    with Image.open(img_path) as raw_img:
        icc_profile = raw_img.info.get("icc_profile")
        has_info_transparency = "transparency" in raw_img.info
        img = ImageOps.exif_transpose(raw_img)
        if icc_profile is None:
            icc_profile = img.info.get("icc_profile")

        if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(img, dtype=np.float32)
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                scaled = np.zeros(arr.shape, dtype=np.uint8)
            elif img.mode.startswith("I;16") and float(finite.min()) >= 0.0 and float(finite.max()) <= 65535.0:
                scaled = np.rint(arr / 257.0).clip(0, 255).astype(np.uint8)
            else:
                lo, hi = float(finite.min()), float(finite.max())
                if hi > lo:
                    scaled = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    scaled = np.zeros(arr.shape, dtype=np.uint8)
            return Image.fromarray(scaled, mode="L").convert("RGB")

        if img.mode == "CMYK":
            return _convert_icc_to_srgb(img, icc_profile)

        if img.mode in ("RGBA", "LA", "PA", "RGBa") or has_info_transparency or "transparency" in img.info:
            rgba = img.convert("RGBA")
            alpha = rgba.getchannel("A")
            rgb_srgb = _convert_icc_to_srgb(rgba.convert("RGB"), icc_profile)
            rgba_srgb = rgb_srgb.convert("RGBA")
            rgba_srgb.putalpha(alpha)
            backing = Image.new("RGBA", rgba_srgb.size, (*card_bg, 255))
            return Image.alpha_composite(backing, rgba_srgb).convert("RGB")

        rgb = img.convert("RGB").copy()
        return _convert_icc_to_srgb(rgb, icc_profile)


def _build_bottom_strip_with_crops(
    image_paths: Sequence[Path],
    width: int,
    height: int,
    bg_color: tuple[int, int, int],
    divider_color: tuple[int, int, int],
    padding: int = 10,
    fit_mode: str = "contain",
    show_top_divider: bool = True,
) -> tuple[Image.Image, list[Image.Image]]:
    """Build the bottom strip and also return the fitted image crops for accurate palette extraction."""
    strip = Image.new("RGB", (width, height), bg_color)
    fitted_images: list[Image.Image] = []
    if not image_paths or height <= 0 or width <= 0:
        return strip, fitted_images

    draw = ImageDraw.Draw(strip)
    top_offset = 0
    if show_top_divider and height >= 2:
        draw.line([(0, 0), (width - 1, 0)], fill=divider_color, width=2)
        top_offset = 2 if height >= 6 else 0

    avail_w = width
    avail_h = max(1, height - top_offset)
    count = len(image_paths)

    min_slot_px = 24
    rows = 1
    cols = count
    if count > 1 and (avail_w // count) < min_slot_px and avail_h >= (min_slot_px * 2):
        max_rows = max(1, avail_h // min_slot_px)
        max_cols_per_row = max(1, avail_w // min_slot_px)
        rows = min(max_rows, max(1, math.ceil(count / max_cols_per_row)))
        cols = math.ceil(count / rows)

    max_pad_x = max(0, (avail_w - cols * 4) // (cols + 1))
    max_pad_y = max(0, (avail_h - rows * 4) // (rows + 1))
    pad_x = min(max(0, padding), max_pad_x)
    pad_y = min(max(0, padding), max_pad_y)

    slot_w = max(1, (avail_w - pad_x * (cols + 1)) // cols)
    slot_h = max(1, (avail_h - pad_y * (rows + 1)) // rows)

    used_h = rows * slot_h + (rows + 1) * pad_y
    start_y = top_offset + max(0, (avail_h - used_h) // 2)
    card_bg = _contrast_rgb(bg_color, 12)

    for idx, img_path in enumerate(image_paths):
        row = idx // cols
        col = idx % cols
        items_in_row = min(cols, count - row * cols)
        used_w = items_in_row * slot_w + (items_in_row + 1) * pad_x
        start_x = max(0, (avail_w - used_w) // 2)

        x0 = start_x + pad_x + col * (slot_w + pad_x)
        y0 = start_y + pad_y + row * (slot_h + pad_y)
        if x0 >= width or y0 >= height:
            continue

        cur_w = min(slot_w, width - x0)
        cur_h = min(slot_h, height - y0)

        if cur_w >= 8 and cur_h >= 8:
            draw.rectangle(
                [x0, y0, x0 + cur_w - 1, y0 + cur_h - 1],
                fill=card_bg,
                outline=divider_color,
                width=1,
            )

        inset = 2 if (cur_w >= 12 and cur_h >= 12) else 0
        inner_w = max(1, cur_w - 2 * inset)
        inner_h = max(1, cur_h - 2 * inset)

        img = _load_image_rgb(img_path, card_bg)
        if fit_mode == "cover":
            fitted = ImageOps.fit(img, (inner_w, inner_h), method=Image.Resampling.LANCZOS)
        else:
            fitted = ImageOps.contain(img, (inner_w, inner_h), method=Image.Resampling.LANCZOS)

        paste_x = x0 + (cur_w - fitted.width) // 2
        paste_y = y0 + (cur_h - fitted.height) // 2
        strip.paste(fitted, (paste_x, paste_y))
        fitted_images.append(fitted)

    return strip, fitted_images


def build_bottom_strip(
    image_paths: Sequence[Path],
    width: int,
    height: int,
    bg_color: tuple[int, int, int],
    divider_color: tuple[int, int, int],
    padding: int = 10,
    fit_mode: str = "contain",
    show_top_divider: bool = True,
) -> Image.Image:
    """Arrange an arbitrary number of static images evenly along the bottom strip."""
    strip, _ = _build_bottom_strip_with_crops(
        image_paths=image_paths,
        width=width,
        height=height,
        bg_color=bg_color,
        divider_color=divider_color,
        padding=padding,
        fit_mode=fit_mode,
        show_top_divider=show_top_divider,
    )
    return strip


def _fit_viewport_image(
    img: Image.Image,
    target_w: int,
    target_h: int,
    bg_rgb: tuple[int, int, int],
) -> Image.Image:
    """Handle HiDPI scaling or VTK minimum-window clamping without squashing the mesh."""
    if img.size == (target_w, target_h):
        return img
    src_aspect = img.width / max(1, img.height)
    dst_aspect = target_w / max(1, target_h)
    if abs(src_aspect - dst_aspect) <= 0.02 * dst_aspect:
        return img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    contained = ImageOps.contain(img, (target_w, target_h), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), bg_rgb)
    canvas.paste(contained, ((target_w - contained.width) // 2, (target_h - contained.height) // 2))
    return canvas


def _pixels_to_rgb_image(pixels: np.ndarray, max_pixels: int = 262_144) -> Image.Image | None:
    """Pack an (N, 3) uint8 pixel array into a square RGB image without bogus padding colors."""
    if pixels.size == 0:
        return None
    if len(pixels) > max_pixels:
        idx = np.linspace(0, len(pixels) - 1, num=max_pixels, dtype=np.int64)
        pixels = pixels[idx]
    side = int(math.ceil(math.sqrt(len(pixels))))
    total = side * side
    if total > len(pixels):
        pad = np.repeat(pixels[:1], total - len(pixels), axis=0)
        pixels = np.concatenate([pixels, pad], axis=0)
    return Image.fromarray(pixels.reshape((side, side, 3)).astype(np.uint8), mode="RGB")


def _quantize_image_perceptual(img: Image.Image, max_colors: int) -> Image.Image:
    """Quantize an RGB image prioritizing vivid, accurate colors."""
    colors = max(1, min(256, max_colors))
    # 1. libimagequant (pngquant engine) if compiled into Pillow
    try:
        return img.quantize(colors=colors, method=Image.Quantize.LIBIMAGEQUANT, dither=Image.Dither.NONE)
    except (ValueError, OSError):
        pass
    # 2. MaxCoverage + k-means refinement preserves saturated hues far better than MedianCut
    try:
        return img.quantize(
            colors=colors,
            method=Image.Quantize.MAXCOVERAGE,
            kmeans=3,
            dither=Image.Dither.NONE,
        )
    except (ValueError, OSError):
        pass
    # 3. Fallback
    return img.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def _extract_palette_rgb(img: Image.Image, max_colors: int) -> list[tuple[int, int, int]]:
    """Extract up to `max_colors` actually-used RGB palette entries from an RGB image."""
    if max_colors <= 0 or img.width == 0 or img.height == 0:
        return []
    q = _quantize_image_perceptual(img, max_colors=max_colors)
    raw_palette = q.getpalette() or []
    used_indices = np.unique(np.asarray(q, dtype=np.uint8))
    entries: list[tuple[int, int, int]] = []
    for idx in used_indices:
        base = int(idx) * 3
        if base + 2 < len(raw_palette):
            entries.append((raw_palette[base], raw_palette[base + 1], raw_palette[base + 2]))
    return entries


def _build_region_budgeted_palette(
    top_frames: Sequence[Image.Image],
    fitted_bottom_images: Sequence[Image.Image],
    bg_rgb: tuple[int, int, int],
    divider_rgb: tuple[int, int, int],
    image_palette_colors: int = 192,
) -> tuple[Image.Image, list[int]]:
    """
    Build a 256-color GIF palette that allocates dedicated budgets to:
      1. Exact UI solids (background, card surface, divider)
      2. Shaded STL mesh pixels (excluding flat background)
      3. Full-resolution bottom image pixels (never starved by the STL viewport)
    """
    card_bg = _contrast_rgb(bg_rgb, 12)
    palette_colors: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()

    def _add_unique(colors: Sequence[tuple[int, int, int]]) -> None:
        for c in colors:
            if c not in seen and len(palette_colors) < 256:
                seen.add(c)
                palette_colors.append(c)

    # 1. Exact UI colors so flat backgrounds and dividers never dither or shift
    if fitted_bottom_images:
        _add_unique([bg_rgb, card_bg, divider_rgb])
    else:
        _add_unique([bg_rgb])

    # 2. Sample non-background STL pixels across up to 8 evenly spaced frames
    stl_entries: list[tuple[int, int, int]] = []
    if top_frames:
        sample_count = min(len(top_frames), 8)
        indices = sorted(
            {int(round(i * (len(top_frames) - 1) / max(1, sample_count - 1))) for i in range(sample_count)}
        )
        bg_arr = np.array(bg_rgb, dtype=np.uint8)
        chunks: list[np.ndarray] = []
        for idx in indices:
            arr = np.asarray(top_frames[idx], dtype=np.uint8)
            fg_mask = np.any(arr != bg_arr, axis=2)
            if fg_mask.any():
                chunks.append(arr[fg_mask])

        if chunks:
            stl_pixels = np.concatenate(chunks, axis=0)
            stl_sample = _pixels_to_rgb_image(stl_pixels, max_pixels=196_608)
            if stl_sample is not None:
                if fitted_bottom_images:
                    stl_budget = max(16, 256 - len(palette_colors) - image_palette_colors)
                else:
                    stl_budget = 256 - len(palette_colors)
                stl_entries = _extract_palette_rgb(stl_sample, max_colors=stl_budget)
                _add_unique(stl_entries)

    # 3. Give ALL remaining palette slots to the actual bottom images (zero padding dilution)
    if fitted_bottom_images and len(palette_colors) < 256:
        remaining = 256 - len(palette_colors)
        per_image_cap = max(8192, 262_144 // len(fitted_bottom_images))
        img_chunks: list[np.ndarray] = []
        for img in fitted_bottom_images:
            arr = np.asarray(img, dtype=np.uint8).reshape(-1, 3)
            if len(arr) > per_image_cap:
                idx = np.linspace(0, len(arr) - 1, num=per_image_cap, dtype=np.int64)
                arr = arr[idx]
            img_chunks.append(arr)
        bottom_pixels = np.concatenate(img_chunks, axis=0)
        bottom_sample = _pixels_to_rgb_image(bottom_pixels, max_pixels=262_144)
        if bottom_sample is not None:
            bottom_entries = _extract_palette_rgb(bottom_sample, max_colors=remaining)
            _add_unique(bottom_entries)

    flat_palette: list[int] = []
    for r, g, b in palette_colors[:256]:
        flat_palette.extend((r, g, b))
    while len(flat_palette) < 768:
        flat_palette.extend(bg_rgb)

    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(flat_palette)
    return pal_img, flat_palette


def _load_and_normalize_mesh(stl_file: Path, up_axis: str) -> pv.PolyData:
    """Load an STL mesh, orient it Z-up, normalize to unit radius, and compute crease-aware normals."""
    raw_mesh = pv.read(str(stl_file))
    if isinstance(raw_mesh, pv.MultiBlock):
        raw_mesh = raw_mesh.combine()
    mesh = raw_mesh if isinstance(raw_mesh, pv.PolyData) else raw_mesh.extract_surface()

    if mesh.n_points == 0 or mesh.n_cells == 0:
        raise ValueError(f"STL mesh contains no geometry: {stl_file}")
    if not np.isfinite(mesh.points).all():
        raise ValueError(f"STL mesh contains non-finite (NaN/Inf) coordinates: {stl_file}")

    axis = up_axis.lower()
    if axis == "y":
        mesh.rotate_x(90.0, inplace=True)
    elif axis == "-y":
        mesh.rotate_x(-90.0, inplace=True)
    elif axis == "x":
        mesh.rotate_y(-90.0, inplace=True)
    elif axis == "-x":
        mesh.rotate_y(90.0, inplace=True)
    elif axis == "-z":
        mesh.rotate_x(180.0, inplace=True)
    elif axis != "z":
        raise ValueError(f"Unsupported up_axis: {up_axis!r}")

    mesh.translate(-np.array(mesh.center, dtype=np.float64), inplace=True)
    max_radius = float(np.linalg.norm(mesh.points, axis=1).max())
    if max_radius <= 0.0:
        raise ValueError(f"STL mesh has zero spatial extent: {stl_file}")
    inv_radius = 1.0 / max_radius
    mesh.scale((inv_radius, inv_radius, inv_radius), inplace=True)

    return mesh.compute_normals(
        cell_normals=False,
        point_normals=True,
        split_vertices=True,
        feature_angle=35.0,
        consistent_normals=True,
        auto_orient_normals=False,
    )


def _configure_studio_plotter(
    width: int,
    height: int,
    bg_hex: str,
    elevation_deg: float,
) -> tuple[pv.Plotter, float]:
    """Create an offscreen PyVista plotter with 3-point directional lighting and unit-sphere framing."""
    plotter = pv.Plotter(off_screen=True, lighting="none", window_size=(width, height))
    plotter.set_background(bg_hex)

    for aa_mode in ("ssaa", "msaa"):
        try:
            plotter.enable_anti_aliasing(aa_mode)
            break
        except Exception:
            continue

    key_light = pv.Light(position=(2.5, -2.5, 3.5), focal_point=(0, 0, 0), color="white", intensity=0.95)
    fill_light = pv.Light(position=(-3.0, -1.5, 1.5), focal_point=(0, 0, 0), color="#DDE6F5", intensity=0.45)
    rim_light = pv.Light(position=(0.0, 3.5, 2.0), focal_point=(0, 0, 0), color="#FFF6E8", intensity=0.55)
    plotter.add_light(key_light)
    plotter.add_light(fill_light)
    plotter.add_light(rim_light)

    view_angle_deg = 30.0
    plotter.camera.view_angle = view_angle_deg
    half_v_rad = math.radians(view_angle_deg / 2.0)
    aspect = width / max(1, height)
    half_h_rad = math.atan(math.tan(half_v_rad) * aspect)
    limiting_half_angle = min(half_v_rad, half_h_rad)

    distance = (1.0 / max(1e-4, math.sin(limiting_half_angle))) * 1.18
    elev_rad = math.radians(elevation_deg)

    cam_y = -distance * math.cos(elev_rad)
    cam_z = distance * math.sin(elev_rad)
    plotter.camera.position = (0.0, cam_y, cam_z)
    plotter.camera.focal_point = (0.0, 0.0, 0.0)
    plotter.camera.up = (0.0, 1.0, 0.0) if abs(elevation_deg) >= 89.9 else (0.0, 0.0, 1.0)

    return plotter, distance


def default_exhibit_output_path(stl_path: Path) -> Path:
    """Return the default exhibit GIF path (`<stem>_exhibit.gif` next to `stl_path`)."""
    return stl_path.with_name(f"{stl_path.stem}_exhibit.gif")


def create_exhibit_gif(
    stl_path: str | Path,
    image_paths: Sequence[str | Path] | None = None,
    output_path: str | Path | None = None,
    stl_ratio: float = 0.75,
    width: int = 800,
    height: int = 900,
    frames: int = 72,
    fps: int = 20,
    mesh_color: str = "#B8C2CC",
    bg_color: str = "#16181D",
    elevation_deg: float = 25.0,
    up_axis: str = "z",
    fit_mode: str = "contain",
    image_palette_colors: int = 192,
    auto_discover_images: bool = True,
    warn_if_no_images: bool = True,
) -> Path:
    """
    Render an exhibit GIF with a slowly rotating STL on top and static images on the bottom.

    Args:
        stl_path: Path to the input .stl file.
        image_paths: Sequence of static image paths displayed along the bottom. If None, sibling
            static images in ``stl_path``'s directory are picked up automatically when
            ``auto_discover_images`` is True. Pass an explicit sequence (including ``()``) to
            override auto-discovery.
        output_path: Destination .gif path. Defaults to ``<stl_stem>_exhibit.gif`` alongside ``stl_path``.
        stl_ratio: Decimal in [0.0, 1.0] controlling STL viewport height share (1.0 = 100% STL).
        width: Output GIF width in pixels (> 0).
        height: Output GIF height in pixels (> 0).
        frames: Number of frames in one full 360-degree rotation (>= 1).
        fps: Playback frames per second (> 0; browser GIF playback caps smoothly at 50 FPS).
        mesh_color: Hex or CSS color for the STL surface.
        bg_color: Hex or CSS color for the canvas background.
        elevation_deg: Camera elevation angle in degrees [-90, 90].
        up_axis: Vertical axis of the STL ('z', '-z', 'y', '-y', 'x', '-x').
        fit_mode: 'contain' (preserve full image) or 'cover' (fill slot).
        image_palette_colors: GIF palette slots (16..240) dedicated to bottom images when both regions are shown.
        auto_discover_images: Automatically include sibling images in ``stl_path``'s directory
            when ``image_paths`` is None.
        warn_if_no_images: Emit a UserWarning when stl_ratio < 1.0 and image_paths is empty.
    """
    if not (0.0 <= stl_ratio <= 1.0):
        raise ValueError(f"stl_ratio must be between 0.0 and 1.0 inclusive, got {stl_ratio}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive integers, got ({width}, {height})")
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not (-90.0 <= elevation_deg <= 90.0):
        raise ValueError(f"elevation_deg must be between -90 and 90, got {elevation_deg}")
    if fit_mode not in ("contain", "cover"):
        raise ValueError(f"fit_mode must be 'contain' or 'cover', got {fit_mode!r}")
    if not (16 <= image_palette_colors <= 240):
        raise ValueError(f"image_palette_colors must be between 16 and 240, got {image_palette_colors}")

    stl_file = Path(stl_path)
    out = Path(output_path) if output_path is not None else default_exhibit_output_path(stl_file)
    if out.exists() and out.is_dir():
        raise IsADirectoryError(f"output_path is a directory, expected a file path: {out}")

    bg_rgb, bg_hex = _normalize_color(bg_color)
    _, mesh_hex = _normalize_color(mesh_color)

    if image_paths is None:
        if stl_ratio == 1.0 or not auto_discover_images or not stl_file.parent.is_dir():
            resolved_images = []
        else:
            resolved_images = discover_sibling_images(stl_file.parent)
    else:
        resolved_images = [Path(p) for p in image_paths]
    for p in resolved_images:
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")

    if not resolved_images:
        if stl_ratio == 0.0:
            raise ValueError("At least one image must be provided when stl_ratio is 0.0.")
        if stl_ratio < 1.0 and warn_if_no_images:
            warnings.warn(
                "No bottom images provided; expanding STL viewport ratio to 1.0.",
                UserWarning,
                stacklevel=2,
            )
        effective_ratio = 1.0
    else:
        effective_ratio = stl_ratio

    top_h = int(round(height * effective_ratio))
    bottom_h = height - top_h

    if top_h > 0 and not stl_file.is_file():
        raise FileNotFoundError(f"STL file not found: {stl_file}")

    divider_rgb = _contrast_rgb(bg_rgb, 32)
    bottom_strip, fitted_bottom_images = _build_bottom_strip_with_crops(
        image_paths=resolved_images,
        width=width,
        height=bottom_h,
        bg_color=bg_rgb,
        divider_color=divider_rgb,
        fit_mode=fit_mode,
        show_top_divider=(top_h > 0),
    )

    # Edge case: stl_ratio == 0.0 (static images only -> full 256-color perceptual palette)
    if top_h <= 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        pal_img, _ = _build_region_budgeted_palette(
            top_frames=[],
            fitted_bottom_images=fitted_bottom_images,
            bg_rgb=bg_rgb,
            divider_rgb=divider_rgb,
            image_palette_colors=240,
        )
        quantized = bottom_strip.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG)
        quantized.save(out, format="GIF", optimize=True)
        return out

    mesh = _load_and_normalize_mesh(stl_file, up_axis=up_axis)
    plotter, distance = _configure_studio_plotter(
        width=width,
        height=top_h,
        bg_hex=bg_hex,
        elevation_deg=elevation_deg,
    )

    rendered_top_frames: list[Image.Image] = []
    try:
        actor = plotter.add_mesh(
            mesh,
            color=mesh_hex,
            smooth_shading=True,
            specular=0.25,
            specular_power=25.0,
            ambient=0.15,
            diffuse=0.80,
            reset_camera=False,
        )
        plotter.camera.clipping_range = (max(0.01, distance - 2.0), distance + 2.0)

        for i in range(frames):
            angle = (360.0 * i) / frames
            actor.SetOrientation(0.0, 0.0, angle)
            plotter.render()

            img_array = plotter.screenshot(return_img=True)
            if img_array is None:
                raise RuntimeError("PyVista offscreen rendering returned an empty screenshot.")

            top_img = _fit_viewport_image(
                Image.fromarray(img_array).convert("RGB"),
                target_w=width,
                target_h=top_h,
                bg_rgb=bg_rgb,
            )
            rendered_top_frames.append(top_img)
    finally:
        plotter.close()

    pal_img, flat_palette = _build_region_budgeted_palette(
        top_frames=rendered_top_frames,
        fitted_bottom_images=fitted_bottom_images if bottom_h > 0 else [],
        bg_rgb=bg_rgb,
        divider_rgb=divider_rgb,
        image_palette_colors=image_palette_colors,
    )

    # Quantize the static bottom strip ONCE so it stays bit-identical across every frame
    q_bottom = (
        bottom_strip.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG)
        if bottom_h > 0
        else None
    )

    quantized_frames: list[Image.Image] = []
    for top_img in rendered_top_frames:
        q_top = top_img.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG)
        if q_bottom is not None:
            canvas = Image.new("P", (width, height))
            canvas.putpalette(flat_palette)
            canvas.paste(q_top, (0, 0))
            canvas.paste(q_bottom, (0, top_h))
            quantized_frames.append(canvas)
        else:
            quantized_frames.append(q_top)

    if fps > 50:
        warnings.warn(
            f"GIF89a delays under 20 ms are throttled to 10 FPS by most browsers; clamping {fps} FPS to 50 FPS.",
            UserWarning,
            stacklevel=2,
        )
    duration_ms = max(20, int(round((1000.0 / fps) / 10.0)) * 10)

    out.parent.mkdir(parents=True, exist_ok=True)
    quantized_frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=quantized_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def discover_stls_recursive(root_dir: Path) -> list[Path]:
    """Recursively find all .stl files (case-insensitive) in deterministic sorted order."""
    stl_files: list[Path] = []

    def _on_walk_error(err: OSError) -> None:
        warnings.warn(f"Skipping unreadable directory during scan: {err}", UserWarning, stacklevel=2)

    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, onerror=_on_walk_error, followlinks=False):
        dirnames.sort(key=str.casefold)
        filenames.sort(key=str.casefold)
        current_dir = Path(dirpath)
        for name in filenames:
            if name.startswith("."):
                continue
            candidate = current_dir / name
            if candidate.suffix.lower() == ".stl" and candidate.is_file():
                stl_files.append(candidate)

    return stl_files


def discover_sibling_images(directory: Path) -> list[Path]:
    """Return sorted static raster images located directly inside `directory`."""
    images: list[Path] = []
    for entry in directory.iterdir():
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() in STATIC_IMAGE_EXTENSIONS:
            images.append(entry)
    images.sort(key=lambda p: p.name.casefold())
    return images


def create_exhibit_gifs_from_directory(
    root_dir: str | Path,
    output_dir: str | Path | None = None,
    shared_images: Sequence[str | Path] = (),
    auto_discover_images: bool = True,
    skip_existing: bool = False,
    fail_fast: bool = False,
    stl_ratio: float = 0.75,
    width: int = 800,
    height: int = 900,
    frames: int = 72,
    fps: int = 20,
    mesh_color: str = "#B8C2CC",
    bg_color: str = "#16181D",
    elevation_deg: float = 25.0,
    up_axis: str = "z",
    fit_mode: str = "contain",
    image_palette_colors: int = 192,
) -> BatchResult:
    """
    Recursively scan `root_dir` for .stl files and render an exhibit GIF named `<stl_stem>_exhibit.gif` for each.

    If `output_dir` is None, each GIF is written alongside its source STL.
    If `output_dir` is provided, the relative folder structure under `root_dir` is mirrored inside `output_dir`.
    """
    root = Path(root_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got file: {root}")

    resolved_out_dir: Path | None = None
    if output_dir is not None:
        resolved_out_dir = Path(output_dir).resolve()
        if resolved_out_dir.exists() and not resolved_out_dir.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {resolved_out_dir}")

    resolved_shared = [Path(p) for p in shared_images]
    for img_path in resolved_shared:
        if not img_path.is_file():
            raise FileNotFoundError(f"Shared image file not found: {img_path}")

    stl_files = discover_stls_recursive(root)
    result = BatchResult()
    total = len(stl_files)

    if total == 0:
        print(f"No .stl files found under {root}")
        return result

    for idx, stl_file in enumerate(stl_files, start=1):
        rel_path = stl_file.relative_to(root)
        if resolved_out_dir is None:
            gif_path = default_exhibit_output_path(stl_file)
        else:
            gif_path = default_exhibit_output_path(resolved_out_dir / rel_path)

        if skip_existing and gif_path.exists():
            print(f"[{idx}/{total}] Skipping existing: {gif_path}")
            result.skipped.append(gif_path)
            continue

        if stl_ratio == 1.0:
            item_images: list[Path] = []
        elif resolved_shared:
            item_images = resolved_shared
        elif auto_discover_images:
            item_images = discover_sibling_images(stl_file.parent)
        else:
            item_images = []

        img_note = f"{len(item_images)} image(s)" if item_images else "no images -> 100% STL"
        print(f"[{idx}/{total}] Rendering {rel_path} ({img_note}) -> {gif_path}")

        try:
            create_exhibit_gif(
                stl_path=stl_file,
                image_paths=item_images,
                output_path=gif_path,
                stl_ratio=stl_ratio,
                width=width,
                height=height,
                frames=frames,
                fps=fps,
                mesh_color=mesh_color,
                bg_color=bg_color,
                elevation_deg=elevation_deg,
                up_axis=up_axis,
                fit_mode=fit_mode,
                image_palette_colors=image_palette_colors,
                warn_if_no_images=False,
            )
            result.succeeded.append((stl_file, gif_path))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  ERROR on {rel_path}: {err_msg}", file=sys.stderr)
            result.failed.append((stl_file, err_msg))
            if fail_fast:
                break

    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create rotating turntable exhibit GIFs from a single .stl file, "
            "or recursively from all .stl files inside a directory."
        )
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to a single .stl file OR a root directory to explore recursively",
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="*",
        help=(
            "Optional static images for the bottom strip. If omitted, static images found in the "
            "STL's directory are picked up automatically unless --no-images is passed. "
            "In directory mode, explicit images apply to all STLs."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path: file path in single-STL mode (default: <stem>_exhibit.gif alongside the STL), "
            "or root output directory in directory mode (default: save <stem>_exhibit.gif alongside each STL)."
        ),
    )
    parser.add_argument(
        "-r",
        "--stl-ratio",
        type=float,
        default=0.75,
        help="Decimal in [0.0, 1.0] for STL viewport height share (1.0 = entirely STL view)",
    )
    parser.add_argument("--width", type=int, default=800, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=900, help="Output height in pixels")
    parser.add_argument("--frames", type=int, default=72, help="Frames per 360-degree rotation")
    parser.add_argument("--fps", type=int, default=20, help="GIF playback FPS (max smooth browser rate: 50)")
    parser.add_argument("--color", type=str, default="#B8C2CC", help="STL surface hex or CSS color")
    parser.add_argument("--bg-color", type=str, default="#16181D", help="Background hex or CSS color")
    parser.add_argument("--elevation", type=float, default=25.0, help="Camera elevation angle in degrees [-90, 90]")
    parser.add_argument(
        "--up-axis",
        choices=["z", "-z", "y", "-y", "x", "-x"],
        default="z",
        help="Model vertical axis",
    )
    parser.add_argument("--fit-mode", choices=["contain", "cover"], default="contain", help="Bottom image fit mode")
    parser.add_argument(
        "--image-palette-colors",
        type=int,
        default=192,
        help="GIF palette slots (16..240) dedicated to bottom images (remainder goes to STL shading)",
    )
    parser.add_argument(
        "--no-images",
        "--no-auto-images",
        dest="no_images",
        action="store_true",
        help="Ignore sibling images in the STL's directory (do not automatically include them)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Directory mode: skip STLs whose target .gif already exists",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Directory mode: abort immediately if any STL fails to render",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.target.is_dir():
        batch = create_exhibit_gifs_from_directory(
            root_dir=args.target,
            output_dir=args.output,
            shared_images=args.images,
            auto_discover_images=not args.no_images,
            skip_existing=args.skip_existing,
            fail_fast=args.fail_fast,
            stl_ratio=args.stl_ratio,
            width=args.width,
            height=args.height,
            frames=args.frames,
            fps=args.fps,
            mesh_color=args.color,
            bg_color=args.bg_color,
            elevation_deg=args.elevation,
            up_axis=args.up_axis,
            fit_mode=args.fit_mode,
            image_palette_colors=args.image_palette_colors,
        )
        print(
            f"Done: {len(batch.succeeded)} created, {len(batch.skipped)} skipped, {len(batch.failed)} failed."
        )
        return 1 if batch.failed else 0

    output_file = args.output if args.output is not None else default_exhibit_output_path(args.target)
    explicit_images = args.images if args.images else None
    result = create_exhibit_gif(
        stl_path=args.target,
        image_paths=explicit_images,
        output_path=output_file,
        stl_ratio=args.stl_ratio,
        width=args.width,
        height=args.height,
        frames=args.frames,
        fps=args.fps,
        mesh_color=args.color,
        bg_color=args.bg_color,
        elevation_deg=args.elevation,
        up_axis=args.up_axis,
        fit_mode=args.fit_mode,
        image_palette_colors=args.image_palette_colors,
        auto_discover_images=not args.no_images,
        warn_if_no_images=False,
    )
    print(f"Saved exhibit GIF to {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())