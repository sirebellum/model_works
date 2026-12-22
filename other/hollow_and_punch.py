#!/usr/bin/env python3
"""Standalone 3D-print hollowing and intelligent drain-hole punching CLI.

Takes a watertight or repairable STL (millimeters, Z-up, flat pedestal resting at Z=0),
auto-repairs topological defects when enabled (``--repair-mode auto``), automatically
checks whether the model warrants hollowing (bypass with ``--override-check``),
hollows its primary body into a single drainable inner cavity while leaving isolated
components solid, punches straight cylindrical drain holes (bottom vertical by default,
with optional tilted bottom/side-wall fallbacks behind ``--allow-angled-fallback`` and
inconspicuous body placement behind ``--explore-body``), and atomically writes a
watertight binary STL.

Exit codes:
  0  Success — model hollowed, drain holes punched, watertight STL written.
  1  Input/validation/repair/runtime error.
  2  Insufficient valid drain-hole placements.
  3  Model does not need hollowing; exited early without writing STL (pass --override-check to force).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TextIO

import manifold3d as m3d
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

# ---------------------------------------------------------------------------
# Exceptions & Exit Codes
# ---------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PLACEMENT_FAILED = 2
EXIT_NO_HOLLOW_NEEDED = 3


class InputValidationError(RuntimeError):
    """Raised when input CLI options or input STL validation fails (exit 1)."""


class GeometryError(RuntimeError):
    """Raised on hollowing, voxelization, boolean, or audit failures (exit 1)."""


class InsufficientHolePlacementError(RuntimeError):
    """Raised when fewer than the requested drain holes can be placed (exit 2)."""

    def __init__(self, message: str, diagnostics: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.diagnostics: dict[str, object] = diagnostics or {}


class NoHollowNeededError(RuntimeError):
    """Raised when hollowing is unnecessary and --override-check is not set (exit 3)."""

    def __init__(self, message: str, report: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, object] = report or {}


class _HollowArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that exits with code 1 on CLI syntax errors.

    Exit code 2 is reserved strictly for insufficient drain-hole placements.
    """

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        sys.stderr.write(f"{self.prog}: error: {message}\n")
        raise SystemExit(EXIT_ERROR)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

HoleKind = Literal["bottom_vertical", "bottom_tilted", "side_wall", "body_inconspicuous"]
FrontAxis = Literal["none", "+x", "-x", "+y", "-y"]
RepairMode = Literal["auto", "local", "off"]
RepairTier = Literal["none", "tier0_sanitize", "tier1_local_pymeshlab", "tier2_alpha_wrap"]


@dataclass(frozen=True)
class MeshHealthReport:
    """Exact topological and solver-level health audit of a triangle mesh."""

    vertex_count: int
    face_count: int
    component_count: int
    boundary_edge_count: int
    boundary_loop_count: int
    non_manifold_edge_count: int
    non_manifold_vertex_count: int
    degenerate_face_count: int
    duplicate_face_count: int
    is_watertight: bool
    is_winding_consistent: bool
    signed_volume: float
    manifold3d_ok: bool
    manifold3d_status: str

    @property
    def is_clean(self) -> bool:
        """True when the mesh passes every topological and manifold3d check."""
        return (
            self.manifold3d_ok
            and self.signed_volume > 0.0
            and self.boundary_edge_count == 0
            and self.non_manifold_edge_count == 0
            and self.non_manifold_vertex_count == 0
            and self.degenerate_face_count == 0
            and self.duplicate_face_count == 0
        )

    def defect_summary(self) -> str:
        """Return a concise single-line defect summary."""
        return (
            f"boundary_edges={self.boundary_edge_count}, "
            f"boundary_loops={self.boundary_loop_count}, "
            f"non_manifold_edges={self.non_manifold_edge_count}, "
            f"non_manifold_vertices={self.non_manifold_vertex_count}, "
            f"degenerate_faces={self.degenerate_face_count}, "
            f"duplicate_faces={self.duplicate_face_count}, "
            f"signed_volume={self.signed_volume:.3f}, "
            f"manifold3d_ok={self.manifold3d_ok} ({self.manifold3d_status})"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "component_count": self.component_count,
            "boundary_edge_count": self.boundary_edge_count,
            "boundary_loop_count": self.boundary_loop_count,
            "non_manifold_edge_count": self.non_manifold_edge_count,
            "non_manifold_vertex_count": self.non_manifold_vertex_count,
            "degenerate_face_count": self.degenerate_face_count,
            "duplicate_face_count": self.duplicate_face_count,
            "is_watertight": self.is_watertight,
            "is_winding_consistent": self.is_winding_consistent,
            "signed_volume": round(self.signed_volume, 4),
            "manifold3d_ok": self.manifold3d_ok,
            "manifold3d_status": self.manifold3d_status,
            "is_clean": self.is_clean,
        }


@dataclass(frozen=True)
class FidelityResult:
    """Outcome of post-repair anti-mutilation and geometric fidelity guards."""

    passed: bool
    reason: str
    extent_ratios: list[float]
    p95_surface_deviation_mm: float
    coverage_pct: float
    tolerance_mm: float


@dataclass(frozen=True)
class DrainHole:
    """Geometric specification of a straight cylindrical drain hole."""

    entry_point: np.ndarray  # (3,) point on outer surface in mm
    direction: np.ndarray  # (3,) unit vector pointing inward toward cavity
    surface_normal: np.ndarray  # (3,) unit vector pointing inward from entry face
    radius: float  # mm (hole_diameter / 2)
    drill_length: float  # mm from entry_point along direction (strictly inside cavity)
    overshoot_out: float  # mm extending behind entry_point along -direction
    kind: HoleKind
    breach_distance: float = 0.0  # mm along direction to full-disk cavity breach
    score_breakdown: dict[str, float | None] | None = None

    @property
    def tilt_deg(self) -> float:
        """Angle in degrees between drill direction and inward surface normal."""
        cos_theta = float(np.clip(np.dot(self.direction, self.surface_normal), -1.0, 1.0))
        return math.degrees(math.acos(cos_theta))

    def to_report_dict(self, index: int, z_offset: float = 0.0) -> dict[str, object]:
        """Serialize this hole in original input world coordinates."""
        shift = np.array([0.0, 0.0, z_offset], dtype=np.float64)
        entry_world = self.entry_point + shift
        breach_world = self.entry_point + self.breach_distance * self.direction + shift
        data: dict[str, object] = {
            "index": index,
            "kind": self.kind,
            "entry_xyz": [round(float(v), 4) for v in entry_world],
            "dir_xyz": [round(float(v), 6) for v in self.direction],
            "surface_normal_xyz": [round(float(v), 6) for v in self.surface_normal],
            "tilt_deg": round(self.tilt_deg, 3),
            "radius_mm": round(self.radius, 4),
            "diameter_mm": round(2.0 * self.radius, 4),
            "breach_distance_mm": round(self.breach_distance, 4),
            "breach_z_mm": round(float(breach_world[2]), 4),
            "drill_length_mm": round(self.drill_length, 4),
            "overshoot_out_mm": round(self.overshoot_out, 4),
        }
        if self.score_breakdown is not None:
            data["score_breakdown"] = self.score_breakdown
        return data


@dataclass(frozen=True)
class HollowCheckReport:
    """Geometric assessment of whether a model warrants hollowing."""

    needs_hollowing: bool
    solid_volume_ml: float
    bbox_extents_mm: tuple[float, float, float]
    cavity_volume_ml: float
    savings_pct: float
    max_solid_diameter_mm: float
    max_slice_area_cm2: float
    max_slice_area_z_mm: float
    max_cavity_slice_area_cm2: float
    triggers_fired: list[str]
    reasons: list[str]
    thresholds: dict[str, float]

    def to_dict(self, *, override_check: bool, skipped: bool) -> dict[str, object]:
        return {
            "needs_hollowing": self.needs_hollowing,
            "override_check": override_check,
            "skipped": skipped,
            "solid_volume_ml": round(self.solid_volume_ml, 3),
            "bbox_extents_mm": [round(float(v), 3) for v in self.bbox_extents_mm],
            "cavity_volume_ml": round(self.cavity_volume_ml, 3),
            "savings_pct": round(self.savings_pct, 2),
            "max_solid_diameter_mm": round(self.max_solid_diameter_mm, 3),
            "max_slice_area_cm2": round(self.max_slice_area_cm2, 3),
            "max_slice_area_z_mm": round(self.max_slice_area_z_mm, 3),
            "max_cavity_slice_area_cm2": round(self.max_cavity_slice_area_cm2, 3),
            "triggers_fired": list(self.triggers_fired),
            "reasons": list(self.reasons),
            "thresholds": {k: round(float(v), 3) for k, v in self.thresholds.items()},
        }


@dataclass
class PipelineConfig:
    """Validated runtime configuration for the hollow-and-punch pipeline."""

    input_path: Path
    output_path: Path
    shell_thickness: float
    num_holes: int
    hole_diameter: float
    allow_angled_fallback: bool = False
    explore_body: bool = False
    front_axis: FrontAxis = "none"
    body_min_clearance: float = 2.0
    max_tilt_deg: float = 40.0
    pedestal_height: float | None = None
    closing_radius: float = 1.5
    edge_margin: float = 2.5
    min_hole_spacing: float = 2.5
    voxel_size: float | None = None
    max_voxels: int = 40_000_000
    smooth_iterations: int = 3
    repair_mode: RepairMode = "auto"
    save_repaired: Path | None = None
    override_check: bool = False
    min_savings_ml: float = 15.0
    min_savings_pct: float = 15.0
    min_solid_diameter_mm: float = 22.0
    min_peel_area_cm2: float = 15.0
    min_viable_cavity_ml: float = 5.0
    report_json: Path | None = None
    max_body_candidates: int = 3000
    search_timeout_s: float = 0.0
    no_progress: bool = False
    verbose: bool = False


CANONICAL_REJECTION_KEYS: tuple[str, ...] = (
    "cavity_too_narrow",
    "no_surface_candidates",
    "ridge_or_curvature_rejected",
    "rim_or_margin_rejected",
    "air_gap_before_cavity",
    "no_full_disk_breach",
    "far_wall_blowout",
    "external_clearance_blocked",
    "preserved_part_collision",
    "spacing_conflict",
    "csg_breach_failed",
)

_RAW_TO_CANONICAL_REJECTION: dict[str, str] = {
    "cavity_too_narrow": "cavity_too_narrow",
    "no_surface_candidates": "no_surface_candidates",
    "no_valid_bottom_entries": "no_surface_candidates",
    "no_targets_in_tilt_cone": "no_surface_candidates",
    "pedestal_band_too_short": "no_surface_candidates",
    "ridge_or_curvature_rejected": "ridge_or_curvature_rejected",
    "sparse_patch": "ridge_or_curvature_rejected",
    "sharp_ridge_or_detail": "ridge_or_curvature_rejected",
    "rim_or_margin_rejected": "rim_or_margin_rejected",
    "rim_margin": "rim_or_margin_rejected",
    "rim_margin_too_tight": "rim_or_margin_rejected",
    "side_band_margin": "rim_or_margin_rejected",
    "tilt_exceeded": "rim_or_margin_rejected",
    "invalid_tilt": "rim_or_margin_rejected",
    "zero_direction": "rim_or_margin_rejected",
    "missing_bottom_map": "rim_or_margin_rejected",
    "missing_pedestal_band": "rim_or_margin_rejected",
    "non_finite_input": "rim_or_margin_rejected",
    "air_gap_before_cavity": "air_gap_before_cavity",
    "air_gap_blockage": "air_gap_before_cavity",
    "cavity_reentry": "air_gap_before_cavity",
    "invalid_entry": "air_gap_before_cavity",
    "no_full_disk_breach": "no_full_disk_breach",
    "no_cavity_overlap": "no_full_disk_breach",
    "partial_cavity_overlap": "no_full_disk_breach",
    "no_vertical_cavity_overlap": "no_full_disk_breach",
    "far_wall_blowout": "far_wall_blowout",
    "far_wall_clearance": "far_wall_blowout",
    "external_clearance_blocked": "external_clearance_blocked",
    "rear_overhang_collision": "external_clearance_blocked",
    "external_collision": "external_clearance_blocked",
    "preserved_part_collision": "preserved_part_collision",
    "spacing_conflict": "spacing_conflict",
    "csg_breach_failed": "csg_breach_failed",
}


def _map_raw_reason_to_canonical(raw_reason: str) -> str:
    """Normalize a raw tier-prefixed rejection reason to one of the 11 canonical keys."""
    stripped = raw_reason
    for prefix in ("tier1_", "tier2_", "tier3_", "tier4_"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break
    return _RAW_TO_CANONICAL_REJECTION.get(stripped, "no_full_disk_breach")


def _infer_tier_from_reason(raw_reason: str) -> str:
    for prefix, tier in (
        ("tier1_", "tier1"),
        ("tier2_", "tier2"),
        ("tier3_", "tier3"),
        ("tier4_", "tier4"),
    ):
        if raw_reason.startswith(prefix):
            return tier
    return "preflight"


@dataclass
class RejectionStats:
    """Canonical rejection counters across preflight checks and Tiers 1-4."""

    cavity_too_narrow: int = 0
    no_surface_candidates: int = 0
    ridge_or_curvature_rejected: int = 0
    rim_or_margin_rejected: int = 0
    air_gap_before_cavity: int = 0
    no_full_disk_breach: int = 0
    far_wall_blowout: int = 0
    external_clearance_blocked: int = 0
    preserved_part_collision: int = 0
    spacing_conflict: int = 0
    csg_breach_failed: int = 0

    def increment(self, key: str, count: int = 1) -> None:
        canonical = key if key in CANONICAL_REJECTION_KEYS else _map_raw_reason_to_canonical(key)
        setattr(self, canonical, getattr(self, canonical) + int(count))

    def to_dict(self) -> dict[str, int]:
        return {k: int(getattr(self, k)) for k in CANONICAL_REJECTION_KEYS}

    def non_zero_sorted(self, limit: int | None = None) -> list[tuple[str, int]]:
        items = [(k, int(getattr(self, k))) for k in CANONICAL_REJECTION_KEYS if getattr(self, k) > 0]
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        return items[:limit] if limit is not None else items

    def dominant_reason(self) -> str | None:
        items = self.non_zero_sorted(limit=1)
        return items[0][0] if items else None

    def total(self) -> int:
        return sum(int(getattr(self, k)) for k in CANONICAL_REJECTION_KEYS)


@dataclass
class PlacementDiagnostics:
    """Diagnostics accumulated across hole-placement tiers."""

    tier_counts: dict[str, int] = field(
        default_factory=lambda: {
            "bottom_vertical": 0,
            "bottom_tilted": 0,
            "side_wall": 0,
            "body_inconspicuous": 0,
        }
    )
    rejection_counts: dict[str, int] = field(default_factory=dict)
    rejection_stats: RejectionStats = field(default_factory=RejectionStats)
    tier_rejection_stats: dict[str, RejectionStats] = field(
        default_factory=lambda: {
            "preflight": RejectionStats(),
            "tier1": RejectionStats(),
            "tier2": RejectionStats(),
            "tier3": RejectionStats(),
            "tier4": RejectionStats(),
        }
    )
    max_cavity_inscribed_diameter_mm: float | None = None
    pedestal_height_mm: float | None = None
    pedestal_height_source: str | None = None

    def reject(self, reason: str, count: int = 1, *, tier: str | None = None) -> None:
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + count
        canonical = _map_raw_reason_to_canonical(reason)
        self.rejection_stats.increment(canonical, count)
        target_tier = tier if tier is not None else _infer_tier_from_reason(reason)
        if target_tier not in self.tier_rejection_stats:
            self.tier_rejection_stats[target_tier] = RejectionStats()
        self.tier_rejection_stats[target_tier].increment(canonical, count)

    def top_reasons(self, limit: int = 6) -> list[tuple[str, int]]:
        return sorted(self.rejection_counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]


# ---------------------------------------------------------------------------
# Zero-Dependency Progress Reporter & Logging Helper
# ---------------------------------------------------------------------------


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec >= 60.0:
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f"{mins}m{rem:04.1f}s"
    return f"{sec:.1f}s"


class ProgressReporter:
    """Zero-dependency CLI progress reporter writing strictly to stderr."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        tty_interval_s: float = 0.15,
        non_tty_interval_s: float = 2.0,
        bar_width: int = 20,
        total_stages: int = 7,
    ) -> None:
        self.enabled = bool(enabled)
        self.stream: TextIO = stream if stream is not None else sys.stderr
        self.is_tty: bool = (
            bool(is_tty)
            if is_tty is not None
            else bool(getattr(self.stream, "isatty", lambda: False)())
        )
        self.tty_interval_s = float(tty_interval_s)
        self.non_tty_interval_s = float(non_tty_interval_s)
        self.bar_width = max(4, int(bar_width))
        self.total_stages = max(1, int(total_stages))

        self._stage_num = 0
        self._label = ""
        self._total = 0
        self._completed = 0
        self._status = ""
        self._stage_t0 = 0.0
        self._last_emit_t = 0.0
        self._line_active = False
        self._last_line_len = 0

    def _build_bar(self, completed: int, total: int) -> str:
        if total <= 0:
            return "-" * self.bar_width
        frac = min(1.0, max(0.0, completed / total))
        filled = round(frac * self.bar_width)
        return "#" * filled + "-" * (self.bar_width - filled)

    def _format_line(
        self,
        completed: int,
        total: int,
        status: str,
        elapsed: float,
        *,
        done: bool = False,
    ) -> str:
        prefix = f"[Stage {self._stage_num}/{self.total_stages}] {self._label:<24s}"
        bar = self._build_bar(total if (done and total > 0) else completed, total)
        status_part = f" | {status}" if status else ""
        el_str = _format_duration(elapsed)

        if total > 0:
            disp_c = total if done else min(completed, total)
            pct = 100.0 if done else min(100.0, max(0.0, 100.0 * disp_c / total))
            if done:
                tail = f"elapsed {el_str} | done"
            elif disp_c > 0 and elapsed > 0.01:
                eta = elapsed * (total - disp_c) / disp_c
                tail = f"elapsed {el_str} | ETA {_format_duration(eta)}"
            else:
                tail = f"elapsed {el_str} | ETA --"
            return f"{prefix} [{bar}] {pct:5.1f}% ({disp_c}/{total}){status_part} | {tail}"

        if done:
            return f"{prefix} [{bar}]{status_part} | elapsed {el_str} | done"
        return f"{prefix} [{bar}]{status_part} | elapsed {el_str}"

    def _emit(self, line: str, *, end_line: bool = False) -> None:
        if not self.enabled:
            return
        if self.is_tty:
            term_cols = shutil.get_terminal_size((100, 24)).columns
            max_cols = max(20, term_cols - 1)
            clipped = line[:max_cols]
            pad = max(0, self._last_line_len - len(clipped))
            if end_line:
                self.stream.write(f"\r{clipped}{' ' * pad}\n")
                self._line_active = False
                self._last_line_len = 0
            else:
                self.stream.write(f"\r{clipped}{' ' * pad}")
                self._line_active = True
                self._last_line_len = len(clipped)
        else:
            self.stream.write(f"{line}\n")
            self._line_active = False
            self._last_line_len = 0
        self.stream.flush()

    def clear_line(self) -> None:
        if not self.enabled or not self.is_tty or not self._line_active:
            return
        self.stream.write(f"\r{' ' * self._last_line_len}\r")
        self.stream.flush()
        self._line_active = False
        self._last_line_len = 0

    def stage_start(self, stage_num: int, label: str, total: int = 0) -> None:
        if not self.enabled:
            return
        if self._line_active and self.is_tty:
            self.stream.write("\n")
            self.stream.flush()
            self._line_active = False
            self._last_line_len = 0
        self._stage_num = int(stage_num)
        self._label = label
        self._total = max(0, int(total))
        self._completed = 0
        self._status = ""
        now = time.monotonic()
        self._stage_t0 = now
        self._last_emit_t = now
        line = self._format_line(0, self._total, "", 0.0, done=False)
        self._emit(line, end_line=not self.is_tty)

    def update(
        self,
        completed: int,
        *,
        total: int | None = None,
        status: str = "",
        force: bool = False,
    ) -> None:
        if not self.enabled:
            return
        if total is not None:
            self._total = max(0, int(total))
        self._completed = max(0, int(completed))
        self._status = status
        now = time.monotonic()
        interval = self.tty_interval_s if self.is_tty else self.non_tty_interval_s
        if not force and (now - self._last_emit_t) < interval:
            return
        self._last_emit_t = now
        line = self._format_line(
            self._completed, self._total, self._status, now - self._stage_t0, done=False
        )
        self._emit(line, end_line=not self.is_tty)

    def stage_done(self, status: str = "") -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        final_status = status if status else self._status
        final_completed = self._total if self._total > 0 else self._completed
        line = self._format_line(
            final_completed, self._total, final_status, now - self._stage_t0, done=True
        )
        self._last_emit_t = now
        self._emit(line, end_line=True)


_ACTIVE_PROGRESS: ProgressReporter | None = None


def _log(msg: str, *, verbose: bool = False, always: bool = True) -> None:
    if always or verbose:
        if _ACTIVE_PROGRESS is not None:
            _ACTIVE_PROGRESS.clear_line()
        print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Manifold / Trimesh Conversion Helpers
# ---------------------------------------------------------------------------


def trimesh_to_manifold(mesh: trimesh.Trimesh, label: str = "mesh") -> m3d.Manifold:
    """Convert a closed, consistently wound Trimesh into a manifold3d.Manifold."""
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise GeometryError(f"Invalid mesh array shapes for {label}: {verts.shape}, {faces.shape}")

    m3d_mesh = m3d.Mesh(vert_properties=verts, tri_verts=faces)
    merged = m3d_mesh.merge()
    if isinstance(merged, m3d.Mesh):
        m3d_mesh = merged
    try:
        solid = m3d.Manifold(m3d_mesh)
    except Exception as exc:
        raise GeometryError(f"Failed to construct Manifold for {label}: {exc}") from exc

    status = solid.status()
    if status != m3d.Error.NoError:
        raise GeometryError(f"Manifold error for {label}: {status}")
    return solid


def manifold_to_trimesh(solid: m3d.Manifold, label: str = "manifold") -> trimesh.Trimesh:
    """Convert a manifold3d.Manifold into a clean, welded Trimesh."""
    status = solid.status()
    if status != m3d.Error.NoError:
        raise GeometryError(f"Manifold error before export for {label}: {status}")
    m_out = solid.to_mesh()
    verts = np.asarray(m_out.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(m_out.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise GeometryError(f"Resulting mesh for {label} is empty.")
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def _rotation_matrix_from_z(target_dir: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix mapping +Z to unit vector target_dir."""
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = np.asarray(target_dir, dtype=np.float64)
    d = d / np.linalg.norm(d)
    c = float(np.clip(np.dot(z_axis, d), -1.0, 1.0))

    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        # 180-degree rotation around X axis
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )

    v = np.cross(z_axis, d)
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def make_hole_manifold(hole: DrainHole, segments: int = 64) -> m3d.Manifold:
    """Build a positioned straight cylindrical Manifold representing a drain hole."""
    total_length = hole.overshoot_out + hole.drill_length
    if total_length <= 0.0:
        raise GeometryError("Drill cylinder length must be positive.")

    cyl = m3d.Manifold.cylinder(total_length, hole.radius, hole.radius, segments, False)
    rot = _rotation_matrix_from_z(hole.direction)
    start_pt = hole.entry_point - hole.overshoot_out * hole.direction
    mat = np.zeros((3, 4), dtype=np.float64)
    mat[:, :3] = rot
    mat[:, 3] = start_pt
    return cyl.transform(mat)


# ---------------------------------------------------------------------------
# Generalized 3D Hole Geometry Math
# ---------------------------------------------------------------------------


def orthonormal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two orthonormal vectors (u, v) perpendicular to unit vector direction."""
    d = np.asarray(direction, dtype=np.float64)
    nrm = float(np.linalg.norm(d))
    if nrm == 0.0:
        raise ValueError("Direction vector must be non-zero.")
    d = d / nrm
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(d, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(d, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(d, u)
    v = v / np.linalg.norm(v)
    return u, v


def segment_to_segment_distance(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> float:
    """Exact minimum 3D Euclidean distance between finite segments [p1, q1] and [p2, q2].

    Follows Christer Ericson's Real-Time Collision Detection algorithm, handling
    degenerate and parallel segments cleanly.
    """
    p1 = np.asarray(p1, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12

    if a <= eps and e <= eps:
        return float(np.linalg.norm(p1 - p2))

    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if abs(denom) > eps:
                s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))

    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def cylinder_clearance_3d(hole_a: DrainHole, hole_b: DrainHole) -> float:
    """Minimum solid web thickness between two finite drain-hole cylinders."""
    a0 = hole_a.entry_point
    a1 = hole_a.entry_point + hole_a.drill_length * hole_a.direction
    b0 = hole_b.entry_point
    b1 = hole_b.entry_point + hole_b.drill_length * hole_b.direction
    axis_dist = segment_to_segment_distance(a0, a1, b0, b1)
    return axis_dist - (hole_a.radius + hole_b.radius)


def oblique_ellipse_footprint_points(
    entry_point: np.ndarray,
    direction: np.ndarray,
    surface_normal: np.ndarray,
    radius: float,
    num_samples: int = 24,
) -> np.ndarray:
    """Sample points on the elliptical intersection of a cylinder with a planar face.

    The cylinder has axis ``direction`` and ``radius``, intersecting the plane
    passing through ``entry_point`` with inward normal ``surface_normal``.
    """
    entry = np.asarray(entry_point, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    n = np.asarray(surface_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)

    cos_theta = float(np.dot(d, n))
    if cos_theta <= 1e-6:
        raise ValueError("Cylinder direction must point inward into the surface plane.")

    # Project direction onto the entry plane to obtain major axis direction
    d_proj = d - cos_theta * n
    proj_norm = float(np.linalg.norm(d_proj))
    if proj_norm < 1e-9:
        major_axis, minor_axis = orthonormal_basis(n)
    else:
        major_axis = d_proj / proj_norm
        minor_axis = np.cross(n, major_axis)
        minor_axis = minor_axis / np.linalg.norm(minor_axis)

    semi_major = radius / cos_theta
    semi_minor = radius
    angles = np.linspace(0.0, 2.0 * math.pi, num_samples, endpoint=False)
    pts = (
        entry[None, :]
        + (np.cos(angles) * semi_major)[:, None] * major_axis[None, :]
        + (np.sin(angles) * semi_minor)[:, None] * minor_axis[None, :]
    )
    return pts


def check_bottom_ellipse_margin(
    entry_point: np.ndarray,
    direction: np.ndarray,
    radius: float,
    edge_margin: float,
    bottom_dist_2d: np.ndarray,
    origin: np.ndarray,
    dx: float,
    max_tilt_deg: float,
    num_samples: int = 24,
) -> tuple[bool, str]:
    """Verify tilt limit and rim margin of a tilted cylinder's ellipse on Z=0."""
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm == 0.0:
        return False, "zero_direction"
    d = d / d_norm
    cos_theta = float(np.clip(np.dot(d, n), -1.0, 1.0))
    if cos_theta <= 1e-6:
        return False, "invalid_tilt"
    tilt_deg = math.degrees(math.acos(cos_theta))
    if tilt_deg > max_tilt_deg + 1e-6:
        return False, "tilt_exceeded"

    pts = oblique_ellipse_footprint_points(entry_point, d, n, radius, num_samples=num_samples)
    pts_all = np.vstack([entry_point[None, :], pts])

    # EDT on pixel centers overestimates true boundary distance by 0.5 * dx
    required_edt = edge_margin + 0.5 * dx
    fx = (pts_all[:, 0] - origin[0]) / dx
    fy = (pts_all[:, 1] - origin[1]) / dx
    nx, ny = bottom_dist_2d.shape
    if np.any(fx < 0.0) or np.any(fx > nx - 1) or np.any(fy < 0.0) or np.any(fy > ny - 1):
        return False, "rim_margin"

    dists = ndi.map_coordinates(
        bottom_dist_2d,
        np.vstack([fx, fy]),
        order=1,
        mode="constant",
        cval=0.0,
    )
    if float(dists.min()) < required_edt:
        return False, "rim_margin"
    return True, "ok"


def _make_disk_offsets(radius: float, inner_ring: int = 8, outer_ring: int = 16) -> np.ndarray:
    """Return 2D (a, b) offsets covering the full disk: center + inner + perimeter rings."""
    pts = [(0.0, 0.0)]
    for k in range(inner_ring):
        ang = 2.0 * math.pi * k / inner_ring
        pts.append((0.5 * radius * math.cos(ang), 0.5 * radius * math.sin(ang)))
    for k in range(outer_ring):
        ang = 2.0 * math.pi * k / outer_ring
        pts.append((radius * math.cos(ang), radius * math.sin(ang)))
    return np.asarray(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Stage 1a: Exact Topological Health Audit & Fidelity Guards
# ---------------------------------------------------------------------------


def _compute_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact signed volume of a triangle soup."""
    if len(faces) == 0 or len(vertices) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _valid_face_mask(vertices: np.ndarray, faces: np.ndarray, area_eps: float = 1e-12) -> np.ndarray:
    """Return boolean mask of faces that are finite, non-repeated, and non-zero area."""
    if len(faces) == 0:
        return np.zeros(0, dtype=bool)
    non_rep = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    finite = np.all(np.isfinite(v0) & np.isfinite(v1) & np.isfinite(v2), axis=1)
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cross, axis=1)
    return non_rep & finite & (area2 > 2.0 * area_eps)


def _count_non_manifold_vertices(valid_faces: np.ndarray) -> int:
    """Count pinch/bowtie vertices whose incident face link splits into >1 fan."""
    if len(valid_faces) == 0:
        return 0
    # Build per-vertex list of link edges (b, c) opposite v in triangle (v, b, c)
    links: dict[int, list[tuple[int, int]]] = {}
    for tri in valid_faces.tolist():
        a, b, c = tri
        links.setdefault(a, []).append((b, c))
        links.setdefault(b, []).append((c, a))
        links.setdefault(c, []).append((a, b))

    nm_verts = 0
    for edge_list in links.values():
        if len(edge_list) <= 1:
            continue
        adj: dict[int, list[int]] = {}
        for u, w in edge_list:
            adj.setdefault(u, []).append(w)
            adj.setdefault(w, []).append(u)
        visited: set[int] = set()
        comps = 0
        for node in adj:
            if node in visited:
                continue
            comps += 1
            if comps > 1:
                nm_verts += 1
                break
            stack = [node]
            visited.add(node)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
    return nm_verts


def audit_mesh_health(mesh: trimesh.Trimesh) -> MeshHealthReport:
    """Compute exact topological and manifold3d health metrics for ``mesh``."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = len(verts)
    n_faces = len(faces)

    if n_verts == 0 or n_faces == 0:
        return MeshHealthReport(
            vertex_count=n_verts,
            face_count=n_faces,
            component_count=0,
            boundary_edge_count=0,
            boundary_loop_count=0,
            non_manifold_edge_count=0,
            non_manifold_vertex_count=0,
            degenerate_face_count=0,
            duplicate_face_count=0,
            is_watertight=False,
            is_winding_consistent=False,
            signed_volume=0.0,
            manifold3d_ok=False,
            manifold3d_status="EmptyMesh",
        )

    valid_mask = _valid_face_mask(verts, faces)
    degenerate_face_count = int(np.sum(~valid_mask))
    valid_faces = faces[valid_mask]

    duplicate_face_count = 0
    boundary_edge_count = 0
    boundary_loop_count = 0
    non_manifold_edge_count = 0
    non_manifold_vertex_count = 0

    if len(valid_faces) > 0:
        sorted_tris = np.sort(valid_faces, axis=1)
        _, dup_counts = np.unique(sorted_tris, axis=0, return_counts=True)
        duplicate_face_count = int(np.sum(dup_counts - 1))

        # Directed half-edges from valid faces
        f0 = valid_faces[:, 0]
        f1 = valid_faces[:, 1]
        f2 = valid_faces[:, 2]
        ea = np.concatenate([f0, f1, f2])
        eb = np.concatenate([f1, f2, f0])
        eu = np.minimum(ea, eb)
        ev = np.maximum(ea, eb)
        stride = np.int64(n_verts + 1)
        edge_keys = eu.astype(np.int64) * stride + ev.astype(np.int64)
        signs = np.where(ea < eb, 1, -1).astype(np.int64)

        uniq_keys, inv, counts = np.unique(edge_keys, return_inverse=True, return_counts=True)
        boundary_mask = counts == 1
        boundary_edge_count = int(np.sum(boundary_mask))

        if boundary_edge_count > 0:
            b_keys = uniq_keys[boundary_mask]
            bu = b_keys // stride
            bv = b_keys % stride
            b_verts, b_mapped = np.unique(np.concatenate([bu, bv]), return_inverse=True)
            half = len(bu)
            mu = b_mapped[:half]
            mv = b_mapped[half:]
            n_bv = len(b_verts)
            b_adj = sp.csr_matrix(
                (np.ones(2 * half, dtype=np.int8), (np.concatenate([mu, mv]), np.concatenate([mv, mu]))),
                shape=(n_bv, n_bv),
            )
            boundary_loop_count, _ = connected_components(b_adj, directed=False)

        nm_gt2 = counts > 2
        dir_sum = np.bincount(inv, weights=signs, minlength=len(counts))
        nm_winding = (counts == 2) & (dir_sum != 0)
        non_manifold_edge_count = int(np.sum(nm_gt2 | nm_winding))

        non_manifold_vertex_count = _count_non_manifold_vertices(valid_faces)

    try:
        comp_count = len(mesh.split(only_watertight=False, repair=False))
    except Exception:  # noqa: BLE001
        comp_count = 0

    signed_vol = _compute_signed_volume(verts, valid_faces)
    is_watertight = bool(mesh.is_watertight) if np.all(np.isfinite(verts)) else False
    is_winding_consistent = (
        bool(mesh.is_winding_consistent) if np.all(np.isfinite(verts)) else False
    )

    m3d_ok = False
    m3d_status = "Unknown"
    if len(valid_faces) > 0 and np.all(np.isfinite(verts)):
        try:
            solid = trimesh_to_manifold(mesh, label="health_audit")
            status = solid.status()
            if status == m3d.Error.NoError and not solid.is_empty() and solid.volume() > 0.0:
                m3d_ok = True
                m3d_status = "NoError"
            elif solid.is_empty():
                m3d_status = "EmptyManifold"
            elif solid.volume() <= 0.0:
                m3d_status = f"NonPositiveVolume({solid.volume():.3f})"
            else:
                m3d_status = str(status)
        except GeometryError as exc:
            m3d_status = str(exc)
    else:
        m3d_status = "NonFiniteOrEmpty"

    return MeshHealthReport(
        vertex_count=n_verts,
        face_count=n_faces,
        component_count=comp_count,
        boundary_edge_count=boundary_edge_count,
        boundary_loop_count=boundary_loop_count,
        non_manifold_edge_count=non_manifold_edge_count,
        non_manifold_vertex_count=non_manifold_vertex_count,
        degenerate_face_count=degenerate_face_count,
        duplicate_face_count=duplicate_face_count,
        is_watertight=is_watertight,
        is_winding_consistent=is_winding_consistent,
        signed_volume=signed_vol,
        manifold3d_ok=m3d_ok,
        manifold3d_status=m3d_status,
    )


def sample_surface_points(
    mesh: trimesh.Trimesh,
    n_samples: int = 3000,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic area-weighted surface point sampling in pure NumPy."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0 or n_samples <= 0:
        return np.empty((0, 3), dtype=np.float64)

    valid = _valid_face_mask(verts, faces)
    if not np.any(valid):
        finite_v = verts[np.all(np.isfinite(verts), axis=1)]
        return finite_v[:n_samples] if len(finite_v) > 0 else np.empty((0, 3), dtype=np.float64)

    vf = faces[valid]
    v0 = verts[vf[:, 0]]
    v1 = verts[vf[:, 1]]
    v2 = verts[vf[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    if total_area <= 0.0:
        return v0[:n_samples]

    probs = areas / total_area
    rng = np.random.default_rng(seed)
    tri_idx = rng.choice(len(vf), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = (1.0 - r1)[:, None]
    w1 = (r1 * (1.0 - r2))[:, None]
    w2 = (r1 * r2)[:, None]
    return w0 * v0[tri_idx] + w1 * v1[tri_idx] + w2 * v2[tri_idx]


def check_repair_fidelity(
    repaired_mesh: trimesh.Trimesh,
    primary_body: trimesh.Trimesh,
    repaired_health: MeshHealthReport,
    original_extents: np.ndarray,
    original_sample_points: np.ndarray,
) -> FidelityResult:
    """Enforce strict manifoldness, bbox retention, and one-sided surface coverage."""
    if not repaired_health.is_clean:
        return FidelityResult(
            passed=False,
            reason=f"Repaired mesh still has defects ({repaired_health.defect_summary()})",
            extent_ratios=[0.0, 0.0, 0.0],
            p95_surface_deviation_mm=float("inf"),
            coverage_pct=0.0,
            tolerance_mm=0.0,
        )

    primary_shells = len(primary_body.split(only_watertight=False, repair=False))
    if primary_shells != 1:
        return FidelityResult(
            passed=False,
            reason=f"Primary body must have exactly 1 outer shell after repair, got {primary_shells}",
            extent_ratios=[0.0, 0.0, 0.0],
            p95_surface_deviation_mm=float("inf"),
            coverage_pct=0.0,
            tolerance_mm=0.0,
        )

    orig_ext = np.asarray(original_extents, dtype=np.float64)
    rep_ext = np.asarray(repaired_mesh.extents, dtype=np.float64)
    ratios: list[float] = []
    for axis in range(3):
        if orig_ext[axis] <= 1e-6:
            ratios.append(1.0)
            continue
        r = float(rep_ext[axis] / orig_ext[axis])
        ratios.append(r)
        if not (0.92 <= r <= 1.08):
            return FidelityResult(
                passed=False,
                reason=(
                    f"Bounding-box extent ratio on axis {axis} ({r:.3f}) outside [0.92, 1.08]"
                ),
                extent_ratios=ratios,
                p95_surface_deviation_mm=float("inf"),
                coverage_pct=0.0,
                tolerance_mm=0.0,
            )

    tol_mm = max(1.5, 0.02 * float(np.max(orig_ext)))
    if len(original_sample_points) == 0:
        return FidelityResult(
            passed=True,
            reason="ok",
            extent_ratios=ratios,
            p95_surface_deviation_mm=0.0,
            coverage_pct=100.0,
            tolerance_mm=tol_mm,
        )

    dense_rep = sample_surface_points(repaired_mesh, n_samples=15_000, seed=1337)
    rep_verts = np.asarray(repaired_mesh.vertices, dtype=np.float64)
    ref_cloud = np.vstack([dense_rep, rep_verts]) if len(dense_rep) > 0 else rep_verts
    tree = cKDTree(ref_cloud)
    dists, _ = tree.query(original_sample_points, k=1)
    p95 = float(np.percentile(dists, 95))
    coverage_pct = float(100.0 * np.mean(dists <= tol_mm))

    if coverage_pct < 95.0:
        return FidelityResult(
            passed=False,
            reason=(
                f"Surface coverage too low: {coverage_pct:.2f}% within {tol_mm:.3f} mm "
                f"(required >= 95.0%, p95={p95:.3f} mm)"
            ),
            extent_ratios=ratios,
            p95_surface_deviation_mm=p95,
            coverage_pct=coverage_pct,
            tolerance_mm=tol_mm,
        )

    return FidelityResult(
        passed=True,
        reason="ok",
        extent_ratios=ratios,
        p95_surface_deviation_mm=p95,
        coverage_pct=coverage_pct,
        tolerance_mm=tol_mm,
    )


# ---------------------------------------------------------------------------
# Stage 1b: 3-Tier Escalating Auto-Repair Cascade
# ---------------------------------------------------------------------------


def _clean_trimesh_copy(mesh: trimesh.Trimesh, *, merge_verts: bool = True) -> trimesh.Trimesh:
    """Strip visuals/metadata and optionally weld coincident vertices."""
    out = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64).copy(),
        faces=np.asarray(mesh.faces, dtype=np.int64).copy(),
        process=False,
    )
    if merge_verts and len(out.vertices) > 0:
        out.merge_vertices(merge_tex=True, merge_norm=True)
    return out


def _sanitize_mesh_basic(mesh: trimesh.Trimesh, *, merge_verts: bool = True) -> trimesh.Trimesh:
    """Remove NaN/Inf verts, degenerate faces, duplicate faces, and unreferenced verts."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if len(verts) == 0 or len(faces) == 0:
        return trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), process=False)

    valid = _valid_face_mask(verts, faces)
    faces = faces[valid]
    if len(faces) == 0:
        return trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), process=False)

    out = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if merge_verts:
        out.merge_vertices(merge_tex=True, merge_norm=True)

    # Re-filter faces collapsed by vertex welding
    v2 = np.asarray(out.vertices, dtype=np.float64)
    f2 = np.asarray(out.faces, dtype=np.int64)
    keep = _valid_face_mask(v2, f2)
    f2 = f2[keep]
    if len(f2) > 0:
        sorted_tris = np.sort(f2, axis=1)
        _, first_idx = np.unique(sorted_tris, axis=0, return_index=True)
        f2 = f2[np.sort(first_idx)]

    out = trimesh.Trimesh(vertices=v2, faces=f2, process=False)
    out.remove_unreferenced_vertices()
    return out


def _fix_component_orientation(comp: trimesh.Trimesh) -> trimesh.Trimesh:
    """Coherently orient faces on a component and ensure positive signed volume."""
    c = comp.copy()
    if len(c.faces) == 0:
        return c
    try:
        trimesh.repair.fix_normals(c, multibody=False)
    except Exception as exc:  # noqa: BLE001
        _log(f"Note: trimesh.repair.fix_normals skipped: {exc}", verbose=False, always=False)
    vol = _compute_signed_volume(
        np.asarray(c.vertices, dtype=np.float64), np.asarray(c.faces, dtype=np.int64)
    )
    if vol < 0.0:
        c.invert()
    return c


def _filter_microscopic_dust(
    parts: list[trimesh.Trimesh],
    primary_ref_vol: float,
) -> list[trimesh.Trimesh]:
    """Drop only microscopic floating dust (<0.1% primary vol AND <12 faces)."""
    if len(parts) <= 1 or primary_ref_vol <= 0.0:
        return parts
    vol_thresh = 0.001 * primary_ref_vol
    kept: list[trimesh.Trimesh] = []
    for p in parts:
        vol = abs(
            _compute_signed_volume(
                np.asarray(p.vertices, dtype=np.float64), np.asarray(p.faces, dtype=np.int64)
            )
        )
        if vol < vol_thresh and len(p.faces) < 12:
            continue
        kept.append(p)
    return kept if kept else parts


def _strip_enclosed_interior_shells(parts: list[trimesh.Trimesh]) -> list[trimesh.Trimesh]:
    """Remove closed components strictly enclosed inside a larger manifold exterior shell."""
    if len(parts) <= 1:
        return parts

    entries: list[tuple[trimesh.Trimesh, float, np.ndarray, m3d.Manifold | None]] = []
    for p in parts:
        vol = abs(
            _compute_signed_volume(
                np.asarray(p.vertices, dtype=np.float64), np.asarray(p.faces, dtype=np.int64)
            )
        )
        solid: m3d.Manifold | None = None
        if p.is_watertight and vol > 0.0:
            try:
                cand = trimesh_to_manifold(p, label="enclosure_check")
                if cand.volume() > 0.0:
                    solid = cand
            except GeometryError:
                solid = None
        entries.append((p, vol, np.asarray(p.bounds, dtype=np.float64), solid))

    keep = [True] * len(entries)
    for i, (pi, vi, bi, _) in enumerate(entries):
        if len(pi.vertices) == 0:
            keep[i] = False
            continue
        sample_pt = np.mean(np.asarray(pi.vertices, dtype=np.float64), axis=0, keepdims=True)
        for j, (_, vj, bj, sj) in enumerate(entries):
            if i == j or sj is None or vj <= vi:
                continue
            if np.all(bi[0] >= bj[0] - 1e-4) and np.all(bi[1] <= bj[1] + 1e-4):
                try:
                    wn = sj.winding_number(sample_pt)
                    if wn and wn[0] > 0:
                        keep[i] = False
                        break
                except Exception as exc:  # noqa: BLE001
                    _log(
                        f"Note: enclosure winding check skipped: {exc}",
                        verbose=False,
                        always=False,
                    )
                    continue

    kept = [entries[i][0] for i in range(len(entries)) if keep[i]]
    return kept if kept else parts


def _progressive_micro_weld(mesh: trimesh.Trimesh, tol: float) -> trimesh.Trimesh:
    """Snap near-coincident vertices within ``tol`` using cKDTree + union-find."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if len(verts) == 0 or len(faces) == 0:
        return mesh

    tree = cKDTree(verts)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    if len(pairs) == 0:
        return mesh

    parent = np.arange(len(verts), dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in pairs.tolist():
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(len(verts)):
        parent[i] = _find(i)

    new_faces = parent[faces]
    out = _sanitize_mesh_basic(
        trimesh.Trimesh(vertices=verts, faces=new_faces, process=False), merge_verts=False
    )
    return _fix_component_orientation(out)


def _assemble_components(parts: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Concatenate component meshes without re-merging distinct pinch-split vertices."""
    valid_parts = [p for p in parts if len(p.vertices) > 0 and len(p.faces) > 0]
    if not valid_parts:
        return trimesh.Trimesh(
            vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), process=False
        )
    if len(valid_parts) == 1:
        return valid_parts[0].copy()

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for p in valid_parts:
        pv = np.asarray(p.vertices, dtype=np.float64)
        pf = np.asarray(p.faces, dtype=np.int64)
        verts_list.append(pv)
        faces_list.append(pf + offset)
        offset += len(pv)
    return trimesh.Trimesh(
        vertices=np.vstack(verts_list),
        faces=np.vstack(faces_list),
        process=False,
    )


def _merge_intersecting_solids(
    parts: Sequence[trimesh.Trimesh],
    *,
    verbose: bool = False,
) -> list[trimesh.Trimesh]:
    """Boolean-union watertight positive-volume shells that physically touch or interpenetrate."""
    n_parts = len(parts)
    if n_parts <= 1:
        return [p.copy() for p in parts]

    pad = 1e-3
    bounds_min: list[np.ndarray | None] = [None] * n_parts
    bounds_max: list[np.ndarray | None] = [None] * n_parts
    eligible = [False] * n_parts
    for i, p in enumerate(parts):
        if len(p.faces) == 0 or not p.is_watertight:
            continue
        vol = _compute_signed_volume(
            np.asarray(p.vertices, dtype=np.float64), np.asarray(p.faces, dtype=np.int64)
        )
        if vol <= 0.0:
            continue
        b = np.asarray(p.bounds, dtype=np.float64)
        bounds_min[i] = b[0]
        bounds_max[i] = b[1]
        eligible[i] = True

    parent = list(range(n_parts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_parts):
        if not eligible[i]:
            continue
        bi_min = bounds_min[i]
        bi_max = bounds_max[i]
        assert bi_min is not None and bi_max is not None
        for j in range(i + 1, n_parts):
            if not eligible[j]:
                continue
            bj_min = bounds_min[j]
            bj_max = bounds_max[j]
            assert bj_min is not None and bj_max is not None
            if np.all(bi_min <= bj_max + pad) and np.all(bj_min <= bi_max + pad):
                _union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n_parts):
        clusters.setdefault(_find(i), []).append(i)

    result: list[trimesh.Trimesh] = []
    for indices in clusters.values():
        if len(indices) == 1:
            result.append(parts[indices[0]].copy())
            continue

        valid_indices: list[int] = []
        valid_manifolds: list[m3d.Manifold] = []
        passthrough: list[trimesh.Trimesh] = []

        for idx in indices:
            p = parts[idx]
            try:
                m = trimesh_to_manifold(p, label=f"merge_solid_{idx}")
                if m.status() == m3d.Error.NoError and m.volume() > 0.0:
                    valid_indices.append(idx)
                    valid_manifolds.append(m)
                    continue
            except GeometryError:
                pass
            passthrough.append(p.copy())

        if len(valid_manifolds) < 2:
            result.extend(parts[idx].copy() for idx in indices)
            continue

        unioned = m3d.Manifold.batch_boolean(valid_manifolds, m3d.OpType.Add)
        if unioned.status() != m3d.Error.NoError:
            _log(
                f"WARNING: Boolean union failed during intersecting-solid merge ({unioned.status()}); "
                "keeping original components separate.",
                verbose=verbose,
                always=True,
            )
            result.extend(parts[idx].copy() for idx in indices)
            continue

        decomposed = unioned.decompose()
        if len(decomposed) == len(valid_manifolds):
            result.extend(parts[idx].copy() for idx in valid_indices)
            result.extend(passthrough)
            continue

        _log(
            f"Stage 1: Boolean-unioned {len(valid_manifolds)} intersecting solid(s) into "
            f"{len(decomposed)} watertight component(s).",
            verbose=verbose,
            always=True,
        )
        for d in decomposed:
            tm = manifold_to_trimesh(d, label="merged_solid")
            shells = [
                _clean_trimesh_copy(s, merge_verts=False)
                for s in tm.split(only_watertight=False, repair=False)
            ]
            if len(shells) > 1:
                pos_shells = [
                    s
                    for s in shells
                    if _compute_signed_volume(
                        np.asarray(s.vertices, dtype=np.float64),
                        np.asarray(s.faces, dtype=np.int64),
                    )
                    > 0.0
                ]
                result.extend(pos_shells if pos_shells else [tm])
            elif shells:
                result.append(shells[0])
            else:
                result.append(tm)
        result.extend(passthrough)

    return result


def _select_primary_and_preserved(
    parts: Sequence[trimesh.Trimesh],
    ref_min_z: float,
    z_tol: float = 0.05,
) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh]]:
    """Select the largest-volume component resting on the pedestal bottom plane."""
    if not parts:
        raise InputValidationError("No connected components remain after validation/repair.")

    def _comp_vol(p: trimesh.Trimesh) -> float:
        return float(
            _compute_signed_volume(
                np.asarray(p.vertices, dtype=np.float64), np.asarray(p.faces, dtype=np.int64)
            )
        )

    bottom_candidates = [
        (i, p, _comp_vol(p))
        for i, p in enumerate(parts)
        if len(p.faces) > 0 and float(p.bounds[0, 2]) <= ref_min_z + z_tol and _comp_vol(p) > 0.0
    ]
    if not bottom_candidates:
        actual_min_z = min(float(p.bounds[0, 2]) for p in parts if len(p.faces) > 0)
        bottom_candidates = [
            (i, p, _comp_vol(p))
            for i, p in enumerate(parts)
            if len(p.faces) > 0
            and float(p.bounds[0, 2]) <= actual_min_z + max(z_tol, 0.5)
            and _comp_vol(p) > 0.0
        ]
    if not bottom_candidates:
        raise InputValidationError(
            "No connected component with positive volume rests on the bottom plane."
        )

    primary_idx, primary_orig, _ = max(bottom_candidates, key=lambda item: item[2])
    preserved = [p.copy() for i, p in enumerate(parts) if i != primary_idx]
    return primary_orig.copy(), preserved


def _split_components_topological(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Split mesh into vertex-connected components without modifying any face topology.

    Unlike ``trimesh.split()``, keeps non-manifold edge fins and pinch-vertex joins
    attached to their parent body so Tier 1 PyMeshLab can repair them cleanly while
    still isolating truly disconnected shells.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return []

    n_v = len(verts)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([f0, f1, f2, f1, f2, f0])
    cols = np.concatenate([f1, f2, f0, f0, f1, f2])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_comp, vert_labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return [mesh.copy()]

    face_labels = vert_labels[f0]
    parts: list[trimesh.Trimesh] = []
    for cid in range(n_comp):
        sel = face_labels == cid
        if not np.any(sel):
            continue
        sub_faces = faces[sel]
        used_v, inv = np.unique(sub_faces, return_inverse=True)
        sub_verts = verts[used_v].copy()
        remapped_faces = inv.reshape(-1, 3).astype(np.int64)
        parts.append(trimesh.Trimesh(vertices=sub_verts, faces=remapped_faces, process=False))
    return parts


def _run_tier0_sanitize(
    raw_mesh: trimesh.Trimesh,
    original_extents: np.ndarray,
    original_sample_points: np.ndarray,
    original_min_z: float,
) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh], trimesh.Trimesh, MeshHealthReport, FidelityResult]:
    """Tier 0: Zero-loss sanitization, winding fix, dust/cavity strip & micro-weld."""
    base = _sanitize_mesh_basic(raw_mesh, merge_verts=True)
    raw_parts = _split_components_topological(base) if len(base.faces) > 0 else []
    oriented = [_fix_component_orientation(p) for p in raw_parts if len(p.faces) > 0]
    ref_vol = max(
        (abs(_compute_signed_volume(np.asarray(p.vertices), np.asarray(p.faces))) for p in oriented),
        default=0.0,
    )
    filtered = _filter_microscopic_dust(oriented, ref_vol)
    stripped = _strip_enclosed_interior_shells(filtered)
    assembled = _assemble_components(stripped)
    health = audit_mesh_health(assembled)

    if health.is_clean:
        merged = _merge_intersecting_solids(stripped)
        if len(merged) != len(stripped):
            stripped = merged
            assembled = _assemble_components(stripped)
            health = audit_mesh_health(assembled)
        primary, preserved = _select_primary_and_preserved(stripped, original_min_z, z_tol=0.5)
        fidelity = check_repair_fidelity(
            assembled, primary, health, original_extents, original_sample_points
        )
        if fidelity.passed:
            return primary, preserved, assembled, health, fidelity

    # Bounded progressive micro-welding only for small open seams without >2-face edges
    if health.boundary_edge_count > 0 and health.non_manifold_edge_count == 0:
        bbox_diag = float(np.linalg.norm(original_extents))
        for factor in (1e-5, 1e-4):
            tol = factor * max(bbox_diag, 1.0)
            welded = _progressive_micro_weld(assembled, tol)
            w_parts = _split_components_topological(welded) if len(welded.faces) > 0 else []
            w_oriented = [_fix_component_orientation(p) for p in w_parts if len(p.faces) > 0]
            w_filtered = _filter_microscopic_dust(w_oriented, ref_vol)
            w_stripped = _strip_enclosed_interior_shells(w_filtered)
            w_assembled = _assemble_components(w_stripped)
            w_health = audit_mesh_health(w_assembled)
            if w_health.is_clean:
                w_merged = _merge_intersecting_solids(w_stripped)
                if len(w_merged) != len(w_stripped):
                    w_stripped = w_merged
                    w_assembled = _assemble_components(w_stripped)
                    w_health = audit_mesh_health(w_assembled)
                primary, preserved = _select_primary_and_preserved(
                    w_stripped, original_min_z, z_tol=0.5
                )
                fidelity = check_repair_fidelity(
                    w_assembled, primary, w_health, original_extents, original_sample_points
                )
                if fidelity.passed:
                    return primary, preserved, w_assembled, w_health, fidelity
            assembled = w_assembled
            stripped = w_stripped
            health = w_health

    try:
        primary, preserved = _select_primary_and_preserved(stripped, original_min_z, z_tol=0.5)
    except InputValidationError:
        primary = assembled
        preserved = []
    fidelity = check_repair_fidelity(
        assembled, primary, health, original_extents, original_sample_points
    )
    return primary, preserved, assembled, health, fidelity


def _pymeshlab_clear_non_manifold(ms: object, *, max_iters: int = 5) -> dict[str, object]:
    """Iteratively remove duplicate/null faces and repair non-manifold edges/vertices."""
    empty_topo: dict[str, object] = {
        "faces_number": 0,
        "non_two_manifold_edges": 0,
        "non_two_manifold_vertices": 0,
        "number_holes": 0,
        "is_mesh_two_manifold": True,
    }
    if ms.current_mesh().face_number() == 0:
        return empty_topo

    nm_edge_params = ms.filter_parameter_values("meshing_repair_non_manifold_edges")
    nm_edge_kwargs: dict[str, object] = (
        {"method": "Remove Faces"} if "method" in nm_edge_params else {}
    )
    nm_vert_params = ms.filter_parameter_values("meshing_repair_non_manifold_vertices")
    nm_vert_kwargs: dict[str, object] = (
        {"vertdispratio": 0.001} if "vertdispratio" in nm_vert_params else {}
    )

    prev_nm: tuple[int, int] | None = None
    topo: dict[str, object] = {}
    for _ in range(max_iters):
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        if ms.current_mesh().face_number() == 0:
            return empty_topo
        ms.meshing_repair_non_manifold_edges(**nm_edge_kwargs)
        if ms.current_mesh().face_number() == 0:
            return empty_topo
        ms.meshing_repair_non_manifold_vertices(**nm_vert_kwargs)
        ms.meshing_remove_unreferenced_vertices()
        if ms.current_mesh().face_number() == 0:
            return empty_topo

        topo = dict(ms.get_topological_measures())
        nm_edges = int(topo.get("non_two_manifold_edges", 0))
        nm_verts = int(topo.get("non_two_manifold_vertices", 0))
        if nm_edges == 0 and nm_verts == 0:
            break
        if (
            prev_nm is not None
            and (nm_edges + nm_verts) >= (prev_nm[0] + prev_nm[1])
            and nm_edges >= prev_nm[0]
        ):
            break
        prev_nm = (nm_edges, nm_verts)

    return topo


def _repair_component_pymeshlab_local(
    comp: trimesh.Trimesh,
    *,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, MeshHealthReport, str | None]:
    """Tier 1: VCGLib local topological repair via PyMeshLab (leaves healthy faces intact)."""
    import pymeshlab as pml

    best_mesh = comp
    best_health = audit_mesh_health(comp)
    if len(comp.vertices) == 0 or len(comp.faces) == 0:
        return best_mesh, best_health, "Component has no vertices or faces"

    last_err: str | None = None
    max_hole_edges = 60

    try:
        ms = pml.MeshSet()
        verts = np.ascontiguousarray(comp.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(comp.faces, dtype=np.int32)
        ms.add_mesh(pml.Mesh(vertex_matrix=verts, face_matrix=faces), "component")

        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        if ms.current_mesh().face_number() == 0:
            err = "Mesh became empty during initial Tier 1 deduplication"
            _log(f"WARNING: {err}.", verbose=verbose, always=True)
            return best_mesh, best_health, err

        for _pass in range(3):
            v_before = ms.current_mesh().vertex_number()
            f_before = ms.current_mesh().face_number()
            pass_err: str | None = None

            topo = _pymeshlab_clear_non_manifold(ms, max_iters=5)
            if ms.current_mesh().face_number() == 0:
                last_err = "Mesh became empty during Tier 1 non-manifold cleanup"
                _log(f"WARNING: {last_err}.", verbose=verbose, always=True)
                break

            nm_edges = int(topo.get("non_two_manifold_edges", 0))
            nm_verts = int(topo.get("non_two_manifold_vertices", 0))
            num_holes = int(topo.get("number_holes", 0))

            if nm_edges == 0 and num_holes > 0:
                close_params = ms.filter_parameter_values("meshing_close_holes")
                close_kwargs: dict[str, object] = {
                    "maxholesize": max_hole_edges,
                    "selected": False,
                }
                if "selfintersection" in close_params:
                    close_kwargs["selfintersection"] = True
                if "refinehole" in close_params:
                    close_kwargs["refinehole"] = False
                try:
                    ms.meshing_close_holes(**close_kwargs)
                except (pml.PyMeshLabException, Exception) as exc:  # noqa: BLE001
                    pass_err = f"meshing_close_holes failed: {exc}"
                    _log(
                        f"WARNING: Tier 1 pymeshlab {pass_err}",
                        verbose=verbose,
                        always=True,
                    )

                topo = _pymeshlab_clear_non_manifold(ms, max_iters=5)
                if ms.current_mesh().face_number() == 0:
                    last_err = "Mesh became empty during Tier 1 post-hole-close cleanup"
                    _log(f"WARNING: {last_err}.", verbose=verbose, always=True)
                    break
                nm_edges = int(topo.get("non_two_manifold_edges", 0))
                nm_verts = int(topo.get("non_two_manifold_vertices", 0))

            reoriented_by_pml = False
            reorient_raised = False
            if nm_edges == 0 and nm_verts == 0:
                try:
                    ms.meshing_re_orient_faces_coherently()
                    reoriented_by_pml = True
                except (pml.PyMeshLabException, Exception) as exc:  # noqa: BLE001
                    reorient_raised = True
                    pass_err = f"meshing_re_orient_faces_coherently failed: {exc}"
                    _log(
                        f"WARNING: Tier 1 pymeshlab {pass_err}; "
                        "falling back to trimesh orientation check.",
                        verbose=verbose,
                        always=True,
                    )
            else:
                pass_err = (
                    "Skipped meshing_re_orient_faces_coherently due to remaining "
                    f"non-manifold defects (non_two_manifold_edges={nm_edges}, "
                    f"non_two_manifold_vertices={nm_verts})"
                )
                _log(f"WARNING: Tier 1 {pass_err}.", verbose=verbose, always=True)

            cur = ms.current_mesh()
            cv = np.asarray(cur.vertex_matrix(), dtype=np.float64)
            cf = np.asarray(cur.face_matrix(), dtype=np.int64)
            if len(cv) == 0 or len(cf) == 0:
                last_err = "Mesh became empty during Tier 1 repair"
                _log(f"WARNING: {last_err}.", verbose=verbose, always=True)
                break

            if reoriented_by_pml:
                if _compute_signed_volume(cv, cf) < 0.0:
                    ms.meshing_invert_face_orientation(forceflip=True, onlyselected=False)
                    cur = ms.current_mesh()
                    cv = np.asarray(cur.vertex_matrix(), dtype=np.float64)
                    cf = np.asarray(cur.face_matrix(), dtype=np.int64)
                cand = trimesh.Trimesh(vertices=cv.copy(), faces=cf.copy(), process=False)
            else:
                cand = _fix_component_orientation(
                    trimesh.Trimesh(vertices=cv.copy(), faces=cf.copy(), process=False)
                )

            cand_health = audit_mesh_health(cand)
            best_mesh = cand
            best_health = cand_health
            last_err = pass_err

            if cand_health.is_clean and pass_err is None:
                return best_mesh, best_health, None
            if reorient_raised:
                break
            if (
                pass_err is not None
                and (
                    ms.current_mesh().vertex_number(),
                    ms.current_mesh().face_number(),
                )
                == (v_before, f_before)
            ):
                break
    except Exception as exc:  # noqa: BLE001
        err = f"PyMeshLab Tier 1 error: {exc}"
        _log(f"WARNING: Tier 1 pymeshlab repair error: {exc}", verbose=verbose, always=True)
        return best_mesh, best_health, err

    if last_err is None and not best_health.is_clean:
        last_err = f"Remaining defects after Tier 1: {best_health.defect_summary()}"

    return best_mesh, best_health, last_err


def _run_alpha_wrap_on_component(
    comp: trimesh.Trimesh,
    *,
    is_primary: bool,
    original_min_z: float,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, MeshHealthReport]:
    """Tier 2: CGAL 3D Alpha Wrap via PyMeshLab with flat-base restoration for primary body."""
    import pymeshlab as pml

    if len(comp.vertices) == 0 or len(comp.faces) == 0:
        raise GeometryError("Cannot run alpha wrap on empty component.")

    diag = float(np.linalg.norm(comp.extents))
    if diag <= 1e-6:
        raise GeometryError("Cannot run alpha wrap on zero-extent component.")

    attempts = [
        (min(max(0.005 * diag, 0.4), 1.2), 18.0),
        (min(max(0.009 * diag, 0.6), 2.5), 15.0),
    ]

    last_err = "Alpha wrap failed on all parameter passes"
    for alpha_mm, offset_div in attempts:
        offset_mm = alpha_mm / offset_div
        alpha_pct = 100.0 * alpha_mm / diag
        offset_pct = 100.0 * offset_mm / diag

        try:
            ms = pml.MeshSet()
            ms.add_mesh(
                pml.Mesh(
                    vertex_matrix=np.ascontiguousarray(comp.vertices, dtype=np.float64),
                    face_matrix=np.ascontiguousarray(comp.faces, dtype=np.int32),
                ),
                "component",
            )
            # Pre-cap large open boundary loops before alpha wrapping so the wrap seals
            # the true solid volume rather than shrink-wrapping a paper-thin open shell.
            # Any self-intersections introduced by coarse caps are cleaned by alpha wrap.
            try:
                ms.meshing_close_holes(
                    maxholesize=2000,
                    selected=False,
                    selfintersection=False,
                    refinehole=False,
                )
            except Exception as exc:  # noqa: BLE001
                _log(
                    f"Note: pre-wrap hole cap skipped: {exc}",
                    verbose=verbose,
                    always=False,
                )

            params = ms.filter_parameter_values("generate_alpha_wrap")
            if "alpha_fraction" in params and "offset_fraction" in params:
                ms.generate_alpha_wrap(
                    alpha_fraction=alpha_mm / diag,
                    offset_fraction=offset_mm / diag,
                )
            else:
                ms.generate_alpha_wrap(
                    alpha=pml.PercentageValue(alpha_pct),
                    offset=pml.PercentageValue(offset_pct),
                )

            cur = ms.current_mesh()
            wv = np.asarray(cur.vertex_matrix(), dtype=np.float64)
            wf = np.asarray(cur.face_matrix(), dtype=np.int64)
            if len(wv) == 0 or len(wf) == 0:
                last_err = "Alpha wrap produced an empty mesh"
                _log(
                    f"Note: Tier 2 alpha wrap attempt failed (alpha={alpha_mm:.3f}mm): {last_err}",
                    verbose=verbose,
                    always=False,
                )
                continue

            wrapped = _fix_component_orientation(
                trimesh.Trimesh(vertices=wv.copy(), faces=wf.copy(), process=False)
            )

            # Keep only the single largest outer shell if wrap emitted fragments
            w_parts = list(wrapped.split(only_watertight=False, repair=False))
            if len(w_parts) > 1:
                wrapped = max(
                    w_parts,
                    key=lambda p: abs(
                        _compute_signed_volume(np.asarray(p.vertices), np.asarray(p.faces))
                    ),
                )

            if is_primary:
                solid = trimesh_to_manifold(wrapped, label="alpha_wrap_primary")
                if solid.volume() <= 0.0:
                    last_err = "Wrapped primary body has non-positive volume"
                    _log(
                        f"Note: Tier 2 alpha wrap attempt failed (alpha={alpha_mm:.3f}mm): {last_err}",
                        verbose=verbose,
                        always=False,
                    )
                    continue
                trim_pad = max(0.01, 1.0 * offset_mm)
                trimmed = solid.trim_by_plane([0.0, 0.0, 1.0], original_min_z + trim_pad)
                trimmed = trimmed.translate([0.0, 0.0, -trim_pad])
                wrapped = manifold_to_trimesh(trimmed, label="alpha_wrap_trimmed")

            health = audit_mesh_health(wrapped)
            if health.is_clean:
                return wrapped, health
            last_err = f"Alpha wrap output still not clean: {health.defect_summary()}"
            _log(
                f"Note: Tier 2 alpha wrap attempt failed (alpha={alpha_mm:.3f}mm): {last_err}",
                verbose=verbose,
                always=False,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = f"generate_alpha_wrap(alpha={alpha_mm:.3f}mm) failed: {exc}"
            _log(
                f"Note: Tier 2 alpha wrap attempt failed: {last_err}",
                verbose=verbose,
                always=False,
            )
            continue

    raise GeometryError(
        f"Tier 2 CGAL Alpha Wrap failed after {len(attempts)} attempt(s): {last_err}"
    )


def load_repair_and_triage_stl(
    input_path: Path,
    *,
    repair_mode: RepairMode = "auto",
    save_repaired: Path | None = None,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh], float, int, dict[str, object], dict[str, object]]:
    """Load an STL, run exact health audit, apply escalating repair if needed, and triage.

    Returns ``(primary_body_at_z0, preserved_parts, z_offset, component_count,
    input_health_dict, repair_dict)``.
    """
    if not input_path.exists():
        raise InputValidationError(f"Input file not found: {input_path}")
    if not input_path.is_file():
        raise InputValidationError(f"Input path is not a file: {input_path}")

    try:
        loaded = trimesh.load_mesh(str(input_path), file_type="stl", process=False)
    except Exception as exc:
        raise InputValidationError(f"Failed to load STL '{input_path}': {exc}") from exc

    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise InputValidationError(f"No triangle geometry found in '{input_path}'.")
        loaded = trimesh.util.concatenate(geoms)

    if not isinstance(loaded, trimesh.Trimesh):
        raise InputValidationError(f"Unsupported mesh object loaded from '{input_path}'.")

    raw_mesh = _clean_trimesh_copy(loaded, merge_verts=True)
    if len(raw_mesh.vertices) == 0 or len(raw_mesh.faces) == 0:
        raise InputValidationError("Input STL contains no vertices or faces.")

    # Stage 1a: Exact topological & solver health audit
    input_health = audit_mesh_health(raw_mesh)
    input_health_dict = input_health.to_dict()

    # Zero-touch fast path for completely clean inputs
    if input_health.is_clean:
        global_min_z = float(raw_mesh.bounds[0, 2])
        if abs(global_min_z) > 0.05:
            _log(
                f"WARNING: Input min_z is {global_min_z:.4f} mm (expected ~0.0 mm). "
                "Normalizing internally to Z=0 and restoring original coordinates on export.",
                always=True,
            )
        elif abs(global_min_z) > 1e-3:
            _log(
                f"Note: Input min_z is {global_min_z:.6f} mm; normalizing internally to Z=0.",
                verbose=verbose,
                always=False,
            )

        parts_raw = list(raw_mesh.split(only_watertight=False, repair=False))
        parts = [_clean_trimesh_copy(p, merge_verts=False) for p in parts_raw]
        parts = _merge_intersecting_solids(parts, verbose=verbose)
        primary_orig, preserved_parts = _select_primary_and_preserved(parts, global_min_z, z_tol=0.05)
        primary_body = primary_orig.copy()
        primary_body.apply_translation([0.0, 0.0, -global_min_z])

        repair_dict: dict[str, object] = {
            "mode": repair_mode,
            "tier_used": "none",
            "repaired": False,
            "elapsed_s": 0.0,
            "p95_surface_deviation_mm": 0.0,
            "coverage_pct": 100.0,
            "repaired_health": input_health_dict,
            "saved_repaired_path": None,
        }
        _log(
            f"Stage 1: Clean input ({input_health.vertex_count} verts, "
            f"{input_health.face_count} faces, {len(parts)} component(s)); repair skipped.",
            verbose=verbose,
            always=False,
        )
        return primary_body, preserved_parts, global_min_z, len(parts), input_health_dict, repair_dict

    # Input has defects
    if repair_mode == "off":
        raise InputValidationError(
            "Input STL failed topological validation with --repair-mode off: "
            f"{input_health.defect_summary()}"
        )

    _log(
        f"Stage 1a: Defects detected in input STL ({input_health.defect_summary()}). "
        f"Starting repair cascade (mode={repair_mode}).",
        always=True,
    )

    t_rep = time.perf_counter()
    finite_verts = raw_mesh.vertices[np.all(np.isfinite(raw_mesh.vertices), axis=1)]
    if len(finite_verts) == 0:
        raise InputValidationError("Input STL contains no finite vertices.")
    original_bounds = np.vstack([finite_verts.min(axis=0), finite_verts.max(axis=0)])
    original_extents = original_bounds[1] - original_bounds[0]
    original_min_z = float(original_bounds[0, 2])
    orig_samples = sample_surface_points(raw_mesh, n_samples=3000, seed=42)

    tier_used: RepairTier = "tier0_sanitize"
    primary_orig: trimesh.Trimesh
    preserved_parts: list[trimesh.Trimesh]
    repaired_assembled: trimesh.Trimesh
    repaired_health: MeshHealthReport
    fidelity: FidelityResult

    # Tier 0: Zero-loss sanitization & progressive micro-weld
    primary_orig, preserved_parts, repaired_assembled, repaired_health, fidelity = (
        _run_tier0_sanitize(raw_mesh, original_extents, orig_samples, original_min_z)
    )

    # Tier 1: Local PyMeshLab topological repair (per dirty component)
    if not fidelity.passed:
        tier_used = "tier1_local_pymeshlab"
        t0_parts = _split_components_topological(repaired_assembled)
        ref_vol = max(
            (abs(_compute_signed_volume(np.asarray(p.vertices), np.asarray(p.faces))) for p in t0_parts),
            default=0.0,
        )
        t0_parts = _filter_microscopic_dust(t0_parts, ref_vol)
        t1_parts_by_idx: list[list[trimesh.Trimesh]] = []
        t1_failed_indices: list[int] = []
        t1_failure_reasons: list[str] = []

        for idx, part in enumerate(t0_parts):
            p_health = audit_mesh_health(part)
            if p_health.is_clean:
                t1_parts_by_idx.append([part])
                continue
            t1_err: str | None = None
            try:
                fixed_part, fixed_health, t1_err = _repair_component_pymeshlab_local(
                    part, verbose=verbose
                )
            except Exception as exc:  # noqa: BLE001
                t1_err = f"PyMeshLab Tier 1 error: {exc}"
                _log(
                    f"WARNING: Tier 1 repair failed on component {idx}: {exc}",
                    verbose=verbose,
                    always=True,
                )
                fixed_part = part
                fixed_health = p_health

            if fixed_health.is_clean and t1_err is None:
                # Re-split cleanly into individual closed shells (e.g. if splitting a pinch
                # vertex separated two touching solids into distinct watertight bodies).
                sub_parts = list(fixed_part.split(only_watertight=False, repair=False))
                t1_parts_by_idx.append(sub_parts if sub_parts else [fixed_part])
            else:
                t1_parts_by_idx.append([fixed_part])
                t1_failed_indices.append(idx)
                t1_failure_reasons.append(
                    f"component {idx}: {t1_err or fixed_health.defect_summary()}"
                )

        t1_parts = [p for group in t1_parts_by_idx for p in group]

        t1_parts = _filter_microscopic_dust(t1_parts, ref_vol)
        t1_stripped = _strip_enclosed_interior_shells(t1_parts)
        t1_stripped = _merge_intersecting_solids(t1_stripped, verbose=verbose)
        t1_assembled = _assemble_components(t1_stripped)
        t1_health = audit_mesh_health(t1_assembled)
        try:
            t1_primary, t1_preserved = _select_primary_and_preserved(
                t1_stripped, original_min_z, z_tol=0.5
            )
            t1_fidelity = check_repair_fidelity(
                t1_assembled, t1_primary, t1_health, original_extents, orig_samples
            )
        except InputValidationError as exc:
            t1_primary = t1_assembled
            t1_preserved = []
            t1_fidelity = FidelityResult(False, str(exc), [0.0, 0.0, 0.0], float("inf"), 0.0, 0.0)

        primary_orig = t1_primary
        preserved_parts = t1_preserved
        repaired_assembled = t1_assembled
        repaired_health = t1_health
        fidelity = t1_fidelity
        t1_passed = fidelity.passed and not t1_failed_indices

        if not t1_passed and repair_mode == "local":
            reasons_detail = (
                f" Tier 1 failure(s): [{'; '.join(t1_failure_reasons)}]."
                if t1_failure_reasons
                else ""
            )
            raise InputValidationError(
                "Local repair (--repair-mode local) could not make input STL manifold/valid. "
                f"Before: [{input_health.defect_summary()}]. "
                f"After Tier 1: [{repaired_health.defect_summary()}]; "
                f"fidelity={fidelity.reason}.{reasons_detail} Re-run with --repair-mode auto to allow "
                "Tier 2 CGAL Alpha Wrapping."
            )

        # Tier 2: CGAL 3D Alpha Wrap only on components that failed Tier 1
        if not t1_passed and repair_mode == "auto":
            tier_used = "tier2_alpha_wrap"
            # Determine which Tier 0 component rests on the bottom plane (primary)
            bottom_ref = min(
                (float(p.bounds[0, 2]) for p in t0_parts if len(p.faces) > 0),
                default=original_min_z,
            )
            primary_t0_idx = max(
                (
                    i
                    for i, p in enumerate(t0_parts)
                    if len(p.faces) > 0 and float(p.bounds[0, 2]) <= bottom_ref + 0.5
                ),
                key=lambda i: float(np.prod(np.maximum(t0_parts[i].extents, 1e-6))),
                default=0,
            )

            wrap_indices = set(t1_failed_indices)
            if not wrap_indices:
                wrap_indices.add(primary_t0_idx)

            reason_summary = (
                "; ".join(t1_failure_reasons) if t1_failure_reasons else fidelity.reason
            )
            _log(
                f"WARNING: Tier 1 local repair failed for {len(wrap_indices)} component(s) "
                f"({reason_summary}); escalating to Tier 2 CGAL Alpha Wrap.",
                verbose=verbose,
                always=True,
            )

            t2_parts: list[trimesh.Trimesh] = []
            for idx in range(len(t0_parts)):
                if idx not in wrap_indices:
                    t2_parts.extend(t1_parts_by_idx[idx])
                    continue
                is_prim = idx == primary_t0_idx
                try:
                    wrapped_part, _ = _run_alpha_wrap_on_component(
                        t0_parts[idx],
                        is_primary=is_prim,
                        original_min_z=original_min_z,
                        verbose=verbose,
                    )
                except (GeometryError, InputValidationError):
                    raise
                except Exception as exc:
                    raise GeometryError(
                        f"Tier 2 CGAL Alpha Wrap failed on component {idx}: {exc}"
                    ) from exc
                t2_parts.append(wrapped_part)

            t2_stripped = _strip_enclosed_interior_shells(t2_parts)
            t2_stripped = _merge_intersecting_solids(t2_stripped, verbose=verbose)
            t2_assembled = _assemble_components(t2_stripped)
            t2_health = audit_mesh_health(t2_assembled)
            t2_primary, t2_preserved = _select_primary_and_preserved(
                t2_stripped, original_min_z, z_tol=0.5
            )
            t2_fidelity = check_repair_fidelity(
                t2_assembled, t2_primary, t2_health, original_extents, orig_samples
            )
            if not t2_fidelity.passed:
                raise GeometryError(
                    "Repaired mesh failed post-repair fidelity/integrity guards after Tier 2 "
                    f"Alpha Wrap: {t2_fidelity.reason}. "
                    f"Defects: {t2_health.defect_summary()}"
                )

            primary_orig = t2_primary
            preserved_parts = t2_preserved
            repaired_assembled = t2_assembled
            repaired_health = t2_health
            fidelity = t2_fidelity

    repair_elapsed = round(time.perf_counter() - t_rep, 4)

    saved_repaired_str: str | None = None
    if save_repaired is not None:
        write_stl_atomic(repaired_assembled, save_repaired)
        saved_repaired_str = str(save_repaired)

    global_min_z = float(repaired_assembled.bounds[0, 2])
    if abs(global_min_z) > 0.05:
        _log(
            f"WARNING: Repaired min_z is {global_min_z:.4f} mm (expected ~0.0 mm). "
            "Normalizing internally to Z=0 and restoring original coordinates on export.",
            always=True,
        )

    primary_body = primary_orig.copy()
    primary_body.apply_translation([0.0, 0.0, -global_min_z])
    total_components = 1 + len(preserved_parts)

    _log(
        f"Stage 1b: Repaired via {tier_used} in {repair_elapsed:.2f}s "
        f"(p95_dev={fidelity.p95_surface_deviation_mm:.3f} mm, "
        f"coverage={fidelity.coverage_pct:.2f}%, "
        f"components={total_components}, preserved={len(preserved_parts)}).",
        always=True,
    )

    repair_dict = {
        "mode": repair_mode,
        "tier_used": tier_used,
        "repaired": True,
        "elapsed_s": repair_elapsed,
        "p95_surface_deviation_mm": round(fidelity.p95_surface_deviation_mm, 4),
        "coverage_pct": round(fidelity.coverage_pct, 2),
        "repaired_health": repaired_health.to_dict(),
        "saved_repaired_path": saved_repaired_str,
    }
    return primary_body, preserved_parts, global_min_z, total_components, input_health_dict, repair_dict


# ---------------------------------------------------------------------------
# Stage 2: Leak-Proof Adaptive Z-Slice Voxelization
# ---------------------------------------------------------------------------


def _rasterize_polygons_scanline(
    polys: Sequence[np.ndarray],
    origin_xy: np.ndarray,
    dx: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Rasterize nested 2D cross-section polygons via exact half-open scanline parity."""
    edge_x0_list: list[np.ndarray] = []
    edge_y0_list: list[np.ndarray] = []
    edge_x1_list: list[np.ndarray] = []
    edge_y1_list: list[np.ndarray] = []

    for poly_raw in polys:
        poly = np.asarray(poly_raw, dtype=np.float64)
        if poly.ndim != 2 or len(poly) < 3:
            continue
        p0 = poly
        p1 = np.roll(poly, -1, axis=0)
        dy = p1[:, 1] - p0[:, 1]
        keep = dy != 0.0
        if not np.any(keep):
            continue
        edge_x0_list.append(p0[keep, 0])
        edge_y0_list.append(p0[keep, 1])
        edge_x1_list.append(p1[keep, 0])
        edge_y1_list.append(p1[keep, 1])

    mask = np.zeros((nx, ny), dtype=bool)
    if not edge_x0_list:
        return mask

    x0 = np.concatenate(edge_x0_list)
    y0 = np.concatenate(edge_y0_list)
    x1 = np.concatenate(edge_x1_list)
    y1 = np.concatenate(edge_y1_list)

    # Orient each edge from lower y to higher y for half-open rule y_lo <= y_j < y_hi
    swap = y0 > y1
    y_lo = np.where(swap, y1, y0)
    y_hi = np.where(swap, y0, y1)
    x_lo = np.where(swap, x1, x0)
    x_hi = np.where(swap, x0, x1)

    j_start = np.clip(np.ceil((y_lo - origin_xy[1]) / dx).astype(np.int64), 0, ny)
    j_end = np.clip(np.ceil((y_hi - origin_xy[1]) / dx).astype(np.int64), 0, ny)
    counts = np.maximum(0, j_end - j_start)
    total = int(counts.sum())
    if total == 0:
        return mask

    edge_idx = np.repeat(np.arange(len(y_lo), dtype=np.int64), counts)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    j_idx = np.repeat(j_start, counts) + offsets
    y_val = origin_xy[1] + j_idx * dx

    t = (y_val - y_lo[edge_idx]) / (y_hi[edge_idx] - y_lo[edge_idx])
    x_cross = x_lo[edge_idx] + t * (x_hi[edge_idx] - x_lo[edge_idx])

    # Toggle parity starting at first voxel center with x_i >= x_cross
    i_idx = np.ceil((x_cross - origin_xy[0]) / dx).astype(np.int64)
    valid = i_idx < nx
    i_idx = np.maximum(i_idx[valid], 0)
    j_idx = j_idx[valid]

    parity = np.zeros((nx, ny), dtype=np.uint8)
    np.add.at(parity, (i_idx, j_idx), 1)
    return (np.cumsum(parity, axis=0) & 1).astype(bool)


def voxelize_solid_z_slices(
    outer_m: m3d.Manifold,
    bounds: np.ndarray,
    shell_thickness: float,
    target_volume: float,
    surface_area: float,
    *,
    voxel_size: float | None = None,
    max_voxels: int = 40_000_000,
    pad: int = 3,
    verbose: bool = False,
    progress: ProgressReporter | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Voxelize a watertight Manifold using exact Z-slice polygon scanline fill."""
    dx = voxel_size if voxel_size is not None else max(0.2, shell_thickness / 5.0)
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    ext = np.maximum(bmax - bmin, dx)

    def _grid_shape(pitch: float) -> tuple[int, int, int]:
        return (
            math.ceil(ext[0] / pitch) + 2 * pad,
            math.ceil(ext[1] / pitch) + 2 * pad,
            math.ceil(ext[2] / pitch) + 2 * pad,
        )

    min_dim = 1 + 2 * pad
    nx, ny, nz = _grid_shape(dx)
    if nx * ny * nz > max_voxels:
        scale = (nx * ny * nz / max_voxels) ** (1.0 / 3.0)
        new_dx = dx * scale
        nx, ny, nz = _grid_shape(new_dx)
        for _ in range(200):
            if nx * ny * nz <= max_voxels:
                break
            if nx <= min_dim and ny <= min_dim and nz <= min_dim:
                break
            new_dx *= 1.03
            nx, ny, nz = _grid_shape(new_dx)
        _log(
            f"WARNING: Requested voxel pitch {dx:.4f} mm exceeds max_voxels={max_voxels:,}. "
            f"Auto-scaling voxel pitch to {new_dx:.4f} mm ({nx}x{ny}x{nz} = {nx*ny*nz:,} voxels).",
            always=True,
        )
        dx = new_dx

    # Voxel center convention: index pad sits at bmin + 0.5*dx; index pad-1 sits at bmin - 0.5*dx
    origin = bmin + 0.5 * dx - pad * dx
    origin_xy = origin[:2]

    solid_mask = np.zeros((nx, ny, nz), dtype=bool)
    valid_ks = [
        k
        for k in range(pad, nz - pad + 1)
        if bmin[2] <= float(origin[2] + k * dx) <= bmax[2]
    ]
    if progress is not None:
        progress.stage_start(2, "Voxelizing slices", total=len(valid_ks))

    for idx_k, k in enumerate(valid_ks):
        z_k = float(origin[2] + k * dx)
        polys = outer_m.slice(z_k).to_polygons()
        if polys:
            solid_mask[:, :, k] = _rasterize_polygons_scanline(polys, origin_xy, dx, nx, ny)
        if progress is not None:
            progress.update(idx_k + 1)

    if progress is not None:
        progress.stage_done(f"{nx}x{ny}x{nz}")

    voxel_vol = float(solid_mask.sum()) * (dx ** 3)
    if target_volume <= 0.0:
        raise GeometryError("Primary body volume must be positive.")
    rel_err = abs(voxel_vol - target_volume) / target_volume
    tol = max(0.08, min(0.20, 0.75 * dx * surface_area / target_volume))
    if rel_err > tol:
        raise GeometryError(
            f"Voxelization volume sanity check failed: voxel={voxel_vol:.2f} mm^3 vs "
            f"mesh={target_volume:.2f} mm^3 (rel error {rel_err * 100:.1f}% > {tol * 100:.1f}% "
            f"at dx={dx:.4f} mm)."
        )

    _log(
        f"Stage 2: Voxelized {nx}x{ny}x{nz} ({nx*ny*nz:,} voxels, dx={dx:.4f} mm), "
        f"voxel vol={voxel_vol / 1000.0:.3f} cm^3 vs mesh={target_volume / 1000.0:.3f} cm^3 "
        f"(err={rel_err * 100:.2f}%).",
        verbose=verbose,
        always=False,
    )
    return solid_mask, origin, dx, pad


# ---------------------------------------------------------------------------
# Stage 3: Distance Field, Crevice Prevention & Single-Cavity Guarantee
# ---------------------------------------------------------------------------


def _largest_6_connected(mask: np.ndarray, struct6: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep only the largest 6-connected component of a boolean 3D array."""
    labeled, num_features = ndi.label(mask, structure=struct6)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool), 0
    if num_features == 1:
        return mask.copy(), 1
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_id = int(np.argmax(counts))
    return (labeled == largest_id), int(num_features)


def _compute_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int, int, int] | None:
    """Return tight (x0, x1, y0, y1, z0, z1) exclusive bbox of True voxels, or None."""
    x_any = np.any(mask, axis=(1, 2))
    if not np.any(x_any):
        return None
    xs = np.flatnonzero(x_any)
    ys = np.flatnonzero(np.any(mask[xs[0] : xs[-1] + 1], axis=(0, 2)))
    zs = np.flatnonzero(np.any(mask[xs[0] : xs[-1] + 1, ys[0] : ys[-1] + 1], axis=(0, 1)))
    return (
        int(xs[0]),
        int(xs[-1]) + 1,
        int(ys[0]),
        int(ys[-1]) + 1,
        int(zs[0]),
        int(zs[-1]) + 1,
    )


def _compute_cropped_cavity_edt(
    cavity_mask: np.ndarray,
    dx: float,
) -> tuple[np.ndarray, tuple[int, int, int], float]:
    """Compute exact EDT of cavity_mask on its tight 1-voxel-padded bounding box."""
    bbox = _compute_mask_bbox(cavity_mask)
    if bbox is None:
        return np.empty((0, 0, 0), dtype=np.float32), (0, 0, 0), 0.0
    x0, x1, y0, y1, z0, z1 = bbox
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    padded = np.zeros((sx + 2, sy + 2, sz + 2), dtype=bool)
    padded[1:-1, 1:-1, 1:-1] = cavity_mask[x0:x1, y0:y1, z0:z1]
    edt_pad = ndi.distance_transform_edt(padded, sampling=(dx, dx, dx))
    edt_crop = edt_pad[1:-1, 1:-1, 1:-1].astype(np.float32, copy=False)
    del padded, edt_pad
    max_r = float(edt_crop.max()) if edt_crop.size > 0 else 0.0
    return edt_crop, (x0, y0, z0), max_r


def _extract_cavity_boundary_points(
    cav_edt_crop: np.ndarray,
    crop_offset: tuple[int, int, int],
    origin: np.ndarray,
    dx: float,
) -> np.ndarray:
    """Return world coordinates of all 6-connected boundary voxels of cavity_mask."""
    if cav_edt_crop.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    bx, by, bz = np.nonzero((cav_edt_crop > 0.0) & (cav_edt_crop <= 1.01 * dx))
    if len(bx) == 0:
        return np.empty((0, 3), dtype=np.float64)
    x0, y0, z0 = crop_offset
    ijk = np.column_stack([bx + x0, by + y0, bz + z0]).astype(np.float64)
    return origin[None, :] + ijk * dx


def compute_cavity_mask(
    solid_mask: np.ndarray,
    dx: float,
    shell_thickness: float,
    closing_radius: float,
    *,
    allow_empty: bool = False,
    verbose: bool = False,
    progress: ProgressReporter | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Compute exact 3D EDT distance field and finalized single-cavity boolean mask."""
    if progress is not None:
        progress.stage_start(3, "EDT & cavity pruning", total=4)
        progress.update(0, status="solid EDT", force=True)

    dist_mm = ndi.distance_transform_edt(solid_mask, sampling=(dx, dx, dx)).astype(np.float32)
    max_dist = float(dist_mm.max())
    effective_thickness = shell_thickness + 0.5 * dx
    raw_cavity = dist_mm > effective_thickness

    if progress is not None:
        progress.update(1, status="crevice opening", force=True)

    if not np.any(raw_cavity):
        if progress is not None:
            progress.stage_done("empty cavity")
        if allow_empty:
            empty_stats: dict[str, object] = {
                "max_interior_distance_mm": round(max_dist, 4),
                "effective_thickness_mm": round(effective_thickness, 4),
                "raw_cavity_components": 0,
                "raw_cavity_voxels": 0,
                "final_cavity_voxels": 0,
                "closing_radius_mm": round(closing_radius, 4),
                "closing_applied": False,
                "closing_fallback_to_raw": False,
                "pruned_voxels": 0,
            }
            return np.zeros_like(solid_mask, dtype=bool), dist_mm, empty_stats
        raise GeometryError(
            f"Empty cavity: --shell-thickness ({shell_thickness:.3f} mm, effective "
            f"{effective_thickness:.3f} mm with dx={dx:.4f} mm) is too thick for the model "
            f"(maximum interior wall distance is {max_dist:.3f} mm)."
        )

    struct6 = ndi.generate_binary_structure(3, 1)
    _, raw_components = ndi.label(raw_cavity, structure=struct6)
    raw_voxels = int(raw_cavity.sum())
    closing_applied = False
    closing_fallback = False

    if closing_radius > 0.0:
        bbox = _compute_mask_bbox(raw_cavity)
        assert bbox is not None
        x0, x1, y0, y1, z0, z1 = bbox
        raw_crop = raw_cavity[x0:x1, y0:y1, z0:z1]
        padded_raw = np.zeros((x1 - x0 + 2, y1 - y0 + 2, z1 - z0 + 2), dtype=bool)
        padded_raw[1:-1, 1:-1, 1:-1] = raw_crop
        cav_dist_pad = ndi.distance_transform_edt(padded_raw, sampling=(dx, dx, dx))
        cav_dist = cav_dist_pad[1:-1, 1:-1, 1:-1].astype(np.float32, copy=False)
        del padded_raw, cav_dist_pad
        max_cav_r = float(cav_dist.max())
        core_crop = cav_dist >= closing_radius
        del cav_dist

        if not np.any(core_crop):
            closing_fallback = True
            _log(
                f"WARNING: --closing-radius ({closing_radius:.3f} mm) exceeds maximum cavity "
                f"inscribed radius ({max_cav_r:.3f} mm). Falling back to raw cavity pruning "
                "(pass --closing-radius 0 to disable crevice closing).",
                always=True,
            )
            cavity_mask, _ = _largest_6_connected(raw_cavity, struct6)
        else:
            largest_core_crop, core_components = _largest_6_connected(core_crop, struct6)
            del core_crop
            # Pad by enough voxels to cover closing_radius identically outside the crop
            dist_to_core_crop = ndi.distance_transform_edt(
                ~largest_core_crop, sampling=(dx, dx, dx)
            ).astype(np.float32)
            del largest_core_crop
            dilated_crop = (dist_to_core_crop <= closing_radius) & raw_crop
            del dist_to_core_crop
            cavity_crop, post_components = _largest_6_connected(dilated_crop, struct6)
            del dilated_crop
            cavity_mask = np.zeros_like(raw_cavity, dtype=bool)
            cavity_mask[x0:x1, y0:y1, z0:z1] = cavity_crop
            del cavity_crop
            closing_applied = True
            _log(
                f"Stage 3: EDT crevice opening (r={closing_radius:.3f} mm): "
                f"core_components={core_components}, post_components={post_components}.",
                verbose=verbose,
                always=False,
            )
    else:
        cavity_mask, _ = _largest_6_connected(raw_cavity, struct6)

    del raw_cavity

    if progress is not None:
        progress.update(2, status="hole fill", force=True)

    if not np.any(cavity_mask):
        if progress is not None:
            progress.stage_done("empty after prune")
        if allow_empty:
            empty_stats = {
                "max_interior_distance_mm": round(max_dist, 4),
                "effective_thickness_mm": round(effective_thickness, 4),
                "raw_cavity_components": int(raw_components),
                "raw_cavity_voxels": raw_voxels,
                "final_cavity_voxels": 0,
                "closing_radius_mm": round(closing_radius, 4),
                "closing_applied": closing_applied,
                "closing_fallback_to_raw": closing_fallback,
                "pruned_voxels": raw_voxels,
            }
            return np.zeros_like(solid_mask, dtype=bool), dist_mm, empty_stats
        raise GeometryError(
            "Single-cavity pruning produced an empty cavity. "
            "Try a smaller --shell-thickness or --closing-radius 0."
        )

    # Fill enclosed solid islands inside cavity so no floating unsupported solid can hang inside
    cavity_mask = ndi.binary_fill_holes(cavity_mask, structure=struct6)
    final_voxels = int(cavity_mask.sum())

    if progress is not None:
        progress.update(3, status="necessity check", force=True)

    stats: dict[str, object] = {
        "max_interior_distance_mm": round(max_dist, 4),
        "effective_thickness_mm": round(effective_thickness, 4),
        "raw_cavity_components": int(raw_components),
        "raw_cavity_voxels": raw_voxels,
        "final_cavity_voxels": final_voxels,
        "closing_radius_mm": round(closing_radius, 4),
        "closing_applied": closing_applied,
        "closing_fallback_to_raw": closing_fallback,
        "pruned_voxels": raw_voxels - final_voxels,
    }
    _log(
        f"Stage 3: raw_components={raw_components}, raw_voxels={raw_voxels:,}, "
        f"final_voxels={final_voxels:,} (single 6-connected cavity).",
        verbose=verbose,
        always=False,
    )
    if progress is not None:
        progress.stage_done(f"{final_voxels:,} cav vox")
    return cavity_mask, dist_mm, stats


def assess_hollowing_necessity(
    primary_body: trimesh.Trimesh,
    solid_mask: np.ndarray,
    dist_mm: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    z_offset: float,
    config: PipelineConfig,
) -> HollowCheckReport:
    """Evaluate whether a model warrants hollowing from exact voxel/EDT metrics."""
    solid_volume_ml = float(primary_body.volume) / 1000.0
    ext = np.asarray(primary_body.extents, dtype=np.float64)
    bbox_extents = (float(ext[0]), float(ext[1]), float(ext[2]))
    max_solid_diameter_mm = 2.0 * float(dist_mm.max()) if dist_mm.size > 0 else 0.0

    slice_vox = solid_mask.sum(axis=(0, 1))
    if slice_vox.size > 0:
        peak_k = int(np.argmax(slice_vox))
        max_slice_area_cm2 = float(slice_vox[peak_k]) * (dx * dx) / 100.0
        max_slice_area_z_mm = float(origin[2] + peak_k * dx + z_offset)
    else:
        max_slice_area_cm2 = 0.0
        max_slice_area_z_mm = z_offset

    if np.any(cavity_mask):
        cav_vox = int(cavity_mask.sum())
        cavity_volume_ml = float(cav_vox) * (dx ** 3) / 1000.0
        max_cavity_slice_area_cm2 = float(cavity_mask.sum(axis=(0, 1)).max()) * (dx * dx) / 100.0
    else:
        cavity_volume_ml = 0.0
        max_cavity_slice_area_cm2 = 0.0

    savings_pct = (100.0 * cavity_volume_ml / solid_volume_ml) if solid_volume_ml > 0.0 else 0.0

    thresholds = {
        "min_viable_cavity_ml": float(config.min_viable_cavity_ml),
        "min_savings_ml": float(config.min_savings_ml),
        "min_savings_pct": float(config.min_savings_pct),
        "min_solid_diameter_mm": float(config.min_solid_diameter_mm),
        "min_peel_area_cm2": float(config.min_peel_area_cm2),
    }

    triggers: list[str] = []
    reasons: list[str] = []

    if cavity_volume_ml < config.min_viable_cavity_ml:
        reasons.append(
            f"Removable cavity volume ({cavity_volume_ml:.2f} mL) is below minimum viable "
            f"threshold ({config.min_viable_cavity_ml:.1f} mL); printing solid avoids fragile "
            "walls and hard-to-flush cavities."
        )
        return HollowCheckReport(
            needs_hollowing=False,
            solid_volume_ml=solid_volume_ml,
            bbox_extents_mm=bbox_extents,
            cavity_volume_ml=cavity_volume_ml,
            savings_pct=savings_pct,
            max_solid_diameter_mm=max_solid_diameter_mm,
            max_slice_area_cm2=max_slice_area_cm2,
            max_slice_area_z_mm=max_slice_area_z_mm,
            max_cavity_slice_area_cm2=max_cavity_slice_area_cm2,
            triggers_fired=[],
            reasons=reasons,
            thresholds=thresholds,
        )

    if cavity_volume_ml >= config.min_savings_ml and savings_pct >= config.min_savings_pct:
        triggers.append("resin_savings")
        reasons.append(
            f"Removable cavity saves {cavity_volume_ml:.1f} mL ({savings_pct:.1f}%), meeting "
            f">= {config.min_savings_ml:.1f} mL and >= {config.min_savings_pct:.1f}%."
        )

    if max_solid_diameter_mm >= config.min_solid_diameter_mm:
        triggers.append("thick_solid_core")
        reasons.append(
            f"Max inscribed solid diameter ({max_solid_diameter_mm:.1f} mm) meets "
            f">= {config.min_solid_diameter_mm:.1f} mm."
        )

    if max_slice_area_cm2 >= config.min_peel_area_cm2 and max_cavity_slice_area_cm2 >= 4.0:
        triggers.append("peel_force_area")
        reasons.append(
            f"Peak XY slice area ({max_slice_area_cm2:.1f} cm^2 at Z={max_slice_area_z_mm:.1f} mm, "
            f"cavity {max_cavity_slice_area_cm2:.1f} cm^2) meets >= {config.min_peel_area_cm2:.1f} cm^2."
        )

    needs_hollowing = len(triggers) > 0
    if not needs_hollowing:
        reasons.append(
            f"No hollowing trigger met (cavity {cavity_volume_ml:.2f} mL / {savings_pct:.1f}%, "
            f"max thickness {max_solid_diameter_mm:.1f} mm, peak slice {max_slice_area_cm2:.1f} cm^2)."
        )

    return HollowCheckReport(
        needs_hollowing=needs_hollowing,
        solid_volume_ml=solid_volume_ml,
        bbox_extents_mm=bbox_extents,
        cavity_volume_ml=cavity_volume_ml,
        savings_pct=savings_pct,
        max_solid_diameter_mm=max_solid_diameter_mm,
        max_slice_area_cm2=max_slice_area_cm2,
        max_slice_area_z_mm=max_slice_area_z_mm,
        max_cavity_slice_area_cm2=max_cavity_slice_area_cm2,
        triggers_fired=triggers,
        reasons=reasons,
        thresholds=thresholds,
    )


def _format_hollow_check_metrics(hc: HollowCheckReport) -> str:
    return (
        f"  Solid volume: {hc.solid_volume_ml:.1f} mL | "
        f"Removable cavity: {hc.cavity_volume_ml:.1f} mL ({hc.savings_pct:.1f}%) | "
        f"Max thickness: {hc.max_solid_diameter_mm:.1f} mm | "
        f"Peak XY slice: {hc.max_slice_area_cm2:.1f} cm^2 "
        f"(cavity {hc.max_cavity_slice_area_cm2:.1f} cm^2)"
    )


# ---------------------------------------------------------------------------
# Stage 4: Inner Cavity Mesh Extraction & Taubin Smoothing
# ---------------------------------------------------------------------------


def _build_uniform_adjacency(num_verts: int, faces: np.ndarray) -> sp.csr_matrix:
    """Build row-normalized uniform vertex adjacency matrix (Laplacian operator)."""
    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    rows = np.concatenate([f0, f1, f1, f2, f2, f0])
    cols = np.concatenate([f1, f0, f2, f1, f0, f2])
    data = np.ones(len(rows), dtype=np.float64)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(num_verts, num_verts))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
    return sp.diags(inv_deg) @ adj


def _taubin_smooth_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int,
    lamb: float = 0.5,
    mu: float = -0.53,
) -> np.ndarray:
    """Apply volume-preserving Taubin smoothing using sparse matrix ops."""
    if iterations <= 0:
        return verts.copy()
    w = _build_uniform_adjacency(len(verts), faces)
    v = verts.astype(np.float64, copy=True)
    for _ in range(iterations):
        v = v + lamb * (w @ v - v)
        v = v + mu * (w @ v - v)
    return v


def extract_and_smooth_cavity_mesh(
    cavity_mask: np.ndarray,
    dist_mm: np.ndarray,
    origin: np.ndarray,
    dx: float,
    shell_thickness: float,
    smooth_iterations: int,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, m3d.Manifold, dict[str, object]]:
    """Extract inner cavity mesh via Marching Cubes, smooth, and validate clearance."""
    verts, faces, _, _ = marching_cubes(
        cavity_mask.astype(np.float32),
        level=0.5,
        spacing=(dx, dx, dx),
    )
    verts = verts + origin[None, :]
    base_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if float(base_mesh.volume) < 0.0:
        base_mesh.invert()

    if not base_mesh.is_watertight:
        raise GeometryError("Extracted Marching Cubes cavity mesh is not watertight.")

    base_verts = np.asarray(base_mesh.vertices, dtype=np.float64)
    base_faces = np.asarray(base_mesh.faces, dtype=np.int64)

    def _sample_clearance(pts: np.ndarray) -> np.ndarray:
        coords = (pts - origin[None, :]) / dx
        d_vals = ndi.map_coordinates(
            dist_mm,
            coords.T,
            order=1,
            mode="constant",
            cval=0.0,
        )
        return d_vals - 0.5 * dx

    min_allowed = shell_thickness - 0.5 * dx
    chosen_mesh = base_mesh
    chosen_manifold: m3d.Manifold | None = None
    used_iters = 0
    clamped_count = 0

    for iters in ([smooth_iterations] if smooth_iterations > 0 else []) + (
        list(range(smooth_iterations - 1, -1, -1)) if smooth_iterations > 0 else [0]
    ):
        if iters == 0:
            candidate_mesh = base_mesh
            local_clamped = 0
        else:
            sm_verts = _taubin_smooth_vertices(base_verts, base_faces, iters)
            clearances = _sample_clearance(sm_verts)
            violate = clearances < min_allowed
            local_clamped = int(violate.sum())
            if local_clamped > 0:
                sm_verts[violate] = base_verts[violate]
            candidate_mesh = trimesh.Trimesh(
                vertices=sm_verts, faces=base_faces.copy(), process=True
            )
            if float(candidate_mesh.volume) < 0.0:
                candidate_mesh.invert()

        if not candidate_mesh.is_watertight or float(candidate_mesh.volume) <= 0.0:
            continue

        try:
            cand_m = trimesh_to_manifold(candidate_mesh, label="cavity")
        except GeometryError:
            continue

        if cand_m.volume() <= 0.0:
            continue

        chosen_mesh = candidate_mesh
        chosen_manifold = cand_m
        used_iters = iters
        clamped_count = local_clamped
        break

    if chosen_manifold is None:
        raise GeometryError("Failed to build a valid Manifold from extracted inner cavity mesh.")

    final_clearances = _sample_clearance(np.asarray(chosen_mesh.vertices, dtype=np.float64))
    min_clearance = float(final_clearances.min())

    stats: dict[str, object] = {
        "cavity_vertices": len(chosen_mesh.vertices),
        "cavity_faces": len(chosen_mesh.faces),
        "cavity_volume_mm3": round(float(chosen_mesh.volume), 3),
        "smooth_iterations_requested": int(smooth_iterations),
        "smooth_iterations_used": int(used_iters),
        "smooth_vertices_clamped": int(clamped_count),
        "min_estimated_wall_clearance_mm": round(min_clearance, 4),
    }
    _log(
        f"Stage 4: Cavity mesh {len(chosen_mesh.vertices)} verts, {len(chosen_mesh.faces)} faces, "
        f"vol={float(chosen_mesh.volume) / 1000.0:.3f} cm^3, "
        f"smooth_iters={used_iters}, clamped={clamped_count}, min_wall={min_clearance:.3f} mm.",
        verbose=verbose,
        always=False,
    )
    return chosen_mesh, chosen_manifold, stats


# ---------------------------------------------------------------------------
# Stage 5: Hole Validation & Three-Tier Placement Engine
# ---------------------------------------------------------------------------


def _sample_bool_grid(mask: np.ndarray, pts_world: np.ndarray, origin: np.ndarray, dx: float) -> np.ndarray:
    """Nearest-voxel lookup into a boolean 3D grid with False outside bounds."""
    idx = np.rint((pts_world - origin[None, :]) / dx).astype(np.int64)
    nx, ny, nz = mask.shape
    in_bounds = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < nx)
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < ny)
        & (idx[:, 2] >= 0)
        & (idx[:, 2] < nz)
    )
    out = np.zeros(len(pts_world), dtype=bool)
    if np.any(in_bounds):
        ib = idx[in_bounds]
        out[in_bounds] = mask[ib[:, 0], ib[:, 1], ib[:, 2]]
    return out


def evaluate_candidate_hole(
    entry_point: np.ndarray,
    direction: np.ndarray,
    surface_normal: np.ndarray,
    radius: float,
    kind: HoleKind,
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    *,
    edge_margin: float,
    min_hole_spacing: float,
    max_tilt_deg: float,
    placed_holes: Sequence[DrainHole] = (),
    bottom_dist_2d: np.ndarray | None = None,
    pedestal_band: tuple[float, float] | None = None,
    disk_offsets: np.ndarray | None = None,
    max_march_dist: float | None = None,
    curved_entry_tolerance_mm: float = 0.0,
    overshoot_out_override: float | None = None,
) -> tuple[DrainHole | None, str]:
    """Validate a single candidate 3D cylinder against all 6 geometric safety checks."""
    entry = np.asarray(entry_point, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    n = np.asarray(surface_normal, dtype=np.float64)
    if not (np.all(np.isfinite(entry)) and np.all(np.isfinite(d)) and np.all(np.isfinite(n))):
        return None, "non_finite_input"
    d_norm = float(np.linalg.norm(d))
    n_norm = float(np.linalg.norm(n))
    if d_norm <= 1e-8 or n_norm <= 1e-8:
        return None, "zero_direction"
    d = d / d_norm
    n = n / n_norm

    cos_theta = float(np.clip(np.dot(d, n), -1.0, 1.0))
    if cos_theta <= 1e-6:
        return None, "invalid_tilt"
    theta_rad = math.acos(cos_theta)
    tilt_deg = math.degrees(theta_rad)
    if tilt_deg > max_tilt_deg + 1e-6:
        return None, "tilt_exceeded"

    # Check 1: Oblique entry footprint & rim margin
    if kind in ("bottom_vertical", "bottom_tilted"):
        if bottom_dist_2d is None:
            return None, "missing_bottom_map"
        ok_rim, reason_rim = check_bottom_ellipse_margin(
            entry, d, radius, edge_margin, bottom_dist_2d, origin, dx, max_tilt_deg
        )
        if not ok_rim:
            return None, reason_rim
    elif kind == "side_wall":
        if pedestal_band is None:
            return None, "missing_pedestal_band"
        z_low, z_high = pedestal_band
        ellipse_pts = oblique_ellipse_footprint_points(entry, d, n, radius, num_samples=24)
        z_min_e = float(ellipse_pts[:, 2].min())
        z_max_e = float(ellipse_pts[:, 2].max())
        if z_min_e < z_low + edge_margin or z_max_e > z_high - edge_margin:
            return None, "side_band_margin"

    # Build full-disk ray bundle
    u, v = orthonormal_basis(d)
    if disk_offsets is None:
        disk_offsets = _make_disk_offsets(radius)
    p_offsets = disk_offsets[:, 0:1] * u[None, :] + disk_offsets[:, 1:2] * v[None, :]
    # Exact signed distance along d where each disk ray crosses the entry tangent plane
    s_plane = -(p_offsets @ n) / cos_theta  # (R,)
    s_plane_min = float(s_plane.min())
    s_plane_max = float(s_plane.max())

    overshoot_out = max(
        1.0,
        radius * math.tan(theta_rad) + 1.0,
        float(overshoot_out_override) if overshoot_out_override is not None else 0.0,
    )
    step = max(0.5 * dx, 1e-3)
    if max_march_dist is None:
        grid_diag = math.sqrt(sum((s * dx) ** 2 for s in solid_mask.shape))
        max_march_dist = grid_diag

    s_start = min(-overshoot_out, s_plane_min - overshoot_out)

    # Limit s_vals to grid bounding box before allocating the finite step array
    bbox_min = origin - 0.5 * dx
    bbox_max = origin + (np.array(solid_mask.shape, dtype=np.float64) - 0.5) * dx
    t_hi = max_march_dist
    for axis in range(3):
        if abs(d[axis]) > 1e-12:
            t1 = (bbox_min[axis] - entry[axis]) / d[axis]
            t2 = (bbox_max[axis] - entry[axis]) / d[axis]
            t_hi = min(t_hi, max(t1, t2) + radius + dx)
    s_end_limit = max(t_hi, s_plane_max + dx)
    if not (math.isfinite(s_start) and math.isfinite(s_end_limit)) or s_end_limit < s_start:
        return None, "no_cavity_overlap"
    num_steps = min(math.ceil((s_end_limit - s_start) / step) + 1, 50_000)
    if num_steps < 4:
        return None, "no_cavity_overlap"
    s_vals = s_start + np.arange(num_steps, dtype=np.float64) * step

    nx, ny, nz = solid_mask.shape
    n_rays = len(p_offsets)
    interior_clear = max(0.5, 1.5 * dx)

    def _sample_pts_grid(pts_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.rint((pts_arr - origin) / dx).astype(np.int64)
        in_b = (
            (idx[..., 0] >= 0)
            & (idx[..., 0] < nx)
            & (idx[..., 1] >= 0)
            & (idx[..., 1] < ny)
            & (idx[..., 2] >= 0)
            & (idx[..., 2] < nz)
        )
        s_hit = np.zeros(idx.shape[:-1], dtype=bool)
        c_hit = np.zeros(idx.shape[:-1], dtype=bool)
        if np.any(in_b):
            ib = idx[in_b]
            s_hit[in_b] = solid_mask[ib[:, 0], ib[:, 1], ib[:, 2]]
            c_hit[in_b] = cavity_mask[ib[:, 0], ib[:, 1], ib[:, 2]]
        return s_hit, c_hit

    # Exact center-ray-first early reject & truncation when ray 0 is the disk center
    if n_rays > 1 and np.allclose(disk_offsets[0], 0.0):
        pts_0 = entry[None, :] + s_vals[:, None] * d[None, :]
        solid_0, cav_0 = _sample_pts_grid(pts_0)

        rear_0 = s_vals < -0.75 * dx
        if np.any(rear_0 & solid_0):
            return None, "rear_overhang_collision"

        cav_idx_0 = np.flatnonzero(cav_0)
        if len(cav_idx_0) == 0:
            return None, "no_cavity_overlap"
        first_cav_0 = int(cav_idx_0[0])

        # Find end of the first contiguous cavity run containing first_cav_0
        after_first = np.flatnonzero(~cav_0[first_cav_0:])
        last_cav_0 = (first_cav_0 + int(after_first[0]) - 1) if len(after_first) > 0 else (len(s_vals) - 1)

        if kind in ("bottom_vertical", "bottom_tilted"):
            entry_mask_0 = (s_vals >= 0.75 * dx) & (s_vals <= s_vals[first_cav_0])
            if np.any(entry_mask_0 & (~solid_0)):
                return None, "air_gap_blockage"
        else:
            tol_in = max(1.0 * dx, curved_entry_tolerance_mm)
            win_0 = (s_vals >= -tol_in) & (s_vals <= s_vals[first_cav_0])
            solid_win_0 = np.flatnonzero(solid_0 & win_0)
            if len(solid_win_0) == 0:
                return None, "air_gap_blockage"
            first_solid_0 = int(solid_win_0[0])
            if float(s_vals[first_solid_0]) > tol_in + 0.5 * step:
                return None, "air_gap_blockage"
            if not np.all(solid_0[first_solid_0 : first_cav_0 + 1]):
                return None, "air_gap_blockage"

        if float(s_vals[last_cav_0]) < max(float(s_vals[first_cav_0]), 0.0) + interior_clear - 0.5 * step:
            return None, "far_wall_clearance"

        s_vals = s_vals[: last_cav_0 + 1]
        pts_rest = (
            entry[None, None, :]
            + s_vals[:, None, None] * d[None, None, :]
            + p_offsets[None, 1:, :]
        )
        solid_rest, cav_rest = _sample_pts_grid(pts_rest)
        solid_hit = np.concatenate([solid_0[: last_cav_0 + 1, None], solid_rest], axis=1)
        cav_hit = np.concatenate([cav_0[: last_cav_0 + 1, None], cav_rest], axis=1)
    else:
        pts = (
            entry[None, None, :]
            + s_vals[:, None, None] * d[None, None, :]
            + p_offsets[None, :, :]
        )  # (n_s, n_rays, 3)
        solid_hit, cav_hit = _sample_pts_grid(pts)

    # Check 5 (rear clearance): overshoot segment before entering surface must not hit overhang
    s_grid = s_vals[:, None] - s_plane[None, :]  # (n_s, n_rays)
    rear_zone = s_grid < -0.75 * dx
    if np.any(rear_zone & solid_hit):
        return None, "rear_overhang_collision"

    # Check 3: Full-disk cavity breach
    all_in_cav = np.all(cav_hit, axis=1)
    breach_indices = np.flatnonzero(all_in_cav)
    if len(breach_indices) == 0:
        # Distinguish air-gap blockage from simply missing the cavity
        any_in_cav = np.any(cav_hit, axis=1)
        return None, "partial_cavity_overlap" if np.any(any_in_cav) else "no_cavity_overlap"

    breach_idx = int(breach_indices[0])
    s_breach = float(s_vals[breach_idx])
    if s_breach <= 0.0:
        return None, "invalid_entry"

    # Check 4: Far-wall / roof safety margin (full disk remains inside cavity for clearance)
    s_end = s_breach + interior_clear
    end_zone = (s_vals >= s_breach) & (s_vals <= s_end)
    if not np.any(end_zone) or float(s_vals[-1]) < s_end - 0.5 * step:
        return None, "far_wall_clearance"
    if not np.all(all_in_cav[end_zone]):
        return None, "far_wall_clearance"

    # Verify continuous solid entry path (Check 2) and no premature cavity exit before s_end
    for r_i in range(n_rays):
        sp_i = float(s_plane[r_i])
        # First sample where this ray enters the cavity
        ray_cav_before = np.flatnonzero(cav_hit[: breach_idx + 1, r_i])
        if len(ray_cav_before) == 0:
            return None, "partial_cavity_overlap"
        first_cav_i = int(ray_cav_before[0])
        # Must stay inside cavity from first_cav_i through breach_idx (no exit into solid)
        if not np.all(cav_hit[first_cav_i : breach_idx + 1, r_i]):
            return None, "cavity_reentry"

        if kind in ("bottom_vertical", "bottom_tilted"):
            entry_check_mask = (s_vals >= sp_i + 0.75 * dx) & (s_vals <= s_vals[first_cav_i])
            if np.any(entry_check_mask & (~solid_hit[:, r_i])):
                return None, "air_gap_blockage"
        else:
            # Curved pedestal wall: allow small sagitta offset near tangent plane,
            # then enforce unbroken solid up to cavity entry.
            tol_in = max(1.0 * dx, curved_entry_tolerance_mm)
            window = (s_vals >= sp_i - tol_in) & (s_vals <= s_vals[first_cav_i])
            solid_in_win = np.flatnonzero(solid_hit[:, r_i] & window)
            if len(solid_in_win) == 0:
                return None, "air_gap_blockage"
            first_solid_i = int(solid_in_win[0])
            if float(s_vals[first_solid_i]) > sp_i + tol_in + 0.5 * step:
                return None, "air_gap_blockage"
            # Continuous solid from first_solid_i up to cavity entry
            if not np.all(solid_hit[first_solid_i : first_cav_i + 1, r_i]):
                return None, "air_gap_blockage"

    candidate = DrainHole(
        entry_point=entry,
        direction=d,
        surface_normal=n,
        radius=radius,
        drill_length=s_end,
        overshoot_out=overshoot_out,
        kind=kind,
        breach_distance=s_breach,
    )

    # Check 6: Exact 3D cylinder-to-cylinder spacing
    for existing in placed_holes:
        if cylinder_clearance_3d(candidate, existing) < min_hole_spacing:
            return None, "spacing_conflict"

    return candidate, "ok"


def _pack_bottom_vertical_holes(
    candidates: list[tuple[DrainHole, float]],
    num_holes: int,
    min_hole_spacing: float,
) -> list[DrainHole]:
    """Pack vertical bottom holes maximizing spread and interior safety margin.

    ``candidates`` holds ``(hole, interior_margin_score)`` tuples.
    """
    if not candidates:
        return []

    if num_holes == 1:
        # Chebyshev center (highest interior margin), tie-broken by lowest breach distance
        best = max(candidates, key=lambda item: (item[1], -item[0].breach_distance))
        return [best[0]]

    pts = np.asarray([c[0].entry_point[:2] for c in candidates], dtype=np.float64)
    scores = np.asarray([c[1] for c in candidates], dtype=np.float64)
    breaches = np.asarray([c[0].breach_distance for c in candidates], dtype=np.float64)
    max_score = float(scores.max())
    good_mask = scores >= max(0.0, 0.35 * max_score)
    centroid = pts.mean(axis=0)
    dist_from_centroid = np.linalg.norm(pts - centroid[None, :], axis=1)

    seed_indices: list[int] = []
    # Seed 1: Chebyshev center
    seed_indices.append(int(np.argmax(scores - 1e-3 * breaches)))
    # Seed 2: extremal point among reasonably interior points
    good_indices = np.flatnonzero(good_mask)
    if len(good_indices) > 0:
        far_good = int(good_indices[np.argmax(dist_from_centroid[good_indices])])
        if far_good not in seed_indices:
            seed_indices.append(far_good)
    # Seed 3: overall farthest point from centroid
    far_any = int(np.argmax(dist_from_centroid))
    if far_any not in seed_indices:
        seed_indices.append(far_any)

    def _greedy_from(seed_idx: int) -> list[int]:
        chosen = [seed_idx]
        for _ in range(max(0, num_holes - 1)):
            best_i = -1
            best_key = (-1.0, -1.0, -1.0)
            for idx in range(len(candidates)):
                if idx in chosen:
                    continue
                cand_h = candidates[idx][0]
                min_clr = min(
                    cylinder_clearance_3d(cand_h, candidates[j][0]) for j in chosen
                )
                if min_clr < min_hole_spacing:
                    continue
                key = (round(min_clr, 3), round(float(scores[idx]), 3), -float(breaches[idx]))
                if key > best_key:
                    best_key = key
                    best_i = idx
            if best_i < 0:
                break
            chosen.append(best_i)
        return chosen

    def _set_objective(chosen: list[int]) -> tuple[int, float, float]:
        if len(chosen) == 1:
            return (1, 1e9, float(scores[chosen[0]]))
        min_pair = min(
            cylinder_clearance_3d(candidates[chosen[a]][0], candidates[chosen[b]][0])
            for a in range(len(chosen))
            for b in range(a + 1, len(chosen))
        )
        avg_score = float(np.mean([scores[i] for i in chosen]))
        return (len(chosen), min_pair, avg_score)

    best_chosen: list[int] = []
    best_obj = (0, -1.0, -1.0)
    for seed in seed_indices:
        chosen = _greedy_from(seed)
        obj = _set_objective(chosen)
        if obj > best_obj:
            best_obj = obj
            best_chosen = chosen

    # Lightweight coordinate-ascent relaxation when we achieved full count
    if len(best_chosen) == num_holes and num_holes >= 2:
        improved = True
        rounds = 0
        while improved and rounds < 3:
            improved = False
            rounds += 1
            for slot in range(len(best_chosen)):
                others = [best_chosen[k] for k in range(len(best_chosen)) if k != slot]
                cur_idx = best_chosen[slot]
                cur_min_clr = min(
                    cylinder_clearance_3d(candidates[cur_idx][0], candidates[o][0])
                    for o in others
                )
                cur_val = cur_min_clr + 0.15 * float(scores[cur_idx])
                best_new = cur_idx
                best_val = cur_val
                for idx in range(len(candidates)):
                    if idx in best_chosen:
                        continue
                    min_clr = min(
                        cylinder_clearance_3d(candidates[idx][0], candidates[o][0])
                        for o in others
                    )
                    if min_clr < min_hole_spacing:
                        continue
                    val = min_clr + 0.15 * float(scores[idx])
                    if val > best_val + 1e-4:
                        best_val = val
                        best_new = idx
                if best_new != cur_idx:
                    best_chosen[slot] = best_new
                    improved = True

    return [candidates[i][0] for i in best_chosen]


def _detect_pedestal_height(
    outer_m: m3d.Manifold,
    model_height: float,
    dx: float,
    manual_height: float | None,
) -> tuple[float, str]:
    """Return (pedestal_height_mm, source_description)."""
    if manual_height is not None:
        return float(manual_height), "manual"

    step = max(0.5, dx)
    z_samples = np.arange(0.5 * dx, max(model_height - step, 0.5 * dx + step), step)
    if len(z_samples) == 0:
        return max(0.2 * model_height, 0.0), "auto_fallback_fraction"

    running_max = 0.0
    for z in z_samples:
        area = float(outer_m.slice(float(z)).area())
        running_max = max(running_max, area)
        if z >= 1.5 and running_max > 0.0 and area < 0.70 * running_max:
            return float(z), "auto_area_drop"

    return float(0.20 * model_height), "auto_fraction_cap"


def _sample_contour_points_and_normals(
    poly: np.ndarray,
    is_outer: bool,
    spacing_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a closed 2D polygon perimeter and estimate inward horizontal normals."""
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    # Ensure CCW winding for outer contour, CW for holes
    signed_area = 0.5 * float(
        np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    )
    if is_outer and signed_area < 0.0 or (not is_outer) and signed_area > 0.0:
        p = p[::-1]

    seg_vecs = np.roll(p, -1, axis=0) - p
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    total_len = float(seg_lens.sum())
    if total_len < 1e-6:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    num_pts = max(12, min(96, round(total_len / max(spacing_mm, 0.5))))
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, num_pts, endpoint=False)

    pts_out = np.zeros((num_pts, 2), dtype=np.float64)
    normals_out = np.zeros((num_pts, 2), dtype=np.float64)

    # Inward normal for CCW outer contour is (-ty, tx); same formula points into solid for CW hole
    for k, s_dist in enumerate(targets):
        seg_i = int(np.searchsorted(cum_len, s_dist, side="right")) - 1
        seg_i = min(max(seg_i, 0), len(p) - 1)
        slen = float(seg_lens[seg_i])
        t = (s_dist - cum_len[seg_i]) / slen if slen > 1e-12 else 0.0
        pts_out[k] = p[seg_i] + t * seg_vecs[seg_i]
        # Estimate smooth tangent using neighboring sampled segment if short
        prev_i = (seg_i - 1) % len(p)
        next_i = (seg_i + 1) % len(p)
        tang = seg_vecs[seg_i].copy()
        if slen < 1.0:
            tang = seg_vecs[prev_i] + seg_vecs[seg_i] + seg_vecs[next_i]
        tn = float(np.linalg.norm(tang))
        if tn > 1e-12:
            tang = tang / tn
        normals_out[k] = np.array([-tang[1], tang[0]], dtype=np.float64)

    # Smooth normals gently across neighboring resampled points for faceted cylinders
    smoothed = np.roll(normals_out, -1, axis=0) + 2.0 * normals_out + np.roll(normals_out, 1, axis=0)
    norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
    normals_out = np.where(norms > 1e-12, smoothed / np.maximum(norms, 1e-12), normals_out)
    return pts_out, normals_out


def _low_cavity_target_points(
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    radius: float,
    max_targets: int = 80,
    *,
    cav_edt_crop: np.ndarray | None = None,
    crop_offset: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Select well-spread low-elevation target points deep enough inside cavity_mask."""
    if cav_edt_crop is None:
        cav_edt_crop, crop_offset, _ = _compute_cropped_cavity_edt(cavity_mask, dx)
    if cav_edt_crop.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    eroded = cav_edt_crop >= (radius + 0.5 * dx)
    if not np.any(eroded):
        eroded = cav_edt_crop > 0.0

    xs_c, ys_c, zs_c = np.nonzero(eroded)
    if len(zs_c) == 0:
        return np.empty((0, 3), dtype=np.float64)

    z_min_i = int(zs_c.min())
    z_max_i = int(zs_c.max())
    z_cut_i = z_min_i + max(2, round(0.35 * (z_max_i - z_min_i)))
    low_sel = zs_c <= z_cut_i
    xs_l, ys_l, zs_l = xs_c[low_sel], ys_c[low_sel], zs_c[low_sel]

    x0, y0, z0 = crop_offset
    # Prefer lowest Z per coarse XY cell so targets represent the drain floor across all lobes
    cell_step = max(2, round(max(radius, 1.5) / dx))
    cells: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for xi, yi, zi in zip(xs_l.tolist(), ys_l.tolist(), zs_l.tolist(), strict=True):
        gx, gy, gz = xi + x0, yi + y0, zi + z0
        key = (gx // cell_step, gy // cell_step)
        cur = cells.get(key)
        if cur is None or gz < cur[2]:
            cells[key] = (gx, gy, gz, round(float(cav_edt_crop[xi, yi, zi]) * 100.0))

    pts_ijk = sorted(cells.values(), key=lambda t: (t[2], -t[3]))
    if len(pts_ijk) > max_targets:
        idxs = np.linspace(0, len(pts_ijk) - 1, max_targets, dtype=np.int64)
        pts_ijk = [pts_ijk[int(i)] for i in idxs]

    arr = np.asarray([(t[0], t[1], t[2]) for t in pts_ijk], dtype=np.float64)
    return origin[None, :] + arr * dx


def _run_tier1_bottom_vertical(
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    pad: int,
    config: PipelineConfig,
    radius: float,
    disk_offsets: np.ndarray,
    bottom_dist_2d: np.ndarray,
    diag: PlacementDiagnostics,
    progress: ProgressReporter | None = None,
) -> list[DrainHole]:
    """Tier 1: Straight vertical holes entering through Z=0."""
    _nx, _ny, nz = solid_mask.shape
    bottom_slice = solid_mask[:, :, pad]

    # Vectorized column reachability check for fast pre-filtering & diagnostics
    cav_any_z = np.any(cavity_mask[:, :, pad:], axis=2)
    first_cav_z = np.argmax(cavity_mask[:, :, pad:], axis=2)  # relative to pad
    z_idx = np.arange(nz - pad, dtype=np.int32)[None, None, :]
    before_cav = z_idx < first_cav_z[:, :, None]
    air_gap_col = cav_any_z & np.any(before_cav & (~solid_mask[:, :, pad:]), axis=2)
    col_ok = cav_any_z & (~air_gap_col)

    required_edt = radius + config.edge_margin + 0.5 * dx
    rim_ok = bottom_dist_2d >= required_edt

    if not np.any(bottom_slice & rim_ok):
        diag.reject("tier1_rim_margin_too_tight", 1, tier="tier1")
    if not np.any(cav_any_z & bottom_slice):
        diag.reject("tier1_no_vertical_cavity_overlap", 1, tier="tier1")
    else:
        if np.any(bottom_slice & rim_ok & air_gap_col):
            diag.reject("tier1_air_gap_blockage", 1, tier="tier1")
        if np.any(bottom_slice & rim_ok & (~cav_any_z)):
            diag.reject("tier1_no_vertical_cavity_overlap", 1, tier="tier1")

    reach_mask = bottom_slice & rim_ok & col_ok
    if not np.any(reach_mask):
        return []

    reach_dist_2d = ndi.distance_transform_edt(reach_mask, sampling=(dx, dx))
    xs, ys = np.nonzero(reach_mask)

    # Subsample cleanly on very large grids while always keeping the Chebyshev peak
    max_candidates = 450
    if len(xs) > max_candidates:
        stride = max(1, math.ceil(math.sqrt(len(xs) / max_candidates)))
        sub_mask = np.zeros_like(reach_mask)
        sub_mask[::stride, ::stride] = True
        peak_flat = int(np.argmax(reach_dist_2d))
        px, py = np.unravel_index(peak_flat, reach_dist_2d.shape)
        sub_mask[px, py] = True
        xs, ys = np.nonzero(reach_mask & sub_mask)

    d_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    valid_candidates: list[tuple[DrainHole, float]] = []

    if progress is not None:
        progress.stage_start(5, "Tier 1: Bottom vertical", total=len(xs))

    for i_cand, (xi, yi) in enumerate(zip(xs.tolist(), ys.tolist(), strict=True)):
        entry = np.array([origin[0] + xi * dx, origin[1] + yi * dx, 0.0], dtype=np.float64)
        hole, reason = evaluate_candidate_hole(
            entry_point=entry,
            direction=d_up,
            surface_normal=n_up,
            radius=radius,
            kind="bottom_vertical",
            solid_mask=solid_mask,
            cavity_mask=cavity_mask,
            origin=origin,
            dx=dx,
            edge_margin=config.edge_margin,
            min_hole_spacing=config.min_hole_spacing,
            max_tilt_deg=config.max_tilt_deg,
            placed_holes=(),
            bottom_dist_2d=bottom_dist_2d,
            disk_offsets=disk_offsets,
        )
        if hole is None:
            diag.reject(f"tier1_{reason}", 1, tier="tier1")
        else:
            score = float(min(reach_dist_2d[xi, yi], bottom_dist_2d[xi, yi]))
            valid_candidates.append((hole, score))
        if progress is not None:
            progress.update(i_cand + 1, status=f"valid: {len(valid_candidates)}")

    if progress is not None:
        progress.stage_done(f"valid: {len(valid_candidates)}")

    if not valid_candidates:
        return []

    placed = _pack_bottom_vertical_holes(
        valid_candidates, config.num_holes, config.min_hole_spacing
    )
    if len(placed) < config.num_holes:
        diag.reject("tier1_spacing_conflict", config.num_holes - len(placed), tier="tier1")
    diag.tier_counts["bottom_vertical"] = len(placed)
    return placed


def _run_tier2_bottom_tilted(
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    pad: int,
    config: PipelineConfig,
    radius: float,
    disk_offsets: np.ndarray,
    bottom_dist_2d: np.ndarray,
    targets: np.ndarray,
    placed: list[DrainHole],
    diag: PlacementDiagnostics,
    progress: ProgressReporter | None = None,
    deadline: float | None = None,
) -> list[DrainHole]:
    """Tier 2: Tilted bottom holes entering through Z=0 up to max_tilt_deg."""
    if config.max_tilt_deg <= 0.0 or len(targets) == 0:
        return placed

    bottom_slice = solid_mask[:, :, pad]
    required_edt = radius + config.edge_margin + 0.5 * dx
    entry_ok = bottom_slice & (bottom_dist_2d >= required_edt)
    xs, ys = np.nonzero(entry_ok)
    if len(xs) == 0:
        diag.reject("tier2_no_valid_bottom_entries", 1, tier="tier2")
        return placed

    # Subsample candidate entry grid evenly
    max_entries = 160
    if len(xs) > max_entries:
        stride = max(1, math.ceil(math.sqrt(len(xs) / max_entries)))
        sub = np.zeros_like(entry_ok)
        sub[::stride, ::stride] = True
        xs, ys = np.nonzero(entry_ok & sub)

    entries = np.column_stack(
        [origin[0] + xs * dx, origin[1] + ys * dx, np.zeros(len(xs), dtype=np.float64)]
    )
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    min_cos = math.cos(math.radians(config.max_tilt_deg))

    # Build lightweight (tilt_deg, target_z, entry_idx, target_idx) shortlist
    pairs: list[tuple[float, float, int, int]] = []
    for ei in range(len(entries)):
        vecs = targets - entries[ei][None, :]
        lens = np.linalg.norm(vecs, axis=1)
        valid_l = lens > max(radius, 0.5)
        if not np.any(valid_l):
            continue
        cos_t = np.zeros_like(lens)
        cos_t[valid_l] = vecs[valid_l, 2] / lens[valid_l]
        in_cone = valid_l & (cos_t >= min_cos) & (cos_t < 1.0 - 1e-4)
        for ti in np.flatnonzero(in_cone).tolist():
            tilt = math.degrees(math.acos(float(np.clip(cos_t[ti], -1.0, 1.0))))
            pairs.append((tilt, float(targets[ti, 2]), ei, ti))

    if not pairs:
        diag.reject("tier2_no_targets_in_tilt_cone", 1, tier="tier2")
        return placed

    # Sort by lowest tilt angle first, then lowest target elevation
    pairs.sort(key=lambda item: (round(item[0], 1), item[1]))
    # Keep diverse subset so we don't spend all evaluations on one entry point
    seen_entry_counts: dict[int, int] = {}
    filtered_pairs: list[tuple[float, float, int, int]] = []
    for item in pairs:
        ei = item[2]
        cnt = seen_entry_counts.get(ei, 0)
        if cnt >= 6:
            continue
        seen_entry_counts[ei] = cnt + 1
        filtered_pairs.append(item)
        if len(filtered_pairs) >= 1200:
            break

    accepted_pool: list[DrainHole] = []
    if progress is not None:
        progress.stage_start(5, "Tier 2: Bottom tilted", total=len(filtered_pairs))

    for i_pair, (_, _, ei, ti) in enumerate(filtered_pairs):
        if deadline is not None and (i_pair & 63) == 0 and time.monotonic() >= deadline:
            _log(
                f"WARNING: --search-timeout-s reached during Tier 2 after {i_pair}/{len(filtered_pairs)} "
                f"candidates (valid={len(accepted_pool)}).",
                always=True,
            )
            break
        entry = entries[ei]
        d = targets[ti] - entry
        dn = float(np.linalg.norm(d))
        if dn <= 1e-8 or not math.isfinite(dn):
            diag.reject("tier2_zero_direction", 1, tier="tier2")
            continue
        d = d / dn
        hole, reason = evaluate_candidate_hole(
            entry_point=entry,
            direction=d,
            surface_normal=n_up,
            radius=radius,
            kind="bottom_tilted",
            solid_mask=solid_mask,
            cavity_mask=cavity_mask,
            origin=origin,
            dx=dx,
            edge_margin=config.edge_margin,
            min_hole_spacing=config.min_hole_spacing,
            max_tilt_deg=config.max_tilt_deg,
            placed_holes=placed,
            bottom_dist_2d=bottom_dist_2d,
            disk_offsets=disk_offsets,
        )
        if hole is None:
            diag.reject(f"tier2_{reason}", 1, tier="tier2")
        else:
            accepted_pool.append(hole)
        if progress is not None:
            progress.update(i_pair + 1, status=f"valid: {len(accepted_pool)}")

    if progress is not None:
        progress.stage_done(f"valid: {len(accepted_pool)}")

    # Greedily add holes: lowest tilt -> lowest breach Z -> largest 3D clearance
    for _ in range(max(0, config.num_holes - len(placed))):
        if not accepted_pool:
            break
        best_idx = -1
        best_key = (-1e9, -1e9, -1e9)
        for idx, cand in enumerate(accepted_pool):
            if placed:
                min_clr = min(cylinder_clearance_3d(cand, p) for p in placed)
                if min_clr < config.min_hole_spacing:
                    continue
            else:
                min_clr = 100.0
            breach_z = float((cand.entry_point + cand.breach_distance * cand.direction)[2])
            key = (-round(cand.tilt_deg, 1), -round(breach_z, 2), round(min_clr, 3))
            if key > best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            diag.reject("tier2_spacing_conflict", config.num_holes - len(placed), tier="tier2")
            break
        chosen = accepted_pool.pop(best_idx)
        placed.append(chosen)
        diag.tier_counts["bottom_tilted"] += 1

    return placed


def _run_tier3_side_wall(
    outer_m: m3d.Manifold,
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    model_height: float,
    config: PipelineConfig,
    radius: float,
    disk_offsets: np.ndarray,
    targets: np.ndarray,
    placed: list[DrainHole],
    diag: PlacementDiagnostics,
    verbose: bool = False,
    progress: ProgressReporter | None = None,
    deadline: float | None = None,
) -> list[DrainHole]:
    """Tier 3: Pedestal side-wall holes entering through the detected pedestal band."""
    ped_h, ped_src = _detect_pedestal_height(outer_m, model_height, dx, config.pedestal_height)
    diag.pedestal_height_mm = round(ped_h, 4)
    diag.pedestal_height_source = ped_src
    _log(
        f"Stage 5 (Tier 3): Pedestal height={ped_h:.2f} mm (source={ped_src}).",
        verbose=verbose,
        always=True,
    )

    z_min_center = config.edge_margin + radius
    z_max_center = ped_h - config.edge_margin - radius
    if z_min_center > z_max_center + 1e-6:
        diag.reject("tier3_pedestal_band_too_short", 1, tier="tier3")
        _log(
            f"WARNING: Pedestal side-wall band [{0.0:.2f}, {ped_h:.2f}] mm cannot fit "
            f"hole radius ({radius:.2f} mm) + edge_margin ({config.edge_margin:.2f} mm).",
            always=True,
        )
        return placed

    if abs(z_max_center - z_min_center) < 0.25:
        z_levels = np.array([0.5 * (z_min_center + z_max_center)], dtype=np.float64)
    else:
        num_z = max(2, min(6, math.floor((z_max_center - z_min_center) / max(dx, 1.0)) + 1))
        z_levels = np.linspace(z_min_center, z_max_center, num_z)

    # Estimate pitch angles to try upward from horizontal (favoring smaller tilt)
    if config.max_tilt_deg > 0.0:
        num_angles = max(2, min(5, math.ceil(config.max_tilt_deg / 12.0) + 1))
        pitch_degs = np.linspace(0.0, config.max_tilt_deg, num_angles)
    else:
        pitch_degs = np.array([0.0], dtype=np.float64)

    min_cos = math.cos(math.radians(config.max_tilt_deg))
    perim_spacing = max(2.0, radius)

    # Collect finite candidate list first so progress shows exact total/percentage
    work_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for z_val in z_levels:
        cs = outer_m.slice(float(z_val))
        polys = cs.to_polygons()
        if not polys:
            continue
        slice_area = max(float(cs.area()), 1.0)
        eff_r = max(radius * 1.5, math.sqrt(slice_area / math.pi))
        sagitta_tol = (radius * radius) / (2.0 * eff_r) + 0.5 * dx

        for poly_raw in polys:
            poly = np.asarray(poly_raw, dtype=np.float64)
            if len(poly) < 3:
                continue
            signed_area = 0.5 * float(
                np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
            )
            if signed_area <= 0.0:
                continue  # skip inner cavities/holes on outer slice
            pts_xy, norms_xy = _sample_contour_points_and_normals(
                poly, is_outer=True, spacing_mm=perim_spacing
            )
            for p_xy, n_xy in zip(pts_xy, norms_xy, strict=True):
                entry = np.array([p_xy[0], p_xy[1], float(z_val)], dtype=np.float64)
                n_in = np.array([n_xy[0], n_xy[1], 0.0], dtype=np.float64)
                nn = float(np.linalg.norm(n_in))
                if nn <= 1e-8 or not math.isfinite(nn):
                    continue
                n_in = n_in / nn

                for p_deg in pitch_degs:
                    p_rad = math.radians(float(p_deg))
                    d = math.cos(p_rad) * n_in + np.array([0.0, 0.0, math.sin(p_rad)])
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-8:
                        work_items.append((entry, d / dn, n_in, sagitta_tol))

                if len(targets) > 0:
                    vecs = targets - entry[None, :]
                    lens = np.linalg.norm(vecs, axis=1)
                    valid_l = lens > max(radius, 0.5)
                    if np.any(valid_l):
                        dirs = np.zeros_like(vecs)
                        dirs[valid_l] = vecs[valid_l] / lens[valid_l, None]
                        cos_t = dirs @ n_in
                        in_cone = valid_l & (cos_t >= min_cos) & (dirs[:, 2] >= -0.05)
                        idxs = np.flatnonzero(in_cone)
                        if len(idxs) > 0:
                            order = sorted(
                                idxs.tolist(),
                                key=lambda i: (-float(cos_t[i]), float(targets[i, 2])),
                            )[:3]
                            for ti in order:
                                work_items.append((entry, dirs[ti], n_in, sagitta_tol))

    accepted_pool: list[DrainHole] = []
    if progress is not None:
        progress.stage_start(5, "Tier 3: Side wall", total=len(work_items))

    for i_work, (entry, d, n_in, sagitta_tol) in enumerate(work_items):
        if deadline is not None and (i_work & 63) == 0 and time.monotonic() >= deadline:
            _log(
                f"WARNING: --search-timeout-s reached during Tier 3 after {i_work}/{len(work_items)} "
                f"candidates (valid={len(accepted_pool)}).",
                always=True,
            )
            break
        hole, reason = evaluate_candidate_hole(
            entry_point=entry,
            direction=d,
            surface_normal=n_in,
            radius=radius,
            kind="side_wall",
            solid_mask=solid_mask,
            cavity_mask=cavity_mask,
            origin=origin,
            dx=dx,
            edge_margin=config.edge_margin,
            min_hole_spacing=config.min_hole_spacing,
            max_tilt_deg=config.max_tilt_deg,
            placed_holes=placed,
            pedestal_band=(0.0, ped_h),
            disk_offsets=disk_offsets,
            curved_entry_tolerance_mm=sagitta_tol,
        )
        if hole is None:
            diag.reject(f"tier3_{reason}", 1, tier="tier3")
        else:
            accepted_pool.append(hole)
        if progress is not None:
            progress.update(i_work + 1, status=f"valid: {len(accepted_pool)}")

    if progress is not None:
        progress.stage_done(f"valid: {len(accepted_pool)}")

    # Greedily add holes: lowest elevation -> smallest tilt -> largest 3D spacing
    for _ in range(max(0, config.num_holes - len(placed))):
        if not accepted_pool:
            break
        best_idx = -1
        best_key = (-1e9, -1e9, -1e9)
        for idx, cand in enumerate(accepted_pool):
            if placed:
                min_clr = min(cylinder_clearance_3d(cand, p) for p in placed)
                if min_clr < config.min_hole_spacing:
                    continue
            else:
                min_clr = 100.0
            key = (-round(float(cand.entry_point[2]), 2), -round(cand.tilt_deg, 1), round(min_clr, 3))
            if key > best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            diag.reject("tier3_spacing_conflict", config.num_holes - len(placed), tier="tier3")
            break
        chosen = accepted_pool.pop(best_idx)
        placed.append(chosen)
        diag.tier_counts["side_wall"] += 1

    return placed


_FRONT_AXIS_VECTORS: dict[str, np.ndarray] = {
    "+x": np.array([1.0, 0.0], dtype=np.float64),
    "-x": np.array([-1.0, 0.0], dtype=np.float64),
    "+y": np.array([0.0, 1.0], dtype=np.float64),
    "-y": np.array([0.0, -1.0], dtype=np.float64),
}


def _build_tabletop_occlusion_rays(num_rays: int = 24) -> np.ndarray:
    """Deterministic Fibonacci rays biased to tabletop viewing elevations (-5 to +65 deg)."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(num_rays, dtype=np.float64)
    frac = (idx + 0.5) / num_rays
    elev_rad = np.radians(-5.0 + 70.0 * frac)
    azim_rad = idx * golden_angle
    cos_el = np.cos(elev_rad)
    return np.column_stack(
        [cos_el * np.cos(azim_rad), cos_el * np.sin(azim_rad), np.sin(elev_rad)]
    )


def _compute_downward_score(n_out_z: float) -> float:
    """Map outward normal Z component: <=-0.5 -> 1.0, 0.0 -> 0.55, >=0.5 -> 0.0."""
    if n_out_z <= -0.5:
        return 1.0
    if n_out_z >= 0.5:
        return 0.0
    if n_out_z <= 0.0:
        return 0.55 + (-n_out_z / 0.5) * 0.45
    return 0.55 * (0.5 - n_out_z) / 0.5


def _compute_occlusion_score(
    entry_point: np.ndarray,
    n_out: np.ndarray,
    rays: np.ndarray,
    solid_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    max_ray_dist: float,
) -> float:
    """Fraction of tabletop viewing rays occluded by the model or back-facing."""
    if not (np.all(np.isfinite(entry_point)) and np.all(np.isfinite(n_out))):
        return 0.0
    dots = rays @ n_out
    front_mask = dots > 0.0
    occluded = int(np.sum(~front_mask))
    if not np.any(front_mask):
        return 1.0

    front_rays = rays[front_mask]
    step = max(dx, max_ray_dist / 64.0, 1e-3)
    num_steps = min(math.ceil(max_ray_dist / step) + 1, 256)
    t_vals = (np.arange(num_steps, dtype=np.float64) + 1.0) * step
    t_vals = t_vals[t_vals <= max_ray_dist + 0.5 * step]
    if len(t_vals) == 0:
        return float(occluded / len(rays))
    p_start = entry_point + (2.0 * dx) * n_out
    pts = p_start[None, None, :] + t_vals[None, :, None] * front_rays[:, None, :]

    idx = np.rint((pts - origin[None, None, :]) / dx).astype(np.int64)
    nx, ny, nz = solid_mask.shape
    in_b = (
        (idx[:, :, 0] >= 0)
        & (idx[:, :, 0] < nx)
        & (idx[:, :, 1] >= 0)
        & (idx[:, :, 1] < ny)
        & (idx[:, :, 2] >= 0)
        & (idx[:, :, 2] < nz)
    )
    hits = np.zeros(idx.shape[:2], dtype=bool)
    if np.any(in_b):
        ib = idx[in_b]
        hits[in_b] = solid_mask[ib[:, 0], ib[:, 1], ib[:, 2]]
    occluded += int(np.sum(np.any(hits, axis=1)))
    return float(occluded / len(rays))


def _rasterize_preserved_parts_mask(
    preserved_meshes: Sequence[trimesh.Trimesh],
    shape: tuple[int, int, int],
    origin: np.ndarray,
    dx: float,
) -> np.ndarray | None:
    """Rasterize high-poly overlapping preserved parts into a 1-voxel-dilated boolean mask."""
    if not preserved_meshes:
        return None
    nx, ny, nz = shape
    combined = np.zeros(shape, dtype=bool)
    origin_xy = origin[:2]
    any_hit = False

    for p_mesh in preserved_meshes:
        try:
            solid = trimesh_to_manifold(p_mesh, label="preserved_highpoly")
        except GeometryError:
            continue
        bmin_z = float(p_mesh.bounds[0, 2])
        bmax_z = float(p_mesh.bounds[1, 2])
        k_lo = max(0, math.floor((bmin_z - origin[2]) / dx))
        k_hi = min(nz - 1, math.ceil((bmax_z - origin[2]) / dx))
        for k in range(k_lo, k_hi + 1):
            z_k = float(origin[2] + k * dx)
            if z_k < bmin_z or z_k > bmax_z:
                continue
            polys = solid.slice(z_k).to_polygons()
            if not polys:
                continue
            combined[:, :, k] |= _rasterize_polygons_scanline(polys, origin_xy, dx, nx, ny)
            any_hit = True

    if not any_hit:
        return None
    bbox = _compute_mask_bbox(combined)
    if bbox is None:
        return None
    x0, x1, y0, y1, z0, z1 = bbox
    x0p, x1p = max(0, x0 - 1), min(nx, x1 + 1)
    y0p, y1p = max(0, y0 - 1), min(ny, y1 + 1)
    z0p, z1p = max(0, z0 - 1), min(nz, z1 + 1)
    struct6 = ndi.generate_binary_structure(3, 1)
    combined[x0p:x1p, y0p:y1p, z0p:z1p] = ndi.binary_dilation(
        combined[x0p:x1p, y0p:y1p, z0p:z1p], structure=struct6
    )
    return combined


def _check_external_clearance(
    entry_point: np.ndarray,
    direction: np.ndarray,
    surface_normal: np.ndarray,
    radius: float,
    local_sagitta: float,
    check_dist: float,
    solid_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    disk_offsets: np.ndarray,
    preserved_solids: Sequence[tuple[m3d.Manifold, np.ndarray, np.ndarray]],
    preserved_mask: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Verify full cylinder disk is unobstructed outward along -direction."""
    if check_dist <= 0.0:
        return True, "ok"

    d = np.asarray(direction, dtype=np.float64)
    n_in = np.asarray(surface_normal, dtype=np.float64)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(n_in))):
        return False, "external_collision"
    d_norm = float(np.linalg.norm(d))
    if d_norm <= 1e-8:
        return False, "external_collision"
    d = d / d_norm
    cos_theta = max(float(np.clip(np.dot(d, n_in), -1.0, 1.0)), 1e-6)
    u, v = orthonormal_basis(d)
    p_offsets = disk_offsets[:, 0:1] * u[None, :] + disk_offsets[:, 1:2] * v[None, :]
    s_plane = -(p_offsets @ n_in) / cos_theta  # inward signed distance of tangent plane

    t_start = np.maximum(0.5 * dx, -s_plane + local_sagitta + 0.75 * dx)
    step = max(0.5 * dx, 1e-3)
    num_steps = min(math.ceil(check_dist / step) + 1, 5_000)
    t_vals = (np.arange(num_steps, dtype=np.float64) + 1.0) * step
    t_vals = t_vals[t_vals <= check_dist + 0.5 * step]
    if len(t_vals) == 0:
        return True, "ok"

    pts = (
        entry_point[None, None, :]
        - t_vals[:, None, None] * d[None, None, :]
        + p_offsets[None, :, :]
    )  # (T, R, 3)
    active = t_vals[:, None] >= t_start[None, :]
    if not np.any(active):
        return True, "ok"
    active_pts = pts[active]

    if np.any(_sample_bool_grid(solid_mask, active_pts, origin, dx)):
        return False, "external_collision"

    if preserved_mask is not None and np.any(
        _sample_bool_grid(preserved_mask, active_pts, origin, dx)
    ):
        return False, "preserved_part_collision"

    for solid, bmin, bmax in preserved_solids:
        in_box = np.all(
            (active_pts >= bmin[None, :] - 1e-3) & (active_pts <= bmax[None, :] + 1e-3),
            axis=1,
        )
        if not np.any(in_box):
            continue
        query_pts = np.ascontiguousarray(active_pts[in_box], dtype=np.float64)
        wn = np.asarray(solid.winding_number(query_pts), dtype=np.int64)
        if np.any(wn > 0):
            return False, "preserved_part_collision"

    return True, "ok"


def _sample_body_candidates(
    primary_body: trimesh.Trimesh,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    shell_thickness: float,
    radius: float,
    *,
    cav_edt_crop: np.ndarray | None = None,
    crop_offset: tuple[int, int, int] = (0, 0, 0),
    max_body_candidates: int = 3000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Deterministically sample candidate entry points on primary_body near cavity_mask."""
    if cav_edt_crop is None:
        cav_edt_crop, crop_offset, _ = _compute_cropped_cavity_edt(cavity_mask, dx)
    if cav_edt_crop.size == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            0.0,
            0.0,
            10.0,
        )

    z0 = crop_offset[2]
    cav_z_min = float(origin[2] + z0 * dx)
    cav_z_max = float(origin[2] + (z0 + cav_edt_crop.shape[2] - 1) * dx)
    cav_span = max(cav_z_max - cav_z_min, 10.0)

    verts = np.asarray(primary_body.vertices, dtype=np.float64)
    faces = np.asarray(primary_body.faces, dtype=np.int64)
    normals = np.asarray(primary_body.face_normals, dtype=np.float64)
    centers = np.asarray(primary_body.triangles_center, dtype=np.float64)
    areas = np.asarray(primary_body.area_faces, dtype=np.float64)

    z_lo = max(0.5, cav_z_min - max(2.5 * shell_thickness, 8.0))
    z_hi = cav_z_max + 2.0 * dx
    not_bottom = ~((centers[:, 2] <= 0.1) & (normals[:, 2] < -0.95))
    valid_face = (
        not_bottom
        & (areas > 1e-10)
        & (centers[:, 2] >= z_lo)
        & (centers[:, 2] <= z_hi)
    )
    if not np.any(valid_face):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            cav_z_min,
            cav_z_max,
            cav_span,
        )

    rng = np.random.default_rng(seed)

    def _stratified_sample(mask: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        f_idx = np.flatnonzero(mask)
        if len(f_idx) == 0 or count <= 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        w = areas[f_idx]
        w_sum = float(w.sum())
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        probs = w / w_sum
        chosen = rng.choice(f_idx, size=count, p=probs)
        r1 = np.sqrt(rng.random(count))
        r2 = rng.random(count)
        w0 = (1.0 - r1)[:, None]
        w1 = (r1 * (1.0 - r2))[:, None]
        w2 = (r1 * r2)[:, None]
        v0 = verts[faces[chosen, 0]]
        v1 = verts[faces[chosen, 1]]
        v2 = verts[faces[chosen, 2]]
        pts = w0 * v0 + w1 * v1 + w2 * v2
        ok = pts[:, 2] > 0.25
        return pts[ok], normals[chosen[ok]]

    z_split = cav_z_min + 0.40 * cav_span
    low_mask = valid_face & (centers[:, 2] <= z_split)
    high_mask = valid_face & (centers[:, 2] > z_split)

    # Single bounded batch draw (no unbounded retry loop)
    draw_cap = max(3200, int(max_body_candidates) * 2)
    n_low = round(draw_cap * 0.6875)
    n_high = max(0, draw_cap - n_low)
    p_low, n_low_arr = _stratified_sample(low_mask, n_low)
    p_high, n_high_arr = _stratified_sample(high_mask, n_high)
    non_empty_p = [p for p in (p_low, p_high) if len(p) > 0]
    non_empty_n = [n for n in (n_low_arr, n_high_arr) if len(n) > 0]
    if not non_empty_p:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            cav_z_min,
            cav_z_max,
            cav_span,
        )
    pts_all = np.vstack(non_empty_p)
    norms_all = np.vstack(non_empty_n)

    # Pre-filter by distance to cavity boundary via cKDTree (avoids full-grid 3D EDT)
    cav_bpts = _extract_cavity_boundary_points(cav_edt_crop, crop_offset, origin, dx)
    if len(cav_bpts) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            cav_z_min,
            cav_z_max,
            cav_span,
        )
    cav_tree = cKDTree(cav_bpts)
    max_wall_reach = max(4.0 * shell_thickness, 15.0)
    d_vals, _ = cav_tree.query(pts_all, k=1, distance_upper_bound=max_wall_reach)

    keep = np.isfinite(d_vals) & (d_vals <= max_wall_reach)
    pts_k = pts_all[keep]
    norms_k = norms_all[keep]
    d_k = d_vals[keep]
    if len(pts_k) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            cav_z_min,
            cav_z_max,
            cav_span,
        )

    # Deduplicate nearby samples into spatial buckets while reserving balanced capacity
    # for underside/low-facing faces and vertical/side walls, capped at max_body_candidates.
    cap = max(1, int(max_body_candidates))
    cell = max(2.0 * dx, 0.75 * radius)
    order = np.argsort(pts_k[:, 2] + 0.05 * d_k)
    seen: set[tuple[int, int, int]] = set()
    kept_down: list[int] = []
    kept_other: list[int] = []
    for i in order.tolist():
        key = (
            math.floor(pts_k[i, 0] / cell),
            math.floor(pts_k[i, 1] / cell),
            math.floor(pts_k[i, 2] / cell),
        )
        if key in seen:
            continue
        seen.add(key)
        if norms_k[i, 2] < -0.5:
            if len(kept_down) < cap:
                kept_down.append(i)
        else:
            if len(kept_other) < cap:
                kept_other.append(i)
        if len(kept_down) >= cap and len(kept_other) >= cap:
            break

    half = cap // 2
    sel_down = kept_down[:half]
    sel_other = kept_other[: cap - half]
    rem = cap - (len(sel_down) + len(sel_other))
    if rem > 0:
        if len(kept_down) > len(sel_down):
            extra = kept_down[len(sel_down) : len(sel_down) + rem]
            sel_down.extend(extra)
            rem -= len(extra)
        if rem > 0 and len(kept_other) > len(sel_other):
            extra = kept_other[len(sel_other) : len(sel_other) + rem]
            sel_other.extend(extra)

    kept_idx = sel_down + sel_other
    return pts_k[kept_idx], norms_k[kept_idx], cav_z_min, cav_z_max, cav_span


def _run_tier4_body_inconspicuous(
    primary_body: trimesh.Trimesh,
    preserved_parts: Sequence[trimesh.Trimesh],
    z_offset: float,
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    config: PipelineConfig,
    radius: float,
    disk_offsets: np.ndarray,
    targets: np.ndarray,
    placed: list[DrainHole],
    diag: PlacementDiagnostics,
    verbose: bool = False,
    *,
    cav_edt_crop: np.ndarray | None = None,
    crop_offset: tuple[int, int, int] = (0, 0, 0),
    progress: ProgressReporter | None = None,
    deadline: float | None = None,
) -> list[DrainHole]:
    """Tier 4: Cheap-first 5-phase search for inconspicuous, structurally safe body holes."""
    # Phase A: Vectorized surface pre-filter near cavity_mask
    if progress is not None:
        progress.stage_start(5, "Tier 4: Pre-filter", total=0)
    cand_pts, cand_face_norms, cav_z_min, _cav_z_max, cav_span = _sample_body_candidates(
        primary_body,
        cavity_mask,
        origin,
        dx,
        config.shell_thickness,
        radius,
        cav_edt_crop=cav_edt_crop,
        crop_offset=crop_offset,
        max_body_candidates=config.max_body_candidates,
        seed=42,
    )
    if progress is not None:
        progress.stage_done(f"{len(cand_pts)} candidates")
    if len(cand_pts) == 0:
        diag.reject("tier4_no_surface_candidates", 1, tier="tier4")
        return placed

    # Phase B: Bounded cKDTree smoothness / ridge filter (single ball query per candidate)
    verts = np.asarray(primary_body.vertices, dtype=np.float64)
    faces = np.asarray(primary_body.faces, dtype=np.int64)
    f_norms = np.asarray(primary_body.face_normals, dtype=np.float64)
    f_centers = np.asarray(primary_body.triangles_center, dtype=np.float64)
    f_areas = np.asarray(primary_body.area_faces, dtype=np.float64)
    total_area = float(f_areas.sum())
    if total_area > 0.0:
        rng = np.random.default_rng(123)
        if len(faces) <= 10_000:
            n_dense = 10_000
            chosen = rng.choice(len(faces), size=n_dense, p=f_areas / total_area)
            r1 = np.sqrt(rng.random(n_dense))
            r2 = rng.random(n_dense)
            dense_pts = (
                (1.0 - r1)[:, None] * verts[faces[chosen, 0]]
                + (r1 * (1.0 - r2))[:, None] * verts[faces[chosen, 1]]
                + (r1 * r2)[:, None] * verts[faces[chosen, 2]]
            )
            ref_pts = np.vstack([f_centers, dense_pts])
            ref_norms = np.vstack([f_norms, f_norms[chosen]])
        else:
            # Cap KDTree size on high-poly STLs so ball queries stay strictly bounded
            n_dense = 20_000
            chosen = rng.choice(len(faces), size=n_dense, p=f_areas / total_area)
            r1 = np.sqrt(rng.random(n_dense))
            r2 = rng.random(n_dense)
            ref_pts = (
                (1.0 - r1)[:, None] * verts[faces[chosen, 0]]
                + (r1 * (1.0 - r2))[:, None] * verts[faces[chosen, 1]]
                + (r1 * r2)[:, None] * verts[faces[chosen, 2]]
            )
            ref_norms = f_norms[chosen]
    else:
        ref_pts = f_centers[:20_000]
        ref_norms = f_norms[:20_000]
    surf_tree = cKDTree(ref_pts)

    patch_r = radius + config.edge_margin
    radius_sq = radius * radius
    phase_b_survivors: list[tuple[np.ndarray, np.ndarray, float, float]] = []

    if progress is not None:
        progress.stage_start(5, "Tier 4: Smoothness", total=len(cand_pts))

    for idx_p, (p, f_norm) in enumerate(zip(cand_pts, cand_face_norms, strict=True)):
        nbr_idx = surf_tree.query_ball_point(p, r=patch_r)
        if len(nbr_idx) < 3:
            diag.reject("tier4_sparse_patch", 1, tier="tier4")
        else:
            nbr_n = ref_norms[nbr_idx]
            mean_n = nbr_n.mean(axis=0)
            mean_norm = float(np.linalg.norm(mean_n))
            if mean_norm < 1e-6:
                diag.reject("tier4_sharp_ridge_or_detail", 1, tier="tier4")
            else:
                n_out = mean_n / mean_norm
                if float(np.dot(n_out, f_norm)) < 0.1:
                    diag.reject("tier4_sharp_ridge_or_detail", 1, tier="tier4")
                else:
                    dots = np.clip(nbr_n @ n_out, -1.0, 1.0)
                    rms_deg = float(np.sqrt(np.mean(np.degrees(np.arccos(dots)) ** 2)))
                    backfacing_frac = float(np.mean(dots < 0.25))
                    if rms_deg > 35.0 or backfacing_frac > 0.20:
                        diag.reject("tier4_sharp_ridge_or_detail", 1, tier="tier4")
                    else:
                        # Reuse neighborhood points to compute local curvature sagitta
                        rel = ref_pts[nbr_idx] - p[None, :]
                        rim_mask = np.sum(rel * rel, axis=1) <= radius_sq
                        if np.any(rim_mask):
                            local_sagitta = float(
                                min(2.0 * radius, np.max(np.abs(rel[rim_mask] @ n_out)))
                            )
                        else:
                            local_sagitta = 0.0
                        phase_b_survivors.append((p, n_out, rms_deg, local_sagitta))
        if progress is not None:
            progress.update(idx_p + 1, status=f"valid: {len(phase_b_survivors)}")

    if progress is not None:
        progress.stage_done(f"valid: {len(phase_b_survivors)}")

    if not phase_b_survivors:
        return placed

    # Prepare overlapping preserved parts for fast external clearance checks
    pad_ext = max(config.body_min_clearance, 10.0) + radius + 2.0 * dx
    prim_bmin = np.asarray(primary_body.bounds[0], dtype=np.float64) - pad_ext
    prim_bmax = np.asarray(primary_body.bounds[1], dtype=np.float64) + pad_ext
    preserved_solids: list[tuple[m3d.Manifold, np.ndarray, np.ndarray]] = []
    preserved_highpoly: list[trimesh.Trimesh] = []
    for p_part in preserved_parts:
        p_shift = p_part.copy()
        if z_offset != 0.0:
            p_shift.apply_translation([0.0, 0.0, -z_offset])
        pb_min = np.asarray(p_shift.bounds[0], dtype=np.float64)
        pb_max = np.asarray(p_shift.bounds[1], dtype=np.float64)
        if np.any(pb_max < prim_bmin) or np.any(pb_min > prim_bmax):
            continue
        if len(p_shift.faces) < 5_000:
            try:
                ps = trimesh_to_manifold(p_shift, label="preserved_clearance")
                preserved_solids.append((ps, pb_min, pb_max))
            except GeometryError:
                continue
        else:
            preserved_highpoly.append(p_shift)

    preserved_mask = (
        _rasterize_preserved_parts_mask(preserved_highpoly, solid_mask.shape, origin, dx)
        if preserved_highpoly
        else None
    )

    # Phase C: Generalized 3D drill & external clearance checks (no occlusion yet)
    min_cos = math.cos(math.radians(config.max_tilt_deg))
    target_tree = cKDTree(targets) if len(targets) > 0 else None
    front_xy = _FRONT_AXIS_VECTORS.get(config.front_axis)

    # Each entry: (fast_total_score, breach_z, hole, p, n_out, rms_deg)
    phase_c_survivors: list[tuple[float, float, DrainHole, np.ndarray, np.ndarray, float]] = []

    if progress is not None:
        progress.stage_start(5, "Tier 4: Drill check", total=len(phase_b_survivors))

    for idx_b, (p, n_out, rms_deg, local_sagitta) in enumerate(phase_b_survivors):
        if deadline is not None and (idx_b & 63) == 0 and time.monotonic() >= deadline:
            _log(
                f"WARNING: --search-timeout-s reached during Tier 4 Phase C after "
                f"{idx_b}/{len(phase_b_survivors)} candidates (valid={len(phase_c_survivors)}).",
                always=True,
            )
            break

        n_in = -n_out
        cand_dirs: list[np.ndarray] = [n_in]

        # Slightly downward-angled direction if cavity floor sits below p
        if p[2] > cav_z_min + dx and config.max_tilt_deg >= 10.0:
            tilt_rad = math.radians(min(18.0, 0.5 * config.max_tilt_deg))
            d_down = math.cos(tilt_rad) * n_in + np.array([0.0, 0.0, -math.sin(tilt_rad)])
            dn = float(np.linalg.norm(d_down))
            if dn > 1e-6:
                cand_dirs.append(d_down / dn)

        # Up to 3 nearest/lowest cavity targets inside tilt cone
        if target_tree is not None:
            k_q = min(12, len(targets))
            _, t_idxs = target_tree.query(p, k=k_q)
            t_arr = np.atleast_1d(t_idxs)
            steered: list[tuple[float, float, np.ndarray]] = []
            for ti in t_arr.tolist():
                vec = targets[ti] - p
                ln = float(np.linalg.norm(vec))
                if ln <= max(radius, 0.5):
                    continue
                d_vec = vec / ln
                cos_t = float(np.dot(d_vec, n_in))
                if cos_t >= min_cos and cos_t < 1.0 - 1e-3:
                    steered.append((-cos_t, float(targets[ti, 2]), d_vec))
            steered.sort(key=lambda item: (item[1], item[0]))
            for _, _, d_vec in steered[:3]:
                cand_dirs.append(d_vec)

        best_dir_score = -1.0
        best_dir_hole: DrainHole | None = None
        best_dir_breach_z = 1e9
        ext_fail_reason: str | None = None
        drill_fail_reasons: list[str] = []

        for d in cand_dirs:
            cos_t = float(np.clip(np.dot(d, n_in), -1.0, 1.0))
            theta_rad = math.acos(max(cos_t, 1e-6))
            req_overshoot = max(1.0, radius * math.tan(theta_rad) + local_sagitta + 1.0)
            hole, reason = evaluate_candidate_hole(
                entry_point=p,
                direction=d,
                surface_normal=n_in,
                radius=radius,
                kind="body_inconspicuous",
                solid_mask=solid_mask,
                cavity_mask=cavity_mask,
                origin=origin,
                dx=dx,
                edge_margin=config.edge_margin,
                min_hole_spacing=config.min_hole_spacing,
                max_tilt_deg=config.max_tilt_deg,
                placed_holes=placed,
                disk_offsets=disk_offsets,
                curved_entry_tolerance_mm=max(1.0 * dx, local_sagitta + 0.5 * dx),
                overshoot_out_override=req_overshoot,
            )
            if hole is None:
                drill_fail_reasons.append(reason)
                continue

            ext_dist = max(hole.overshoot_out, config.body_min_clearance)
            ok_ext, ext_reason = _check_external_clearance(
                entry_point=p,
                direction=hole.direction,
                surface_normal=n_in,
                radius=radius,
                local_sagitta=local_sagitta,
                check_dist=ext_dist,
                solid_mask=solid_mask,
                origin=origin,
                dx=dx,
                disk_offsets=disk_offsets,
                preserved_solids=preserved_solids,
                preserved_mask=preserved_mask,
            )
            if not ok_ext:
                if ext_fail_reason is None or ext_reason == "preserved_part_collision":
                    ext_fail_reason = ext_reason
                continue

            # Direction-dependent score terms only (s_occ/s_down/s_smooth/s_rear are constant for p)
            breach_z = float((hole.entry_point + hole.breach_distance * hole.direction)[2])
            dz = max(0.0, breach_z - cav_z_min)
            s_elev = math.exp(-3.0 * dz / cav_span)
            s_tilt = float(np.clip(1.0 - hole.tilt_deg / max(config.max_tilt_deg, 1.0), 0.0, 1.0))
            dir_score = 0.35 * s_elev + 0.05 * s_tilt
            if dir_score > best_dir_score:
                best_dir_score = dir_score
                best_dir_hole = hole
                best_dir_breach_z = breach_z

        if best_dir_hole is not None:
            s_down = _compute_downward_score(float(n_out[2]))
            s_smooth = float(np.clip(1.0 - rms_deg / 35.0, 0.0, 1.0))
            fast_base = best_dir_score + 0.25 * s_down + 0.15 * s_smooth
            if front_xy is not None:
                n_xy_len = math.hypot(float(n_out[0]), float(n_out[1]))
                if n_xy_len > 1e-6:
                    n_xy = np.array([n_out[0] / n_xy_len, n_out[1] / n_xy_len], dtype=np.float64)
                    s_rear = 0.5 * (1.0 - float(np.dot(n_xy, front_xy)))
                else:
                    s_rear = 0.5
                fast_total = 0.80 * fast_base + 0.20 * s_rear
            else:
                fast_total = fast_base
            phase_c_survivors.append((fast_total, best_dir_breach_z, best_dir_hole, p, n_out, rms_deg))
        elif ext_fail_reason is not None:
            diag.reject(f"tier4_{ext_fail_reason}", 1, tier="tier4")
        elif drill_fail_reasons:
            diag.reject(f"tier4_{drill_fail_reasons[0]}", 1, tier="tier4")

        if progress is not None:
            progress.update(idx_b + 1, status=f"valid: {len(phase_c_survivors)}")

    if progress is not None:
        progress.stage_done(f"valid: {len(phase_c_survivors)}")

    if not phase_c_survivors:
        return placed

    # Phase D: Lazy 24-ray tabletop occlusion scoring on valid survivors only
    phase_c_survivors.sort(key=lambda item: (-item[0], item[1]))
    if len(phase_c_survivors) > 600:
        top_part = phase_c_survivors[:450]
        rest = phase_c_survivors[450:]
        stride_idx = np.linspace(0, len(rest) - 1, 150, dtype=np.int64)
        phase_d_pool = top_part + [rest[int(i)] for i in stride_idx]
    else:
        phase_d_pool = phase_c_survivors

    occ_rays = _build_tabletop_occlusion_rays(24)
    max_bbox_dim = float(np.max(primary_body.extents))
    max_ray_dist = max(10.0, 0.5 * max_bbox_dim)
    scored_candidates: list[tuple[float, float, DrainHole]] = []

    if progress is not None:
        progress.stage_start(5, "Tier 4: Occlusion score", total=len(phase_d_pool))

    for idx_d, (_, breach_z, hole, p, n_out, rms_deg) in enumerate(phase_d_pool):
        if deadline is not None and (idx_d & 63) == 0 and time.monotonic() >= deadline:
            _log(
                f"WARNING: --search-timeout-s reached during Tier 4 Phase D after "
                f"{idx_d}/{len(phase_d_pool)} candidates.",
                always=True,
            )
            break

        s_occ = _compute_occlusion_score(
            p, n_out, occ_rays, solid_mask, origin, dx, max_ray_dist
        )
        dz = max(0.0, breach_z - cav_z_min)
        s_elev = math.exp(-3.0 * dz / cav_span)
        s_down = _compute_downward_score(float(n_out[2]))
        s_smooth = float(np.clip(1.0 - rms_deg / 35.0, 0.0, 1.0))
        s_tilt = float(np.clip(1.0 - hole.tilt_deg / max(config.max_tilt_deg, 1.0), 0.0, 1.0))
        base = (
            0.35 * s_elev
            + 0.25 * s_down
            + 0.20 * s_occ
            + 0.15 * s_smooth
            + 0.05 * s_tilt
        )
        if front_xy is not None:
            n_xy_len = math.hypot(float(n_out[0]), float(n_out[1]))
            if n_xy_len > 1e-6:
                n_xy = np.array([n_out[0] / n_xy_len, n_out[1] / n_xy_len], dtype=np.float64)
                s_rear = 0.5 * (1.0 - float(np.dot(n_xy, front_xy)))
            else:
                s_rear = 0.5
            total = 0.80 * base + 0.20 * s_rear
            rear_val: float | None = round(s_rear, 4)
        else:
            total = base
            rear_val = None

        scored_hole = DrainHole(
            entry_point=hole.entry_point,
            direction=hole.direction,
            surface_normal=hole.surface_normal,
            radius=hole.radius,
            drill_length=hole.drill_length,
            overshoot_out=hole.overshoot_out,
            kind="body_inconspicuous",
            breach_distance=hole.breach_distance,
            score_breakdown={
                "elev": round(s_elev, 4),
                "down": round(s_down, 4),
                "occ": round(s_occ, 4),
                "smooth": round(s_smooth, 4),
                "tilt": round(s_tilt, 4),
                "rear": rear_val,
                "total": round(total, 4),
            },
        )
        scored_candidates.append((total, breach_z, scored_hole))
        if progress is not None:
            progress.update(idx_d + 1)

    if progress is not None:
        progress.stage_done(f"{len(scored_candidates)} scored")

    if not scored_candidates:
        return placed

    # Phase E: Finite deterministic greedy multi-hole packing
    scored_candidates.sort(
        key=lambda item: (
            -item[0],
            item[1],
            float(item[2].entry_point[0]),
            float(item[2].entry_point[1]),
            float(item[2].entry_point[2]),
        )
    )

    for score_val, _, cand in scored_candidates:
        if len(placed) >= config.num_holes:
            break
        if any(cylinder_clearance_3d(cand, p) < config.min_hole_spacing for p in placed):
            diag.reject("tier4_spacing_conflict", 1, tier="tier4")
            continue
        placed.append(cand)
        diag.tier_counts["body_inconspicuous"] += 1
        _log(
            f"Stage 5 (Tier 4): Placed body_inconspicuous hole score={score_val:.3f} "
            f"breakdown={cand.score_breakdown}",
            verbose=verbose,
            always=False,
        )

    return placed


def _build_placement_recommendations(
    diag: PlacementDiagnostics,
    config: PipelineConfig,
    placed_count: int,
) -> list[str]:
    """Generate actionable, bottleneck-driven CLI remediation hints."""
    recs: list[str] = []
    rs = diag.rejection_stats

    if rs.cavity_too_narrow > 0:
        max_dia = diag.max_cavity_inscribed_diameter_mm
        dia_str = f"{max_dia:.2f} mm" if max_dia is not None else "smaller than requested"
        recs.append(
            f"Reduce --hole-diameter below {dia_str} (currently {config.hole_diameter:.2f} mm) "
            f"or reduce --shell-thickness (currently {config.shell_thickness:.2f} mm)."
        )
        return recs

    if placed_count > 0 and rs.spacing_conflict > 0:
        recs.append(
            f"Only {placed_count}/{config.num_holes} hole(s) fit with "
            f"--min-hole-spacing {config.min_hole_spacing:.2f} mm; reduce --num-holes "
            f"(e.g. {placed_count}) or lower --min-hole-spacing."
        )

    # Focus on the highest active tier's bottlenecks when available
    tier_key = "tier4" if config.explore_body else ("tier3" if config.allow_angled_fallback else "tier1")
    focus_stats = diag.tier_rejection_stats.get(tier_key, rs)
    dominant = focus_stats.dominant_reason() if focus_stats.total() > 0 else rs.dominant_reason()
    if dominant is None:
        return recs

    if dominant in ("external_clearance_blocked", "preserved_part_collision"):
        recs.append(
            f"Lower --body-min-clearance (currently {config.body_min_clearance:.2f} mm) or "
            "reduce --hole-diameter to clear surrounding geometry/obstacles."
        )
    elif dominant == "ridge_or_curvature_rejected":
        recs.append(
            f"Reduce --hole-diameter (currently {config.hole_diameter:.2f} mm) or "
            f"--edge-margin (currently {config.edge_margin:.2f} mm) so patches fit flatter regions."
        )
    elif dominant == "spacing_conflict" and not recs:
        recs.append(
            f"Lower --min-hole-spacing (currently {config.min_hole_spacing:.2f} mm) or "
            "reduce --num-holes."
        )
    elif dominant in ("no_full_disk_breach", "far_wall_blowout"):
        recs.append(
            f"Reduce --hole-diameter (currently {config.hole_diameter:.2f} mm) or "
            f"--shell-thickness (currently {config.shell_thickness:.2f} mm) for a wider cavity breach."
        )
    elif dominant == "rim_or_margin_rejected":
        recs.append(
            f"Lower --edge-margin (currently {config.edge_margin:.2f} mm), "
            f"raise --max-tilt-deg (currently {config.max_tilt_deg:.1f}), or reduce --hole-diameter."
        )
    elif dominant == "air_gap_before_cavity":
        recs.append(
            "An air gap blocks entry before the cavity; increase --max-tilt-deg or enable "
            "--allow-angled-fallback / --explore-body."
        )
    elif dominant == "no_surface_candidates":
        recs.append(
            f"No exterior surface patch lies within reach of the cavity; try smaller "
            f"--shell-thickness (currently {config.shell_thickness:.2f} mm)."
        )
    return recs


def _make_failure_diagnostics(
    diag: PlacementDiagnostics,
    config: PipelineConfig,
    placed_count: int,
) -> dict[str, object]:
    """Structured exit-2 diagnostics payload for JSON reporting and error context."""
    return {
        "placed": placed_count,
        "requested": config.num_holes,
        "tier_counts": dict(diag.tier_counts),
        "rejection_counts": dict(diag.rejection_counts),
        "rejection_stats": diag.rejection_stats.to_dict(),
        "tier_rejection_stats": {k: v.to_dict() for k, v in diag.tier_rejection_stats.items()},
        "max_cavity_inscribed_diameter_mm": diag.max_cavity_inscribed_diameter_mm,
        "pedestal_height_mm": diag.pedestal_height_mm,
        "recommendations": _build_placement_recommendations(diag, config, placed_count),
        "allow_angled_fallback": bool(config.allow_angled_fallback),
        "explore_body": bool(config.explore_body),
    }


def _format_rejection_summary(diag: PlacementDiagnostics, limit: int = 6) -> str:
    items = diag.rejection_stats.non_zero_sorted(limit=limit)
    if items:
        return ", ".join(f"{k}={v}" for k, v in items)
    return "none recorded"


def plan_drain_holes(
    outer_m: m3d.Manifold,
    solid_mask: np.ndarray,
    cavity_mask: np.ndarray,
    origin: np.ndarray,
    dx: float,
    pad: int,
    model_height: float,
    config: PipelineConfig,
    *,
    primary_body: trimesh.Trimesh | None = None,
    preserved_parts: Sequence[trimesh.Trimesh] = (),
    z_offset: float = 0.0,
    progress: ProgressReporter | None = None,
) -> tuple[list[DrainHole], PlacementDiagnostics]:
    """Run strict four-tier drain-hole placement honoring fallback flags."""
    radius = 0.5 * config.hole_diameter
    disk_offsets = _make_disk_offsets(radius)
    bottom_slice = solid_mask[:, :, pad]
    bottom_dist_2d = ndi.distance_transform_edt(bottom_slice, sampling=(dx, dx))
    diag = PlacementDiagnostics()
    deadline = (
        (time.monotonic() + config.search_timeout_s)
        if config.search_timeout_s > 0.0
        else None
    )

    # Tier 1: Straight vertical bottom holes (always runs first)
    placed = _run_tier1_bottom_vertical(
        solid_mask,
        cavity_mask,
        origin,
        dx,
        pad,
        config,
        radius,
        disk_offsets,
        bottom_dist_2d,
        diag,
        progress=progress,
    )
    if len(placed) == config.num_holes:
        return placed, diag

    # Fast-fail cavity inscribed-sphere check before entering expensive Tiers 2-4
    cav_edt_crop, crop_offset, max_cavity_radius_mm = _compute_cropped_cavity_edt(cavity_mask, dx)
    max_cavity_dia = 2.0 * max_cavity_radius_mm
    diag.max_cavity_inscribed_diameter_mm = round(max_cavity_dia, 4)

    if max_cavity_dia < config.hole_diameter:
        diag.reject("cavity_too_narrow", 1, tier="preflight")
        if config.allow_angled_fallback or config.explore_body:
            recs = _build_placement_recommendations(diag, config, len(placed))
            msg = (
                f"Only {len(placed)}/{config.num_holes} drain hole(s) fit: cavity_too_narrow — "
                f"maximum inscribed cavity diameter is {max_cavity_dia:.2f} mm, which cannot fit "
                f"--hole-diameter {config.hole_diameter:.2f} mm. "
                f"No output file was written. Recommendation: {' '.join(recs)}"
            )
            raise InsufficientHolePlacementError(
                msg,
                diagnostics=_make_failure_diagnostics(diag, config, len(placed)),
            )

    # Refuse fallback unless explicitly requested (--explore-body implies --allow-angled-fallback)
    if not config.allow_angled_fallback and not config.explore_body:
        reasons_str = _format_rejection_summary(diag)
        recs = _build_placement_recommendations(diag, config, len(placed))
        rec_str = f" Recommendation: {' '.join(recs)}" if recs else ""
        extra_hint = (
            " (If pedestal/bottom cannot reach the cavity at all, also consider --explore-body.)"
            if len(placed) == 0
            else ""
        )
        msg = (
            f"Only {len(placed)}/{config.num_holes} straight vertical bottom drain hole(s) "
            f"fit safely on Z=0 (rejection summary: {reasons_str}). "
            "No output file was written. "
            "Re-run with --allow-angled-fallback to enable tilted bottom and pedestal side-wall holes."
            f"{extra_hint}{rec_str}"
        )
        raise InsufficientHolePlacementError(
            msg,
            diagnostics=_make_failure_diagnostics(diag, config, len(placed)),
        )

    targets = _low_cavity_target_points(
        cavity_mask,
        origin,
        dx,
        radius,
        cav_edt_crop=cav_edt_crop,
        crop_offset=crop_offset,
    )

    # Tier 2: Tilted bottom holes
    if len(placed) < config.num_holes:
        placed = _run_tier2_bottom_tilted(
            solid_mask,
            cavity_mask,
            origin,
            dx,
            pad,
            config,
            radius,
            disk_offsets,
            bottom_dist_2d,
            targets,
            placed,
            diag,
            progress=progress,
            deadline=deadline,
        )

    # Tier 3: Pedestal side-wall holes
    if len(placed) < config.num_holes:
        placed = _run_tier3_side_wall(
            outer_m,
            solid_mask,
            cavity_mask,
            origin,
            dx,
            model_height,
            config,
            radius,
            disk_offsets,
            targets,
            placed,
            diag,
            verbose=config.verbose,
            progress=progress,
            deadline=deadline,
        )

    if len(placed) < config.num_holes and not config.explore_body:
        reasons_str = _format_rejection_summary(diag)
        tc = diag.tier_counts
        recs = _build_placement_recommendations(diag, config, len(placed))
        rec_str = f" Recommendation: {' '.join(recs)}" if recs else ""
        msg = (
            f"Only {len(placed)}/{config.num_holes} safe drain hole(s) fit with "
            f"--allow-angled-fallback (bottom_vertical={tc['bottom_vertical']}, "
            f"bottom_tilted={tc['bottom_tilted']}, side_wall={tc['side_wall']}; "
            f"rejection summary: {reasons_str}). No output file was written. "
            "Re-run with --explore-body to search inconspicuous spots on the model body."
            f"{rec_str}"
        )
        raise InsufficientHolePlacementError(
            msg,
            diagnostics=_make_failure_diagnostics(diag, config, len(placed)),
        )

    # Tier 4: Inconspicuous body holes (only when --explore-body)
    if len(placed) < config.num_holes and config.explore_body:
        if primary_body is None:
            raise GeometryError("primary_body mesh is required for Tier 4 --explore-body search.")
        placed = _run_tier4_body_inconspicuous(
            primary_body=primary_body,
            preserved_parts=preserved_parts,
            z_offset=z_offset,
            solid_mask=solid_mask,
            cavity_mask=cavity_mask,
            origin=origin,
            dx=dx,
            config=config,
            radius=radius,
            disk_offsets=disk_offsets,
            targets=targets,
            placed=placed,
            diag=diag,
            verbose=config.verbose,
            cav_edt_crop=cav_edt_crop,
            crop_offset=crop_offset,
            progress=progress,
            deadline=deadline,
        )

    if len(placed) < config.num_holes:
        reasons_str = _format_rejection_summary(diag)
        tc = diag.tier_counts
        recs = _build_placement_recommendations(diag, config, len(placed))
        rec_str = f" Recommendation: {' '.join(recs)}" if recs else ""
        msg = (
            f"Only {len(placed)}/{config.num_holes} safe drain hole(s) fit even with "
            f"--explore-body (bottom_vertical={tc['bottom_vertical']}, "
            f"bottom_tilted={tc['bottom_tilted']}, side_wall={tc['side_wall']}, "
            f"body_inconspicuous={tc['body_inconspicuous']}; "
            f"rejection summary: {reasons_str}). No output file was written.{rec_str}"
        )
        raise InsufficientHolePlacementError(
            msg,
            diagnostics=_make_failure_diagnostics(diag, config, len(placed)),
        )

    return placed, diag


# ---------------------------------------------------------------------------
# Stage 6 & 7: Exact CSG Booleans, Audit & Atomic Export
# ---------------------------------------------------------------------------


def execute_csg_and_audit(
    outer_m: m3d.Manifold,
    cavity_m: m3d.Manifold,
    holes: Sequence[DrainHole],
    preserved_parts: Sequence[trimesh.Trimesh],
    z_offset: float,
    original_total_volume: float,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, dict[str, object]]:
    """Perform exact CSG hollowing and hole punching, assert breach & topology."""
    hollowed_m = outer_m - cavity_m
    if hollowed_m.status() != m3d.Error.NoError:
        raise GeometryError(f"Hollowing boolean failed: {hollowed_m.status()}")

    hollowed_mesh = manifold_to_trimesh(hollowed_m, label="hollowed")
    if not hollowed_mesh.is_watertight or not hollowed_mesh.is_winding_consistent:
        raise GeometryError("Hollowed primary body failed watertight/winding audit.")
    hollowed_shells = len(hollowed_mesh.split(only_watertight=False, repair=False))
    if hollowed_shells != 2:
        raise GeometryError(
            f"Expected exactly 2 shells (1 outer + 1 inner cavity) after hollowing, "
            f"got {hollowed_shells}."
        )

    hole_manifolds: list[m3d.Manifold] = []
    per_hole_breach_vol: list[float] = []
    for idx, hole in enumerate(holes):
        hm = make_hole_manifold(hole, segments=64)
        inter_vol = float((cavity_m ^ hm).volume())
        if inter_vol <= 0.0:
            raise GeometryError(
                f"Drain hole #{idx + 1} ({hole.kind}) failed exact CSG cavity breach check "
                f"(intersection volume={inter_vol:.6f} mm^3)."
            )
        per_hole_breach_vol.append(round(inter_vol, 4))
        hole_manifolds.append(hm)

    if len(hole_manifolds) == 1:
        drill_union = hole_manifolds[0]
    else:
        drill_union = m3d.Manifold.batch_boolean(hole_manifolds, m3d.OpType.Add)

    punched_m = hollowed_m - drill_union
    if punched_m.status() != m3d.Error.NoError:
        raise GeometryError(f"Drain-hole boolean subtraction failed: {punched_m.status()}")

    punched_mesh = manifold_to_trimesh(punched_m, label="punched")
    if not punched_mesh.is_watertight or not punched_mesh.is_winding_consistent:
        raise GeometryError("Punched primary body failed watertight/winding audit.")
    punched_shells = len(punched_mesh.split(only_watertight=False, repair=False))
    if punched_shells != 1:
        raise GeometryError(
            f"Expected exactly 1 shell (zero enclosed voids) after hole punching, "
            f"got {punched_shells}."
        )

    # Restore original Z offset before concatenating untouched preserved parts
    if z_offset != 0.0:
        punched_mesh.apply_translation([0.0, 0.0, z_offset])

    if preserved_parts:
        final_mesh = trimesh.util.concatenate([punched_mesh, *preserved_parts])
    else:
        final_mesh = punched_mesh

    if not final_mesh.is_watertight or not final_mesh.is_winding_consistent:
        raise GeometryError("Final assembled mesh failed watertight/winding audit.")

    preserved_vol = float(sum(float(p.volume) for p in preserved_parts))
    hollowed_total_vol = float(hollowed_mesh.volume) + preserved_vol
    final_total_vol = float(final_mesh.volume)
    if final_total_vol >= original_total_volume:
        raise GeometryError(
            f"Final volume ({final_total_vol:.2f} mm^3) is not smaller than input volume "
            f"({original_total_volume:.2f} mm^3)."
        )

    saved_pct = 100.0 * (original_total_volume - final_total_vol) / original_total_volume
    audit = {
        "hollowed_shell_count": hollowed_shells,
        "punched_shell_count": punched_shells,
        "per_hole_breach_intersection_mm3": per_hole_breach_vol,
        "original_volume_cm3": round(original_total_volume / 1000.0, 4),
        "hollowed_volume_cm3": round(hollowed_total_vol / 1000.0, 4),
        "final_volume_cm3": round(final_total_vol / 1000.0, 4),
        "material_saved_pct": round(saved_pct, 2),
        "preserved_parts_count": len(preserved_parts),
        "preserved_volume_cm3": round(preserved_vol / 1000.0, 4),
        "final_watertight": bool(final_mesh.is_watertight),
        "final_winding_consistent": bool(final_mesh.is_winding_consistent),
    }
    _log(
        f"Stage 6/7: CSG complete. Shells {hollowed_shells} -> {punched_shells}. "
        f"Volume {audit['original_volume_cm3']:.3f} -> {audit['final_volume_cm3']:.3f} cm^3 "
        f"({saved_pct:.1f}% saved).",
        verbose=verbose,
        always=False,
    )
    return final_mesh, audit


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes to target_path atomically via temp file + os.replace()."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_stl_atomic(mesh: trimesh.Trimesh, output_path: Path) -> None:
    """Export mesh as binary STL atomically."""
    stl_bytes = trimesh.exchange.stl.export_stl(mesh)
    _atomic_write_bytes(output_path, stl_bytes)


def write_report_json_atomic(report: dict[str, object], report_path: Path) -> None:
    """Write structured JSON report atomically."""
    payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(report_path, payload)


# ---------------------------------------------------------------------------
# Summary Printer & CLI Argument Parsing
# ---------------------------------------------------------------------------


def _print_summary(report: dict[str, object]) -> None:
    print(f"Hollowed & punched: {report['input_path']} -> {report['output_path']}")
    repair_info = report.get("repair")
    if isinstance(repair_info, dict) and repair_info.get("repaired"):
        print(
            f"  Repair:           {repair_info['tier_used']} "
            f"(p95_dev={repair_info['p95_surface_deviation_mm']:.3f} mm, "
            f"coverage={repair_info['coverage_pct']:.2f}%, "
            f"{repair_info['elapsed_s']:.2f}s)"
        )
    print(
        f"  Voxel pitch:      {report['voxel_size_mm']:.4f} mm "
        f"({report['voxel_shape'][0]}x{report['voxel_shape'][1]}x{report['voxel_shape'][2]})"
    )
    print(
        f"  Volume (cm^3):    {report['original_volume_cm3']:.3f} orig -> "
        f"{report['hollowed_volume_cm3']:.3f} hollowed -> "
        f"{report['final_volume_cm3']:.3f} final "
        f"({report['material_saved_pct']:.1f}% saved)"
    )
    print(
        f"  Components:       {report['input_components']} total, "
        f"{report['preserved_parts_count']} preserved solid"
    )
    if report.get("pedestal_height_mm") is not None:
        print(
            f"  Pedestal height:  {report['pedestal_height_mm']:.2f} mm "
            f"({report.get('pedestal_height_source')})"
        )
    print(
        f"  Shell audit:      {report['hollowed_shell_count']} -> {report['punched_shell_count']} "
        f"(watertight={report['final_watertight']})"
    )
    holes = report["holes"]
    print(f"  Drain holes ({len(holes)}):")
    print("    #  kind                entry (x, y, z) mm          tilt_deg  drill_mm  breach_z_mm  score")
    for h in holes:
        ex, ey, ez = h["entry_xyz"]
        sb = h.get("score_breakdown")
        score_str = f"{sb['total']:.3f}" if isinstance(sb, dict) and "total" in sb else "-"
        print(
            f"    {h['index']:<2d} {h['kind']:<19s} "
            f"({ex:7.2f}, {ey:7.2f}, {ez:7.2f})  "
            f"{h['tilt_deg']:8.2f}  {h['drill_length_mm']:8.2f}  {h['breach_z_mm']:11.2f}  {score_str}"
        )


def default_output_path(input_path: Path) -> Path:
    """Return the default output STL path (``<stem>_hollowed.stl`` next to ``input_path``)."""
    return input_path.with_name(f"{input_path.stem}_hollowed.stl")


def parse_args(argv: Sequence[str] | None = None) -> PipelineConfig:
    """Parse and validate CLI arguments."""
    parser = _HollowArgumentParser(
        prog="hollow_and_punch.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Hollow a watertight Z-up 3D-printable STL into a single drainable cavity "
            "and punch straight cylindrical drain holes."
        ),
        epilog=(
            "Exit codes:\n"
            "  0  Success — model hollowed, drain holes punched, watertight STL written.\n"
            "  1  Input/validation/repair/runtime error.\n"
            "  2  Insufficient valid drain-hole placements.\n"
            "  3  Model does not need hollowing; exited early without writing STL (pass --override-check to force)."
        ),
    )
    parser.add_argument("input", type=Path, help="Input watertight STL path (mm, Z-up).")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output binary STL path (default: <stem>_hollowed.stl next to input STL).",
    )
    parser.add_argument(
        "--shell-thickness", type=float, default=2.0, help="Target shell wall thickness (> 0 mm)."
    )
    parser.add_argument(
        "--num-holes", type=int, default=2, help="Number of drain holes to punch (>= 1)."
    )
    parser.add_argument(
        "--hole-diameter", type=float, default=3.0, help="Drain hole diameter (> 0 mm)."
    )
    parser.add_argument(
        "--allow-angled-fallback",
        action="store_true",
        help="Allow tilted bottom and pedestal side-wall fallback holes.",
    )
    parser.add_argument(
        "--explore-body",
        action="store_true",
        help=(
            "Enable Tier 4 inconspicuous body drain-hole search when bottom/pedestal "
            "cannot satisfy --num-holes (implies --allow-angled-fallback)."
        ),
    )
    parser.add_argument(
        "--front-axis",
        choices=("none", "+x", "-x", "+y", "-y"),
        default="none",
        help="Optional front orientation hint for rear-facing bonus in --explore-body.",
    )
    parser.add_argument(
        "--body-min-clearance",
        type=float,
        default=2.0,
        help="Minimum unobstructed external clearance in front of body holes (default: 2.0 mm).",
    )
    parser.add_argument(
        "--max-tilt-deg",
        type=float,
        default=40.0,
        help="Maximum tilt angle from local inward surface normal (default: 40.0 deg).",
    )
    parser.add_argument(
        "--pedestal-height",
        type=float,
        default=None,
        help="Manual override for pedestal side-wall height zone (mm).",
    )
    parser.add_argument(
        "--closing-radius",
        type=float,
        default=None,
        help="Crevice closing radius in mm (0 disables; default: max(1.5, min(t, d/2))).",
    )
    parser.add_argument(
        "--edge-margin",
        type=float,
        default=None,
        help="Minimum solid rim margin in mm (default: max(shell_thickness, 1.5)).",
    )
    parser.add_argument(
        "--min-hole-spacing",
        type=float,
        default=None,
        help="Minimum 3D solid web between holes in mm (default: max(shell_thickness, 2.0)).",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Manual voxel pitch override in mm.",
    )
    parser.add_argument(
        "--max-voxels",
        type=int,
        default=40_000_000,
        help="Total voxel budget for RAM protection (default: 40000000).",
    )
    parser.add_argument(
        "--smooth-iterations",
        type=int,
        default=3,
        help="Taubin smoothing passes on extracted inner cavity (default: 3).",
    )
    parser.add_argument(
        "--repair-mode",
        choices=("auto", "local", "off"),
        default="auto",
        help="Automatic mesh repair mode: auto (3-tier cascade), local (Tier 0+1), or off.",
    )
    parser.add_argument(
        "--save-repaired",
        type=Path,
        default=None,
        help="Optional path to save the repaired pre-hollow STL when repair runs.",
    )
    parser.add_argument(
        "--override-check",
        action="store_true",
        help="Force hollowing even when the necessity check recommends printing solid.",
    )
    parser.add_argument(
        "--min-savings-ml",
        type=float,
        default=15.0,
        help="Minimum removable cavity volume (mL) for resin_savings trigger (default: 15.0).",
    )
    parser.add_argument(
        "--min-savings-pct",
        type=float,
        default=15.0,
        help="Minimum volume reduction %% for resin_savings trigger (default: 15.0).",
    )
    parser.add_argument(
        "--min-solid-diameter-mm",
        type=float,
        default=22.0,
        help="Max inscribed solid diameter (mm) for thick_solid_core trigger (default: 22.0).",
    )
    parser.add_argument(
        "--min-peel-area-cm2",
        type=float,
        default=15.0,
        help="Peak solid XY slice area (cm^2) for peel_force_area trigger (default: 15.0).",
    )
    parser.add_argument(
        "--min-viable-cavity-ml",
        type=float,
        default=5.0,
        help="Hard floor (mL) below which hollowing is never recommended (default: 5.0).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Write structured JSON statistics report to this path.",
    )
    parser.add_argument(
        "--max-body-candidates",
        type=int,
        default=3000,
        help="Maximum surface candidates evaluated in Tier 4 --explore-body (default: 3000).",
    )
    parser.add_argument(
        "--search-timeout-s",
        type=float,
        default=0.0,
        help="Optional per-search time budget in seconds for Tiers 2-4 (0 = disabled).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Silence CLI progress bars/snapshots on stderr.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable detailed stage logging.")

    # Allow negative axis tokens like `--front-axis -y` / `--front-axis -x`
    # without argparse treating them as unknown short flags.
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized_argv: list[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--front-axis" and i + 1 < len(raw_argv) and raw_argv[i + 1] in ("-x", "-y"):
            normalized_argv.append(f"--front-axis={raw_argv[i + 1]}")
            i += 2
            continue
        normalized_argv.append(tok)
        i += 1

    args = parser.parse_args(normalized_argv)

    if args.shell_thickness <= 0.0:
        raise InputValidationError("--shell-thickness must be > 0.")
    if args.num_holes < 1:
        raise InputValidationError("--num-holes must be >= 1.")
    if args.hole_diameter <= 0.0:
        raise InputValidationError("--hole-diameter must be > 0.")
    if not (0.0 <= args.max_tilt_deg < 85.0):
        raise InputValidationError("--max-tilt-deg must be in [0, 85).")
    if args.body_min_clearance < 0.0:
        raise InputValidationError("--body-min-clearance must be >= 0.")
    if args.pedestal_height is not None and args.pedestal_height <= 0.0:
        raise InputValidationError("--pedestal-height must be > 0.")
    if args.voxel_size is not None and args.voxel_size <= 0.0:
        raise InputValidationError("--voxel-size must be > 0.")
    if args.max_voxels < 1000:
        raise InputValidationError("--max-voxels must be >= 1000.")
    if args.smooth_iterations < 0:
        raise InputValidationError("--smooth-iterations must be >= 0.")
    if args.min_savings_ml < 0.0:
        raise InputValidationError("--min-savings-ml must be >= 0.")
    if not (0.0 <= args.min_savings_pct <= 100.0):
        raise InputValidationError("--min-savings-pct must be in [0, 100].")
    if args.min_solid_diameter_mm < 0.0:
        raise InputValidationError("--min-solid-diameter-mm must be >= 0.")
    if args.min_peel_area_cm2 < 0.0:
        raise InputValidationError("--min-peel-area-cm2 must be >= 0.")
    if args.min_viable_cavity_ml < 0.0:
        raise InputValidationError("--min-viable-cavity-ml must be >= 0.")
    if args.max_body_candidates < 1:
        raise InputValidationError("--max-body-candidates must be >= 1.")
    if args.search_timeout_s < 0.0:
        raise InputValidationError("--search-timeout-s must be >= 0.")

    closing_radius = (
        max(1.5, min(args.shell_thickness, 0.5 * args.hole_diameter))
        if args.closing_radius is None
        else args.closing_radius
    )
    if closing_radius < 0.0:
        raise InputValidationError("--closing-radius must be >= 0.")

    edge_margin = max(args.shell_thickness, 1.5) if args.edge_margin is None else args.edge_margin
    if edge_margin < 0.0:
        raise InputValidationError("--edge-margin must be >= 0.")

    min_hole_spacing = (
        max(args.shell_thickness, 2.0)
        if args.min_hole_spacing is None
        else args.min_hole_spacing
    )
    if min_hole_spacing < 0.0:
        raise InputValidationError("--min-hole-spacing must be >= 0.")

    output_path = args.output if args.output is not None else default_output_path(args.input)

    return PipelineConfig(
        input_path=args.input,
        output_path=output_path,
        shell_thickness=args.shell_thickness,
        num_holes=args.num_holes,
        hole_diameter=args.hole_diameter,
        allow_angled_fallback=args.allow_angled_fallback or args.explore_body,
        explore_body=args.explore_body,
        front_axis=args.front_axis,
        body_min_clearance=args.body_min_clearance,
        max_tilt_deg=args.max_tilt_deg,
        pedestal_height=args.pedestal_height,
        closing_radius=closing_radius,
        edge_margin=edge_margin,
        min_hole_spacing=min_hole_spacing,
        voxel_size=args.voxel_size,
        max_voxels=args.max_voxels,
        smooth_iterations=args.smooth_iterations,
        repair_mode=args.repair_mode,
        save_repaired=args.save_repaired,
        override_check=args.override_check,
        min_savings_ml=args.min_savings_ml,
        min_savings_pct=args.min_savings_pct,
        min_solid_diameter_mm=args.min_solid_diameter_mm,
        min_peel_area_cm2=args.min_peel_area_cm2,
        min_viable_cavity_ml=args.min_viable_cavity_ml,
        report_json=args.report_json,
        max_body_candidates=args.max_body_candidates,
        search_timeout_s=args.search_timeout_s,
        no_progress=args.no_progress,
        verbose=args.verbose,
    )


def run_pipeline(config: PipelineConfig) -> dict[str, object]:
    """Execute the full hollow-and-punch pipeline and return structured report dict."""
    global _ACTIVE_PROGRESS
    timings: dict[str, float] = {}
    t_total = time.perf_counter()
    progress = ProgressReporter(enabled=not config.no_progress, stream=sys.stderr)
    _ACTIVE_PROGRESS = progress

    try:
        # Stage 1: Load, exact health audit, escalating repair & triage components
        t0 = time.perf_counter()
        progress.stage_start(1, "Load & health audit", total=0)
        (
            primary_body,
            preserved_parts,
            z_offset,
            input_components,
            input_health_dict,
            repair_dict,
        ) = load_repair_and_triage_stl(
            config.input_path,
            repair_mode=config.repair_mode,
            save_repaired=config.save_repaired,
            verbose=config.verbose,
        )
        original_total_volume = float(primary_body.volume) + sum(
            float(p.volume) for p in preserved_parts
        )
        outer_m = trimesh_to_manifold(primary_body, label="primary_body")
        model_height = float(primary_body.bounds[1, 2] - primary_body.bounds[0, 2])
        timings["stage1_load_validate_s"] = round(time.perf_counter() - t0, 4)
        progress.stage_done(f"{len(primary_body.faces):,} faces")

        # Stage 2: Leak-proof adaptive Z-slice voxelization
        t0 = time.perf_counter()
        solid_mask, origin, dx, pad = voxelize_solid_z_slices(
            outer_m=outer_m,
            bounds=primary_body.bounds,
            shell_thickness=config.shell_thickness,
            target_volume=float(primary_body.volume),
            surface_area=float(primary_body.area),
            voxel_size=config.voxel_size,
            max_voxels=config.max_voxels,
            verbose=config.verbose,
            progress=progress,
        )
        voxel_shape = [int(s) for s in solid_mask.shape]
        timings["stage2_voxelize_s"] = round(time.perf_counter() - t0, 4)

        # Stage 3: Distance field, crevice closing & single-cavity pruning
        t0 = time.perf_counter()
        cavity_mask, dist_mm, cavity_stats = compute_cavity_mask(
            solid_mask=solid_mask,
            dx=dx,
            shell_thickness=config.shell_thickness,
            closing_radius=config.closing_radius,
            allow_empty=True,
            verbose=config.verbose,
            progress=progress,
        )
        hollow_check = assess_hollowing_necessity(
            primary_body=primary_body,
            solid_mask=solid_mask,
            dist_mm=dist_mm,
            cavity_mask=cavity_mask,
            origin=origin,
            dx=dx,
            z_offset=z_offset,
            config=config,
        )
        timings["stage3_cavity_edt_s"] = round(time.perf_counter() - t0, 4)

        if not config.override_check and not hollow_check.needs_hollowing:
            del dist_mm, solid_mask, cavity_mask
            timings["total_s"] = round(time.perf_counter() - t_total, 4)
            early_report: dict[str, object] = {
                "input_path": str(config.input_path),
                "output_path": str(config.output_path),
                "voxel_size_mm": round(dx, 5),
                "voxel_shape": voxel_shape,
                "z_offset_applied_mm": round(z_offset, 6),
                "input_components": input_components,
                "shell_thickness_mm": config.shell_thickness,
                "hole_diameter_mm": config.hole_diameter,
                "closing_radius_mm": config.closing_radius,
                "edge_margin_mm": config.edge_margin,
                "min_hole_spacing_mm": config.min_hole_spacing,
                "allow_angled_fallback": config.allow_angled_fallback,
                "explore_body": config.explore_body,
                "front_axis": config.front_axis,
                "body_min_clearance_mm": config.body_min_clearance,
                "max_tilt_deg": config.max_tilt_deg,
                "cavity": cavity_stats,
                "input_health": input_health_dict,
                "repair": repair_dict,
                "hollow_check": hollow_check.to_dict(override_check=False, skipped=True),
                "timings_s": timings,
            }
            if config.report_json is not None:
                write_report_json_atomic(early_report, config.report_json)
            reason_text = "; ".join(hollow_check.reasons)
            msg = (
                "SKIPPED: Model does not need hollowing; exiting without modifying model "
                f"(exit code {EXIT_NO_HOLLOW_NEEDED}).\n"
                f"{_format_hollow_check_metrics(hollow_check)}\n"
                f"  Reason: {reason_text}\n"
                "  Pass --override-check to force hollowing anyway."
            )
            raise NoHollowNeededError(msg, report=early_report)

        if not np.any(cavity_mask):
            max_dist = float(cavity_stats["max_interior_distance_mm"])
            eff_t = float(cavity_stats["effective_thickness_mm"])
            raw_vox = int(cavity_stats["raw_cavity_voxels"])
            if raw_vox == 0:
                raise GeometryError(
                    f"Empty cavity: --shell-thickness ({config.shell_thickness:.3f} mm, effective "
                    f"{eff_t:.3f} mm with dx={dx:.4f} mm) is too thick for the model "
                    f"(maximum interior wall distance is {max_dist:.3f} mm)."
                )
            raise GeometryError(
                "Single-cavity pruning produced an empty cavity. "
                "Try a smaller --shell-thickness or --closing-radius 0."
            )

        if not hollow_check.needs_hollowing:
            reason_text = "; ".join(hollow_check.reasons)
            _log(
                "WARNING: Model does not appear to need hollowing (printing solid is recommended).\n"
                f"{_format_hollow_check_metrics(hollow_check)}\n"
                f"  Reason: {reason_text}\n"
                "  Continuing because --override-check was specified.",
                always=True,
            )
        elif config.verbose:
            _log(
                f"Hollowing check PASSED (triggers={', '.join(hollow_check.triggers_fired)}).\n"
                f"{_format_hollow_check_metrics(hollow_check)}",
                verbose=True,
                always=False,
            )

        # Stage 4: Inner cavity mesh extraction & smoothing
        t0 = time.perf_counter()
        progress.stage_start(4, "Cavity mesh & smoothing", total=0)
        _, cavity_m, mesh_stats = extract_and_smooth_cavity_mesh(
            cavity_mask=cavity_mask,
            dist_mm=dist_mm,
            origin=origin,
            dx=dx,
            shell_thickness=config.shell_thickness,
            smooth_iterations=config.smooth_iterations,
            verbose=config.verbose,
        )
        del dist_mm
        timings["stage4_cavity_mesh_s"] = round(time.perf_counter() - t0, 4)
        progress.stage_done(f"{mesh_stats['cavity_faces']:,} faces")

        # Stage 5: Generalized 3D hole placement
        t0 = time.perf_counter()
        try:
            holes, placement_diag = plan_drain_holes(
                outer_m=outer_m,
                solid_mask=solid_mask,
                cavity_mask=cavity_mask,
                origin=origin,
                dx=dx,
                pad=pad,
                model_height=model_height,
                config=config,
                primary_body=primary_body,
                preserved_parts=preserved_parts,
                z_offset=z_offset,
                progress=progress,
            )
        except InsufficientHolePlacementError as exc:
            timings["stage5_hole_placement_s"] = round(time.perf_counter() - t0, 4)
            timings["total_s"] = round(time.perf_counter() - t_total, 4)
            if config.report_json is not None:
                d_info = exc.diagnostics
                fail_report: dict[str, object] = {
                    "status": "placement_failed",
                    "exit_code": EXIT_PLACEMENT_FAILED,
                    "input_path": str(config.input_path),
                    "output_path": None,
                    "voxel_size_mm": round(dx, 5),
                    "voxel_shape": voxel_shape,
                    "z_offset_applied_mm": round(z_offset, 6),
                    "input_components": input_components,
                    "shell_thickness_mm": config.shell_thickness,
                    "hole_diameter_mm": config.hole_diameter,
                    "closing_radius_mm": config.closing_radius,
                    "edge_margin_mm": config.edge_margin,
                    "min_hole_spacing_mm": config.min_hole_spacing,
                    "allow_angled_fallback": config.allow_angled_fallback,
                    "explore_body": config.explore_body,
                    "front_axis": config.front_axis,
                    "body_min_clearance_mm": config.body_min_clearance,
                    "max_tilt_deg": config.max_tilt_deg,
                    "placed_holes_count": d_info.get("placed", 0),
                    "requested_holes_count": d_info.get("requested", config.num_holes),
                    "tier_counts": d_info.get("tier_counts", {}),
                    "rejection_counts": d_info.get("rejection_counts", {}),
                    "rejection_stats": d_info.get("rejection_stats", {}),
                    "tier_rejection_stats": d_info.get("tier_rejection_stats", {}),
                    "max_cavity_inscribed_diameter_mm": d_info.get("max_cavity_inscribed_diameter_mm"),
                    "pedestal_height_mm": d_info.get("pedestal_height_mm"),
                    "recommendations": d_info.get("recommendations", []),
                    "error_message": str(exc),
                    "cavity": {**cavity_stats, **mesh_stats},
                    "input_health": input_health_dict,
                    "repair": repair_dict,
                    "hollow_check": hollow_check.to_dict(
                        override_check=config.override_check, skipped=False
                    ),
                    "timings_s": timings,
                }
                write_report_json_atomic(fail_report, config.report_json)
            raise
        del solid_mask, cavity_mask
        timings["stage5_hole_placement_s"] = round(time.perf_counter() - t0, 4)

        # Stage 6 & 7: Exact CSG booleans, topological audit & atomic export
        t0 = time.perf_counter()
        progress.stage_start(6, "Exact CSG booleans", total=0)
        final_mesh, audit = execute_csg_and_audit(
            outer_m=outer_m,
            cavity_m=cavity_m,
            holes=holes,
            preserved_parts=preserved_parts,
            z_offset=z_offset,
            original_total_volume=original_total_volume,
            verbose=config.verbose,
        )
        progress.stage_done(f"{audit['material_saved_pct']:.1f}% saved")

        progress.stage_start(7, "Atomic STL export", total=0)
        write_stl_atomic(final_mesh, config.output_path)
        progress.stage_done(f"{len(final_mesh.faces):,} faces")
        timings["stage6_7_csg_export_s"] = round(time.perf_counter() - t0, 4)
        timings["total_s"] = round(time.perf_counter() - t_total, 4)

        report: dict[str, object] = {
            "input_path": str(config.input_path),
            "output_path": str(config.output_path),
            "voxel_size_mm": round(dx, 5),
            "voxel_shape": voxel_shape,
            "z_offset_applied_mm": round(z_offset, 6),
            "input_components": input_components,
            "shell_thickness_mm": config.shell_thickness,
            "hole_diameter_mm": config.hole_diameter,
            "closing_radius_mm": config.closing_radius,
            "edge_margin_mm": config.edge_margin,
            "min_hole_spacing_mm": config.min_hole_spacing,
            "allow_angled_fallback": config.allow_angled_fallback,
            "explore_body": config.explore_body,
            "front_axis": config.front_axis,
            "body_min_clearance_mm": config.body_min_clearance,
            "max_tilt_deg": config.max_tilt_deg,
            "pedestal_height_mm": placement_diag.pedestal_height_mm,
            "pedestal_height_source": placement_diag.pedestal_height_source,
            "tier_counts": placement_diag.tier_counts,
            "rejection_stats": placement_diag.rejection_stats.to_dict(),
            "max_cavity_inscribed_diameter_mm": placement_diag.max_cavity_inscribed_diameter_mm,
            "cavity": {**cavity_stats, **mesh_stats},
            "holes": [h.to_report_dict(i + 1, z_offset=z_offset) for i, h in enumerate(holes)],
            "input_health": input_health_dict,
            "repair": repair_dict,
            "hollow_check": hollow_check.to_dict(
                override_check=config.override_check, skipped=False
            ),
            "timings_s": timings,
            **audit,
        }

        if config.report_json is not None:
            write_report_json_atomic(report, config.report_json)

        return report
    finally:
        _ACTIVE_PROGRESS = None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 (ok), 1 (error), or 2 (placement failure)."""
    try:
        config = parse_args(argv)
        report = run_pipeline(config)
        _print_summary(report)
        return EXIT_OK
    except NoHollowNeededError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return EXIT_NO_HOLLOW_NEEDED
    except InsufficientHolePlacementError as exc:
        print(f"ERROR (exit {EXIT_PLACEMENT_FAILED}): {exc}", file=sys.stderr, flush=True)
        return EXIT_PLACEMENT_FAILED
    except (InputValidationError, GeometryError) as exc:
        print(f"ERROR (exit {EXIT_ERROR}): {exc}", file=sys.stderr, flush=True)
        return EXIT_ERROR
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR
    except Exception as exc:  # noqa: BLE001
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr, flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
