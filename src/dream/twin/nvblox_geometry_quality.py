"""Geometry quality gates for saved or live nvblox triangle meshes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MeshGroundQualityConfig:
    """Thresholds for finding one coherent lower ground surface in a z-up map."""

    cell_size_m: float = 0.25
    lower_quantile: float = 0.20
    minimum_vertices_per_cell: int = 3
    minimum_floor_cells: int = 40
    ransac_threshold_m: float = 0.05
    ransac_iterations: int = 1000
    minimum_plane_inlier_ratio: float = 0.55
    maximum_plane_residual_p95_m: float = 0.10
    maximum_plane_tilt_deg: float = 10.0
    random_seed: int = 7


def _fit_plane_from_three(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-9:
        return None
    normal /= norm
    return normal, -float(np.dot(normal, points[0]))


def fit_plane_ransac(
    points_m: np.ndarray,
    *,
    threshold_m: float,
    iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit the largest plane and refine it with SVD."""

    points = np.asarray(points_m, dtype=np.float64).reshape((-1, 3))
    if len(points) < 3 or not np.all(np.isfinite(points)):
        raise ValueError("at least three finite points are required")
    rng = np.random.default_rng(int(random_seed))
    best = np.zeros(len(points), dtype=bool)
    for _ in range(max(1, int(iterations))):
        plane = _fit_plane_from_three(points[rng.choice(len(points), 3, replace=False)])
        if plane is None:
            continue
        normal, offset = plane
        inliers = np.abs(points @ normal + offset) <= float(threshold_m)
        if int(inliers.sum()) > int(best.sum()):
            best = inliers
    if int(best.sum()) < 3:
        raise ValueError("RANSAC found no plane")
    centroid = points[best].mean(axis=0)
    _, _, vh = np.linalg.svd(points[best] - centroid, full_matrices=False)
    normal = vh[-1]
    normal /= max(float(np.linalg.norm(normal)), 1.0e-12)
    if normal[2] < 0.0:
        normal = -normal
    offset = -float(np.dot(normal, centroid))
    inliers = np.abs(points @ normal + offset) <= float(threshold_m)
    return normal, offset, inliers


def lower_envelope_samples(
    vertices_m: np.ndarray, config: MeshGroundQualityConfig
) -> np.ndarray:
    """Return one robust low-surface sample per occupied XY grid cell."""

    vertices = np.asarray(vertices_m, dtype=np.float64).reshape((-1, 3))
    if not len(vertices) or not np.all(np.isfinite(vertices)):
        raise ValueError("mesh vertices must be finite and non-empty")
    if config.cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be positive")
    grid = np.floor(vertices[:, :2] / float(config.cell_size_m)).astype(np.int64)
    order = np.lexsort((grid[:, 1], grid[:, 0]))
    sorted_grid = grid[order]
    boundaries = np.flatnonzero(
        np.r_[True, np.any(sorted_grid[1:] != sorted_grid[:-1], axis=1), True]
    )
    samples: list[np.ndarray] = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start < int(config.minimum_vertices_per_cell):
            continue
        cell_vertices = vertices[order[start:stop]]
        cutoff = float(np.quantile(cell_vertices[:, 2], config.lower_quantile))
        lower = cell_vertices[cell_vertices[:, 2] <= cutoff + 1.0e-9]
        samples.append(np.median(lower, axis=0))
    if not samples:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(samples, dtype=np.float64)


def audit_mesh_ground_geometry(
    vertices_m: np.ndarray,
    faces: np.ndarray,
    *,
    config: MeshGroundQualityConfig | None = None,
) -> dict[str, Any]:
    """Audit whether a z-up mesh contains one coherent lower floor surface."""

    cfg = config or MeshGroundQualityConfig()
    vertices = np.asarray(vertices_m, dtype=np.float64).reshape((-1, 3))
    triangles = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    blockers: list[str] = []
    if len(vertices) < 3 or len(triangles) < 1:
        blockers.append("mesh_is_empty")
    if len(vertices) and not np.all(np.isfinite(vertices)):
        blockers.append("mesh_has_non_finite_vertices")
    if len(triangles) and (
        np.min(triangles) < 0 or np.max(triangles) >= max(1, len(vertices))
    ):
        blockers.append("triangle_index_out_of_range")
    extent = (
        np.ptp(vertices, axis=0).astype(float).tolist()
        if len(vertices)
        else [0.0, 0.0, 0.0]
    )
    bounds = (
        [vertices.min(axis=0).astype(float).tolist(), vertices.max(axis=0).astype(float).tolist()]
        if len(vertices)
        else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    samples = (
        lower_envelope_samples(vertices, cfg)
        if len(vertices) and np.all(np.isfinite(vertices))
        else np.empty((0, 3), dtype=np.float64)
    )
    plane: dict[str, Any] | None = None
    if len(samples) < int(cfg.minimum_floor_cells):
        blockers.append("insufficient_lower_surface_cells")
    else:
        normal, offset, inliers = fit_plane_ransac(
            samples,
            threshold_m=cfg.ransac_threshold_m,
            iterations=cfg.ransac_iterations,
            random_seed=cfg.random_seed,
        )
        residuals = np.abs(samples @ normal + offset)
        inlier_ratio = float(np.mean(inliers))
        all_residual_p95_m = float(np.percentile(residuals, 95))
        inlier_residuals = residuals[inliers]
        inlier_residual_p95_m = float(np.percentile(inlier_residuals, 95))
        tilt_deg = float(
            np.degrees(np.arccos(np.clip(float(normal[2]), -1.0, 1.0)))
        )
        if inlier_ratio < float(cfg.minimum_plane_inlier_ratio):
            blockers.append("lower_surface_not_one_coherent_plane")
        # Furniture and other valid surfaces can occupy a minority of XY cells
        # above the floor.  Once a coherent floor owns the required fraction of
        # cells, only its inliers define floor planarity.  If no coherent floor
        # exists, retain the all-cell residual blocker so curved / bowl-shaped
        # lower envelopes fail closed.
        gated_residual_p95_m = (
            inlier_residual_p95_m
            if inlier_ratio >= float(cfg.minimum_plane_inlier_ratio)
            else all_residual_p95_m
        )
        if gated_residual_p95_m > float(cfg.maximum_plane_residual_p95_m):
            blockers.append("lower_surface_plane_residual_too_large")
        if tilt_deg > float(cfg.maximum_plane_tilt_deg):
            blockers.append("lower_surface_plane_tilt_too_large")
        plane = {
            "normal": normal.astype(float).tolist(),
            "offset_m": offset,
            "tilt_deg": tilt_deg,
            "inlier_count": int(inliers.sum()),
            "inlier_ratio": inlier_ratio,
            "residual_m": {
                "median": float(np.median(residuals)),
                "p95": gated_residual_p95_m,
                "all_cells_p95": all_residual_p95_m,
                "floor_inliers_p95": inlier_residual_p95_m,
                "max": float(np.max(residuals)),
            },
            "lower_envelope_z_m": {
                "p05": float(np.percentile(samples[:, 2], 5)),
                "median": float(np.median(samples[:, 2])),
                "p95": float(np.percentile(samples[:, 2], 95)),
            },
        }
    return {
        "schema_version": "dream/nvblox-mesh-ground-quality/v1",
        "status": "PASS" if not blockers else "FAIL",
        "config": asdict(cfg),
        "vertices": int(len(vertices)),
        "triangles": int(len(triangles)),
        "bounds_m": bounds,
        "extent_m": extent,
        "lower_envelope_cells": int(len(samples)),
        "plane": plane,
        "blockers": blockers,
        "safe_to_display_as_environment": not blockers,
    }


__all__ = [
    "MeshGroundQualityConfig",
    "audit_mesh_ground_geometry",
    "fit_plane_ransac",
    "lower_envelope_samples",
]
