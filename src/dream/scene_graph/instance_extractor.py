from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

from dream.scene_graph.schema import DreamSceneObject


HORIZONTAL_SUPPORT_SURFACE_CLASSES = {
    "table",
    "desk",
    "counter",
    "countertop",
    "nightstand",
    "dresser",
    "bed",
    "sofa",
    "chair",
    "bench",
    "stand",
    "shelf",
    "rack",
    "platform",
}

# A thin shelf board is a legitimate fixture even when its observed vertical
# extent is smaller than the ordinary "large shelf" height prior.  The
# alternative below is deliberately opt-in: it is useful for shelf/rack-like
# classes, but would be unsafe as a generic escape hatch for every class.
HORIZONTAL_SLAB_PLANE_TOLERANCE_M = 0.06
HORIZONTAL_SLAB_MAX_THICKNESS_M = 0.50
HORIZONTAL_SLAB_MIN_SUPPORT_Z_M = 0.12
HORIZONTAL_SLAB_MIN_SUPPORT_FRACTION = 0.45
HORIZONTAL_SLAB_MIN_SUPPORT_CELLS = 6
HORIZONTAL_SLAB_MIN_MEAN_SCORE_MARGIN = 0.01
HORIZONTAL_SLAB_MIN_SOURCE_OBSERVATIONS = 2
HORIZONTAL_SLAB_MIN_SOURCE_SEPARATION_FRAMES = 5
HORIZONTAL_SLAB_MIN_MAJOR_SPAN_M = 0.40
HORIZONTAL_SLAB_MIN_MINOR_SPAN_M = 0.12
HORIZONTAL_SLAB_MAX_MINOR_SPAN_M = 0.60
VERTICAL_PANEL_MIN_HEIGHT_M = 1.15
VERTICAL_PANEL_MIN_MAJOR_SPAN_M = 0.45
VERTICAL_PANEL_MAX_THICKNESS_M = 0.48
VERTICAL_PANEL_MIN_SOURCE_OBSERVATIONS = 2
VERTICAL_PANEL_MIN_SOURCE_SEPARATION_FRAMES = 5
VERTICAL_PANEL_MIN_MEAN_SCORE_MARGIN = 0.005


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z._-]+", "_", text.strip().lower())
    return slug.strip("_") or "object"


def canonical_class_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split())


def is_horizontal_support_surface_class(name: str) -> bool:
    normalized = canonical_class_name(name)
    return normalized in HORIZONTAL_SUPPORT_SURFACE_CLASSES or bool(
        set(normalized.split()) & HORIZONTAL_SUPPORT_SURFACE_CLASSES
    )


def load_name_list(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"Missing class list: {file_path}")
    names: list[str] = []
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            names.append(canonical_class_name(line))
    return names


def merge_names(*groups: Iterable[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for name in group:
            clean = canonical_class_name(name)
            if clean and clean not in seen:
                merged.append(clean)
                seen.add(clean)
    return merged


def estimate_horizontal_support_surface_z(
    points: np.ndarray,
    *,
    xy_cell_size_m: float = 0.08,
    column_top_percentile: float = 90.0,
    surface_percentile: float = 75.0,
) -> float:
    """Estimate a broad horizontal support surface from a 3D object cluster.

    A raw Z median is dominated by table legs, bed frames, and cabinet sides.
    Instead, this estimator first finds the top observation in each small XY
    column and then takes an upper, but non-extreme, percentile across columns.
    Broad tabletops and mattresses therefore dominate narrow headboards and
    isolated high outliers.
    """
    points_array = np.asarray(points, dtype=np.float64)
    if points_array.ndim != 2 or points_array.shape[1] < 3 or points_array.shape[0] == 0:
        raise ValueError("points must be a non-empty Nx3 array")
    finite = points_array[np.all(np.isfinite(points_array[:, :3]), axis=1), :3]
    if finite.shape[0] == 0:
        raise ValueError("points contain no finite XYZ samples")

    cell_size = max(float(xy_cell_size_m), 1.0e-4)
    cell_xy = np.floor((finite[:, :2] - finite[:, :2].min(axis=0)) / cell_size).astype(
        np.int64
    )
    _, inverse = np.unique(cell_xy, axis=0, return_inverse=True)
    column_tops = np.empty(int(inverse.max()) + 1, dtype=np.float64)
    for column_index in range(column_tops.size):
        column_tops[column_index] = float(
            np.percentile(
                finite[inverse == column_index, 2],
                np.clip(float(column_top_percentile), 50.0, 100.0),
            )
        )
    return float(
        np.percentile(column_tops, np.clip(float(surface_percentile), 50.0, 95.0))
    )


def oriented_bbox_xy(
    points: np.ndarray,
    *,
    robust_percentile: float = 2.0,
) -> dict[str, Any]:
    """Fit a deterministic PCA OBB in XY while retaining metric Z bounds."""

    points_array = np.asarray(points, dtype=np.float64)
    if (
        points_array.ndim != 2
        or points_array.shape[1] < 3
        or points_array.shape[0] < 3
    ):
        raise ValueError("points must contain at least three XYZ samples")
    finite = points_array[np.all(np.isfinite(points_array[:, :3]), axis=1), :3]
    if finite.shape[0] < 3:
        raise ValueError("points contain fewer than three finite XYZ samples")

    origin = np.median(finite[:, :2], axis=0)
    centered = finite[:, :2] - origin
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    if major[0] < 0.0 or (abs(float(major[0])) < 1.0e-9 and major[1] < 0.0):
        major = -major
    major = major / max(float(np.linalg.norm(major)), 1.0e-9)
    minor = np.asarray([-major[1], major[0]], dtype=np.float64)
    axes = np.stack([major, minor], axis=1)
    projected = centered @ axes
    percentile = float(np.clip(robust_percentile, 0.0, 20.0))
    if percentile > 0.0 and finite.shape[0] >= 20:
        local_min = np.percentile(projected, percentile, axis=0)
        local_max = np.percentile(projected, 100.0 - percentile, axis=0)
        z_min = float(np.percentile(finite[:, 2], percentile))
        z_max = float(np.percentile(finite[:, 2], 100.0 - percentile))
        mode = "percentile"
    else:
        local_min = projected.min(axis=0)
        local_max = projected.max(axis=0)
        z_min = float(finite[:, 2].min())
        z_max = float(finite[:, 2].max())
        mode = "minmax"
    local_center = (local_min + local_max) * 0.5
    center_xy = origin + axes @ local_center
    extent_xy = np.maximum(local_max - local_min, 0.0)
    angle = float(np.arctan2(major[1], major[0]))
    return {
        "schema_version": "dream/oriented_bbox_xy/v1",
        "mode": mode,
        "center_xy": [round(float(value), 6) for value in center_xy],
        "major_axis_xy": [round(float(value), 6) for value in major],
        "minor_axis_xy": [round(float(value), 6) for value in minor],
        "major_extent_m": round(float(extent_xy[0]), 6),
        "minor_extent_m": round(float(extent_xy[1]), 6),
        "z_min_m": round(z_min, 6),
        "z_max_m": round(z_max, 6),
        "height_m": round(max(0.0, z_max - z_min), 6),
        "yaw_rad": round(angle, 6),
        "robust_percentile": round(percentile, 6),
    }


def vertical_panel_geometry_evidence(
    points: np.ndarray,
    *,
    min_height_m: float,
    min_horizontal_span_m: float,
    mean_score_margin: float | None,
    configured_min_score_margin: float,
    source_obs_ids: np.ndarray | list[int] | tuple[int, ...] | None,
    robust_percentile: float = 2.0,
) -> dict[str, Any]:
    """Validate a door-like vertical panel using OBB geometry and time support."""

    obb = oriented_bbox_xy(
        points,
        robust_percentile=robust_percentile,
    )
    raw_obs_ids = [] if source_obs_ids is None else source_obs_ids
    unique_obs_ids = sorted(
        {
            int(value)
            for value in np.asarray(raw_obs_ids).reshape(-1).tolist()
            if np.isfinite(value) and int(value) >= 0
        }
    )
    independent_obs_ids: list[int] = []
    for obs_id in unique_obs_ids:
        if (
            not independent_obs_ids
            or obs_id - independent_obs_ids[-1]
            >= VERTICAL_PANEL_MIN_SOURCE_SEPARATION_FRAMES
        ):
            independent_obs_ids.append(obs_id)
    required_height = max(float(min_height_m), VERTICAL_PANEL_MIN_HEIGHT_M)
    required_major = max(
        float(min_horizontal_span_m),
        VERTICAL_PANEL_MIN_MAJOR_SPAN_M,
    )
    required_margin = max(
        float(configured_min_score_margin),
        VERTICAL_PANEL_MIN_MEAN_SCORE_MARGIN,
    )
    margin = (
        float(mean_score_margin)
        if mean_score_margin is not None and np.isfinite(mean_score_margin)
        else float("-inf")
    )
    conditions = {
        "height": float(obb["height_m"]) >= required_height,
        "major_span": float(obb["major_extent_m"]) >= required_major,
        "thin_panel": float(obb["minor_extent_m"])
        <= VERTICAL_PANEL_MAX_THICKNESS_M,
        "semantic_margin": margin >= required_margin,
        "multi_view": len(independent_obs_ids)
        >= VERTICAL_PANEL_MIN_SOURCE_OBSERVATIONS,
    }
    return {
        "schema_version": "dream/vertical_panel_geometry/v1",
        "passed": bool(all(conditions.values())),
        "conditions": conditions,
        "metrics": {
            "height_m": float(obb["height_m"]),
            "major_extent_m": float(obb["major_extent_m"]),
            "minor_extent_m": float(obb["minor_extent_m"]),
            "mean_score_margin": (
                None if not np.isfinite(margin) else float(margin)
            ),
            "source_observation_count": len(unique_obs_ids),
            "independent_source_observation_count": len(independent_obs_ids),
            "independent_source_obs_ids": independent_obs_ids,
        },
        "thresholds": {
            "min_height_m": required_height,
            "min_major_span_m": required_major,
            "max_thickness_m": VERTICAL_PANEL_MAX_THICKNESS_M,
            "min_mean_score_margin": required_margin,
            "min_source_observations": (
                VERTICAL_PANEL_MIN_SOURCE_OBSERVATIONS
            ),
            "min_source_separation_frames": (
                VERTICAL_PANEL_MIN_SOURCE_SEPARATION_FRAMES
            ),
        },
        "oriented_bbox_xy": obb,
        "evidence_sources": {
            "open_vocabulary_semantic_margin": True,
            "multi_view_rgbd_geometry": True,
            "lidar_opening_structure": "optional_not_available_in_batch_extractor",
            "simulator_ground_truth": False,
        },
    }


def horizontal_slab_minimum_points(
    normal_min_points: int,
    dbscan_min_samples: int,
) -> int:
    """Return a bounded support threshold for an opt-in thin slab branch."""

    return max(
        2 * max(1, int(dbscan_min_samples)),
        int(np.ceil(2.0 * max(1, int(normal_min_points)) / 3.0)),
    )


def horizontal_slab_geometry_evidence(
    points: np.ndarray,
    *,
    normal_min_points: int,
    dbscan_min_samples: int,
    min_horizontal_span_m: float,
    min_horizontal_minor_span_m: float,
    mean_score_margin: float | None,
    configured_min_score_margin: float,
    source_obs_ids: np.ndarray | list[int] | tuple[int, ...] | None,
) -> dict[str, Any]:
    """Audit whether a cluster is a broad, elevated horizontal shelf slab.

    This is a conservative alternative to a tall-fixture height prior.  It
    requires a two-dimensional support plane rather than merely a thin 3D
    bounding box.  Consequently a floor is rejected by support height, a wall
    or door panel by support-plane coverage/footprint, and a bed-sized plane by
    its short-axis span.  Competitive semantic margin and multi-view source
    evidence remain mandatory because geometry alone cannot distinguish every
    horizontal surface.
    """

    points_array = np.asarray(points, dtype=np.float64)
    finite = (
        points_array[
            np.all(np.isfinite(points_array[:, :3]), axis=1),
            :3,
        ]
        if points_array.ndim == 2 and points_array.shape[1] >= 3
        else np.empty((0, 3), dtype=np.float64)
    )
    required_points = horizontal_slab_minimum_points(
        normal_min_points,
        dbscan_min_samples,
    )
    required_major_span = max(
        HORIZONTAL_SLAB_MIN_MAJOR_SPAN_M,
        0.8 * max(0.0, float(min_horizontal_span_m)),
    )
    required_minor_span = max(
        HORIZONTAL_SLAB_MIN_MINOR_SPAN_M,
        max(0.0, float(min_horizontal_minor_span_m)),
    )
    required_margin = max(
        HORIZONTAL_SLAB_MIN_MEAN_SCORE_MARGIN,
        max(0.0, float(configured_min_score_margin)),
    )
    source_values = np.asarray(
        [] if source_obs_ids is None else source_obs_ids
    ).reshape(-1)
    unique_source_obs_ids = sorted(
        {
            int(value)
            for value in source_values
            if np.isfinite(value) and int(value) >= 0
        }
    )
    independent_source_obs_ids: list[int] = []
    for source_obs_id in unique_source_obs_ids:
        if (
            not independent_source_obs_ids
            or source_obs_id - independent_source_obs_ids[-1]
            >= HORIZONTAL_SLAB_MIN_SOURCE_SEPARATION_FRAMES
        ):
            independent_source_obs_ids.append(source_obs_id)

    support_z: float | None = None
    extent = np.zeros(3, dtype=np.float64)
    support_extent_xy = np.zeros(2, dtype=np.float64)
    support_fraction = 0.0
    support_cell_count = 0
    vertical_to_minor_variance_ratio: float | None = None
    if finite.shape[0] > 0:
        extent = np.ptp(finite, axis=0)
        support_z = estimate_horizontal_support_surface_z(finite)
        support_mask = (
            np.abs(finite[:, 2] - float(support_z))
            <= HORIZONTAL_SLAB_PLANE_TOLERANCE_M
        )
        support_points = finite[support_mask]
        support_fraction = float(support_points.shape[0] / finite.shape[0])
        if support_points.shape[0] > 0:
            support_extent_xy = np.ptp(support_points[:, :2], axis=0)
            support_cells = np.floor(
                (
                    support_points[:, :2]
                    - support_points[:, :2].min(axis=0)
                )
                / 0.08
            ).astype(np.int64)
            support_cell_count = int(
                np.unique(support_cells, axis=0).shape[0]
            )
        if support_points.shape[0] >= 3:
            xy_eigenvalues = np.linalg.eigvalsh(
                np.cov(support_points[:, :2].T)
            )
            minor_xy_variance = max(float(xy_eigenvalues[0]), 1.0e-9)
            vertical_to_minor_variance_ratio = float(
                np.var(support_points[:, 2]) / minor_xy_variance
            )

    conditions = {
        "enough_points": finite.shape[0] >= required_points,
        "finite_thickness": (
            finite.shape[0] > 0
            and float(extent[2]) <= HORIZONTAL_SLAB_MAX_THICKNESS_M
        ),
        "elevated_support": (
            support_z is not None
            and float(support_z) >= HORIZONTAL_SLAB_MIN_SUPPORT_Z_M
        ),
        "broad_support_fraction": (
            support_fraction >= HORIZONTAL_SLAB_MIN_SUPPORT_FRACTION
        ),
        "support_major_span": (
            float(max(support_extent_xy, default=0.0))
            >= required_major_span
        ),
        "support_minor_span": (
            float(min(support_extent_xy, default=0.0))
            >= required_minor_span
        ),
        "not_bed_sized_short_axis": (
            float(min(support_extent_xy, default=0.0))
            <= HORIZONTAL_SLAB_MAX_MINOR_SPAN_M
        ),
        "support_cell_coverage": (
            support_cell_count >= HORIZONTAL_SLAB_MIN_SUPPORT_CELLS
        ),
        "horizontal_principal_plane": (
            vertical_to_minor_variance_ratio is not None
            and vertical_to_minor_variance_ratio <= 0.25
        ),
        "semantic_margin": (
            mean_score_margin is not None
            and np.isfinite(mean_score_margin)
            and float(mean_score_margin) >= required_margin
        ),
        "multi_view_source": (
            len(independent_source_obs_ids)
            >= HORIZONTAL_SLAB_MIN_SOURCE_OBSERVATIONS
        ),
    }
    return {
        "passed": bool(all(conditions.values())),
        "conditions": conditions,
        "metrics": {
            "num_points": int(finite.shape[0]),
            "extent_xyz_m": [float(value) for value in extent.tolist()],
            "support_surface_z_m": support_z,
            "support_extent_xy_m": [
                float(value) for value in support_extent_xy.tolist()
            ],
            "support_fraction": float(support_fraction),
            "support_cell_count": int(support_cell_count),
            "vertical_to_minor_variance_ratio": (
                vertical_to_minor_variance_ratio
            ),
            "mean_score_margin": (
                None
                if mean_score_margin is None
                else float(mean_score_margin)
            ),
            "source_observation_count": len(unique_source_obs_ids),
            "independent_source_observation_count": len(
                independent_source_obs_ids
            ),
            "independent_source_obs_ids": independent_source_obs_ids,
        },
        "thresholds": {
            "min_points": int(required_points),
            "max_thickness_m": HORIZONTAL_SLAB_MAX_THICKNESS_M,
            "min_support_z_m": HORIZONTAL_SLAB_MIN_SUPPORT_Z_M,
            "min_support_fraction": HORIZONTAL_SLAB_MIN_SUPPORT_FRACTION,
            "min_support_cells": HORIZONTAL_SLAB_MIN_SUPPORT_CELLS,
            "min_support_major_span_m": float(required_major_span),
            "min_support_minor_span_m": float(required_minor_span),
            "max_support_minor_span_m": HORIZONTAL_SLAB_MAX_MINOR_SPAN_M,
            "max_vertical_to_minor_variance_ratio": 0.25,
            "min_mean_score_margin": float(required_margin),
            "min_source_observations": (
                HORIZONTAL_SLAB_MIN_SOURCE_OBSERVATIONS
            ),
            "min_source_separation_frames": (
                HORIZONTAL_SLAB_MIN_SOURCE_SEPARATION_FRAMES
            ),
            "support_plane_tolerance_m": (
                HORIZONTAL_SLAB_PLANE_TOLERANCE_M
            ),
        },
        "ground_truth_used": False,
    }


def load_semantic_map(path: str | Path) -> dict[str, Any]:
    map_path = Path(path).expanduser()
    if not map_path.exists():
        raise FileNotFoundError(f"Missing semantic map: {map_path}")
    with map_path.open("rb") as f:
        data = pickle.load(f)
    required = ["combined_xyz", "combined_feats", "combined_rgb"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"semantic map missing required keys: {missing}")
    return data


def to_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def normalize_rgb(value: Any) -> np.ndarray:
    colors = to_numpy(value)
    if colors.size == 0:
        return colors.astype(np.uint8)
    if colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def topk_indices(scores: np.ndarray, top_k: int, min_score: float) -> np.ndarray:
    if scores.size == 0:
        return np.empty((0,), dtype=np.int64)
    k = min(max(int(top_k), 1), scores.size)
    if k == scores.size:
        indices = np.arange(scores.size, dtype=np.int64)
    else:
        indices = np.argpartition(scores, -k)[-k:].astype(np.int64)
    indices = indices[scores[indices] >= float(min_score)]
    if indices.size == 0:
        return indices
    return indices[np.argsort(scores[indices])[::-1]]


def bbox_iou_3d(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter_extent = np.maximum(inter_max - inter_min, 0.0)
    inter = float(np.prod(inter_extent))
    a_vol = float(np.prod(np.maximum(a_max - a_min, 0.0)))
    b_vol = float(np.prod(np.maximum(b_max - b_min, 0.0)))
    union = a_vol + b_vol - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


@dataclass
class ObjectExtractionConfig:
    topk_per_class: int = 5000
    min_similarity: float = 0.12
    min_score_margin: float = 0.0
    class_min_similarity: dict[str, float] = field(default_factory=dict)
    class_prompt_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dbscan_eps: float = 0.18
    dbscan_min_samples: int = 12
    min_points_per_object: int = 30
    class_dbscan_eps: dict[str, float] = field(default_factory=dict)
    class_dbscan_min_samples: dict[str, int] = field(default_factory=dict)
    class_min_points_per_object: dict[str, int] = field(default_factory=dict)
    class_min_height_m: dict[str, float] = field(default_factory=dict)
    class_min_horizontal_span_m: dict[str, float] = field(default_factory=dict)
    class_min_horizontal_minor_span_m: dict[str, float] = field(default_factory=dict)
    class_max_horizontal_span_m: dict[str, float] = field(default_factory=dict)
    class_max_horizontal_minor_span_m: dict[str, float] = field(default_factory=dict)
    class_max_bbox_min_z_m: dict[str, float] = field(default_factory=dict)
    class_split_max_horizontal_span_m: dict[str, float] = field(default_factory=dict)
    class_split_min_gap_m: dict[str, float] = field(default_factory=dict)
    horizontal_slab_classes: tuple[str, ...] = ()
    vertical_panel_classes: tuple[str, ...] = ()
    max_clusters_per_class: int = 0
    max_points_per_object: int = 8000
    robust_bbox_percentile: float = 2.0
    merge_iou_threshold: float = 0.60
    merge_center_distance: float = 0.08
    large_object_merge_center_distance: float = 0.0
    pose_ghost_suppression: bool = False
    pose_ghost_center_distance: float = 1.5
    pose_ghost_minor_axis_distance: float = 1.25
    pose_ghost_vertical_overlap: float = 0.55
    pose_ghost_classes: tuple[str, ...] = (
        "fridge",
        "refrigerator",
    )
    competitive_class_assignment: bool = False
    competitive_include_part_classes: bool = False
    cross_class_nms_iou_threshold: float = 0.70
    cross_class_nms_center_distance: float = 0.12
    max_total_objects: int = 0
    class_cluster_limits: dict[str, int] = field(default_factory=dict)


def encode_text_feature(encoder: Any, text: str) -> torch.Tensor:
    with torch.no_grad():
        feature = encoder.encode_text(text).detach().cpu().float()
    return F.normalize(feature, p=2, dim=-1)


def encode_text_features(encoder: Any, texts: list[str]) -> torch.Tensor:
    if hasattr(encoder, "encode_batch_text"):
        with torch.no_grad():
            features = encoder.encode_batch_text(texts).detach().cpu().float()
    else:
        features = torch.cat([encode_text_feature(encoder, text) for text in texts], dim=0)
    return F.normalize(features, p=2, dim=-1)


def score_points_for_text(features: torch.Tensor, encoder: Any, class_name: str) -> np.ndarray:
    text_feature = encode_text_feature(encoder, class_name)
    scores = (text_feature @ features.T).reshape(-1)
    return scores.detach().cpu().numpy().astype(np.float32)


def sample_cluster_points(
    points: np.ndarray,
    point_indices: np.ndarray,
    scores: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points, point_indices, scores, colors
    order = np.argsort(scores)[::-1][:max_points]
    sampled_colors = colors[order] if colors is not None else None
    return points[order], point_indices[order], scores[order], sampled_colors


def make_object(
    *,
    class_name: str,
    object_id: str,
    points: np.ndarray,
    point_indices: np.ndarray,
    scores: np.ndarray,
    colors: np.ndarray | None,
    features: np.ndarray | None,
    obs_ids: np.ndarray | None,
    is_part: bool,
    config: ObjectExtractionConfig | None = None,
) -> DreamSceneObject:
    percentile = float(config.robust_bbox_percentile) if config is not None else 0.0
    use_robust_bbox = percentile > 0.0 and points.shape[0] >= 20
    if use_robust_bbox:
        low = np.clip(percentile, 0.0, 49.0)
        high = 100.0 - low
        bbox_min = np.percentile(points, low, axis=0).astype(np.float32)
        bbox_max = np.percentile(points, high, axis=0).astype(np.float32)
        center_mask = np.all((points >= bbox_min) & (points <= bbox_max), axis=1)
        center_points = points[center_mask] if np.any(center_mask) else points
    else:
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        center_points = points
    center = center_points.mean(axis=0)
    raw_bbox_min = points.min(axis=0)
    raw_bbox_max = points.max(axis=0)
    geometry_stats = {
        "bbox_mode": "percentile" if use_robust_bbox else "minmax",
        "robust_bbox_percentile": round(float(percentile), 6) if use_robust_bbox else 0.0,
        "raw_bbox_min": [round(float(x), 6) for x in raw_bbox_min.tolist()],
        "raw_bbox_max": [round(float(x), 6) for x in raw_bbox_max.tolist()],
        "raw_bbox_extent": [round(float(x), 6) for x in (raw_bbox_max - raw_bbox_min).tolist()],
    }
    if points.shape[0] >= 3:
        geometry_stats["oriented_bbox_xy"] = oriented_bbox_xy(
            points,
            robust_percentile=percentile,
        )
    if is_horizontal_support_surface_class(class_name):
        geometry_stats["support_surface_z"] = round(
            estimate_horizontal_support_surface_z(points), 6
        )
    feature_mean = None
    if features is not None and features.size:
        feature_mean = features.mean(axis=0)
        norm = float(np.linalg.norm(feature_mean))
        if norm > 1e-9:
            feature_mean = feature_mean / norm
    source_obs_ids: list[int] = []
    if obs_ids is not None and obs_ids.size:
        unique, counts = np.unique(obs_ids.astype(np.int64), return_counts=True)
        order = np.argsort(counts)[::-1]
        source_obs_ids = [int(unique[i]) for i in order[:20]]
    score_max = float(scores.max()) if scores.size else 0.0
    score_mean = float(scores.mean()) if scores.size else 0.0
    confidence = score_max
    return DreamSceneObject(
        object_id=object_id,
        class_name=class_name,
        aliases=[],
        is_part=is_part,
        points=points,
        point_indices=point_indices,
        colors=colors,
        feature_mean=feature_mean,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        center=center,
        semantic_score_max=score_max,
        semantic_score_mean=score_mean,
        confidence=confidence,
        source_obs_ids=source_obs_ids,
        geometry_stats=geometry_stats,
    )


def containment_ratio(a: DreamSceneObject, b: DreamSceneObject) -> float:
    inter_min = np.maximum(a.bbox_min, b.bbox_min)
    inter_max = np.minimum(a.bbox_max, b.bbox_max)
    inter_extent = np.maximum(inter_max - inter_min, 0.0)
    inter = float(np.prod(inter_extent))
    a_vol = float(np.prod(np.maximum(a.bbox_max - a.bbox_min, 0.0)))
    if a_vol <= 1e-9:
        return 0.0
    return inter / a_vol


def interval_overlap_ratio(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    inter = max(0.0, min(float(a_max), float(b_max)) - max(float(a_min), float(b_min)))
    shorter = max(1e-6, min(float(a_max) - float(a_min), float(b_max) - float(b_min)))
    return inter / shorter


def support_weight(obj: DreamSceneObject) -> tuple[int, int, float]:
    return (len(set(obj.source_obs_ids)), obj.num_points, float(obj.confidence))


def merge_scene_objects(primary: DreamSceneObject, secondary: DreamSceneObject, reason: str) -> DreamSceneObject:
    primary_old_points = primary.num_points
    secondary_points = secondary.num_points
    primary_old_score_mean = float(primary.semantic_score_mean)
    primary.points = np.concatenate([primary.points, secondary.points], axis=0)
    primary.point_indices = np.concatenate([primary.point_indices, secondary.point_indices], axis=0)
    if primary.colors is not None and secondary.colors is not None:
        primary.colors = np.concatenate([primary.colors, secondary.colors], axis=0)
    elif primary.colors is None:
        primary.colors = secondary.colors
    if primary.feature_mean is not None and secondary.feature_mean is not None:
        weighted = (
            primary.feature_mean.astype(np.float32) * max(primary_old_points, 1)
            + secondary.feature_mean.astype(np.float32) * max(secondary_points, 1)
        )
        norm = float(np.linalg.norm(weighted))
        primary.feature_mean = weighted / norm if norm > 1e-9 else weighted
    primary.bbox_min = np.minimum(primary.bbox_min, secondary.bbox_min)
    primary.bbox_max = np.maximum(primary.bbox_max, secondary.bbox_max)
    primary.center = primary.points.mean(axis=0).astype(np.float32)
    primary.semantic_score_max = max(float(primary.semantic_score_max), float(secondary.semantic_score_max))
    total_points = max(primary.num_points, 1)
    primary.semantic_score_mean = float(
        (
            primary_old_score_mean * max(primary_old_points, 0)
            + float(secondary.semantic_score_mean) * secondary_points
        )
        / total_points
    )
    primary.confidence = max(float(primary.confidence), float(secondary.confidence))
    primary.source_obs_ids = sorted(set(primary.source_obs_ids + secondary.source_obs_ids))
    merged_from = list(primary.geometry_stats.get("merged_from", []))
    merged_from.append(
        {
            "object_id": secondary.object_id,
            "class_name": secondary.class_name,
            "num_points": secondary.num_points,
            "source_obs_ids": list(secondary.source_obs_ids),
            "reason": reason,
        }
    )
    primary.geometry_stats["merged_from"] = merged_from
    primary.geometry_stats["merge_reason"] = reason
    bridge_sources: set[str] = set(primary.geometry_stats.get("bridge_split_sources", []))
    bridge_sources.update(secondary.geometry_stats.get("bridge_split_sources", []))
    for item in (primary, secondary):
        source = item.geometry_stats.get("bridge_split", {}).get("source_cluster")
        if source:
            bridge_sources.add(str(source))
    if bridge_sources:
        primary.geometry_stats["bridge_split_sources"] = sorted(bridge_sources)
    if is_horizontal_support_surface_class(primary.class_name):
        primary.geometry_stats["support_surface_z"] = round(
            estimate_horizontal_support_surface_z(primary.points), 6
        )
    return primary


def looks_like_pose_ghost(
    obj: DreamSceneObject,
    kept: DreamSceneObject,
    config: ObjectExtractionConfig,
) -> bool:
    if not config.pose_ghost_suppression:
        return False
    class_name = canonical_class_name(obj.class_name)
    if class_name not in set(config.pose_ghost_classes):
        return False
    center_distance = float(np.linalg.norm(obj.center - kept.center))
    if center_distance < float(config.pose_ghost_center_distance):
        return False
    z_overlap = interval_overlap_ratio(obj.bbox_min[2], obj.bbox_max[2], kept.bbox_min[2], kept.bbox_max[2])
    if z_overlap < float(config.pose_ghost_vertical_overlap):
        return False
    xy_delta = np.abs(obj.center[:2] - kept.center[:2])
    minor_axis_distance = float(np.min(xy_delta))
    if minor_axis_distance > float(config.pose_ghost_minor_axis_distance):
        return False
    return True


def class_limit(class_name: str, config: ObjectExtractionConfig) -> int:
    limit = int(
        config.class_cluster_limits.get(
            canonical_class_name(class_name),
            config.max_clusters_per_class,
        )
    )
    return limit if limit > 0 else 0


def class_float_value(values: dict[str, float], class_name: str, default: float) -> float:
    return float(values.get(canonical_class_name(class_name), default))


def class_int_value(values: dict[str, int], class_name: str, default: int) -> int:
    return int(values.get(canonical_class_name(class_name), default))


def split_cluster_indices_by_horizontal_gaps(
    points: np.ndarray,
    *,
    min_points: int,
    max_horizontal_span_m: float,
    min_gap_m: float,
) -> list[np.ndarray]:
    """Split oversized support fixtures without retaining low-level XY bridges.

    The ordinary path uses physical gaps or density valleys. If chair legs,
    floor leakage, or other low points make XY density continuous, a fallback
    finds compact upper horizontal support components and assigns the full 3D
    observations inside a conservative footprint around each component.
    """

    def support_surface_seeded_groups(group: np.ndarray) -> list[np.ndarray]:
        group_points = points[group]
        if group_points.shape[0] < 2 * int(min_points):
            return []
        support_z = estimate_horizontal_support_surface_z(
            group_points,
            surface_percentile=90.0,
        )
        plane_tolerance_m = float(
            np.clip(0.25 * float(min_gap_m), 0.07, 0.12)
        )
        support_mask = (
            np.abs(group_points[:, 2] - float(support_z))
            <= plane_tolerance_m
        )
        support_local_indices = np.flatnonzero(support_mask)
        if support_local_indices.size < 2 * max(4, int(min_points) // 4):
            return []
        support_points = group_points[support_local_indices]
        support_eps_m = float(
            np.clip(0.65 * float(min_gap_m), 0.16, 0.25)
        )
        support_min_samples = int(
            np.clip(max(4, int(min_points) // 10), 4, 10)
        )
        support_labels = DBSCAN(
            eps=support_eps_m,
            min_samples=support_min_samples,
        ).fit_predict(support_points[:, :2])
        min_support_points = max(10, int(min_points) // 4)
        min_support_span_m = float(
            np.clip(0.25 * float(max_horizontal_span_m), 0.25, 0.45)
        )
        footprint_padding_m = float(
            np.clip(float(min_gap_m), 0.25, 0.45)
        )
        seeds: list[dict[str, Any]] = []
        for label in sorted(set(support_labels.tolist())):
            if label < 0:
                continue
            component = support_points[support_labels == label]
            if component.shape[0] < min_support_points:
                continue
            component_min = component[:, :2].min(axis=0)
            component_max = component[:, :2].max(axis=0)
            component_span = component_max - component_min
            if float(min(component_span)) < min_support_span_m:
                continue
            seeds.append(
                {
                    "center": component[:, :2].mean(axis=0),
                    "bbox_min": component_min - footprint_padding_m,
                    "bbox_max": component_max + footprint_padding_m,
                    "support_points": int(component.shape[0]),
                }
            )
        if not seeds:
            return []

        centers = np.stack([seed["center"] for seed in seeds], axis=0)
        memberships: list[list[int]] = [[] for _ in seeds]
        for local_index, point_xy in enumerate(group_points[:, :2]):
            eligible = [
                seed_index
                for seed_index, seed in enumerate(seeds)
                if np.all(point_xy >= seed["bbox_min"])
                and np.all(point_xy <= seed["bbox_max"])
            ]
            if not eligible:
                continue
            seed_index = min(
                eligible,
                key=lambda index: float(
                    np.linalg.norm(point_xy - centers[index])
                ),
            )
            memberships[seed_index].append(local_index)

        result: list[np.ndarray] = []
        for members in memberships:
            if len(members) < int(min_points):
                continue
            selected = group[np.asarray(members, dtype=np.int64)]
            selected_extent = np.ptp(points[selected, :2], axis=0)
            if float(max(selected_extent)) >= float(max(np.ptp(group_points[:, :2], axis=0))):
                continue
            result.append(selected)
        return result

    initial = np.arange(points.shape[0], dtype=np.int64)
    if max_horizontal_span_m <= 0.0 or min_gap_m <= 0.0:
        return [initial]

    pending = [initial]
    groups: list[np.ndarray] = []
    while pending:
        group = pending.pop()
        group_points = points[group]
        xy_extent = np.ptp(group_points[:, :2], axis=0)
        axis = int(np.argmax(xy_extent))
        if float(xy_extent[axis]) <= float(max_horizontal_span_m):
            groups.append(group)
            continue
        order = np.argsort(group_points[:, axis])
        sorted_values = group_points[order, axis]
        gaps = np.diff(sorted_values)
        # Search only cuts that leave a complete object-sized population on
        # both sides. A few remote semantic outliers often create the globally
        # largest gap; selecting that invalid cut used to make us keep the
        # entire oversized cluster and miss the real gap between fixtures.
        valid_split_positions = np.arange(
            int(min_points),
            int(sorted_values.size) - int(min_points) + 1,
            dtype=np.int64,
        )
        if valid_split_positions.size:
            valid_gap_values = gaps[valid_split_positions - 1]
            best_valid_index = int(np.argmax(valid_gap_values))
            split_at = int(valid_split_positions[best_valid_index])
            best_valid_gap = float(valid_gap_values[best_valid_index])
        else:
            split_at = 0
            best_valid_gap = 0.0
        if split_at and best_valid_gap >= float(min_gap_m):
            left = group[order[:split_at]]
            right = group[order[split_at:]]
        else:
            # Sparse semantic bridges can connect adjacent fixtures even when
            # the physical gap contains a few mislabeled points. Find a stable
            # low-density cut, while requiring full object-sized groups on
            # both sides.
            bin_count = int(np.clip(np.ceil(float(xy_extent[axis]) / max(min_gap_m / 2.0, 0.08)), 16, 48))
            counts, edges = np.histogram(sorted_values, bins=bin_count)
            cumulative = np.cumsum(counts)
            valid_bins = [
                index
                for index in range(1, bin_count - 1)
                if cumulative[index] >= int(min_points)
                and sorted_values.size - cumulative[index] >= int(min_points)
            ]
            if not valid_bins:
                support_groups = support_surface_seeded_groups(group)
                if support_groups:
                    pending.extend(support_groups)
                    continue
                groups.append(group)
                continue
            median_density = float(np.median(counts))
            valley = min(valid_bins, key=lambda index: (int(counts[index]), abs(index - bin_count / 2.0)))
            if float(counts[valley]) > max(2.0, 0.5 * median_density):
                support_groups = support_surface_seeded_groups(group)
                if support_groups:
                    pending.extend(support_groups)
                    continue
                groups.append(group)
                continue
            cut = float(edges[valley + 1])
            left = group[group_points[:, axis] <= cut]
            right = group[group_points[:, axis] > cut]
        if left.size < int(min_points) or right.size < int(min_points):
            groups.append(group)
            continue
        pending.extend([left, right])
    return sorted(groups, key=lambda item: float(np.mean(points[item, 0])))


def deduplicate_objects(
    objects: list[DreamSceneObject],
    config: ObjectExtractionConfig,
) -> list[DreamSceneObject]:
    accepted: list[DreamSceneObject] = []
    for obj in sorted(objects, key=lambda x: (x.confidence, x.num_points), reverse=True):
        duplicate = False
        for kept_index, kept in enumerate(accepted):
            center_distance = float(np.linalg.norm(obj.center - kept.center))
            iou = bbox_iou_3d(obj.bbox_min, obj.bbox_max, kept.bbox_min, kept.bbox_max)
            same_class = obj.class_name == kept.class_name
            same_large_class_duplicate = (
                same_class
                and float(config.large_object_merge_center_distance) > 0
                and canonical_class_name(obj.class_name) in set(config.pose_ghost_classes)
                and center_distance <= float(config.large_object_merge_center_distance)
            )
            same_class_duplicate = (
                same_class
                and (
                    iou >= config.merge_iou_threshold
                    or center_distance <= config.merge_center_distance
                    or same_large_class_duplicate
                )
            )
            cross_class_duplicate = (
                not same_class
                and (
                    iou >= config.cross_class_nms_iou_threshold
                    or center_distance <= config.cross_class_nms_center_distance
                    or containment_ratio(obj, kept) >= config.cross_class_nms_iou_threshold
                    or containment_ratio(kept, obj) >= config.cross_class_nms_iou_threshold
                )
            )
            if same_class_duplicate:
                accepted[kept_index] = merge_scene_objects(kept, obj, "same_class_spatial_duplicate")
                duplicate = True
                break
            if same_class and looks_like_pose_ghost(obj, kept, config):
                keep_obj, drop_obj = (kept, obj)
                if support_weight(obj) > support_weight(kept):
                    keep_obj, drop_obj = obj, kept
                suppressed = list(keep_obj.geometry_stats.get("pose_inconsistent_suppressed", []))
                suppressed.append(
                    {
                        "object_id": drop_obj.object_id,
                        "class_name": drop_obj.class_name,
                        "num_points": drop_obj.num_points,
                        "source_obs_ids": list(drop_obj.source_obs_ids),
                        "center": [round(float(x), 6) for x in drop_obj.center.tolist()],
                        "bbox_min": [round(float(x), 6) for x in drop_obj.bbox_min.tolist()],
                        "bbox_max": [round(float(x), 6) for x in drop_obj.bbox_max.tolist()],
                        "reason": "same_large_object_pose_inconsistent_candidate",
                    }
                )
                keep_obj.geometry_stats["pose_inconsistent_suppressed"] = suppressed
                keep_obj.geometry_stats["pose_ghost_suppression"] = {
                    "center_distance": round(float(center_distance), 6),
                    "vertical_overlap": round(float(interval_overlap_ratio(obj.bbox_min[2], obj.bbox_max[2], kept.bbox_min[2], kept.bbox_max[2])), 6),
                    "minor_axis_distance": round(float(np.min(np.abs(obj.center[:2] - kept.center[:2]))), 6),
                }
                if keep_obj is obj:
                    accepted[kept_index] = keep_obj
                duplicate = True
                break
            if cross_class_duplicate:
                duplicate = True
                break
        if not duplicate:
            accepted.append(obj)
            if config.max_total_objects > 0 and len(accepted) >= config.max_total_objects:
                break
    accepted.sort(key=lambda x: (x.class_name, x.object_id))
    counts: dict[str, int] = {}
    for obj in accepted:
        key = slugify(obj.class_name)
        counts[key] = counts.get(key, 0) + 1
        obj.object_id = f"{key}_{counts[key]}"
    return accepted


def build_candidates_for_class(
    *,
    class_name: str,
    selected: np.ndarray,
    points: np.ndarray,
    scores: np.ndarray,
    score_margins: np.ndarray | None,
    rgb: np.ndarray | None,
    features_np: np.ndarray,
    obs_ids: np.ndarray | None,
    is_part: bool,
    config: ObjectExtractionConfig,
) -> list[DreamSceneObject]:
    dbscan_eps = class_float_value(config.class_dbscan_eps, class_name, config.dbscan_eps)
    dbscan_min_samples = class_int_value(
        config.class_dbscan_min_samples,
        class_name,
        config.dbscan_min_samples,
    )
    min_points_per_object = class_int_value(
        config.class_min_points_per_object,
        class_name,
        config.min_points_per_object,
    )
    horizontal_slab_enabled = canonical_class_name(class_name) in {
        canonical_class_name(value)
        for value in config.horizontal_slab_classes
    }
    vertical_panel_enabled = canonical_class_name(class_name) in {
        canonical_class_name(value)
        for value in config.vertical_panel_classes
    }
    candidate_min_points = (
        min(
            min_points_per_object,
            horizontal_slab_minimum_points(
                min_points_per_object,
                dbscan_min_samples,
            ),
        )
        if horizontal_slab_enabled
        else min_points_per_object
    )
    if selected.size < dbscan_min_samples:
        return []

    selected_points = points[selected]
    labels = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples).fit_predict(selected_points)
    candidates: list[DreamSceneObject] = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        mask = labels == label
        if int(mask.sum()) < candidate_min_points:
            continue
        raw_cluster_indices = selected[mask]
        raw_cluster_points = points[raw_cluster_indices]
        split_groups = split_cluster_indices_by_horizontal_gaps(
            raw_cluster_points,
            min_points=candidate_min_points,
            max_horizontal_span_m=class_float_value(
                config.class_split_max_horizontal_span_m, class_name, 0.0
            ),
            min_gap_m=class_float_value(config.class_split_min_gap_m, class_name, 0.0),
        )
        for split_group in split_groups:
            cluster_indices = raw_cluster_indices[split_group]
            cluster_points = points[cluster_indices]
            cluster_scores = scores[cluster_indices]
            cluster_score_margins = (
                score_margins[cluster_indices]
                if score_margins is not None
                else None
            )
            cluster_colors = rgb[cluster_indices] if rgb is not None and len(rgb) == len(points) else None
            cluster_features = features_np[cluster_indices]
            cluster_obs_ids = obs_ids[cluster_indices] if obs_ids is not None and len(obs_ids) == len(points) else None
            cluster_points, cluster_indices, cluster_scores, cluster_colors = sample_cluster_points(
                cluster_points,
                cluster_indices,
                cluster_scores,
                cluster_colors,
                config.max_points_per_object,
            )
            object_id = f"{slugify(class_name)}_{len(candidates) + 1}"
            candidate = make_object(
                class_name=class_name,
                object_id=object_id,
                points=cluster_points,
                point_indices=cluster_indices,
                scores=cluster_scores,
                colors=cluster_colors,
                features=cluster_features,
                obs_ids=cluster_obs_ids,
                is_part=is_part,
                config=config,
            )
            if len(split_groups) > 1:
                candidate.geometry_stats["bridge_split"] = {
                    "source_cluster": f"{canonical_class_name(class_name)}:{int(label)}",
                    "segment_count": len(split_groups),
                }
            extent = np.maximum(candidate.bbox_max - candidate.bbox_min, 0.0)
            min_height = class_float_value(config.class_min_height_m, class_name, 0.0)
            min_horizontal_span = class_float_value(
                config.class_min_horizontal_span_m, class_name, 0.0
            )
            min_horizontal_minor_span = class_float_value(
                config.class_min_horizontal_minor_span_m, class_name, 0.0
            )
            max_horizontal_span = class_float_value(
                config.class_max_horizontal_span_m,
                class_name,
                float("inf"),
            )
            max_horizontal_minor_span = class_float_value(
                config.class_max_horizontal_minor_span_m,
                class_name,
                float("inf"),
            )
            max_bbox_min_z = class_float_value(
                config.class_max_bbox_min_z_m, class_name, float("inf")
            )
            normal_geometry_passed = bool(
                candidate.num_points >= min_points_per_object
                and float(extent[2]) >= min_height
                and float(max(extent[0], extent[1])) >= min_horizontal_span
                and float(min(extent[0], extent[1]))
                >= min_horizontal_minor_span
                and float(max(extent[0], extent[1])) <= max_horizontal_span
                and float(min(extent[0], extent[1]))
                <= max_horizontal_minor_span
                and float(candidate.bbox_min[2]) <= max_bbox_min_z
            )
            slab_evidence = None
            if horizontal_slab_enabled and not normal_geometry_passed:
                slab_evidence = horizontal_slab_geometry_evidence(
                    cluster_points,
                    normal_min_points=min_points_per_object,
                    dbscan_min_samples=dbscan_min_samples,
                    min_horizontal_span_m=min_horizontal_span,
                    min_horizontal_minor_span_m=(
                        min_horizontal_minor_span
                    ),
                    mean_score_margin=(
                        None
                        if cluster_score_margins is None
                        else float(cluster_score_margins.mean())
                    ),
                    configured_min_score_margin=config.min_score_margin,
                    source_obs_ids=cluster_obs_ids,
                )
                candidate.geometry_stats["horizontal_slab_prior"] = (
                    slab_evidence
                )
            vertical_panel_evidence = None
            if vertical_panel_enabled:
                vertical_panel_evidence = vertical_panel_geometry_evidence(
                    cluster_points,
                    min_height_m=min_height,
                    min_horizontal_span_m=min_horizontal_span,
                    mean_score_margin=(
                        None
                        if cluster_score_margins is None
                        else float(cluster_score_margins.mean())
                    ),
                    configured_min_score_margin=config.min_score_margin,
                    source_obs_ids=cluster_obs_ids,
                    robust_percentile=config.robust_bbox_percentile,
                )
                candidate.geometry_stats["vertical_panel_prior"] = (
                    vertical_panel_evidence
                )
            geometry_passed = (
                bool((vertical_panel_evidence or {}).get("passed"))
                if vertical_panel_enabled
                else (
                    normal_geometry_passed
                    or bool((slab_evidence or {}).get("passed"))
                )
            )
            if not geometry_passed:
                continue
            candidates.append(candidate)

    candidates.sort(key=lambda x: (x.confidence, x.num_points), reverse=True)
    limit = class_limit(class_name, config)
    return candidates[:limit] if limit > 0 else candidates


def extract_scene_objects(
    *,
    semantic_map: dict[str, Any],
    class_names: list[str],
    competition_class_names: list[str] | None = None,
    part_class_names: set[str],
    encoder: Any,
    config: ObjectExtractionConfig,
    progress: Any | None = None,
) -> list[DreamSceneObject]:
    points = to_numpy(semantic_map["combined_xyz"], np.float32).reshape((-1, 3))
    rgb = normalize_rgb(semantic_map["combined_rgb"]) if "combined_rgb" in semantic_map else None
    obs_ids = to_numpy(semantic_map.get("obs_id"), np.int64).reshape(-1) if "obs_id" in semantic_map else None
    feature_tensor = torch.as_tensor(to_numpy(semantic_map["combined_feats"], np.float32)).float()
    feature_tensor = F.normalize(feature_tensor, p=2, dim=-1)
    features_np = feature_tensor.detach().cpu().numpy().astype(np.float32)

    objects: list[DreamSceneObject] = []
    competitive_selected: dict[str, np.ndarray] = {}
    competitive_scores: dict[str, np.ndarray] = {}
    competitive_margins: dict[str, np.ndarray] = {}
    # Competition-only labels (for example ``wall`` or ``ottoman``) may win a
    # point during open-vocabulary assignment without becoming output objects.
    # This prevents every background point from being forced into one of the
    # task classes while keeping the exported/evaluated vocabulary frozen.
    competitive_vocabulary = list(
        dict.fromkeys([*class_names, *(competition_class_names or [])])
    )
    competitive_classes = [
        class_name
        for class_name in competitive_vocabulary
        if config.competitive_include_part_classes or canonical_class_name(class_name) not in part_class_names
    ]
    if config.competitive_class_assignment and competitive_classes:
        if progress is not None:
            progress(f"[extract] competitive class assignment over {len(competitive_classes)} classes")
        class_score_rows: list[np.ndarray] = []
        for class_name in competitive_classes:
            prompts = list(
                dict.fromkeys(
                    [
                        class_name,
                        *config.class_prompt_aliases.get(
                            canonical_class_name(class_name),
                            (),
                        ),
                    ]
                )
            )
            text_features = encode_text_features(encoder, prompts)
            prompt_scores = (
                (text_features @ feature_tensor.T)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            class_score_rows.append(np.max(prompt_scores, axis=0))
        score_matrix = np.stack(class_score_rows, axis=0)
        order = np.argsort(score_matrix, axis=0)
        best_class = order[-1]
        best_scores = np.take_along_axis(score_matrix, best_class.reshape(1, -1), axis=0).reshape(-1)
        if score_matrix.shape[0] > 1:
            second_scores = np.take_along_axis(score_matrix, order[-2].reshape(1, -1), axis=0).reshape(-1)
        else:
            second_scores = np.full_like(best_scores, -1.0)
        margins = best_scores - second_scores
        for class_idx, class_name in enumerate(competitive_classes):
            min_similarity = class_float_value(config.class_min_similarity, class_name, config.min_similarity)
            mask = (
                (best_class == class_idx)
                & (best_scores >= min_similarity)
                & (margins >= config.min_score_margin)
            )
            selected = np.flatnonzero(mask).astype(np.int64)
            if selected.size > config.topk_per_class:
                order_for_class = np.argsort(best_scores[selected])[::-1][: config.topk_per_class]
                selected = selected[order_for_class]
            competitive_selected[class_name] = selected
            competitive_scores[class_name] = best_scores
            competitive_margins[class_name] = margins

    for class_name in class_names:
        is_part = canonical_class_name(class_name) in part_class_names
        if progress is not None:
            progress(f"[extract] class={class_name}")
        if class_name in competitive_selected:
            scores = competitive_scores[class_name]
            selected = competitive_selected[class_name]
            score_margins = competitive_margins[class_name]
        else:
            prompts = list(
                dict.fromkeys(
                    [
                        class_name,
                        *config.class_prompt_aliases.get(
                            canonical_class_name(class_name),
                            (),
                        ),
                    ]
                )
            )
            if len(prompts) == 1:
                scores = score_points_for_text(feature_tensor, encoder, class_name)
            else:
                text_features = encode_text_features(encoder, prompts)
                scores = np.max(
                    (
                        (text_features @ feature_tensor.T)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    ),
                    axis=0,
                )
            min_similarity = class_float_value(config.class_min_similarity, class_name, config.min_similarity)
            selected = topk_indices(scores, top_k=config.topk_per_class, min_score=min_similarity)
            score_margins = None
        dbscan_min_samples = class_int_value(
            config.class_dbscan_min_samples,
            class_name,
            config.dbscan_min_samples,
        )
        if progress is not None:
            progress(f"  selected_points={selected.size}, dbscan_min_samples={dbscan_min_samples}")
        if selected.size < dbscan_min_samples:
            if progress is not None:
                progress("  skip: insufficient selected points")
            continue

        candidates = build_candidates_for_class(
            class_name=class_name,
            selected=selected,
            points=points,
            scores=scores,
            score_margins=score_margins,
            rgb=rgb,
            features_np=features_np,
            obs_ids=obs_ids,
            is_part=is_part,
            config=config,
        )
        if progress is not None:
            progress(f"  clusters={len(candidates)}")
        objects.extend(candidates)

    return deduplicate_objects(objects, config)
