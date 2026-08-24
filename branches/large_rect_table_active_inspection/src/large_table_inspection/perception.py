"""RGB-D table extent, coverage and object-proposal extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import Camera, SurfaceGrid
from .simulator import SimCapture


@dataclass(frozen=True)
class ObjectProposal:
    proposal_id: str
    bbox_xyxy: tuple[int, int, int, int]
    center_map: tuple[float, float, float]
    bbox_min_map: tuple[float, float, float]
    bbox_max_map: tuple[float, float, float]
    point_count: int
    crop_rgb: np.ndarray

    def vlm_payload(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "crop_rgb": self.crop_rgb,
        }


@dataclass(frozen=True)
class RGBDObservation:
    capture_id: str
    table_points_map: np.ndarray
    observed_surface_indices: frozenset[int]
    table_bounds_xyxy: tuple[float, float, float, float] | None
    proposals: tuple[ObjectProposal, ...]
    annotated_rgb: np.ndarray
    quality: dict[str, Any]


def split_metric_component_indices(
    points_map: np.ndarray,
    *,
    neighbor_radius_m: float,
    minimum_points: int,
) -> tuple[np.ndarray, ...]:
    """Split an image-connected blob using metric XY connectivity.

    Image morphology can join two nearby cans. Metric clustering provides an
    independent instance boundary; a truly touching/occluded blob remains one
    cluster and is handled conservatively by the caller.
    """
    points = np.asarray(points_map, dtype=np.float64).reshape((-1, 3))
    if points.shape[0] < minimum_points:
        return ()
    radius = float(neighbor_radius_m)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("metric component neighbor radius must be positive")
    tree = cKDTree(points[:, :2])
    unseen = set(range(points.shape[0]))
    clusters: list[np.ndarray] = []
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        stack = [seed]
        members = [seed]
        while stack:
            current = stack.pop()
            for neighbor in tree.query_ball_point(points[current, :2], radius):
                neighbor = int(neighbor)
                if neighbor not in unseen:
                    continue
                unseen.remove(neighbor)
                stack.append(neighbor)
                members.append(neighbor)
        if len(members) >= minimum_points:
            clusters.append(np.asarray(sorted(members), dtype=np.int64))
    clusters.sort(
        key=lambda values: (
            float(np.median(points[values, 0])),
            float(np.median(points[values, 1])),
        )
    )
    return tuple(clusters)


def _full_map_xyz(capture: SimCapture, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(capture.depth_m, dtype=np.float64)
    vv, uu = np.indices(depth.shape, dtype=np.float64)
    valid = np.isfinite(depth) & (depth >= camera.min_depth_m) & (depth <= camera.max_depth_m)
    x = (uu - camera.cx) * depth / camera.fx
    y = (vv - camera.cy) * depth / camera.fy
    points_camera = np.stack((x, y, depth), axis=-1)
    points_map = points_camera @ capture.map_T_camera[:3, :3].T + capture.map_T_camera[:3, 3]
    return points_map, valid


def extract_rgbd_observation(
    capture: SimCapture,
    *,
    camera: Camera,
    grid: SurfaceGrid,
    coarse_bounds_xyxy: Sequence[float],
    support_z_m: float,
    inspection_config: Mapping[str, Any],
) -> RGBDObservation:
    points_map, valid_depth = _full_map_xyz(capture, camera)
    x0, y0, x1, y1 = (float(value) for value in coarse_bounds_xyxy)
    within_prior = (
        (points_map[..., 0] >= x0 - 0.08)
        & (points_map[..., 0] <= x1 + 0.08)
        & (points_map[..., 1] >= y0 - 0.08)
        & (points_map[..., 1] <= y1 + 0.08)
    )
    plane_tolerance = 0.012
    table_mask = (
        valid_depth
        & within_prior
        & (np.abs(points_map[..., 2] - float(support_z_m)) <= plane_tolerance)
    )
    # A small close joins sparsely sampled depth without inventing table beyond
    # measured pixels; coverage is still computed from the original mask.
    table_pixels = int(np.count_nonzero(table_mask))
    table_points = points_map[table_mask]
    sampled_table = table_points[:: max(1, table_points.shape[0] // 60000 + 1)]
    table_points_camera = (
        np.linalg.inv(capture.map_T_camera)
        @ np.column_stack((sampled_table, np.ones(sampled_table.shape[0]))).T
    ).T[:, :3]
    reference_height_m = float(
        inspection_config.get("reference_fine_object_height_m", 0.12)
    )
    minimum_height_px = float(
        inspection_config.get("minimum_reference_object_height_px", 0.0)
    )
    predicted_height_px = camera.fy * reference_height_m / np.maximum(
        table_points_camera[:, 2], 1.0e-6
    )
    fine_resolution_points = sampled_table[predicted_height_px >= minimum_height_px]
    observed = grid.indices_for_points(fine_resolution_points)
    bounds: tuple[float, float, float, float] | None = None
    if table_points.shape[0] >= 100:
        quantiles = np.quantile(table_points[:, :2], [0.002, 0.998], axis=0)
        bounds = (
            float(quantiles[0, 0]),
            float(quantiles[0, 1]),
            float(quantiles[1, 0]),
            float(quantiles[1, 1]),
        )

    min_height = float(inspection_config["above_table_min_m"])
    max_height = float(inspection_config["above_table_max_m"])
    object_mask = (
        valid_depth
        & within_prior
        & (points_map[..., 2] >= support_z_m + min_height)
        & (points_map[..., 2] <= support_z_m + max_height)
    ).astype(np.uint8)
    object_mask = cv2.morphologyEx(
        object_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    object_mask = cv2.morphologyEx(
        object_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        object_mask, connectivity=8
    )
    proposals: list[ObjectProposal] = []
    metric_split_count = 0
    rejected_unsplit_oversized_count = 0
    minimum_pixels = int(inspection_config["minimum_component_pixels"])
    maximum_pixels = int(inspection_config["maximum_component_pixels"])
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if not minimum_pixels <= area <= maximum_pixels:
            continue
        component_pixel_yx = np.column_stack(np.where(labels == component))
        component_points = points_map[labels == component]
        if component_points.shape[0] < minimum_pixels:
            continue
        planar_span = np.ptp(np.quantile(component_points[:, :2], [0.02, 0.98], axis=0), axis=0)
        maximum_span = float(
            inspection_config.get("maximum_single_object_planar_span_m", 0.11)
        )
        component_is_oversized = bool(np.max(planar_span) > maximum_span)
        clusters = (np.arange(component_points.shape[0], dtype=np.int64),)
        if component_is_oversized:
            split = split_metric_component_indices(
                component_points,
                neighbor_radius_m=float(
                    inspection_config.get("proposal_cluster_neighbor_radius_m", 0.012)
                ),
                minimum_points=minimum_pixels,
            )
            if len(split) >= 2:
                clusters = split
                metric_split_count += 1
            elif bool(
                inspection_config.get("reject_unsplit_oversized_components", True)
            ):
                rejected_unsplit_oversized_count += 1
                continue
        for cluster_indices in clusters:
            cluster_points = component_points[cluster_indices]
            cluster_pixels = component_pixel_yx[cluster_indices]
            if not minimum_pixels <= cluster_points.shape[0] <= maximum_pixels:
                continue
            ys = cluster_pixels[:, 0]
            xs = cluster_pixels[:, 1]
            x = int(np.min(xs))
            y = int(np.min(ys))
            width = int(np.max(xs) - x + 1)
            height = int(np.max(ys) - y + 1)
            if width < 3 or height < 5:
                continue
            # Robust center remains stable under grazing-angle depth outliers.
            center = np.median(cluster_points, axis=0)
            lower = np.quantile(cluster_points, 0.02, axis=0)
            upper = np.quantile(cluster_points, 0.98, axis=0)
            padding = max(3, int(round(0.10 * max(width, height))))
            x0_crop = max(0, x - padding)
            y0_crop = max(0, y - padding)
            x1_crop = min(camera.width - 1, x + width - 1 + padding)
            y1_crop = min(camera.height - 1, y + height - 1 + padding)
            proposals.append(
                ObjectProposal(
                    proposal_id="",
                    bbox_xyxy=(x, y, x + width - 1, y + height - 1),
                    center_map=tuple(float(value) for value in center),
                    bbox_min_map=tuple(float(value) for value in lower),
                    bbox_max_map=tuple(float(value) for value in upper),
                    point_count=int(cluster_points.shape[0]),
                    crop_rgb=capture.rgb[
                        y0_crop : y1_crop + 1, x0_crop : x1_crop + 1
                    ].copy(),
                )
            )
    proposals.sort(key=lambda item: (item.bbox_xyxy[0], item.bbox_xyxy[1]))
    proposals = [
        ObjectProposal(
            proposal_id=f"P{index + 1}",
            bbox_xyxy=item.bbox_xyxy,
            center_map=item.center_map,
            bbox_min_map=item.bbox_min_map,
            bbox_max_map=item.bbox_max_map,
            point_count=item.point_count,
            crop_rgb=item.crop_rgb,
        )
        for index, item in enumerate(proposals)
    ]
    annotated = capture.rgb.copy()
    palette = [(255, 150, 20), (40, 220, 255), (210, 100, 255), (80, 240, 120)]
    for index, proposal in enumerate(proposals):
        color = palette[index % len(palette)]
        x0_box, y0_box, x1_box, y1_box = proposal.bbox_xyxy
        cv2.rectangle(annotated, (x0_box, y0_box), (x1_box, y1_box), color, 2)
        cv2.rectangle(
            annotated,
            (x0_box, max(0, y0_box - 23)),
            (x0_box + 42, y0_box),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            proposal.proposal_id,
            (x0_box + 4, max(15, y0_box - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (15, 20, 25),
            2,
            cv2.LINE_AA,
        )
    quality = {
        "valid_depth_ratio": float(np.mean(valid_depth)),
        "table_pixel_count": table_pixels,
        "table_point_count": int(table_points.shape[0]),
        "observed_surface_cell_count": len(observed),
        "fine_resolution_table_point_count": int(fine_resolution_points.shape[0]),
        "minimum_reference_object_height_px": minimum_height_px,
        "proposal_count": len(proposals),
        "metric_split_component_count": metric_split_count,
        "rejected_unsplit_oversized_component_count": rejected_unsplit_oversized_count,
        "table_geometry_valid": bool(table_points.shape[0] >= 100),
    }
    return RGBDObservation(
        capture_id=capture.capture_id,
        table_points_map=sampled_table,
        observed_surface_indices=frozenset(observed),
        table_bounds_xyxy=bounds,
        proposals=tuple(proposals),
        annotated_rgb=annotated,
        quality=quality,
    )


__all__ = [
    "ObjectProposal",
    "RGBDObservation",
    "extract_rgbd_observation",
    "split_metric_component_indices",
]
