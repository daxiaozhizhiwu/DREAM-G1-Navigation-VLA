#!/usr/bin/env python3
"""Consume the G1 operation RGB-D fanout and optionally run FoundationPose.

With ``--target-config`` this is a real FoundationPose register/track service.
Without it the same input boundary runs in decode-profile mode so transport and
decode performance can be measured before metric object assets are available.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.frame_conventions import validate_rigid_transform  # noqa: E402
from dream.twin.foundationpose_stream import validate_disjoint_instance_masks  # noqa: E402
from dream.twin.coke_target_bootstrap import load_bootstrap_frame  # noqa: E402
from dream.twin.g1_camera import (  # noqa: E402
    G1CameraExtrinsic,
    load_g1_camera_extrinsic,
    reference_T_camera_from_rgbd_header,
)
from dream.twin.map_reference_alignment import (  # noqa: E402
    MapReferenceAlignment,
    map_pose_from_reference,
)
from dream.twin.live_map_session import LiveMapSessionContract  # noqa: E402
from dream.twin.timestamped_map_pose import (  # noqa: E402
    TimestampedMapPoseBuffer,
    drain_ready_pose_callbacks,
    timestamped_map_pose_from_odometry,
)
from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    associate_tracks,
    depth_instance_proposals,
)
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402
from dream.twin.se3_temporal_gate import PoseContinuityGate  # noqa: E402


MAXIMUM_SUPPORTED_TARGETS = 32


def select_round_robin_targets(
    targets: list[tuple[dict[str, Any], np.ndarray]],
    *,
    cursor: int,
    maximum_per_frame: int,
) -> tuple[list[tuple[dict[str, Any], np.ndarray]], int]:
    """Select a bounded fair subset so many objects cannot stall RGB-D."""

    if not targets:
        return [], 0
    count = min(len(targets), max(1, int(maximum_per_frame)))
    start = int(cursor) % len(targets)
    selected = [targets[(start + offset) % len(targets)] for offset in range(count)]
    return selected, (start + count) % len(targets)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def recovery_proposal_rejection(
    proposal: Any,
    *,
    image_width: int,
    image_height: int,
    maximum_area_ratio: float,
    maximum_width_ratio: float,
    maximum_height_ratio: float,
    maximum_world_span_m: float,
) -> str | None:
    """Reject recovery masks that are physically incompatible with a small object.

    The generic above-table depth segmentation can merge a can with a hand,
    forearm, or table edge.  Feeding that merged mask to registration creates a
    plausible-looking but wrong pose jump.  The bootstrap VLM mask remains the
    identity authority; these checks apply only to later geometric recovery.
    """

    _x, _y, width, height = proposal.bbox_xywh
    image_area = max(1, int(image_width) * int(image_height))
    if float(proposal.pixels) / image_area > float(maximum_area_ratio):
        return "proposal_image_area_too_large"
    if float(width) / max(1, int(image_width)) > float(maximum_width_ratio):
        return "proposal_bbox_width_too_large"
    if float(height) / max(1, int(image_height)) > float(maximum_height_ratio):
        return "proposal_bbox_height_too_large"
    extent = np.asarray(getattr(proposal, "world_extent_m", (0.0, 0.0, 0.0)))
    if (
        float(maximum_world_span_m) > 0.0
        and extent.shape == (3,)
        and np.isfinite(extent).all()
        and float(np.max(extent)) > float(maximum_world_span_m)
    ):
        return "proposal_world_span_too_large"
    return None


def camera_pose_depth_rejection(
    camera_T_object: np.ndarray,
    model_center_m: np.ndarray,
    intrinsics: np.ndarray,
    depth_m: np.ndarray,
    *,
    maximum_depth_residual_m: float = 0.10,
    patch_radius_px: int = 8,
) -> tuple[str | None, dict[str, Any]]:
    """Reject a tracker pose that is incompatible with the current depth image.

    FoundationPose ``track_one`` has no calibrated confidence score and can
    drift smoothly for many frames.  A temporal-speed gate therefore cannot
    distinguish a slowly diverging pose from real hand motion.  This check is
    deliberately independent of table geometry and object orientation: it
    projects the metric mesh centre into the *current* RGB-D frame and requires
    measured depth at that pixel to agree with the predicted camera depth.
    """

    transform = validate_rigid_transform(
        np.asarray(camera_T_object, dtype=np.float64), "camera_T_object"
    )
    center = np.asarray(model_center_m, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float32)
    if center.shape != (3,) or K.shape != (3, 3) or depth.ndim != 2:
        raise ValueError("invalid camera-depth validation inputs")
    center_camera = transform[:3, :3] @ center + transform[:3, 3]
    predicted_depth = float(center_camera[2])
    details: dict[str, Any] = {
        "predicted_center_camera_m": center_camera.astype(float).tolist(),
        "maximum_depth_residual_m": float(maximum_depth_residual_m),
    }
    if not np.isfinite(center_camera).all() or not 0.15 <= predicted_depth <= 4.0:
        return "predicted_object_behind_or_outside_rgbd_range", details

    u = float(K[0, 0] * center_camera[0] / predicted_depth + K[0, 2])
    v = float(K[1, 1] * center_camera[1] / predicted_depth + K[1, 2])
    details["projected_center_uv"] = [u, v]
    height, width = depth.shape
    radius = max(1, int(patch_radius_px))
    column = int(round(u))
    row = int(round(v))
    if not (radius <= column < width - radius and radius <= row < height - radius):
        return "projected_object_center_outside_rgbd", details

    patch = depth[row - radius : row + radius + 1, column - radius : column + radius + 1]
    valid = patch[np.isfinite(patch) & (patch > 0.15) & (patch < 4.0)]
    details["valid_depth_pixels"] = int(valid.size)
    if valid.size < max(8, radius):
        return "insufficient_depth_at_projected_object", details
    # The mesh origin may be at the can bottom while observed depth lies on its
    # front surface.  A lower percentile represents that visible surface and
    # the residual threshold includes the 29 mm can radius.
    observed_depth = float(np.percentile(valid, 30.0))
    residual = abs(observed_depth - predicted_depth)
    details.update(
        {
            "observed_depth_m": observed_depth,
            "depth_residual_m": residual,
        }
    )
    if residual > float(maximum_depth_residual_m):
        return "projected_pose_depth_inconsistent", details
    return None, details


def red_coke_instance_masks(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    *,
    minimum_pixels: int = 500,
    maximum_pixels: int = 15000,
) -> list[dict[str, Any]]:
    """Return fast current-frame Coke candidates without invoking a VLM.

    This is only a lost-track recovery proposal generator for the known red
    demonstration cans.  Persistent IDs still originate from the original
    VLM/SAM bootstrap and assignment remains nearest to the last accepted
    image projection.
    """

    image = np.asarray(rgb, dtype=np.uint8)
    depth = np.asarray(depth_m, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or depth.shape != image.shape[:2]:
        raise ValueError("RGB and depth shapes do not match for color recovery")
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = (
        ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 168))
        & (hsv[..., 1] >= 90)
        & (hsv[..., 2] >= 45)
    ).astype(np.uint8) * 255
    red = cv2.morphologyEx(
        red,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 13)),
    )
    red = cv2.morphologyEx(
        red,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(red)
    proposals: list[dict[str, Any]] = []
    height, width = depth.shape
    for index in range(1, count):
        x, y, box_width, box_height, pixels = (
            int(value) for value in stats[index]
        )
        if not int(minimum_pixels) <= pixels <= int(maximum_pixels):
            continue
        if not (15 <= box_width <= 150 and 20 <= box_height <= 200):
            continue
        if x <= 1 or y <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1:
            continue
        aspect = float(box_height) / max(1.0, float(box_width))
        if not 0.55 <= aspect <= 4.5:
            continue
        mask = labels == index
        valid_depth = depth[mask & np.isfinite(depth) & (depth > 0.15) & (depth < 3.0)]
        if valid_depth.size < max(80, pixels // 4):
            continue
        proposals.append(
            {
                "mask": mask,
                "bbox_xywh": [x, y, box_width, box_height],
                "centroid_uv": centroids[index].astype(float).tolist(),
                "pixels": pixels,
                "median_depth_m": float(np.median(valid_depth)),
            }
        )
    return proposals


def projected_mesh_center_uv(
    camera_T_object: np.ndarray,
    model_center_m: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray | None:
    """Project one tracked model centre without consulting scene geometry."""

    pose = validate_rigid_transform(
        np.asarray(camera_T_object, dtype=np.float64), "camera_T_object"
    )
    center = np.asarray(model_center_m, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    camera_center = pose[:3, :3] @ center + pose[:3, 3]
    if (
        center.shape != (3,)
        or K.shape != (3, 3)
        or not np.isfinite(camera_center).all()
        or camera_center[2] <= 0.15
    ):
        return None
    return np.asarray(
        [
            K[0, 0] * camera_center[0] / camera_center[2] + K[0, 2],
            K[1, 1] * camera_center[1] / camera_center[2] + K[1, 2],
        ],
        dtype=np.float64,
    )


def planar_reference_T_base(reference_T_base: np.ndarray) -> np.ndarray:
    """Keep ground-plane x/y/yaw and discard gait-induced z/roll/pitch."""

    pose = validate_rigid_transform(
        np.asarray(reference_T_base, dtype=np.float64), "reference_T_base"
    )
    yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    planar = np.eye(4, dtype=np.float64)
    planar[:3, :3] = np.asarray(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    planar[:2, 3] = pose[:2, 3]
    return planar


class RgbdVisualOdometry:
    """Short-horizon RGB-D camera motion for a run-local object demo.

    The G1 ``/dog_odom`` stream does not observe the manually changed heading.
    Background RGB features with previous-frame metric depth provide the
    missing camera rotation without treating either red can as a landmark.
    """

    def __init__(self) -> None:
        self.orb = cv2.ORB_create(
            nfeatures=1800,
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=10,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous_gray: np.ndarray | None = None
        self.previous_depth_m: np.ndarray | None = None
        self.previous_keypoints: list[Any] = []
        self.previous_descriptors: np.ndarray | None = None
        self.session_T_camera: np.ndarray | None = None
        self.keyframes: list[dict[str, Any]] = []
        self.accepted = 0
        self.keyframe_relocalizations = 0
        self.keyframe_attempts = 0
        self.rejected: Counter[str] = Counter()
        self.inlier_counts: list[float] = []
        self.inlier_ratios: list[float] = []
        self.rotation_deg: list[float] = []
        self.translation_m: list[float] = []

    @staticmethod
    def _feature_mask(rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
        red = (
            ((hsv[..., 0] <= 14) | (hsv[..., 0] >= 166))
            & (hsv[..., 1] >= 70)
            & (hsv[..., 2] >= 35)
        ).astype(np.uint8) * 255
        red = cv2.dilate(
            red,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        )
        return cv2.bitwise_not(red)

    def reset(self) -> None:
        self.previous_gray = None
        self.previous_depth_m = None
        self.previous_keypoints = []
        self.previous_descriptors = None
        self.session_T_camera = None
        self.keyframes = []

    def _store_frame(
        self,
        gray: np.ndarray,
        depth_m: np.ndarray,
        keypoints: list[Any],
        descriptors: np.ndarray | None,
    ) -> None:
        self.previous_gray = gray
        self.previous_depth_m = np.asarray(depth_m, dtype=np.float32).copy()
        self.previous_keypoints = keypoints
        self.previous_descriptors = descriptors

    def _maybe_add_keyframe(
        self,
        depth_m: np.ndarray,
        keypoints: list[Any],
        descriptors: np.ndarray | None,
        session_T_camera: np.ndarray,
        *,
        force: bool = False,
    ) -> None:
        if descriptors is None or len(keypoints) < 180:
            return
        if not force and self.accepted % 45 != 0:
            return
        self.keyframes.append(
            {
                "depth_m": np.asarray(depth_m, dtype=np.float32).copy(),
                "keypoints": list(keypoints),
                "descriptors": descriptors.copy(),
                "session_T_camera": np.asarray(
                    session_T_camera, dtype=np.float64
                ).copy(),
            }
        )
        del self.keyframes[:-8]

    def _estimate_current_T_source(
        self,
        source_depth_m: np.ndarray,
        source_keypoints: list[Any],
        source_descriptors: np.ndarray,
        current_keypoints: list[Any],
        current_descriptors: np.ndarray,
        intrinsics: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        K = np.asarray(intrinsics, dtype=np.float64)
        pairs = self.matcher.knnMatch(source_descriptors, current_descriptors, k=2)
        matches = [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < 0.75 * second.distance
        ]
        object_points = []
        image_points = []
        for match in matches:
            u, v = source_keypoints[match.queryIdx].pt
            column, row = int(round(u)), int(round(v))
            if not (
                0 <= row < source_depth_m.shape[0]
                and 0 <= column < source_depth_m.shape[1]
            ):
                continue
            z = float(source_depth_m[row, column])
            if not np.isfinite(z) or not 0.25 < z < 4.0:
                continue
            object_points.append(
                [
                    (u - K[0, 2]) * z / K[0, 0],
                    (v - K[1, 2]) * z / K[1, 1],
                    z,
                ]
            )
            image_points.append(current_keypoints[match.trainIdx].pt)
        if len(object_points) < 35:
            raise ValueError("insufficient_metric_feature_matches")
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.asarray(object_points, dtype=np.float32),
            np.asarray(image_points, dtype=np.float32),
            K,
            None,
            iterationsCount=120,
            reprojectionError=3.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or inliers is None or len(inliers) < 25:
            raise ValueError("rgbd_pnp_inliers_below_gate")
        inlier_ratio = float(len(inliers) / len(object_points))
        if inlier_ratio < 0.40:
            raise ValueError("rgbd_pnp_inlier_ratio_below_gate")
        rotation, _ = cv2.Rodrigues(rvec)
        current_T_source = np.eye(4, dtype=np.float64)
        current_T_source[:3, :3] = rotation
        current_T_source[:3, 3] = np.asarray(tvec).reshape(3)
        angle_deg = math.degrees(
            math.acos(
                float(
                    np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
                )
            )
        )
        distance_m = float(np.linalg.norm(current_T_source[:3, 3]))
        if angle_deg > 20.0 or distance_m > 0.20:
            raise ValueError("rgbd_visual_motion_step_exceeds_gate")
        return current_T_source, {
            "metric_matches": len(object_points),
            "inliers": int(len(inliers)),
            "inlier_ratio": inlier_ratio,
            "rotation_deg": angle_deg,
            "translation_m": distance_m,
        }

    def update(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        fallback_session_T_camera: np.ndarray,
        *,
        force_reset: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if force_reset:
            self.reset()
        fallback = validate_rigid_transform(
            np.asarray(fallback_session_T_camera, dtype=np.float64),
            "fallback_session_T_camera",
        )
        K = np.asarray(intrinsics, dtype=np.float64)
        gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(
            gray, self._feature_mask(rgb)
        )
        keypoints = list(keypoints or [])
        if (
            self.previous_gray is None
            or self.previous_depth_m is None
            or self.previous_descriptors is None
            or descriptors is None
            or self.session_T_camera is None
        ):
            self.session_T_camera = fallback.copy()
            self._store_frame(gray, depth_m, keypoints, descriptors)
            self._maybe_add_keyframe(
                depth_m,
                keypoints,
                descriptors,
                self.session_T_camera,
                force=True,
            )
            return self.session_T_camera.copy(), {
                "status": "initialized",
                "features": len(keypoints),
                "force_reset": force_reset,
            }
        if len(keypoints) < 35:
            reason = "insufficient_current_frame_features"
            self.rejected[reason] += 1
            return self.session_T_camera.copy(), {
                "status": "held_after_rejection",
                "reason": reason,
                "features": len(keypoints),
                "historical_keyframes": len(self.keyframes),
            }
        sources = [
            (
                "previous_frame",
                self.previous_depth_m,
                self.previous_keypoints,
                self.previous_descriptors,
                self.session_T_camera.copy(),
            )
        ]
        sources.extend(
            (
                "historical_keyframe",
                item["depth_m"],
                item["keypoints"],
                item["descriptors"],
                item["session_T_camera"],
            )
            for item in reversed(self.keyframes)
        )
        failures: list[str] = []
        for source_kind, source_depth, source_keypoints, source_descriptors, source_pose in sources:
            if source_kind == "historical_keyframe":
                self.keyframe_attempts += 1
            try:
                current_T_source, metrics = self._estimate_current_T_source(
                    source_depth,
                    source_keypoints,
                    source_descriptors,
                    keypoints,
                    descriptors,
                    K,
                )
            except (cv2.error, ValueError) as exc:
                failures.append(str(exc))
                continue
            self.session_T_camera = validate_rigid_transform(
                source_pose @ np.linalg.inv(current_T_source),
                "visual_odometry_session_T_camera",
            )
            self._store_frame(gray, depth_m, keypoints, descriptors)
            self.accepted += 1
            if source_kind == "historical_keyframe":
                self.keyframe_relocalizations += 1
            self.inlier_counts.append(float(metrics["inliers"]))
            self.inlier_ratios.append(float(metrics["inlier_ratio"]))
            self.rotation_deg.append(float(metrics["rotation_deg"]))
            self.translation_m.append(float(metrics["translation_m"]))
            self._maybe_add_keyframe(
                depth_m,
                keypoints,
                descriptors,
                self.session_T_camera,
            )
            return self.session_T_camera.copy(), {
                "status": (
                    "relocalized_keyframe"
                    if source_kind == "historical_keyframe"
                    else "accepted"
                ),
                "source": source_kind,
                "features": len(keypoints),
                **metrics,
            }
        reason = failures[0] if failures else "no_visual_odometry_source"
        self.rejected[reason] += 1
        return self.session_T_camera.copy(), {
            "status": "held_after_rejection",
            "reason": reason,
            "features": len(keypoints),
            "historical_keyframes": len(self.keyframes),
        }

    def report(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "historical_keyframes": len(self.keyframes),
            "keyframe_attempts": self.keyframe_attempts,
            "keyframe_relocalizations": self.keyframe_relocalizations,
            "rejected": dict(self.rejected),
            "inlier_count": distribution(self.inlier_counts),
            "inlier_ratio": distribution(self.inlier_ratios),
            "rotation_deg_per_frame": distribution(self.rotation_deg),
            "translation_m_per_frame": distribution(self.translation_m),
            "red_can_features_excluded": True,
        }


def observed_mask_lowest_map_z(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    map_T_camera: np.ndarray,
    *,
    percentile: float = 2.0,
) -> float:
    """Robust lower visible surface height from aligned RGB-D evidence."""

    selection = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    rows, columns = np.nonzero(
        selection & np.isfinite(depth) & (depth > 0.15) & (depth < 3.0)
    )
    if rows.size < 120:
        raise ValueError("insufficient_mask_depth_for_support_contact")
    z = depth[rows, columns]
    camera_points = np.column_stack(
        (
            (columns - K[0, 2]) * z / K[0, 0],
            (rows - K[1, 2]) * z / K[1, 1],
            z,
            np.ones(rows.size),
        )
    )
    map_points = (
        validate_rigid_transform(map_T_camera, "map_T_camera")
        @ camera_points.T
    ).T
    return float(np.percentile(map_points[:, 2], float(percentile)))


def associate_color_proposals(
    object_ids: list[str],
    predicted_uv_by_object: dict[str, np.ndarray],
    proposals: list[dict[str, Any]],
    *,
    maximum_distance_px: float,
    ordered_bootstrap_object_ids: list[str] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """One-to-one instance assignment anchored by the previous track.

    Left-to-right ordering is allowed exactly once when no live pose exists.
    Afterwards identity follows the previous projected centre, so two moving
    cans cannot both consume one mask or silently exchange masks merely because
    their horizontal ordering changes.
    """

    assignment: dict[str, int] = {}
    distances: dict[str, float] = {}
    pairs: list[tuple[float, str, int]] = []
    for object_id in object_ids:
        predicted = predicted_uv_by_object.get(object_id)
        if predicted is None:
            continue
        predicted = np.asarray(predicted, dtype=np.float64)
        if predicted.shape != (2,) or not np.isfinite(predicted).all():
            continue
        for proposal_index, proposal in enumerate(proposals):
            centroid = np.asarray(proposal["centroid_uv"], dtype=np.float64)
            distance = float(np.linalg.norm(predicted - centroid))
            if distance <= float(maximum_distance_px):
                pairs.append((distance, object_id, proposal_index))
    used_objects: set[str] = set()
    used_proposals: set[int] = set()
    for distance, object_id, proposal_index in sorted(pairs):
        if object_id in used_objects or proposal_index in used_proposals:
            continue
        assignment[object_id] = proposal_index
        distances[object_id] = distance
        used_objects.add(object_id)
        used_proposals.add(proposal_index)

    ordered_objects = [
        object_id
        for object_id in (ordered_bootstrap_object_ids or [])
        if object_id not in used_objects
    ]
    if ordered_objects:
        ordered_proposals = sorted(
            (
                index
                for index in range(len(proposals))
                if index not in used_proposals
            ),
            key=lambda index: float(proposals[index]["centroid_uv"][0]),
        )
        if len(ordered_proposals) >= len(ordered_objects):
            for object_id, proposal_index in zip(
                ordered_objects, ordered_proposals
            ):
                assignment[object_id] = proposal_index
                distances[object_id] = 0.0
    return assignment, distances


def write_red_tracking_overlay(
    rgb: np.ndarray,
    proposals: list[dict[str, Any]],
    assignment: dict[str, int],
    output_path: Path,
) -> None:
    """Atomically expose the live non-VLM instance association for review."""

    image = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    colors = ((40, 220, 255), (80, 230, 80), (255, 140, 40), (220, 80, 220))
    proposal_to_object = {
        proposal_index: object_id
        for object_id, proposal_index in assignment.items()
    }
    for proposal_index, proposal in enumerate(proposals):
        color = colors[proposal_index % len(colors)]
        mask = np.asarray(proposal["mask"], dtype=bool)
        tint = np.zeros_like(image)
        tint[:] = color
        image[mask] = (
            image[mask].astype(np.float32) * 0.60
            + tint[mask].astype(np.float32) * 0.40
        ).astype(np.uint8)
        x, y, width, height = (
            int(value) for value in proposal["bbox_xywh"]
        )
        cv2.rectangle(
            image, (x, y), (x + width, y + height), color, 2, cv2.LINE_AA
        )
        object_id = proposal_to_object.get(
            proposal_index, "detected_mask_tracker_independent"
        )
        cv2.putText(
            image,
            f"{object_id} red-mask depth={proposal['median_depth_m']:.3f}m",
            (x, max(20, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        "NON-VLM LIVE RED INSTANCE MASKS + ONE-TO-ONE TRACK ASSOCIATION",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (40, 255, 40),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.png")
    if not cv2.imwrite(str(temporary), image):
        raise RuntimeError(f"failed to write tracking overlay: {temporary}")
    os.replace(temporary, output_path)


def advance_current_red_bootstrap_confirmation(
    proposals: list[dict[str, Any]],
    *,
    expected_instances: int,
    previous_centroids: np.ndarray | None,
    current_streak: int,
    minimum_separation_px: float,
    maximum_centroid_jitter_px: float,
    required_frames: int,
) -> tuple[bool, int, np.ndarray | None, str | None]:
    """Require a stable, complete multi-instance observation before register."""

    if len(proposals) != int(expected_instances):
        return False, 0, None, "bootstrap_instance_count_mismatch"
    centroids = np.asarray(
        sorted(
            (proposal["centroid_uv"] for proposal in proposals),
            key=lambda value: float(value[0]),
        ),
        dtype=np.float64,
    )
    if len(centroids) > 1:
        minimum_separation = min(
            float(np.linalg.norm(right - left))
            for index, left in enumerate(centroids)
            for right in centroids[index + 1 :]
        )
        if minimum_separation < float(minimum_separation_px):
            return False, 0, None, "bootstrap_instances_too_close"
    stable = bool(
        previous_centroids is not None
        and np.asarray(previous_centroids).shape == centroids.shape
        and float(
            np.max(
                np.linalg.norm(
                    centroids - np.asarray(previous_centroids), axis=1
                )
            )
        )
        <= float(maximum_centroid_jitter_px)
    )
    streak = int(current_streak) + 1 if stable else 1
    return bool(streak >= int(required_frames)), streak, centroids, None


def mask_principal_axis_camera(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Measure the can's long axis from its current masked metric point cloud."""

    selection = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float32)
    K = np.asarray(intrinsics, dtype=np.float64)
    rows, columns = np.nonzero(
        selection & np.isfinite(depth) & (depth > 0.15) & (depth < 3.0)
    )
    if rows.size < 120:
        raise ValueError("insufficient_mask_depth_for_principal_axis")
    z = depth[rows, columns].astype(np.float64)
    points = np.column_stack(
        (
            (columns - K[0, 2]) * z / K[0, 0],
            (rows - K[1, 2]) * z / K[1, 1],
            z,
        )
    )
    median = np.median(points, axis=0)
    radii = np.linalg.norm(points - median, axis=1)
    points = points[radii <= np.percentile(radii, 90.0)]
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    ratio = float(eigenvalues[-1] / max(eigenvalues[-2], 1.0e-12))
    if ratio < 1.6:
        raise ValueError("mask_principal_axis_not_observable")
    axis = eigenvectors[:, -1]
    axis /= np.linalg.norm(axis)
    return axis, {
        "eigenvalues_m2": eigenvalues.astype(float).tolist(),
        "principal_to_secondary_ratio": ratio,
        "axis_camera": axis.astype(float).tolist(),
        "point_count": int(points.shape[0]),
    }


def align_object_z_to_measured_axis(
    camera_T_object: np.ndarray,
    measured_axis_camera: np.ndarray,
    *,
    preferred_axis_camera: np.ndarray | None = None,
    model_center_m: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Align the can axis continuously and preserve its geometric centre.

    PCA supplies an undirected axis. The first live bootstrap may use gravity
    only to resolve top-vs-bottom; later frames use the previous accepted axis,
    so a real continuous hand flip remains continuous and can end upside down.
    """

    pose = validate_rigid_transform(
        np.asarray(camera_T_object, dtype=np.float64), "camera_T_object"
    ).copy()
    source = pose[:3, 2].copy()
    source /= np.linalg.norm(source)
    target = np.asarray(measured_axis_camera, dtype=np.float64).copy()
    target /= np.linalg.norm(target)
    sign_reference = (
        source
        if preferred_axis_camera is None
        else np.asarray(preferred_axis_camera, dtype=np.float64)
    )
    sign_reference = sign_reference / np.linalg.norm(sign_reference)
    if float(np.dot(sign_reference, target)) < 0.0:
        target = -target
    center = None
    if model_center_m is not None:
        model_center = np.asarray(model_center_m, dtype=np.float64)
        if model_center.shape != (3,) or not np.isfinite(model_center).all():
            raise ValueError("model_center_m must contain three finite values")
        center = pose[:3, :3] @ model_center + pose[:3, 3]
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cosine)))
    correction = rotation_aligning_vectors(source, target)
    pose[:3, :3] = correction @ pose[:3, :3]
    if center is not None:
        pose[:3, 3] = center - pose[:3, :3] @ model_center
    return validate_rigid_transform(pose, "axis_aligned_camera_T_object"), angle_deg


def rotation_aligning_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the shortest proper rotation mapping one unit vector to another."""

    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    if cosine > 1.0 - 1.0e-10:
        return np.eye(3, dtype=np.float64)
    if cosine < -1.0 + 1.0e-10:
        helper = np.asarray([1.0, 0.0, 0.0])
        if abs(float(left[0])) > 0.8:
            helper = np.asarray([0.0, 1.0, 0.0])
        axis = np.cross(left, helper)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    cross = np.cross(left, right)
    sine = float(np.linalg.norm(cross))
    skew = np.asarray(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / (sine * sine))


def bootstrap_local_z_origin_offset(
    map_T_object: np.ndarray,
    *,
    support_z_m: float,
    maximum_correction_m: float,
) -> float:
    """Calibrate a fixed local asset-origin offset from initial contact."""

    pose = validate_rigid_transform(
        np.asarray(map_T_object, dtype=np.float64), "map_T_object"
    )
    local_axis_world_z = float(pose[2, 2])
    if abs(local_axis_world_z) < 0.5:
        raise ValueError("bootstrap_object_axis_not_near_support_normal")
    offset = (float(support_z_m) - float(pose[2, 3])) / local_axis_world_z
    if abs(offset) > float(maximum_correction_m):
        raise ValueError("bootstrap_object_origin_correction_exceeds_maximum")
    return float(offset)


def apply_local_z_origin_offset(
    map_T_object: np.ndarray, offset_m: float
) -> np.ndarray:
    correction = np.eye(4, dtype=np.float64)
    correction[2, 3] = float(offset_m)
    return validate_rigid_transform(
        np.asarray(map_T_object, dtype=np.float64) @ correction,
        "bootstrap_origin_corrected_map_T_object",
    )


class SupportContactStabilizer:
    """Contact-aware support correction that releases immediately on lift."""

    def __init__(
        self,
        *,
        support_z_m: float,
        center_xy_m: tuple[float, float],
        radius_m: float,
        acquire_tolerance_m: float = 0.04,
        release_height_m: float = 0.06,
        release_rise_m: float = 0.012,
        stable_delta_m: float = 0.010,
        confirmation_frames: int = 3,
        maximum_correction_per_frame_m: float = 0.04,
    ) -> None:
        self.support_z_m = float(support_z_m)
        self.center_xy_m = np.asarray(center_xy_m, dtype=np.float64)
        self.radius_m = float(radius_m)
        self.acquire_tolerance_m = float(acquire_tolerance_m)
        self.release_height_m = float(release_height_m)
        self.release_rise_m = float(release_rise_m)
        self.stable_delta_m = float(stable_delta_m)
        self.confirmation_frames = int(confirmation_frames)
        self.maximum_correction_per_frame_m = max(
            1.0e-3, float(maximum_correction_per_frame_m)
        )
        if self.center_xy_m.shape != (2,) or self.radius_m <= 0.0:
            raise ValueError("invalid support contact footprint")
        if self.confirmation_frames < 2:
            raise ValueError("support contact confirmation requires >=2 frames")
        self.contact = False
        self.candidate_streak = 0
        self.previous_lowest_z: float | None = None
        self.observed_support_bias_m: float | None = None
        self.last_output_position_z_m: float | None = None

    @staticmethod
    def transformed_lowest_z(
        pose: np.ndarray, model_bounds: np.ndarray
    ) -> float:
        bounds = np.asarray(model_bounds, dtype=np.float64)
        if bounds.shape != (2, 3):
            raise ValueError("model bounds must be 2x3")
        corners = np.asarray(
            [
                [x, y, z]
                for x in bounds[:, 0]
                for y in bounds[:, 1]
                for z in bounds[:, 2]
            ],
            dtype=np.float64,
        )
        transformed = corners @ pose[:3, :3].T + pose[:3, 3]
        return float(np.min(transformed[:, 2]))

    def update(
        self,
        map_T_object: np.ndarray,
        model_bounds: np.ndarray,
        *,
        observed_lowest_z_m: float | None = None,
    ) -> tuple[np.ndarray, str, float, float]:
        pose = validate_rigid_transform(
            np.asarray(map_T_object, dtype=np.float64), "map_T_object"
        ).copy()
        lowest_z = self.transformed_lowest_z(pose, model_bounds)
        observed_value = (
            None
            if observed_lowest_z_m is None
            else float(observed_lowest_z_m)
        )
        contact_evidence_z = (
            lowest_z
            if observed_value is None
            else observed_value
            - (
                0.0
                if self.observed_support_bias_m is None
                else self.observed_support_bias_m
            )
        )
        inside = bool(
            np.linalg.norm(pose[:2, 3] - self.center_xy_m)
            <= self.radius_m + 0.05
        )
        rise = (
            0.0
            if self.previous_lowest_z is None
            else contact_evidence_z - self.previous_lowest_z
        )
        if self.contact and (
            not inside
            or contact_evidence_z - self.support_z_m > self.release_height_m
            or rise > self.release_rise_m
        ):
            self.contact = False
            self.candidate_streak = 0
        if not self.contact:
            stable = bool(
                self.previous_lowest_z is None
                or abs(contact_evidence_z - self.previous_lowest_z)
                <= self.stable_delta_m
            )
            near = (
                abs(contact_evidence_z - self.support_z_m)
                <= self.acquire_tolerance_m
            )
            self.candidate_streak = (
                self.candidate_streak + 1 if inside and near and stable else 0
            )
            if self.candidate_streak >= self.confirmation_frames:
                self.contact = True
                if observed_value is not None:
                    # The visible lowest red/depth surface depends on can
                    # orientation. Relearn it on every confirmed placement;
                    # reusing the first upright bias after a lift/flip caused
                    # a 2-4 cm release/reacquire oscillation.
                    self.observed_support_bias_m = (
                        observed_value - self.support_z_m
                    )
                    contact_evidence_z = self.support_z_m
        correction = 0.0
        state = "airborne_or_off_support"
        if self.contact:
            desired_position_z = float(
                pose[2, 3] + self.support_z_m - lowest_z
            )
            if self.last_output_position_z_m is None:
                corrected_position_z = desired_position_z
            else:
                corrected_position_z = float(
                    np.clip(
                        desired_position_z,
                        self.last_output_position_z_m
                        - self.maximum_correction_per_frame_m,
                        self.last_output_position_z_m
                        + self.maximum_correction_per_frame_m,
                    )
                )
            correction = corrected_position_z - float(pose[2, 3])
            pose[2, 3] = corrected_position_z
            state = "on_support_contact_confirmed"
        elif self.candidate_streak > 0:
            state = "support_contact_candidate"
        self.previous_lowest_z = contact_evidence_z
        self.last_output_position_z_m = float(pose[2, 3])
        return pose, state, lowest_z, float(correction)


def stabilize_static_supported_pose(
    candidate_map_T_object: np.ndarray,
    support_surface: dict[str, Any],
    latched_map_T_object: np.ndarray | None,
    *,
    footprint_margin_m: float = 0.05,
    maximum_initial_height_above_support_m: float = 0.35,
) -> tuple[np.ndarray, float, str]:
    """Constrain a stationary, bottom-centred axial object to its support.

    FoundationPose still registers and tracks each VLM/SAM instance, while the
    first geometrically plausible map position becomes the simulator state.
    Later raw estimates remain in the audit stream but cannot inject axial
    ambiguity, tilt drift, or catastrophic translation jumps into the twin.
    """

    candidate = validate_rigid_transform(
        np.asarray(candidate_map_T_object, dtype=np.float64),
        "candidate_map_T_object",
    )
    if latched_map_T_object is not None:
        latched = validate_rigid_transform(
            np.asarray(latched_map_T_object, dtype=np.float64),
            "latched_map_T_object",
        )
        displacement = float(np.linalg.norm(candidate[:3, 3] - latched[:3, 3]))
        return latched.copy(), displacement, "held_static_latch"

    center = np.asarray(support_surface["center_xy_m"], dtype=np.float64)
    object_xy = candidate[:2, 3]
    shape = str(support_surface["footprint_shape"])
    if shape == "circle":
        inside_support = float(np.linalg.norm(object_xy - center)) <= (
            float(support_surface["radius_m"]) + footprint_margin_m
        )
    else:
        half_size = np.asarray(support_surface["size_xy_m"], dtype=np.float64) / 2.0
        inside_support = bool(
            np.all(np.abs(object_xy - center) <= half_size + footprint_margin_m)
        )
    surface_z = float(support_surface["surface_z_m"])
    height = float(candidate[2, 3] - surface_z)
    if not inside_support:
        raise ValueError("static_supported_object_outside_support_footprint")
    if not -0.12 <= height <= float(maximum_initial_height_above_support_m):
        raise ValueError("static_supported_object_height_implausible")

    stabilized = candidate.copy()
    # coke_can_v1 is +Z-up, bottom-centred, and continuously axial-symmetric.
    stabilized[:3, :3] = np.eye(3, dtype=np.float64)
    stabilized[2, 3] = surface_z
    correction = float(np.linalg.norm(candidate[:3, 3] - stabilized[:3, 3]))
    return stabilized, correction, "latched_on_support_upright_axial"


def static_camera_pose_from_map_latch(
    map_T_camera: np.ndarray,
    latched_map_T_object: np.ndarray,
) -> np.ndarray:
    """Re-express an accepted static map pose after a raw tracking dropout."""

    map_from_camera = validate_rigid_transform(
        np.asarray(map_T_camera, dtype=np.float64), "map_T_camera"
    )
    map_from_object = validate_rigid_transform(
        np.asarray(latched_map_T_object, dtype=np.float64),
        "latched_map_T_object",
    )
    return validate_rigid_transform(
        np.linalg.inv(map_from_camera) @ map_from_object,
        "static_latched_camera_T_object",
    )


def _load_target_value(
    value: dict[str, Any],
    *,
    config_root: Path,
    width: int,
    height: int,
) -> tuple[dict[str, Any], np.ndarray]:
    value = dict(value)
    required = ("object_id", "asset_id", "mesh_path")
    missing = [key for key in required if not value.get(key)]
    if missing:
        raise ValueError(f"target config is missing fields: {missing}")
    mesh = Path(value["mesh_path"]).expanduser()
    if not mesh.is_absolute():
        mesh = config_root / mesh
    mesh = mesh.resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"FoundationPose metric mesh not found: {mesh}")
    value["mesh_path"] = str(mesh)
    if value.get("initial_mask_path"):
        mask_path = Path(value["initial_mask_path"]).expanduser()
        if not mask_path.is_absolute():
            mask_path = config_root / mask_path
        mask_path = mask_path.resolve()
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("failed to read initial_mask_path")
        if mask.shape != (height, width):
            raise ValueError(f"initial mask shape {mask.shape} does not match RGB-D {(height, width)}")
        mask = mask > 0
        value["initial_mask_path"] = str(mask_path)
        value["initialization_source"] = "external_segmentation_mask"
    elif value.get("initial_roi_xywh"):
        x, y, roi_width, roi_height = (int(item) for item in value["initial_roi_xywh"])
        if x < 0 or y < 0 or roi_width <= 0 or roi_height <= 0 or x + roi_width > width or y + roi_height > height:
            raise ValueError("initial_roi_xywh is outside the RGB-D frame")
        mask = np.zeros((height, width), dtype=bool)
        mask[y : y + roi_height, x : x + roi_width] = True
        value["initialization_source"] = "manual_roi_diagnostic_not_segmentation"
    else:
        raise ValueError("target config needs initial_mask_path or initial_roi_xywh")
    if int(np.count_nonzero(mask)) < 80:
        raise ValueError("initial target mask contains fewer than 80 pixels")
    return value, mask


def load_targets(
    path: Path, width: int, height: int
) -> list[tuple[dict[str, Any], np.ndarray]]:
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    raw_targets = payload.get("targets") if isinstance(payload, dict) else None
    values = raw_targets if raw_targets is not None else [payload]
    if (
        not isinstance(values, list)
        or not values
        or len(values) > MAXIMUM_SUPPORTED_TARGETS
    ):
        raise ValueError(
            "target config must contain between one and "
            f"{MAXIMUM_SUPPORTED_TARGETS} targets"
        )
    result = [
        _load_target_value(
            value,
            config_root=source.parent,
            width=width,
            height=height,
        )
        for value in values
    ]
    object_ids = [target["object_id"] for target, _mask in result]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError(f"duplicate target object_id values: {object_ids}")
    validate_disjoint_instance_masks(
        {str(target["object_id"]): mask for target, mask in result}
    )
    return result


def load_target(path: Path, width: int, height: int) -> tuple[dict[str, Any], np.ndarray]:
    """Backward-compatible one-target loader used by existing callers/tests."""

    targets = load_targets(path, width, height)
    if len(targets) != 1:
        raise ValueError("load_target requires exactly one configured target")
    return targets[0]


def matrix_to_pose(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    from scipy.spatial.transform import Rotation

    return matrix[:3, 3].astype(float).tolist(), Rotation.from_matrix(matrix[:3, :3]).as_quat().astype(float).tolist()


def reference_pose_rejection_code(message: str) -> str:
    if message.startswith("RGB-D frame has no synchronized base_pose_matrix"):
        return "missing_base_pose"
    if message.startswith("RGB-D frame has no base_pose_stamp_sec"):
        return "missing_base_pose_stamp"
    if message.startswith("RGB-D/base pose timestamp delta"):
        return "stale_base_pose"
    return "invalid_base_or_camera_transform"


def timestamp_ns(value: Any, fallback_ns: int) -> int:
    if isinstance(value, dict):
        return int(value.get("sec", 0)) * 1_000_000_000 + int(
            value.get("nanosec", 0)
        )
    if isinstance(value, (int, float)):
        numeric = float(value)
        return int(numeric if numeric > 1.0e12 else numeric * 1.0e9)
    return int(fallback_ns)


def load_support_surface(
    path: Path, *, allow_diagnostic: bool, allow_online: bool = False
) -> dict[str, Any]:
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "dream/support-surface/v1":
        raise ValueError("unsupported support-surface schema")
    if payload.get("frame_id") != "map":
        raise ValueError("FoundationPose depth recovery currently requires frame_id=map")
    readiness = str(payload.get("readiness") or "")
    online_valid = bool(
        allow_online
        and readiness == "online_perception"
        and payload.get("geometry_source")
        in {
            "online_rgbd_semantic_scene_graph",
            "target_specific_vlm_sam2_rgbd",
        }
        and payload.get("real_world_calibration_claim") is False
    )
    if readiness != "surveyed" and not online_valid and not allow_diagnostic:
        raise ValueError(
            "diagnostic support surface rejected; provide surveyed geometry or enable the "
            "online RGB-D scene-graph branch"
        )
    center = np.asarray(payload.get("center_xy_m"), dtype=np.float64)
    shape = str(payload.get("footprint_shape") or "rectangle")
    if shape == "circle":
        radius = float(payload.get("radius_m"))
        size = np.asarray([2.0 * radius, 2.0 * radius], dtype=np.float64)
    elif shape == "rectangle":
        radius = None
        size = np.asarray(payload.get("size_xy_m"), dtype=np.float64)
    else:
        raise ValueError(f"unsupported support footprint_shape: {shape!r}")
    surface_z = float(payload.get("surface_z_m"))
    maximum_height = float(payload.get("maximum_height_above_support_m", 0.75))
    if center.shape != (2,) or size.shape != (2,):
        raise ValueError("support center_xy_m and size_xy_m must contain two values")
    if not np.isfinite(center).all() or not np.isfinite(size).all():
        raise ValueError("support center and size must be finite")
    if np.any(size <= 0.0) or not np.isfinite(surface_z):
        raise ValueError("support size must be positive and surface_z_m finite")
    if np.any(size < 0.25) or np.any(size > 6.0):
        raise ValueError("table XY size must remain within [0.25, 6.0] m")
    if not np.isfinite(maximum_height) or maximum_height <= 0.0:
        raise ValueError("maximum_height_above_support_m must be positive")
    if maximum_height > 2.0:
        raise ValueError("maximum_height_above_support_m must not exceed 2.0 m")
    result = {
        **payload,
        "source_path": str(source),
        "center_xy_m": center.astype(float).tolist(),
        "footprint_shape": shape,
        "size_xy_m": size.astype(float).tolist(),
        "surface_z_m": surface_z,
        "maximum_height_above_support_m": maximum_height,
    }
    if radius is not None:
        result["radius_m"] = radius
    return result


def support_surface_matches_target(
    support_surface: dict[str, Any] | None,
    target: dict[str, Any],
) -> bool:
    """Return true only for the exact VLM target's declared parent fixture."""

    if support_surface is None:
        return False
    parent_id = str(target.get("parent_id") or "")
    surface_id = str(
        support_surface.get("source_object_id")
        or support_surface.get("surface_id")
        or ""
    )
    return bool(parent_id and surface_id and parent_id == surface_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-subscribe-endpoint", default="tcp://127.0.0.1:56022")
    parser.add_argument("--estimate-bind-endpoint", default="tcp://127.0.0.1:56023")
    parser.add_argument(
        "--health-bind-endpoint",
        default="",
        help="Optional REP endpoint used by orchestration to wait for model readiness.",
    )
    parser.add_argument(
        "--state-bind-endpoint",
        default="",
        help="Optional map-frame ObjectTwinState PUB for attachment tracking.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-config", type=Path)
    parser.add_argument(
        "--parent-id-override",
        help="Override stale bootstrap parent metadata without changing object identity.",
    )
    parser.add_argument(
        "--dynamic-target-dir",
        type=Path,
        help=(
            "Watch recursively for exact-frame g1_coke_targets.json bundles "
            "created by completed fine-inspection views."
        ),
    )
    parser.add_argument(
        "--maximum-dynamic-targets",
        type=int,
        default=MAXIMUM_SUPPORTED_TARGETS,
    )
    parser.add_argument(
        "--maximum-targets-per-frame",
        type=int,
        default=3,
        help=(
            "Round-robin FoundationPose budget per RGB-D frame. This bounds "
            "latency while eventually updating every discovered instance."
        ),
    )
    parser.add_argument(
        "--robot-camera-config",
        type=Path,
        help="YAML containing base_T_camera. Unvalidated calibration is rejected by default.",
    )
    parser.add_argument("--allow-unvalidated-camera-extrinsic", action="store_true")
    parser.add_argument(
        "--runtime-camera-config",
        type=Path,
        help="Session-refined camera YAML written by the RGB-D ground gate.",
    )
    parser.add_argument(
        "--map-reference-alignment",
        type=Path,
        help="Optional surveyed map_T_odom (or other reference-frame) alignment JSON.",
    )
    parser.add_argument(
        "--live-map-session-contract",
        type=Path,
        help=(
            "Use timestamp-matched navigation map_T_base as the sole pose "
            "authority; mutually exclusive with --map-reference-alignment."
        ),
    )
    parser.add_argument(
        "--allow-diagnostic-map-reference-alignment",
        action="store_true",
        help="Simulation diagnostics only; formal runs require readiness=surveyed.",
    )
    parser.add_argument("--max-rgb-base-pose-delta-ms", type=float, default=100.0)
    parser.add_argument("--foundationpose-root", type=Path, default=Path("/home/dream/.cache/dream_pose_validation/FoundationPose"))
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument(
        "--recovery-registration-iterations",
        type=int,
        default=2,
        help="Registration iterations for online drift recovery; bootstrap keeps the full setting.",
    )
    parser.add_argument(
        "--depth-recovery-support-surface",
        type=Path,
        help=(
            "Surveyed map-frame support-surface JSON used for RGB-D geometric "
            "drift detection and tracker re-registration."
        ),
    )
    parser.add_argument(
        "--disable-depth-recovery",
        action="store_true",
        help=(
            "Keep support metadata for relation reporting, but disable generic "
            "above-table component re-registration. Useful when instance masks "
            "are frozen and merged table/hand components would corrupt identity."
        ),
    )
    parser.add_argument(
        "--maximum-camera-depth-residual-m",
        type=float,
        default=0.10,
        help="Reject a tracked mesh centre inconsistent with current RGB-D depth.",
    )
    parser.add_argument(
        "--camera-depth-validation-patch-radius-px", type=int, default=8
    )
    parser.add_argument(
        "--enable-red-coke-mask-recovery",
        action="store_true",
        help="Re-register a lost known Coke track from a current-frame red instance mask.",
    )
    parser.add_argument(
        "--bootstrap-current-red-instances",
        action="store_true",
        help=(
            "Ignore saved bootstrap masks and register configured Coke IDs "
            "left-to-right from the first live frame containing all current "
            "red instances. This bypasses VLM but keeps exact RGB-D masks."
        ),
    )
    parser.add_argument(
        "--bootstrap-level-camera-from-red-axes",
        action="store_true",
        help=(
            "Dedicated stationary-G1 setup calibration: use the first stable "
            "set of known-upright can axes to remove session body-pitch error "
            "from map_T_camera once; later object poses remain unrestricted."
        ),
    )
    parser.add_argument(
        "--bootstrap-object-origin-support-z-m",
        type=float,
        help=(
            "One-time asset-frame calibration: choose a fixed local-Z "
            "FoundationPose-to-bottom-origin offset so each initially placed "
            "can touches this support height. Later Z/rotation are unrestricted."
        ),
    )
    parser.add_argument(
        "--bootstrap-object-origin-maximum-correction-m",
        type=float,
        default=0.12,
    )
    parser.add_argument("--support-contact-surface-z-m", type=float)
    parser.add_argument(
        "--support-contact-from-online-surface",
        action="store_true",
        help=(
            "derive contact geometry from the exact target-matched online "
            "VLM/SAM2 support surface"
        ),
    )
    parser.add_argument(
        "--support-contact-center-xy-m", type=float, nargs=2
    )
    parser.add_argument("--support-contact-radius-m", type=float)
    parser.add_argument(
        "--support-contact-confirmation-frames", type=int, default=3
    )
    parser.add_argument(
        "--support-contact-acquire-tolerance-m", type=float, default=0.04
    )
    parser.add_argument(
        "--support-contact-release-height-m", type=float, default=0.06
    )
    parser.add_argument(
        "--support-contact-release-rise-m", type=float, default=0.012
    )
    parser.add_argument("--color-recovery-confirmation-frames", type=int, default=3)
    parser.add_argument("--color-recovery-maximum-association-px", type=float, default=180.0)
    parser.add_argument(
        "--minimum-red-mask-axis-ratio",
        type=float,
        default=1.6,
        help=(
            "Reject red components without an observable can-length metric "
            "axis before bootstrap/recovery."
        ),
    )
    parser.add_argument("--minimum-red-mask-pixels", type=int, default=500)
    parser.add_argument(
        "--tracking-overlay-every-frames", type=int, default=2
    )
    parser.add_argument(
        "--current-red-bootstrap-confirmation-frames", type=int, default=3
    )
    parser.add_argument(
        "--current-red-bootstrap-minimum-separation-px",
        type=float,
        default=80.0,
    )
    parser.add_argument(
        "--current-red-bootstrap-maximum-centroid-jitter-px",
        type=float,
        default=25.0,
    )
    parser.add_argument(
        "--color-tracking-maximum-association-px",
        type=float,
        default=70.0,
        help=(
            "Reject a tracked pose whose projected mesh centre is no longer "
            "near the current colour instance assigned to that object."
        ),
    )
    parser.add_argument("--allow-diagnostic-support-surface", action="store_true")
    parser.add_argument(
        "--allow-online-support-surface",
        action="store_true",
        help=(
            "Accept and periodically reload a support surface derived from the "
            "live RGB-D semantic scene graph."
        ),
    )
    parser.add_argument("--support-surface-reload-sec", type=float, default=1.0)
    parser.add_argument("--reinitialize-gate-m", type=float, default=0.12)
    parser.add_argument("--maximum-recovery-association-m", type=float, default=0.55)
    parser.add_argument(
        "--maximum-recovered-pose-centroid-residual-m",
        type=float,
        default=0.16,
        help=(
            "Reject a depth re-registration whose recovered mesh origin is "
            "inconsistent with the segmented component centroid."
        ),
    )
    parser.add_argument("--minimum-recovery-proposal-pixels", type=int, default=160)
    parser.add_argument("--maximum-recovery-proposal-area-ratio", type=float, default=0.08)
    parser.add_argument("--maximum-recovery-proposal-width-ratio", type=float, default=0.30)
    parser.add_argument("--maximum-recovery-proposal-height-ratio", type=float, default=0.55)
    parser.add_argument(
        "--maximum-recovery-proposal-world-span-m",
        type=float,
        default=0.24,
        help="Maximum recovery component span for a Coke-can-class target.",
    )
    parser.add_argument(
        "--reinitialize-confirmation-frames",
        type=int,
        default=3,
        help="Require this many consecutive depth disagreements before re-registering a healthy track.",
    )
    parser.add_argument(
        "--hold-tracked-pose-on-recovery-rejection",
        action="store_true",
        help="Keep a successful FoundationPose track when only the auxiliary depth proposal is invalid.",
    )
    parser.add_argument(
        "--human-hand-object-motion",
        action="store_true",
        help="Infer airborne/on-support state from vision without requiring a robot grasp event.",
    )
    parser.add_argument(
        "--clamp-bottom-origin-to-support",
        action="store_true",
        help="Prevent a bottom-centred asset from being rendered just below its detected support plane.",
    )
    parser.add_argument(
        "--snap-bottom-origin-to-support",
        action="store_true",
        help=(
            "Known-upright recording prior: snap a nearby bottom-centred "
            "object to the support height while retaining measured XY."
        ),
    )
    parser.add_argument(
        "--static-supported-objects",
        action="store_true",
        help=(
            "Latch stationary bottom-centred axial objects at the first "
            "physically plausible support pose. Mutually exclusive with "
            "human-hand motion mode."
        ),
    )
    parser.add_argument(
        "--state-maximum-sensor-age-ms",
        type=float,
        default=500.0,
        help="Drop stale object states before they reach either live twin.",
    )
    parser.add_argument(
        "--state-maximum-linear-speed-mps", type=float, default=1.5
    )
    parser.add_argument(
        "--state-maximum-angular-speed-deg-s", type=float, default=360.0
    )
    parser.add_argument("--state-translation-slack-m", type=float, default=0.05)
    parser.add_argument("--state-angular-slack-deg", type=float, default=20.0)
    parser.add_argument("--state-maximum-direct-gap-sec", type=float, default=0.5)
    parser.add_argument("--state-jump-confirmation-frames", type=int, default=3)
    parser.add_argument("--state-reacquire-translation-m", type=float, default=0.15)
    parser.add_argument("--state-reacquire-angular-deg", type=float, default=35.0)
    parser.add_argument(
        "--state-symmetry-equivalence",
        choices=("none", "axial_z"),
        default="none",
        help=(
            "Canonicalize only the unobservable spin about an axial object's "
            "local Z axis. Tilt and translation remain unrestricted."
        ),
    )
    parser.add_argument(
        "--state-disable-discontinuous-reacquisition",
        action="store_true",
        help=(
            "Hold the last trusted object pose after an implausible jump. "
            "Continuous measured motion is still published."
        ),
    )
    parser.add_argument(
        "--state-minimum-distinct-object-separation-m",
        type=float,
        default=0.0,
        help=(
            "Reject a candidate whose pose origin is implausibly close to a "
            "different live object identity; zero disables this gate."
        ),
    )
    parser.add_argument(
        "--state-maximum-upright-tilt-deg",
        type=float,
        default=0.0,
        help=(
            "Optional task prior for a known-upright recording: reject object "
            "local +Z tilt beyond this angle and hold the previous state. "
            "Zero keeps unrestricted 6D motion."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--idle-timeout-sec", type=float, default=30.0)
    parser.add_argument("--expected-width", type=int, default=640)
    parser.add_argument("--expected-height", type=int, default=360)
    parser.add_argument(
        "--static-base-local-map-frame",
        action="store_true",
        help=(
            "For a stationary-robot object-only test, define map_T_camera "
            "directly from the calibrated base_T_camera and ignore changing "
            "odometry/localization. Never use this mode while the robot moves."
        ),
    )
    parser.add_argument(
        "--anchor-reference-to-first-pose",
        action="store_true",
        help=(
            "Define a run-local session frame from the first synchronized "
            "RGB-D header odometry pose, then compensate subsequent robot "
            "motion without fixed-map relocalization."
        ),
    )
    parser.add_argument(
        "--anchor-reference-planar-only",
        action="store_true",
        help=(
            "With run-local anchoring, use only synchronized odometry x/y/yaw. "
            "This prevents G1 gait roll/pitch/z from moving world objects through "
            "the elevated head-camera lever arm."
        ),
    )
    parser.add_argument(
        "--run-local-rgbd-visual-odometry",
        action="store_true",
        help=(
            "Estimate camera motion from static RGB-D background features and "
            "use it instead of unobservable /dog_odom heading changes."
        ),
    )
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.anchor_reference_planar_only and not args.anchor_reference_to_first_pose:
        parser.error(
            "--anchor-reference-planar-only requires --anchor-reference-to-first-pose"
        )
    if (
        args.run_local_rgbd_visual_odometry
        and not args.anchor_reference_to_first_pose
    ):
        parser.error(
            "--run-local-rgbd-visual-odometry requires run-local pose anchoring"
        )
    if args.reinitialize_gate_m <= 0.0:
        parser.error("--reinitialize-gate-m must be positive")
    if args.maximum_recovery_association_m < args.reinitialize_gate_m:
        parser.error("maximum recovery association must be >= reinitialize gate")
    if args.maximum_recovered_pose_centroid_residual_m <= 0.0:
        parser.error("maximum recovered-pose centroid residual must be positive")
    if args.minimum_recovery_proposal_pixels < 20:
        parser.error("minimum recovery proposal pixels must be at least 20")
    for name in (
        "maximum_recovery_proposal_area_ratio",
        "maximum_recovery_proposal_width_ratio",
        "maximum_recovery_proposal_height_ratio",
    ):
        value = float(getattr(args, name))
        if not 0.0 < value <= 1.0:
            parser.error(name.replace("_", "-") + " must be within (0, 1]")
    if args.maximum_recovery_proposal_world_span_m < 0.0:
        parser.error("maximum recovery proposal world span must be non-negative")
    if args.reinitialize_confirmation_frames < 1:
        parser.error("reinitialize confirmation frames must be positive")
    if args.recovery_registration_iterations < 1:
        parser.error("recovery registration iterations must be positive")
    if args.support_surface_reload_sec <= 0.0:
        parser.error("--support-surface-reload-sec must be positive")
    if args.maximum_camera_depth_residual_m <= 0.0:
        parser.error("--maximum-camera-depth-residual-m must be positive")
    if args.camera_depth_validation_patch_radius_px < 1:
        parser.error("--camera-depth-validation-patch-radius-px must be positive")
    if args.color_recovery_confirmation_frames < 1:
        parser.error("--color-recovery-confirmation-frames must be positive")
    if args.color_recovery_maximum_association_px <= 0.0:
        parser.error("--color-recovery-maximum-association-px must be positive")
    if args.minimum_red_mask_axis_ratio <= 1.0:
        parser.error("--minimum-red-mask-axis-ratio must exceed one")
    if args.minimum_red_mask_pixels < 80:
        parser.error("--minimum-red-mask-pixels must be at least 80")
    if args.tracking_overlay_every_frames < 1:
        parser.error("--tracking-overlay-every-frames must be positive")
    if args.current_red_bootstrap_confirmation_frames < 2:
        parser.error(
            "--current-red-bootstrap-confirmation-frames must be at least two"
        )
    if args.current_red_bootstrap_minimum_separation_px <= 0.0:
        parser.error(
            "--current-red-bootstrap-minimum-separation-px must be positive"
        )
    if args.current_red_bootstrap_maximum_centroid_jitter_px <= 0.0:
        parser.error(
            "--current-red-bootstrap-maximum-centroid-jitter-px must be positive"
        )
    if args.color_tracking_maximum_association_px <= 0.0:
        parser.error("--color-tracking-maximum-association-px must be positive")
    if args.bootstrap_current_red_instances and not args.enable_red_coke_mask_recovery:
        parser.error(
            "--bootstrap-current-red-instances requires "
            "--enable-red-coke-mask-recovery"
        )
    if (
        args.bootstrap_level_camera_from_red_axes
        and not args.bootstrap_current_red_instances
    ):
        parser.error(
            "--bootstrap-level-camera-from-red-axes requires "
            "--bootstrap-current-red-instances"
        )
    if (
        args.bootstrap_object_origin_support_z_m is not None
        and not args.bootstrap_current_red_instances
    ):
        parser.error(
            "--bootstrap-object-origin-support-z-m requires "
            "--bootstrap-current-red-instances"
        )
    if args.bootstrap_object_origin_maximum_correction_m <= 0.0:
        parser.error(
            "--bootstrap-object-origin-maximum-correction-m must be positive"
        )
    contact_values = (
        args.support_contact_surface_z_m,
        args.support_contact_center_xy_m,
        args.support_contact_radius_m,
    )
    if any(value is not None for value in contact_values) and not all(
        value is not None for value in contact_values
    ):
        parser.error(
            "support contact requires surface Z, center XY and radius together"
        )
    if args.support_contact_from_online_surface and (
        args.depth_recovery_support_surface is None
        or not args.allow_online_support_surface
    ):
        parser.error(
            "--support-contact-from-online-surface requires an online "
            "depth-recovery support surface"
        )
    if args.support_contact_confirmation_frames < 2:
        parser.error("support contact confirmation frames must be >=2")
    if args.static_supported_objects and args.human_hand_object_motion:
        parser.error(
            "--static-supported-objects and --human-hand-object-motion are mutually exclusive"
        )
    if args.static_supported_objects and args.depth_recovery_support_surface is None:
        parser.error("--static-supported-objects requires --depth-recovery-support-surface")
    for name in (
        "state_maximum_sensor_age_ms",
        "state_maximum_linear_speed_mps",
        "state_maximum_angular_speed_deg_s",
        "state_maximum_direct_gap_sec",
        "state_reacquire_translation_m",
        "state_reacquire_angular_deg",
    ):
        if float(getattr(args, name)) <= 0.0:
            parser.error(name.replace("_", "-") + " must be positive")
    if args.state_minimum_distinct_object_separation_m < 0.0:
        parser.error("--state-minimum-distinct-object-separation-m must be non-negative")
    if not 0.0 <= args.state_maximum_upright_tilt_deg < 90.0:
        parser.error("--state-maximum-upright-tilt-deg must be within [0, 90)")
    for name in ("state_translation_slack_m", "state_angular_slack_deg"):
        if float(getattr(args, name)) < 0.0:
            parser.error(name.replace("_", "-") + " must be non-negative")
    if args.state_jump_confirmation_frames < 2:
        parser.error("--state-jump-confirmation-frames must be at least two")
    if not 1 <= args.maximum_dynamic_targets <= MAXIMUM_SUPPORTED_TARGETS:
        parser.error(
            "--maximum-dynamic-targets must remain within "
            f"[1, {MAXIMUM_SUPPORTED_TARGETS}]"
        )
    if not 1 <= args.maximum_targets_per_frame <= args.maximum_dynamic_targets:
        parser.error(
            "--maximum-targets-per-frame must remain within "
            "[1, maximum-dynamic-targets]"
        )
    return args


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dynamic_target_dir = (
        None
        if args.dynamic_target_dir is None
        else args.dynamic_target_dir.expanduser().resolve()
    )
    decode_only = args.target_config is None and dynamic_target_dir is None
    camera_extrinsic: G1CameraExtrinsic | None = None
    runtime_camera_extrinsic_loaded = False
    if args.robot_camera_config is not None:
        camera_extrinsic = load_g1_camera_extrinsic(
            args.robot_camera_config,
            allow_unvalidated=args.allow_unvalidated_camera_extrinsic,
        )
    map_reference_alignment: MapReferenceAlignment | None = None
    if args.map_reference_alignment is not None:
        map_reference_alignment = MapReferenceAlignment.load(
            args.map_reference_alignment.expanduser().resolve()
        )
        if (
            map_reference_alignment.readiness != "surveyed"
            and not args.allow_diagnostic_map_reference_alignment
        ):
            raise ValueError(
                "diagnostic map-reference alignment rejected; "
                "provide a surveyed alignment"
            )
    live_session = (
        None
        if args.live_map_session_contract is None
        else LiveMapSessionContract.load(args.live_map_session_contract)
    )
    if args.anchor_reference_to_first_pose and (
        live_session is not None or args.static_base_local_map_frame
    ):
        raise ValueError(
            "run-local pose anchoring is mutually exclusive with live-map "
            "and static-base camera modes"
        )
    if live_session is not None:
        if map_reference_alignment is not None:
            raise ValueError(
                "live-map session and legacy map-reference alignment are mutually exclusive"
            )
        if camera_extrinsic is None:
            raise ValueError("live-map session requires --robot-camera-config")
        if camera_extrinsic.base_frame_id != live_session.base_frame_id:
            raise ValueError(
                f"camera extrinsic base frame {camera_extrinsic.base_frame_id!r} "
                f"does not match live session base frame {live_session.base_frame_id!r}"
            )
    support_surface: dict[str, Any] | None = None
    support_surface_mtime_ns: int | None = None
    support_surface_last_reload = 0.0
    if args.depth_recovery_support_surface is not None:
        support_path = args.depth_recovery_support_surface.expanduser().resolve()
        if support_path.is_file():
            support_surface = load_support_surface(
                support_path,
                allow_diagnostic=args.allow_diagnostic_support_surface,
                allow_online=args.allow_online_support_surface,
            )
            support_surface_mtime_ns = support_path.stat().st_mtime_ns
        elif not args.allow_online_support_surface:
            raise FileNotFoundError(support_path)
    estimators: dict[str, Any] = {}
    configured_targets: list[tuple[dict[str, Any], np.ndarray]] = []
    model_load_ms: float | None = None
    bootstrap_frame_contract: dict[str, Any] | None = None
    bootstrap_registration_ms: dict[str, float] = {}
    bootstrap_registered_ids: set[str] = set()
    meshes: dict[str, Any] = {}
    mesh_centers: dict[str, np.ndarray] = {}
    if not decode_only:
        fp_root = args.foundationpose_root.expanduser().resolve()
        for path in (fp_root, fp_root / "mycpp" / "build"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        if not (fp_root / "estimater.py").is_file():
            raise FileNotFoundError(f"FoundationPose repository missing: {fp_root}")
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.1")
        import nvdiffrast.torch as dr
        import trimesh
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
        from Utils import set_logging_format, set_seed

        if args.target_config is not None:
            configured_targets = load_targets(
                args.target_config, args.expected_width, args.expected_height
            )
            if args.parent_id_override:
                for target, _mask in configured_targets:
                    target["parent_id"] = str(args.parent_id_override)
        set_logging_format()
        set_seed(0)
        load_started = time.perf_counter_ns()
        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        for target, _mask in configured_targets:
            mesh_path = str(target["mesh_path"])
            if mesh_path not in meshes:
                meshes[mesh_path] = trimesh.load(mesh_path, force="mesh")
                mesh_centers[mesh_path] = np.mean(meshes[mesh_path].bounds, axis=0)
            mesh = meshes[mesh_path]
            object_id = str(target["object_id"])
            estimators[object_id] = FoundationPose(
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                mesh=mesh,
                scorer=scorer,
                refiner=refiner,
                debug_dir=str(args.output_dir / f"foundationpose_debug_{object_id}"),
                debug=0,
                glctx=glctx,
            )
        model_load_ms = (time.perf_counter_ns() - load_started) * 1.0e-6
        bootstrap = (
            None
            if args.target_config is None or args.bootstrap_current_red_instances
            else load_bootstrap_frame(
                args.target_config,
                expected_width=args.expected_width,
                expected_height=args.expected_height,
            )
        )
        if bootstrap is not None:
            bootstrap_frame_contract, bootstrap_rgb, bootstrap_depth_mm, bootstrap_K = bootstrap
            bootstrap_depth_m = bootstrap_depth_mm.astype(np.float32) * 0.001
            for target, initial_mask in configured_targets:
                object_id = str(target["object_id"])
                registration_started = time.perf_counter_ns()
                estimators[object_id].register(
                    K=bootstrap_K,
                    rgb=bootstrap_rgb,
                    depth=bootstrap_depth_m,
                    ob_mask=initial_mask,
                    iteration=args.registration_iterations,
                )
                bootstrap_registration_ms[object_id] = (
                    time.perf_counter_ns() - registration_started
                ) * 1.0e-6
                bootstrap_registered_ids.add(object_id)

    context = zmq.Context()
    frames = context.socket(zmq.SUB)
    frames.setsockopt(zmq.SUBSCRIBE, b"")
    frames.setsockopt(zmq.RCVHWM, 2)
    frames.setsockopt(zmq.LINGER, 0)
    frames.connect(args.frame_subscribe_endpoint)
    estimates = context.socket(zmq.PUB)
    estimates.setsockopt(zmq.SNDHWM, 100)
    estimates.setsockopt(zmq.LINGER, 0)
    estimates.bind(args.estimate_bind_endpoint)
    health = None
    if args.health_bind_endpoint:
        health = context.socket(zmq.REP)
        health.setsockopt(zmq.LINGER, 0)
        health.bind(args.health_bind_endpoint)
    state_publisher = None
    if args.state_bind_endpoint:
        state_publisher = context.socket(zmq.PUB)
        state_publisher.setsockopt(zmq.SNDHWM, 100)
        state_publisher.setsockopt(zmq.LINGER, 0)
        state_publisher.bind(args.state_bind_endpoint)
    poller = zmq.Poller()
    poller.register(frames, zmq.POLLIN)
    if health is not None:
        poller.register(health, zmq.POLLIN)
    stopped = {"value": False}
    navigation_pose_buffer: TimestampedMapPoseBuffer | None = None
    navigation_pose_continuity_gate = PoseContinuityGate(
        maximum_linear_speed_mps=2.0,
        maximum_angular_speed_deg_s=240.0,
        translation_slack_m=0.08,
        angular_slack_deg=15.0,
        maximum_direct_gap_sec=0.5,
        jump_confirmation_frames=8,
        reacquire_translation_m=0.12,
        reacquire_rotation_deg=20.0,
        # The fixed-map Gateway may make one legitimate pose correction after
        # a reviewed relocalization. Reject the first jump, but accept a new
        # map_T_base only after eight mutually consistent samples. Keeping
        # this disabled freezes the timestamp buffer forever at its pre-jump
        # pose and prevents all later object estimates from reaching the twin.
        allow_discontinuous_reacquisition=True,
    )
    navigation_pose_gate_stats: Counter[str] = Counter()
    navigation_pose_gate_examples: list[dict[str, Any]] = []
    navigation_pose_callback_seq = {"value": 0}
    ros_node: Any | None = None
    rclpy_module: Any | None = None
    if live_session is not None:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        rclpy.init(args=None)
        rclpy_module = rclpy
        ros_node = Node("g1_foundationpose_navigation_pose_consumer")
        navigation_pose_buffer = TimestampedMapPoseBuffer(maximum_samples=256)

        def on_navigation_pose(message: Any) -> None:
            assert navigation_pose_buffer is not None
            try:
                sample = timestamped_map_pose_from_odometry(
                    message, received_ns=time.time_ns()
                )
                navigation_pose_callback_seq["value"] += 1
                decision = navigation_pose_continuity_gate.update(
                    sample.map_T_base,
                    stamp_ns=sample.stamp_ns,
                    seq=navigation_pose_callback_seq["value"],
                )
                navigation_pose_gate_stats[decision.reason] += 1
                if not decision.accepted:
                    if len(navigation_pose_gate_examples) < 20:
                        navigation_pose_gate_examples.append(
                            {
                                "stamp_ns": sample.stamp_ns,
                                "reason": decision.reason,
                                "translation_m": decision.translation_m,
                                "rotation_deg": decision.rotation_deg,
                                "confirmation_count": decision.confirmation_count,
                            }
                        )
                    return
                assert decision.matrix is not None
                navigation_pose_buffer.add(
                    type(sample)(
                        stamp_ns=sample.stamp_ns,
                        map_T_base=decision.matrix,
                        map_frame_id=sample.map_frame_id,
                        base_frame_id=sample.base_frame_id,
                        received_ns=sample.received_ns,
                    )
                )
            except (TypeError, ValueError):
                return

        ros_node.create_subscription(
            Odometry,
            live_session.navigation_pose_topic,
            on_navigation_pose,
            QoSProfile(
                # This is a live state stream, not a command/event stream.  A
                # RELIABLE depth-100 DDS queue can leave a frame-rate consumer
                # following poses that are about ten seconds old.  Keep only
                # the newest DDS sample; TimestampedMapPoseBuffer provides the
                # bounded local history used for strict RGB-stamp matching.
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    received = 0
    operation_frames = 0
    shape_mismatch = 0
    drained = 0
    failures = 0
    inferred = 0
    state_estimates = 0
    map_state_estimates_by_object: Counter[str] = Counter()
    depth_proposal_frames = 0
    depth_proposal_counts: list[float] = []
    depth_association_distances_m: list[float] = []
    depth_reinitializations = 0
    rejected_recovery_proposals: Counter[str] = Counter()
    camera_depth_gate_rejections: Counter[str] = Counter()
    camera_depth_gate_examples: list[dict[str, Any]] = []
    color_recovery_failure_streak: Counter[str] = Counter()
    color_mask_reinitializations = 0
    duplicate_instance_atomic_rebootstrap_count = 0
    duplicate_instance_targeted_recovery_count = 0
    color_mask_recovery_rejections: Counter[str] = Counter()
    red_mask_shape_rejections: Counter[str] = Counter()
    recovery_mismatch_streak: Counter[str] = Counter()
    support_floor_corrections = 0
    upright_axis_sign_corrections = 0
    inferred_airborne_states = 0
    held_tracking_after_error = 0
    tracking_errors = 0
    recovered_tracking_errors = 0
    unrecovered_tracking_errors = 0
    registered = {
        str(target["object_id"]): str(target["object_id"]) in bootstrap_registered_ids
        for target, _mask in configured_targets
    }
    payload_bytes: list[float] = []
    receiver_decode_ms: list[float] = []
    service_decode_ms: list[float] = []
    inference_ms: list[float] = []
    inference_ms_by_object: dict[str, list[float]] = {
        str(target["object_id"]): [] for target, _mask in configured_targets
    }
    seen_dynamic_target_bundles: set[str] = set()
    dynamic_target_events: list[dict[str, Any]] = []
    last_dynamic_target_scan = 0.0
    target_schedule_cursor = 0
    scheduled_frames_by_object: Counter[str] = Counter()
    maximum_target_backlog = 0
    frame_host_ns: list[int] = []
    raw_source_to_host_ms: list[float] = []
    host_fanout_queue_ms: list[float] = []
    rgb_base_pose_delta_ms: list[float] = []
    navigation_pose_delta_ms: list[float] = []
    reference_pose_frames = Counter()
    reference_pose_rejections = Counter()
    reference_pose_rejection_examples: dict[str, str] = {}
    reference_pose_available = 0
    map_pose_available = 0
    map_pose_rules = Counter()
    map_pose_rejections = Counter()
    map_pose_rejection_examples: dict[str, str] = {}
    session_T_reference_anchor: np.ndarray | None = None
    session_reference_frame_id: str | None = None
    rgbd_visual_odometry = (
        RgbdVisualOdometry() if args.run_local_rgbd_visual_odometry else None
    )
    rgbd_visual_odometry_level_ready = False
    g1_transport_contract_frames = 0
    synthetic_input_frames = 0
    last_map_T_object: dict[str, np.ndarray] = {}
    last_camera_T_object: dict[str, np.ndarray] = {}
    current_red_bootstrap_streak = 0
    current_red_bootstrap_previous_centroids: np.ndarray | None = None
    current_red_bootstrap_rejections: Counter[str] = Counter()
    bootstrap_camera_level_rotation: np.ndarray | None = None
    bootstrap_camera_level_correction_deg: float | None = None
    bootstrap_object_origin_offsets_m: dict[str, float] = {}
    support_contact_stabilizers: dict[str, SupportContactStabilizer] = {}
    support_contact_states: Counter[str] = Counter()
    support_contact_corrections_m: list[float] = []
    consecutive_visibility_failures: Counter[str] = Counter()
    consecutive_tracking_states_by_object: Counter[str] = Counter()
    latest_tracking_state_by_object: dict[str, str] = {}
    last_parent_id_by_object: dict[str, str | None] = {}
    occluded_hold_states_published = 0
    lost_hold_states_published = 0
    state_pose_gates: dict[str, PoseContinuityGate] = {}
    state_gate_rejections: Counter[str] = Counter()
    state_gate_acceptances: Counter[str] = Counter()
    state_gate_reacquisitions = 0
    state_gate_rejection_examples: list[dict[str, Any]] = []
    state_sensor_age_ms: list[float] = []
    static_latched_map_T_object: dict[str, np.ndarray] = {}
    static_pose_latches = 0
    static_pose_holds = 0
    static_tracking_failure_holds = 0
    static_pose_rejections: Counter[str] = Counter()
    static_raw_displacement_m: list[float] = []

    def discover_dynamic_targets() -> None:
        nonlocal bootstrap_frame_contract
        if dynamic_target_dir is None:
            return
        for bundle_path in sorted(dynamic_target_dir.glob("**/g1_coke_targets.json")):
            bundle_key = str(bundle_path.resolve())
            if bundle_key in seen_dynamic_target_bundles:
                continue
            bundle_targets = load_targets(
                bundle_path, args.expected_width, args.expected_height
            )
            bootstrap = load_bootstrap_frame(
                bundle_path,
                expected_width=args.expected_width,
                expected_height=args.expected_height,
            )
            if bootstrap is None:
                raise ValueError(
                    f"dynamic target bundle has no exact initialization frame: {bundle_path}"
                )
            contract, bootstrap_rgb, bootstrap_depth_mm, bootstrap_K = bootstrap
            bootstrap_depth_m = bootstrap_depth_mm.astype(np.float32) * 0.001
            added_ids: list[str] = []
            ignored_ids: list[str] = []
            for target, initial_mask in bundle_targets:
                object_id = str(target["object_id"])
                if object_id in estimators:
                    ignored_ids.append(object_id)
                    continue
                if len(configured_targets) >= int(args.maximum_dynamic_targets):
                    raise RuntimeError(
                        "dynamic FoundationPose target count exceeds the configured pool"
                    )
                mesh_path = str(target["mesh_path"])
                if mesh_path not in meshes:
                    meshes[mesh_path] = trimesh.load(mesh_path, force="mesh")
                    mesh_centers[mesh_path] = np.mean(meshes[mesh_path].bounds, axis=0)
                mesh = meshes[mesh_path]
                estimator = FoundationPose(
                    model_pts=mesh.vertices,
                    model_normals=mesh.vertex_normals,
                    mesh=mesh,
                    scorer=scorer,
                    refiner=refiner,
                    debug_dir=str(
                        args.output_dir / f"foundationpose_debug_{object_id}"
                    ),
                    debug=0,
                    glctx=glctx,
                )
                estimators[object_id] = estimator
                configured_targets.append((target, initial_mask))
                inference_ms_by_object[object_id] = []
                if args.bootstrap_current_red_instances:
                    # Match the proven 60-second live profile: the VLM bundle
                    # supplies persistent ID / asset metadata, but its saved
                    # mask is never treated as the live tracking epoch.  Wait
                    # for a confirmed current RGB-D red instance and register
                    # from that exact frame in the normal frame loop.
                    registered[object_id] = False
                else:
                    registration_started = time.perf_counter_ns()
                    estimator.register(
                        K=bootstrap_K,
                        rgb=bootstrap_rgb,
                        depth=bootstrap_depth_m,
                        ob_mask=initial_mask,
                        iteration=args.registration_iterations,
                    )
                    registration_ms = (
                        time.perf_counter_ns() - registration_started
                    ) * 1.0e-6
                    registered[object_id] = True
                    bootstrap_registered_ids.add(object_id)
                    bootstrap_registration_ms[object_id] = registration_ms
                added_ids.append(object_id)
            bootstrap_frame_contract = contract
            seen_dynamic_target_bundles.add(bundle_key)
            dynamic_target_events.append(
                {
                    "bundle": bundle_key,
                    "added_object_ids": added_ids,
                    "ignored_existing_object_ids": ignored_ids,
                    "target_count_after": len(configured_targets),
                    "registration_policy": (
                        "confirmed_current_live_red_rgbd_frame"
                        if args.bootstrap_current_red_instances
                        else "saved_bundle_initialization_frame"
                    ),
                    "registered_at_ns": time.time_ns(),
                }
            )
    started = time.monotonic()
    last_frame = started
    event_path = args.output_dir / "frames.jsonl"
    error_path = args.output_dir / "errors.jsonl"
    with event_path.open("x", encoding="utf-8") as event_stream, error_path.open("x", encoding="utf-8") as error_stream:
        try:
            while not stopped["value"]:
                if ros_node is not None and rclpy_module is not None:
                    assert navigation_pose_buffer is not None
                    drain_ready_pose_callbacks(
                        rclpy_module.spin_once,
                        ros_node,
                        navigation_pose_buffer,
                    )
                if (
                    dynamic_target_dir is not None
                    and time.monotonic() - last_dynamic_target_scan >= 0.5
                ):
                    last_dynamic_target_scan = time.monotonic()
                    discover_dynamic_targets()
                ready = dict(poller.poll(200))
                if health is not None and health in ready:
                    _ = health.recv()
                    health.send_json(
                        {
                            "ready": True,
                            "mode": (
                                "decode_profile"
                                if decode_only
                                else "foundationpose_dynamic"
                                if dynamic_target_dir is not None
                                else "foundationpose"
                            ),
                            "runtime": "NVlabs/FoundationPose research repository",
                            "model_load_ms": model_load_ms,
                            "target_count": len(configured_targets),
                            "maximum_targets_per_frame": args.maximum_targets_per_frame,
                            "bootstrap_registered_object_ids": sorted(
                                bootstrap_registered_ids
                            ),
                            "map_state_estimates_by_object": dict(
                                map_state_estimates_by_object
                            ),
                            "latest_tracking_state_by_object": dict(
                                latest_tracking_state_by_object
                            ),
                            "consecutive_tracking_states_by_object": dict(
                                consecutive_tracking_states_by_object
                            ),
                            "current_visibility_failure_streak_by_object": dict(
                                consecutive_visibility_failures
                            ),
                            "rgbd_visual_odometry_enabled": (
                                rgbd_visual_odometry is not None
                            ),
                            "rgbd_visual_odometry_accepted": (
                                0
                                if rgbd_visual_odometry is None
                                else rgbd_visual_odometry.accepted
                            ),
                            "rgbd_visual_odometry_rejections": (
                                {}
                                if rgbd_visual_odometry is None
                                else dict(rgbd_visual_odometry.rejected)
                            ),
                            "depth_recovery_enabled": bool(
                                support_surface is not None
                                and not args.disable_depth_recovery
                            ),
                            "support_surface_readiness": (
                                None
                                if support_surface is None
                                else support_surface.get("readiness")
                            ),
                        }
                    )
                if frames not in ready:
                    if time.monotonic() - last_frame >= args.idle_timeout_sec:
                        break
                    continue
                if (
                    args.depth_recovery_support_surface is not None
                    and args.allow_online_support_surface
                    and time.monotonic() - support_surface_last_reload
                    >= args.support_surface_reload_sec
                ):
                    support_surface_last_reload = time.monotonic()
                    support_path = (
                        args.depth_recovery_support_surface.expanduser().resolve()
                    )
                    if support_path.is_file():
                        current_mtime = support_path.stat().st_mtime_ns
                        if current_mtime != support_surface_mtime_ns:
                            support_surface = load_support_surface(
                                support_path,
                                allow_diagnostic=False,
                                allow_online=True,
                            )
                            support_surface_mtime_ns = current_mtime
                            if args.support_contact_from_online_surface:
                                support_contact_stabilizers.clear()
                parts = frames.recv_multipart()
                while True:
                    try:
                        parts = frames.recv_multipart(flags=zmq.NOBLOCK)
                        drained += 1
                    except zmq.Again:
                        break
                service_received_ns = time.time_ns()
                last_frame = time.monotonic()
                if len(parts) != 3:
                    failures += 1
                    continue
                header = json.loads(parts[0].decode("utf-8"))
                if header.get("message_type") == "EOS":
                    break
                received += 1
                if header.get("capture_mode") != "manipulation_stream":
                    continue
                operation_frames += 1
                g1_transport_contract_frames += int(
                    header.get("magic") == "G1RGBD_COMPRESSED_V1"
                )
                synthetic_input_frames += int(
                    bool(header.get("synthetic"))
                    or "synthetic" in str(header.get("rgb_frame_id") or "").lower()
                )
                payload_bytes.append(float(len(parts[0]) + len(parts[1]) + len(parts[2])))
                tcp_received_ns = int(header.get("host_tcp_received_ns") or 0)
                if tcp_received_ns > 0:
                    host_fanout_queue_ms.append(max(0.0, (service_received_ns - tcp_received_ns) * 1.0e-6))
                sent_time = header.get("sent_time")
                if sent_time is not None:
                    raw_source_to_host_ms.append((float(tcp_received_ns) * 1.0e-9 - float(sent_time)) * 1000.0)
                receiver_decode_started = int(header.get("host_receiver_decode_started_ns") or 0)
                receiver_decode_finished = int(header.get("host_receiver_decode_finished_ns") or 0)
                if receiver_decode_finished > receiver_decode_started > 0:
                    receiver_decode_ms.append((receiver_decode_finished - receiver_decode_started) * 1.0e-6)
                decode_started = time.perf_counter_ns()
                rgb_bgr = cv2.imdecode(np.frombuffer(parts[1], dtype=np.uint8), cv2.IMREAD_COLOR)
                depth_mm = cv2.imdecode(np.frombuffer(parts[2], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                decode_finished = time.perf_counter_ns()
                service_decode_ms.append((decode_finished - decode_started) * 1.0e-6)
                if rgb_bgr is None or depth_mm is None:
                    failures += 1
                    continue
                rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
                height, width = depth_mm.shape[:2]
                expected_shape = (args.expected_height, args.expected_width)
                if (height, width) != expected_shape or rgb.shape[:2] != expected_shape:
                    shape_mismatch += 1
                    continue
                frame_host_ns.append(service_received_ns)
                reference_T_camera: np.ndarray | None = None
                reference_frame_id: str | None = None
                reference_pose_error: str | None = None
                map_T_camera: np.ndarray | None = None
                map_pose_rule: str | None = None
                map_pose_error: str | None = None
                if (
                    not runtime_camera_extrinsic_loaded
                    and args.runtime_camera_config is not None
                    and args.runtime_camera_config.is_file()
                ):
                    candidate_extrinsic = load_g1_camera_extrinsic(
                        args.runtime_camera_config,
                        allow_unvalidated=True,
                    )
                    if (
                        camera_extrinsic is not None
                        and candidate_extrinsic.base_frame_id
                        != camera_extrinsic.base_frame_id
                    ):
                        raise ValueError(
                            "runtime camera config changed the base frame"
                        )
                    camera_extrinsic = candidate_extrinsic
                    runtime_camera_extrinsic_loaded = True
                if camera_extrinsic is not None:
                    if live_session is not None:
                        try:
                            assert navigation_pose_buffer is not None
                            rgb_stamp_ns = timestamp_ns(
                                header.get("rgb_stamp"), service_received_ns
                            )
                            if (
                                live_session.timestamp_policy
                                == "nearest_host_receive_time_fail_closed"
                            ):
                                match_stamp_ns = int(
                                    header.get("host_tcp_received_ns")
                                    or service_received_ns
                                )
                                timestamp_domain = "received"
                            else:
                                match_stamp_ns = rgb_stamp_ns
                                timestamp_domain = "header"
                            nav_pose, delta_ns = navigation_pose_buffer.nearest(
                                match_stamp_ns,
                                maximum_delta_ns=int(
                                    live_session.maximum_rgb_pose_delta_ms * 1.0e6
                                ),
                                expected_map_frame_id=live_session.map_frame_id,
                                expected_base_frame_id=live_session.base_frame_id,
                                timestamp_domain=timestamp_domain,
                            )
                            map_T_camera = validate_rigid_transform(
                                nav_pose.map_T_base @ camera_extrinsic.base_T_camera,
                                "map_T_camera",
                            )
                            reference_T_camera = map_T_camera
                            reference_frame_id = live_session.map_frame_id
                            map_pose_rule = (
                                f"timestamp_matched_{timestamp_domain}_navigation_"
                                "map_T_base_x_base_T_camera"
                            )
                            pose_delta_ms = delta_ns * 1.0e-6
                            navigation_pose_delta_ms.append(pose_delta_ms)
                            reference_pose_frames[reference_frame_id] += 1
                            reference_pose_available += 1
                            map_pose_available += 1
                            map_pose_rules[map_pose_rule] += 1
                        except (LookupError, ValueError) as exc:
                            map_pose_error = str(exc)
                            map_pose_rejections["navigation_pose_timestamp_or_frame"] += 1
                            map_pose_rejection_examples.setdefault(
                                "navigation_pose_timestamp_or_frame", map_pose_error
                            )
                    else:
                        try:
                            reference_T_camera, pose_delta_sec = reference_T_camera_from_rgbd_header(
                                header,
                                camera_extrinsic,
                                max_pose_delta_sec=args.max_rgb_base_pose_delta_ms * 1.0e-3,
                            )
                            reference_frame_id = str(header.get("base_pose_frame_id") or "") or "unspecified_odom_frame"
                            reference_pose_frames[reference_frame_id] += 1
                            reference_pose_available += 1
                            rgb_base_pose_delta_ms.append(pose_delta_sec * 1000.0)
                            try:
                                if args.anchor_reference_to_first_pose:
                                    observed_reference = str(
                                        header.get("base_pose_frame_id") or ""
                                    ).lstrip("/")
                                    reference_T_base = validate_rigid_transform(
                                        np.asarray(
                                            header.get("base_pose_matrix"),
                                            dtype=np.float64,
                                        ),
                                        "reference_T_base",
                                    )
                                    reference_T_base_for_session = (
                                        planar_reference_T_base(reference_T_base)
                                        if args.anchor_reference_planar_only
                                        else reference_T_base
                                    )
                                    if (
                                        args.anchor_reference_planar_only
                                        and camera_extrinsic is None
                                    ):
                                        raise ValueError(
                                            "planar run-local anchoring requires camera extrinsic"
                                        )
                                    if session_T_reference_anchor is None:
                                        session_T_reference_anchor = np.linalg.inv(
                                            reference_T_base_for_session
                                        )
                                        session_reference_frame_id = (
                                            observed_reference
                                        )
                                    if (
                                        observed_reference
                                        != session_reference_frame_id
                                    ):
                                        raise ValueError(
                                            "RGB-D odometry reference frame changed "
                                            "inside one run-local session"
                                        )
                                    session_reference_T_camera = (
                                        reference_T_base_for_session
                                        @ camera_extrinsic.base_T_camera
                                        if args.anchor_reference_planar_only
                                        else reference_T_camera
                                    )
                                    map_T_camera = validate_rigid_transform(
                                        session_T_reference_anchor
                                        @ session_reference_T_camera,
                                        "session_T_camera",
                                    )
                                    if args.anchor_reference_planar_only:
                                        reference_T_camera = map_T_camera
                                    map_pose_rule = (
                                        "session_T_first_reference_x_"
                                        f"{observed_reference}_T_camera"
                                        + (
                                            "_planar_xy_yaw"
                                            if args.anchor_reference_planar_only
                                            else ""
                                        )
                                    )
                                else:
                                    map_T_camera, map_pose_rule = map_pose_from_reference(
                                        reference_frame_id,
                                        reference_T_camera,
                                        map_reference_alignment,
                                    )
                                map_pose_available += 1
                                map_pose_rules[map_pose_rule] += 1
                            except ValueError as exc:
                                map_pose_error = str(exc)
                                code = (
                                    "run_local_reference_pose_invalid"
                                    if args.anchor_reference_to_first_pose
                                    else "missing_map_reference_alignment"
                                    if map_reference_alignment is None
                                    else "map_reference_frame_mismatch"
                                )
                                map_pose_rejections[code] += 1
                                map_pose_rejection_examples.setdefault(
                                    code, map_pose_error
                                )
                        except ValueError as exc:
                            reference_pose_error = str(exc)
                            rejection_code = reference_pose_rejection_code(reference_pose_error)
                            reference_pose_rejections[rejection_code] += 1
                            reference_pose_rejection_examples.setdefault(rejection_code, reference_pose_error)
                if args.static_base_local_map_frame:
                    if camera_extrinsic is None:
                        raise ValueError(
                            "static base-local map frame requires a camera extrinsic"
                        )
                    map_T_camera = validate_rigid_transform(
                        camera_extrinsic.base_T_camera,
                        "static_base_local_map_T_camera",
                    )
                    reference_frame_id = "stationary_robot_base_local"
                    map_pose_rule = "stationary_robot_base_T_camera_no_odom"
                    map_pose_error = None
                    reference_pose_available += 1
                    map_pose_available += 1
                    reference_pose_frames[reference_frame_id] += 1
                    map_pose_rules[map_pose_rule] += 1
                # This is a one-time estimate of the camera/world orientation,
                # but it must correct every subsequent frame.  Applying it
                # only on the registration frame made the next tracked pose
                # fall by roughly 10 cm in the run-local odometry mode.
                if (
                    map_T_camera is not None
                    and bootstrap_camera_level_rotation is not None
                ):
                    map_T_camera = map_T_camera.copy()
                    map_T_camera[:3, :3] = (
                        bootstrap_camera_level_rotation
                        @ map_T_camera[:3, :3]
                    )
                    if (
                        args.anchor_reference_to_first_pose
                        or args.static_base_local_map_frame
                    ):
                        reference_T_camera = map_T_camera
                record: dict[str, Any] = {
                    "seq": int(header.get("seq", -1)),
                    "capture_request_id": header.get("capture_request_id"),
                    "received_ns": service_received_ns,
                    "rgb_bytes": len(parts[1]),
                    "depth_bytes": len(parts[2]),
                    "service_decode_ms": service_decode_ms[-1],
                    "mode": "decode_profile" if decode_only else "foundationpose",
                    "reference_frame_id": reference_frame_id,
                    "reference_pose_error": reference_pose_error,
                    "map_pose_rule": map_pose_rule,
                    "map_pose_error": map_pose_error,
                    "navigation_pose_samples_received": (
                        0
                        if navigation_pose_buffer is None
                        else navigation_pose_buffer.total_added
                    ),
                }
                if not decode_only:
                    frame_targets, target_schedule_cursor = select_round_robin_targets(
                        configured_targets,
                        cursor=target_schedule_cursor,
                        maximum_per_frame=args.maximum_targets_per_frame,
                    )
                    scheduled_ids = [
                        str(target["object_id"]) for target, _mask in frame_targets
                    ]
                    for object_id in scheduled_ids:
                        scheduled_frames_by_object[object_id] += 1
                    maximum_target_backlog = max(
                        maximum_target_backlog,
                        len(configured_targets) - len(frame_targets),
                    )
                    info = header.get("camera_info") or {}
                    K = np.asarray(info.get("k") or (), dtype=np.float64).reshape(3, 3)
                    depth_m = depth_mm.astype(np.float32) * 0.001
                    if rgbd_visual_odometry is not None and map_T_camera is not None:
                        level_ready = bootstrap_camera_level_rotation is not None
                        force_vo_reset = bool(
                            level_ready and not rgbd_visual_odometry_level_ready
                        )
                        map_T_camera, visual_odometry_decision = (
                            rgbd_visual_odometry.update(
                                rgb,
                                depth_m,
                                K,
                                map_T_camera,
                                force_reset=force_vo_reset,
                            )
                        )
                        rgbd_visual_odometry_level_ready = (
                            rgbd_visual_odometry_level_ready or level_ready
                        )
                        if args.anchor_reference_to_first_pose:
                            reference_T_camera = map_T_camera
                        map_pose_rule += "_rgbd_visual_odometry"
                        record["rgbd_visual_odometry"] = visual_odometry_decision
                    record["estimates"] = []
                    record["target_schedule"] = {
                        "scheduled_object_ids": scheduled_ids,
                        "total_target_count": len(configured_targets),
                        "maximum_targets_per_frame": args.maximum_targets_per_frame,
                    }
                    raw_frame_color_proposals = (
                        red_coke_instance_masks(
                            rgb,
                            depth_m,
                            minimum_pixels=args.minimum_red_mask_pixels,
                        )
                        if args.enable_red_coke_mask_recovery
                        else []
                    )
                    frame_color_proposals: list[dict[str, Any]] = []
                    for proposal in raw_frame_color_proposals:
                        try:
                            measured_axis, axis_measurement = (
                                mask_principal_axis_camera(
                                    proposal["mask"], depth_m, K
                                )
                            )
                            if (
                                axis_measurement[
                                    "principal_to_secondary_ratio"
                                ]
                                < args.minimum_red_mask_axis_ratio
                            ):
                                raise ValueError(
                                    "red_mask_axis_ratio_below_gate"
                                )
                            proposal = dict(proposal)
                            proposal["measured_axis_camera"] = measured_axis
                            proposal["axis_measurement"] = axis_measurement
                            frame_color_proposals.append(proposal)
                        except ValueError as exc:
                            red_mask_shape_rejections[str(exc)] += 1
                    ordered_object_ids = [
                        str(target["object_id"])
                        for target, _mask in configured_targets
                    ]
                    bootstrap_ready = False
                    if args.bootstrap_current_red_instances and not all(
                        registered[object_id]
                        for object_id in ordered_object_ids
                    ):
                        # Bootstrap is an atomic two-instance transaction. If
                        # either registration failed previously, retry both on
                        # the same confirmed frame rather than mixing epochs.
                        for object_id in ordered_object_ids:
                            registered[object_id] = False
                        (
                            bootstrap_ready,
                            current_red_bootstrap_streak,
                            current_red_bootstrap_previous_centroids,
                            rejection,
                        ) = advance_current_red_bootstrap_confirmation(
                            frame_color_proposals,
                            expected_instances=len(ordered_object_ids),
                            previous_centroids=(
                                current_red_bootstrap_previous_centroids
                            ),
                            current_streak=current_red_bootstrap_streak,
                            minimum_separation_px=(
                                args.current_red_bootstrap_minimum_separation_px
                            ),
                            maximum_centroid_jitter_px=(
                                args.current_red_bootstrap_maximum_centroid_jitter_px
                            ),
                            required_frames=(
                                args.current_red_bootstrap_confirmation_frames
                            ),
                        )
                        if rejection is not None:
                            current_red_bootstrap_rejections[rejection] += 1
                        if (
                            bootstrap_ready
                            and args.bootstrap_level_camera_from_red_axes
                            and bootstrap_camera_level_rotation is None
                            and map_T_camera is not None
                        ):
                            mapped_axes = []
                            for proposal in frame_color_proposals:
                                axis_map = (
                                    map_T_camera[:3, :3]
                                    @ np.asarray(
                                        proposal["measured_axis_camera"],
                                        dtype=np.float64,
                                    )
                                )
                                if axis_map[2] < 0.0:
                                    axis_map = -axis_map
                                mapped_axes.append(
                                    axis_map / np.linalg.norm(axis_map)
                                )
                            mean_axis = np.mean(mapped_axes, axis=0)
                            mean_axis /= np.linalg.norm(mean_axis)
                            bootstrap_camera_level_rotation = (
                                rotation_aligning_vectors(
                                    mean_axis, np.asarray([0.0, 0.0, 1.0])
                                )
                            )
                            bootstrap_camera_level_correction_deg = float(
                                np.degrees(
                                    np.arccos(
                                        np.clip(mean_axis[2], -1.0, 1.0)
                                    )
                                )
                            )
                            map_T_camera = map_T_camera.copy()
                            map_T_camera[:3, :3] = (
                                bootstrap_camera_level_rotation
                                @ map_T_camera[:3, :3]
                            )
                            reference_T_camera = map_T_camera
                        if map_T_camera is not None:
                            for proposal in frame_color_proposals:
                                try:
                                    proposal["observed_lowest_map_z_m"] = (
                                        observed_mask_lowest_map_z(
                                            proposal["mask"],
                                            depth_m,
                                            K,
                                            map_T_camera,
                                        )
                                    )
                                except ValueError:
                                    pass
                    predicted_uv_by_object: dict[str, np.ndarray] = {}
                    for target, _mask in configured_targets:
                        object_id = str(target["object_id"])
                        previous_camera_pose = last_camera_T_object.get(
                            object_id
                        )
                        if previous_camera_pose is None:
                            continue
                        predicted_uv = projected_mesh_center_uv(
                            previous_camera_pose,
                            mesh_centers[str(target["mesh_path"])],
                            K,
                        )
                        if predicted_uv is not None:
                            predicted_uv_by_object[object_id] = predicted_uv
                    if map_T_camera is not None and not predicted_uv_by_object:
                        camera_T_map = np.linalg.inv(map_T_camera)
                        for target, _mask in configured_targets:
                            object_id = str(target["object_id"])
                            previous_map_pose = last_map_T_object.get(object_id)
                            if previous_map_pose is None:
                                continue
                            predicted_camera_pose = (
                                camera_T_map @ previous_map_pose
                            )
                            predicted_uv = projected_mesh_center_uv(
                                predicted_camera_pose,
                                mesh_centers[str(target["mesh_path"])],
                                K,
                            )
                            if predicted_uv is not None:
                                predicted_uv_by_object[object_id] = predicted_uv
                    bootstrap_ids = (
                        [
                            object_id
                            for object_id in ordered_object_ids
                            if not registered[object_id]
                        ]
                        if args.bootstrap_current_red_instances
                        and bootstrap_ready
                        else []
                    )
                    (
                        frame_preferred_proposal,
                        frame_color_association_distances,
                    ) = associate_color_proposals(
                        ordered_object_ids,
                        predicted_uv_by_object,
                        frame_color_proposals,
                        maximum_distance_px=(
                            args.color_tracking_maximum_association_px
                        ),
                        ordered_bootstrap_object_ids=bootstrap_ids,
                    )
                    if operation_frames % args.tracking_overlay_every_frames == 0:
                        try:
                            write_red_tracking_overlay(
                                rgb,
                                frame_color_proposals,
                                frame_preferred_proposal,
                                args.output_dir / "tracking_overlay_latest.png",
                            )
                        except (OSError, RuntimeError, ValueError) as exc:
                            if len(camera_depth_gate_examples) < 30:
                                camera_depth_gate_examples.append(
                                    {
                                        "seq": int(header.get("seq", -1)),
                                        "object_id": "tracking_overlay",
                                        "reason": str(exc),
                                    }
                                )
                    candidates: dict[str, dict[str, Any]] = {}
                    for target, initial_mask in frame_targets:
                        object_id = str(target["object_id"])
                        estimator = estimators[object_id]
                        mode = "register" if not registered[object_id] else "track"
                        candidate: dict[str, Any] = {
                            "target": target,
                            "mode": mode,
                            "duration_ms": 0.0,
                            "camera_T_object": None,
                            "tracking_error": None,
                            "recovery": None,
                        }
                        try:
                            inference_started = time.perf_counter_ns()
                            if not registered[object_id]:
                                registration_mask = initial_mask
                                if args.bootstrap_current_red_instances:
                                    proposal_index = frame_preferred_proposal.get(
                                        object_id
                                    )
                                    if proposal_index is None:
                                        candidate["mode"] = (
                                            "await_complete_current_red_bootstrap"
                                        )
                                        candidate["bootstrap_waiting"] = True
                                        candidates[object_id] = candidate
                                        continue
                                    registration_mask = frame_color_proposals[
                                        proposal_index
                                    ]["mask"]
                                camera_T_object = estimator.register(
                                    K=K,
                                    rgb=rgb,
                                    depth=depth_m,
                                    ob_mask=registration_mask,
                                    iteration=args.registration_iterations,
                                )
                                registered[object_id] = True
                                if args.bootstrap_current_red_instances:
                                    bootstrap_registered_ids.add(object_id)
                                    candidate["current_red_bootstrap"] = {
                                        "proposal_index": proposal_index,
                                        "proposal_bbox_xywh": (
                                            frame_color_proposals[proposal_index][
                                                "bbox_xywh"
                                            ]
                                        ),
                                        "proposal_pixels": frame_color_proposals[
                                            proposal_index
                                        ]["pixels"],
                                    }
                            else:
                                camera_T_object = estimator.track_one(
                                    rgb=rgb,
                                    depth=depth_m,
                                    K=K,
                                    iteration=args.tracking_iterations,
                                )
                            candidate["duration_ms"] = (
                                time.perf_counter_ns() - inference_started
                            ) * 1.0e-6
                            candidate["camera_T_object"] = validate_rigid_transform(
                                np.asarray(camera_T_object, dtype=np.float64),
                                "camera_T_object",
                            )
                            proposal_index = frame_preferred_proposal.get(object_id)
                            if proposal_index is not None:
                                proposal = frame_color_proposals[proposal_index]
                                observed_lowest = proposal.get(
                                    "observed_lowest_map_z_m"
                                )
                                if observed_lowest is None and map_T_camera is not None:
                                    try:
                                        observed_lowest = observed_mask_lowest_map_z(
                                            proposal["mask"],
                                            depth_m,
                                            K,
                                            map_T_camera,
                                        )
                                        proposal["observed_lowest_map_z_m"] = (
                                            observed_lowest
                                        )
                                    except ValueError as exc:
                                        candidate["observed_mask_lowest_error"] = str(exc)
                                candidate["observed_mask_lowest_map_z_m"] = (
                                    observed_lowest
                                )
                                try:
                                    measured_axis = proposal[
                                        "measured_axis_camera"
                                    ]
                                    axis_measurement = proposal[
                                        "axis_measurement"
                                    ]
                                    (
                                        candidate["camera_T_object"],
                                        axis_correction_deg,
                                    ) = align_object_z_to_measured_axis(
                                        candidate["camera_T_object"],
                                        measured_axis,
                                        preferred_axis_camera=(
                                            last_camera_T_object[object_id][
                                                :3, 2
                                            ]
                                            if object_id
                                            in last_camera_T_object
                                            else (
                                                map_T_camera[:3, :3].T
                                                @ np.asarray(
                                                    [0.0, 0.0, 1.0]
                                                )
                                                if args.bootstrap_current_red_instances
                                                and map_T_camera is not None
                                                else None
                                            )
                                        ),
                                        model_center_m=mesh_centers[
                                            str(target["mesh_path"])
                                        ],
                                    )
                                    candidate["axis_measurement"] = {
                                        **axis_measurement,
                                        "correction_deg": axis_correction_deg,
                                        "source": "current_red_mask_metric_depth_pca",
                                    }
                                except ValueError as exc:
                                    # Tracking can continue when the current red
                                    # component is briefly occluded or lacks a
                                    # measurable long axis. Re-registration is
                                    # still fail-closed on the same condition.
                                    candidate["axis_measurement_error"] = str(exc)
                            depth_rejection, depth_validation = camera_pose_depth_rejection(
                                candidate["camera_T_object"],
                                mesh_centers[str(target["mesh_path"])],
                                K,
                                depth_m,
                                maximum_depth_residual_m=(
                                    args.maximum_camera_depth_residual_m
                                ),
                                patch_radius_px=(
                                    args.camera_depth_validation_patch_radius_px
                                ),
                            )
                            candidate["camera_depth_validation"] = depth_validation
                            if depth_rejection is None and proposal_index is not None:
                                assigned_uv = np.asarray(
                                    frame_color_proposals[proposal_index]["centroid_uv"],
                                    dtype=np.float64,
                                )
                                projected_uv = np.asarray(
                                    depth_validation["projected_center_uv"],
                                    dtype=np.float64,
                                )
                                instance_distance_px = float(
                                    np.linalg.norm(projected_uv - assigned_uv)
                                )
                                candidate["color_instance_association"] = {
                                    "distance_px": instance_distance_px,
                                    "assigned_centroid_uv": assigned_uv.astype(float).tolist(),
                                    "maximum_distance_px": (
                                        args.color_tracking_maximum_association_px
                                    ),
                                    "assignment_source": (
                                        "previous_pose_projection_one_to_one"
                                        if object_id in predicted_uv_by_object
                                        else "current_frame_left_to_right_bootstrap"
                                    ),
                                }
                                if (
                                    instance_distance_px
                                    > args.color_tracking_maximum_association_px
                                ):
                                    depth_rejection = (
                                        "tracked_pose_wrong_color_instance"
                                    )
                            if depth_rejection is not None:
                                camera_depth_gate_rejections[depth_rejection] += 1
                                if len(camera_depth_gate_examples) < 30:
                                    camera_depth_gate_examples.append(
                                        {
                                            "seq": int(header.get("seq", -1)),
                                            "object_id": object_id,
                                            "reason": depth_rejection,
                                            **depth_validation,
                                        }
                                    )
                                candidate["camera_T_object"] = None
                                candidate["tracking_error"] = ValueError(
                                    depth_rejection
                                )
                        except Exception as exc:
                            tracking_errors += 1
                            # In hand-motion mode the bootstrap mask belongs to
                            # the first inspection frame and is no longer valid
                            # after the can has moved. Keep the tracker in track
                            # mode until a fresh, can-sized depth proposal can
                            # re-register it; never reuse the stale VLM mask on
                            # the current frame.
                            if args.human_hand_object_motion and mode == "track":
                                registered[object_id] = True
                                held_tracking_after_error += 1
                            else:
                                registered[object_id] = False
                            candidate["tracking_error"] = exc
                        candidates[object_id] = candidate

                    visual_odometry_rejected = (
                        (record.get("rgbd_visual_odometry") or {}).get("status")
                        == "held_after_rejection"
                    )
                    if visual_odometry_rejected:
                        for candidate in candidates.values():
                            candidate["camera_T_object"] = None
                            candidate["tracking_error"] = ValueError(
                                "rgbd_visual_odometry_frame_rejected"
                            )
                    if args.enable_red_coke_mask_recovery and not visual_odometry_rejected:
                        for object_id, candidate in candidates.items():
                            if candidate["camera_T_object"] is None:
                                color_recovery_failure_streak[object_id] += 1
                            else:
                                color_recovery_failure_streak[object_id] = 0
                        eligible = [
                            object_id
                            for object_id in scheduled_ids
                            if color_recovery_failure_streak[object_id]
                            >= args.color_recovery_confirmation_frames
                        ]
                        if eligible:
                            color_proposals = frame_color_proposals
                            preferred_proposal = dict(
                                frame_preferred_proposal
                            )
                            pairs: list[tuple[float, str, int]] = []
                            sole_instance_recovery = bool(
                                len(eligible) == 1
                                and len(color_proposals) == 1
                            )
                            if sole_instance_recovery:
                                # A single depth-valid red component has no
                                # identity ambiguity.  Recover it even when a
                                # bad tracker pose projects behind/outside the
                                # image; the new registration still passes the
                                # metric axis and camera-depth validation below.
                                pairs.append((0.0, eligible[0], 0))
                            for object_id in eligible:
                                if sole_instance_recovery:
                                    continue
                                predicted_map_pose = last_map_T_object.get(object_id)
                                if predicted_map_pose is None or map_T_camera is None:
                                    if object_id in preferred_proposal:
                                        pairs.append(
                                            (0.0, object_id, preferred_proposal[object_id])
                                        )
                                    continue
                                target = candidates[object_id]["target"]
                                center = mesh_centers[str(target["mesh_path"])]
                                predicted_camera = np.linalg.inv(map_T_camera) @ predicted_map_pose
                                center_camera = (
                                    predicted_camera[:3, :3] @ center
                                    + predicted_camera[:3, 3]
                                )
                                if center_camera[2] <= 0.15:
                                    continue
                                predicted_uv = np.asarray(
                                    [
                                        K[0, 0] * center_camera[0] / center_camera[2]
                                        + K[0, 2],
                                        K[1, 1] * center_camera[1] / center_camera[2]
                                        + K[1, 2],
                                    ],
                                    dtype=np.float64,
                                )
                                for proposal_index, proposal in enumerate(color_proposals):
                                    if (
                                        object_id in preferred_proposal
                                        and proposal_index
                                        != preferred_proposal[object_id]
                                    ):
                                        continue
                                    distance = float(
                                        np.linalg.norm(
                                            predicted_uv
                                            - np.asarray(proposal["centroid_uv"])
                                        )
                                    )
                                    if distance <= args.color_recovery_maximum_association_px:
                                        pairs.append((distance, object_id, proposal_index))
                            used_objects: set[str] = set()
                            used_proposals: set[int] = set()
                            for distance, object_id, proposal_index in sorted(pairs):
                                if object_id in used_objects or proposal_index in used_proposals:
                                    continue
                                used_objects.add(object_id)
                                used_proposals.add(proposal_index)
                                candidate = candidates[object_id]
                                proposal = color_proposals[proposal_index]
                                try:
                                    recovery_started = time.perf_counter_ns()
                                    recovered = estimators[object_id].register(
                                        K=K,
                                        rgb=rgb,
                                        depth=depth_m,
                                        ob_mask=proposal["mask"],
                                        iteration=args.recovery_registration_iterations,
                                    )
                                    recovered = validate_rigid_transform(
                                        np.asarray(recovered, dtype=np.float64),
                                        "red_mask_recovered_camera_T_object",
                                    )
                                    measured_axis = proposal[
                                        "measured_axis_camera"
                                    ]
                                    axis_measurement = proposal[
                                        "axis_measurement"
                                    ]
                                    target = candidate["target"]
                                    recovered, axis_correction_deg = align_object_z_to_measured_axis(
                                        recovered,
                                        measured_axis,
                                        preferred_axis_camera=(
                                            last_camera_T_object[object_id][
                                                :3, 2
                                            ]
                                            if object_id
                                            in last_camera_T_object
                                            else None
                                        ),
                                        model_center_m=mesh_centers[
                                            str(target["mesh_path"])
                                        ],
                                    )
                                    rejection, validation = camera_pose_depth_rejection(
                                        recovered,
                                        mesh_centers[str(target["mesh_path"])],
                                        K,
                                        depth_m,
                                        maximum_depth_residual_m=(
                                            args.maximum_camera_depth_residual_m
                                        ),
                                        patch_radius_px=(
                                            args.camera_depth_validation_patch_radius_px
                                        ),
                                    )
                                    if rejection is not None:
                                        raise ValueError(rejection)
                                    candidate["camera_T_object"] = recovered
                                    observed_lowest = proposal.get(
                                        "observed_lowest_map_z_m"
                                    )
                                    if (
                                        observed_lowest is None
                                        and map_T_camera is not None
                                    ):
                                        observed_lowest = observed_mask_lowest_map_z(
                                            proposal["mask"],
                                            depth_m,
                                            K,
                                            map_T_camera,
                                        )
                                    candidate["observed_mask_lowest_map_z_m"] = (
                                        observed_lowest
                                    )
                                    candidate["camera_depth_validation"] = validation
                                    candidate["tracking_error"] = None
                                    candidate["axis_measurement"] = {
                                        **axis_measurement,
                                        "correction_deg": axis_correction_deg,
                                        "source": "recovery_red_mask_metric_depth_pca",
                                    }
                                    candidate["mode"] = "reregister_current_red_instance_mask"
                                    candidate["duration_ms"] = (
                                        time.perf_counter_ns() - recovery_started
                                    ) * 1.0e-6
                                    candidate["recovery"] = {
                                        "source": "current_rgb_red_instance_mask",
                                        "association_distance_px": distance,
                                        "proposal_bbox_xywh": proposal["bbox_xywh"],
                                        "proposal_pixels": proposal["pixels"],
                                    }
                                    registered[object_id] = True
                                    color_recovery_failure_streak[object_id] = 0
                                    color_mask_reinitializations += 1
                                except Exception as exc:
                                    color_mask_recovery_rejections[str(exc)] += 1

                    available_camera_poses = [
                        (object_id, candidate["camera_T_object"])
                        for object_id, candidate in candidates.items()
                        if candidate["camera_T_object"] is not None
                    ]
                    for index, (left_id, left_pose) in enumerate(available_camera_poses):
                        for right_id, right_pose in available_camera_poses[index + 1 :]:
                            left_target = candidates[left_id]["target"]
                            right_target = candidates[right_id]["target"]
                            left_center = (
                                left_pose[:3, :3]
                                @ mesh_centers[str(left_target["mesh_path"])]
                                + left_pose[:3, 3]
                            )
                            right_center = (
                                right_pose[:3, :3]
                                @ mesh_centers[str(right_target["mesh_path"])]
                                + right_pose[:3, 3]
                            )
                            horizontal_separation = float(
                                np.linalg.norm(left_center[:2] - right_center[:2])
                            )
                            identity_separation_gate = max(
                                0.052,
                                float(
                                    args.state_minimum_distinct_object_separation_m
                                ),
                            )
                            # Two identical cans above the same XY footprint
                            # are identity-ambiguous even if one estimator has
                            # assigned a different height. A full 3-D distance
                            # missed exactly this failure during hand lift and
                            # allowed the two persistent IDs to swap.
                            if horizontal_separation < identity_separation_gate:
                                def displacement_from_previous(
                                    object_id: str,
                                    current_center: np.ndarray,
                                    target: dict[str, Any],
                                ) -> float:
                                    previous = last_camera_T_object.get(object_id)
                                    if previous is None:
                                        return float("inf")
                                    previous_center = (
                                        previous[:3, :3]
                                        @ mesh_centers[str(target["mesh_path"])]
                                        + previous[:3, 3]
                                    )
                                    return float(
                                        np.linalg.norm(current_center - previous_center)
                                    )

                                left_jump = displacement_from_previous(
                                    left_id, left_center, left_target
                                )
                                right_jump = displacement_from_previous(
                                    right_id, right_center, right_target
                                )
                                if left_jump > right_jump + 1.0e-3:
                                    recovery_ids = [left_id]
                                elif right_jump > left_jump + 1.0e-3:
                                    recovery_ids = [right_id]
                                else:
                                    left_color_distance = float(
                                        (
                                            candidates[left_id].get(
                                                "color_instance_association"
                                            )
                                            or {}
                                        ).get("distance_px", float("inf"))
                                    )
                                    right_color_distance = float(
                                        (
                                            candidates[right_id].get(
                                                "color_instance_association"
                                            )
                                            or {}
                                        ).get("distance_px", float("inf"))
                                    )
                                    if (
                                        left_color_distance
                                        > right_color_distance + 1.0
                                    ):
                                        recovery_ids = [left_id]
                                    elif (
                                        right_color_distance
                                        > left_color_distance + 1.0
                                    ):
                                        recovery_ids = [right_id]
                                    else:
                                        recovery_ids = [left_id, right_id]
                                for object_id in recovery_ids:
                                    candidates[object_id]["camera_T_object"] = None
                                    candidates[object_id]["tracking_error"] = ValueError(
                                        "duplicate_instance_pose_overlap"
                                    )
                                    color_recovery_failure_streak[object_id] = max(
                                        color_recovery_failure_streak[object_id],
                                        args.color_recovery_confirmation_frames,
                                    )
                                color_mask_recovery_rejections[
                                    "duplicate_instance_pose_overlap"
                                ] += 1
                                if len(recovery_ids) == 1:
                                    duplicate_instance_targeted_recovery_count += 1
                                elif args.bootstrap_current_red_instances:
                                    # Identical estimators can converge onto the
                                    # manipulated can. If continuity and color
                                    # evidence cannot identify the loser, reset
                                    # both and use the atomic current-frame
                                    # left-to-right bootstrap as a last resort.
                                    for object_id in recovery_ids:
                                        registered[object_id] = False
                                    current_red_bootstrap_streak = 0
                                    current_red_bootstrap_previous_centroids = None
                                    duplicate_instance_atomic_rebootstrap_count += 1

                    for object_id, candidate in candidates.items():
                        accepted_camera_pose = candidate.get("camera_T_object")
                        if accepted_camera_pose is not None:
                            last_camera_T_object[object_id] = np.asarray(
                                accepted_camera_pose, dtype=np.float64
                            ).copy()

                    proposals = []
                    raw_proposals = []
                    proposal_rejections = []
                    assignment: dict[str, int] = {}
                    association_distances: dict[str, float] = {}
                    if (
                        support_surface is not None
                        and map_T_camera is not None
                        and not args.disable_depth_recovery
                        and any(
                            support_surface_matches_target(
                                support_surface, value["target"]
                            )
                            for value in candidates.values()
                        )
                    ):
                        raw_proposals = depth_instance_proposals(
                            depth_m,
                            K,
                            map_T_camera,
                            min_pixels=args.minimum_recovery_proposal_pixels,
                            support_center_xy_m=support_surface["center_xy_m"],
                            support_footprint_shape=support_surface[
                                "footprint_shape"
                            ],
                            support_radius_m=support_surface.get("radius_m"),
                            support_size_xy_m=support_surface["size_xy_m"],
                            support_surface_z_m=support_surface["surface_z_m"],
                            maximum_height_above_support_m=support_surface[
                                "maximum_height_above_support_m"
                            ],
                        )
                        for proposal in raw_proposals:
                            rejection = recovery_proposal_rejection(
                                proposal,
                                image_width=depth_m.shape[1],
                                image_height=depth_m.shape[0],
                                maximum_area_ratio=args.maximum_recovery_proposal_area_ratio,
                                maximum_width_ratio=args.maximum_recovery_proposal_width_ratio,
                                maximum_height_ratio=args.maximum_recovery_proposal_height_ratio,
                                maximum_world_span_m=args.maximum_recovery_proposal_world_span_m,
                            )
                            if rejection is None:
                                proposals.append(proposal)
                            else:
                                rejected_recovery_proposals[rejection] += 1
                                proposal_rejections.append(
                                    {
                                        "reason": rejection,
                                        "bbox_xywh": list(proposal.bbox_xywh),
                                        "pixels": proposal.pixels,
                                        "world_extent_m": list(proposal.world_extent_m),
                                    }
                                )
                        depth_proposal_frames += 1
                        depth_proposal_counts.append(float(len(proposals)))
                        predicted_positions: dict[str, list[float]] = {}
                        for object_id, candidate in candidates.items():
                            camera_T_object = candidate["camera_T_object"]
                            if camera_T_object is not None:
                                predicted_map_pose = map_T_camera @ camera_T_object
                            else:
                                predicted_map_pose = last_map_T_object.get(object_id)
                            if predicted_map_pose is not None:
                                predicted_positions[object_id] = (
                                    predicted_map_pose[:3, 3].astype(float).tolist()
                                )
                        assignment, association_distances = associate_tracks(
                            predicted_positions, proposals
                        )
                        depth_association_distances_m.extend(
                            association_distances.values()
                        )
                        for object_id, proposal_index in assignment.items():
                            distance = association_distances[object_id]
                            candidate = candidates[object_id]
                            needs_recovery = (
                                candidate["camera_T_object"] is None
                                or distance > args.reinitialize_gate_m
                            )
                            if distance > args.reinitialize_gate_m:
                                recovery_mismatch_streak[object_id] += 1
                            else:
                                recovery_mismatch_streak[object_id] = 0
                            candidate["recovery"] = {
                                "association_distance_m": distance,
                                "proposal_bbox_xywh": list(
                                    proposals[proposal_index].bbox_xywh
                                ),
                                "proposal_pixels": proposals[proposal_index].pixels,
                                "reinitialize_gate_m": args.reinitialize_gate_m,
                                "reinitialized": False,
                                "confirmation_streak": recovery_mismatch_streak[object_id],
                                "confirmation_frames": args.reinitialize_confirmation_frames,
                            }
                            if not needs_recovery:
                                continue
                            if (
                                candidate["camera_T_object"] is not None
                                and recovery_mismatch_streak[object_id]
                                < args.reinitialize_confirmation_frames
                            ):
                                candidate["recovery"]["deferred"] = (
                                    "awaiting_consecutive_depth_disagreement"
                                )
                                continue
                            if distance > args.maximum_recovery_association_m:
                                candidate["recovery"]["rejection"] = (
                                    "association_distance_exceeds_maximum"
                                )
                                if not (
                                    args.hold_tracked_pose_on_recovery_rejection
                                    and candidate["camera_T_object"] is not None
                                ):
                                    candidate["camera_T_object"] = None
                                    registered[object_id] = bool(
                                        args.human_hand_object_motion
                                        and candidate["mode"] == "track"
                                    )
                                continue
                            try:
                                tracked_pose_before_recovery = candidate[
                                    "camera_T_object"
                                ]
                                estimator_pose_before_recovery = getattr(
                                    estimators[object_id], "pose_last", None
                                )
                                if hasattr(estimator_pose_before_recovery, "clone"):
                                    estimator_pose_before_recovery = (
                                        estimator_pose_before_recovery.clone()
                                    )
                                elif estimator_pose_before_recovery is not None:
                                    estimator_pose_before_recovery = np.asarray(
                                        estimator_pose_before_recovery
                                    ).copy()
                                recovery_started = time.perf_counter_ns()
                                recovered_pose = estimators[object_id].register(
                                    K=K,
                                    rgb=rgb,
                                    depth=depth_m,
                                    ob_mask=proposals[proposal_index].mask,
                                    iteration=args.recovery_registration_iterations,
                                )
                                recovery_duration_ms = (
                                    time.perf_counter_ns() - recovery_started
                                ) * 1.0e-6
                                candidate["duration_ms"] += recovery_duration_ms
                                recovered_camera_T_object = validate_rigid_transform(
                                    np.asarray(recovered_pose, dtype=np.float64),
                                    "recovered_camera_T_object",
                                )
                                recovered_map_T_object = validate_rigid_transform(
                                    map_T_camera @ recovered_camera_T_object,
                                    "recovered_map_T_object",
                                )
                                recovery_centroid_residual_m = float(
                                    np.linalg.norm(
                                        recovered_map_T_object[:3, 3]
                                        - np.asarray(
                                            proposals[
                                                proposal_index
                                            ].centroid_world_m,
                                            dtype=np.float64,
                                        )
                                    )
                                )
                                candidate["recovery"][
                                    "recovered_pose_centroid_residual_m"
                                ] = recovery_centroid_residual_m
                                candidate["recovery"][
                                    "maximum_recovered_pose_centroid_residual_m"
                                ] = args.maximum_recovered_pose_centroid_residual_m
                                if (
                                    recovery_centroid_residual_m
                                    > args.maximum_recovered_pose_centroid_residual_m
                                ):
                                    rejected_recovery_proposals[
                                        "recovered_pose_centroid_mismatch"
                                    ] += 1
                                    candidate["recovery"]["rejection"] = (
                                        "recovered_pose_centroid_mismatch"
                                    )
                                    # register() mutates FoundationPose.pose_last.
                                    # Restore the last tracker state so a bad
                                    # auxiliary component cannot poison all
                                    # following frames.
                                    estimators[object_id].pose_last = (
                                        estimator_pose_before_recovery
                                    )
                                    candidate["camera_T_object"] = (
                                        tracked_pose_before_recovery
                                        if args.hold_tracked_pose_on_recovery_rejection
                                        else None
                                    )
                                    recovery_mismatch_streak[object_id] = 0
                                    continue
                                candidate["camera_T_object"] = (
                                    recovered_camera_T_object
                                )
                                candidate["mode"] = (
                                    "recover_after_tracking_error"
                                    if candidate["tracking_error"] is not None
                                    else "reinitialize_depth_consistency"
                                )
                                candidate["recovery"].update(
                                    {
                                        "reinitialized": True,
                                        "registration_duration_ms": recovery_duration_ms,
                                    }
                                )
                                depth_reinitializations += 1
                                recovery_mismatch_streak[object_id] = 0
                                registered[object_id] = True
                                if candidate["tracking_error"] is not None:
                                    recovered_tracking_errors += 1
                            except Exception as exc:
                                candidate["recovery"]["error_type"] = type(exc).__name__
                                candidate["recovery"]["error"] = str(exc)
                                candidate["camera_T_object"] = None
                                registered[object_id] = bool(
                                    args.human_hand_object_motion
                                    and candidate["mode"] == "track"
                                )

                    record["depth_recovery"] = {
                        "enabled": support_surface is not None,
                        "proposal_count": len(proposals),
                        "assignment": assignment,
                        "association_distance_m": association_distances,
                        "raw_proposal_count": len(raw_proposals),
                        "proposal_rejections": proposal_rejections,
                    }
                    for object_id, candidate in candidates.items():
                        target = candidate["target"]
                        camera_T_object = candidate["camera_T_object"]
                        if (
                            camera_T_object is None
                            and args.static_supported_objects
                            and map_T_camera is not None
                            and object_id in static_latched_map_T_object
                        ):
                            # A stationary object that already passed the support
                            # gate must not jump or disappear from the twin because
                            # one raw FoundationPose frame failed.  Re-express the
                            # immutable map-frame latch in the current camera frame
                            # so the ordinary publication path remains auditable.
                            camera_T_object = static_camera_pose_from_map_latch(
                                map_T_camera,
                                static_latched_map_T_object[object_id],
                            )
                            candidate["camera_T_object"] = camera_T_object
                            candidate["mode"] = "static_latch_after_tracking_failure"
                            recovery = candidate.setdefault("recovery", {})
                            recovery["static_latch_held_after_tracking_failure"] = True
                            static_tracking_failure_holds += 1
                        if camera_T_object is None:
                            if candidate.get("bootstrap_waiting") is True:
                                # Camera startup can deliver partial exposure
                                # frames before both red cans are visible. This
                                # is expected readiness waiting, not a failed
                                # FoundationPose measurement.
                                continue
                            failures += 1
                            unrecovered_tracking_errors += int(
                                candidate["tracking_error"] is not None
                            )
                            exc = candidate["tracking_error"]
                            recovery = candidate.get("recovery") or {}
                            error_stream.write(
                                json.dumps(
                                    {
                                        "seq": header.get("seq"),
                                        "object_id": object_id,
                                        "error_type": (
                                            type(exc).__name__
                                            if exc is not None
                                            else "DepthRecoveryRejected"
                                        ),
                                        "error": (
                                            str(exc)
                                            if exc is not None
                                            else str(
                                                recovery.get("rejection")
                                                or recovery.get("error")
                                                or "no valid pose candidate"
                                            )
                                        ),
                                        "recovery": recovery,
                                        "camera_depth_validation": candidate.get(
                                            "camera_depth_validation"
                                        ),
                                        "stamp_ns": time.time_ns(),
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            error_stream.flush()
                            consecutive_visibility_failures[object_id] += 1
                            held_pose = last_map_T_object.get(object_id)
                            if state_publisher is not None and held_pose is not None:
                                held_position, held_quaternion = matrix_to_pose(
                                    held_pose
                                )
                                held_tracking_state = (
                                    TrackingState.LOST
                                    if consecutive_visibility_failures[object_id]
                                    >= 30
                                    else TrackingState.OCCLUDED
                                )
                                covariance = np.zeros((6, 6), dtype=np.float64)
                                covariance[:3, :3] = np.eye(3) * 0.05**2
                                covariance[3:, 3:] = (
                                    np.eye(3) * np.deg2rad(20.0) ** 2
                                )
                                held_state = ObjectTwinState(
                                    seq=int(header.get("seq", 0)),
                                    stamp_ns=timestamp_ns(
                                        header.get("rgb_stamp"), time.time_ns()
                                    ),
                                    frame_id="map",
                                    object_id=object_id,
                                    semantic_class=str(
                                        target.get("semantic_class") or "cola_can"
                                    ),
                                    asset_id=str(target["asset_id"]),
                                    position_m=tuple(held_position),
                                    quaternion_xyzw=tuple(held_quaternion),
                                    covariance_6x6=tuple(
                                        covariance.reshape(-1).astype(float)
                                    ),
                                    tracking_state=held_tracking_state,
                                    quality=0.0,
                                    visible_ratio=0.0,
                                    source="foundationpose_g1_rgbd_last_pose_hold",
                                    parent_id=last_parent_id_by_object.get(object_id),
                                    symmetry_equivalence=(
                                        None
                                        if args.state_symmetry_equivalence == "none"
                                        else args.state_symmetry_equivalence
                                    ),
                                )
                                held_value = held_state.to_dict()
                                held_value["producer_finished_ns"] = time.time_ns()
                                held_value["pose_held_due_to_visibility_loss"] = True
                                held_value["visibility_failure_streak"] = (
                                    consecutive_visibility_failures[object_id]
                                )
                                latest_tracking_state_by_object[object_id] = str(
                                    held_tracking_state.value
                                )
                                consecutive_tracking_states_by_object[object_id] = 0
                                state_publisher.send_json(held_value)
                                state_estimates += 1
                                map_state_estimates_by_object[object_id] += 1
                                if held_tracking_state == TrackingState.LOST:
                                    lost_hold_states_published += 1
                                else:
                                    occluded_hold_states_published += 1
                            continue
                        try:
                            duration_ms = float(candidate["duration_ms"])
                            inference_ms.append(duration_ms)
                            inference_ms_by_object[object_id].append(duration_ms)
                            position, quaternion = matrix_to_pose(
                                camera_T_object
                            )
                            reference_T_object = (
                                None
                                if reference_T_camera is None
                                else validate_rigid_transform(
                                    reference_T_camera
                                    @ camera_T_object,
                                    "reference_T_object",
                                )
                            )
                            map_T_object = (
                                None
                                if map_T_camera is None
                                else validate_rigid_transform(
                                    map_T_camera
                                    @ camera_T_object,
                                    "map_T_object",
                                )
                            )
                            object_origin_offset_m = None
                            if (
                                map_T_object is not None
                                and args.bootstrap_object_origin_support_z_m
                                is not None
                            ):
                                if object_id not in bootstrap_object_origin_offsets_m:
                                    bootstrap_object_origin_offsets_m[
                                        object_id
                                    ] = bootstrap_local_z_origin_offset(
                                        map_T_object,
                                        support_z_m=(
                                            args.bootstrap_object_origin_support_z_m
                                        ),
                                        maximum_correction_m=(
                                            args.bootstrap_object_origin_maximum_correction_m
                                        ),
                                    )
                                object_origin_offset_m = (
                                    bootstrap_object_origin_offsets_m[object_id]
                                )
                                map_T_object = apply_local_z_origin_offset(
                                    map_T_object, object_origin_offset_m
                                )
                            support_contact_state = None
                            support_contact_lowest_z_m = None
                            support_contact_correction_m = None
                            matched_support_surface = (
                                support_surface
                                if support_surface_matches_target(
                                    support_surface, target
                                )
                                else None
                            )
                            contact_surface_z = args.support_contact_surface_z_m
                            contact_center_xy = args.support_contact_center_xy_m
                            contact_radius = args.support_contact_radius_m
                            if (
                                args.support_contact_from_online_surface
                                and matched_support_surface is not None
                            ):
                                contact_surface_z = float(
                                    matched_support_surface["surface_z_m"]
                                )
                                contact_center_xy = list(
                                    matched_support_surface["center_xy_m"]
                                )
                                contact_radius = float(
                                    matched_support_surface.get("radius_m")
                                    or 0.5
                                    * max(
                                        matched_support_surface["size_xy_m"]
                                    )
                                )
                            if (
                                map_T_object is not None
                                and contact_surface_z is not None
                            ):
                                contact_gate = support_contact_stabilizers.setdefault(
                                    object_id,
                                    SupportContactStabilizer(
                                        support_z_m=(
                                            contact_surface_z
                                        ),
                                        center_xy_m=tuple(
                                            contact_center_xy
                                        ),
                                        radius_m=contact_radius,
                                        acquire_tolerance_m=(
                                            args.support_contact_acquire_tolerance_m
                                        ),
                                        release_height_m=(
                                            args.support_contact_release_height_m
                                        ),
                                        release_rise_m=(
                                            args.support_contact_release_rise_m
                                        ),
                                        confirmation_frames=(
                                            args.support_contact_confirmation_frames
                                        ),
                                    ),
                                )
                                (
                                    map_T_object,
                                    support_contact_state,
                                    support_contact_lowest_z_m,
                                    support_contact_correction_m,
                                ) = contact_gate.update(
                                    map_T_object,
                                    meshes[str(target["mesh_path"])].bounds,
                                    observed_lowest_z_m=candidate.get(
                                        "observed_mask_lowest_map_z_m"
                                    ),
                                )
                                support_contact_states[
                                    support_contact_state
                                ] += 1
                                support_contact_corrections_m.append(
                                    abs(support_contact_correction_m)
                                )
                            upright_axis_sign_canonicalized = False
                            support_upright_prior_active = bool(
                                support_contact_state
                                in {
                                    "on_support_contact_confirmed",
                                    "support_contact_candidate",
                                }
                            )
                            if (
                                map_T_object is not None
                                and args.state_maximum_upright_tilt_deg > 0.0
                                and support_upright_prior_active
                                and float(map_T_object[2, 2]) < 0.0
                            ):
                                # The cylinder long axis is undirected in the
                                # image. For this explicitly upright task,
                                # select the proper-rotation equivalent with
                                # local +Z upward; translation remains measured.
                                map_T_object = map_T_object.copy()
                                map_T_object[:3, :3] = map_T_object[:3, :3] @ np.diag(
                                    [1.0, -1.0, -1.0]
                                )
                                upright_axis_sign_canonicalized = True
                                upright_axis_sign_corrections += 1
                            inferred_parent_id = target.get("parent_id")
                            if support_contact_state is not None:
                                inferred_parent_id = (
                                    target.get("parent_id")
                                    if support_contact_state
                                    == "on_support_contact_confirmed"
                                    else None
                                )
                            support_relation = None
                            if support_contact_state is not None:
                                support_relation = support_contact_state
                            static_pose_policy = None
                            static_displacement = None
                            if (
                                map_T_object is not None
                                and matched_support_surface is not None
                            ):
                                if args.static_supported_objects:
                                    try:
                                        (
                                            map_T_object,
                                            static_displacement,
                                            static_pose_policy,
                                        ) = stabilize_static_supported_pose(
                                            map_T_object,
                                            matched_support_surface,
                                            static_latched_map_T_object.get(object_id),
                                        )
                                    except ValueError as exc:
                                        static_pose_rejections[str(exc)] += 1
                                        raise
                                    static_raw_displacement_m.append(
                                        float(static_displacement)
                                    )
                                    if object_id in static_latched_map_T_object:
                                        static_pose_holds += 1
                                    else:
                                        static_latched_map_T_object[object_id] = (
                                            map_T_object.copy()
                                        )
                                        static_pose_latches += 1
                                    inferred_parent_id = target.get("parent_id")
                                    support_relation = "static_latched_on_support"
                                bottom_z = float(map_T_object[2, 3])
                                surface_z = float(
                                    matched_support_surface["surface_z_m"]
                                )
                                if (
                                    args.snap_bottom_origin_to_support
                                    and surface_z - 0.12
                                    <= bottom_z
                                    <= surface_z + 0.20
                                ):
                                    map_T_object = map_T_object.copy()
                                    map_T_object[2, 3] = surface_z
                                    bottom_z = surface_z
                                    support_floor_corrections += 1
                                    support_relation = "bottom_snapped_to_support"
                                elif (
                                    args.clamp_bottom_origin_to_support
                                    and surface_z - 0.12 <= bottom_z < surface_z
                                ):
                                    map_T_object = map_T_object.copy()
                                    map_T_object[2, 3] = surface_z
                                    bottom_z = surface_z
                                    support_floor_corrections += 1
                                    support_relation = "bottom_clamped_to_support"
                                if args.human_hand_object_motion:
                                    center_xy = np.asarray(
                                        matched_support_surface["center_xy_m"],
                                        dtype=np.float64,
                                    )
                                    object_xy = map_T_object[:2, 3]
                                    if (
                                        matched_support_surface["footprint_shape"]
                                        == "circle"
                                    ):
                                        inside_support = float(
                                            np.linalg.norm(object_xy - center_xy)
                                        ) <= float(
                                            matched_support_surface["radius_m"]
                                        ) + 0.05
                                    else:
                                        inside_support = bool(
                                            np.all(
                                                np.abs(object_xy - center_xy)
                                                <= np.asarray(
                                                    matched_support_surface[
                                                        "size_xy_m"
                                                    ],
                                                    dtype=np.float64,
                                                )
                                                / 2.0
                                                + 0.05
                                            )
                                        )
                                    if bottom_z > surface_z + 0.035 or not inside_support:
                                        inferred_parent_id = None
                                        inferred_airborne_states += 1
                                        support_relation = "airborne_or_off_support_from_visual_pose"
                                    elif support_relation is None:
                                        support_relation = "on_support_from_visual_pose"
                            estimate = {
                                "schema_version": "dream/foundationpose-g1-estimate/v1",
                                "message_type": "ESTIMATE",
                                "object_id": object_id,
                                "asset_id": target.get("asset_id"),
                                "source_frame_seq": int(header.get("seq", -1)),
                                "sensor_stamp": header.get("rgb_stamp"),
                                "frame_id": str(
                                    header.get("rgb_frame_id")
                                    or "g1_color_optical_frame"
                                ),
                                "position_m": position,
                                "quaternion_xyzw": quaternion,
                                "camera_T_object": camera_T_object.astype(float).tolist(),
                                "mode": candidate["mode"],
                                "inference_duration_ms": duration_ms,
                                "finished_ns": time.time_ns(),
                                "runtime": "NVlabs/FoundationPose research repository",
                                "initialization_source": target["initialization_source"],
                                "persistent_identity_source": "fine_detection_object_id_plus_initial_instance_mask",
                                "upright_axis_sign_canonicalized": (
                                    upright_axis_sign_canonicalized
                                ),
                                "ground_truth_consumed": False,
                            }
                            if candidate.get("recovery") is not None:
                                estimate["depth_recovery"] = candidate["recovery"]
                            if candidate.get("camera_depth_validation") is not None:
                                estimate["camera_depth_validation"] = candidate[
                                    "camera_depth_validation"
                                ]
                            if candidate.get("axis_measurement") is not None:
                                estimate["axis_measurement"] = candidate[
                                    "axis_measurement"
                                ]
                            if candidate.get("current_red_bootstrap") is not None:
                                estimate["current_red_bootstrap"] = candidate[
                                    "current_red_bootstrap"
                                ]
                            if object_origin_offset_m is not None:
                                estimate["bootstrap_object_origin_offset_m"] = (
                                    object_origin_offset_m
                                )
                            if support_contact_state is not None:
                                estimate["support_contact"] = {
                                    "state": support_contact_state,
                                    "raw_lowest_z_m": support_contact_lowest_z_m,
                                    "observed_mask_lowest_z_m": candidate.get(
                                        "observed_mask_lowest_map_z_m"
                                    ),
                                    "applied_z_correction_m": (
                                        support_contact_correction_m
                                    ),
                                    "surface_z_m": (
                                        contact_surface_z
                                    ),
                                }
                            if reference_T_camera is not None and reference_T_object is not None:
                                reference_position, reference_quaternion = matrix_to_pose(
                                    reference_T_object
                                )
                                estimate.update(
                                    {
                                        "reference_frame_id": reference_frame_id,
                                        "reference_T_camera": reference_T_camera.astype(float).tolist(),
                                        "reference_T_object": reference_T_object.astype(float).tolist(),
                                        "reference_position_m": reference_position,
                                        "reference_quaternion_xyzw": reference_quaternion,
                                    }
                                )
                                if map_T_camera is not None and map_T_object is not None:
                                    raw_map_position, raw_map_quaternion = matrix_to_pose(
                                        map_T_object
                                    )
                                    estimate["map_T_camera"] = map_T_camera.astype(float).tolist()
                                    estimate["map_T_object"] = map_T_object.astype(float).tolist()
                                    estimate["map_position_m"] = raw_map_position
                                    estimate["map_quaternion_xyzw"] = raw_map_quaternion
                                    estimate["map_transform_rule"] = map_pose_rule
                                    if support_relation is not None:
                                        estimate["support_relation"] = support_relation
                                    if static_pose_policy is not None:
                                        estimate["static_pose_policy"] = static_pose_policy
                                        estimate["static_raw_displacement_m"] = float(
                                            static_displacement
                                        )
                                    state_stamp_ns = timestamp_ns(
                                        header.get("rgb_stamp"), service_received_ns
                                    )
                                    # Age is measured entirely on the host
                                    # clock.  RGB sensor stamps originate on
                                    # NX and are valid for ordering/pose
                                    # matching, but the two machines have no
                                    # proven sub-millisecond wall-clock sync.
                                    host_age_reference_ns = (
                                        tcp_received_ns
                                        if tcp_received_ns > 0
                                        else service_received_ns
                                    )
                                    state_age_ms = (
                                        time.time_ns() - host_age_reference_ns
                                    ) * 1.0e-6
                                    state_sensor_age_ms.append(float(state_age_ms))
                                    gate_decision = None
                                    if state_age_ms > args.state_maximum_sensor_age_ms:
                                        state_gate_rejections["stale_sensor_measurement"] += 1
                                        estimate["state_temporal_gate"] = {
                                            "accepted": False,
                                            "reason": "stale_sensor_measurement",
                                            "host_pipeline_age_ms": float(state_age_ms),
                                        }
                                    else:
                                        maximum_upright_tilt = float(
                                            args.state_maximum_upright_tilt_deg
                                        )
                                        upright_tilt_deg = float(
                                            np.degrees(
                                                np.arccos(
                                                    np.clip(
                                                        map_T_object[2, 2],
                                                        -1.0,
                                                        1.0,
                                                    )
                                                )
                                            )
                                        )
                                        conflicting_object_id = None
                                        conflicting_distance_m = None
                                        minimum_separation = float(
                                            args.state_minimum_distinct_object_separation_m
                                        )
                                        if minimum_separation > 0.0:
                                            for other_id, other_pose in last_map_T_object.items():
                                                if other_id == object_id:
                                                    continue
                                                distance_m = float(
                                                    np.linalg.norm(
                                                        map_T_object[:3, 3]
                                                        - other_pose[:3, 3]
                                                    )
                                                )
                                                if distance_m < minimum_separation:
                                                    conflicting_object_id = other_id
                                                    conflicting_distance_m = distance_m
                                                    break
                                        if (
                                            maximum_upright_tilt > 0.0
                                            and support_upright_prior_active
                                            and upright_tilt_deg
                                            > maximum_upright_tilt
                                        ):
                                            estimate["state_temporal_gate"] = {
                                                "accepted": False,
                                                "reason": "upright_task_prior_tilt_exceeded",
                                                "host_pipeline_age_ms": float(state_age_ms),
                                                "upright_tilt_deg": upright_tilt_deg,
                                                "maximum_upright_tilt_deg": (
                                                    maximum_upright_tilt
                                                ),
                                                "upright_prior_scope": (
                                                    "support_contact_only"
                                                ),
                                            }
                                            state_gate_rejections[
                                                "upright_task_prior_tilt_exceeded"
                                            ] += 1
                                        elif conflicting_object_id is not None:
                                            estimate["state_temporal_gate"] = {
                                                "accepted": False,
                                                "reason": "distinct_object_identity_overlap",
                                                "host_pipeline_age_ms": float(state_age_ms),
                                                "conflicting_object_id": conflicting_object_id,
                                                "distance_m": conflicting_distance_m,
                                                "minimum_separation_m": minimum_separation,
                                            }
                                            state_gate_rejections[
                                                "distinct_object_identity_overlap"
                                            ] += 1
                                        else:
                                            pose_gate = state_pose_gates.setdefault(
                                                object_id,
                                                PoseContinuityGate(
                                                    maximum_linear_speed_mps=(
                                                        args.state_maximum_linear_speed_mps
                                                    ),
                                                    maximum_angular_speed_deg_s=(
                                                        args.state_maximum_angular_speed_deg_s
                                                    ),
                                                    translation_slack_m=(
                                                        args.state_translation_slack_m
                                                    ),
                                                    angular_slack_deg=(
                                                        args.state_angular_slack_deg
                                                    ),
                                                    maximum_direct_gap_sec=(
                                                        args.state_maximum_direct_gap_sec
                                                    ),
                                                    jump_confirmation_frames=(
                                                        args.state_jump_confirmation_frames
                                                    ),
                                                    reacquire_translation_m=(
                                                        args.state_reacquire_translation_m
                                                    ),
                                                    reacquire_rotation_deg=(
                                                        args.state_reacquire_angular_deg
                                                    ),
                                                    symmetry_equivalence=(
                                                        None
                                                        if args.state_symmetry_equivalence
                                                        == "none"
                                                        else args.state_symmetry_equivalence
                                                    ),
                                                    allow_discontinuous_reacquisition=(
                                                        not args.state_disable_discontinuous_reacquisition
                                                    ),
                                                ),
                                            )
                                            gate_decision = pose_gate.update(
                                                map_T_object,
                                                stamp_ns=state_stamp_ns,
                                                seq=int(header.get("seq", 0)),
                                            )
                                            estimate["state_temporal_gate"] = {
                                                "accepted": gate_decision.accepted,
                                                "reason": gate_decision.reason,
                                                "host_pipeline_age_ms": float(state_age_ms),
                                                "translation_m": gate_decision.translation_m,
                                                "rotation_deg": gate_decision.rotation_deg,
                                                "confirmation_count": (
                                                    gate_decision.confirmation_count
                                                ),
                                                "reacquired": gate_decision.reacquired,
                                                "symmetry_policy": args.state_symmetry_equivalence,
                                            }
                                            if not gate_decision.accepted:
                                                state_gate_rejections[
                                                    gate_decision.reason
                                                ] += 1
                                                if len(state_gate_rejection_examples) < 20:
                                                    state_gate_rejection_examples.append(
                                                        {
                                                            "object_id": object_id,
                                                            "source_frame_seq": int(
                                                                header.get("seq", 0)
                                                            ),
                                                            **estimate["state_temporal_gate"],
                                                        }
                                                    )
                                            else:
                                                state_gate_acceptances[
                                                    gate_decision.reason
                                                ] += 1
                                                state_gate_reacquisitions += int(
                                                    gate_decision.reacquired
                                                )
                                    if gate_decision is not None and gate_decision.accepted:
                                        assert gate_decision.matrix is not None
                                        published_map_T_object = gate_decision.matrix
                                        map_position, map_quaternion = matrix_to_pose(
                                            published_map_T_object
                                        )
                                        estimate["published_map_T_object"] = (
                                            published_map_T_object.astype(float).tolist()
                                        )
                                        estimate["published_map_position_m"] = map_position
                                        estimate["published_map_quaternion_xyzw"] = (
                                            map_quaternion
                                        )
                                        last_map_T_object[object_id] = (
                                            published_map_T_object.copy()
                                        )
                                        consecutive_visibility_failures[object_id] = 0
                                        latest_tracking_state_by_object[object_id] = (
                                            TrackingState.TRACKING.value
                                        )
                                        consecutive_tracking_states_by_object[
                                            object_id
                                        ] += 1
                                        last_parent_id_by_object[object_id] = (
                                            inferred_parent_id
                                        )
                                    if (
                                        state_publisher is not None
                                        and gate_decision is not None
                                        and gate_decision.accepted
                                    ):
                                        covariance = np.zeros((6, 6), dtype=np.float64)
                                        covariance[:3, :3] = np.eye(3) * 0.02**2
                                        covariance[3:, 3:] = (
                                            np.eye(3) * np.deg2rad(10.0) ** 2
                                        )
                                        state = ObjectTwinState(
                                            seq=int(header.get("seq", 0)),
                                            stamp_ns=state_stamp_ns,
                                            frame_id="map",
                                            object_id=object_id,
                                            semantic_class=str(
                                                target.get("semantic_class") or "cola_can"
                                            ),
                                            asset_id=str(target["asset_id"]),
                                            position_m=tuple(map_position),
                                            quaternion_xyzw=tuple(map_quaternion),
                                            covariance_6x6=tuple(
                                                covariance.reshape(-1).astype(float)
                                            ),
                                            tracking_state=TrackingState.TRACKING,
                                            # Upstream track_one() exposes no
                                            # calibrated score or visibility
                                            # fraction. Do not manufacture a
                                            # confidence value from temporal
                                            # continuity alone.
                                            quality=0.0,
                                            visible_ratio=0.0,
                                            source="foundationpose_g1_rgbd",
                                            parent_id=inferred_parent_id,
                                            symmetry_equivalence=(
                                                None
                                                if args.state_symmetry_equivalence
                                                == "none"
                                                else args.state_symmetry_equivalence
                                            ),
                                        )
                                        state_value = state.to_dict()
                                        state_value["producer_finished_ns"] = time.time_ns()
                                        state_value["inference_finished_ns"] = estimate[
                                            "finished_ns"
                                        ]
                                        state_value["measurement_quality_available"] = False
                                        state_value["temporal_gate_reacquired"] = (
                                            gate_decision.reacquired
                                        )
                                        state_publisher.send_json(state_value)
                                        state_estimates += 1
                                        map_state_estimates_by_object[object_id] += 1
                            estimates.send_json(estimate)
                            record["estimates"].append(estimate)
                            inferred += 1
                        except Exception as exc:
                            failures += 1
                            registered[object_id] = False
                            error_stream.write(
                                json.dumps(
                                    {
                                        "seq": header.get("seq"),
                                        "object_id": object_id,
                                        "error_type": type(exc).__name__,
                                        "error": str(exc),
                                        "stamp_ns": time.time_ns(),
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            error_stream.flush()
                event_stream.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
                if operation_frames % 10 == 0:
                    event_stream.flush()
                if args.max_frames > 0 and operation_frames >= args.max_frames:
                    break
        finally:
            frames.close(linger=0)
            estimates.close(linger=0)
            if health is not None:
                health.close(linger=0)
            if state_publisher is not None:
                state_publisher.close(linger=0)
            context.term()
            if ros_node is not None:
                ros_node.destroy_node()
            if rclpy_module is not None and rclpy_module.ok():
                rclpy_module.shutdown()
    intervals = np.diff(np.asarray(frame_host_ns, dtype=np.int64)) * 1.0e-9 if len(frame_host_ns) > 1 else np.asarray([])
    measured_hz = None if intervals.size == 0 else float(1.0 / np.median(intervals))
    elapsed = time.monotonic() - started
    active_capture_sec = (
        0.0
        if len(frame_host_ns) < 2
        else float((frame_host_ns[-1] - frame_host_ns[0]) * 1.0e-9)
    )
    report = {
        "schema_version": "dream/g1-foundationpose-operation-report/v1",
        "mode": "decode_profile" if decode_only else "foundationpose",
        "received_packets": received,
        "operation_frames": operation_frames,
        "drained_stale_frames": drained,
        "shape_mismatch_frames": shape_mismatch,
        "failed_frames": failures,
        "foundationpose_estimates": inferred,
        "map_object_twin_states": state_estimates,
        "map_object_twin_states_by_object": dict(
            map_state_estimates_by_object
        ),
        "state_temporal_gate": {
            "policy": (
                "causal_se3_continuity_with_confirmed_reacquisition_and_"
                "full_se3_orientation"
            ),
            "scene_constraints_applied": bool(
                args.state_maximum_upright_tilt_deg > 0.0
                and args.support_contact_from_online_surface
            ),
            "maximum_sensor_age_ms": args.state_maximum_sensor_age_ms,
            "maximum_linear_speed_mps": args.state_maximum_linear_speed_mps,
            "maximum_angular_speed_deg_s": (
                args.state_maximum_angular_speed_deg_s
            ),
            "translation_slack_m": args.state_translation_slack_m,
            "angular_slack_deg": args.state_angular_slack_deg,
            "maximum_direct_gap_sec": args.state_maximum_direct_gap_sec,
            "jump_confirmation_frames": args.state_jump_confirmation_frames,
            "reacquire_translation_m": args.state_reacquire_translation_m,
            "reacquire_angular_deg": args.state_reacquire_angular_deg,
            "symmetry_equivalence": args.state_symmetry_equivalence,
            "allow_discontinuous_reacquisition": (
                not args.state_disable_discontinuous_reacquisition
            ),
            "minimum_distinct_object_separation_m": (
                args.state_minimum_distinct_object_separation_m
            ),
            "maximum_upright_tilt_deg": (
                args.state_maximum_upright_tilt_deg
            ),
            "upright_prior_scope": "support_contact_only",
            "airborne_full_6d_unconstrained": True,
            "acceptances": dict(state_gate_acceptances),
            "rejections": dict(state_gate_rejections),
            "reacquisitions": state_gate_reacquisitions,
            "rejection_examples": state_gate_rejection_examples,
            "host_pipeline_age_ms": distribution(state_sensor_age_ms),
            "age_clock": "workstation_host_tcp_receive_to_state_publish",
        },
        "state_bind_endpoint": args.state_bind_endpoint or None,
        "measured_processed_hz": measured_hz,
        "active_capture_sec": active_capture_sec,
        "measured_payload_mbps": (
            None
            if active_capture_sec <= 0.0
            else sum(payload_bytes[1:]) * 8.0 / active_capture_sec / 1.0e6
        ),
        "payload_bytes": distribution(payload_bytes),
        "receiver_decode_ms": distribution(receiver_decode_ms),
        "service_decode_ms": distribution(service_decode_ms),
        "foundationpose_inference_ms": distribution(inference_ms),
        "foundationpose_inference_ms_by_object": {
            object_id: distribution(values)
            for object_id, values in inference_ms_by_object.items()
        },
        "depth_recovery_enabled": (
            support_surface is not None and not args.disable_depth_recovery
        ),
        "camera_depth_gate": {
            "enabled": True,
            "maximum_depth_residual_m": args.maximum_camera_depth_residual_m,
            "patch_radius_px": args.camera_depth_validation_patch_radius_px,
            "rejections": dict(camera_depth_gate_rejections),
            "rejection_examples": camera_depth_gate_examples,
        },
        "color_mask_recovery": {
            "enabled": args.enable_red_coke_mask_recovery,
            "current_live_frame_bootstrap": (
                args.bootstrap_current_red_instances
            ),
            "reinitializations": color_mask_reinitializations,
            "duplicate_instance_atomic_rebootstrap_count": (
                duplicate_instance_atomic_rebootstrap_count
            ),
            "duplicate_instance_targeted_recovery_count": (
                duplicate_instance_targeted_recovery_count
            ),
            "rejections": dict(color_mask_recovery_rejections),
            "confirmation_frames": args.color_recovery_confirmation_frames,
            "maximum_association_px": args.color_recovery_maximum_association_px,
            "minimum_axis_ratio": args.minimum_red_mask_axis_ratio,
            "shape_rejections": dict(red_mask_shape_rejections),
            "bootstrap_confirmation_frames": (
                args.current_red_bootstrap_confirmation_frames
            ),
            "bootstrap_final_streak": current_red_bootstrap_streak,
            "bootstrap_rejections": dict(
                current_red_bootstrap_rejections
            ),
        },
        "depth_recovery_support_surface": support_surface,
        "support_surface_target_matching_required": True,
        "depth_recovery_support_surface_mode": (
            "online_rgbd_scene_graph"
            if args.allow_online_support_surface
            else "surveyed_file"
            if args.depth_recovery_support_surface is not None
            else "disabled"
        ),
        "depth_recovery_proposal_frames": depth_proposal_frames,
        "depth_recovery_proposal_count": distribution(depth_proposal_counts),
        "depth_recovery_association_distance_m": distribution(
            depth_association_distances_m
        ),
        "depth_reinitializations": depth_reinitializations,
        "rejected_recovery_proposals": dict(rejected_recovery_proposals),
        "support_floor_corrections": support_floor_corrections,
        "upright_axis_sign_corrections": upright_axis_sign_corrections,
        "snap_bottom_origin_to_support": args.snap_bottom_origin_to_support,
        "inferred_airborne_states": inferred_airborne_states,
        "held_tracking_after_error": held_tracking_after_error,
        "tracking_errors": tracking_errors,
        "recovered_tracking_errors": recovered_tracking_errors,
        "unrecovered_tracking_errors": unrecovered_tracking_errors,
        "visibility_loss_state_policy": {
            "occluded_after_failed_measurement": True,
            "lost_after_consecutive_frames": 30,
            "retain_last_pose": True,
            "occluded_states_published": occluded_hold_states_published,
            "lost_states_published": lost_hold_states_published,
            "current_failure_streak_by_object": dict(
                consecutive_visibility_failures
            ),
        },
        "reinitialize_gate_m": args.reinitialize_gate_m,
        "recovery_registration_iterations": args.recovery_registration_iterations,
        "maximum_recovery_association_m": args.maximum_recovery_association_m,
        "maximum_recovered_pose_centroid_residual_m": (
            args.maximum_recovered_pose_centroid_residual_m
        ),
        "reinitialize_confirmation_frames": args.reinitialize_confirmation_frames,
        "hold_tracked_pose_on_recovery_rejection": args.hold_tracked_pose_on_recovery_rejection,
        "human_hand_object_motion": args.human_hand_object_motion,
        "support_contact_from_online_surface": (
            args.support_contact_from_online_surface
        ),
        "static_supported_objects": args.static_supported_objects,
        "static_supported_pose_contract": (
            "first_plausible_xy_latched_bottom_on_support_upright_axial"
            if args.static_supported_objects
            else None
        ),
        "static_pose_latches": static_pose_latches,
        "static_pose_holds": static_pose_holds,
        "static_tracking_failure_holds": static_tracking_failure_holds,
        "static_pose_rejections": dict(static_pose_rejections),
        "static_raw_displacement_m": distribution(static_raw_displacement_m),
        "static_supported_output_gate": bool(
            not args.static_supported_objects
            or (
                static_pose_latches == len(configured_targets)
                and static_pose_holds > 0
                and not static_pose_rejections
            )
        ),
        "effective_estimate_hz_by_object": {
            object_id: (
                None if active_capture_sec <= 0.0 else len(values) / active_capture_sec
            )
            for object_id, values in inference_ms_by_object.items()
        },
        "target_scheduling": {
            "policy": "bounded_round_robin",
            "maximum_targets_per_frame": args.maximum_targets_per_frame,
            "maximum_target_backlog": maximum_target_backlog,
            "scheduled_frames_by_object": dict(scheduled_frames_by_object),
            "all_discovered_targets_scheduled": (
                set(scheduled_frames_by_object)
                == {str(target["object_id"]) for target, _mask in configured_targets}
            ),
        },
        "host_fanout_queue_ms": distribution(host_fanout_queue_ms),
        "raw_source_to_host_wall_clock_ms": distribution(raw_source_to_host_ms),
        "source_host_clock_sync_verified": False,
        "camera_extrinsic": None if camera_extrinsic is None else camera_extrinsic.to_dict(),
        "runtime_camera_config": (
            None
            if args.runtime_camera_config is None
            else str(args.runtime_camera_config)
        ),
        "runtime_camera_extrinsic_loaded": runtime_camera_extrinsic_loaded,
        "bootstrap_camera_level_calibration": {
            "enabled": args.bootstrap_level_camera_from_red_axes,
            "applied": bootstrap_camera_level_rotation is not None,
            "correction_deg": bootstrap_camera_level_correction_deg,
            "rotation_matrix": (
                None
                if bootstrap_camera_level_rotation is None
                else bootstrap_camera_level_rotation.astype(float).tolist()
            ),
            "scope": (
                "one_time_stationary_setup_camera_pitch_roll_correction; "
                "does_not_constrain_later_object_pose"
            ),
        },
        "bootstrap_object_origin_calibration": {
            "support_z_m": args.bootstrap_object_origin_support_z_m,
            "maximum_correction_m": (
                args.bootstrap_object_origin_maximum_correction_m
            ),
            "local_z_offsets_m_by_object": dict(
                bootstrap_object_origin_offsets_m
            ),
            "scope": (
                "one_time_local_object_frame calibration; later translation "
                "and rotation remain unrestricted"
            ),
        },
        "support_contact_stabilization": {
            "enabled": bool(
                args.support_contact_surface_z_m is not None
                or args.support_contact_from_online_surface
            ),
            "source": (
                "target_matched_online_vlm_sam2_surface"
                if args.support_contact_from_online_surface
                else "fixed_cli_geometry"
            ),
            "surface_z_m": (
                (support_surface or {}).get("surface_z_m")
                if args.support_contact_from_online_surface
                else args.support_contact_surface_z_m
            ),
            "center_xy_m": (
                (support_surface or {}).get("center_xy_m")
                if args.support_contact_from_online_surface
                else args.support_contact_center_xy_m
            ),
            "radius_m": (
                (support_surface or {}).get("radius_m")
                if args.support_contact_from_online_surface
                else args.support_contact_radius_m
            ),
            "confirmation_frames": args.support_contact_confirmation_frames,
            "acquire_tolerance_m": args.support_contact_acquire_tolerance_m,
            "release_height_m": args.support_contact_release_height_m,
            "release_rise_m": args.support_contact_release_rise_m,
            "states": dict(support_contact_states),
            "observed_support_bias_m_by_object": {
                object_id: gate.observed_support_bias_m
                for object_id, gate in support_contact_stabilizers.items()
            },
            "absolute_z_correction_m": distribution(
                support_contact_corrections_m
            ),
            "policy": (
                "contact-confirmed lowest-mesh-point support; immediate "
                "release on lift; no airborne Z constraint"
            ),
        },
        "reference_pose_available_frames": reference_pose_available,
        "reference_pose_frames": dict(reference_pose_frames),
        "reference_pose_rejections": dict(reference_pose_rejections),
        "reference_pose_rejection_examples": reference_pose_rejection_examples,
        "rgb_base_pose_delta_ms": distribution(rgb_base_pose_delta_ms),
        "navigation_map_pose_delta_ms": distribution(navigation_pose_delta_ms),
        "navigation_pose_samples_received": (
            0
            if navigation_pose_buffer is None
            else navigation_pose_buffer.total_added
        ),
        "navigation_pose_continuity_gate": {
            "policy": "single_authority_causal_se3_continuity",
            "configured_topic": (
                None if live_session is None else live_session.navigation_pose_topic
            ),
            "accepted_buffer_samples": (
                0
                if navigation_pose_buffer is None
                else navigation_pose_buffer.total_added
            ),
            "decisions": dict(navigation_pose_gate_stats),
            "rejection_examples": navigation_pose_gate_examples,
            "maximum_linear_speed_mps": 2.0,
            "maximum_angular_speed_deg_s": 240.0,
            "jump_confirmation_frames": 8,
        },
        "navigation_pose_subscription_qos": (
            None
            if live_session is None
            else {
                "reliability": "best_effort",
                "history": "keep_last",
                "depth": 1,
                "application_history_samples": 256,
            }
        ),
        "map_reference_alignment": (
            None
            if map_reference_alignment is None
            else map_reference_alignment.to_dict()
        ),
        "live_map_session": None if live_session is None else live_session.to_dict(),
        "run_local_pose_anchor": {
            "enabled": args.anchor_reference_to_first_pose,
            "planar_xy_yaw_only": args.anchor_reference_planar_only,
            "reference_frame_id": session_reference_frame_id,
            "session_T_reference": (
                None
                if session_T_reference_anchor is None
                else session_T_reference_anchor.astype(float).tolist()
            ),
        },
        "rgbd_visual_odometry": (
            None
            if rgbd_visual_odometry is None
            else rgbd_visual_odometry.report()
        ),
        "pose_authority": (
            "timestamp_matched_navigation_map_T_base"
            if live_session is not None
            else (
                "synchronized_rgbd_header_planar_odom_anchored_to_first_pose"
                if args.anchor_reference_planar_only
                else "synchronized_rgbd_header_odom_anchored_to_first_pose"
            )
            if args.anchor_reference_to_first_pose
            else "legacy_rgbd_header_reference_pose"
        ),
        "map_pose_available_frames": map_pose_available,
        "map_pose_rules": dict(map_pose_rules),
        "map_pose_rejections": dict(map_pose_rejections),
        "map_pose_rejection_examples": map_pose_rejection_examples,
        "map_pose_publish_rule": (
            "timestamp-matched navigation map_T_base composed with base_T_camera"
            if live_session is not None
            else (
                "inverse(first planar odom x/y/yaw) composed with current planar "
                "odom x/y/yaw and base_T_camera"
                if args.anchor_reference_planar_only
                else "inverse(first odom_T_base) composed with current odom_T_base and base_T_camera"
            )
            if args.anchor_reference_to_first_pose
            else "base pose is already map-frame, or an explicit validated "
            "map_T_reference alignment is supplied"
        ),
        "model_load_ms": model_load_ms,
        "bootstrap_frame_contract": bootstrap_frame_contract,
        "bootstrap_exact_frame_hash_verified": bool(bootstrap_frame_contract),
        "bootstrap_registered_object_ids": sorted(bootstrap_registered_ids),
        "bootstrap_registration_ms_by_object": bootstrap_registration_ms,
        "first_live_frame_policy": (
            "register_all_ids_from_first_complete_current_red_instance_frame"
            if args.bootstrap_current_red_instances
            else "track_after_exact_saved_frame_registration"
            if bootstrap_registered_ids
            else "register_on_first_received_live_frame"
        ),
        "target_count": len(configured_targets),
        "target_config": [target for target, _mask in configured_targets],
        "dynamic_target_dir": (
            None if dynamic_target_dir is None else str(dynamic_target_dir)
        ),
        "dynamic_target_bundles": sorted(seen_dynamic_target_bundles),
        "dynamic_target_events": dynamic_target_events,
        "identity_policy": (
            None
            if decode_only
            else (
                "current-frame left-to-right bootstrap once, then previous-pose "
                "projection one-to-one association; one tracker per instance"
                if args.bootstrap_current_red_instances
                else "fine-detection persistent object_id plus per-instance "
                "first-frame mask; one tracker per instance"
            )
        ),
        "ground_truth_consumed": False,
        "asset_blocker": (
            None
            if not decode_only
            else "target config with per-instance first-frame masks is required"
        ),
        "g1_transport_contract_frames": g1_transport_contract_frames,
        "synthetic_input_frames": synthetic_input_frames,
        "live_g1_foundationpose_inference_claim": bool(
            not decode_only
            and inferred > 0
            and g1_transport_contract_frames > 0
            and synthetic_input_frames == 0
        ),
        "elapsed_wall_sec": elapsed,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if operation_frames > 0 and failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
