"""Observable-only guards for stale RGB-D render buffers.

RTX render products can occasionally return the preceding depth image after a
camera teleport / large keyframe motion.  Fusing that image with the *new*
camera pose creates a detached copy of the scene in the voxel map.  The guard
in this module deliberately uses only the incoming pose and depth streams; it
does not inspect simulator labels, object AABBs, or any other ground truth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


DEFAULT_TRANSLATION_THRESHOLD_M = 0.05
DEFAULT_ROTATION_THRESHOLD_DEG = 5.0
DEFAULT_DEPTH_ATOL_M = 0.0015
DEFAULT_MIN_VALID_OVERLAP_RATIO = 0.90
DEFAULT_MIN_COMPARED_PIXEL_RATIO = 0.05
DEFAULT_DUPLICATE_PIXEL_RATIO = 0.995
DEFAULT_MAX_DEPTH_MAE_M = 0.0010


def camera_pose_delta(previous_pose: np.ndarray, current_pose: np.ndarray) -> dict[str, float]:
    """Return translation and geodesic rotation between two camera poses."""

    previous = np.asarray(previous_pose, dtype=np.float64)
    current = np.asarray(current_pose, dtype=np.float64)
    if previous.shape != (4, 4) or current.shape != (4, 4):
        raise ValueError("camera poses must both have shape (4, 4)")
    if not np.all(np.isfinite(previous)) or not np.all(np.isfinite(current)):
        raise ValueError("camera poses must contain only finite values")

    translation_m = float(np.linalg.norm(current[:3, 3] - previous[:3, 3]))
    relative_rotation = previous[:3, :3].T @ current[:3, :3]
    cosine = float(np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0))
    rotation_deg = float(math.degrees(math.acos(cosine)))
    return {
        "translation_m": translation_m,
        "rotation_deg": rotation_deg,
    }


def compare_depth_frames(
    previous_depth: np.ndarray,
    current_depth: np.ndarray,
    *,
    depth_atol_m: float = DEFAULT_DEPTH_ATOL_M,
    min_valid_overlap_ratio: float = DEFAULT_MIN_VALID_OVERLAP_RATIO,
    min_compared_pixel_ratio: float = DEFAULT_MIN_COMPARED_PIXEL_RATIO,
    duplicate_pixel_ratio: float = DEFAULT_DUPLICATE_PIXEL_RATIO,
    max_depth_mae_m: float = DEFAULT_MAX_DEPTH_MAE_M,
) -> dict[str, Any]:
    """Measure whether two depth images are anomalously close.

    Invalid pixels are excluded instead of being allowed to dominate the
    duplicate score.  ``valid_overlap_ratio`` is measured over the union of
    valid pixels, while ``compared_pixel_ratio`` prevents a tiny valid patch
    from declaring a whole image duplicated.
    """

    previous = np.asarray(previous_depth, dtype=np.float32)
    current = np.asarray(current_depth, dtype=np.float32)
    if previous.shape != current.shape:
        return {
            "depth_duplicate": False,
            "reason": "depth_shape_changed",
            "previous_shape": list(previous.shape),
            "current_shape": list(current.shape),
            "valid_overlap_ratio": 0.0,
            "compared_pixel_ratio": 0.0,
            "close_pixel_ratio": 0.0,
            "depth_mae_m": None,
            "depth_max_abs_diff_m": None,
        }
    if previous.size == 0:
        return {
            "depth_duplicate": False,
            "reason": "empty_depth_image",
            "previous_shape": list(previous.shape),
            "current_shape": list(current.shape),
            "valid_overlap_ratio": 0.0,
            "compared_pixel_ratio": 0.0,
            "close_pixel_ratio": 0.0,
            "depth_mae_m": None,
            "depth_max_abs_diff_m": None,
        }

    previous_valid = np.isfinite(previous) & (previous > 0.0)
    current_valid = np.isfinite(current) & (current > 0.0)
    valid_union = previous_valid | current_valid
    valid_overlap = previous_valid & current_valid
    union_count = int(np.count_nonzero(valid_union))
    overlap_count = int(np.count_nonzero(valid_overlap))
    valid_overlap_ratio = float(overlap_count / union_count) if union_count else 0.0
    compared_pixel_ratio = float(overlap_count / previous.size)

    if overlap_count == 0:
        depth_mae_m = None
        max_abs_diff_m = None
        close_ratio = 0.0
    else:
        difference = np.abs(current[valid_overlap] - previous[valid_overlap]).astype(np.float64)
        depth_mae_m = float(np.mean(difference))
        max_abs_diff_m = float(np.max(difference))
        close_ratio = float(np.mean(difference <= float(depth_atol_m)))

    enough_valid_evidence = bool(
        valid_overlap_ratio >= float(min_valid_overlap_ratio)
        and compared_pixel_ratio >= float(min_compared_pixel_ratio)
    )
    depth_duplicate = bool(
        enough_valid_evidence
        and close_ratio >= float(duplicate_pixel_ratio)
        and depth_mae_m is not None
        and depth_mae_m <= float(max_depth_mae_m)
    )
    return {
        "depth_duplicate": depth_duplicate,
        "reason": "near_identical_valid_depth" if depth_duplicate else "depth_updated",
        "previous_shape": list(previous.shape),
        "current_shape": list(current.shape),
        "valid_overlap_ratio": valid_overlap_ratio,
        "compared_pixel_ratio": compared_pixel_ratio,
        "close_pixel_ratio": close_ratio,
        "depth_mae_m": depth_mae_m,
        "depth_max_abs_diff_m": max_abs_diff_m,
    }


def evaluate_stale_rgbd_frame(
    previous_depth: np.ndarray | None,
    current_depth: np.ndarray,
    previous_camera_pose: np.ndarray | None,
    current_camera_pose: np.ndarray,
    *,
    translation_threshold_m: float = DEFAULT_TRANSLATION_THRESHOLD_M,
    rotation_threshold_deg: float = DEFAULT_ROTATION_THRESHOLD_DEG,
    depth_atol_m: float = DEFAULT_DEPTH_ATOL_M,
    min_valid_overlap_ratio: float = DEFAULT_MIN_VALID_OVERLAP_RATIO,
    min_compared_pixel_ratio: float = DEFAULT_MIN_COMPARED_PIXEL_RATIO,
    duplicate_pixel_ratio: float = DEFAULT_DUPLICATE_PIXEL_RATIO,
    max_depth_mae_m: float = DEFAULT_MAX_DEPTH_MAE_M,
) -> dict[str, Any]:
    """Decide whether an RGB-D frame must be withheld from map fusion.

    Repeated observations from a stationary camera are valid and are never
    rejected by this rule.  Rejection requires *both* a significant supplied
    camera-pose change and near-identical valid depth pixels.
    """

    thresholds = {
        "translation_threshold_m": float(translation_threshold_m),
        "rotation_threshold_deg": float(rotation_threshold_deg),
        "depth_atol_m": float(depth_atol_m),
        "min_valid_overlap_ratio": float(min_valid_overlap_ratio),
        "min_compared_pixel_ratio": float(min_compared_pixel_ratio),
        "duplicate_pixel_ratio": float(duplicate_pixel_ratio),
        "max_depth_mae_m": float(max_depth_mae_m),
    }
    if previous_depth is None or previous_camera_pose is None:
        return {
            "reject": False,
            "reason": "no_previous_frame",
            "pose_changed_significantly": False,
            "depth_duplicate": False,
            "pose_delta": None,
            "depth_comparison": None,
            "thresholds": thresholds,
            "ground_truth_used": False,
        }

    pose_delta = camera_pose_delta(previous_camera_pose, current_camera_pose)
    pose_changed = bool(
        pose_delta["translation_m"] >= float(translation_threshold_m)
        or pose_delta["rotation_deg"] >= float(rotation_threshold_deg)
    )
    comparison = compare_depth_frames(
        previous_depth,
        current_depth,
        depth_atol_m=depth_atol_m,
        min_valid_overlap_ratio=min_valid_overlap_ratio,
        min_compared_pixel_ratio=min_compared_pixel_ratio,
        duplicate_pixel_ratio=duplicate_pixel_ratio,
        max_depth_mae_m=max_depth_mae_m,
    )
    reject = bool(pose_changed and comparison["depth_duplicate"])
    if reject:
        reason = "significant_pose_change_with_repeated_depth"
    elif not pose_changed:
        reason = "pose_change_below_guard_threshold"
    else:
        reason = "depth_updated_after_pose_change"
    return {
        "reject": reject,
        "reason": reason,
        "pose_changed_significantly": pose_changed,
        "depth_duplicate": bool(comparison["depth_duplicate"]),
        "pose_delta": pose_delta,
        "depth_comparison": comparison,
        "thresholds": thresholds,
        "ground_truth_used": False,
    }
