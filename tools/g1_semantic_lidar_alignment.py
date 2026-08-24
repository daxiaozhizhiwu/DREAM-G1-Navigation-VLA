#!/usr/bin/env python3
"""Estimate a physically validated SE(2) transform between G1 map frames.

The DREAM RGB-D mapper and Faster-LIO intentionally keep their native map
frames.  This module pairs simultaneous robot poses from those two frames and
only publishes ``semantic_from_lidar`` after a motion baseline and robust-fit
residual gates have both passed.  Until then no transform is exposed, which
prevents a visually plausible but physically unsupported map overlay.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    """Wrap angles to [-pi, pi)."""

    return (np.asarray(value) + math.pi) % (2.0 * math.pi) - math.pi


def _finite_pose(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        pose = [float(value[0]), float(value[1]), float(value[2])]
    except (TypeError, ValueError, OverflowError):
        return None
    return pose if all(math.isfinite(item) for item in pose) else None


def _iso_timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return float(parsed.timestamp())
    except (TypeError, ValueError, OverflowError):
        return None


def metadata_pose_timestamp(metadata: dict[str, Any], fallback: float) -> float:
    """Return the timestamp associated with ``robot_xyt`` when available."""

    for key in ("pose_source_stamp", "source_stamp", "pose_stamp", "updated_at", "map_updated_at"):
        value = metadata.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            numeric = float(value)
            # Both machines use epoch-based ROS/system time in the G1 setup.
            # Small simulation-relative stamps cannot be compared to mtimes.
            if numeric > 100_000_000.0:
                return numeric
        parsed = _iso_timestamp(value)
        if parsed is not None:
            return parsed
    return float(fallback)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class AlignmentConfig:
    max_samples: int = 240
    min_samples: int = 6
    min_inliers: int = 5
    min_inlier_ratio: float = 0.65
    max_pair_time_skew_sec: float = 1.5
    min_sample_translation_m: float = 0.025
    min_sample_yaw_deg: float = 1.5
    min_translation_baseline_m: float = 0.8
    min_yaw_baseline_deg: float = 35.0
    position_inlier_threshold_m: float = 0.20
    yaw_inlier_threshold_deg: float = 12.0
    max_position_rmse_m: float = 0.15
    max_position_median_m: float = 0.10
    max_yaw_rmse_deg: float = 8.0
    max_heading_position_disagreement_deg: float = 15.0


@dataclass
class PosePair:
    semantic_xyt: list[float]
    lidar_xyt: list[float]
    semantic_stamp: float
    lidar_stamp: float
    time_skew_sec: float


def _max_position_baseline(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    deltas = points[:, None, :] - points[None, :, :]
    return float(np.sqrt(np.sum(deltas * deltas, axis=2)).max(initial=0.0))


def _max_yaw_baseline(yaws: np.ndarray) -> float:
    if yaws.size < 2:
        return 0.0
    deltas = np.abs(wrap_angle(yaws[:, None] - yaws[None, :]))
    return float(np.max(deltas, initial=0.0))


def _circular_medoid(angles: np.ndarray) -> float:
    if angles.size == 0:
        return 0.0
    costs = np.median(np.abs(wrap_angle(angles[:, None] - angles[None, :])), axis=1)
    return float(angles[int(np.argmin(costs))])


def _rotation(theta: float) -> np.ndarray:
    cosine, sine = math.cos(theta), math.sin(theta)
    return np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def _translation_for_theta(
    lidar_xy: np.ndarray,
    semantic_xy: np.ndarray,
    theta: float,
) -> np.ndarray:
    transformed = lidar_xy @ _rotation(theta).T
    return np.median(semantic_xy - transformed, axis=0)


def _residuals(
    lidar_xy: np.ndarray,
    semantic_xy: np.ndarray,
    lidar_yaw: np.ndarray,
    semantic_yaw: np.ndarray,
    theta: float,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predicted = lidar_xy @ _rotation(theta).T + translation[None, :]
    position = np.linalg.norm(predicted - semantic_xy, axis=1)
    yaw = np.abs(wrap_angle(lidar_yaw + theta - semantic_yaw))
    return position, yaw


def _kabsch_angle(lidar_xy: np.ndarray, semantic_xy: np.ndarray) -> float | None:
    if lidar_xy.shape[0] < 2:
        return None
    lidar_centered = lidar_xy - np.mean(lidar_xy, axis=0, keepdims=True)
    semantic_centered = semantic_xy - np.mean(semantic_xy, axis=0, keepdims=True)
    if (
        float(np.linalg.norm(lidar_centered)) < 1e-6
        or float(np.linalg.norm(semantic_centered)) < 1e-6
    ):
        return None
    covariance = lidar_centered.T @ semantic_centered
    u_matrix, _singular, vt_matrix = np.linalg.svd(covariance)
    rotation = vt_matrix.T @ u_matrix.T
    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0
        rotation = vt_matrix.T @ u_matrix.T
    return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def _candidate_angles(
    lidar_xy: np.ndarray,
    semantic_xy: np.ndarray,
    lidar_yaw: np.ndarray,
    semantic_yaw: np.ndarray,
) -> list[float]:
    candidates = [float(value) for value in wrap_angle(semantic_yaw - lidar_yaw)]
    count = int(lidar_xy.shape[0])
    for left in range(count):
        for right in range(left + 1, count):
            lidar_delta = lidar_xy[right] - lidar_xy[left]
            semantic_delta = semantic_xy[right] - semantic_xy[left]
            lidar_distance = float(np.linalg.norm(lidar_delta))
            semantic_distance = float(np.linalg.norm(semantic_delta))
            if lidar_distance < 0.15 or semantic_distance < 0.15:
                continue
            scale_ratio = semantic_distance / lidar_distance
            if not 0.6 <= scale_ratio <= 1.6:
                continue
            candidates.append(
                float(
                    wrap_angle(
                        math.atan2(semantic_delta[1], semantic_delta[0])
                        - math.atan2(lidar_delta[1], lidar_delta[0])
                    )
                )
            )
    return candidates


def _invalid_report(
    reason: str,
    *,
    sample_count: int,
    latest_pair_status: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "valid": False,
        "physically_validated": False,
        "reason": str(reason),
        "method": "robust_paired_robot_trajectory_se2",
        "sample_count": int(sample_count),
        "latest_pair_status": str(latest_pair_status),
        "semantic_from_lidar": None,
        "semantic_from_lidar_se2": None,
    }
    if details:
        report.update(details)
    return report


def fit_semantic_from_lidar(
    samples: Iterable[PosePair],
    config: AlignmentConfig,
    *,
    latest_pair_status: str = "not_observed",
) -> dict[str, Any]:
    """Robustly fit ``p_semantic = T_semantic_lidar p_lidar``."""

    pairs = list(samples)
    if len(pairs) < int(config.min_samples):
        return _invalid_report(
            "insufficient_synchronized_pose_pairs",
            sample_count=len(pairs),
            latest_pair_status=latest_pair_status,
            details={"required_sample_count": int(config.min_samples)},
        )

    semantic = np.asarray([pair.semantic_xyt for pair in pairs], dtype=np.float64)
    lidar = np.asarray([pair.lidar_xyt for pair in pairs], dtype=np.float64)
    semantic_xy, lidar_xy = semantic[:, :2], lidar[:, :2]
    semantic_yaw, lidar_yaw = semantic[:, 2], lidar[:, 2]
    position_gate = float(config.position_inlier_threshold_m)
    yaw_gate = math.radians(float(config.yaw_inlier_threshold_deg))

    best: tuple[int, float, float, float, np.ndarray, np.ndarray] | None = None
    for theta in _candidate_angles(lidar_xy, semantic_xy, lidar_yaw, semantic_yaw):
        translation = _translation_for_theta(lidar_xy, semantic_xy, theta)
        position_error, yaw_error = _residuals(
            lidar_xy,
            semantic_xy,
            lidar_yaw,
            semantic_yaw,
            theta,
            translation,
        )
        inliers = (position_error <= position_gate) & (yaw_error <= yaw_gate)
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count == 0:
            continue
        score = (
            inlier_count,
            -float(np.median(position_error[inliers])),
            -float(np.median(yaw_error[inliers])),
        )
        if best is None or score > best[:3]:
            best = (*score, float(theta), translation, inliers)

    if best is None:
        return _invalid_report(
            "robust_fit_found_no_inliers",
            sample_count=len(pairs),
            latest_pair_status=latest_pair_status,
        )

    initial_inliers = best[5]
    initial_position_baseline = min(
        _max_position_baseline(lidar_xy[initial_inliers]),
        _max_position_baseline(semantic_xy[initial_inliers]),
    )
    # Near-pure in-place turns have no translational lever arm: Kabsch would
    # fit sensor jitter and return an arbitrary angle.  In that case the
    # independently observed yaw offset is the physically meaningful rotation.
    position_theta = (
        _kabsch_angle(lidar_xy[initial_inliers], semantic_xy[initial_inliers])
        if initial_position_baseline
        >= min(0.40, 0.5 * float(config.min_translation_baseline_m))
        else None
    )
    yaw_differences = wrap_angle(semantic_yaw[initial_inliers] - lidar_yaw[initial_inliers])
    yaw_theta = _circular_medoid(np.asarray(yaw_differences, dtype=np.float64))
    if position_theta is None:
        theta = yaw_theta
        heading_disagreement = None
    else:
        heading_disagreement = abs(float(wrap_angle(position_theta - yaw_theta)))
        # Position pairs and heading offsets are independent measurements of
        # the same frame rotation.  Use their circular midpoint after RANSAC.
        theta = float(
            position_theta
            + 0.5 * float(wrap_angle(yaw_theta - position_theta))
        )
    theta = float(wrap_angle(theta))
    translation = _translation_for_theta(
        lidar_xy[initial_inliers],
        semantic_xy[initial_inliers],
        theta,
    )
    position_error, yaw_error = _residuals(
        lidar_xy,
        semantic_xy,
        lidar_yaw,
        semantic_yaw,
        theta,
        translation,
    )
    inliers = (position_error <= position_gate) & (yaw_error <= yaw_gate)
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = float(inlier_count / max(1, len(pairs)))

    if inlier_count:
        translation = _translation_for_theta(
            lidar_xy[inliers],
            semantic_xy[inliers],
            theta,
        )
        position_error, yaw_error = _residuals(
            lidar_xy,
            semantic_xy,
            lidar_yaw,
            semantic_yaw,
            theta,
            translation,
        )

    semantic_translation_baseline = _max_position_baseline(semantic_xy[inliers])
    lidar_translation_baseline = _max_position_baseline(lidar_xy[inliers])
    semantic_yaw_baseline = _max_yaw_baseline(semantic_yaw[inliers])
    lidar_yaw_baseline = _max_yaw_baseline(lidar_yaw[inliers])
    translation_baseline = min(semantic_translation_baseline, lidar_translation_baseline)
    yaw_baseline = min(semantic_yaw_baseline, lidar_yaw_baseline)
    movement_valid = (
        translation_baseline >= float(config.min_translation_baseline_m)
        or yaw_baseline >= math.radians(float(config.min_yaw_baseline_deg))
    )

    if inlier_count:
        inlier_position = position_error[inliers]
        inlier_yaw = yaw_error[inliers]
        position_rmse = float(np.sqrt(np.mean(inlier_position * inlier_position)))
        position_median = float(np.median(inlier_position))
        position_max = float(np.max(inlier_position))
        yaw_rmse = float(np.sqrt(np.mean(inlier_yaw * inlier_yaw)))
        yaw_median = float(np.median(inlier_yaw))
        yaw_max = float(np.max(inlier_yaw))
        time_skews = np.asarray([pair.time_skew_sec for pair in pairs], dtype=np.float64)[inliers]
    else:
        position_rmse = position_median = position_max = float("inf")
        yaw_rmse = yaw_median = yaw_max = float("inf")
        time_skews = np.asarray([], dtype=np.float64)

    details = {
        "inlier_count": inlier_count,
        "outlier_count": int(len(pairs) - inlier_count),
        "inlier_ratio": inlier_ratio,
        "motion_baseline": {
            "translation_m": translation_baseline,
            "semantic_translation_m": semantic_translation_baseline,
            "lidar_translation_m": lidar_translation_baseline,
            "yaw_deg": math.degrees(yaw_baseline),
            "semantic_yaw_deg": math.degrees(semantic_yaw_baseline),
            "lidar_yaw_deg": math.degrees(lidar_yaw_baseline),
            "required_translation_m": float(config.min_translation_baseline_m),
            "required_yaw_deg": float(config.min_yaw_baseline_deg),
        },
        "residual": {
            "position_rmse_m": position_rmse,
            "position_median_m": position_median,
            "position_max_m": position_max,
            "yaw_rmse_deg": math.degrees(yaw_rmse),
            "yaw_median_deg": math.degrees(yaw_median),
            "yaw_max_deg": math.degrees(yaw_max),
            "heading_position_disagreement_deg": (
                None if heading_disagreement is None else math.degrees(heading_disagreement)
            ),
        },
        "pair_time_skew_sec": {
            "median": float(np.median(time_skews)) if time_skews.size else None,
            "max": float(np.max(time_skews)) if time_skews.size else None,
            "gate": float(config.max_pair_time_skew_sec),
        },
    }

    failure_reason = ""
    if inlier_count < int(config.min_inliers):
        failure_reason = "insufficient_robust_inliers"
    elif inlier_ratio < float(config.min_inlier_ratio):
        failure_reason = "inlier_ratio_below_gate"
    elif not movement_valid:
        failure_reason = "insufficient_motion_baseline"
    elif position_rmse > float(config.max_position_rmse_m):
        failure_reason = "position_rmse_above_gate"
    elif position_median > float(config.max_position_median_m):
        failure_reason = "position_median_above_gate"
    elif math.degrees(yaw_rmse) > float(config.max_yaw_rmse_deg):
        failure_reason = "yaw_rmse_above_gate"
    elif (
        heading_disagreement is not None
        and translation_baseline >= float(config.min_translation_baseline_m)
        and math.degrees(heading_disagreement)
        > float(config.max_heading_position_disagreement_deg)
    ):
        failure_reason = "position_heading_rotation_disagree"
    if failure_reason:
        return _invalid_report(
            failure_reason,
            sample_count=len(pairs),
            latest_pair_status=latest_pair_status,
            details=details,
        )

    rotation = _rotation(theta)
    transform_se2 = [
        [float(rotation[0, 0]), float(rotation[0, 1]), float(translation[0])],
        [float(rotation[1, 0]), float(rotation[1, 1]), float(translation[1])],
        [0.0, 0.0, 1.0],
    ]
    transform_se3 = [
        [float(rotation[0, 0]), float(rotation[0, 1]), 0.0, float(translation[0])],
        [float(rotation[1, 0]), float(rotation[1, 1]), 0.0, float(translation[1])],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return {
        "valid": True,
        "physically_validated": True,
        "reason": "motion_baseline_and_robust_residual_gates_passed",
        "method": "robust_paired_robot_trajectory_se2",
        "source_frame": "lidar_map",
        "target_frame": "dream_semantic_map",
        "transform_contract": "p_semantic = semantic_from_lidar @ p_lidar",
        "semantic_from_lidar": transform_se3,
        "semantic_from_lidar_se2": transform_se2,
        "yaw_rad": theta,
        "translation_xy_m": [float(translation[0]), float(translation[1])],
        "sample_count": len(pairs),
        "latest_pair_status": latest_pair_status,
        **details,
    }


class TrajectoryAlignmentEstimator:
    """Accumulate synchronized pose pairs and materialize validation metadata."""

    def __init__(
        self,
        config: AlignmentConfig | None = None,
        samples: Iterable[PosePair] = (),
    ) -> None:
        self.config = config or AlignmentConfig()
        self.samples = list(samples)[-int(self.config.max_samples) :]
        self.latest_pair_status = "not_observed"

    @classmethod
    def load(cls, path: Path, config: AlignmentConfig | None = None) -> "TrajectoryAlignmentEstimator":
        if not path.exists():
            return cls(config=config)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_samples = payload.get("samples") if isinstance(payload, dict) else []
            samples = [
                PosePair(
                    semantic_xyt=list(item["semantic_xyt"]),
                    lidar_xyt=list(item["lidar_xyt"]),
                    semantic_stamp=float(item["semantic_stamp"]),
                    lidar_stamp=float(item["lidar_stamp"]),
                    time_skew_sec=float(item["time_skew_sec"]),
                )
                for item in raw_samples
                if isinstance(item, dict)
                and _finite_pose(item.get("semantic_xyt")) is not None
                and _finite_pose(item.get("lidar_xyt")) is not None
            ]
            estimator = cls(config=config, samples=samples)
            estimator.latest_pair_status = str(payload.get("latest_pair_status") or "state_loaded")
            return estimator
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return cls(config=config)

    def save(self, path: Path) -> None:
        atomic_json(
            path,
            {
                "schema_version": 1,
                "config": asdict(self.config),
                "latest_pair_status": self.latest_pair_status,
                "samples": [asdict(sample) for sample in self.samples],
                "alignment": self.report(),
            },
        )

    def add_pair(
        self,
        semantic_xyt: list[float],
        lidar_xyt: list[float],
        semantic_stamp: float,
        lidar_stamp: float,
    ) -> bool:
        semantic_pose = _finite_pose(semantic_xyt)
        lidar_pose = _finite_pose(lidar_xyt)
        if semantic_pose is None or lidar_pose is None:
            self.latest_pair_status = "pose_invalid"
            return False
        skew = abs(float(semantic_stamp) - float(lidar_stamp))
        if not math.isfinite(skew) or skew > float(self.config.max_pair_time_skew_sec):
            self.latest_pair_status = "pose_pair_time_skew_above_gate"
            return False
        if self.samples:
            previous = self.samples[-1]
            # Do not pair one stale DREAM pose with multiple newer Faster-LIO
            # poses (or vice versa).  Such reuse looks like motion in only one
            # frame and can manufacture a false transform.
            if (
                abs(float(semantic_stamp) - previous.semantic_stamp) < 1e-4
                or abs(float(lidar_stamp) - previous.lidar_stamp) < 1e-4
            ):
                self.latest_pair_status = "duplicate_pose_timestamp"
                return False
            semantic_motion = math.hypot(
                semantic_pose[0] - previous.semantic_xyt[0],
                semantic_pose[1] - previous.semantic_xyt[1],
            )
            lidar_motion = math.hypot(
                lidar_pose[0] - previous.lidar_xyt[0],
                lidar_pose[1] - previous.lidar_xyt[1],
            )
            semantic_turn = abs(float(wrap_angle(semantic_pose[2] - previous.semantic_xyt[2])))
            lidar_turn = abs(float(wrap_angle(lidar_pose[2] - previous.lidar_xyt[2])))
            translation_gate = float(self.config.min_sample_translation_m)
            yaw_gate = math.radians(float(self.config.min_sample_yaw_deg))
            if (
                max(semantic_motion, lidar_motion) < translation_gate
                and max(semantic_turn, lidar_turn) < yaw_gate
            ):
                self.latest_pair_status = "duplicate_or_stationary_pose"
                return False
        self.samples.append(
            PosePair(
                semantic_xyt=semantic_pose,
                lidar_xyt=lidar_pose,
                semantic_stamp=float(semantic_stamp),
                lidar_stamp=float(lidar_stamp),
                time_skew_sec=skew,
            )
        )
        self.samples = self.samples[-int(self.config.max_samples) :]
        self.latest_pair_status = "synchronized_pose_pair_added"
        return True

    def add_metadata_pair(
        self,
        semantic_metadata: dict[str, Any],
        lidar_metadata: dict[str, Any],
        *,
        semantic_fallback_stamp: float,
        lidar_fallback_stamp: float,
    ) -> bool:
        if semantic_metadata.get("pose_valid") is False:
            self.latest_pair_status = "semantic_pose_marked_invalid"
            return False
        if lidar_metadata.get("pose_valid") is False:
            self.latest_pair_status = "lidar_pose_marked_invalid"
            return False
        semantic_pose = _finite_pose(semantic_metadata.get("robot_xyt"))
        lidar_pose = _finite_pose(lidar_metadata.get("robot_xyt"))
        if semantic_pose is None:
            self.latest_pair_status = "semantic_pose_unavailable"
            return False
        if lidar_pose is None:
            self.latest_pair_status = "lidar_pose_unavailable"
            return False
        semantic_stamp = metadata_pose_timestamp(semantic_metadata, semantic_fallback_stamp)
        lidar_stamp = metadata_pose_timestamp(lidar_metadata, lidar_fallback_stamp)
        return self.add_pair(semantic_pose, lidar_pose, semantic_stamp, lidar_stamp)

    def report(self) -> dict[str, Any]:
        return fit_semantic_from_lidar(
            self.samples,
            self.config,
            latest_pair_status=self.latest_pair_status,
        )
