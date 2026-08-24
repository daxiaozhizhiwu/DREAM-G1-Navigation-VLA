#!/usr/bin/env python3
"""Estimate the observable part of a G1 RGB-D camera extrinsic from floor depth.

This tool is intentionally offline and fail-closed.  One or more mapping
output directories from the *same rigid camera installation* may be supplied.
Given full saved ``T_map_base`` poses, it estimates only:

* camera roll/pitch relative to the base gravity axis; and
* the base-to-camera translation along the base z axis.

Camera yaw and the base-frame x/y translation are not observable from one
unmarked floor plane.  They are copied from the nominal robot configuration,
identified as unobservable in every output, and never claimed as estimates.
The fitted plane distance is the camera height above map ground; it is not
mistaken for ``T_base_camera.z``.  In particular, the latter is solved after
subtracting the saved robot-center height and accounting for the complete
``T_map_base`` rotation.

Frames are namespaced by run because separately started mappings may reuse
both frame names and map origins.  Pose diversity is consequently assessed
within each run, never by comparing coordinates across unrelated map frames.
Training/validation splitting is stratified by run and the audit includes
held-out metrics for every input run.

The command writes an audit JSON and a candidate YAML.  It never edits the
input robot configuration or any live mapping state.  A held-out subset of
frames from every supplied run must satisfy the configured checks before the
candidate is labelled ``offline_validated_candidate_not_applied``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GroundFitSettings:
    depth_unit_m: float = 0.001
    min_depth_m: float = 0.30
    max_depth_m: float = 4.00
    roi_top_ratio: float = 0.35
    roi_bottom_ratio: float = 1.00
    pixel_stride: int = 4
    max_ransac_points: int = 6000
    ransac_threshold_m: float = 0.025
    ransac_iterations: int = 400
    minimum_candidate_points: int = 500
    minimum_inlier_ratio: float = 0.15
    minimum_height_m: float = 0.45
    maximum_height_m: float = 1.80
    maximum_normal_prior_deviation_deg: float = 70.0
    maximum_frame_rms_m: float = 0.025


@dataclass(frozen=True)
class FrameInput:
    frame_id: str
    source_kind: str
    depth_path: Path
    intrinsics_path: Path
    run_namespace: str = ""
    source_output_dir: Path | None = None
    rgb_path: Path | None = None
    base_pose_path: Path | None = None
    camera_pose_path: Path | None = None
    metadata_path: Path | None = None


@dataclass
class PlaneEstimate:
    frame: FrameInput
    normal_camera: np.ndarray
    height_m: float
    inlier_ratio: float
    inlier_count: int
    candidate_point_count: int
    rms_m: float
    normal_prior_deviation_deg: float
    inlier_points_camera: np.ndarray


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(array))
    if not math.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return array / norm


def angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    return float(
        math.degrees(
            math.acos(
                float(
                    np.clip(
                        np.dot(normalize(first), normalize(second)),
                        -1.0,
                        1.0,
                    )
                )
            )
        )
    )


def rotation_from_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the minimum-angle rotation taking ``source`` to ``target``."""

    source_unit = normalize(source)
    target_unit = normalize(target)
    dot = float(np.clip(np.dot(source_unit, target_unit), -1.0, 1.0))
    if dot >= 1.0 - 1.0e-12:
        return np.eye(3, dtype=np.float64)
    if dot <= -1.0 + 1.0e-12:
        axis = np.cross(source_unit, np.asarray([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) <= 1.0e-9:
            axis = np.cross(
                source_unit,
                np.asarray([0.0, 1.0, 0.0]),
            )
        axis = normalize(axis)
        angle = math.pi
    else:
        axis = normalize(np.cross(source_unit, target_unit))
        angle = math.acos(dot)
    skew = np.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * (skew @ skew)
    )


def matrix_to_rpy_degrees(rotation: np.ndarray) -> list[float]:
    """Convert a proper rotation matrix to fixed-axis XYZ roll/pitch/yaw."""

    matrix = np.asarray(rotation, dtype=np.float64).reshape((3, 3))
    pitch = math.asin(float(np.clip(-matrix[2, 0], -1.0, 1.0)))
    cosine_pitch = math.cos(pitch)
    if abs(cosine_pitch) > 1.0e-8:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        roll = math.atan2(-matrix[1, 2], matrix[1, 1])
        yaw = 0.0
    return [
        float(math.degrees(roll)),
        float(math.degrees(pitch)),
        float(math.degrees(yaw)),
    ]


def load_nominal_extrinsic(config_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw = (
        (payload.get("extrinsics") or {})
        .get("base_to_camera", {})
        .get("matrix")
    )
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(
            "robot config must contain a finite 4x4 "
            "extrinsics.base_to_camera.matrix"
        )
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-4):
        raise ValueError("nominal base_to_camera rotation is not orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1.0e-4):
        raise ValueError("nominal base_to_camera rotation determinant is not +1")
    return payload, matrix


def run_namespace_for_output(output_dir: Path) -> str:
    """Return a stable, human-readable namespace for one mapping output."""

    resolved = output_dir.expanduser().resolve()
    basename = resolved.name or "mapping_run"
    safe_basename = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in basename
    )
    path_hash = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{safe_basename}__{path_hash}"


def collect_mapping_frames(
    output_dir: Path,
    *,
    run_namespace: str | None = None,
) -> list[FrameInput]:
    output_dir = output_dir.expanduser().resolve()
    namespace = run_namespace or run_namespace_for_output(output_dir)
    depth_dir = output_dir / "depth"
    intrinsics_dir = output_dir / "intrinsics"
    frames: list[FrameInput] = []
    for depth_path in sorted(depth_dir.glob("*.png")):
        stem = depth_path.stem
        intrinsics_path = intrinsics_dir / f"{stem}.npy"
        if not intrinsics_path.is_file():
            continue
        frames.append(
            FrameInput(
                frame_id=f"{namespace}:{stem}",
                source_kind="mapping_keyframe",
                depth_path=depth_path,
                intrinsics_path=intrinsics_path,
                run_namespace=namespace,
                source_output_dir=output_dir,
                rgb_path=(
                    output_dir / "rgb" / f"{stem}.png"
                    if (output_dir / "rgb" / f"{stem}.png").is_file()
                    else None
                ),
                base_pose_path=(
                    output_dir / "base_pose" / f"{stem}.npy"
                    if (output_dir / "base_pose" / f"{stem}.npy").is_file()
                    else None
                ),
                camera_pose_path=(
                    output_dir / "camera_pose" / f"{stem}.npy"
                    if (output_dir / "camera_pose" / f"{stem}.npy").is_file()
                    else None
                ),
            )
        )
    return frames


def collect_relay_frames(
    relay_recent_dir: Path,
    *,
    run_namespace: str | None = None,
    source_output_dir: Path | None = None,
) -> list[FrameInput]:
    relay_recent_dir = relay_recent_dir.expanduser().resolve()
    owning_output = (
        source_output_dir.expanduser().resolve()
        if source_output_dir is not None
        else relay_recent_dir.parent
    )
    namespace = run_namespace or run_namespace_for_output(owning_output)
    frames: list[FrameInput] = []
    for frame_dir in sorted(relay_recent_dir.glob("frame_*")):
        depth_path = frame_dir / "depth.png"
        intrinsics_path = frame_dir / "intrinsics.npy"
        if not (depth_path.is_file() and intrinsics_path.is_file()):
            continue
        frames.append(
            FrameInput(
                frame_id=f"{namespace}:{frame_dir.name}",
                source_kind="relay_recent",
                depth_path=depth_path,
                intrinsics_path=intrinsics_path,
                run_namespace=namespace,
                source_output_dir=owning_output,
                rgb_path=(
                    frame_dir / "rgb.png"
                    if (frame_dir / "rgb.png").is_file()
                    else None
                ),
                metadata_path=(
                    frame_dir / "meta.json"
                    if (frame_dir / "meta.json").is_file()
                    else None
                ),
            )
        )
    return frames


def evenly_limit_frames(
    frames: list[FrameInput],
    maximum: int,
) -> list[FrameInput]:
    if maximum <= 0 or len(frames) <= maximum:
        return frames
    indices = np.linspace(0, len(frames) - 1, maximum)
    selected_indices = sorted({int(round(value)) for value in indices})
    return [frames[index] for index in selected_indices]


def group_frames_by_run(
    frames: list[FrameInput],
) -> dict[str, list[FrameInput]]:
    """Group frames without ever treating coordinates from two runs as shared."""

    grouped: dict[str, list[FrameInput]] = {}
    for frame in frames:
        namespace = frame.run_namespace or "unnamespaced"
        grouped.setdefault(namespace, []).append(frame)
    return grouped


def evenly_limit_frames_per_run(
    frames: list[FrameInput],
    maximum_per_run: int,
) -> list[FrameInput]:
    selected: list[FrameInput] = []
    for run_frames in group_frames_by_run(frames).values():
        selected.extend(evenly_limit_frames(run_frames, maximum_per_run))
    return selected


def stratified_train_validation_split(
    frames: list[FrameInput],
    *,
    validation_every: int,
) -> tuple[list[FrameInput], list[FrameInput]]:
    """Split each run independently so every sufficiently large run is held out."""

    cadence = max(2, int(validation_every))
    training: list[FrameInput] = []
    validation: list[FrameInput] = []
    for run_frames in group_frames_by_run(frames).values():
        run_training = [
            frame
            for index, frame in enumerate(run_frames)
            if (index + 1) % cadence != 0
        ]
        run_validation = [
            frame
            for index, frame in enumerate(run_frames)
            if (index + 1) % cadence == 0
        ]
        # A two-frame source still receives a genuinely held-out view.
        if len(run_frames) >= 2 and not run_validation:
            run_validation = [run_training.pop()]
        training.extend(run_training)
        validation.extend(run_validation)
    return training, validation


def frame_base_pose_matrix(frame: FrameInput) -> np.ndarray | None:
    if frame.base_pose_path is not None and frame.base_pose_path.is_file():
        try:
            pose = np.load(frame.base_pose_path).astype(np.float64)
        except Exception:
            pose = np.empty((0, 0))
        if pose.shape == (4, 4) and np.all(np.isfinite(pose)):
            return pose
    if frame.metadata_path is not None and frame.metadata_path.is_file():
        try:
            metadata = json.loads(
                frame.metadata_path.read_text(encoding="utf-8")
            )
            pose = np.asarray(
                metadata.get("base_pose_matrix") or [],
                dtype=np.float64,
            )
        except Exception:
            pose = np.empty((0, 0), dtype=np.float64)
        if pose.shape == (4, 4) and np.all(np.isfinite(pose)):
            return pose
    return None


def frame_base_xyt(frame: FrameInput) -> list[float] | None:
    matrix = frame_base_pose_matrix(frame)
    if matrix is not None:
        return [
            float(matrix[0, 3]),
            float(matrix[1, 3]),
            float(math.atan2(matrix[1, 0], matrix[0, 0])),
        ]
    # A relay x/y/yaw pose is sufficient only for the independent-view audit.
    # It is deliberately not promoted to a 4x4 pose for height calibration,
    # because base z and roll/pitch would be fabricated.
    if frame.metadata_path is not None and frame.metadata_path.is_file():
        try:
            metadata = json.loads(
                frame.metadata_path.read_text(encoding="utf-8")
            )
            pose = np.asarray(
                metadata.get("base_pose_xyt") or [],
                dtype=np.float64,
            ).reshape(-1)
        except Exception:
            pose = np.empty((0,), dtype=np.float64)
        if pose.size >= 3 and np.all(np.isfinite(pose[:3])):
            return [float(value) for value in pose[:3]]
    return None


def wrapped_yaw_difference(first: float, second: float) -> float:
    return abs(
        math.atan2(
            math.sin(float(first) - float(second)),
            math.cos(float(first) - float(second)),
        )
    )


def assess_pose_diversity(
    frames: list[FrameInput],
    *,
    minimum_translation_span_m: float,
    minimum_yaw_span_deg: float,
    cluster_translation_m: float,
    cluster_yaw_deg: float,
    minimum_clusters: int,
) -> dict[str, Any]:
    poses = [
        (frame.frame_id, pose)
        for frame in frames
        if (pose := frame_base_xyt(frame)) is not None
    ]
    maximum_translation = 0.0
    maximum_yaw = 0.0
    for _, first in poses:
        for _, second in poses:
            maximum_translation = max(
                maximum_translation,
                math.hypot(first[0] - second[0], first[1] - second[1]),
            )
            maximum_yaw = max(
                maximum_yaw,
                wrapped_yaw_difference(first[2], second[2]),
            )
    representatives: list[list[float]] = []
    assignments: list[dict[str, Any]] = []
    yaw_threshold_rad = math.radians(float(cluster_yaw_deg))
    for frame_id, pose in poses:
        cluster_index = next(
            (
                index
                for index, representative in enumerate(representatives)
                if math.hypot(
                    pose[0] - representative[0],
                    pose[1] - representative[1],
                )
                < float(cluster_translation_m)
                and wrapped_yaw_difference(pose[2], representative[2])
                < yaw_threshold_rad
            ),
            None,
        )
        if cluster_index is None:
            representatives.append(pose)
            cluster_index = len(representatives) - 1
        assignments.append(
            {"frame_id": frame_id, "pose_cluster": cluster_index}
        )
    translation_passed = bool(
        maximum_translation >= float(minimum_translation_span_m)
    )
    yaw_passed = bool(
        math.degrees(maximum_yaw) >= float(minimum_yaw_span_deg)
    )
    clusters_passed = len(representatives) >= int(minimum_clusters)
    passed = bool(
        len(poses) == len(frames)
        and clusters_passed
        and (translation_passed or yaw_passed)
    )
    failures: list[str] = []
    if len(poses) != len(frames):
        failures.append("base_pose_missing_for_some_frames")
    if not clusters_passed:
        failures.append("too_few_independent_pose_clusters")
    if not (translation_passed or yaw_passed):
        failures.append("insufficient_translation_and_yaw_span")
    return {
        "passed": passed,
        "pose_count": len(poses),
        "frame_count": len(frames),
        "translation_span_m": maximum_translation,
        "minimum_translation_span_m": float(minimum_translation_span_m),
        "yaw_span_deg": math.degrees(maximum_yaw),
        "minimum_yaw_span_deg": float(minimum_yaw_span_deg),
        "pose_cluster_count": len(representatives),
        "minimum_pose_clusters": int(minimum_clusters),
        "cluster_translation_m": float(cluster_translation_m),
        "cluster_yaw_deg": float(cluster_yaw_deg),
        "failures": failures,
        "assignments": assignments,
    }


def assess_pose_diversity_by_run(
    frames: list[FrameInput],
    *,
    minimum_translation_span_m: float,
    minimum_yaw_span_deg: float,
    cluster_translation_m: float,
    cluster_yaw_deg: float,
    minimum_clusters: int,
) -> dict[str, Any]:
    """Assess diversity per map origin and conservatively require one good run."""

    per_run: dict[str, dict[str, Any]] = {}
    for namespace, run_frames in group_frames_by_run(frames).items():
        per_run[namespace] = assess_pose_diversity(
            run_frames,
            minimum_translation_span_m=minimum_translation_span_m,
            minimum_yaw_span_deg=minimum_yaw_span_deg,
            cluster_translation_m=cluster_translation_m,
            cluster_yaw_deg=cluster_yaw_deg,
            minimum_clusters=minimum_clusters,
        )
    qualifying_runs = [
        namespace
        for namespace, result in per_run.items()
        if bool(result["passed"])
    ]
    return {
        "passed": bool(qualifying_runs),
        "policy": (
            "coordinates are never compared across mapping runs; at least "
            "one run must independently pass all pose-diversity gates"
        ),
        "run_count": len(per_run),
        "qualifying_runs": qualifying_runs,
        "pose_cluster_count_sum_for_reporting_only": sum(
            int(result["pose_cluster_count"]) for result in per_run.values()
        ),
        "per_run": per_run,
        "failures": (
            [] if qualifying_runs else ["no_run_independently_passed_pose_diversity"]
        ),
    }


def load_depth_and_intrinsics(
    frame: FrameInput,
    depth_unit_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    depth_raw = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None or depth_raw.ndim != 2:
        raise ValueError(f"cannot read single-channel depth: {frame.depth_path}")
    intrinsics = np.load(frame.intrinsics_path).astype(np.float64)
    if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError(f"invalid 3x3 intrinsics: {frame.intrinsics_path}")
    if intrinsics[0, 0] <= 0.0 or intrinsics[1, 1] <= 0.0:
        raise ValueError(f"non-positive focal length: {frame.intrinsics_path}")
    depth = depth_raw.astype(np.float64) * float(depth_unit_m)
    return depth, intrinsics


def backproject_floor_roi(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    settings: GroundFitSettings,
) -> np.ndarray:
    height, width = depth_m.shape
    stride = max(1, int(settings.pixel_stride))
    rows, columns = np.mgrid[0:height:stride, 0:width:stride]
    sampled_depth = depth_m[::stride, ::stride]
    valid = (
        np.isfinite(sampled_depth)
        & (sampled_depth >= float(settings.min_depth_m))
        & (sampled_depth <= float(settings.max_depth_m))
        & (rows >= float(settings.roi_top_ratio) * float(height))
        & (rows < float(settings.roi_bottom_ratio) * float(height))
    )
    z = sampled_depth[valid]
    u = columns[valid].astype(np.float64)
    v = rows[valid].astype(np.float64)
    x = (u - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v - intrinsics[1, 2]) * z / intrinsics[1, 1]
    return np.column_stack((x, y, z)).astype(np.float64)


def fit_plane_from_three(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    first, second, third = np.asarray(points, dtype=np.float64)
    normal = np.cross(second - first, third - first)
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-10:
        return None
    normal /= norm
    offset = -float(np.dot(normal, first))
    if offset < 0.0:
        normal = -normal
        offset = -offset
    return normal, offset


def refine_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    normal = normalize(right_vectors[-1])
    offset = -float(np.dot(normal, centroid))
    if offset < 0.0:
        normal = -normal
        offset = -offset
    return normal, offset


def fit_ground_plane(
    frame: FrameInput,
    *,
    nominal_up_camera: np.ndarray,
    settings: GroundFitSettings,
    random_seed: int,
) -> PlaneEstimate:
    depth_m, intrinsics = load_depth_and_intrinsics(
        frame,
        settings.depth_unit_m,
    )
    points = backproject_floor_roi(depth_m, intrinsics, settings)
    if points.shape[0] < int(settings.minimum_candidate_points):
        raise ValueError(
            f"insufficient ROI depth points: {points.shape[0]} < "
            f"{settings.minimum_candidate_points}"
        )
    rng = np.random.default_rng(int(random_seed))
    if points.shape[0] > int(settings.max_ransac_points) > 0:
        keep = rng.choice(
            points.shape[0],
            size=int(settings.max_ransac_points),
            replace=False,
        )
        points = points[keep]

    best_inliers = np.zeros(points.shape[0], dtype=bool)
    for _ in range(max(1, int(settings.ransac_iterations))):
        sample = points[rng.choice(points.shape[0], size=3, replace=False)]
        plane = fit_plane_from_three(sample)
        if plane is None:
            continue
        normal, height_m = plane
        if not (
            float(settings.minimum_height_m)
            <= height_m
            <= float(settings.maximum_height_m)
        ):
            continue
        if (
            angle_degrees(normal, nominal_up_camera)
            > float(settings.maximum_normal_prior_deviation_deg)
        ):
            continue
        distances = np.abs(points @ normal + height_m)
        inliers = distances <= float(settings.ransac_threshold_m)
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers

    if int(best_inliers.sum()) < 3:
        raise ValueError("RANSAC found no orientation/height-compatible plane")
    normal, height_m = refine_plane(points[best_inliers])
    distances = np.abs(points @ normal + height_m)
    inliers = distances <= float(settings.ransac_threshold_m)
    inlier_count = int(inliers.sum())
    inlier_ratio = float(inlier_count / max(1, points.shape[0]))
    rms_m = float(np.sqrt(np.mean(np.square(distances[inliers]))))
    prior_deviation = angle_degrees(normal, nominal_up_camera)
    failures: list[str] = []
    if not (
        float(settings.minimum_height_m)
        <= height_m
        <= float(settings.maximum_height_m)
    ):
        failures.append("refined_height_out_of_range")
    if prior_deviation > float(settings.maximum_normal_prior_deviation_deg):
        failures.append("refined_normal_outside_nominal_gravity_prior")
    if inlier_ratio < float(settings.minimum_inlier_ratio):
        failures.append("low_inlier_ratio")
    if rms_m > float(settings.maximum_frame_rms_m):
        failures.append("high_plane_residual")
    if inlier_count < int(settings.minimum_candidate_points):
        failures.append("too_few_inliers")
    if failures:
        raise ValueError(",".join(failures))
    return PlaneEstimate(
        frame=frame,
        normal_camera=normal,
        height_m=float(height_m),
        inlier_ratio=inlier_ratio,
        inlier_count=inlier_count,
        candidate_point_count=int(points.shape[0]),
        rms_m=rms_m,
        normal_prior_deviation_deg=prior_deviation,
        inlier_points_camera=points[inliers],
    )


def robust_aggregate_training_planes(
    estimates: list[PlaneEstimate],
    *,
    minimum_frames: int,
    maximum_normal_deviation_deg: float,
    maximum_height_deviation_m: float,
) -> tuple[np.ndarray, float, list[PlaneEstimate], dict[str, Any]]:
    if len(estimates) < int(minimum_frames):
        raise ValueError(
            f"accepted training frames={len(estimates)}, required={minimum_frames}"
        )
    normals = np.stack([estimate.normal_camera for estimate in estimates])
    pairwise = np.zeros((len(estimates), len(estimates)), dtype=np.float64)
    for row in range(len(estimates)):
        for column in range(len(estimates)):
            pairwise[row, column] = angle_degrees(
                normals[row],
                normals[column],
            )
    medoid_index = int(np.argmin(np.median(pairwise, axis=1)))
    medoid_normal = normals[medoid_index]
    median_height = float(
        np.median([estimate.height_m for estimate in estimates])
    )
    kept = [
        estimate
        for estimate in estimates
        if angle_degrees(estimate.normal_camera, medoid_normal)
        <= float(maximum_normal_deviation_deg)
        and abs(estimate.height_m - median_height)
        <= float(maximum_height_deviation_m)
    ]
    if len(kept) < int(minimum_frames):
        raise ValueError(
            f"robust training frames={len(kept)}, required={minimum_frames}"
        )
    aggregate_normal = normalize(
        np.mean(
            np.stack([estimate.normal_camera for estimate in kept]),
            axis=0,
        )
    )
    aggregate_height = float(np.median([estimate.height_m for estimate in kept]))
    normal_deviations = [
        angle_degrees(estimate.normal_camera, aggregate_normal)
        for estimate in kept
    ]
    height_deviations = [
        abs(estimate.height_m - aggregate_height) for estimate in kept
    ]
    metrics = {
        "input_frame_count": len(estimates),
        "robust_frame_count": len(kept),
        "normal_deviation_deg_median": float(
            np.median(normal_deviations)
        ),
        "normal_deviation_deg_p95": float(
            np.percentile(normal_deviations, 95)
        ),
        "height_deviation_m_median": float(
            np.median(height_deviations)
        ),
        "height_deviation_m_p95": float(
            np.percentile(height_deviations, 95)
        ),
        "plane_rms_m_median": float(
            np.median([estimate.rms_m for estimate in kept])
        ),
        "inlier_ratio_median": float(
            np.median([estimate.inlier_ratio for estimate in kept])
        ),
    }
    return aggregate_normal, aggregate_height, kept, metrics


def robust_aggregate_training_planes_by_run(
    estimates: list[PlaneEstimate],
    *,
    minimum_total_frames: int,
    minimum_frames_per_run: int,
    maximum_normal_deviation_deg: float,
    maximum_height_deviation_m: float,
) -> tuple[np.ndarray, float, list[PlaneEstimate], dict[str, Any]]:
    """Aggregate within each run first, then give every run equal weight."""

    grouped: dict[str, list[PlaneEstimate]] = {}
    for estimate in estimates:
        namespace = estimate.frame.run_namespace or "unnamespaced"
        grouped.setdefault(namespace, []).append(estimate)
    if not grouped:
        raise ValueError("no accepted training planes")

    per_run: dict[str, dict[str, Any]] = {}
    run_normals: list[np.ndarray] = []
    run_heights: list[float] = []
    robust_estimates: list[PlaneEstimate] = []
    single_run = len(grouped) == 1
    for namespace, run_estimates in grouped.items():
        required = (
            int(minimum_total_frames)
            if single_run
            else int(minimum_frames_per_run)
        )
        run_normal, run_height, run_robust, run_metrics = (
            robust_aggregate_training_planes(
                run_estimates,
                minimum_frames=required,
                maximum_normal_deviation_deg=maximum_normal_deviation_deg,
                maximum_height_deviation_m=maximum_height_deviation_m,
            )
        )
        run_normals.append(run_normal)
        run_heights.append(run_height)
        robust_estimates.extend(run_robust)
        per_run[namespace] = {
            **run_metrics,
            "aggregate_ground_normal_camera": run_normal.astype(float).tolist(),
            "aggregate_observed_camera_height_above_map_ground_m": run_height,
            "robust_frame_ids": [
                estimate.frame.frame_id for estimate in run_robust
            ],
        }
    if len(robust_estimates) < int(minimum_total_frames):
        raise ValueError(
            f"run-balanced robust training frames={len(robust_estimates)}, "
            f"required={minimum_total_frames}"
        )

    aggregate_normal = normalize(np.mean(np.stack(run_normals), axis=0))
    aggregate_height = float(np.median(run_heights))
    normal_deviations = [
        angle_degrees(normal, aggregate_normal) for normal in run_normals
    ]
    height_deviations = [
        abs(height - aggregate_height) for height in run_heights
    ]
    pairwise_normal = [
        angle_degrees(first, second)
        for first_index, first in enumerate(run_normals)
        for second in run_normals[first_index + 1 :]
    ]
    pairwise_height = [
        abs(first - second)
        for first_index, first in enumerate(run_heights)
        for second in run_heights[first_index + 1 :]
    ]
    maximum_run_normal_deviation = max(normal_deviations, default=0.0)
    maximum_run_height_deviation = max(height_deviations, default=0.0)
    if maximum_run_normal_deviation > float(maximum_normal_deviation_deg):
        raise ValueError("run_aggregate_normal_disagreement_exceeds_limit")
    if maximum_run_height_deviation > float(maximum_height_deviation_m):
        raise ValueError("run_aggregate_height_disagreement_exceeds_limit")

    metrics = {
        "input_frame_count": len(estimates),
        "robust_frame_count": len(robust_estimates),
        "aggregation_policy": (
            "robust aggregate within each run, then equal-weight run aggregates"
        ),
        "run_count": len(grouped),
        "minimum_frames_per_run": (
            int(minimum_total_frames)
            if single_run
            else int(minimum_frames_per_run)
        ),
        "per_run": per_run,
        "cross_run_uncertainty": {
            "normal_deviation_from_equal_weight_mean_deg": normal_deviations,
            "normal_deviation_from_mean_deg_max": (
                maximum_run_normal_deviation
            ),
            "normal_pairwise_difference_deg_max": max(
                pairwise_normal,
                default=0.0,
            ),
            "height_deviation_from_equal_weight_median_m": height_deviations,
            "height_deviation_from_median_m_max": (
                maximum_run_height_deviation
            ),
            "height_pairwise_difference_m_max": max(
                pairwise_height,
                default=0.0,
            ),
        },
        "plane_rms_median_across_robust_frames": float(
            np.median([estimate.rms_m for estimate in robust_estimates])
        ),
        "inlier_ratio_median_across_robust_frames": float(
            np.median([estimate.inlier_ratio for estimate in robust_estimates])
        ),
    }
    return aggregate_normal, aggregate_height, robust_estimates, metrics


def solve_base_camera_z_from_planes(
    estimates: list[PlaneEstimate],
    nominal_matrix: np.ndarray,
    *,
    minimum_frames: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Solve t_bc,z from d_i=e_z^T(R_i t_bc+t_i), keeping x/y nominal."""

    rows: list[dict[str, Any]] = []
    z_values: list[float] = []
    x_value = float(nominal_matrix[0, 3])
    y_value = float(nominal_matrix[1, 3])
    for estimate in estimates:
        base_pose = frame_base_pose_matrix(estimate.frame)
        if base_pose is None:
            rows.append(
                {
                    "frame_id": estimate.frame.frame_id,
                    "usable": False,
                    "reason": "full_map_to_base_pose_unavailable",
                }
            )
            continue
        rotation = base_pose[:3, :3]
        translation = base_pose[:3, 3]
        denominator = float(rotation[2, 2])
        if abs(denominator) <= 0.25:
            rows.append(
                {
                    "frame_id": estimate.frame.frame_id,
                    "usable": False,
                    "reason": "base_z_axis_nearly_horizontal",
                }
            )
            continue
        base_camera_z = (
            float(estimate.height_m)
            - float(translation[2])
            - float(rotation[2, 0]) * x_value
            - float(rotation[2, 1]) * y_value
        ) / denominator
        if not math.isfinite(base_camera_z):
            rows.append(
                {
                    "frame_id": estimate.frame.frame_id,
                    "usable": False,
                    "reason": "non_finite_base_camera_z",
                }
            )
            continue
        z_values.append(base_camera_z)
        rows.append(
            {
                "frame_id": estimate.frame.frame_id,
                "usable": True,
                "observed_camera_height_above_map_ground_m": (
                    estimate.height_m
                ),
                "map_to_base_translation_z_m": float(translation[2]),
                "solved_base_to_camera_z_m": base_camera_z,
            }
        )
    if len(z_values) < int(minimum_frames):
        raise ValueError(
            f"full-pose height equations={len(z_values)}, "
            f"required={minimum_frames}; relay x/y/yaw is insufficient"
        )
    median = float(np.median(z_values))
    for row in rows:
        if row.get("usable"):
            row["deviation_from_median_m"] = abs(
                float(row["solved_base_to_camera_z_m"]) - median
            )
    return median, rows


def solve_base_camera_z_from_planes_by_run(
    estimates: list[PlaneEstimate],
    nominal_matrix: np.ndarray,
    *,
    minimum_total_frames: int,
    minimum_frames_per_run: int,
) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    """Solve z within each run and combine run medians with equal weight."""

    grouped: dict[str, list[PlaneEstimate]] = {}
    for estimate in estimates:
        namespace = estimate.frame.run_namespace or "unnamespaced"
        grouped.setdefault(namespace, []).append(estimate)
    single_run = len(grouped) == 1
    rows: list[dict[str, Any]] = []
    per_run: dict[str, dict[str, Any]] = {}
    run_values: list[float] = []
    for namespace, run_estimates in grouped.items():
        required = (
            int(minimum_total_frames)
            if single_run
            else int(minimum_frames_per_run)
        )
        run_z, run_rows = solve_base_camera_z_from_planes(
            run_estimates,
            nominal_matrix,
            minimum_frames=required,
        )
        for row in run_rows:
            row["run_namespace"] = namespace
        rows.extend(run_rows)
        run_values.append(run_z)
        per_run[namespace] = {
            "solved_base_to_camera_translation_z_m": run_z,
            "usable_equation_count": sum(
                bool(row.get("usable")) for row in run_rows
            ),
        }
    if sum(bool(row.get("usable")) for row in rows) < int(
        minimum_total_frames
    ):
        raise ValueError("too_few_total_full-pose_height_equations")
    combined = float(np.median(run_values))
    deviations = [abs(value - combined) for value in run_values]
    pairwise = [
        abs(first - second)
        for first_index, first in enumerate(run_values)
        for second in run_values[first_index + 1 :]
    ]
    summary = {
        "aggregation_policy": "median within run, then equal-weight run median",
        "per_run": per_run,
        "combined_base_to_camera_translation_z_m": combined,
        "deviation_from_combined_m": deviations,
        "deviation_from_combined_m_max": max(deviations, default=0.0),
        "pairwise_difference_m_max": max(pairwise, default=0.0),
    }
    return combined, rows, summary


def aggregate_base_up_direction(
    estimates: list[PlaneEstimate],
    *,
    minimum_frames: int,
) -> np.ndarray:
    directions: list[np.ndarray] = []
    for estimate in estimates:
        base_pose = frame_base_pose_matrix(estimate.frame)
        if base_pose is None:
            continue
        directions.append(
            base_pose[:3, :3].T @ np.asarray([0.0, 0.0, 1.0])
        )
    if len(directions) < int(minimum_frames):
        raise ValueError(
            f"full-pose gravity directions={len(directions)}, "
            f"required={minimum_frames}"
        )
    return normalize(np.mean(np.stack(directions), axis=0))


def aggregate_base_up_direction_by_run(
    estimates: list[PlaneEstimate],
    *,
    minimum_total_frames: int,
    minimum_frames_per_run: int,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Compute gravity per run first so a long run cannot dominate."""

    grouped: dict[str, list[PlaneEstimate]] = {}
    for estimate in estimates:
        namespace = estimate.frame.run_namespace or "unnamespaced"
        grouped.setdefault(namespace, []).append(estimate)
    single_run = len(grouped) == 1
    per_run: dict[str, list[float]] = {}
    directions: list[np.ndarray] = []
    for namespace, run_estimates in grouped.items():
        required = (
            int(minimum_total_frames)
            if single_run
            else int(minimum_frames_per_run)
        )
        direction = aggregate_base_up_direction(
            run_estimates,
            minimum_frames=required,
        )
        directions.append(direction)
        per_run[namespace] = direction.astype(float).tolist()
    return normalize(np.mean(np.stack(directions), axis=0)), per_run


def candidate_extrinsic_from_ground(
    nominal_matrix: np.ndarray,
    normal_camera: np.ndarray,
    target_up_base: np.ndarray,
    base_camera_z_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align observed gravity to base up while retaining nominal yaw gauge."""

    nominal_rotation = nominal_matrix[:3, :3]
    normal_in_nominal_base = nominal_rotation @ normalize(normal_camera)
    tilt_correction = rotation_from_vectors(
        normal_in_nominal_base,
        normalize(target_up_base),
    )
    candidate = nominal_matrix.copy()
    candidate[:3, :3] = tilt_correction @ nominal_rotation
    # Floor-only calibration cannot estimate base-frame x/y.
    candidate[0, 3] = nominal_matrix[0, 3]
    candidate[1, 3] = nominal_matrix[1, 3]
    candidate[2, 3] = float(base_camera_z_m)
    return candidate, tilt_correction


def validate_candidate(
    estimates: list[PlaneEstimate],
    candidate_matrix: np.ndarray,
    *,
    minimum_frames: int,
    maximum_normal_error_deg: float,
    maximum_height_error_m: float,
    maximum_ground_rms_m: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for estimate in estimates:
        base_pose = frame_base_pose_matrix(estimate.frame)
        if base_pose is None:
            rows.append(
                {
                    "frame_id": estimate.frame.frame_id,
                    "passed": False,
                    "reason": "full_map_to_base_pose_unavailable",
                }
            )
            continue
        world_from_camera_rotation = (
            base_pose[:3, :3] @ candidate_matrix[:3, :3]
        )
        mapped_normal = (
            world_from_camera_rotation @ estimate.normal_camera
        )
        normal_error = angle_degrees(
            mapped_normal,
            np.asarray([0.0, 0.0, 1.0]),
        )
        predicted_camera_height = float(
            (
                base_pose[:3, :3] @ candidate_matrix[:3, 3]
                + base_pose[:3, 3]
            )[2]
        )
        height_error = abs(
            estimate.height_m - predicted_camera_height
        )
        points_base = (
            estimate.inlier_points_camera @ candidate_matrix[:3, :3].T
            + candidate_matrix[:3, 3]
        )
        points_map = (
            points_base @ base_pose[:3, :3].T + base_pose[:3, 3]
        )
        ground_z = points_map[:, 2]
        ground_rms = float(np.sqrt(np.mean(np.square(ground_z))))
        passed = bool(
            normal_error <= float(maximum_normal_error_deg)
            and height_error <= float(maximum_height_error_m)
            and ground_rms <= float(maximum_ground_rms_m)
        )
        rows.append(
            {
                "frame_id": estimate.frame.frame_id,
                "normal_error_deg": normal_error,
                "observed_camera_height_above_map_ground_m": (
                    estimate.height_m
                ),
                "predicted_camera_height_above_map_ground_m": (
                    predicted_camera_height
                ),
                "height_error_m": height_error,
                "ground_z_median": float(np.median(ground_z)),
                "ground_z_rms_m": ground_rms,
                "passed": passed,
            }
        )
    valid_rows = [row for row in rows if row.get("passed")]
    measured_rows = [
        row for row in rows if "normal_error_deg" in row
    ]
    enough = len(valid_rows) >= int(minimum_frames)
    if measured_rows:
        normal_p95 = float(
            np.percentile(
                [row["normal_error_deg"] for row in measured_rows],
                95,
            )
        )
        height_p95 = float(
            np.percentile(
                [row["height_error_m"] for row in measured_rows],
                95,
            )
        )
        ground_rms_median = float(
            np.median(
                [row["ground_z_rms_m"] for row in measured_rows]
            )
        )
    else:
        normal_p95 = math.inf
        height_p95 = math.inf
        ground_rms_median = math.inf
    passed = bool(
        enough
        and len(measured_rows) == len(rows)
        and normal_p95 <= float(maximum_normal_error_deg)
        and height_p95 <= float(maximum_height_error_m)
        and ground_rms_median <= float(maximum_ground_rms_m)
    )
    return {
        "passed": passed,
        "accepted_frame_count": len(estimates),
        "passed_frame_count": len(valid_rows),
        "minimum_required_frames": int(minimum_frames),
        "normal_error_deg_p95": normal_p95,
        "maximum_normal_error_deg": float(maximum_normal_error_deg),
        "height_error_m_p95": height_p95,
        "maximum_height_error_m": float(maximum_height_error_m),
        "ground_z_rms_m_median": ground_rms_median,
        "maximum_ground_rms_m": float(maximum_ground_rms_m),
        "frames": rows,
    }


def validate_candidate_by_run(
    selected_validation_frames: list[FrameInput],
    estimates_by_id: dict[str, PlaneEstimate],
    candidate_matrix: np.ndarray,
    *,
    minimum_total_frames: int,
    maximum_normal_error_deg: float,
    maximum_height_error_m: float,
    maximum_ground_rms_m: float,
) -> dict[str, Any]:
    """Validate pooled held-out data and require evidence from every input run."""

    selected_by_run = group_frames_by_run(selected_validation_frames)
    accepted_estimates = [
        estimates_by_id[frame.frame_id]
        for frame in selected_validation_frames
        if frame.frame_id in estimates_by_id
    ]
    pooled = validate_candidate(
        accepted_estimates,
        candidate_matrix,
        minimum_frames=minimum_total_frames,
        maximum_normal_error_deg=maximum_normal_error_deg,
        maximum_height_error_m=maximum_height_error_m,
        maximum_ground_rms_m=maximum_ground_rms_m,
    )
    per_run: dict[str, dict[str, Any]] = {}
    for namespace, selected_frames in selected_by_run.items():
        run_estimates = [
            estimates_by_id[frame.frame_id]
            for frame in selected_frames
            if frame.frame_id in estimates_by_id
        ]
        required = min(3, len(selected_frames))
        if required <= 0:
            run_validation: dict[str, Any] = {
                "passed": False,
                "accepted_frame_count": 0,
                "passed_frame_count": 0,
                "minimum_required_frames": 1,
                "frames": [],
            }
        else:
            run_validation = validate_candidate(
                run_estimates,
                candidate_matrix,
                minimum_frames=required,
                maximum_normal_error_deg=maximum_normal_error_deg,
                maximum_height_error_m=maximum_height_error_m,
                maximum_ground_rms_m=maximum_ground_rms_m,
            )
        run_validation["selected_frame_count"] = len(selected_frames)
        run_validation["plane_fit_rejected_frame_count"] = (
            len(selected_frames) - len(run_estimates)
        )
        per_run[namespace] = run_validation
    represented_runs = sorted(
        namespace
        for namespace, result in per_run.items()
        if int(result.get("accepted_frame_count", 0)) > 0
    )
    failed_runs = sorted(
        namespace
        for namespace, result in per_run.items()
        if not bool(result.get("passed"))
    )
    all_runs_passed = bool(per_run) and not failed_runs
    pooled["per_run"] = per_run
    pooled["cross_run"] = {
        "policy": (
            "the jointly fitted candidate must pass independently stratified "
            "held-out frames from every supplied mapping run"
        ),
        "run_count": len(per_run),
        "represented_runs": represented_runs,
        "failed_runs": failed_runs,
        "all_runs_passed": all_runs_passed,
    }
    pooled["passed"] = bool(pooled["passed"] and all_runs_passed)
    return pooled


def frame_estimate_audit(estimate: PlaneEstimate, split: str) -> dict[str, Any]:
    frame = estimate.frame
    return {
        "frame_id": frame.frame_id,
        "run_namespace": frame.run_namespace,
        "source_output_dir": (
            str(frame.source_output_dir) if frame.source_output_dir else ""
        ),
        "split": split,
        "source_kind": frame.source_kind,
        "depth_path": str(frame.depth_path),
        "intrinsics_path": str(frame.intrinsics_path),
        "rgb_path": str(frame.rgb_path) if frame.rgb_path else "",
        "base_pose_path": (
            str(frame.base_pose_path) if frame.base_pose_path else ""
        ),
        "camera_pose_path": (
            str(frame.camera_pose_path) if frame.camera_pose_path else ""
        ),
        "normal_camera": estimate.normal_camera.astype(float).tolist(),
        "observed_camera_height_above_map_ground_m": estimate.height_m,
        "inlier_ratio": estimate.inlier_ratio,
        "inlier_count": estimate.inlier_count,
        "candidate_point_count": estimate.candidate_point_count,
        "plane_rms_m": estimate.rms_m,
        "normal_prior_deviation_deg": (
            estimate.normal_prior_deviation_deg
        ),
    }


def write_outputs(
    output_dir: Path,
    *,
    audit: dict[str, Any],
    candidate_matrix: np.ndarray,
    nominal_matrix: np.ndarray,
    nominal_config_path: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "g1_ground_extrinsic_audit.json"
    candidate_path = output_dir / "g1_ground_extrinsic_candidate.yaml"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    audit_hash = file_sha256(audit_path)
    passed = bool((audit.get("validation") or {}).get("passed"))
    candidate_payload = {
        "schema_version": "dream/g1-ground-extrinsic-candidate/v2",
        "status": (
            "offline_validated_candidate_not_applied"
            if passed
            else "rejected_candidate_not_applied"
        ),
        "created_at": audit.get("created_at"),
        "source_nominal_config": str(nominal_config_path),
        "source_nominal_config_sha256": file_sha256(nominal_config_path),
        "audit_json": str(audit_path),
        "audit_json_sha256": audit_hash,
        "observability": {
            "estimated": [
                "gravity_alignment_roll_pitch",
                "base_to_camera_translation_z_using_full_T_map_base",
            ],
            "not_observable_from_unmarked_floor": [
                "yaw_about_gravity",
                "base_frame_translation_x",
                "base_frame_translation_y",
            ],
            "unobservable_values_source": "nominal_robot_config",
        },
        "nominal": {
            "base_to_camera_matrix": nominal_matrix.astype(float).tolist(),
            "xyz_m": nominal_matrix[:3, 3].astype(float).tolist(),
            "rpy_deg": matrix_to_rpy_degrees(nominal_matrix[:3, :3]),
        },
        "candidate": {
            "base_to_camera_matrix": candidate_matrix.astype(float).tolist(),
            "xyz_m": candidate_matrix[:3, 3].astype(float).tolist(),
            "rpy_deg": matrix_to_rpy_degrees(candidate_matrix[:3, :3]),
            "yaw_gauge_source": "nominal_robot_config_not_estimated",
            "translation_x_source": "nominal_robot_config_not_estimated",
            "translation_y_source": "nominal_robot_config_not_estimated",
        },
        "proposed_config_patch": {
            "extrinsics": {
                "base_to_camera": {
                    "matrix": candidate_matrix.astype(float).tolist(),
                }
            }
        },
        "application": {
            "automatic_apply_performed": False,
            "input_config_modified": False,
            "eligible_for_manual_review": passed,
            "required_before_application": [
                "review audit JSON and rejected frames",
                "physically measure camera height and compare",
                "verify transformed held-out floor is near base z=0",
                "save to a new robot config; do not overwrite the nominal file",
                "run a short no-motion mapping smoke test before navigation",
            ],
        },
    }
    candidate_path.write_text(
        yaml.safe_dump(
            candidate_payload,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return candidate_path, audit_path


def make_settings(args: argparse.Namespace) -> GroundFitSettings:
    return GroundFitSettings(
        depth_unit_m=float(args.depth_unit_m),
        min_depth_m=float(args.min_depth_m),
        max_depth_m=float(args.max_depth_m),
        roi_top_ratio=float(args.roi_top_ratio),
        roi_bottom_ratio=float(args.roi_bottom_ratio),
        pixel_stride=int(args.pixel_stride),
        max_ransac_points=int(args.max_ransac_points),
        ransac_threshold_m=float(args.ransac_threshold_m),
        ransac_iterations=int(args.ransac_iterations),
        minimum_candidate_points=int(args.minimum_candidate_points),
        minimum_inlier_ratio=float(args.minimum_inlier_ratio),
        minimum_height_m=float(args.minimum_height_m),
        maximum_height_m=float(args.maximum_height_m),
        maximum_normal_prior_deviation_deg=float(
            args.maximum_normal_prior_deviation_deg
        ),
        maximum_frame_rms_m=float(args.maximum_frame_rms_m),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline, candidate-only G1 RGB-D floor-plane extrinsic "
            "calibration. The input robot config is never modified."
        )
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Primary G1 live mapping OUT directory.",
    )
    parser.add_argument(
        "--additional-out",
        action="append",
        default=[],
        help=(
            "Additional mapping OUT from the same unchanged camera mount. "
            "Repeat this option for multiple runs. Each run keeps an "
            "independent namespace and map origin."
        ),
    )
    parser.add_argument(
        "--confirm-same-camera-installation",
        action="store_true",
        help=(
            "Required when --additional-out is used. This records the "
            "operator assertion that the camera was not moved between runs."
        ),
    )
    parser.add_argument(
        "--robot-config",
        default=str(ROOT / "configs" / "robots" / "g1_d435i.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Candidate/audit directory. Defaults to OUT/calibration/<timestamp>.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "mapping", "relay"],
        default="auto",
    )
    parser.add_argument(
        "--relay-recent-dir",
        default="",
        help="Defaults to OUT/relay_recent.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=30,
        help="Maximum evenly sampled frames per mapping run.",
    )
    parser.add_argument("--validation-every", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--depth-unit-m", type=float, default=0.001)
    parser.add_argument("--min-depth-m", type=float, default=0.30)
    parser.add_argument("--max-depth-m", type=float, default=4.00)
    parser.add_argument("--roi-top-ratio", type=float, default=0.35)
    parser.add_argument("--roi-bottom-ratio", type=float, default=1.00)
    parser.add_argument("--pixel-stride", type=int, default=4)
    parser.add_argument("--max-ransac-points", type=int, default=6000)
    parser.add_argument("--ransac-threshold-m", type=float, default=0.025)
    parser.add_argument("--ransac-iterations", type=int, default=400)
    parser.add_argument("--minimum-candidate-points", type=int, default=500)
    parser.add_argument("--minimum-inlier-ratio", type=float, default=0.15)
    parser.add_argument("--minimum-height-m", type=float, default=0.45)
    parser.add_argument("--maximum-height-m", type=float, default=1.80)
    parser.add_argument(
        "--maximum-normal-prior-deviation-deg",
        type=float,
        default=70.0,
    )
    parser.add_argument("--maximum-frame-rms-m", type=float, default=0.025)
    parser.add_argument("--minimum-fit-frames", type=int, default=6)
    parser.add_argument(
        "--minimum-fit-frames-per-run",
        type=int,
        default=3,
        help=(
            "For multi-run fitting, minimum accepted training planes in each "
            "run before its equal-weight aggregate is admissible."
        ),
    )
    parser.add_argument("--minimum-validation-frames", type=int, default=3)
    parser.add_argument(
        "--minimum-pose-translation-span-m",
        type=float,
        default=0.20,
        help=(
            "Independent-view safety gate. Translation OR yaw span must pass."
        ),
    )
    parser.add_argument(
        "--minimum-pose-yaw-span-deg",
        type=float,
        default=15.0,
    )
    parser.add_argument(
        "--pose-cluster-translation-m",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--pose-cluster-yaw-deg",
        type=float,
        default=8.0,
    )
    parser.add_argument("--minimum-pose-clusters", type=int, default=3)
    parser.add_argument(
        "--aggregate-maximum-normal-deviation-deg",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--aggregate-maximum-height-deviation-m",
        type=float,
        default=0.08,
    )
    parser.add_argument(
        "--maximum-tilt-correction-deg",
        type=float,
        default=75.0,
    )
    parser.add_argument(
        "--validation-maximum-normal-error-deg",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--validation-maximum-height-error-m",
        type=float,
        default=0.08,
    )
    parser.add_argument(
        "--validation-maximum-ground-rms-m",
        type=float,
        default=0.035,
    )
    return parser.parse_args()


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.out).expanduser().resolve()
    additional_output_dirs = [
        Path(value).expanduser().resolve()
        for value in getattr(args, "additional_out", [])
    ]
    if additional_output_dirs and not bool(
        getattr(args, "confirm_same_camera_installation", False)
    ):
        raise RuntimeError(
            "--additional-out requires --confirm-same-camera-installation; "
            "never pool runs across a camera remount"
        )
    all_output_dirs = [output_dir, *additional_output_dirs]
    if len(set(all_output_dirs)) != len(all_output_dirs):
        raise RuntimeError("the same mapping OUT was supplied more than once")
    missing_outputs = [path for path in all_output_dirs if not path.is_dir()]
    if missing_outputs:
        raise RuntimeError(
            "mapping OUT directory does not exist: "
            + ", ".join(str(path) for path in missing_outputs)
        )
    config_path = Path(args.robot_config).expanduser().resolve()
    _, nominal_matrix = load_nominal_extrinsic(config_path)

    source_records: list[dict[str, Any]] = []
    mapping_frames_by_run: dict[str, list[FrameInput]] = {}
    relay_frames_by_run: dict[str, list[FrameInput]] = {}
    for index, run_output_dir in enumerate(all_output_dirs):
        namespace = run_namespace_for_output(run_output_dir)
        relay_recent = (
            Path(args.relay_recent_dir).expanduser().resolve()
            if index == 0 and args.relay_recent_dir
            else run_output_dir / "relay_recent"
        )
        run_mapping_frames = collect_mapping_frames(
            run_output_dir,
            run_namespace=namespace,
        )
        run_relay_frames = collect_relay_frames(
            relay_recent,
            run_namespace=namespace,
            source_output_dir=run_output_dir,
        )
        mapping_frames_by_run[namespace] = run_mapping_frames
        relay_frames_by_run[namespace] = run_relay_frames
        source_records.append(
            {
                "run_namespace": namespace,
                "out": str(run_output_dir),
                "mapping_frame_count_available": len(run_mapping_frames),
                "relay_frame_count_available": len(run_relay_frames),
                "relay_recent_dir": str(relay_recent),
            }
        )
    mapping_frames = [
        frame
        for run_frames in mapping_frames_by_run.values()
        for frame in run_frames
    ]
    relay_frames = [
        frame
        for run_frames in relay_frames_by_run.values()
        for frame in run_frames
    ]
    if args.source == "mapping":
        frames = mapping_frames
        source_selected = "mapping"
    elif args.source == "relay":
        frames = relay_frames
        source_selected = "relay"
    elif (
        all(mapping_frames_by_run.values())
        and len(mapping_frames)
        >= int(args.minimum_fit_frames) + int(args.minimum_validation_frames)
    ):
        frames = mapping_frames
        source_selected = "mapping"
    elif all(relay_frames_by_run.values()):
        frames = relay_frames
        source_selected = "relay"
    else:
        raise RuntimeError(
            "auto source selection found neither mapping nor relay frames "
            "in every supplied OUT"
        )
    frames = evenly_limit_frames_per_run(frames, int(args.max_frames))
    selected_by_run = group_frames_by_run(frames)
    missing_selected_runs = sorted(
        record["run_namespace"]
        for record in source_records
        if not selected_by_run.get(record["run_namespace"])
    )
    if missing_selected_runs:
        raise RuntimeError(
            f"selected source={source_selected} has no usable frames in runs: "
            + ", ".join(missing_selected_runs)
        )
    too_short_runs = sorted(
        namespace
        for namespace, run_frames in selected_by_run.items()
        if len(run_frames) < 2
    )
    if too_short_runs:
        raise RuntimeError(
            "each supplied run needs at least two selected frames for a "
            "run-stratified holdout: " + ", ".join(too_short_runs)
        )
    if len(frames) < (
        int(args.minimum_fit_frames) + int(args.minimum_validation_frames)
    ):
        raise RuntimeError(
            f"only {len(frames)} usable {source_selected} frames; need at least "
            f"{int(args.minimum_fit_frames) + int(args.minimum_validation_frames)}"
        )
    pose_diversity = assess_pose_diversity_by_run(
        frames,
        minimum_translation_span_m=float(
            args.minimum_pose_translation_span_m
        ),
        minimum_yaw_span_deg=float(args.minimum_pose_yaw_span_deg),
        cluster_translation_m=float(args.pose_cluster_translation_m),
        cluster_yaw_deg=float(args.pose_cluster_yaw_deg),
        minimum_clusters=int(args.minimum_pose_clusters),
    )

    training_frames, validation_frames = stratified_train_validation_split(
        frames,
        validation_every=int(args.validation_every),
    )
    if len(training_frames) < int(args.minimum_fit_frames):
        raise RuntimeError(
            f"run-stratified training frames={len(training_frames)}, need "
            f"{int(args.minimum_fit_frames)}"
        )
    if len(validation_frames) < int(args.minimum_validation_frames):
        raise RuntimeError(
            f"run-stratified validation frames={len(validation_frames)}, need "
            f"{int(args.minimum_validation_frames)}"
        )
    settings = make_settings(args)
    nominal_up_camera = (
        nominal_matrix[:3, :3].T @ np.asarray([0.0, 0.0, 1.0])
    )
    estimates_by_id: dict[str, PlaneEstimate] = {}
    rejected: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        try:
            estimate = fit_ground_plane(
                frame,
                nominal_up_camera=nominal_up_camera,
                settings=settings,
                random_seed=int(args.random_seed) + index,
            )
        except Exception as exc:
            rejected.append(
                {
                    "frame_id": frame.frame_id,
                    "run_namespace": frame.run_namespace,
                    "source_output_dir": (
                        str(frame.source_output_dir)
                        if frame.source_output_dir
                        else ""
                    ),
                    "source_kind": frame.source_kind,
                    "reason": repr(exc),
                }
            )
            continue
        estimates_by_id[frame.frame_id] = estimate

    training_estimates = [
        estimates_by_id[frame.frame_id]
        for frame in training_frames
        if frame.frame_id in estimates_by_id
    ]
    aggregate_normal, aggregate_height, robust_training, training_metrics = (
        robust_aggregate_training_planes_by_run(
            training_estimates,
            minimum_total_frames=int(args.minimum_fit_frames),
            minimum_frames_per_run=int(args.minimum_fit_frames_per_run),
            maximum_normal_deviation_deg=float(
                args.aggregate_maximum_normal_deviation_deg
            ),
            maximum_height_deviation_m=float(
                args.aggregate_maximum_height_deviation_m
            ),
        )
    )
    target_up_base, target_up_base_by_run = (
        aggregate_base_up_direction_by_run(
            robust_training,
            minimum_total_frames=int(args.minimum_fit_frames),
            minimum_frames_per_run=int(args.minimum_fit_frames_per_run),
        )
    )
    (
        base_camera_z_m,
        height_equations,
        height_solution_by_run,
    ) = solve_base_camera_z_from_planes_by_run(
        robust_training,
        nominal_matrix,
        minimum_total_frames=int(args.minimum_fit_frames),
        minimum_frames_per_run=int(args.minimum_fit_frames_per_run),
    )
    candidate_matrix, correction = candidate_extrinsic_from_ground(
        nominal_matrix,
        aggregate_normal,
        target_up_base,
        base_camera_z_m,
    )
    tilt_correction_deg = angle_degrees(
        nominal_matrix[:3, :3] @ aggregate_normal,
        target_up_base,
    )
    validation = validate_candidate_by_run(
        validation_frames,
        estimates_by_id,
        candidate_matrix,
        minimum_total_frames=int(args.minimum_validation_frames),
        maximum_normal_error_deg=float(
            args.validation_maximum_normal_error_deg
        ),
        maximum_height_error_m=float(
            args.validation_maximum_height_error_m
        ),
        maximum_ground_rms_m=float(
            args.validation_maximum_ground_rms_m
        ),
    )
    safety_failures: list[str] = []
    if tilt_correction_deg > float(args.maximum_tilt_correction_deg):
        safety_failures.append("tilt_correction_exceeds_limit")
    if not np.allclose(
        candidate_matrix[:3, :3].T @ candidate_matrix[:3, :3],
        np.eye(3),
        atol=1.0e-5,
    ):
        safety_failures.append("candidate_rotation_not_orthonormal")
    if not math.isclose(
        float(np.linalg.det(candidate_matrix[:3, :3])),
        1.0,
        abs_tol=1.0e-5,
    ):
        safety_failures.append("candidate_rotation_determinant_not_one")
    if not math.isclose(
        float(candidate_matrix[0, 3]),
        float(nominal_matrix[0, 3]),
        abs_tol=1.0e-12,
    ) or not math.isclose(
        float(candidate_matrix[1, 3]),
        float(nominal_matrix[1, 3]),
        abs_tol=1.0e-12,
    ):
        safety_failures.append("unobservable_xy_translation_changed")
    if not pose_diversity["passed"]:
        safety_failures.append("insufficient_independent_pose_diversity")
    validation["safety_failures"] = safety_failures
    validation["passed"] = bool(validation["passed"] and not safety_failures)

    training_frame_ids = {frame.frame_id for frame in training_frames}
    validation_frame_ids = {frame.frame_id for frame in validation_frames}
    robust_frame_ids = {
        estimate.frame.frame_id for estimate in robust_training
    }
    for record in source_records:
        namespace = str(record["run_namespace"])
        run_selected = selected_by_run.get(namespace, [])
        record["frame_count_selected"] = len(run_selected)
        record["training_frame_count_selected"] = sum(
            frame.frame_id in training_frame_ids for frame in run_selected
        )
        record["validation_frame_count_selected"] = sum(
            frame.frame_id in validation_frame_ids for frame in run_selected
        )
        record["plane_fit_accepted_frame_count"] = sum(
            frame.frame_id in estimates_by_id for frame in run_selected
        )
        record["plane_fit_rejected_frame_count"] = sum(
            entry["run_namespace"] == namespace for entry in rejected
        )
        record["robust_training_frame_count"] = sum(
            frame.frame_id in robust_frame_ids for frame in run_selected
        )

    created_at = datetime.now().isoformat(timespec="seconds")
    audit: dict[str, Any] = {
        "schema_version": "dream/g1-ground-extrinsic-audit/v2",
        "created_at": created_at,
        "decision": (
            "offline_validated_candidate_not_applied"
            if validation["passed"]
            else "rejected_candidate_not_applied"
        ),
        "input": {
            "out": str(output_dir),
            "additional_out": [
                str(path) for path in additional_output_dirs
            ],
            "same_camera_installation_confirmed": bool(
                getattr(args, "confirm_same_camera_installation", False)
                or not additional_output_dirs
            ),
            "run_count": len(all_output_dirs),
            "sources": source_records,
            "source_requested": args.source,
            "source_selected": source_selected,
            "mapping_frame_count_available": len(mapping_frames),
            "relay_frame_count_available": len(relay_frames),
            "frame_count_selected": len(frames),
            "training_frame_count_selected": len(training_frames),
            "validation_frame_count_selected": len(validation_frames),
            "nominal_robot_config": str(config_path),
            "nominal_robot_config_sha256": file_sha256(config_path),
        },
        "assumptions": [
            "the camera mount is rigid and unchanged across every supplied run",
            "the local floor is planar and corresponds to map/world z=0",
            "saved T_map_base poses have valid z, roll, and pitch",
            "RGB-D depth is registered to the saved intrinsics",
            "nominal orientation supplies only a broad upward-direction prior and yaw gauge",
            "map origins from different runs are independent and are never compared directly",
        ],
        "pose_diversity": pose_diversity,
        "observability": {
            "estimated": [
                "gravity_alignment_roll_pitch",
                "base_to_camera_translation_z",
            ],
            "not_estimated": [
                "yaw_about_gravity",
                "base_frame_translation_x",
                "base_frame_translation_y",
            ],
            "camera_pose_files_used_for_estimation": False,
            "full_map_to_base_pose_files_used_for_estimation": True,
            "reason": (
                "an unmarked plane constrains its normal and distance but "
                "not translation parallel to the plane or rotation about "
                "the plane normal"
            ),
        },
        "settings": vars(settings),
        "frame_estimates": [
            frame_estimate_audit(
                estimate,
                (
                    "validation"
                    if estimate.frame.frame_id in validation_frame_ids
                    else "training"
                ),
            )
            for estimate in estimates_by_id.values()
        ],
        "rejected_frames": rejected,
        "training": {
            **training_metrics,
            "aggregate_ground_normal_camera": (
                aggregate_normal.astype(float).tolist()
            ),
            "aggregate_observed_camera_height_above_map_ground_m": (
                aggregate_height
            ),
            "aggregate_target_up_direction_base": (
                target_up_base.astype(float).tolist()
            ),
            "aggregate_target_up_direction_base_by_run": (
                target_up_base_by_run
            ),
            "solved_base_to_camera_translation_z_m": base_camera_z_m,
            "base_to_camera_z_run_balanced_summary": (
                height_solution_by_run
            ),
            "base_to_camera_z_equations": height_equations,
            "robust_frame_ids": [
                estimate.frame.frame_id for estimate in robust_training
            ],
        },
        "candidate": {
            "base_to_camera_matrix": candidate_matrix.astype(float).tolist(),
            "xyz_m": candidate_matrix[:3, 3].astype(float).tolist(),
            "rpy_deg": matrix_to_rpy_degrees(candidate_matrix[:3, :3]),
            "tilt_correction_deg": tilt_correction_deg,
            "minimum_tilt_correction_matrix": correction.astype(float).tolist(),
            "minimum_tilt_correction_rpy_deg": matrix_to_rpy_degrees(
                correction
            ),
            "yaw_gauge_source": "nominal_robot_config_not_estimated",
            "translation_xy_source": "nominal_robot_config_not_estimated",
        },
        "validation": validation,
        "application": {
            "automatic_apply_performed": False,
            "input_config_modified": False,
            "candidate_only": True,
        },
    }
    candidate_output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else output_dir
        / "calibration"
        / datetime.now().strftime("g1_ground_%Y%m%d_%H%M%S")
    )
    candidate_path, audit_path = write_outputs(
        candidate_output_dir,
        audit=audit,
        candidate_matrix=candidate_matrix,
        nominal_matrix=nominal_matrix,
        nominal_config_path=config_path,
    )
    result = {
        "passed": bool(validation["passed"]),
        "candidate_yaml": str(candidate_path),
        "audit_json": str(audit_path),
        "observed_camera_height_above_map_ground_m": aggregate_height,
        "base_to_camera_translation_z_m": base_camera_z_m,
        "ground_normal_camera": aggregate_normal.astype(float).tolist(),
        "tilt_correction_deg": tilt_correction_deg,
        "candidate_applied": False,
    }
    return result


def main() -> None:
    args = parse_args()
    try:
        result = run_calibration(args)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "passed": False,
                    "candidate_applied": False,
                    "error": repr(exc),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
