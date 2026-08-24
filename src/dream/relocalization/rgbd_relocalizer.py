from __future__ import annotations

import json
import math
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RelocalizationConfig:
    voxel_size: float = 0.12
    max_map_points: int = 250000
    max_source_points: int = 160000
    min_depth: float = 0.25
    max_depth: float = 4.5
    stride: int = 2
    remove_statistical_outliers: bool = True
    ransac_distance_multiplier: float = 2.5
    ransac_n: int = 4
    ransac_max_iterations: int = 80000
    ransac_confidence: float = 0.999
    icp_distance_multipliers: tuple[float, ...] = (2.0, 1.2, 0.7)
    use_fpfh_mutual_filter: bool = False
    yaw_search_degrees: tuple[float, ...] = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
    use_centroid_yaw_candidates: bool = True
    use_occupancy_candidates: bool = False
    occupancy_resolution: float = 0.15
    occupancy_top_k: int = 5
    occupancy_min_score: float = 0.05
    occupancy_yaw_search_degrees: tuple[float, ...] = (
        -180.0,
        -150.0,
        -120.0,
        -90.0,
        -60.0,
        -45.0,
        -30.0,
        -15.0,
        0.0,
        15.0,
        30.0,
        45.0,
        60.0,
        90.0,
        120.0,
        150.0,
        180.0,
    )
    min_fitness: float = 0.12
    max_rmse: float = 0.35
    max_abs_z: float = 3.5
    # A ground robot's map and odometry frames share gravity and the floor
    # origin.  Free 6-DoF ICP can otherwise explain a locally planar wall or
    # tabletop by tilting the whole world, which is numerically attractive but
    # physically invalid for map_T_base and an OmniGibson ground plane.
    planar_transform_only: bool = False
    # A high one-way ICP fitness is not sufficient for global relocalization:
    # a small tabletop or wall patch can fit several repeated places.  These
    # gates require the matched evidence to cover a genuine 2-D footprint and
    # reject a second, spatially distinct solution of comparable quality.
    min_inlier_points: int = 300
    min_inlier_xy_span_m: float = 0.65
    min_inlier_xy_sectors: int = 3
    candidate_cluster_translation_m: float = 0.40
    candidate_cluster_yaw_deg: float = 12.0
    min_distinct_candidate_fitness_margin: float = 0.04
    min_distinct_candidate_score_margin: float = 0.03


def project_transform_to_planar(transform: np.ndarray) -> np.ndarray:
    """Return the gravity-aligned SE(2) part of a rigid transform."""

    value = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    yaw = math.atan2(float(value[1, 0]), float(value[0, 0]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4, dtype=np.float64)
    result[:2, :2] = np.asarray(
        [[cosine, -sine], [sine, cosine]], dtype=np.float64
    )
    result[:2, 3] = value[:2, 3]
    return result


@dataclass
class RelocalizationResult:
    ok: bool
    transform: np.ndarray
    fitness: float
    inlier_rmse: float
    source_points: int
    target_points: int
    source_down_points: int
    target_down_points: int
    ransac_fitness: float
    ransac_rmse: float
    reason: str
    elapsed_sec: float
    inlier_points: int = 0
    inlier_xy_span_m: tuple[float, float] = (0.0, 0.0)
    inlier_xy_sectors: int = 0
    distinct_candidate_count: int = 0
    distinct_candidate_fitness_margin: float | None = None
    distinct_candidate_score_margin: float | None = None
    candidate_diagnostics: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AlignmentEvaluation:
    ok: bool
    fitness: float
    inlier_rmse: float
    source_points: int
    target_points: int
    threshold: float
    inlier_points: int = 0
    inlier_xy_span_m: tuple[float, float] = (0.0, 0.0)
    inlier_xy_sectors: int = 0
    reason: str = ""


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_semantic_map_cloud(path: str | Path, *, max_points: int = 250000) -> tuple[np.ndarray, np.ndarray | None]:
    path = Path(path).expanduser().resolve()
    with path.open("rb") as handle:
        data = pickle.load(handle)
    points = as_numpy(data["combined_xyz"]).reshape((-1, 3)).astype(np.float64)
    colors = data.get("combined_rgb")
    colors_np = None if colors is None else as_numpy(colors).reshape((-1, 3)).astype(np.float64)
    mask = np.isfinite(points).all(axis=1)
    if colors_np is not None:
        mask &= np.isfinite(colors_np).all(axis=1)
    points = points[mask]
    if colors_np is not None:
        colors_np = colors_np[mask]
        if colors_np.max(initial=0.0) > 1.0:
            colors_np = colors_np / 255.0
        colors_np = np.clip(colors_np, 0.0, 1.0)
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(7)
        idx = rng.choice(points.shape[0], size=int(max_points), replace=False)
        points = points[idx]
        if colors_np is not None:
            colors_np = colors_np[idx]
    return points, colors_np


def depth_to_xyz(depth: np.ndarray, k: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(depth, dtype=np.float32)
    k = np.asarray(k, dtype=np.float64).reshape(3, 3)
    if stride > 1:
        depth = depth[::stride, ::stride]
        u0 = np.arange(0, depth.shape[1] * stride, stride, dtype=np.float64)
        v0 = np.arange(0, depth.shape[0] * stride, stride, dtype=np.float64)
    else:
        u0 = np.arange(depth.shape[1], dtype=np.float64)
        v0 = np.arange(depth.shape[0], dtype=np.float64)
    uu, vv = np.meshgrid(u0, v0)
    z = depth.reshape(-1).astype(np.float64)
    x = (uu.reshape(-1) - float(k[0, 2])) * z / float(k[0, 0])
    y = (vv.reshape(-1) - float(k[1, 2])) * z / float(k[1, 1])
    xyz = np.stack([x, y, z], axis=1)
    return xyz, z


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return points @ transform[:3, :3].T + transform[:3, 3]


def planar_transform_delta(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[float, float]:
    """Return XY translation and absolute yaw separation between two poses."""

    reference = np.asarray(reference, dtype=np.float64).reshape(4, 4)
    candidate = np.asarray(candidate, dtype=np.float64).reshape(4, 4)
    translation_m = float(
        np.linalg.norm(reference[:2, 3] - candidate[:2, 3])
    )
    reference_yaw = math.atan2(float(reference[1, 0]), float(reference[0, 0]))
    candidate_yaw = math.atan2(float(candidate[1, 0]), float(candidate[0, 0]))
    yaw_delta = (candidate_yaw - reference_yaw + math.pi) % (2.0 * math.pi) - math.pi
    return translation_m, abs(math.degrees(yaw_delta))


def build_rgbd_cloud_in_odom(
    frames: list[dict[str, Any]],
    *,
    t_base_camera: np.ndarray | None = None,
    config: RelocalizationConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = config or RelocalizationConfig()
    all_points: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    t_base_camera = np.eye(4, dtype=np.float64) if t_base_camera is None else np.asarray(t_base_camera, dtype=np.float64)
    for frame in frames:
        rgb = np.asarray(frame["rgb"], dtype=np.uint8)
        depth = np.asarray(frame["depth"], dtype=np.float32)
        k = np.asarray(frame["k"], dtype=np.float64).reshape(3, 3)
        base_pose = np.asarray(frame["base_pose"], dtype=np.float64).reshape(4, 4)
        camera_pose = np.asarray(frame.get("camera_pose", base_pose @ t_base_camera), dtype=np.float64).reshape(4, 4)
        xyz_cam, z = depth_to_xyz(depth, k, stride=max(1, int(cfg.stride)))
        rgb_sample = rgb[:: max(1, int(cfg.stride)), :: max(1, int(cfg.stride))].reshape((-1, 3)).astype(np.float64) / 255.0
        valid = np.isfinite(xyz_cam).all(axis=1) & np.isfinite(z) & (z >= cfg.min_depth) & (z <= cfg.max_depth)
        if not np.any(valid):
            continue
        points_world = transform_points(xyz_cam[valid], camera_pose)
        all_points.append(points_world)
        all_colors.append(np.clip(rgb_sample[valid], 0.0, 1.0))
    if not all_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    if cfg.max_source_points > 0 and points.shape[0] > cfg.max_source_points:
        rng = np.random.default_rng(11)
        idx = rng.choice(points.shape[0], size=int(cfg.max_source_points), replace=False)
        points = points[idx]
        colors = colors[idx]
    return points, colors


def make_o3d_cloud(points: np.ndarray, colors: np.ndarray | None = None) -> Any:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64).reshape((-1, 3)))
    if colors is not None and len(colors) == len(points):
        cloud.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(colors, dtype=np.float64).reshape((-1, 3)), 0.0, 1.0))
    return cloud


def yaw_transform_about_centroids(
    source_points: np.ndarray,
    target_points: np.ndarray,
    yaw_deg: float,
) -> np.ndarray:
    source_centroid = np.median(source_points[:, :3], axis=0)
    target_centroid = np.median(target_points[:, :3], axis=0)
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transform[:3, 3] = target_centroid - transform[:3, :3] @ source_centroid
    return transform


def _occupancy_grid(points_xy: np.ndarray, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    points_xy = np.asarray(points_xy, dtype=np.float64).reshape((-1, 2))
    origin = np.floor(points_xy.min(axis=0) / resolution) * resolution
    max_xy = np.ceil(points_xy.max(axis=0) / resolution) * resolution
    shape_xy = np.maximum(np.ceil((max_xy - origin) / resolution).astype(int) + 3, 3)
    grid = np.zeros((int(shape_xy[1]), int(shape_xy[0])), dtype=np.float32)
    ij = np.floor((points_xy - origin) / resolution).astype(int)
    valid = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape_xy[0]) & (ij[:, 1] < shape_xy[1])
    if np.any(valid):
        grid[ij[valid, 1], ij[valid, 0]] = 1.0
    return grid, origin


def occupancy_candidate_transforms(
    source_points: np.ndarray,
    target_points: np.ndarray,
    cfg: RelocalizationConfig,
) -> list[tuple[str, np.ndarray, float, float]]:
    import cv2

    source_points = np.asarray(source_points, dtype=np.float64).reshape((-1, 3))
    target_points = np.asarray(target_points, dtype=np.float64).reshape((-1, 3))
    resolution = max(0.03, float(cfg.occupancy_resolution))
    target_grid, target_origin = _occupancy_grid(target_points[:, :2], resolution)
    if target_grid.shape[0] < 5 or target_grid.shape[1] < 5:
        return []
    source_z = float(np.median(source_points[:, 2]))
    target_z = float(np.median(target_points[:, 2]))
    candidates: list[tuple[str, np.ndarray, float, float]] = []
    seen: set[tuple[int, int, int]] = set()
    for yaw_deg in cfg.occupancy_yaw_search_degrees:
        yaw = math.radians(float(yaw_deg))
        c, s = math.cos(yaw), math.sin(yaw)
        rot2 = np.array([[c, -s], [s, c]], dtype=np.float64)
        rotated_xy = source_points[:, :2] @ rot2.T
        source_grid, source_origin_rot = _occupancy_grid(rotated_xy, resolution)
        if (
            source_grid.shape[0] < 3
            or source_grid.shape[1] < 3
            or source_grid.shape[0] > target_grid.shape[0]
            or source_grid.shape[1] > target_grid.shape[1]
        ):
            continue
        result = cv2.matchTemplate(target_grid, source_grid, cv2.TM_CCOEFF_NORMED)
        if result.size == 0 or not np.isfinite(result).any():
            continue
        flat = result.reshape(-1)
        top_k = min(max(1, int(cfg.occupancy_top_k)), flat.size)
        top_indices = np.argpartition(flat, -top_k)[-top_k:]
        for idx in top_indices:
            score = float(flat[idx])
            if not np.isfinite(score) or score < float(cfg.occupancy_min_score):
                continue
            y_cell, x_cell = np.unravel_index(int(idx), result.shape)
            key = (int(round(yaw_deg * 10)), int(x_cell), int(y_cell))
            if key in seen:
                continue
            seen.add(key)
            transform = np.eye(4, dtype=np.float64)
            transform[:2, :2] = rot2
            transform[:2, 3] = target_origin + np.array([x_cell, y_cell], dtype=np.float64) * resolution - source_origin_rot
            transform[2, 3] = target_z - source_z
            candidates.append((f"occupancy_yaw_{yaw_deg:g}_score_{score:.3f}", transform, score, float("nan")))
    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates[: max(1, int(cfg.occupancy_top_k))]


def preprocess_cloud(cloud: Any, cfg: RelocalizationConfig) -> tuple[Any, Any]:
    import open3d as o3d

    down = cloud.voxel_down_sample(float(cfg.voxel_size))
    if cfg.remove_statistical_outliers and len(down.points) >= 50:
        down, _ = down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=float(cfg.voxel_size) * 2.5, max_nn=40))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=float(cfg.voxel_size) * 5.0, max_nn=100),
    )
    return down, fpfh


def relocalize_pointcloud(
    *,
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_colors: np.ndarray | None = None,
    target_colors: np.ndarray | None = None,
    initial_transform: np.ndarray | None = None,
    config: RelocalizationConfig | None = None,
) -> RelocalizationResult:
    import open3d as o3d

    start = time.time()
    cfg = config or RelocalizationConfig()
    source_points = np.asarray(source_points, dtype=np.float64).reshape((-1, 3))
    target_points = np.asarray(target_points, dtype=np.float64).reshape((-1, 3))
    source_valid = np.isfinite(source_points).all(axis=1) & (np.abs(source_points[:, 2]) <= cfg.max_abs_z)
    target_valid = np.isfinite(target_points).all(axis=1) & (np.abs(target_points[:, 2]) <= cfg.max_abs_z)
    source_points = source_points[source_valid]
    target_points = target_points[target_valid]
    if source_colors is not None:
        source_colors = np.asarray(source_colors, dtype=np.float64).reshape((-1, 3))[source_valid]
    if target_colors is not None:
        target_colors = np.asarray(target_colors, dtype=np.float64).reshape((-1, 3))[target_valid]
    if len(source_points) < 100 or len(target_points) < 100:
        return RelocalizationResult(False, np.eye(4), 0.0, float("inf"), len(source_points), len(target_points), 0, 0, 0.0, float("inf"), "not_enough_points", time.time() - start)

    source = make_o3d_cloud(source_points, source_colors)
    target = make_o3d_cloud(target_points, target_colors)
    source_down, source_fpfh = preprocess_cloud(source, cfg)
    target_down, target_fpfh = preprocess_cloud(target, cfg)
    if len(source_down.points) < 50 or len(target_down.points) < 50:
        return RelocalizationResult(False, np.eye(4), 0.0, float("inf"), len(source_points), len(target_points), len(source_down.points), len(target_down.points), 0.0, float("inf"), "not_enough_downsampled_points", time.time() - start)

    distance_threshold = float(cfg.voxel_size) * float(cfg.ransac_distance_multiplier)
    candidate_transforms: list[tuple[str, np.ndarray, float, float]] = []
    if initial_transform is None:
        if cfg.use_occupancy_candidates:
            candidate_transforms.extend(occupancy_candidate_transforms(source_points, target_points, cfg))
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down,
            target_down,
            source_fpfh,
            target_fpfh,
            bool(cfg.use_fpfh_mutual_filter),
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            int(cfg.ransac_n),
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(
                int(cfg.ransac_max_iterations),
                float(cfg.ransac_confidence),
            ),
        )
        ransac_fitness = float(result.fitness)
        ransac_rmse = float(result.inlier_rmse)
        candidate_transforms.append(("fpfh_ransac", np.asarray(result.transformation, dtype=np.float64), ransac_fitness, ransac_rmse))
        if cfg.use_centroid_yaw_candidates:
            for yaw_deg in cfg.yaw_search_degrees:
                candidate_transforms.append(
                    (
                        f"centroid_yaw_{yaw_deg:g}",
                        yaw_transform_about_centroids(source_points, target_points, yaw_deg),
                        0.0,
                        float("nan"),
                    )
                )
    else:
        candidate_transforms.append(("initial_transform", np.asarray(initial_transform, dtype=np.float64).reshape(4, 4), 0.0, float("nan")))
        ransac_fitness = 0.0
        ransac_rmse = float("nan")

    best_eval = None
    best_transform = np.eye(4, dtype=np.float64)
    best_source = ""
    best_ransac_fitness = ransac_fitness
    best_ransac_rmse = ransac_rmse
    best_score = -float("inf")
    candidate_results: list[dict[str, Any]] = []
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=float(cfg.voxel_size) * 4.0, max_nn=60))
    for candidate_source, candidate_transform, candidate_ransac_fitness, candidate_ransac_rmse in candidate_transforms:
        transform = (
            project_transform_to_planar(candidate_transform)
            if cfg.planar_transform_only
            else candidate_transform
        )
        final_eval = None
        for mult in cfg.icp_distance_multipliers:
            threshold = float(cfg.voxel_size) * float(mult)
            result_icp = o3d.pipelines.registration.registration_icp(
                source,
                target,
                threshold,
                transform,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80),
            )
            transform = np.asarray(result_icp.transformation, dtype=np.float64)
            if cfg.planar_transform_only:
                transform = project_transform_to_planar(transform)
            final_eval = result_icp
        # Open3D reports the unconstrained last iteration.  Re-evaluate the
        # exact transform that will be returned and collect spatial support
        # diagnostics for both planar and full-SE(3) modes.
        final_eval = evaluate_fixed_alignment(
            source_points=source_points,
            target_points=target_points,
            transform=transform,
            threshold=float(cfg.voxel_size)
            * float(cfg.icp_distance_multipliers[-1]),
            min_fitness=0.0,
            max_rmse=float("inf"),
            min_inlier_points=0,
            min_inlier_xy_span_m=0.0,
            min_inlier_xy_sectors=0,
        )
        if final_eval is None:
            continue
        score = float(final_eval.fitness) - 0.25 * (
            float(final_eval.inlier_rmse)
            / max(
                float(cfg.voxel_size)
                * float(cfg.icp_distance_multipliers[-1]),
                1e-6,
            )
        )
        candidate_results.append(
            {
                "source": candidate_source,
                "transform": transform,
                "fitness": float(final_eval.fitness),
                "inlier_rmse": float(final_eval.inlier_rmse),
                "score": float(score),
                "inlier_points": int(final_eval.inlier_points),
                "inlier_xy_span_m": [
                    float(final_eval.inlier_xy_span_m[0]),
                    float(final_eval.inlier_xy_span_m[1]),
                ],
                "inlier_xy_sectors": int(final_eval.inlier_xy_sectors),
                "ransac_fitness": float(candidate_ransac_fitness),
                "ransac_rmse": float(candidate_ransac_rmse),
            }
        )
        if best_eval is None or score > best_score:
            best_eval = final_eval
            best_score = float(score)
            best_transform = transform
            best_source = candidate_source
            best_ransac_fitness = candidate_ransac_fitness
            best_ransac_rmse = candidate_ransac_rmse

    assert best_eval is not None
    transform = best_transform
    fitness = float(best_eval.fitness)
    rmse = float(best_eval.inlier_rmse)
    ranked = sorted(candidate_results, key=lambda item: float(item["score"]), reverse=True)
    best_record = ranked[0]
    distinct: list[dict[str, Any]] = [best_record]
    for record in ranked[1:]:
        if all(
            planar_transform_delta(existing["transform"], record["transform"])[0]
            > float(cfg.candidate_cluster_translation_m)
            or planar_transform_delta(existing["transform"], record["transform"])[1]
            > float(cfg.candidate_cluster_yaw_deg)
            for existing in distinct
        ):
            distinct.append(record)
    fitness_margin: float | None = None
    score_margin: float | None = None
    ambiguous = False
    if len(distinct) > 1:
        runner_up = distinct[1]
        fitness_margin = fitness - float(runner_up["fitness"])
        score_margin = float(best_record["score"]) - float(runner_up["score"])
        runner_up_viable = (
            float(runner_up["fitness"]) >= float(cfg.min_fitness)
            and float(runner_up["inlier_rmse"]) <= float(cfg.max_rmse)
        )
        ambiguous = bool(
            runner_up_viable
            and (
                fitness_margin
                < float(cfg.min_distinct_candidate_fitness_margin)
                or score_margin < float(cfg.min_distinct_candidate_score_margin)
            )
        )
    base_quality_ok = (
        fitness >= float(cfg.min_fitness)
        and rmse <= float(cfg.max_rmse)
        and np.isfinite(transform).all()
    )
    spatial_support_ok = (
        int(best_eval.inlier_points) >= int(cfg.min_inlier_points)
        and min(best_eval.inlier_xy_span_m)
        >= float(cfg.min_inlier_xy_span_m)
        and int(best_eval.inlier_xy_sectors) >= int(cfg.min_inlier_xy_sectors)
    )
    ok = bool(base_quality_ok and spatial_support_ok and not ambiguous)
    if ok:
        reason = f"ok:{best_source}"
    elif not base_quality_ok:
        reason = (
            f"quality_gate_failed:{best_source}:fitness={fitness:.4f}:rmse={rmse:.4f}"
        )
    elif not spatial_support_ok:
        reason = (
            f"spatial_support_gate_failed:{best_source}:"
            f"inliers={best_eval.inlier_points}:"
            f"span={best_eval.inlier_xy_span_m}:"
            f"sectors={best_eval.inlier_xy_sectors}"
        )
    else:
        reason = (
            f"ambiguous_global_alignment:{best_source}:"
            f"fitness_margin={fitness_margin}:score_margin={score_margin}"
        )
    serializable_diagnostics = []
    for rank, record in enumerate(ranked):
        serializable_diagnostics.append(
            {
                key: (
                    value.astype(float).tolist()
                    if key == "transform"
                    else None
                    if isinstance(value, float) and math.isnan(value)
                    else value
                )
                for key, value in record.items()
            }
            | {"rank": int(rank + 1)}
        )
    return RelocalizationResult(
        ok=ok,
        transform=transform,
        fitness=fitness,
        inlier_rmse=rmse,
        source_points=len(source_points),
        target_points=len(target_points),
        source_down_points=len(source_down.points),
        target_down_points=len(target_down.points),
        ransac_fitness=best_ransac_fitness,
        ransac_rmse=best_ransac_rmse,
        reason=reason,
        elapsed_sec=time.time() - start,
        inlier_points=int(best_eval.inlier_points),
        inlier_xy_span_m=(
            float(best_eval.inlier_xy_span_m[0]),
            float(best_eval.inlier_xy_span_m[1]),
        ),
        inlier_xy_sectors=int(best_eval.inlier_xy_sectors),
        distinct_candidate_count=int(len(distinct)),
        distinct_candidate_fitness_margin=fitness_margin,
        distinct_candidate_score_margin=score_margin,
        candidate_diagnostics=serializable_diagnostics,
    )


def relocalization_result_to_dict(result: RelocalizationResult) -> dict[str, Any]:
    return {
        "ok": bool(result.ok),
        "transform": result.transform.astype(float).tolist(),
        "fitness": float(result.fitness),
        "inlier_rmse": float(result.inlier_rmse),
        "source_points": int(result.source_points),
        "target_points": int(result.target_points),
        "source_down_points": int(result.source_down_points),
        "target_down_points": int(result.target_down_points),
        "ransac_fitness": float(result.ransac_fitness),
        "ransac_rmse": None if math.isnan(result.ransac_rmse) else float(result.ransac_rmse),
        "reason": result.reason,
        "elapsed_sec": float(result.elapsed_sec),
        "inlier_points": int(result.inlier_points),
        "inlier_xy_span_m": [float(value) for value in result.inlier_xy_span_m],
        "inlier_xy_sectors": int(result.inlier_xy_sectors),
        "distinct_candidate_count": int(result.distinct_candidate_count),
        "distinct_candidate_fitness_margin": result.distinct_candidate_fitness_margin,
        "distinct_candidate_score_margin": result.distinct_candidate_score_margin,
        "candidate_diagnostics": result.candidate_diagnostics,
    }


def evaluate_fixed_alignment(
    *,
    source_points: np.ndarray,
    target_points: np.ndarray,
    transform: np.ndarray,
    threshold: float,
    min_fitness: float,
    max_rmse: float,
    min_inlier_points: int = 0,
    min_inlier_xy_span_m: float = 0.0,
    min_inlier_xy_sectors: int = 0,
) -> AlignmentEvaluation:
    import open3d as o3d

    source_points = np.asarray(source_points, dtype=np.float64).reshape((-1, 3))
    target_points = np.asarray(target_points, dtype=np.float64).reshape((-1, 3))
    source_valid = np.isfinite(source_points).all(axis=1)
    target_valid = np.isfinite(target_points).all(axis=1)
    source_points = source_points[source_valid]
    target_points = target_points[target_valid]
    if len(source_points) < 20 or len(target_points) < 20:
        return AlignmentEvaluation(
            False,
            0.0,
            float("inf"),
            len(source_points),
            len(target_points),
            float(threshold),
            reason="not_enough_points",
        )
    transformed = transform_points(source_points, transform)
    source = make_o3d_cloud(transformed)
    target = make_o3d_cloud(target_points)
    distances = np.asarray(source.compute_point_cloud_distance(target), dtype=np.float64)
    if distances.size == 0:
        return AlignmentEvaluation(
            False,
            0.0,
            float("inf"),
            len(source_points),
            len(target_points),
            float(threshold),
            reason="empty_distance_set",
        )
    inliers = distances <= float(threshold)
    inlier_points = transformed[inliers]
    if len(inlier_points):
        span = np.ptp(inlier_points[:, :2], axis=0)
        center = np.median(inlier_points[:, :2], axis=0)
        relative = inlier_points[:, :2] - center
        sector_ids = (
            (relative[:, 0] >= 0.0).astype(np.int8)
            + 2 * (relative[:, 1] >= 0.0).astype(np.int8)
        )
        sectors = int(np.unique(sector_ids).size)
        span_xy = (float(span[0]), float(span[1]))
    else:
        sectors = 0
        span_xy = (0.0, 0.0)
    fitness = float(np.mean(inliers))
    rmse = float(np.sqrt(np.mean(np.square(distances[inliers])))) if np.any(inliers) else float("inf")
    quality_ok = fitness >= float(min_fitness) and rmse <= float(max_rmse)
    spatial_ok = (
        int(len(inlier_points)) >= int(min_inlier_points)
        and min(span_xy) >= float(min_inlier_xy_span_m)
        and sectors >= int(min_inlier_xy_sectors)
    )
    ok = bool(quality_ok and spatial_ok)
    reason = "ok" if ok else "quality_gate_failed" if not quality_ok else "spatial_support_gate_failed"
    return AlignmentEvaluation(
        ok,
        fitness,
        rmse,
        len(source_points),
        len(target_points),
        float(threshold),
        inlier_points=int(len(inlier_points)),
        inlier_xy_span_m=span_xy,
        inlier_xy_sectors=sectors,
        reason=reason,
    )


def alignment_evaluation_to_dict(evaluation: AlignmentEvaluation) -> dict[str, Any]:
    return {
        "ok": bool(evaluation.ok),
        "fitness": float(evaluation.fitness),
        "inlier_rmse": float(evaluation.inlier_rmse),
        "source_points": int(evaluation.source_points),
        "target_points": int(evaluation.target_points),
        "threshold": float(evaluation.threshold),
        "inlier_points": int(evaluation.inlier_points),
        "inlier_xy_span_m": [float(value) for value in evaluation.inlier_xy_span_m],
        "inlier_xy_sectors": int(evaluation.inlier_xy_sectors),
        "reason": evaluation.reason,
    }


def save_relocalization_debug(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
