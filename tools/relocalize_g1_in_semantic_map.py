#!/usr/bin/env python3
"""Estimate map_from_odom by registering current RGB-D keyframes to a saved DREAM map."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.relocalization import (  # noqa: E402
    RelocalizationConfig,
    build_rgbd_cloud_in_odom,
    load_semantic_map_cloud,
    relocalization_result_to_dict,
    relocalize_pointcloud,
)


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def pose_matrix(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = xyz
    return mat


def xyt_to_pose(text: str) -> np.ndarray:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected x,y,yaw_deg, got {text!r}")
    return pose_matrix(
        np.array([float(parts[0]), float(parts[1]), 0.0], dtype=np.float64),
        rpy_matrix(np.array([0.0, 0.0, math.radians(float(parts[2]))], dtype=np.float64)),
    )


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def cfg_get(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def matrix_from_config(config: dict[str, Any]) -> np.ndarray:
    raw = cfg_get(config, "extrinsics.base_to_camera.matrix")
    if raw is not None:
        return np.asarray(raw, dtype=np.float64).reshape(4, 4)
    xyz = np.asarray(cfg_get(config, "extrinsics.base_to_camera.xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
    rpy_deg = np.asarray(cfg_get(config, "extrinsics.base_to_camera.rpy_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
    return pose_matrix(xyz, rpy_matrix(np.deg2rad(rpy_deg)))


def select_frame_ids(run_dir: Path, start: int, stride: int, max_frames: int) -> list[int]:
    ids: list[int] = []
    rgb_dir = run_dir / "rgb"
    for path in sorted(rgb_dir.glob("*.png")):
        obs_id = int(path.stem)
        if obs_id < start:
            continue
        if (obs_id - start) % max(1, stride) != 0:
            continue
        ids.append(obs_id)
        if max_frames > 0 and len(ids) >= max_frames:
            break
    return ids


def load_frames(run_dir: Path, frame_ids: list[int], *, map_from_fake_odom: np.ndarray | None, t_base_camera: np.ndarray) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    fake_odom_from_map = None if map_from_fake_odom is None else np.linalg.inv(map_from_fake_odom)
    for obs_id in frame_ids:
        stem = f"{obs_id:06d}"
        rgb_bgr = cv2.imread(str(run_dir / "rgb" / f"{stem}.png"), cv2.IMREAD_COLOR)
        depth_raw = cv2.imread(str(run_dir / "depth" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if rgb_bgr is None or depth_raw is None:
            continue
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        depth = depth_raw.astype(np.float32) / 1000.0
        k = np.load(run_dir / "intrinsics" / f"{stem}.npy")
        base_pose_map = np.load(run_dir / "base_pose" / f"{stem}.npy").astype(np.float64)
        base_pose = base_pose_map if fake_odom_from_map is None else fake_odom_from_map @ base_pose_map
        frames.append(
            {
                "obs_id": obs_id,
                "rgb": rgb,
                "depth": depth,
                "k": k,
                "base_pose": base_pose,
                "camera_pose": base_pose @ t_base_camera,
            }
        )
    return frames


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None, max_points: int = 200000) -> None:
    points = np.asarray(points).reshape((-1, 3))
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(9)
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]
    if colors is None:
        colors = np.full((points.shape[0], 3), 220, dtype=np.uint8)
    else:
        colors = np.asarray(colors).reshape((-1, 3))
        if colors.max(initial=0.0) <= 1.0:
            colors = colors * 255.0
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {points.shape[0]}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for p, c in zip(points, colors):
            handle.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, help="Saved DREAM semantic_map.pkl.")
    parser.add_argument("--run-dir", required=True, help="G1 live mapping run containing rgb/depth/intrinsics/base_pose.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "robots" / "g1_real.yaml"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--simulate-map-from-odom", default="", help="Optional x,y,yaw_deg transform to apply as ground truth.")
    parser.add_argument("--voxel-size", type=float, default=0.12)
    parser.add_argument("--max-map-points", type=int, default=250000)
    parser.add_argument("--max-source-points", type=int, default=160000)
    parser.add_argument("--min-fitness", type=float, default=0.12)
    parser.add_argument("--max-rmse", type=float, default=0.35)
    parser.add_argument("--min-inlier-points", type=int, default=300)
    parser.add_argument("--min-inlier-xy-span-m", type=float, default=0.65)
    parser.add_argument("--min-inlier-xy-sectors", type=int, default=3)
    parser.add_argument("--min-distinct-candidate-fitness-margin", type=float, default=0.04)
    parser.add_argument("--min-distinct-candidate-score-margin", type=float, default=0.03)
    parser.add_argument(
        "--planar-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Constrain the G1 map transform to gravity-aligned SE(2) (default: enabled).",
    )
    parser.add_argument("--use-occupancy-search", action="store_true", help="Enable slower 2D occupancy template search before ICP.")
    parser.add_argument("--no-debug-ply", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(Path(args.config).expanduser().resolve())
    t_base_camera = matrix_from_config(config)
    simulated_transform = xyt_to_pose(args.simulate_map_from_odom) if args.simulate_map_from_odom else None
    frame_ids = select_frame_ids(run_dir, args.start_frame, args.frame_stride, args.max_frames)
    frames = load_frames(run_dir, frame_ids, map_from_fake_odom=simulated_transform, t_base_camera=t_base_camera)
    relocalization_config = RelocalizationConfig(
        voxel_size=float(args.voxel_size),
        max_map_points=int(args.max_map_points),
        max_source_points=int(args.max_source_points),
        min_fitness=float(args.min_fitness),
        max_rmse=float(args.max_rmse),
        use_occupancy_candidates=bool(args.use_occupancy_search),
        planar_transform_only=bool(args.planar_only),
        min_inlier_points=int(args.min_inlier_points),
        min_inlier_xy_span_m=float(args.min_inlier_xy_span_m),
        min_inlier_xy_sectors=int(args.min_inlier_xy_sectors),
        min_distinct_candidate_fitness_margin=float(
            args.min_distinct_candidate_fitness_margin
        ),
        min_distinct_candidate_score_margin=float(
            args.min_distinct_candidate_score_margin
        ),
    )
    target_points, target_colors = load_semantic_map_cloud(args.map, max_points=relocalization_config.max_map_points)
    source_points, source_colors = build_rgbd_cloud_in_odom(frames, t_base_camera=t_base_camera, config=relocalization_config)
    result = relocalize_pointcloud(
        source_points=source_points,
        source_colors=source_colors,
        target_points=target_points,
        target_colors=target_colors,
        config=relocalization_config,
    )
    result_payload = relocalization_result_to_dict(result)
    if simulated_transform is not None:
        delta = np.linalg.inv(simulated_transform) @ result.transform
        result_payload["simulated_map_from_odom"] = simulated_transform.astype(float).tolist()
        result_payload["error_vs_simulated"] = {
            "translation_m": float(np.linalg.norm(result.transform[:3, 3] - simulated_transform[:3, 3])),
            "delta_transform": delta.astype(float).tolist(),
        }
    payload = {
        "map": str(Path(args.map).expanduser().resolve()),
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "frame_ids": frame_ids,
        "used_frame_count": len(frames),
        "config": vars(args),
        "result": result_payload,
    }
    (output_dir / "relocalization_result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not args.no_debug_ply:
        write_ply(output_dir / "source_odom_cloud.ply", source_points, source_colors)
        write_ply(output_dir / "target_map_cloud_sample.ply", target_points, target_colors)
        transformed = source_points @ result.transform[:3, :3].T + result.transform[:3, 3]
        write_ply(output_dir / "source_aligned_to_map.ply", transformed, source_colors)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
