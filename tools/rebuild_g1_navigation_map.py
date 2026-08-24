#!/usr/bin/env python3
"""Re-rasterize a saved DREAM semantic map at a genuine grid resolution."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.mapping.voxel.voxel import SparseVoxelMap  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-map", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--grid-resolution", type=float, default=0.05)
    parser.add_argument("--voxel-resolution", type=float, default=0.05)
    parser.add_argument("--ground-max-height", type=float, default=0.12)
    parser.add_argument("--obs-min-height", type=float, default=0.18)
    parser.add_argument("--obs-max-height", type=float, default=1.80)
    parser.add_argument("--obs-min-density", type=float, default=3.0)
    parser.add_argument("--pad-obstacles-m", type=float, default=0.20)
    parser.add_argument("--visited-radius-m", type=float, default=0.80)
    parser.add_argument("--crop-padding-m", type=float, default=2.0)
    parser.add_argument("--reference-nav-json", default="")
    parser.add_argument("--reference-task-yaml", default="")
    parser.add_argument("--preview-scale", type=int, default=3)
    return parser.parse_args()


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def load_saved_map(path: Path, voxel_map: SparseVoxelMap) -> tuple[list[Any], int]:
    with path.open("rb") as handle:
        data = pickle.load(handle)
    memory = voxel_map.semantic_memory
    memory._points = data["combined_xyz"].to(voxel_map.device)
    memory._features = data["combined_feats"].to(voxel_map.device)
    memory._weights = data["combined_weights"].to(voxel_map.device)
    memory._rgb = data["combined_rgb"].to(voxel_map.device)
    memory._obs_counts = data["obs_id"].to(voxel_map.device)
    memory._mins = memory._points.min(dim=0).values
    memory._maxs = memory._points.max(dim=0).values
    memory.obs_count = int(memory._obs_counts.max().item()) if memory._obs_counts.numel() else 0
    voxel_map._seq = memory.obs_count + 1
    base_poses = list(data.get("base_poses") or [])
    restored = 0
    for pose in base_poses:
        array = pose.detach().cpu().numpy() if hasattr(pose, "detach") else np.asarray(pose)
        if array.shape == (4, 4):
            xyt = torch.tensor([float(array[0, 3]), float(array[1, 3]), 0.0], device=voxel_map.map_2d_device)
        elif array.size >= 2:
            xyt = torch.tensor([float(array.flat[0]), float(array.flat[1]), 0.0], device=voxel_map.map_2d_device)
        else:
            continue
        try:
            voxel_map._update_visited(xyt)
            restored += 1
        except AssertionError:
            continue
    voxel_map._stale_2d = True
    voxel_map._2d_last_updated = -1
    return base_poses, restored


def crop_for_active(active: np.ndarray, padding_cells: int) -> tuple[slice, slice]:
    rows, cols = np.where(active)
    if rows.size == 0:
        raise ValueError("semantic map produced no explored or occupied cells")
    row0 = max(0, int(rows.min()) - padding_cells)
    row1 = min(active.shape[0], int(rows.max()) + padding_cells + 1)
    col0 = max(0, int(cols.min()) - padding_cells)
    col1 = min(active.shape[1], int(cols.max()) + padding_cells + 1)
    return slice(row0, row1), slice(col0, col1)


def world_to_pixel(x: float, y: float, origin_xy: tuple[float, float], resolution: float, height: int) -> tuple[int, int]:
    col = int(round((x - origin_xy[0]) / resolution))
    row_from_bottom = int(round((y - origin_xy[1]) / resolution))
    return col, height - 1 - row_from_bottom


def reference_poses(args: argparse.Namespace) -> tuple[list[float] | None, list[float] | None]:
    robot = None
    goal = None
    if args.reference_nav_json:
        payload = json.loads(Path(args.reference_nav_json).expanduser().read_text(encoding="utf-8"))
        value = payload.get("robot_xyt")
        if isinstance(value, list) and len(value) >= 3:
            robot = [float(value[0]), float(value[1]), float(value[2])]
    if args.reference_task_yaml:
        payload = yaml.safe_load(Path(args.reference_task_yaml).expanduser().read_text(encoding="utf-8")) or {}
        value = (payload.get("goal") or {}).get("pose_xyt_rad")
        if isinstance(value, list) and len(value) >= 3:
            goal = [float(value[0]), float(value[1]), float(value[2])]
    return robot, goal


def validate_reference_poses(
    image: np.ndarray,
    robot: list[float] | None,
    goal: list[float] | None,
    origin_xy: tuple[float, float],
    resolution: float,
) -> dict[str, Any]:
    free = image == 254
    _count, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * float(resolution)

    def describe(pose: list[float] | None) -> dict[str, Any] | None:
        if pose is None:
            return None
        col, row = world_to_pixel(pose[0], pose[1], origin_xy, resolution, image.shape[0])
        in_bounds = 0 <= row < image.shape[0] and 0 <= col < image.shape[1]
        return {
            "pixel_row_col": [row, col],
            "in_bounds": in_bounds,
            "cell_value": int(image[row, col]) if in_bounds else None,
            "is_free": bool(in_bounds and free[row, col]),
            "free_component": int(labels[row, col]) if in_bounds and free[row, col] else 0,
            "clearance_to_nonfree_m": float(clearance[row, col]) if in_bounds and free[row, col] else 0.0,
        }

    start = describe(robot)
    target = describe(goal)
    same_component = bool(
        start
        and target
        and start["is_free"]
        and target["is_free"]
        and start["free_component"] == target["free_component"]
    )
    return {"start": start, "goal": target, "same_free_component": same_component}


def main() -> None:
    args = parse_args()
    source = Path(args.semantic_map).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel_map = SparseVoxelMap(
        voxel_resolution=float(args.voxel_resolution),
        grid_resolution=float(args.grid_resolution),
        ground_max_height=float(args.ground_max_height),
        obs_min_height=float(args.obs_min_height),
        obs_max_height=float(args.obs_max_height),
        obs_min_density=float(args.obs_min_density),
        pad_obstacles=float(args.pad_obstacles_m),
        local_radius=float(args.visited_radius_m),
        encoder=None,
        map_2d_device="cpu",
        device="cpu",
        with_mllm_grounding=False,
        with_mllm_verify=False,
        log=str(output_dir / "map_debug"),
    )
    base_poses, restored_poses = load_saved_map(source, voxel_map)
    obstacles_t, explored_t = voxel_map.get_2d_map()
    obstacles = obstacles_t.detach().cpu().numpy().astype(bool)
    explored = explored_t.detach().cpu().numpy().astype(bool)
    # SparseVoxelMap adds a 30-cell guard wall at the full 1024-grid boundary.
    # It is a planning implementation detail, not a measured obstacle, and must
    # not force the exported crop to include the entire empty canvas.
    obstacles_for_export = obstacles.copy()
    guard = min(30, obstacles_for_export.shape[0] // 4, obstacles_for_export.shape[1] // 4)
    if guard > 0:
        obstacles_for_export[:guard, :] = False
        obstacles_for_export[-guard:, :] = False
        obstacles_for_export[:, :guard] = False
        obstacles_for_export[:, -guard:] = False
    active = obstacles_for_export | explored
    padding_cells = int(math.ceil(float(args.crop_padding_m) / float(args.grid_resolution)))
    row_slice, col_slice = crop_for_active(active, padding_cells)
    obs_crop = obstacles_for_export[row_slice, col_slice]
    explored_crop = explored[row_slice, col_slice]
    free_crop = explored_crop & ~obs_crop
    occupancy = np.full(free_crop.shape, 205, dtype=np.uint8)
    occupancy[free_crop] = 254
    occupancy[obs_crop] = 0
    image = np.flipud(occupancy.T)

    grid_origin = voxel_map.grid_origin.detach().cpu().numpy()
    origin_xy = (
        (float(row_slice.start) - float(grid_origin[0])) * float(args.grid_resolution),
        (float(col_slice.start) - float(grid_origin[1])) * float(args.grid_resolution),
    )
    pgm_path = output_dir / "map.pgm"
    yaml_path = output_dir / "map.yaml"
    png_path = output_dir / "map.png"
    overlay_path = output_dir / "map_reference_overlay.png"
    cv2.imwrite(str(pgm_path), image)
    cv2.imwrite(str(png_path), image)
    map_yaml = {
        "image": "map.pgm",
        "mode": "trinary",
        "resolution": float(args.grid_resolution),
        "origin": [origin_xy[0], origin_xy[1], 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    atomic_text(yaml_path, yaml.safe_dump(map_yaml, sort_keys=False, allow_unicode=True))

    preview_scale = max(1, int(args.preview_scale))
    preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    robot, goal = reference_poses(args)
    if robot:
        pixel = world_to_pixel(robot[0], robot[1], origin_xy, float(args.grid_resolution), image.shape[0])
        cv2.circle(preview, pixel, 4, (255, 220, 0), -1)
        tip = (int(pixel[0] + 10 * math.cos(robot[2])), int(pixel[1] - 10 * math.sin(robot[2])))
        cv2.line(preview, pixel, tip, (255, 220, 0), 2)
    if goal:
        pixel = world_to_pixel(goal[0], goal[1], origin_xy, float(args.grid_resolution), image.shape[0])
        cv2.drawMarker(preview, pixel, (0, 0, 255), cv2.MARKER_STAR, 12, 2)
    if preview_scale > 1:
        preview = cv2.resize(preview, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(overlay_path), preview)
    reference_validation = validate_reference_poses(
        image,
        robot,
        goal,
        origin_xy,
        float(args.grid_resolution),
    )

    report = {
        "schema_version": "g1_dream_native_navigation_map/v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_semantic_map": str(source),
        "source_base_pose_count": len(base_poses),
        "restored_visited_pose_count": restored_poses,
        "grid_resolution_m": float(args.grid_resolution),
        "export_scale": 1,
        "is_native_resolution": True,
        "width_pixels": int(image.shape[1]),
        "height_pixels": int(image.shape[0]),
        "width_m": float(image.shape[1] * args.grid_resolution),
        "height_m": float(image.shape[0] * args.grid_resolution),
        "origin_xy_m": list(origin_xy),
        "cell_counts": {
            "free": int(np.count_nonzero(image == 254)),
            "occupied": int(np.count_nonzero(image == 0)),
            "unknown": int(np.count_nonzero(image == 205)),
        },
        "physical_parameters": {
            "obstacle_padding_m": float(args.pad_obstacles_m),
            "visited_radius_m": float(args.visited_radius_m),
            "ground_max_height_m": float(args.ground_max_height),
            "obstacle_height_range_m": [float(args.obs_min_height), float(args.obs_max_height)],
        },
        "reference_robot_xyt": robot,
        "reference_goal_xyt": goal,
        "reference_validation": reference_validation,
        "paths": {"yaml": str(yaml_path), "pgm": str(pgm_path), "png": str(png_path), "overlay": str(overlay_path)},
        "note": "Preview scaling is display-only. map.pgm remains a genuine native-resolution occupancy grid.",
    }
    atomic_text(output_dir / "rebuild_report.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
