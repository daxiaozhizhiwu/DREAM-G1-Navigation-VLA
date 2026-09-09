#!/usr/bin/env python3
"""Export OmniGibson RGB-D observations into DREAM service-side format.

The output layout matches tools/run_office_service_side_mapping.py:

    output_dir/
      frames.json
      summary.json
      cameras.json
      rgb/000000.png
      depth_pro_results/000000_depth.png
      intrinsics/000000.npy
      camera_pose/000000.npy
      world_to_camera/000000.npy

This is a simulation adapter for early DREAM perception testing. It can either
sample free camera viewpoints on the scene traversability map, or load an
OmniGibson robot and drive the RGB-D camera from a robot trajectory. It captures
RGB and linear depth from an OmniGibson VisionSensor, converts the camera pose
to an OpenCV camera convention, and writes a DREAM-compatible offline dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from itertools import chain
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.object_states import Open
from omnigibson.utils.constants import STRUCTURE_CATEGORIES

from simulation_navigation_control import (
    NavigationProgressMonitor,
    SensorRouteDeviationError,
    command_target_id,
    navigation_arrival_decision,
    navigation_arrival_policy,
    select_initial_traversable_cell,
    sensor_route_step_target,
    should_preempt_navigation_command,
)
from dream.simulation.dynamic_schedule import (
    RESTING_ORIENTATION_CANDIDATES,
    STORAGE_POSITION,
    apply_state_event,
    build_surface_placement_manifest,
    initial_states,
    load_dynamic_schedule,
    object_configs,
    require_valid_surface_placement_manifest,
    resolve_surface_position,
    resting_orientation_mode,
    select_resting_orientation,
)
from dream.simulation.rgbd_frame_guard import camera_pose_delta, evaluate_stale_rgbd_frame
from dream.simulation.inspection_capture import (
    active_inspection_attempt_to_capture,
    build_support_view_contract,
    inspection_support_focus,
    offset_camera_look_target,
    ordered_camera_sweep_offsets,
    parse_camera_sweep_offsets_degrees,
    parse_class_depth_consistency_ratios,
    parse_class_projected_area_ratios,
    select_best_inspection_camera_candidate,
)
from dream.navigation.executor_projection import (
    decide_executor_projection,
    resolve_route_projection_execution,
)
from dream.navigation.viewpoint import (
    parse_inspection_support_focus_classes,
    parse_inspection_support_focus_height_offsets,
)


DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "behavior_hotel_suite_large_capture"
)

SUPPORTED_ROBOT_MODELS = {"fetch", "freight", "husky", "locobot", "turtlebot"}
ROBOT_TRAJECTORY_MODES = {"robot_path", "robot_explore", "dream_frontier"}


def install_scan_sensor_usd_guard() -> None:
    """Bridge OmniGibson 3.8 ScanSensor to Isaac Sim 5.1's USD edit guard."""
    from omnigibson.sensors.scan_sensor import ScanSensor

    if getattr(ScanSensor._load, "_dream_usd_guard", False):
        return
    original_load = ScanSensor._load

    def guarded_load(sensor: Any) -> Any:
        with og.sim.editing_usd():
            return original_load(sensor)

    guarded_load._dream_usd_guard = True  # type: ignore[attr-defined]
    ScanSensor._load = guarded_load


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def as_jsonable(value: Any) -> Any:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def configure_renderer_anti_aliasing(mode: str) -> dict[str, Any]:
    """Use a spatial AA mode for discontinuous autonomous camera poses."""

    import carb

    normalized = str(mode or "fxaa").strip().lower()
    modes = {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "rtxaa": 4}
    if normalized not in modes:
        raise ValueError(f"unsupported anti-aliasing mode: {mode}")
    settings = carb.settings.get_settings()
    previous = settings.get("/rtx/post/aa/op")
    value = modes[normalized]
    settings.set("/rtx/post/aa/op", value)
    settings.set("/rtx-defaults/post/aa/op", value)
    return {
        "mode": normalized,
        "code": value,
        "previous_code": previous,
        "reason": (
            "spatial_fxaa_avoids_temporal_history_ghosting_after_discontinuous_pose_updates"
            if normalized == "fxaa"
            else "explicit_experiment_renderer_setting"
        ),
    }


def initialize_scene_doors_open(env: Any, *, enabled: bool, seed: int) -> dict[str, Any]:
    """Open every openable scene door before sensor-only exploration starts.

    This is benchmark environment initialization, analogous to choosing an
    episode whose accessible rooms have open doors. Door identities and states
    are never exposed to the mapper or exploration policy.
    """

    report: dict[str, Any] = {
        "enabled": bool(enabled),
        "policy": "open_all_openable_scene_doors" if enabled else "preserve_scene_defaults",
        "algorithm_input": False,
        "ground_truth_semantics_used_by_algorithm": False,
        "doors": [],
    }
    if not enabled:
        return report

    random.seed(int(seed))
    th.manual_seed(int(seed))
    for obj in sorted(env.scene.objects, key=lambda candidate: str(candidate.name)):
        if str(getattr(obj, "category", "")).strip().lower() != "door":
            continue
        record: dict[str, Any] = {
            "name": str(obj.name),
            "category": "door",
            "open_state_available": Open in obj.states,
        }
        if Open not in obj.states:
            record.update({"success": False, "reason": "open_state_unavailable"})
            report["doors"].append(record)
            continue
        state = obj.states[Open]
        record["before_open"] = bool(state.get_value())
        record["setter_success"] = bool(state.set_value(True, fully=True))
        record["after_open"] = bool(state.get_value())
        record["success"] = bool(record["setter_success"] and record["after_open"])
        report["doors"].append(record)

    report["door_count"] = len(report["doors"])
    report["opened_count"] = sum(bool(item.get("success")) for item in report["doors"])
    report["all_openable_doors_opened"] = all(
        bool(item.get("success"))
        for item in report["doors"]
        if bool(item.get("open_state_available"))
    )
    return report


def look_at_quat_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return xyzw quaternion for an Omniverse/OpenGL-style camera.

    Omni cameras look along local -Z with local +Y as image up. DREAM's mapping
    later consumes an OpenCV-style camera pose; that conversion is handled by
    camera_pose_opengl_to_opencv().
    """
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - position
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        forward = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        forward = forward / norm

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    z_axis = -forward
    x_axis = np.cross(forward, world_up)
    x_axis = x_axis / max(np.linalg.norm(x_axis), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(np.linalg.norm(y_axis), 1e-8)

    rot = np.stack([x_axis, y_axis, z_axis], axis=1)
    return Rotation.from_matrix(rot).as_quat().astype(np.float32)


def yaw_quat_opengl(position: np.ndarray, yaw: float, pitch_deg: float) -> np.ndarray:
    direction = np.array([math.cos(yaw), math.sin(yaw), math.tan(math.radians(pitch_deg))])
    target = np.asarray(position, dtype=np.float64) + direction
    return look_at_quat_opengl(position, target)


def camera_pose_opengl_to_opencv(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    """Convert Omni/OpenGL camera pose to DREAM/OpenCV camera-to-world pose."""
    t_world_gl = np.eye(4, dtype=np.float64)
    t_world_gl[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix()
    t_world_gl[:3, 3] = np.asarray(position, dtype=np.float64)

    # OpenGL camera frame: x right, y up, -z forward.
    # OpenCV/DREAM frame: x right, y down, +z forward.
    gl_from_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    return (t_world_gl @ gl_from_cv).astype(np.float32)


def make_cfg(
    scene: str,
    image_height: int,
    image_width: int,
    quick_load: bool,
    *,
    trajectory_mode: str,
    robot_model: str,
    modalities: list[str] | None = None,
    enable_lidar: bool = False,
    lidar_height: float = 0.42,
    lidar_min_range: float = 0.10,
    lidar_max_range: float = 12.0,
    lidar_horizontal_resolution_deg: float = 0.5,
    visual_robot_usd: str | None = None,
    dynamic_objects: list[dict[str, Any]] | None = None,
    trav_map_with_objects: bool = True,
) -> dict[str, Any]:
    sensor_modalities = list(modalities or ["rgb", "depth_linear"])
    scene_cfg: dict[str, Any] = {
        "type": "InteractiveTraversableScene",
        "scene_model": scene,
        "trav_map_resolution": 0.1,
        "trav_map_with_objects": bool(trav_map_with_objects),
    }
    if quick_load:
        scene_cfg["load_object_categories"] = list(STRUCTURE_CATEGORIES)

    external_sensors: list[dict[str, Any]] = [
        {
            "sensor_type": "VisionSensor",
            "name": "dream_cam",
            "modalities": sensor_modalities,
            "sensor_kwargs": {
                "image_height": image_height,
                "image_width": image_width,
            },
            "position": [0.0, 0.0, 1.4],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "pose_frame": "world",
            "include_in_obs": False,
        }
    ]
    if enable_lidar:
        external_sensors.append(
            {
                "sensor_type": "ScanSensor",
                "name": "dream_lidar",
                "modalities": ["scan"],
                "sensor_kwargs": {
                    "min_range": lidar_min_range,
                    "max_range": lidar_max_range,
                    "horizontal_fov": 360.0,
                    "vertical_fov": 1.0,
                    "horizontal_resolution": lidar_horizontal_resolution_deg,
                    "vertical_resolution": 1.0,
                    "rotation_rate": 0.0,
                    "draw_points": False,
                    "draw_lines": False,
                },
                "position": [0.0, 0.0, lidar_height],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "pose_frame": "world",
                "include_in_obs": False,
            }
        )

    cfg: dict[str, Any] = {
        "env": {
            "external_sensors": external_sensors
        },
        "render": {
            "viewer_width": image_width,
            "viewer_height": image_height,
        },
        "scene": scene_cfg,
    }
    scene_objects = list(dynamic_objects or [])
    if visual_robot_usd:
        scene_objects.append(
            {
                "type": "USDObject",
                "name": "dream_s2_lansi_visual",
                "category": "robot_visualization",
                "usd_path": visual_robot_usd,
                "visual_only": True,
                "fixed_base": True,
                "include_default_states": False,
                "position": [0.0, 0.0, 100.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
            }
        )
    if scene_objects:
        cfg["objects"] = scene_objects

    if trajectory_mode in ROBOT_TRAJECTORY_MODES:
        cfg["robots"] = [
            {
                "model": robot_model.lower(),
                "obs_modalities": [],
                "action_type": "continuous",
                "action_normalize": True,
                "self_collision": False,
                # Keep the robot away from dense scene geometry during initial
                # asset loading. It is moved to the first sampled trajectory
                # pose before settling and capture.
                "position": [0.0, 0.0, 100.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "pose_frame": "world",
            }
        ]

    return cfg


def lidar_pose_from_base(base_position: np.ndarray, base_yaw: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(base_position, dtype=np.float32).copy()
    position[2] += float(height)
    return position, yaw_quat_base(base_yaw)


def sample_viewpoints(
    scene: Any,
    num_frames: int,
    camera_height: float,
    seed: int,
    look_mode: str,
    pitch_deg: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    raw_positions = []
    for _ in range(num_frames):
        _, point = scene.get_random_point(floor=0)
        point_np = as_numpy(point).astype(np.float64)
        point_np[2] += camera_height
        raw_positions.append(point_np)

    if raw_positions:
        center = np.mean(np.stack(raw_positions, axis=0), axis=0)
    else:
        center = np.array([0.0, 0.0, camera_height], dtype=np.float64)
    center[2] = camera_height

    viewpoints = []
    for idx, pos in enumerate(raw_positions):
        if look_mode == "center":
            target = center.copy()
            target[2] = pos[2] + math.tan(math.radians(pitch_deg)) * np.linalg.norm(target[:2] - pos[:2])
            quat = look_at_quat_opengl(pos, target)
        elif look_mode == "random":
            quat = yaw_quat_opengl(pos, float(rng.uniform(-math.pi, math.pi)), pitch_deg)
        else:
            if idx % 2 == 0:
                target = center.copy()
                target[2] = pos[2] + math.tan(math.radians(pitch_deg)) * np.linalg.norm(target[:2] - pos[:2])
                quat = look_at_quat_opengl(pos, target)
            else:
                quat = yaw_quat_opengl(pos, float(rng.uniform(-math.pi, math.pi)), pitch_deg)
        viewpoints.append((pos.astype(np.float32), quat.astype(np.float32)))
    return viewpoints


def matrix_from_pose(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix().astype(np.float32)
    pose[:3, 3] = np.asarray(position, dtype=np.float32)
    return pose


def yaw_quat_base(yaw: float) -> np.ndarray:
    return Rotation.from_euler("z", yaw).as_quat().astype(np.float32)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def robot_camera_pose_from_base(
    base_position: np.ndarray,
    base_yaw: float,
    *,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_quat = yaw_quat_base(base_yaw)
    base_rot = Rotation.from_quat(base_quat).as_matrix().astype(np.float32)
    mount_offset = np.array(
        [camera_forward_offset, camera_lateral_offset, camera_height],
        dtype=np.float32,
    )
    camera_pos = np.asarray(base_position, dtype=np.float32) + base_rot @ mount_offset
    look_direction = base_rot @ np.array(
        [look_ahead, 0.0, math.tan(math.radians(pitch_deg)) * look_ahead],
        dtype=np.float32,
    )
    camera_quat = look_at_quat_opengl(camera_pos, camera_pos + look_direction)
    return camera_pos.astype(np.float32), camera_quat.astype(np.float32)


def resample_xy_path(path_xy: np.ndarray, num_frames: int) -> np.ndarray:
    if path_xy.shape[0] == 0:
        raise ValueError("Cannot resample an empty path.")
    if path_xy.shape[0] == 1 or num_frames <= 1:
        return np.repeat(path_xy[:1], max(num_frames, 1), axis=0)

    segment_lengths = np.linalg.norm(path_xy[1:] - path_xy[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-6:
        return np.repeat(path_xy[:1], num_frames, axis=0)

    samples = np.linspace(0.0, total, num_frames)
    resampled = []
    for sample in samples:
        idx = int(np.searchsorted(cumulative, sample, side="right") - 1)
        idx = min(max(idx, 0), len(segment_lengths) - 1)
        denom = max(float(segment_lengths[idx]), 1e-8)
        alpha = float(sample - cumulative[idx]) / denom
        point = (1.0 - alpha) * path_xy[idx] + alpha * path_xy[idx + 1]
        resampled.append(point)
    return np.stack(resampled, axis=0).astype(np.float32)


def sample_robot_path_viewpoints(
    scene: Any,
    robot: Any,
    num_frames: int,
    seed: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    min_path_distance: float,
    max_attempts: int,
) -> list[dict[str, Any]]:
    np.random.seed(seed)
    th.manual_seed(seed)

    best_path: np.ndarray | None = None
    best_distance = -1.0
    best_floor = 0
    best_start: np.ndarray | None = None
    best_goal: np.ndarray | None = None

    for _ in range(max_attempts):
        floor, start = scene.get_random_point(floor=0, robot=robot)
        _, goal = scene.get_random_point(floor=floor, reference_point=start, robot=robot)
        path, distance = scene.get_shortest_path(
            floor=floor,
            source_world=start[:2],
            target_world=goal[:2],
            entire_path=True,
            robot=robot,
        )
        if path is None or distance is None:
            continue
        distance_f = float(as_numpy(distance))
        path_np = as_numpy(path).astype(np.float32)
        if path_np.shape[0] >= 2 and distance_f > best_distance:
            best_path = path_np
            best_distance = distance_f
            best_floor = int(floor)
            best_start = as_numpy(start).astype(np.float32)
            best_goal = as_numpy(goal).astype(np.float32)
        if distance_f >= min_path_distance:
            break

    if best_path is None or best_start is None or best_goal is None:
        raise RuntimeError(
            "Failed to sample a traversable robot path. Try lowering "
            "--robot-min-path-distance or increasing --robot-path-attempts."
        )

    return robot_viewpoints_from_xy_path(
        path_xy=best_path,
        num_frames=num_frames,
        z=float(best_start[2]),
        floor=best_floor,
        camera_height=camera_height,
        camera_forward_offset=camera_forward_offset,
        camera_lateral_offset=camera_lateral_offset,
        look_ahead=look_ahead,
        pitch_deg=pitch_deg,
        path_distance=best_distance,
        path_start=best_start,
        path_goal=best_goal,
        trajectory_mode="robot_path",
    )


def robot_viewpoints_from_xy_path(
    path_xy: np.ndarray,
    num_frames: int,
    z: float,
    floor: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    path_distance: float,
    path_start: np.ndarray,
    path_goal: np.ndarray,
    trajectory_mode: str,
    exploration_goals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    xy_samples = resample_xy_path(path_xy.astype(np.float32), num_frames)
    viewpoints: list[dict[str, Any]] = []
    for idx, xy in enumerate(xy_samples):
        if idx < xy_samples.shape[0] - 1:
            direction = xy_samples[idx + 1] - xy
        elif idx > 0:
            direction = xy - xy_samples[idx - 1]
        else:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        yaw = float(math.atan2(float(direction[1]), float(direction[0])))

        base_pos = np.array([float(xy[0]), float(xy[1]), z], dtype=np.float32)
        base_quat = yaw_quat_base(yaw)
        camera_pos, camera_quat = robot_camera_pose_from_base(
            base_pos,
            yaw,
            camera_height=camera_height,
            camera_forward_offset=camera_forward_offset,
            camera_lateral_offset=camera_lateral_offset,
            look_ahead=look_ahead,
            pitch_deg=pitch_deg,
        )
        camera_pose_cv = camera_pose_opengl_to_opencv(camera_pos, camera_quat)
        base_pose = matrix_from_pose(base_pos, base_quat)
        camera_in_base = np.linalg.inv(base_pose) @ camera_pose_cv

        viewpoints.append(
            {
                "position": camera_pos.astype(np.float32),
                "orientation": camera_quat.astype(np.float32),
                "base_position": base_pos.astype(np.float32),
                "base_orientation": base_quat.astype(np.float32),
                "base_yaw": yaw,
                "base_pose": base_pose.astype(np.float32),
                "camera_in_base": camera_in_base.astype(np.float32),
                "path_index": idx,
                "floor": int(floor),
                "path_distance_m": float(path_distance),
                "path_start": path_start.astype(float).tolist(),
                "path_goal": path_goal.astype(float).tolist(),
                "trajectory_mode": trajectory_mode,
                "exploration_goals": exploration_goals or [],
            }
        )
    return viewpoints


def sample_robot_exploration_viewpoints(
    scene: Any,
    robot: Any,
    num_frames: int,
    seed: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    min_goal_distance: float,
    goal_candidates: int,
    max_goals: int,
    fallback_min_path_distance: float,
    fallback_max_attempts: int,
) -> list[dict[str, Any]]:
    """Build a coverage-oriented multi-goal robot path on the traversability map.

    This is a simulation-side autonomous sampler. It does not call DREAM's
    online RobotAgent yet; instead it chooses reachable goals that are far from
    already visited positions, links them with OmniGibson shortest paths, and
    resamples the chained path to the requested frame count.
    """
    np.random.seed(seed)
    th.manual_seed(seed)

    floor, start = scene.get_random_point(floor=0, robot=robot)
    start_np = as_numpy(start).astype(np.float32)
    current = start_np.copy()
    visited_xy = [start_np[:2].copy()]
    chained_path = [start_np[:2].copy()]
    total_distance = 0.0
    goals_meta: list[dict[str, Any]] = []

    for goal_id in range(max(1, int(max_goals))):
        best: dict[str, Any] | None = None
        current_th = th.tensor(current, dtype=th.float32)
        for _ in range(max(1, int(goal_candidates))):
            try:
                _, candidate = scene.get_random_point(
                    floor=floor,
                    reference_point=current_th,
                    robot=robot,
                )
                candidate_np = as_numpy(candidate).astype(np.float32)
                direct_distance = float(np.linalg.norm(candidate_np[:2] - current[:2]))
                if direct_distance < min_goal_distance:
                    continue
                path, distance = scene.get_shortest_path(
                    floor=floor,
                    source_world=current[:2],
                    target_world=candidate_np[:2],
                    entire_path=True,
                    robot=robot,
                )
            except Exception:
                continue
            if path is None or distance is None:
                continue

            path_np = as_numpy(path).astype(np.float32)
            if path_np.shape[0] < 2:
                continue
            distance_f = float(as_numpy(distance))
            nearest_visited = min(
                float(np.linalg.norm(candidate_np[:2] - visited))
                for visited in visited_xy
            )
            # Prefer goals that expand coverage; path length is a mild tie-break.
            score = nearest_visited + 0.25 * distance_f
            if best is None or score > float(best["score"]):
                best = {
                    "score": score,
                    "candidate": candidate_np,
                    "path": path_np,
                    "distance": distance_f,
                    "nearest_visited_distance": nearest_visited,
                    "direct_distance": direct_distance,
                }

        if best is None:
            break

        segment = best["path"]
        chained_path.extend([point.astype(np.float32) for point in segment[1:]])
        current = best["candidate"].copy()
        visited_xy.append(current[:2].copy())
        total_distance += float(best["distance"])
        goals_meta.append(
            {
                "goal_id": goal_id,
                "goal_position": current.astype(float).tolist(),
                "segment_distance_m": float(best["distance"]),
                "direct_distance_m": float(best["direct_distance"]),
                "nearest_visited_distance_m": float(best["nearest_visited_distance"]),
                "score": float(best["score"]),
            }
        )

    if len(chained_path) < 2:
        print(
            "[warn] robot_explore failed to build a multi-goal path; "
            "falling back to robot_path sampling."
        )
        return sample_robot_path_viewpoints(
            scene=scene,
            robot=robot,
            num_frames=num_frames,
            seed=seed,
            camera_height=camera_height,
            camera_forward_offset=camera_forward_offset,
            camera_lateral_offset=camera_lateral_offset,
            look_ahead=look_ahead,
            pitch_deg=pitch_deg,
            min_path_distance=fallback_min_path_distance,
            max_attempts=fallback_max_attempts,
        )

    path_np = np.stack(chained_path, axis=0).astype(np.float32)
    return robot_viewpoints_from_xy_path(
        path_xy=path_np,
        num_frames=num_frames,
        z=float(start_np[2]),
        floor=int(floor),
        camera_height=camera_height,
        camera_forward_offset=camera_forward_offset,
        camera_lateral_offset=camera_lateral_offset,
        look_ahead=look_ahead,
        pitch_deg=pitch_deg,
        path_distance=total_distance,
        path_start=start_np,
        path_goal=current,
        trajectory_mode="robot_explore",
        exploration_goals=goals_meta,
    )


def viewpoint_from_base(
    *,
    base_position: np.ndarray,
    base_yaw: float,
    floor: int,
    args: argparse.Namespace,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_position = np.asarray(base_position, dtype=np.float32).reshape(3)
    base_quat = yaw_quat_base(base_yaw)
    camera_position, camera_orientation = robot_camera_pose_from_base(
        base_position,
        base_yaw,
        camera_height=args.camera_height,
        camera_forward_offset=args.robot_camera_forward_offset,
        camera_lateral_offset=args.robot_camera_lateral_offset,
        look_ahead=args.robot_camera_look_ahead,
        pitch_deg=args.pitch_deg,
    )
    base_pose = matrix_from_pose(base_position, base_quat)
    camera_pose = camera_pose_opengl_to_opencv(camera_position, camera_orientation)
    payload = {
        "position": camera_position,
        "orientation": camera_orientation,
        "base_position": base_position,
        "base_orientation": base_quat,
        "base_yaw": float(base_yaw),
        "base_pose": base_pose,
        "camera_in_base": (np.linalg.inv(base_pose) @ camera_pose).astype(np.float32),
        "floor": int(floor),
        "trajectory_mode": "dream_frontier",
    }
    payload.update(metadata or {})
    return payload


def _point_along_path(path_xy: np.ndarray, distance_m: float) -> tuple[np.ndarray, float]:
    path_xy = np.asarray(path_xy, dtype=np.float32).reshape((-1, 2))
    if path_xy.shape[0] < 2:
        return path_xy[0], 0.0
    segment_lengths = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    target = min(max(float(distance_m), 0.0), float(cumulative[-1]))
    # Keep the robot on waypoints returned by the eroded traversability map.
    # Linear interpolation can cut a grid corner and place the next source in
    # an occupied footprint cell even though both segment endpoints are valid.
    waypoint = int(np.searchsorted(cumulative, target, side="right") - 1)
    waypoint = min(max(waypoint, 1), path_xy.shape[0] - 1)
    return path_xy[waypoint].astype(np.float32), float(cumulative[-1])


def _snap_goal_to_reachable_component(
    scene: Any,
    robot: Any,
    floor: int,
    source_xy: np.ndarray,
    requested_goal_xy: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a DREAM goal onto the source's eroded traversability component."""
    trav_map = th.clone(scene.trav_map.floor_map[floor])
    trav_map = scene.trav_map._erode_trav_map(trav_map, robot=robot)
    labels_count, labels_np = cv2.connectedComponents(
        trav_map.detach().cpu().numpy().astype(np.uint8), connectivity=4
    )
    labels = th.as_tensor(labels_np)
    source_map = scene.trav_map.world_to_map(source_xy).to(dtype=th.long)
    goal_map = scene.trav_map.world_to_map(requested_goal_xy).to(dtype=th.long)
    map_size = int(scene.trav_map.map_size)
    source_map = th.clamp(source_map, 0, map_size - 1)
    goal_map = th.clamp(goal_map, 0, map_size - 1)
    source_label = int(labels[source_map[0], source_map[1]].item())
    source_snap_distance = 0.0
    if source_label <= 0:
        traversable = th.nonzero(labels > 0, as_tuple=False)
        if traversable.numel() == 0:
            raise RuntimeError("eroded traversability map has no reachable cells")
        source_delta = traversable.to(dtype=th.float32) - source_map.to(dtype=th.float32)[None, :]
        source_map = traversable[int(th.argmin(th.sum(source_delta * source_delta, dim=1)).item())]
        source_label = int(labels[source_map[0], source_map[1]].item())
        recovered_source = scene.trav_map.map_to_world(source_map).detach().cpu().numpy().astype(np.float32)
        source_snap_distance = float(np.linalg.norm(recovered_source - source_xy))
    else:
        recovered_source = np.asarray(source_xy, dtype=np.float32)
    candidates = th.nonzero(labels == source_label, as_tuple=False)
    if candidates.numel() == 0:
        raise RuntimeError("source traversability component is empty")
    delta = candidates.to(dtype=th.float32) - goal_map.to(dtype=th.float32)[None, :]
    nearest_map = candidates[int(th.argmin(th.sum(delta * delta, dim=1)).item())]
    snapped_world = scene.trav_map.map_to_world(nearest_map).detach().cpu().numpy().astype(np.float32)
    snap_distance = float(np.linalg.norm(snapped_world - requested_goal_xy))
    return snapped_world, {
        "requested_goal_xy": requested_goal_xy.astype(float).tolist(),
        "executed_goal_xy": snapped_world.astype(float).tolist(),
        "goal_snap_distance_m": snap_distance,
        "source_component_label": source_label,
        "executed_source_xy": recovered_source.astype(float).tolist(),
        "source_snap_distance_m": source_snap_distance,
        "connected_components": int(labels_count - 1),
    }


def _select_initial_robot_pose(
    scene: Any,
    robot: Any,
    args: argparse.Namespace,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Choose a repeatable start in valid free space without using semantic GT."""

    floor, fallback = scene.get_random_point(floor=0, robot=robot)
    current = as_numpy(fallback).astype(np.float32)
    policy = str(args.initial_pose_policy)
    trav_map = th.clone(scene.trav_map.floor_map[floor])
    trav_map = scene.trav_map._erode_trav_map(trav_map, robot=robot)
    traversable = trav_map.detach().cpu().numpy().astype(bool)

    requested_xy: np.ndarray | None = None
    if str(args.initial_pose_xy).strip():
        values = [float(value.strip()) for value in str(args.initial_pose_xy).split(",")]
        if len(values) != 2:
            raise ValueError("--initial-pose-xy must be 'x,y'")
        requested_xy = np.asarray(values, dtype=np.float32)
        requested_map = scene.trav_map.world_to_map(
            th.as_tensor(requested_xy, dtype=th.float32)
        ).to(dtype=th.long)
        candidates = np.argwhere(traversable)
        if candidates.size == 0:
            raise RuntimeError("eroded traversability map has no valid initial cell")
        delta = candidates.astype(np.float32) - requested_map.detach().cpu().numpy()[None, :]
        selected_map = candidates[int(np.argmin(np.sum(delta * delta, axis=1)))]
        selection_meta = {
            "policy": "configured_pose_nearest_traversable",
            "requested_xy": requested_xy.astype(float).tolist(),
            "selected_map_cell": selected_map.astype(int).tolist(),
            "total_free_cells": int(np.count_nonzero(traversable)),
        }
    elif policy == "largest_component":
        clearance_cells = max(
            1,
            int(math.ceil(float(args.initial_pose_min_clearance_m) / scene.trav_map.map_resolution)),
        )
        selected_map, selection_meta = select_initial_traversable_cell(
            traversable,
            seed=int(args.seed),
            min_clearance_cells=clearance_cells,
        )
    else:
        return int(floor), current, {
            "policy": "random_reachable_pose",
            "selected_xy": current[:2].astype(float).tolist(),
        }

    selected_world = (
        scene.trav_map.map_to_world(th.as_tensor(selected_map, dtype=th.long))
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    current[:2] = selected_world[:2]
    selection_meta.update(
        {
            "selected_xy": current[:2].astype(float).tolist(),
            "map_resolution_m": float(scene.trav_map.map_resolution),
            "ground_truth_semantics_used": False,
        }
    )
    if requested_xy is not None:
        selection_meta["snap_distance_m"] = float(np.linalg.norm(current[:2] - requested_xy))
    return int(floor), current, selection_meta


def _plan_reachable_step(
    scene: Any,
    robot: Any,
    floor: int,
    current: np.ndarray,
    requested_goal: np.ndarray,
    step_m: float,
) -> tuple[np.ndarray, float, float | None, dict[str, Any]]:
    executed_goal, snap_meta = _snap_goal_to_reachable_component(
        scene, robot, floor, current[:2], requested_goal
    )
    path, distance = scene.get_shortest_path(
        floor=floor,
        source_world=np.asarray(snap_meta["executed_source_xy"], dtype=np.float32),
        target_world=executed_goal,
        entire_path=True,
        robot=robot,
    )
    if path is None:
        raise RuntimeError("no path returned after reachable-goal projection")
    path_xy = as_numpy(path).astype(np.float32).reshape((-1, 2))
    if path_xy.shape[0] < 2:
        # Already on the selected cell. The caller may request a new frontier.
        return current[:2].copy(), 0.0, 0.0 if distance is None else float(as_numpy(distance)), snap_meta
    next_xy, full_distance = _point_along_path(path_xy, step_m)
    return next_xy, full_distance, None if distance is None else float(as_numpy(distance)), snap_meta


def _wait_for_frontier_command(
    path: Path,
    *,
    minimum_obs_id: int,
    timeout_sec: float,
    poll_sec: float = 0.05,
) -> dict[str, Any] | None:
    start = time.time()
    while time.time() - start <= timeout_sec:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if int(payload.get("obs_id", -1)) >= int(minimum_obs_id):
                return payload
        except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
        time.sleep(poll_sec)
    return None


def _read_navigation_command(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def load_controlled_navigation_script(path: str) -> dict[str, Any] | None:
    if not str(path or "").strip():
        return None
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    goals = payload.get("goals")
    if not isinstance(goals, list) or not goals:
        raise ValueError(f"controlled navigation script has no goals: {source}")
    normalized: list[dict[str, Any]] = []
    previous_end = -1
    for index, raw in enumerate(goals):
        if not isinstance(raw, dict):
            raise ValueError(f"navigation goal {index} must be an object")
        start = int(raw.get("start_frame", -1))
        end = int(raw.get("end_frame", -1))
        goal_xyt = raw.get("goal_xyt")
        if start < 1 or end < start or start <= previous_end:
            raise ValueError(
                f"navigation goal {index} has invalid/overlapping frame range {start}..{end}"
            )
        if not isinstance(goal_xyt, list) or len(goal_xyt) < 3:
            raise ValueError(f"navigation goal {index} requires goal_xyt=[x,y,yaw_rad]")
        normalized.append(
            {
                "start_frame": start,
                "end_frame": end,
                "goal_xyt": [float(goal_xyt[0]), float(goal_xyt[1]), float(goal_xyt[2])],
                "goal_id": str(raw.get("goal_id") or f"controlled_goal_{index:03d}"),
                "label": str(raw.get("label") or f"controlled_goal_{index:03d}"),
            }
        )
        previous_end = end
    return {
        "schema_version": str(payload.get("schema_version") or "pbd-ag/controlled-navigation/v1"),
        "source_path": str(source),
        "ground_truth_used": False,
        "initialize_at_first_goal": bool(payload.get("initialize_at_first_goal", False)),
        "goals": normalized,
    }


def controlled_navigation_command(
    script: dict[str, Any] | None, frame_idx: int
) -> dict[str, Any] | None:
    if script is None:
        return None
    for goal in script["goals"]:
        if int(goal["start_frame"]) <= int(frame_idx) <= int(goal["end_frame"]):
            return {
                "ok": True,
                "obs_id": int(frame_idx - 1),
                "mode": "controlled_observation",
                "priority": 1000,
                "goal_id": goal["goal_id"],
                "goal_xyt": list(goal["goal_xyt"]),
                "label": goal["label"],
                "source": "fixed_sensor_observation_protocol",
                "ground_truth_used": False,
            }
    return None


def _wait_for_mapping_backpressure(
    *,
    status_path: Path | None,
    captured_frames: int,
    max_unprocessed_frames: int,
    poll_sec: float,
    timeout_sec: float,
    stop_signal_path: Path | None,
) -> bool:
    """Pause simulation capture until the mapping consumer catches up.

    Returns True when a stop signal arrives while capture is paused.
    """

    if status_path is None or max_unprocessed_frames <= 0:
        return False
    started = time.monotonic()
    last_log = 0.0
    while True:
        if stop_signal_path is not None and stop_signal_path.exists():
            return True
        processed = 0
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
            processed = int(payload.get("processed_frames", 0))
        except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
            processed = 0
        backlog = max(0, int(captured_frames) - processed)
        if backlog <= int(max_unprocessed_frames):
            return False
        now = time.monotonic()
        if now - last_log >= 5.0:
            print(
                "[capture] backpressure "
                f"captured={captured_frames} processed={processed} backlog={backlog} "
                f"limit={max_unprocessed_frames}",
                flush=True,
            )
            last_log = now
        if timeout_sec > 0 and now - started > float(timeout_sec):
            raise TimeoutError(
                "mapping backpressure timeout: "
                f"captured={captured_frames}, processed={processed}, backlog={backlog}"
            )
        time.sleep(max(0.02, float(poll_sec)))
    return False


def dream_frontier_viewpoint_generator(
    *,
    scene: Any,
    robot: Any,
    args: argparse.Namespace,
) -> Any:
    """Yield one physically adjacent keyframe per DREAM frontier update.

    DREAM selects the goal from its sensor-derived grid. OmniGibson's
    traversability map is used only as a navigation-execution proxy, analogous
    to Nav2 in the real system.
    """
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    arrival_policy = navigation_arrival_policy(
        frontier_arrival_distance_m=args.frontier_arrival_distance_m,
        inspection_arrival_distance_m=args.inspection_navigation_arrival_distance_m,
    )
    floor, current, initial_pose_selection = _select_initial_robot_pose(scene, robot, args)
    current_yaw = math.radians(float(args.initial_yaw_deg))
    initial_pose_selection["initial_yaw_deg"] = float(args.initial_yaw_deg)
    command_path = Path(args.exploration_control_dir).expanduser().resolve() / "navigation_goal_latest.json"
    navigation_script = load_controlled_navigation_script(args.controlled_navigation_script)
    initial_navigation_snap: dict[str, Any] | None = None
    if navigation_script and navigation_script.get("initialize_at_first_goal"):
        first_goal = navigation_script["goals"][0]
        requested_xy = np.asarray(first_goal["goal_xyt"][:2], dtype=np.float32)
        current_xy, initial_navigation_snap = _snap_goal_to_reachable_component(
            scene, robot, floor, current[:2], requested_xy
        )
        current[:2] = current_xy
        current_yaw = float(first_goal["goal_xyt"][2])
    active_goal: np.ndarray | None = None
    active_command: dict[str, Any] | None = None
    progress_monitor = NavigationProgressMonitor(
        window_frames=args.navigation_stall_window_frames,
        min_path_progress_m=args.navigation_stall_min_path_progress_m,
        min_net_displacement_m=args.navigation_stall_min_net_displacement_m,
        max_oscillation_ratio=args.navigation_stall_max_oscillation_ratio,
    )
    cycle_monitor = NavigationProgressMonitor(
        window_frames=args.navigation_stall_window_frames,
        min_path_progress_m=args.navigation_stall_min_path_progress_m,
        min_net_displacement_m=args.navigation_stall_min_net_displacement_m,
        max_oscillation_ratio=args.navigation_stall_max_oscillation_ratio,
    )

    for frame_idx in range(args.num_frames):
        if frame_idx == 0:
            command_meta = {
                "path_index": 0,
                "path_distance_m": 0.0,
                "path_start": current.astype(float).tolist(),
                "path_goal": current.astype(float).tolist(),
                "navigation_command": (
                    {
                        "source": "controlled_observation_initial_pose",
                        "goal_id": navigation_script["goals"][0]["goal_id"],
                        "goal_xyt": navigation_script["goals"][0]["goal_xyt"],
                        "ground_truth_used": False,
                    }
                    if navigation_script and navigation_script.get("initialize_at_first_goal")
                    else {
                        "source": "initial_sensor_only_reachable_pose",
                        "initial_pose_selection": initial_pose_selection,
                    }
                ),
                "navigation_execution": (
                    {
                        "source": "controlled_observation_initial_pose",
                        "executor": "omnigibson_reachable_component_initialization",
                        "command_mode": "controlled_observation",
                        "ground_truth_used": False,
                        **(initial_navigation_snap or {}),
                    }
                    if initial_navigation_snap is not None
                    else None
                ),
            }
        else:
            scripted_command = controlled_navigation_command(navigation_script, frame_idx)
            if scripted_command is not None:
                scripted_goal_id = str(scripted_command["goal_id"])
                active_goal_id = str((active_command or {}).get("goal_id") or "")
                if active_goal is None or active_goal_id != scripted_goal_id:
                    active_command = scripted_command
                    active_goal = np.asarray(scripted_command["goal_xyt"][:2], dtype=np.float32)
                    progress_monitor.reset()
                    cycle_monitor.reset()
                command = active_command
                goal = active_goal.copy()
                source = "controlled_observation_script"
            elif active_goal is None:
                command = _wait_for_frontier_command(
                    command_path,
                    minimum_obs_id=frame_idx - 1,
                    timeout_sec=args.frontier_command_timeout_sec,
                )
                goal = None
                source = "dream_frontier"
                if command and command.get("ok") and isinstance(command.get("goal_xyt"), list):
                    goal = np.asarray(command["goal_xyt"][:2], dtype=np.float32)
                if goal is None:
                    # A missing sensor-derived goal is not permission to pick a
                    # simulator-truth destination. Hold for one frame and let
                    # DREAM issue a fresh command.
                    source = "dream_hold_no_valid_goal"
                    goal = current[:2].astype(np.float32).copy()
                active_goal = goal.copy()
                active_command = command
                progress_monitor.reset()
                cycle_monitor.reset()
            else:
                incoming_command = _read_navigation_command(command_path)
                if should_preempt_navigation_command(active_command, incoming_command):
                    active_command = incoming_command
                    active_goal = np.asarray(incoming_command["goal_xyt"][:2], dtype=np.float32)
                    progress_monitor.reset()
                    cycle_monitor.reset()
                    source = "dream_priority_preemption"
                else:
                    source = "dream_active_goal"
                goal = active_goal.copy()
                command = active_command
            try:
                requested_goal = goal.copy()
                path_start = current[:2].copy()
                final_executed_goal, final_snap_meta = (
                    _snap_goal_to_reachable_component(
                        scene,
                        robot,
                        floor,
                        current[:2],
                        requested_goal,
                    )
                )
                try:
                    route_target, route_execution = sensor_route_step_target(
                        command,
                        robot_xy=current[:2],
                        final_goal_xy=requested_goal,
                        step_m=args.frontier_step_m,
                    )
                except SensorRouteDeviationError as route_error:
                    # Mapping and VLM verification run asynchronously. A new
                    # P100 inspection command can therefore arrive several
                    # frames after its sensor-only A* route was planned, while
                    # the robot has continued along the previous P10 frontier.
                    # Rejoin the closest point on that audited route through
                    # the static traversability component; do not discard the
                    # semantic goal and wander to an unrelated random point.
                    route_target = route_error.rejoin_goal_xy.copy()
                    route_execution = {
                        "route_available": True,
                        "route_source": str(
                            (command or {}).get("navigation_route_source")
                            or "sensor_occupancy"
                        ),
                        "route_ground_truth_used": False,
                        "route_rejoin_required": True,
                        "route_rejoin_reason": "asynchronous_command_route_lag",
                        "route_nearest_distance_m": route_error.distance_m,
                        "route_progress_before_step_m": (
                            route_error.route_progress_m
                        ),
                        "route_length_m": route_error.route_length_m,
                        "route_target_xy": route_target.astype(float).tolist(),
                        "route_intermediate": True,
                    }
                projection_decision = decide_executor_projection(
                    command,
                    requested_goal_xy=requested_goal,
                    executed_goal_xy=final_executed_goal,
                    max_executor_snap_m=args.navigation_max_executor_snap_m,
                )
                route_projection_decision: dict[str, Any] | None = None
                if route_execution["route_available"]:
                    route_rejoin_required = bool(
                        route_execution.get("route_rejoin_required")
                    )
                    # The short-horizon waypoint is already on DREAM's fused
                    # sensor-free A* route.  Sending it through the static
                    # OmniGibson floor NavMesh again can either quantize a
                    # 0.3 m step back onto the same cell or shortcut beneath a
                    # high counter. Execute this audited route step directly;
                    # retain NavMesh projection and the exact camera contract
                    # for the final requested inspection pose below.
                    if route_rejoin_required:
                        (
                            next_xy,
                            rejoin_distance,
                            rejoin_remaining,
                            rejoin_snap_meta,
                        ) = _plan_reachable_step(
                            scene,
                            robot,
                            floor,
                            current,
                            route_target,
                            args.frontier_step_m,
                        )
                    else:
                        next_xy = route_target.astype(np.float32)
                        rejoin_distance = 0.0
                        rejoin_remaining = 0.0
                        rejoin_snap_meta = {}
                    route_projection_decision = decide_executor_projection(
                        None,
                        requested_goal_xy=next_xy,
                        executed_goal_xy=next_xy,
                        max_executor_snap_m=args.navigation_max_executor_snap_m,
                    )
                    if route_rejoin_required:
                        route_remaining = max(
                            0.0,
                            float(route_execution["route_length_m"])
                            - float(
                                route_execution[
                                    "route_progress_before_step_m"
                                ]
                            ),
                        )
                        full_distance = float(rejoin_distance) + route_remaining
                        reported_distance = float(
                            (
                                rejoin_remaining
                                if rejoin_remaining is not None
                                else rejoin_distance
                            )
                            + route_remaining
                        )
                    else:
                        full_distance = float(
                            route_execution["route_length_m"]
                        )
                        reported_distance = float(
                            route_execution["route_remaining_after_step_m"]
                        )
                    snap_meta = {
                        **final_snap_meta,
                        "navigation_route_execution": {
                            **route_execution,
                            "route_execution_mode": (
                                "direct_fused_sensor_astar_step"
                            ),
                            "route_requested_step_target_xy": (
                                route_target.astype(float).tolist()
                            ),
                            "route_executed_step_target_xy": (
                                next_xy.astype(float).tolist()
                            ),
                            "route_executor_projection_accepted": bool(
                                route_projection_decision["accepted"]
                            ),
                            "route_executor_projection_reason": str(
                                route_projection_decision["reason"]
                            ),
                            "route_rejoin_planner": (
                                {
                                    "source": (
                                        "omnigibson_static_traversability"
                                    ),
                                    "requested_rejoin_xy": (
                                        route_target.astype(float).tolist()
                                    ),
                                    "executed_step_xy": (
                                        next_xy.astype(float).tolist()
                                    ),
                                    "remaining_to_rejoin_m": (
                                        None
                                        if rejoin_remaining is None
                                        else float(rejoin_remaining)
                                    ),
                                    "projection": rejoin_snap_meta,
                                    "ground_truth_semantics_used": False,
                                }
                                if route_rejoin_required
                                else None
                            ),
                        },
                    }
                else:
                    (
                        next_xy,
                        full_distance,
                        reported_distance,
                        snap_meta,
                    ) = _plan_reachable_step(
                        scene,
                        robot,
                        floor,
                        current,
                        requested_goal,
                        args.frontier_step_m,
                    )
                projection_resolution = resolve_route_projection_execution(
                    final_goal_projection=projection_decision,
                    route_step_projection=route_projection_decision,
                    route_execution=route_execution,
                    max_deferred_final_projection_m=(
                        args.navigation_max_deferred_final_snap_m
                    ),
                )
                projection_failed = bool(projection_resolution["failed"])
                if projection_failed:
                    next_xy = current[:2].copy()
                direction = next_xy - current[:2]
                if float(np.linalg.norm(direction)) > 1e-6:
                    current_yaw = float(math.atan2(float(direction[1]), float(direction[0])))
                current[:2] = next_xy
                actual_pose_projection_decision = None
                if (
                    (command or {}).get("mode") == "inspect_support_object"
                    and isinstance(
                        (command or {}).get(
                            "executor_projection_validation_context"
                        ),
                        dict,
                    )
                ):
                    # Revalidate the robot's actual next base pose, not merely
                    # the NavMesh-projected goal.  The context archive is tiny
                    # and immutable for one issued attempt, and this exact
                    # shared contract prevents both early invalid captures and
                    # strict-radius position cycles around valid viewpoints.
                    actual_pose_projection_decision = decide_executor_projection(
                        command,
                        requested_goal_xy=requested_goal,
                        executed_goal_xy=next_xy,
                        max_executor_snap_m=args.navigation_max_executor_snap_m,
                    )
                arrival_decision = navigation_arrival_decision(
                    command,
                    robot_xy=next_xy,
                    executed_goal_xy=snap_meta["executed_goal_xy"],
                    policy=arrival_policy,
                    projection_failed=projection_failed,
                    actual_pose_projection_decision=(
                        actual_pose_projection_decision
                    ),
                )
                goal_reached = bool(arrival_decision["reached"])
                command_goal = (command or {}).get("goal_xyt") or []
                projected_goal_yaw = (
                    arrival_decision.get(
                        "actual_pose_executed_goal_yaw_rad"
                    )
                    if arrival_decision.get(
                        "actual_pose_executed_goal_yaw_rad"
                    )
                    is not None
                    else projection_decision.get("executed_goal_yaw_rad")
                )
                if goal_reached and projected_goal_yaw is not None:
                    current_yaw = float(projected_goal_yaw)
                elif goal_reached and len(command_goal) >= 3:
                    current_yaw = float(command_goal[2])
                command_key = str(
                    (command or {}).get("goal_id")
                    or f"{command_target_id(command)}:{requested_goal[0]:.3f}:{requested_goal[1]:.3f}"
                )
                progress = progress_monitor.update(
                    command_key=command_key,
                    robot_xy=current[:2],
                    remaining_path_distance_m=reported_distance,
                )
                cycle_progress = cycle_monitor.update(
                    command_key=command_key,
                    robot_xy=current[:2],
                    remaining_path_distance_m=None,
                )
                # Holding a reached viewpoint for repeated observations is
                # intentional. A stationary robot is only a navigation stall
                # while it still has non-zero distance to the active goal.
                navigation_failed = bool(
                    projection_failed
                    or (
                        not goal_reached
                        and (progress["failed"] or cycle_progress["failed"])
                    )
                )
                failure_reason = (
                    str(projection_resolution["reason"])
                    if projection_failed
                    else progress["reason"]
                    if progress["failed"]
                    else "navigation_position_cycle"
                    if cycle_progress["failed"]
                    else None
                )
                command_meta = {
                    "path_index": frame_idx,
                    "path_distance_m": full_distance,
                    "path_start": path_start.astype(float).tolist(),
                    "path_goal": snap_meta["executed_goal_xy"],
                    "navigation_command": command or {"ok": False, "reason": "command_timeout"},
                    "navigation_execution": {
                        "source": source,
                        "executor": "omnigibson_oracle_shortest_path_proxy",
                        "command_mode": (command or {}).get("mode", "frontier_exploration"),
                        "command_priority": int((command or {}).get("priority", 0)),
                        "target_object_id": command_target_id(command) or None,
                        "goal_id": (command or {}).get("goal_id"),
                        "issued_obs_id": (command or {}).get(
                            "issued_obs_id", (command or {}).get("obs_id")
                        ),
                        "step_distance_limit_m": float(args.frontier_step_m),
                        "reported_path_distance_m": reported_distance,
                        "active_goal_reached_after_step": goal_reached,
                        "navigation_arrival_decision": arrival_decision,
                        "arrival_distance_threshold_m": float(
                            arrival_decision["arrival_distance_threshold_m"]
                        ),
                        "arrival_distance_threshold_source": str(
                            arrival_decision[
                                "arrival_distance_threshold_source"
                            ]
                        ),
                        "distance_to_executed_goal_after_step_m": float(
                            arrival_decision["distance_to_executed_goal_m"]
                        ),
                        "arrival_gate_source": str(
                            arrival_decision["arrival_gate_source"]
                        ),
                        "actual_pose_projection_accepted": (
                            arrival_decision[
                                "actual_pose_projection_accepted"
                            ]
                        ),
                        "actual_pose_projection_decision_reason": (
                            arrival_decision[
                                "actual_pose_projection_decision_reason"
                            ]
                        ),
                        "actual_pose_fixture_view_contract": (
                            arrival_decision[
                                "actual_pose_fixture_view_contract"
                            ]
                        ),
                        "status": "failed" if navigation_failed else "active",
                        "failure_reason": failure_reason,
                        "progress_monitor": progress,
                        "cycle_monitor": cycle_progress,
                        "executor_projection_accepted": bool(
                            projection_decision["accepted"]
                        ),
                        "executor_projection_decision_reason": str(
                            projection_decision["reason"]
                        ),
                        "executor_projection_distance_limit_exceeded": bool(
                            projection_decision["distance_limit_exceeded"]
                        ),
                        "executor_projection_distance_limit_overridden_by_fixture_contract": bool(
                            projection_decision[
                                "distance_limit_overridden_by_fixture_contract"
                            ]
                        ),
                        "sensor_route_executor_projection": (
                            route_projection_decision
                        ),
                        "projection_execution_resolution": (
                            projection_resolution
                        ),
                        "projected_fixture_view_contract": (
                            projection_decision[
                                "projected_fixture_view_contract"
                            ]
                        ),
                        "executed_goal_yaw_rad": projected_goal_yaw,
                        "max_executor_projection_m": float(
                            projection_decision["max_executor_projection_m"]
                        ),
                        **snap_meta,
                    },
                }
                if goal_reached or navigation_failed:
                    active_goal = None
                    active_command = None
                    progress_monitor.reset()
                    cycle_monitor.reset()
            except Exception as exc:
                # Invalid or stale sensor routes fail closed. Holding one frame
                # lets DREAM replan without injecting a simulator-selected goal.
                active_goal = None
                active_command = None
                progress_monitor.reset()
                cycle_monitor.reset()
                command_meta = {
                    "path_index": frame_idx,
                    "path_distance_m": 0.0,
                    "path_start": current[:2].astype(float).tolist(),
                    "path_goal": current[:2].astype(float).tolist(),
                    "navigation_command": command or {},
                    "navigation_execution": {
                        "source": "dream_hold_after_navigation_error",
                        "executor": "none",
                        "goal_id": (command or {}).get("goal_id"),
                        "issued_obs_id": (command or {}).get(
                            "issued_obs_id", (command or {}).get("obs_id")
                        ),
                        "error": repr(exc),
                        "ground_truth_goal_used": False,
                    },
                }
        yield viewpoint_from_base(
            base_position=current,
            base_yaw=current_yaw,
            floor=int(floor),
            args=args,
            metadata=command_meta,
        )


def set_robot_and_camera_pose(
    robot: Any,
    sensor: Any,
    *,
    base_position: np.ndarray,
    base_yaw: float,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    base_quat = yaw_quat_base(base_yaw)
    camera_position, camera_orientation = robot_camera_pose_from_base(
        base_position,
        base_yaw,
        camera_height=args.camera_height,
        camera_forward_offset=args.robot_camera_forward_offset,
        camera_lateral_offset=args.robot_camera_lateral_offset,
        look_ahead=args.robot_camera_look_ahead,
        pitch_deg=args.pitch_deg,
    )
    robot.set_position_orientation(
        position=th.tensor(base_position, dtype=th.float32),
        orientation=th.tensor(base_quat, dtype=th.float32),
        frame="world",
    )
    sensor.set_position_orientation(
        position=th.tensor(camera_position, dtype=th.float32),
        orientation=th.tensor(camera_orientation, dtype=th.float32),
        frame="world",
    )
    return camera_position, camera_orientation


def convert_visual_robot_urdf_to_usd(
    urdf_path: str,
    usd_path: Path,
    *,
    viewer_width: int,
    viewer_height: int,
) -> tuple[str, dict[str, Any]]:
    """Convert a URDF before environment creation so physics views stay valid."""
    # Launch the Isaac application so omni.kit commands are registered, but do
    # this before any experiment environment or physics tensor view exists.
    if og.sim is None:
        og.launch(viewer_width=int(viewer_width), viewer_height=int(viewer_height))
    import omni.kit.commands

    source = Path(urdf_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not status:
        raise RuntimeError("failed to create Isaac Sim URDF import configuration")
    import_config.merge_fixed_joints = True
    import_config.fix_base = True
    # USDObject resolves the asset through its default prim. Without this the
    # importer writes valid layers, but OmniGibson receives an invalid null prim.
    import_config.make_default_prim = True
    import_config.create_physics_scene = False
    import_config.import_inertia_tensor = False
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    with og.sim.editing_usd():
        status, _prim_path = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(source),
            import_config=import_config,
            dest_path=str(usd_path),
        )
    if not status or not usd_path.is_file():
        raise RuntimeError(f"failed to import visual robot URDF: {source}")
    og.clear()
    return str(usd_path), {
        "urdf_path": str(source),
        "usd_path": str(usd_path),
        "visual_only": True,
        "navigation_proxy": "hidden OmniGibson robot",
    }


def set_visual_robot_pose(visual_robot: Any | None, base_position: np.ndarray, base_yaw: float) -> None:
    if visual_robot is None:
        return
    quat_xyzw = yaw_quat_base(base_yaw)
    visual_robot.set_position_orientation(
        position=th.tensor(base_position, dtype=th.float32),
        orientation=th.tensor(quat_xyzw, dtype=th.float32),
        frame="world",
    )


def set_follow_viewer_camera(base_position: np.ndarray, base_yaw: float) -> None:
    if og.sim.viewer_camera is None:
        return
    rotation = Rotation.from_euler("z", base_yaw).as_matrix().astype(np.float32)
    viewer_position = np.asarray(base_position, dtype=np.float32) + rotation @ np.array(
        [-2.4, -1.8, 2.1], dtype=np.float32
    )
    target = np.asarray(base_position, dtype=np.float32) + np.array([0.0, 0.0, 0.9], dtype=np.float32)
    viewer_orientation = look_at_quat_opengl(viewer_position, target)
    og.sim.viewer_camera.set_position_orientation(
        position=th.tensor(viewer_position, dtype=th.float32),
        orientation=th.tensor(viewer_orientation, dtype=th.float32),
        frame="world",
    )


def visualize_robot_motion_between_viewpoints(
    robot: Any,
    sensor: Any,
    visual_robot: Any | None,
    previous_viewpoint: dict[str, Any],
    current_viewpoint: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    steps = max(1, int(args.motion_steps_per_frame))
    prev_pos = np.asarray(previous_viewpoint["base_position"], dtype=np.float32)
    curr_pos = np.asarray(current_viewpoint["base_position"], dtype=np.float32)
    prev_yaw = float(previous_viewpoint["base_yaw"])
    curr_yaw = float(current_viewpoint["base_yaw"])
    yaw_delta = wrap_angle(curr_yaw - prev_yaw)

    for step in range(1, steps + 1):
        alpha = float(step) / float(steps)
        base_pos = (1.0 - alpha) * prev_pos + alpha * curr_pos
        base_yaw = prev_yaw + alpha * yaw_delta
        set_robot_and_camera_pose(
            robot,
            sensor,
            base_position=base_pos.astype(np.float32),
            base_yaw=base_yaw,
            args=args,
        )
        set_visual_robot_pose(visual_robot, base_pos.astype(np.float32), base_yaw)
        set_follow_viewer_camera(base_pos.astype(np.float32), base_yaw)
        og.sim.render()
        if args.motion_step_delay > 0:
            time.sleep(args.motion_step_delay)


def save_capture_map(scene: Any, viewpoints: list[Any], output_dir: Path) -> None:
    trav_map = as_numpy(scene.trav_map.floor_map[0])
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(trav_map, cmap="gray")
    ax.set_title("Sampled camera / robot viewpoints on traversability map")
    ax.axis("off")
    map_points = []
    for idx, viewpoint in enumerate(viewpoints):
        pos = viewpoint["base_position"] if isinstance(viewpoint, dict) else viewpoint[0]
        xy_map = as_numpy(scene.trav_map.world_to_map(th.tensor(pos[:2], dtype=th.float32)))
        row, col = int(xy_map[0]), int(xy_map[1])
        map_points.append([col, row])
        ax.scatter([col], [row], c="red", s=18)
        if idx % max(1, len(viewpoints) // 20) == 0 or idx == len(viewpoints) - 1:
            ax.text(col + 2, row + 2, str(idx), color="yellow", fontsize=7)
    if len(map_points) >= 2:
        points = np.asarray(map_points)
        ax.plot(points[:, 0], points[:, 1], c="cyan", linewidth=1.2, alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "sampled_viewpoints_on_trav_map.png", dpi=180)
    plt.close(fig)


def save_object_summary(env: Any, output_dir: Path, *, include_relations: bool = False) -> dict[str, Any]:
    categories: dict[str, int] = {}
    objects = []
    for obj in getattr(env.scene, "objects", []):
        category = getattr(obj, "category", "unknown")
        categories[category] = categories.get(category, 0) + 1
        try:
            pos, orn = obj.get_position_orientation()
            pos_list = as_numpy(pos).astype(float).tolist()
            orn_list = as_numpy(orn).astype(float).tolist()
        except Exception:
            pos_list = None
            orn_list = None
        try:
            bbox_min, bbox_max = obj.aabb
            bbox_min_list = as_numpy(bbox_min).astype(float).tolist()
            bbox_max_list = as_numpy(bbox_max).astype(float).tolist()
        except Exception:
            bbox_min_list = None
            bbox_max_list = None
        objects.append(
            {
                "name": getattr(obj, "name", None),
                "category": category,
                "position": pos_list,
                "orientation_xyzw": orn_list,
                "bbox_min": bbox_min_list,
                "bbox_max": bbox_max_list,
                "room_instances": getattr(obj, "in_rooms", None),
                "prim_path": str(getattr(obj, "prim_path", "") or ""),
            }
        )

    relations = []
    relation_errors = 0
    if include_relations:
        scene_objects = list(getattr(env.scene, "objects", []))
        supported_states = {"ontop": "on", "inside": "inside", "nextto": "next to"}
        for child in scene_objects:
            child_states = getattr(child, "states", {}) or {}
            for state_type, state in child_states.items():
                state_name = str(getattr(state_type, "__name__", "")).lower()
                relation_name = supported_states.get(state_name)
                if relation_name is None:
                    continue
                for parent in scene_objects:
                    if parent is child:
                        continue
                    try:
                        related = bool(state.get_value(parent))
                    except Exception:
                        relation_errors += 1
                        continue
                    if related:
                        relations.append(
                            {
                                "child_id": getattr(child, "name", None),
                                "parent_id": getattr(parent, "name", None),
                                "relation": relation_name,
                                "source_state": getattr(state_type, "__name__", state_name),
                            }
                        )

    payload = {
        "num_objects": len(objects),
        "categories": dict(sorted(categories.items(), key=lambda item: item[0])),
        "top_categories": sorted(categories.items(), key=lambda item: item[1], reverse=True)[:50],
        "objects": objects,
        "relations": relations,
        "relation_query_errors": relation_errors,
    }
    (output_dir / "omnigibson_objects.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(as_jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _apply_dynamic_event(
    env: Any,
    states: dict[str, dict[str, Any]],
    event: dict[str, Any],
) -> dict[str, Any]:
    object_id = str(event["object_id"])
    state = apply_state_event(states[object_id], event)
    obj = env.scene.object_registry("name", state["simulator_name"], None)
    if obj is None:
        raise RuntimeError(f"dynamic object was not loaded: {state['simulator_name']}")
    present = bool(state["present"])
    position = state["center"] if present else STORAGE_POSITION
    orientation = state["orientation_xyzw"]
    obj.set_position_orientation(
        position=th.tensor(position, dtype=th.float32),
        orientation=th.tensor(orientation, dtype=th.float32),
        frame="world",
    )
    obj.visible = present
    states[object_id] = state
    return {
        "frame": int(event["frame"]),
        "type": str(event["type"]),
        "object_id": object_id,
        "state_after": deepcopy(state),
    }


def _resolve_initial_surface_placements(
    env: Any,
    states: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for object_id, state in states.items():
        placement = state.get("surface_placement")
        if not state.get("present") or not isinstance(placement, dict):
            continue
        parent_id = str(placement["parent_id"])
        parent = env.scene.object_registry("name", parent_id, None)
        child = env.scene.object_registry("name", state["simulator_name"], None)
        if parent is None:
            raise RuntimeError(
                f"surface placement parent was not loaded: object={object_id} parent={parent_id}"
            )
        if child is None:
            raise RuntimeError(f"surface placement child was not loaded: {state['simulator_name']}")

        configured_orientation = np.asarray(state["orientation_xyzw"], dtype=np.float32)
        orientation_mode = resting_orientation_mode(state["class_name"])
        orientation_candidates: list[dict[str, Any]] = []
        candidate_specs = (
            RESTING_ORIENTATION_CANDIDATES
            if orientation_mode != "configured"
            else (("configured", configured_orientation.astype(float).tolist()),)
        )
        child_position, _ = child.get_position_orientation()
        child.visible = False
        for candidate_name, candidate_orientation in candidate_specs:
            child.set_position_orientation(
                position=child_position,
                orientation=th.tensor(candidate_orientation, dtype=th.float32),
                frame="world",
            )
            # A render updates Fabric bounds without advancing the benchmark
            # policy or letting a kinematic object fall under gravity.
            og.sim.render()
            candidate_min, candidate_max = child.aabb
            candidate_extent = as_numpy(candidate_max) - as_numpy(candidate_min)
            orientation_candidates.append(
                {
                    "name": candidate_name,
                    "orientation_xyzw": [float(value) for value in candidate_orientation],
                    "bbox_extent": candidate_extent.astype(float).tolist(),
                }
            )
        selected_orientation = select_resting_orientation(
            class_name=state["class_name"],
            candidates=orientation_candidates,
        )
        state["orientation_xyzw"] = list(selected_orientation["orientation_xyzw"])
        child.set_position_orientation(
            position=child_position,
            orientation=th.tensor(state["orientation_xyzw"], dtype=th.float32),
            frame="world",
        )
        og.sim.render()
        parent_min, parent_max = parent.aabb
        child_min, child_max = child.aabb
        child_position, _ = child.get_position_orientation()
        resolved = resolve_surface_position(
            parent_bbox_min=as_numpy(parent_min),
            parent_bbox_max=as_numpy(parent_max),
            child_bbox_min=as_numpy(child_min),
            child_bbox_max=as_numpy(child_max),
            child_root_position=as_numpy(child_position),
            placement=placement,
        )
        child.set_position_orientation(
            position=th.tensor(resolved, dtype=th.float32),
            orientation=th.tensor(state["orientation_xyzw"], dtype=th.float32),
            frame="world",
        )
        child.visible = True
        state["center"] = resolved
        state["position_source"] = "resolved_parent_surface"
        records.append(
            {
                "object_id": object_id,
                "simulator_name": state["simulator_name"],
                "class_name": state["class_name"],
                "parent_id": parent_id,
                "surface_uv": placement["surface_uv"],
                "resolved_position": resolved,
                "selected_orientation_name": selected_orientation["name"],
                "selected_orientation_mode": selected_orientation["orientation_mode"],
                "selected_orientation_xyzw": state["orientation_xyzw"],
                "orientation_candidates": orientation_candidates,
            }
        )
    if records:
        og.sim.render()
        og.sim.update_handles()

        # Re-query the actual post-placement bounds and correct any small
        # Fabric/root-offset discrepancy before publishing the withheld GT.
        for record in records:
            state = states[record["object_id"]]
            placement = state["surface_placement"]
            parent = env.scene.object_registry("name", record["parent_id"], None)
            child = env.scene.object_registry("name", record["simulator_name"], None)
            parent_min, parent_max = parent.aabb
            child_min, child_max = child.aabb
            parent_min_np = as_numpy(parent_min).astype(np.float64)
            parent_max_np = as_numpy(parent_max).astype(np.float64)
            child_min_np = as_numpy(child_min).astype(np.float64)
            clearance = float(placement.get("clearance_m", 0.01))
            support_surface_z = float(parent_max_np[2]) + float(
                placement.get("support_height_offset_m", 0.0)
            )
            bottom_gap = float(child_min_np[2] - support_surface_z)
            if abs(bottom_gap - clearance) > 0.003:
                child_position, child_orientation = child.get_position_orientation()
                corrected_position = as_numpy(child_position).astype(np.float64)
                corrected_position[2] += clearance - bottom_gap
                child.set_position_orientation(
                    position=th.tensor(corrected_position, dtype=th.float32),
                    orientation=child_orientation,
                    frame="world",
                )
                state["center"] = corrected_position.astype(float).tolist()
                record["resolved_position"] = state["center"]
        og.sim.render()
        og.sim.update_handles()

        by_parent: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            parent = env.scene.object_registry("name", record["parent_id"], None)
            child = env.scene.object_registry("name", record["simulator_name"], None)
            parent_min, parent_max = (as_numpy(value).astype(np.float64) for value in parent.aabb)
            child_min, child_max = (as_numpy(value).astype(np.float64) for value in child.aabb)
            placement = states[record["object_id"]]["surface_placement"]
            clearance = float(placement.get("clearance_m", 0.01))
            support_height_offset_m = float(
                placement.get("support_height_offset_m", 0.0)
            )
            support_surface_z = float(parent_max[2]) + support_height_offset_m
            bottom_gap = float(child_min[2] - support_surface_z)
            footprint_within_parent = bool(
                np.all(child_min[:2] >= parent_min[:2] - 0.005)
                and np.all(child_max[:2] <= parent_max[:2] + 0.005)
            )
            record.update(
                {
                    "parent_bbox_min": parent_min.astype(float).tolist(),
                    "parent_bbox_max": parent_max.astype(float).tolist(),
                    "child_bbox_min": child_min.astype(float).tolist(),
                    "child_bbox_max": child_max.astype(float).tolist(),
                    "support_height_offset_m": support_height_offset_m,
                    "support_surface_z": support_surface_z,
                    "bottom_gap_m": bottom_gap,
                    "requested_clearance_m": clearance,
                    "footprint_within_parent_aabb": footprint_within_parent,
                    "overlap_with": [],
                }
            )
            by_parent.setdefault(record["parent_id"], []).append(record)

        for siblings in by_parent.values():
            for left_index, left in enumerate(siblings):
                left_min = np.asarray(left["child_bbox_min"], dtype=np.float64)
                left_max = np.asarray(left["child_bbox_max"], dtype=np.float64)
                for right in siblings[left_index + 1 :]:
                    right_min = np.asarray(right["child_bbox_min"], dtype=np.float64)
                    right_max = np.asarray(right["child_bbox_max"], dtype=np.float64)
                    intersection = np.maximum(
                        0.0, np.minimum(left_max, right_max) - np.maximum(left_min, right_min)
                    )
                    if float(np.prod(intersection)) > 1e-8:
                        left["overlap_with"].append(right["object_id"])
                        right["overlap_with"].append(left["object_id"])

        for record in records:
            record["placement_valid"] = bool(
                record["footprint_within_parent_aabb"]
                and abs(record["bottom_gap_m"] - record["requested_clearance_m"]) <= 0.006
                and not record["overlap_with"]
            )
    return records


def _snapshot_dynamic_states(env: Any, states: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    snapshot = deepcopy(states)
    for state in snapshot.values():
        if not state["present"]:
            continue
        obj = env.scene.object_registry("name", state["simulator_name"], None)
        if obj is None:
            continue
        position, orientation = obj.get_position_orientation()
        state["center"] = as_numpy(position).astype(float).tolist()
        state["orientation_xyzw"] = as_numpy(orientation).astype(float).tolist()
    return snapshot


def _safe_capture_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "_.-" else "_" for character in value)
    return cleaned.strip("_.") or "fixture"


def _set_sensor_resolution(sensor: Any, width: int, height: int) -> None:
    if int(sensor.image_width) != int(width):
        sensor.image_width = int(width)
    if int(sensor.image_height) != int(height):
        sensor.image_height = int(height)


def _inspection_frame_quality(rgb: np.ndarray, depth: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    valid_depth_ratio = float(np.mean(np.isfinite(depth) & (depth > 0.0)))
    dark_ratio = float(np.mean(gray < 8))
    bright_ratio = float(np.mean(gray > 247))
    exposure_penalty = dark_ratio + bright_ratio
    score = float(math.log1p(max(sharpness, 0.0)) + 2.0 * valid_depth_ratio - 2.0 * exposure_penalty)
    return {
        "score": score,
        "sharpness_laplacian_variance": sharpness,
        "valid_depth_ratio": valid_depth_ratio,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio,
    }


def _projected_support_quality(
    target: dict[str, Any],
    camera_pose: np.ndarray,
    intrinsics: np.ndarray,
    depth: np.ndarray,
    width: int,
    height: int,
    image_margin_ratio: float = 0.08,
) -> dict[str, Any]:
    bbox_min = np.asarray(target.get("bbox_min", []), dtype=np.float64).reshape(-1)
    bbox_max = np.asarray(target.get("bbox_max", []), dtype=np.float64).reshape(-1)
    if bbox_min.size < 3 or bbox_max.size < 3 or np.any(bbox_max[:3] <= bbox_min[:3]):
        return {
            "available": False,
            "projected_surface_coverage": 0.0,
            "projected_area_ratio": 0.0,
            "depth_consistent_surface_ratio": 0.0,
        }
    xs = np.linspace(bbox_min[0], bbox_max[0], 15)
    ys = np.linspace(bbox_min[1], bbox_max[1], 15)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    support_z = float(
        np.clip(
            float(target.get("support_surface_z", bbox_max[2])),
            float(bbox_min[2]),
            float(bbox_max[2]),
        )
    )
    points = np.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), np.full(grid_x.size, support_z)], axis=1
    )
    points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    camera_points = (np.linalg.inv(camera_pose.astype(np.float64)) @ points_h.T).T[:, :3]
    positive = camera_points[:, 2] > 1e-4
    projected = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    projected[positive, 0] = (
        intrinsics[0, 0] * camera_points[positive, 0] / camera_points[positive, 2]
        + intrinsics[0, 2]
    )
    projected[positive, 1] = (
        intrinsics[1, 1] * camera_points[positive, 1] / camera_points[positive, 2]
        + intrinsics[1, 2]
    )
    margin_x = float(width) * float(image_margin_ratio)
    margin_y = float(height) * float(image_margin_ratio)
    inside = (
        positive
        & (projected[:, 0] >= margin_x)
        & (projected[:, 0] < float(width) - margin_x)
        & (projected[:, 1] >= margin_y)
        & (projected[:, 1] < float(height) - margin_y)
    )
    coverage = float(np.mean(inside))
    inside_indices = np.flatnonzero(inside)
    depth_consistent_ratio = 0.0
    if inside_indices.size:
        u = np.clip(np.rint(projected[inside_indices, 0]).astype(np.int64), 0, width - 1)
        v = np.clip(np.rint(projected[inside_indices, 1]).astype(np.int64), 0, height - 1)
        measured_depth = depth[v, u]
        expected_depth = camera_points[inside_indices, 2]
        consistent = (
            np.isfinite(measured_depth)
            & (measured_depth > 0.0)
            & (np.abs(measured_depth - expected_depth) <= 0.30)
        )
        depth_consistent_ratio = float(np.mean(consistent))
    visible = projected[positive]
    if visible.size == 0:
        area_ratio = 0.0
        projected_bbox = None
        projected_bbox_unclipped = None
        border_clearance = None
        margin_clearance = None
    else:
        raw_left = float(np.min(visible[:, 0]))
        raw_right = float(np.max(visible[:, 0]))
        raw_top = float(np.min(visible[:, 1]))
        raw_bottom = float(np.max(visible[:, 1]))
        left = float(np.clip(raw_left, 0.0, float(width)))
        right = float(np.clip(raw_right, 0.0, float(width)))
        top = float(np.clip(raw_top, 0.0, float(height)))
        bottom = float(np.clip(raw_bottom, 0.0, float(height)))
        area_ratio = max(0.0, right - left) * max(0.0, bottom - top) / max(float(width * height), 1.0)
        projected_bbox = [left, top, right, bottom]
        projected_bbox_unclipped = [
            raw_left,
            raw_top,
            raw_right,
            raw_bottom,
        ]
        border_clearance = [
            raw_left,
            raw_top,
            float(width) - raw_right,
            float(height) - raw_bottom,
        ]
        margin_clearance = [
            border_clearance[0] - margin_x,
            border_clearance[1] - margin_y,
            border_clearance[2] - margin_x,
            border_clearance[3] - margin_y,
        ]
    return {
        "available": True,
        "projected_surface_coverage": coverage,
        "projected_area_ratio": float(area_ratio),
        "depth_consistent_surface_ratio": depth_consistent_ratio,
        "projected_bbox_xyxy": projected_bbox,
        "projected_bbox_xyxy_unclipped": projected_bbox_unclipped,
        "required_image_margin_px": [margin_x, margin_y, margin_x, margin_y],
        "projected_bbox_border_clearance_px": border_clearance,
        "projected_bbox_margin_clearance_px": margin_clearance,
        "image_margin_ratio": float(image_margin_ratio),
    }


def capture_high_resolution_inspection(
    *,
    sensor: Any,
    viewpoint: dict[str, Any],
    output_root: Path,
    source_frame: int,
    width: int,
    height: int,
    burst_count: int,
    render_steps: int,
    max_depth_m: float,
    min_projected_support_area_ratio: float,
    min_projected_surface_coverage: float,
    min_depth_consistent_surface_ratio: float,
    image_margin_ratio: float,
    class_min_projected_support_area_ratio: dict[str, float] | None = None,
    class_min_depth_consistent_surface_ratio: dict[str, float] | None = None,
    support_focus_classes: tuple[str, ...] | list[str] | str | None = None,
    support_focus_height_offsets_m: dict[str, float] | str | None = None,
    camera_sweep_enabled: bool = True,
    camera_sweep_yaw_offsets_deg: tuple[float, ...] | list[float] | str = (
        -10.0,
        0.0,
        10.0,
    ),
    camera_sweep_pitch_offsets_deg: tuple[float, ...] | list[float] | str = (
        -8.0,
        0.0,
        8.0,
    ),
) -> dict[str, Any]:
    navigation_command = viewpoint.get("navigation_command") or {}
    navigation_execution = viewpoint.get("navigation_execution") or {}
    target = navigation_command.get("target_object") or {}
    target_id = str(
        navigation_execution.get("target_object_id")
        or target.get("object_id")
        or target.get("node_id")
        or "fixture"
    )
    capture_id = f"capture_{source_frame:06d}_{_safe_capture_name(target_id)}"
    capture_dir = output_root / capture_id
    burst_dir = capture_dir / "burst"
    burst_dir.mkdir(parents=True, exist_ok=False)
    original_width = int(sensor.image_width)
    original_height = int(sensor.image_height)
    candidates: list[dict[str, Any]] = []
    original_position_raw, original_orientation_raw = sensor.get_position_orientation()
    original_position = as_numpy(original_position_raw).astype(np.float32).reshape(3)
    original_orientation = as_numpy(original_orientation_raw).astype(np.float32).reshape(4)
    camera_position = original_position.copy()
    camera_framing = inspection_support_focus(
        target,
        focus_classes=support_focus_classes,
        focus_height_offsets_m=support_focus_height_offsets_m,
        camera_position=camera_position.astype(float).tolist(),
    )
    nominal_focus_point: list[float] | None = None
    if bool(camera_framing.get("applied")):
        nominal_focus_point = [
            float(value) for value in camera_framing["focus_point"][:3]
        ]
    else:
        # Active fine inspection targets the observed support surface even for
        # fixture classes that do not need the class-specific planning offset.
        # This gives every class a physically meaningful centre for the
        # pan/tilt sweep instead of repeating the mapping camera orientation.
        bbox_min = np.asarray(target.get("bbox_min", []), dtype=np.float64).reshape(-1)
        bbox_max = np.asarray(target.get("bbox_max", []), dtype=np.float64).reshape(-1)
        if (
            bbox_min.size >= 3
            and bbox_max.size >= 3
            and np.all(np.isfinite(bbox_min[:3]))
            and np.all(np.isfinite(bbox_max[:3]))
            and np.all(bbox_max[:3] > bbox_min[:3])
        ):
            support_z = float(
                np.clip(
                    float(target.get("support_surface_z", bbox_max[2])),
                    float(bbox_min[2]),
                    float(bbox_max[2]),
                )
            )
            nominal_focus_point = [
                float((bbox_min[0] + bbox_max[0]) * 0.5),
                float((bbox_min[1] + bbox_max[1]) * 0.5),
                support_z,
            ]
            camera_framing = {
                **camera_framing,
                "applied": True,
                "reason": "generic_observed_support_surface_focus",
                "focus_point": nominal_focus_point,
                "support_surface_z": support_z,
            }
    if bool(camera_sweep_enabled) and nominal_focus_point is not None:
        sweep_candidates = ordered_camera_sweep_offsets(
            yaw_offsets_deg=camera_sweep_yaw_offsets_deg,
            pitch_offsets_deg=camera_sweep_pitch_offsets_deg,
            max_candidates=max(1, int(burst_count)),
        )
    else:
        sweep_candidates = [
            {
                "candidate_index": index,
                "candidate_id": f"fixed_{index:02d}",
                "yaw_offset_deg": 0.0,
                "pitch_offset_deg": 0.0,
            }
            for index in range(max(1, int(burst_count)))
        ]
    camera_framing["original_orientation_restored"] = nominal_focus_point is None
    camera_framing.update(
        {
            "original_camera_position": original_position.astype(float).tolist(),
            "original_orientation_xyzw_opengl": original_orientation.astype(float).tolist(),
            "nominal_focus_point": nominal_focus_point,
        }
    )
    base_pose = np.asarray(viewpoint["base_pose"], dtype=np.float32)
    try:
        _set_sensor_resolution(sensor, width, height)
        for sweep_candidate in sweep_candidates:
            burst_index = int(sweep_candidate["candidate_index"])
            camera_orientation = original_orientation
            look_target = nominal_focus_point
            if nominal_focus_point is not None:
                look_target = offset_camera_look_target(
                    camera_position.astype(float).tolist(),
                    nominal_focus_point,
                    yaw_offset_deg=float(sweep_candidate["yaw_offset_deg"]),
                    pitch_offset_deg=float(sweep_candidate["pitch_offset_deg"]),
                )
                camera_orientation = look_at_quat_opengl(
                    camera_position,
                    np.asarray(look_target, dtype=np.float32),
                )
                # Only the high-resolution inspection sweep changes the
                # camera. The ordinary calibrated mapping packet has already
                # been captured and the base remains fixed at the reached
                # navigation position.
                sensor.set_position_orientation(
                    position=th.tensor(camera_position, dtype=th.float32),
                    orientation=th.tensor(camera_orientation, dtype=th.float32),
                    frame="world",
                )
            camera_pose = camera_pose_opengl_to_opencv(
                camera_position, camera_orientation
            )
            # Hydra render products are one observation packet behind after a
            # direct VisionSensor pose change.  Rendering alone does not flush
            # that packet: the first get_obs() can still contain RGB-D from the
            # preceding pan/tilt candidate while the pose below already
            # describes the new candidate.  Consume that stale packet before
            # recording the synchronized high-resolution inspection view.
            for _ in range(max(1, int(render_steps))):
                og.sim.render()
            if nominal_focus_point is not None:
                sensor.get_obs()
                for _ in range(max(1, int(render_steps))):
                    og.sim.render()
            observation, _ = sensor.get_obs()
            rgb = as_numpy(observation["rgb"])
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            depth = as_numpy(observation["depth_linear"]).squeeze().astype(np.float32)
            depth[~np.isfinite(depth)] = 0.0
            depth[(depth < 0.0) | (depth > float(max_depth_m))] = 0.0
            intrinsics = as_numpy(sensor.intrinsic_matrix).astype(np.float32)
            quality = _inspection_frame_quality(rgb, depth)
            support_quality = _projected_support_quality(
                target,
                camera_pose,
                intrinsics,
                depth,
                int(rgb.shape[1]),
                int(rgb.shape[0]),
                image_margin_ratio=float(image_margin_ratio),
            )
            quality["score"] += 2.0 * float(support_quality["projected_surface_coverage"])
            quality["score"] += 2.0 * float(support_quality["depth_consistent_surface_ratio"])
            stem = f"frame_{burst_index:03d}"
            rgb_path = burst_dir / f"{stem}_rgb.png"
            depth_path = burst_dir / f"{stem}_depth.png"
            intrinsics_path = burst_dir / f"{stem}_intrinsics.npy"
            camera_pose_path = burst_dir / f"{stem}_camera_pose.npy"
            Image.fromarray(rgb).save(rgb_path)
            Image.fromarray(np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)).save(depth_path)
            np.save(intrinsics_path, intrinsics)
            np.save(camera_pose_path, camera_pose.astype(np.float32))
            candidate = {
                **sweep_candidate,
                "burst_index": burst_index,
                "rgb_path": str(rgb_path),
                "depth_path": str(depth_path),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "look_target": look_target,
                "orientation_xyzw_opengl": camera_orientation.astype(float).tolist(),
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "sensor_sync_flush_reads": (
                    1 if nominal_focus_point is not None else 0
                ),
                **quality,
                **support_quality,
            }
            candidate["support_view_contract"] = build_support_view_contract(
                selected_quality=candidate,
                target_class=target.get("class_name")
                or target.get("source_class_name"),
                min_projected_surface_coverage=min_projected_surface_coverage,
                min_projected_support_area_ratio=min_projected_support_area_ratio,
                min_depth_consistent_surface_ratio=(
                    min_depth_consistent_surface_ratio
                ),
                class_min_projected_support_area_ratio=(
                    class_min_projected_support_area_ratio
                ),
                class_min_depth_consistent_surface_ratio=(
                    class_min_depth_consistent_surface_ratio
                ),
                image_margin_ratio=image_margin_ratio,
            )
            candidates.append(candidate)
    finally:
        _set_sensor_resolution(sensor, original_width, original_height)
        if nominal_focus_point is not None:
            sensor.set_position_orientation(
                position=th.tensor(original_position, dtype=th.float32),
                orientation=th.tensor(original_orientation, dtype=th.float32),
                frame="world",
            )
        for _ in range(max(1, int(render_steps))):
            og.sim.render()
        camera_framing["original_orientation_restored"] = True
        # Recreating a render product while PhysX is playing can invalidate
        # articulation views in Isaac Sim 5.1. Refresh every initialized
        # object's handle before the navigation proxy is moved again.
        og.sim.update_handles()

    selected = select_best_inspection_camera_candidate(candidates)
    for name, source_key in (
        ("rgb.png", "rgb_path"),
        ("depth.png", "depth_path"),
        ("intrinsics.npy", "intrinsics_path"),
        ("camera_pose.npy", "camera_pose_path"),
    ):
        source = Path(selected[source_key])
        destination = capture_dir / name
        if name.endswith(".npy"):
            np.save(destination, np.load(source))
        else:
            with Image.open(source) as image:
                image.save(destination)
    np.save(capture_dir / "base_pose.npy", base_pose)
    quality_keys = (
        "score",
        "sharpness_laplacian_variance",
        "valid_depth_ratio",
        "dark_ratio",
        "bright_ratio",
        "projected_surface_coverage",
        "projected_area_ratio",
        "depth_consistent_surface_ratio",
        "projected_bbox_xyxy",
        "projected_bbox_xyxy_unclipped",
        "required_image_margin_px",
        "projected_bbox_border_clearance_px",
        "projected_bbox_margin_clearance_px",
        "image_margin_ratio",
    )
    support_view_contract = dict(selected["support_view_contract"])
    camera_framing["selected_orientation_xyzw_opengl"] = selected[
        "orientation_xyzw_opengl"
    ]
    camera_framing["selected_look_target"] = selected["look_target"]
    info = {
        "schema_version": "dream/simulated_active_inspection_capture/v2",
        "capture_id": capture_id,
        "capture_mode": (
            "active_arrival_highres_camera_sweep"
            if bool(camera_sweep_enabled) and nominal_focus_point is not None
            else "active_arrival_highres_burst"
        ),
        "source_frame": int(source_frame),
        "target_object_id": target_id,
        "target_object": target,
        "navigation_command": navigation_command,
        "navigation_execution": navigation_execution,
        "requested_resolution": [int(width), int(height)],
        "actual_resolution": [int(selected["width"]), int(selected["height"])],
        "burst_count": len(candidates),
        "selected_burst_index": int(selected["burst_index"]),
        "selected_quality": {key: selected[key] for key in quality_keys},
        "camera_framing": camera_framing,
        "camera_orientation_sweep": {
            "enabled": bool(camera_sweep_enabled),
            "base_position_held_fixed": True,
            "candidate_count": len(candidates),
            "yaw_offsets_deg": list(
                parse_camera_sweep_offsets_degrees(
                    camera_sweep_yaw_offsets_deg,
                    field_name="camera_sweep_yaw_offsets_deg",
                )
            ),
            "pitch_offsets_deg": list(
                parse_camera_sweep_offsets_degrees(
                    camera_sweep_pitch_offsets_deg,
                    field_name="camera_sweep_pitch_offsets_deg",
                )
            ),
            "selected_candidate_id": selected["candidate_id"],
            "selected_yaw_offset_deg": selected["yaw_offset_deg"],
            "selected_pitch_offset_deg": selected["pitch_offset_deg"],
            "selection_policy": "support_contract_first_then_visual_quality",
        },
        "support_view_contract": support_view_contract,
        "candidates": candidates,
        "ground_truth_used": False,
    }
    _atomic_json(capture_dir / "capture_info.json", info)
    return {**info, "capture_dir": str(capture_dir)}


def export_dataset(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).expanduser().resolve()
    stop_signal_path = Path(args.stop_signal_path).expanduser().resolve() if args.stop_signal_path else None
    navigation_arrival_contract = navigation_arrival_policy(
        frontier_arrival_distance_m=args.frontier_arrival_distance_m,
        inspection_arrival_distance_m=args.inspection_navigation_arrival_distance_m,
    )
    if (
        not math.isfinite(float(args.camera_near_obstacle_median_threshold_m))
        or float(args.camera_near_obstacle_median_threshold_m) <= 0.0
    ):
        raise ValueError(
            "--camera-near-obstacle-median-threshold-m must be finite and positive"
        )
    if int(args.camera_near_obstacle_max_consecutive_frames) < 0:
        raise ValueError(
            "--camera-near-obstacle-max-consecutive-frames must be non-negative"
        )
    robot_model = args.robot_model.strip().lower()
    if args.trajectory_mode in ROBOT_TRAJECTORY_MODES and robot_model not in SUPPORTED_ROBOT_MODELS:
        supported = ", ".join(sorted(SUPPORTED_ROBOT_MODELS))
        raise ValueError(
            f"Unsupported OmniGibson robot model '{args.robot_model}'. "
            f"Supported local models for this adapter: {supported}. "
            "The DREAM reference robot is not an OmniGibson asset yet; use '--robot-model fetch' "
            "until the Ranger Mini V3 + xArm6 asset is imported."
        )
    args.robot_model = robot_model
    dynamic_schedule = (
        load_dynamic_schedule(args.dynamic_object_schedule)
        if args.dynamic_object_schedule
        else None
    )
    if dynamic_schedule is not None and not args.export_ground_truth:
        raise ValueError("--dynamic-object-schedule requires --export-ground-truth")
    dirs = {
        "rgb": output_dir / "rgb",
        "depth": output_dir / "depth_pro_results",
        "intrinsics": output_dir / "intrinsics",
        "camera_pose": output_dir / "camera_pose",
        "world_to_camera": output_dir / "world_to_camera",
    }
    if args.enable_lidar:
        dirs["lidar_scan"] = output_dir / "lidar" / "scan"
        dirs["lidar_pose"] = output_dir / "lidar" / "pose"
    if args.write_live_frame_markers:
        dirs["live_frames"] = output_dir / "live_frames"
    if args.inspection_capture_width > 0 and args.inspection_capture_height > 0:
        dirs["inspection_captures"] = output_dir / "inspection_captures"
    gt_modalities = [
        item.strip()
        for item in str(args.ground_truth_modalities).split(",")
        if item.strip()
    ] if args.export_ground_truth else []
    for modality in gt_modalities:
        dirs[f"gt_{modality}"] = output_dir / "ground_truth" / "frames" / modality
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    if args.headless:
        gm.HEADLESS = True
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = bool(args.export_ground_truth or args.open_doors_on_start)
    gm.ENABLE_TRANSITION_RULES = False

    sensor_modalities = ["rgb", "depth_linear"]
    sensor_modalities.extend(item for item in gt_modalities if item not in sensor_modalities)
    if args.enable_lidar:
        install_scan_sensor_usd_guard()
    visual_robot_usd = None
    visual_robot_meta: dict[str, Any] | None = None
    if args.visual_robot_urdf:
        visual_robot_usd, visual_robot_meta = convert_visual_robot_urdf_to_usd(
            args.visual_robot_urdf,
            output_dir / "s2_lansi_combined_visual.usd",
            viewer_width=args.image_width,
            viewer_height=args.image_height,
        )
    cfg = make_cfg(
        scene=args.scene,
        image_height=args.image_height,
        image_width=args.image_width,
        quick_load=args.quick_load,
        trajectory_mode=args.trajectory_mode,
        robot_model=robot_model,
        modalities=sensor_modalities,
        enable_lidar=args.enable_lidar,
        lidar_height=args.lidar_height,
        lidar_min_range=args.lidar_min_range,
        lidar_max_range=args.lidar_max_range,
        lidar_horizontal_resolution_deg=args.lidar_horizontal_resolution_deg,
        visual_robot_usd=visual_robot_usd,
        dynamic_objects=object_configs(dynamic_schedule) if dynamic_schedule else None,
        trav_map_with_objects=args.trav_map_with_objects,
    )
    env = og.Environment(configs=cfg)
    renderer_configuration = configure_renderer_anti_aliasing(args.anti_aliasing_mode)
    _atomic_json(
        output_dir / "renderer_configuration.json",
        {
            "schema_version": "pbd-ag/renderer-configuration/v1",
            **renderer_configuration,
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
        },
    )
    sensor = env.external_sensors["dream_cam"]
    lidar_sensor = env.external_sensors.get("dream_lidar") if args.enable_lidar else None
    robot = env.robots[0] if args.trajectory_mode in ROBOT_TRAJECTORY_MODES else None
    scene_door_initialization = initialize_scene_doors_open(
        env,
        enabled=args.open_doors_on_start,
        seed=args.seed,
    )
    _atomic_json(
        output_dir / "scene_initialization.json",
        {
            "schema_version": "pbd-ag/scene-initialization/v1",
            "scene": args.scene,
            "door_initialization": scene_door_initialization,
        },
    )
    visual_robot = (
        env.scene.object_registry("name", "dream_s2_lansi_visual", None)
        if visual_robot_usd
        else None
    )
    if visual_robot_usd and visual_robot is None:
        raise RuntimeError("S2 + LANSI visual USD was not loaded into the OmniGibson scene")

    if robot is None:
        for _ in range(args.settle_steps):
            env.step([])
        viewpoints = sample_viewpoints(
            scene=env.scene,
            num_frames=args.num_frames,
            camera_height=args.camera_height,
            seed=args.seed,
            look_mode=args.look_mode,
            pitch_deg=args.pitch_deg,
        )
    elif args.trajectory_mode == "robot_path":
        viewpoints = sample_robot_path_viewpoints(
            scene=env.scene,
            robot=robot,
            num_frames=args.num_frames,
            seed=args.seed,
            camera_height=args.camera_height,
            camera_forward_offset=args.robot_camera_forward_offset,
            camera_lateral_offset=args.robot_camera_lateral_offset,
            look_ahead=args.robot_camera_look_ahead,
            pitch_deg=args.pitch_deg,
            min_path_distance=args.robot_min_path_distance,
            max_attempts=args.robot_path_attempts,
        )
    elif args.trajectory_mode == "robot_explore":
        viewpoints = sample_robot_exploration_viewpoints(
            scene=env.scene,
            robot=robot,
            num_frames=args.num_frames,
            seed=args.seed,
            camera_height=args.camera_height,
            camera_forward_offset=args.robot_camera_forward_offset,
            camera_lateral_offset=args.robot_camera_lateral_offset,
            look_ahead=args.robot_camera_look_ahead,
            pitch_deg=args.pitch_deg,
            min_goal_distance=args.explore_min_goal_distance,
            goal_candidates=args.explore_goal_candidates,
            max_goals=args.explore_num_goals,
            fallback_min_path_distance=args.robot_min_path_distance,
            fallback_max_attempts=args.robot_path_attempts,
        )
    else:
        if not args.exploration_control_dir:
            raise ValueError("--trajectory-mode dream_frontier requires --exploration-control-dir")
        viewpoints = dream_frontier_viewpoint_generator(scene=env.scene, robot=robot, args=args)

    dynamic_viewpoints = args.trajectory_mode == "dream_frontier"
    if dynamic_viewpoints:
        viewpoint_iterator = iter(viewpoints)
        first_viewpoint = next(viewpoint_iterator)
        viewpoints_for_capture = chain([first_viewpoint], viewpoint_iterator)
    else:
        first_viewpoint = viewpoints[0] if viewpoints else None
        viewpoints_for_capture = viewpoints

    if robot is not None and first_viewpoint is not None:
        first = first_viewpoint
        robot.set_position_orientation(
            position=th.tensor(first["base_position"], dtype=th.float32),
            orientation=th.tensor(first["base_orientation"], dtype=th.float32),
            frame="world",
        )
        sensor.set_position_orientation(
            position=th.tensor(first["position"], dtype=th.float32),
            orientation=th.tensor(first["orientation"], dtype=th.float32),
            frame="world",
        )
        if lidar_sensor is not None:
            lidar_position, lidar_orientation = lidar_pose_from_base(
                first["base_position"], first["base_yaw"], args.lidar_height
            )
            lidar_sensor.set_position_orientation(
                position=th.tensor(lidar_position, dtype=th.float32),
                orientation=th.tensor(lidar_orientation, dtype=th.float32),
                frame="world",
            )
        for _ in range(args.settle_steps):
            zero_action = {robot.name: th.zeros(robot.action_dim, dtype=th.float32)}
            env.step(zero_action)
        robot.set_position_orientation(
            position=th.tensor(first["base_position"], dtype=th.float32),
            orientation=th.tensor(first["base_orientation"], dtype=th.float32),
            frame="world",
        )
        sensor.set_position_orientation(
            position=th.tensor(first["position"], dtype=th.float32),
            orientation=th.tensor(first["orientation"], dtype=th.float32),
            frame="world",
        )
        if args.hide_proxy_robot:
            robot.visible = False
        set_visual_robot_pose(visual_robot, first["base_position"], first["base_yaw"])
        if not args.headless:
            set_follow_viewer_camera(first["base_position"], first["base_yaw"])

    if not dynamic_viewpoints:
        save_capture_map(env.scene, viewpoints, output_dir)
    dynamic_states = initial_states(dynamic_schedule) if dynamic_schedule else {}
    surface_placement_records = _resolve_initial_surface_placements(env, dynamic_states)
    if surface_placement_records:
        surface_placement_manifest = build_surface_placement_manifest(
            surface_placement_records
        )
        _atomic_json(
            output_dir / "surface_placement_manifest.json",
            surface_placement_manifest,
        )
        require_valid_surface_placement_manifest(surface_placement_manifest)
    if args.export_ground_truth:
        gt_dir = output_dir / "ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        traversability = as_numpy(env.scene.trav_map.floor_map[0])
        np.save(gt_dir / "traversability.npy", traversability)
        (gt_dir / "navigation_source.json").write_text(
            json.dumps(
                {
                    "resolution_m": float(env.scene.trav_map.map_resolution),
                    "map_size": int(env.scene.trav_map.map_size),
                    "floor": 0,
                    "source": "OmniGibson InteractiveTraversableScene.trav_map",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    object_summary = save_object_summary(env, output_dir, include_relations=args.export_ground_truth)
    if dynamic_schedule:
        # Annotate only explicitly scheduled benchmark props. The simulator
        # category remains untouched and continues to identify the loaded
        # asset; evaluation_class_name records what can actually be inferred
        # from pixels under the frozen Observable-GT protocol.
        scheduled_by_name = {
            str(state.get("simulator_name") or ""): state
            for state in dynamic_states.values()
            if str(state.get("simulator_name") or "")
        }
        for record in object_summary.get("objects", []):
            scheduled_state = scheduled_by_name.get(str(record.get("name") or ""))
            if scheduled_state is None:
                continue
            record["simulator_asset_category"] = record.get("category")
            record["evaluation_class_name"] = scheduled_state.get(
                "evaluation_class_name"
            ) or scheduled_state.get("class_name")
        (output_dir / "omnigibson_objects.json").write_text(
            json.dumps(object_summary, indent=2),
            encoding="utf-8",
        )
    dynamic_events_by_frame: dict[int, list[dict[str, Any]]] = {}
    if dynamic_schedule:
        for event in dynamic_schedule["events"]:
            dynamic_events_by_frame.setdefault(int(event["frame"]), []).append(event)
    dynamic_event_log: list[dict[str, Any]] = []
    dynamic_timeline: list[dict[str, Any]] = []
    dynamic_timeline_path = output_dir / "ground_truth" / "dynamic_object_timeline.json"

    frames = []
    cameras: dict[str, Any] = {}
    preview_paths = []
    stop_requested = False
    stop_payload: dict[str, Any] | None = None
    inspection_captures: list[dict[str, Any]] = []
    attempted_inspection_viewpoints: set[tuple[str, str, int]] = set()
    sensor_warmup: dict[str, Any] = {
        "attempted": False,
        "ready": False,
        "render_steps": 0,
        "valid_depth_ratio": 0.0,
    }
    rgbd_settle_records: list[dict[str, Any]] = []
    previous_export_rgb: np.ndarray | None = None
    previous_export_depth: np.ndarray | None = None
    previous_export_intrinsics: np.ndarray | None = None
    previous_export_camera_pose: np.ndarray | None = None
    previous_export_sensor_position: np.ndarray | None = None
    previous_export_sensor_orientation: np.ndarray | None = None
    previous_export_lidar_ranges: np.ndarray | None = None
    previous_export_lidar_pose: np.ndarray | None = None
    previous_export_ground_truth: dict[str, Any] | None = None
    previous_export_ground_truth_info: Any | None = None

    robot_trajectory = []
    captured_viewpoints: list[Any] = []
    sensor_config = {
        "trajectory_mode": args.trajectory_mode,
        "controlled_navigation": (
            load_controlled_navigation_script(args.controlled_navigation_script)
            if args.controlled_navigation_script
            else None
        ),
        "sensor_name": "dream_cam",
        "modalities": sensor_modalities,
        "sensor_profile": args.sensor_profile,
        "sensor_fps": args.sensor_fps,
        "lidar_enabled": bool(lidar_sensor is not None),
        "hide_proxy_robot": bool(args.hide_proxy_robot),
        "image_width": args.image_width,
        "image_height": args.image_height,
        "depth_scale": 1000.0,
        "max_depth_export_m": args.max_depth_export,
        "stale_rgbd_guard": {
            "enabled": bool(args.stale_rgbd_guard),
            "max_extra_render_steps": int(args.stale_rgbd_max_extra_render_steps),
            "translation_threshold_m": float(args.stale_rgbd_translation_threshold_m),
            "rotation_threshold_deg": float(args.stale_rgbd_rotation_threshold_deg),
            "depth_atol_m": float(args.stale_rgbd_depth_atol_m),
            "duplicate_pixel_ratio": float(args.stale_rgbd_duplicate_pixel_ratio),
            "max_depth_mae_m": float(args.stale_rgbd_max_depth_mae_m),
            "sensor_pose_command_translation_tolerance_m": float(
                args.sensor_pose_command_translation_tolerance_m
            ),
            "sensor_pose_command_rotation_tolerance_deg": float(
                args.sensor_pose_command_rotation_tolerance_deg
            ),
            "uses_simulator_ground_truth": False,
        },
        "inspection_capture": {
            "enabled": args.inspection_capture_width > 0 and args.inspection_capture_height > 0,
            "width": args.inspection_capture_width,
            "height": args.inspection_capture_height,
            "burst_count": args.inspection_capture_burst_count,
            "trigger": "inspect_support_object_goal_reached",
            "min_projected_support_area_ratio": float(
                args.inspection_min_projected_support_area_ratio
            ),
            "class_min_projected_support_area_ratio": dict(
                args.inspection_class_min_projected_support_area_ratio
            ),
        },
        "navigation_arrival": navigation_arrival_contract,
        "camera_pose_convention": "camera_pose/*.npy is OpenCV camera-to-world T_wc for DREAM",
        "robot_model": args.robot_model if robot is not None else None,
        "navigation_executor_traversability": {
            "with_scene_objects": bool(args.trav_map_with_objects),
            "source": (
                "floor_trav_0.png"
                if args.trav_map_with_objects
                else "floor_trav_no_obj_0.png"
            ),
            "obstacle_avoidance_source": (
                "live planar LiDAR occupancy"
                if lidar_sensor is not None
                else "executor traversability only"
            ),
            "ground_truth_semantics_used": False,
        },
        "scene_initialization": {
            "doors_opened_before_exploration": bool(args.open_doors_on_start),
            "manifest_path": str(output_dir / "scene_initialization.json"),
            "algorithm_input": False,
        },
        "embodiment": {
            "requested_demo_platform": "S2 mobile base + Lens/Lansi upper-body robot",
            "simulated_robot": args.robot_model if robot is not None else None,
            "visible_robot": "S2 + LANSI dual-arm visual URDF" if visual_robot is not None else None,
            "visible_robot_import": visual_robot_meta,
            "role": "visible S2+LANSI model with a hidden OmniGibson traversability proxy",
            "proxy_visuals_hidden_from_rgb": bool(args.hide_proxy_robot and robot is not None),
        },
        "camera_mount": (
            {
                "parent_frame": "robot_base",
                "forward_offset_m": args.robot_camera_forward_offset,
                "lateral_offset_m": args.robot_camera_lateral_offset,
                "height_offset_m": args.camera_height,
                "look_ahead_m": args.robot_camera_look_ahead,
                "pitch_deg": args.pitch_deg,
            }
            if robot is not None
            else {
                "parent_frame": "world",
                "height_m": args.camera_height,
                "look_mode": args.look_mode,
                "pitch_deg": args.pitch_deg,
            }
        ),
        "dream_reference_notes": {
            "hardware": "DREAM reference hardware uses Ranger Mini V3 + xArm6 + Livox MID-360 + Intel RealSense D435i.",
            "rgbd_profile": "DREAM ROS launch files include D435i low profile 424x240x15 and high profile 1280x720x15.",
            "sim_note": "This adapter uses an OmniGibson robot as a navigation proxy plus an external RGB-D camera driven by robot base poses. Exact S2 + upper-body morphology requires a complete upper-body URDF/mesh asset and URDF-to-USD import.",
        },
        "data_provenance": {
            "rgb": "OmniGibson VisionSensor physically rendered observation",
            "depth": "OmniGibson VisionSensor depth_linear rendered observation",
            "intrinsics": "VisionSensor intrinsic matrix",
            "pose": (
                "VisionSensor actual world pose queried with each RGB-D observation; "
                "per-frame command residual is audited; downstream pose protocol may add noise/drift"
            ),
            "semantic_labels_used_by_algorithm": False,
            "simulator_object_state_used_by_algorithm": False,
            "simulator_traversability_used_for_path_execution": args.trajectory_mode in ROBOT_TRAJECTORY_MODES,
            "simulator_traversability_includes_scene_objects": bool(
                args.trav_map_with_objects
            ),
            "lidar": (
                "OmniGibson ScanSensor ray-cast observation"
                if lidar_sensor is not None
                else "not enabled"
            ),
        },
        "lidar": (
            {
                "enabled": True,
                "sensor_type": "ScanSensor",
                "modalities": ["scan"],
                "height_m": args.lidar_height,
                "min_range_m": args.lidar_min_range,
                "max_range_m": args.lidar_max_range,
                "horizontal_fov_deg": 360.0,
                "horizontal_resolution_deg": args.lidar_horizontal_resolution_deg,
                "use_by_semantic_mapper": False,
            }
            if lidar_sensor is not None
            else {"enabled": False}
        ),
    }
    (output_dir / "sim_sensor_config.json").write_text(
        json.dumps(sensor_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    previous_viewpoint: Any | None = None
    camera_near_obstacle_consecutive_frames = 0
    for idx, viewpoint in enumerate(viewpoints_for_capture):
        if stop_signal_path is not None and stop_signal_path.exists():
            stop_requested = True
            try:
                stop_payload = json.loads(stop_signal_path.read_text(encoding="utf-8"))
            except Exception:
                stop_payload = {"stop_signal_path": str(stop_signal_path)}
            print("[capture] stop requested before next frame:", stop_payload)
            break

        for event in dynamic_events_by_frame.get(idx, []):
            record = _apply_dynamic_event(env, dynamic_states, event)
            dynamic_event_log.append(record)
            print(
                f"[capture] withheld dynamic GT event frame={idx} "
                f"type={record['type']} object={record['object_id']}",
                flush=True,
            )

        if isinstance(viewpoint, dict):
            if (
                robot is not None
                and args.visualize_robot_motion
                and idx > 0
                and isinstance(previous_viewpoint, dict)
            ):
                visualize_robot_motion_between_viewpoints(
                    robot=robot,
                    sensor=sensor,
                    visual_robot=visual_robot,
                    previous_viewpoint=previous_viewpoint,
                    current_viewpoint=viewpoint,
                    args=args,
                )
            position = viewpoint["position"]
            orientation = viewpoint["orientation"]
            if robot is not None:
                robot.set_position_orientation(
                    position=th.tensor(viewpoint["base_position"], dtype=th.float32),
                    orientation=th.tensor(viewpoint["base_orientation"], dtype=th.float32),
                    frame="world",
                )
                set_visual_robot_pose(visual_robot, viewpoint["base_position"], viewpoint["base_yaw"])
                if not args.headless:
                    set_follow_viewer_camera(viewpoint["base_position"], viewpoint["base_yaw"])
        else:
            position, orientation = viewpoint

        sensor.set_position_orientation(
            position=th.tensor(position, dtype=th.float32),
            orientation=th.tensor(orientation, dtype=th.float32),
            frame="world",
        )
        lidar_position = None
        lidar_orientation = None
        if lidar_sensor is not None:
            if isinstance(viewpoint, dict):
                lidar_position, lidar_orientation = lidar_pose_from_base(
                    viewpoint["base_position"], viewpoint["base_yaw"], args.lidar_height
                )
            else:
                lidar_position = np.asarray(position, dtype=np.float32).copy()
                lidar_position[2] = float(args.lidar_height)
                lidar_orientation = np.asarray(orientation, dtype=np.float32)
            lidar_sensor.set_position_orientation(
                position=th.tensor(lidar_position, dtype=th.float32),
                orientation=th.tensor(lidar_orientation, dtype=th.float32),
                frame="world",
            )

        # RTX render products may briefly return an empty depth buffer during
        # initialization. Warm up at the first commanded pose so startup frames
        # do not consume the experiment's observation budget.
        if idx == 0 and args.sensor_warmup_max_render_steps > 0:
            sensor_warmup["attempted"] = True
            for warmup_step in range(1, args.sensor_warmup_max_render_steps + 1):
                og.sim.render()
                warmup_obs, _ = sensor.get_obs()
                warmup_depth = as_numpy(warmup_obs["depth_linear"]).squeeze()
                valid_depth = np.isfinite(warmup_depth) & (warmup_depth > 0.0)
                valid_ratio = float(np.mean(valid_depth)) if valid_depth.size else 0.0
                sensor_warmup.update(
                    render_steps=warmup_step,
                    valid_depth_ratio=valid_ratio,
                )
                if valid_ratio >= args.sensor_warmup_min_valid_depth_ratio:
                    sensor_warmup["ready"] = True
                    print(
                        "[capture] RGB-D sensor ready after "
                        f"{warmup_step} render steps (valid_depth_ratio={valid_ratio:.4f})",
                        flush=True,
                    )
                    break
            if not sensor_warmup["ready"]:
                print(
                    "[capture] WARNING: RGB-D warmup ended without valid depth; "
                    "the first captured frame may be empty.",
                    flush=True,
                )
        for _ in range(args.render_steps):
            og.sim.render()

        if dynamic_schedule:
            dynamic_timeline.append(
                {"frame": int(idx), "objects": _snapshot_dynamic_states(env, dynamic_states)}
            )
            _atomic_json(
                dynamic_timeline_path,
                {
                    "schema_version": "pbd-ag/dynamic-ground-truth/v1",
                    "schedule_source": dynamic_schedule["source_path"],
                    "frames": dynamic_timeline,
                    "applied_events": dynamic_event_log,
                    "ground_truth_used_by_algorithm": False,
                },
            )

        # Persist the sensor's actual world pose, not merely the commanded pose.
        # This keeps the image/pose contract valid even if a simulator pose
        # command is applied one render later than expected.
        commanded_camera_pose = camera_pose_opengl_to_opencv(position, orientation)
        obs, obs_info = sensor.get_obs()
        sensor_position_raw, sensor_orientation_raw = sensor.get_position_orientation()
        sensor_position = as_numpy(sensor_position_raw).astype(np.float32).reshape(3)
        sensor_orientation = as_numpy(sensor_orientation_raw).astype(np.float32).reshape(4)
        camera_pose = camera_pose_opengl_to_opencv(sensor_position, sensor_orientation)
        sensor_pose_command_residual = camera_pose_delta(commanded_camera_pose, camera_pose)
        initial_sensor_pose_command_residual = dict(sensor_pose_command_residual)
        sensor_pose_command_pending = bool(
            sensor_pose_command_residual["translation_m"]
            > float(args.sensor_pose_command_translation_tolerance_m)
            or sensor_pose_command_residual["rotation_deg"]
            > float(args.sensor_pose_command_rotation_tolerance_deg)
        )
        initial_sensor_pose_command_pending = sensor_pose_command_pending

        def unpack_rgbd(observation: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            observation_rgb = as_numpy(observation["rgb"])
            if observation_rgb.shape[-1] == 4:
                observation_rgb = observation_rgb[..., :3]
            observation_rgb = np.clip(observation_rgb, 0, 255).astype(np.uint8)
            observation_depth = as_numpy(observation["depth_linear"]).squeeze().astype(np.float32)
            observation_depth[~np.isfinite(observation_depth)] = 0.0
            observation_depth[
                (observation_depth < 0.0) | (observation_depth > args.max_depth_export)
            ] = 0.0
            return observation_rgb, observation_depth

        rgb, depth = unpack_rgbd(obs)
        initial_guard = evaluate_stale_rgbd_frame(
            previous_export_depth,
            depth,
            previous_export_camera_pose,
            camera_pose,
            translation_threshold_m=args.stale_rgbd_translation_threshold_m,
            rotation_threshold_deg=args.stale_rgbd_rotation_threshold_deg,
            depth_atol_m=args.stale_rgbd_depth_atol_m,
            duplicate_pixel_ratio=args.stale_rgbd_duplicate_pixel_ratio,
            max_depth_mae_m=args.stale_rgbd_max_depth_mae_m,
        )
        final_guard = initial_guard
        extra_render_steps = 0
        if args.stale_rgbd_guard:
            while (
                bool(final_guard["reject"]) or sensor_pose_command_pending
            ) and extra_render_steps < int(args.stale_rgbd_max_extra_render_steps):
                # A pure render() can leave an RTX render product backed by the
                # preceding Fabric transform even though the queried sensor
                # pose has already changed. Advance one simulator tick and
                # re-apply every commanded sensor pose before sampling again.
                # This does not advance the DREAM policy or publish a frame.
                og.sim.step()
                if isinstance(viewpoint, dict) and robot is not None:
                    robot.set_position_orientation(
                        position=th.tensor(
                            viewpoint["base_position"], dtype=th.float32
                        ),
                        orientation=th.tensor(
                            viewpoint["base_orientation"], dtype=th.float32
                        ),
                        frame="world",
                    )
                sensor.set_position_orientation(
                    position=th.tensor(position, dtype=th.float32),
                    orientation=th.tensor(orientation, dtype=th.float32),
                    frame="world",
                )
                if lidar_sensor is not None:
                    lidar_sensor.set_position_orientation(
                        position=th.tensor(lidar_position, dtype=th.float32),
                        orientation=th.tensor(lidar_orientation, dtype=th.float32),
                        frame="world",
                    )
                og.sim.render()
                obs, obs_info = sensor.get_obs()
                sensor_position_raw, sensor_orientation_raw = sensor.get_position_orientation()
                sensor_position = as_numpy(sensor_position_raw).astype(np.float32).reshape(3)
                sensor_orientation = as_numpy(sensor_orientation_raw).astype(np.float32).reshape(4)
                camera_pose = camera_pose_opengl_to_opencv(sensor_position, sensor_orientation)
                sensor_pose_command_residual = camera_pose_delta(
                    commanded_camera_pose, camera_pose
                )
                sensor_pose_command_pending = bool(
                    sensor_pose_command_residual["translation_m"]
                    > float(args.sensor_pose_command_translation_tolerance_m)
                    or sensor_pose_command_residual["rotation_deg"]
                    > float(args.sensor_pose_command_rotation_tolerance_deg)
                )
                rgb, depth = unpack_rgbd(obs)
                extra_render_steps += 1
                final_guard = evaluate_stale_rgbd_frame(
                    previous_export_depth,
                    depth,
                    previous_export_camera_pose,
                    camera_pose,
                    translation_threshold_m=args.stale_rgbd_translation_threshold_m,
                    rotation_threshold_deg=args.stale_rgbd_rotation_threshold_deg,
                    depth_atol_m=args.stale_rgbd_depth_atol_m,
                    duplicate_pixel_ratio=args.stale_rgbd_duplicate_pixel_ratio,
                    max_depth_mae_m=args.stale_rgbd_max_depth_mae_m,
                )

        recovered_with_previous_packet = False
        settle_metadata = {
            "guard_enabled": bool(args.stale_rgbd_guard),
            "initial_stale_detected": bool(initial_guard["reject"]),
            "extra_render_steps": int(extra_render_steps),
            "resolved_after_extra_render": bool(
                (initial_guard["reject"] or initial_sensor_pose_command_pending)
                and not final_guard["reject"]
                and not sensor_pose_command_pending
            ),
            "unresolved_stale_at_limit": bool(final_guard["reject"]),
            "initial_sensor_pose_command_pending": initial_sensor_pose_command_pending,
            "unresolved_sensor_pose_command_at_limit": sensor_pose_command_pending,
            "initial_evidence": initial_guard,
            "final_evidence": final_guard,
            "initial_sensor_pose_command_residual": initial_sensor_pose_command_residual,
            "final_sensor_pose_command_residual": sensor_pose_command_residual,
            "recovered_with_previous_sensor_packet": False,
            "ground_truth_used": False,
        }
        if initial_guard["reject"] or initial_sensor_pose_command_pending:
            outcome = (
                "resolved"
                if not final_guard["reject"] and not sensor_pose_command_pending
                else "UNRESOLVED"
            )
            print(
                f"[capture] RGB-D / sensor-pose settle at frame {idx}: {outcome} after "
                f"{extra_render_steps} extra render/get_obs steps",
                flush=True,
            )
        if args.stale_rgbd_guard and (final_guard["reject"] or sensor_pose_command_pending):
            previous_packet_available = all(
                value is not None
                for value in (
                    previous_viewpoint,
                    previous_export_rgb,
                    previous_export_depth,
                    previous_export_intrinsics,
                    previous_export_camera_pose,
                    previous_export_sensor_position,
                    previous_export_sensor_orientation,
                )
            )
            if previous_packet_available:
                # Preserve the dense frame-marker contract without ever pairing
                # a new pose with a stale image. Reuse the preceding *complete*
                # packet, including base/camera/LiDAR poses and withheld labels.
                # This is equivalent to one stationary repeated observation and
                # is explicitly audited below.
                recovered_with_previous_packet = True
                viewpoint = deepcopy(previous_viewpoint)
                rgb = previous_export_rgb.copy()
                depth = previous_export_depth.copy()
                k = previous_export_intrinsics.copy()
                camera_pose = previous_export_camera_pose.copy()
                sensor_position = previous_export_sensor_position.copy()
                sensor_orientation = previous_export_sensor_orientation.copy()
                if isinstance(viewpoint, dict):
                    position = np.asarray(viewpoint["position"], dtype=np.float32)
                    orientation = np.asarray(viewpoint["orientation"], dtype=np.float32)
                    if lidar_sensor is not None:
                        lidar_position, lidar_orientation = lidar_pose_from_base(
                            viewpoint["base_position"],
                            viewpoint["base_yaw"],
                            args.lidar_height,
                        )
                else:
                    position = sensor_position.copy()
                    orientation = sensor_orientation.copy()
                settle_metadata["recovered_with_previous_sensor_packet"] = True
                settle_metadata["recovery_action"] = (
                    "reuse_previous_complete_sensor_and_pose_packet"
                )
                print(
                    f"[capture] frame {idx}: reusing the preceding complete "
                    "sensor/pose packet after the RTX buffer remained stale",
                    flush=True,
                )
            else:
                failure_payload = {
                    "schema_version": "dream/stale-rgbd-capture-failure/v1",
                    "frame": int(idx),
                    "settle": settle_metadata,
                    "action": "frame_not_published_no_previous_complete_packet",
                    "ground_truth_used": False,
                }
                _atomic_json(
                    output_dir / "stale_rgbd_capture_failure.json", failure_payload
                )
                raise RuntimeError(
                    "RGB-D observation / sensor-pose command did not settle after "
                    f"{extra_render_steps} extra render/get_obs steps at frame {idx}; "
                    "no preceding complete packet was available for safe recovery"
                )
        else:
            k = as_numpy(sensor.intrinsic_matrix).astype(np.float32)
        rgbd_settle_records.append(settle_metadata)

        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        world_to_camera = np.linalg.inv(camera_pose).astype(np.float32)

        if isinstance(viewpoint, dict) and "inspection_captures" in dirs:
            execution = viewpoint.get("navigation_execution") or {}
            command = viewpoint.get("navigation_command") or {}
            target_id = str(execution.get("target_object_id") or command_target_id(command) or "")
            attempt_identity = active_inspection_attempt_to_capture(
                command,
                execution,
                attempted_inspection_viewpoints,
            )
            if attempt_identity is not None:
                record = capture_high_resolution_inspection(
                    sensor=sensor,
                    viewpoint=viewpoint,
                    output_root=dirs["inspection_captures"],
                    source_frame=idx,
                    width=args.inspection_capture_width,
                    height=args.inspection_capture_height,
                    burst_count=args.inspection_capture_burst_count,
                    render_steps=args.inspection_capture_render_steps,
                    max_depth_m=args.max_depth_export,
                    min_projected_support_area_ratio=args.inspection_min_projected_support_area_ratio,
                    min_projected_surface_coverage=args.inspection_min_projected_surface_coverage,
                    min_depth_consistent_surface_ratio=args.inspection_min_depth_consistent_surface_ratio,
                    image_margin_ratio=args.inspection_image_margin_ratio,
                    class_min_projected_support_area_ratio=(
                        args.inspection_class_min_projected_support_area_ratio
                    ),
                    class_min_depth_consistent_surface_ratio=(
                        args.inspection_class_min_depth_consistent_surface_ratio
                    ),
                    support_focus_classes=args.inspection_support_focus_classes,
                    support_focus_height_offsets_m=(
                        args.inspection_support_focus_height_offsets_m
                    ),
                    camera_sweep_enabled=args.inspection_camera_sweep,
                    camera_sweep_yaw_offsets_deg=(
                        args.inspection_camera_sweep_yaw_offsets_deg
                    ),
                    camera_sweep_pitch_offsets_deg=(
                        args.inspection_camera_sweep_pitch_offsets_deg
                    ),
                )
                attempted_inspection_viewpoints.add(attempt_identity)
                inspection_captures.append(record)
                _atomic_json(
                    dirs["inspection_captures"] / "index.json",
                    {
                        "schema_version": "dream/simulated_active_inspection_index/v1",
                        "capture_count": len(inspection_captures),
                        "captures": inspection_captures,
                        "ground_truth_used": False,
                    },
                )
                print(
                    f"[capture] active inspection {target_id}: "
                    f"{record['actual_resolution'][0]}x{record['actual_resolution'][1]} "
                    f"burst={record['burst_count']}",
                    flush=True,
                )

        stem = f"{idx:06d}"
        image_name = f"{stem}.png"
        rgb_path = dirs["rgb"] / image_name
        depth_path = dirs["depth"] / f"{stem}_depth.png"
        depth_vis_path = dirs["depth"] / f"{stem}_depth_vis.png"
        focal_path = dirs["depth"] / f"{stem}_focal.txt"
        intrinsics_path = dirs["intrinsics"] / f"{stem}.npy"
        camera_pose_path = dirs["camera_pose"] / f"{stem}.npy"
        world_to_camera_path = dirs["world_to_camera"] / f"{stem}.npy"

        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(depth_mm).save(depth_path)
        np.save(intrinsics_path, k)
        np.save(camera_pose_path, camera_pose)
        np.save(world_to_camera_path, world_to_camera)
        focal_path.write_text(f"{float(k[0, 0]):.8f}\n", encoding="utf-8")

        lidar_frame = None
        ranges_m = None
        lidar_pose_matrix = None
        if lidar_sensor is not None:
            if recovered_with_previous_packet:
                if previous_export_lidar_ranges is None or previous_export_lidar_pose is None:
                    raise RuntimeError(
                        "safe stale-RGB-D recovery requires the preceding LiDAR packet"
                    )
                ranges_m = previous_export_lidar_ranges.copy()
                lidar_pose_matrix = previous_export_lidar_pose.copy()
            else:
                lidar_obs, _lidar_info = lidar_sensor.get_obs()
                normalized_scan = as_numpy(lidar_obs["scan"]).astype(np.float32).reshape(-1)
                ranges_m = (
                    normalized_scan
                    * (float(args.lidar_max_range) - float(args.lidar_min_range))
                    + float(args.lidar_min_range)
                ).astype(np.float32)
                lidar_pose_matrix = matrix_from_pose(lidar_position, lidar_orientation)
            lidar_scan_path = dirs["lidar_scan"] / f"{stem}.npy"
            lidar_pose_path = dirs["lidar_pose"] / f"{stem}.npy"
            np.save(lidar_scan_path, ranges_m)
            np.save(lidar_pose_path, lidar_pose_matrix)
            lidar_frame = {
                "scan_path": str(lidar_scan_path),
                "pose_path": str(lidar_pose_path),
                "num_rays": int(ranges_m.size),
                "min_range_m": float(args.lidar_min_range),
                "max_range_m": float(args.lidar_max_range),
                "horizontal_fov_deg": 360.0,
                "horizontal_resolution_deg": float(args.lidar_horizontal_resolution_deg),
                "range_min_observed_m": float(ranges_m.min()) if ranges_m.size else None,
                "range_median_observed_m": float(np.median(ranges_m)) if ranges_m.size else None,
                "range_max_observed_m": float(ranges_m.max()) if ranges_m.size else None,
            }

        finite = depth[depth > 0]
        depth_median_m = float(np.median(finite)) if finite.size else None
        if (
            isinstance(viewpoint, dict)
            and depth_median_m is not None
            and depth_median_m < float(args.camera_near_obstacle_median_threshold_m)
        ):
            camera_near_obstacle_consecutive_frames += 1
        else:
            camera_near_obstacle_consecutive_frames = 0
        if (
            camera_near_obstacle_consecutive_frames
            > int(args.camera_near_obstacle_max_consecutive_frames)
        ):
            raise RuntimeError(
                "camera clearance gate failed: depth median remained below "
                f"{args.camera_near_obstacle_median_threshold_m:.3f} m for "
                f"{camera_near_obstacle_consecutive_frames} consecutive frames"
            )
        if finite.size:
            depth_vis = np.clip(depth / max(args.max_depth_export, 1e-6), 0.0, 1.0)
            depth_vis = (depth_vis * 255).astype(np.uint8)
        else:
            depth_vis = np.zeros_like(depth_mm, dtype=np.uint8)
        Image.fromarray(depth_vis).save(depth_vis_path)

        if idx < args.preview_count:
            preview = np.concatenate(
                [
                    rgb,
                    cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2RGB),
                ],
                axis=1,
            )
            preview_path = output_dir / f"preview_{stem}.png"
            Image.fromarray(preview).save(preview_path)
            preview_paths.append(str(preview_path))

        cameras[str(idx)] = {
            "camera_id": idx,
            "model": "PINHOLE",
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "K": k.tolist(),
        }
        frame = {
                "image_id": idx,
                "image_name": image_name,
                "camera_id": idx,
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "camera_model": "PINHOLE",
                "camera_params": [
                    float(k[0, 0]),
                    float(k[1, 1]),
                    float(k[0, 2]),
                    float(k[1, 2]),
                ],
                "rgb_path": str(rgb_path),
                "rgb_link": str(rgb_path),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "world_to_camera_path": str(world_to_camera_path),
                "depth_path": str(depth_path),
                "depth_vis_path": str(depth_vis_path),
                "depth_focal_path": str(focal_path),
                "sim_position": sensor_position.astype(float).tolist(),
                "sim_orientation_xyzw_opengl": sensor_orientation.astype(float).tolist(),
                "commanded_sim_position": np.asarray(position).astype(float).tolist(),
                "commanded_sim_orientation_xyzw_opengl": np.asarray(orientation).astype(float).tolist(),
                "depth_min_m": float(finite.min()) if finite.size else None,
                "depth_median_m": depth_median_m,
                "depth_max_m": float(finite.max()) if finite.size else None,
                "rgbd_settle": settle_metadata,
            }
        if lidar_frame is not None:
            frame["lidar"] = lidar_frame
        if args.export_ground_truth:
            if recovered_with_previous_packet:
                ground_truth_payload = deepcopy(previous_export_ground_truth or {})
                ground_truth_info = deepcopy(previous_export_ground_truth_info or {})
            else:
                ground_truth_payload = {}
                for modality in gt_modalities:
                    if modality not in obs:
                        continue
                    if modality.startswith("bbox_"):
                        ground_truth_payload[modality] = as_jsonable(obs[modality])
                    else:
                        ground_truth_payload[modality] = as_numpy(obs[modality]).copy()
                ground_truth_info = as_jsonable(obs_info or {})
            ground_truth_paths = {}
            for modality in gt_modalities:
                if modality not in ground_truth_payload:
                    continue
                if modality.startswith("bbox_"):
                    modality_path = dirs[f"gt_{modality}"] / f"{stem}.json"
                    modality_path.write_text(
                        json.dumps(
                            ground_truth_payload[modality],
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                else:
                    modality_path = dirs[f"gt_{modality}"] / f"{stem}.npy"
                    np.save(modality_path, ground_truth_payload[modality])
                ground_truth_paths[modality] = str(modality_path)
            info_path = output_dir / "ground_truth" / "frames" / f"{stem}_labels.json"
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info_path.write_text(
                json.dumps(ground_truth_info, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            frame["ground_truth"] = {
                "pose_source": "omnigibson_world_state",
                "modalities": ground_truth_paths,
                "label_info_path": str(info_path),
            }
        if isinstance(viewpoint, dict):
            base_pose_path = output_dir / "base_pose" / f"{stem}.npy"
            camera_in_base_path = output_dir / "camera_in_base" / f"{stem}.npy"
            base_pose_path.parent.mkdir(parents=True, exist_ok=True)
            camera_in_base_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(base_pose_path, viewpoint["base_pose"])
            actual_camera_in_base = (
                np.linalg.inv(np.asarray(viewpoint["base_pose"], dtype=np.float64))
                @ camera_pose.astype(np.float64)
            ).astype(np.float32)
            np.save(camera_in_base_path, actual_camera_in_base)
            frame.update(
                {
                    "trajectory_mode": args.trajectory_mode,
                    "robot_model": args.robot_model,
                    "base_pose_path": str(base_pose_path),
                    "camera_in_base_path": str(camera_in_base_path),
                    "camera_in_base_source": "actual_sensor_world_pose_relative_to_commanded_base_pose",
                    "base_position": viewpoint["base_position"].astype(float).tolist(),
                    "base_orientation_xyzw": viewpoint["base_orientation"].astype(float).tolist(),
                    "base_yaw_rad": float(viewpoint["base_yaw"]),
                    "path_index": int(viewpoint["path_index"]),
                    "path_distance_m": float(viewpoint.get("path_distance_m", 0.0)),
                    "navigation_command": viewpoint.get("navigation_command"),
                    "navigation_execution": viewpoint.get("navigation_execution"),
                }
            )
            robot_trajectory.append(
                {
                    "frame_id": idx,
                    "image_name": image_name,
                    "base_position": frame["base_position"],
                    "base_orientation_xyzw": frame["base_orientation_xyzw"],
                    "base_yaw_rad": frame["base_yaw_rad"],
                    "camera_position": frame["sim_position"],
                    "camera_orientation_xyzw_opengl": frame["sim_orientation_xyzw_opengl"],
                    "base_pose_path": str(base_pose_path),
                    "camera_in_base_path": str(camera_in_base_path),
                    "navigation_command": frame.get("navigation_command"),
                    "navigation_execution": frame.get("navigation_execution"),
                }
            )
        else:
            frame["trajectory_mode"] = "floating_random"

        frames.append(frame)
        captured_viewpoints.append(viewpoint)
        previous_viewpoint = viewpoint
        previous_export_rgb = rgb.copy()
        previous_export_depth = depth.copy()
        previous_export_intrinsics = k.copy()
        previous_export_camera_pose = camera_pose.copy()
        previous_export_sensor_position = sensor_position.copy()
        previous_export_sensor_orientation = sensor_orientation.copy()
        if lidar_sensor is not None:
            previous_export_lidar_ranges = ranges_m.copy()
            previous_export_lidar_pose = lidar_pose_matrix.copy()
        if args.export_ground_truth:
            previous_export_ground_truth = deepcopy(ground_truth_payload)
            previous_export_ground_truth_info = deepcopy(ground_truth_info)
        if args.write_live_frame_markers:
            marker_path = dirs["live_frames"] / f"{stem}.json"
            marker_path.write_text(
                json.dumps(frame, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if stop_signal_path is not None and stop_signal_path.exists():
            stop_requested = True
            try:
                stop_payload = json.loads(stop_signal_path.read_text(encoding="utf-8"))
            except Exception:
                stop_payload = {"stop_signal_path": str(stop_signal_path)}
            print("[capture] stop requested after frame:", stop_payload)
            break
        mapping_stop_requested = _wait_for_mapping_backpressure(
            status_path=(
                Path(args.mapping_status_path).expanduser().resolve()
                if args.mapping_status_path
                else None
            ),
            captured_frames=idx + 1,
            max_unprocessed_frames=args.max_unprocessed_frames,
            poll_sec=args.backpressure_poll_sec,
            timeout_sec=args.backpressure_timeout_sec,
            stop_signal_path=stop_signal_path,
        )
        if mapping_stop_requested:
            stop_requested = True
            stop_payload = {"source": "mapping_stop_during_backpressure"}
            print("[capture] stop requested while waiting for mapping:", stop_payload)
            break
        print(
            f"[capture] {idx + 1:04d}/{args.num_frames:04d} {image_name} "
            f"depth_median={frames[-1]['depth_median_m']}"
        )

    if robot_trajectory:
        robot_path_meta = captured_viewpoints[0] if captured_viewpoints and isinstance(captured_viewpoints[0], dict) else {}
        base_xy = np.asarray(
            [frame["base_position"][:2] for frame in robot_trajectory],
            dtype=np.float32,
        )
        step_distances = (
            np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
            if base_xy.shape[0] > 1
            else np.empty((0,), dtype=np.float32)
        )
        yaw_values = np.asarray(
            [frame["base_yaw_rad"] for frame in robot_trajectory],
            dtype=np.float32,
        )
        yaw_steps = (
            np.abs(np.arctan2(np.sin(np.diff(yaw_values)), np.cos(np.diff(yaw_values))))
            if yaw_values.size > 1
            else np.empty((0,), dtype=np.float32)
        )
        navigation_sources = [
            str((frame.get("navigation_execution") or {}).get("source"))
            for frame in robot_trajectory
            if frame.get("navigation_execution")
        ]
        fallback_steps = sum(
            source in {"oracle_random_fallback", "oracle_random_recovery"}
            for source in navigation_sources
        )
        fixture_priority_steps = sum(
            (frame.get("navigation_command") or {}).get("priority") == 100
            for frame in robot_trajectory
        )
        lidar_warmup_commands = [
            frame.get("navigation_command") or {}
            for frame in robot_trajectory
            if (frame.get("navigation_command") or {}).get("reason")
            == "lidar_navigation_warmup"
        ]
        lidar_warmup_required_frames = max(
            [
                int(
                    (command.get("navigation_warmup") or {}).get(
                        "required_frames", 0
                    )
                )
                for command in lidar_warmup_commands
            ]
            or [0]
        )
        first_navigation_goal_frame = next(
            (
                int(frame["frame_id"])
                for frame in robot_trajectory
                if bool((frame.get("navigation_command") or {}).get("ok"))
            ),
            None,
        )
        lidar_navigation_warmup_passed = bool(
            lidar_sensor is None
            or (
                lidar_warmup_required_frames > 0
                and len(lidar_warmup_commands)
                >= max(1, lidar_warmup_required_frames - 1)
                and first_navigation_goal_frame is not None
                and first_navigation_goal_frame >= lidar_warmup_required_frames
            )
        )
        depth_medians = [
            float(frame["depth_median_m"])
            for frame in frames
            if frame.get("depth_median_m") is not None
        ]
        near_obstacle_flags = [
            value < float(args.camera_near_obstacle_median_threshold_m)
            for value in depth_medians
        ]
        near_obstacle_max_consecutive = 0
        near_obstacle_current_consecutive = 0
        for flag in near_obstacle_flags:
            near_obstacle_current_consecutive = (
                near_obstacle_current_consecutive + 1 if flag else 0
            )
            near_obstacle_max_consecutive = max(
                near_obstacle_max_consecutive,
                near_obstacle_current_consecutive,
            )
        trajectory_quality = {
            "execution_mode": "pose_set_at_capture_points",
            "navigation_policy": (
                "dream_frontier_with_oracle_navigation_executor"
                if args.trajectory_mode == "dream_frontier"
                else "simulator_coverage_goals_with_oracle_shortest_path"
                if args.trajectory_mode == "robot_explore"
                else "single_oracle_shortest_path"
            ),
            "dream_frontier_policy_connected": args.trajectory_mode == "dream_frontier",
            "fixture_priority_connected": False,
            "physical_dynamics_navigation": False,
            "step_distance_m": {
                "mean": float(step_distances.mean()) if step_distances.size else 0.0,
                "max": float(step_distances.max()) if step_distances.size else 0.0,
                "p95": float(np.percentile(step_distances, 95)) if step_distances.size else 0.0,
            },
            "step_yaw_deg": {
                "mean": float(np.rad2deg(yaw_steps).mean()) if yaw_steps.size else 0.0,
                "max": float(np.rad2deg(yaw_steps).max()) if yaw_steps.size else 0.0,
            },
            "max_allowed_keyframe_translation_m": float(args.max_keyframe_translation_m),
            "keyframe_spacing_pass": bool(
                not step_distances.size
                or float(step_distances.max())
                <= float(args.max_keyframe_translation_m) + 1.0e-6
            ),
            "navigation_command_steps": len(navigation_sources),
            "oracle_random_fallback_steps": int(fallback_steps),
            "oracle_random_fallback_ratio": (
                float(fallback_steps / len(navigation_sources)) if navigation_sources else 0.0
            ),
            "fixture_priority_steps": int(fixture_priority_steps),
            "lidar_navigation_warmup": {
                "enabled": bool(lidar_sensor is not None),
                "required_frames": int(lidar_warmup_required_frames),
                "hold_steps": len(lidar_warmup_commands),
                "first_navigation_goal_frame": first_navigation_goal_frame,
                "passed": lidar_navigation_warmup_passed,
                "ground_truth_used": False,
            },
            "camera_clearance": {
                "depth_median_threshold_m": float(
                    args.camera_near_obstacle_median_threshold_m
                ),
                "near_obstacle_frames": int(sum(near_obstacle_flags)),
                "maximum_consecutive_near_obstacle_frames": int(
                    near_obstacle_max_consecutive
                ),
                "maximum_allowed_consecutive_frames": int(
                    args.camera_near_obstacle_max_consecutive_frames
                ),
                "minimum_depth_median_m": (
                    min(depth_medians) if depth_medians else None
                ),
                "passed": bool(
                    near_obstacle_max_consecutive
                    <= int(args.camera_near_obstacle_max_consecutive_frames)
                ),
            },
        }
        trajectory_quality["fixture_priority_connected"] = bool(fixture_priority_steps > 0)
        (output_dir / "robot_trajectory.json").write_text(
            json.dumps(
                {
                    "robot_model": args.robot_model,
                    "trajectory_mode": args.trajectory_mode,
                    "num_frames": len(robot_trajectory),
                    "path_distance_m": robot_path_meta.get("path_distance_m"),
                    "path_start": robot_path_meta.get("path_start"),
                    "path_goal": robot_path_meta.get("path_goal"),
                    "exploration_goals": robot_path_meta.get("exploration_goals"),
                    "camera_mount": sensor_config["camera_mount"],
                    "quality": trajectory_quality,
                    "frames": robot_trajectory,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    summary = {
        "scene": args.scene,
        "quick_load": args.quick_load,
        "output_dir": str(output_dir),
        "num_frames": len(frames),
        "image_width": args.image_width,
        "image_height": args.image_height,
        "camera_height": args.camera_height,
        "trajectory_mode": args.trajectory_mode,
        "robot_model": args.robot_model if robot is not None else None,
        "look_mode": args.look_mode,
        "sensor_profile": args.sensor_profile,
        "sensor_fps": args.sensor_fps,
        "pitch_deg": args.pitch_deg,
        "seed": args.seed,
        "depth_scale": 1000.0,
        "depth_type": "OmniGibson depth_linear, saved as uint16 millimeters",
        "camera_pose_convention": "camera_pose/*.npy is OpenCV camera-to-world T_wc for DREAM",
        "object_summary_path": str(output_dir / "omnigibson_objects.json"),
        "sensor_config_path": str(output_dir / "sim_sensor_config.json"),
        "robot_trajectory_path": str(output_dir / "robot_trajectory.json") if robot_trajectory else None,
        "trajectory_quality": trajectory_quality if robot_trajectory else None,
        "sensor_provenance": sensor_config["data_provenance"],
        "lidar_enabled": bool(lidar_sensor is not None),
        "hide_proxy_robot": bool(args.hide_proxy_robot),
        "visual_robot_urdf": args.visual_robot_urdf or None,
        "visual_robot_import": visual_robot_meta,
        "visualize_robot_motion": args.visualize_robot_motion,
        "motion_steps_per_frame": args.motion_steps_per_frame,
        "motion_step_delay": args.motion_step_delay,
        "write_live_frame_markers": args.write_live_frame_markers,
        "stop_requested": stop_requested,
        "stop_payload": stop_payload,
        "num_omnigibson_objects": object_summary["num_objects"],
        "export_ground_truth": bool(args.export_ground_truth),
        "ground_truth_modalities": gt_modalities,
        "preview_paths": preview_paths,
        "inspection_capture": {
            "enabled": "inspection_captures" in dirs,
            "requested_resolution": [args.inspection_capture_width, args.inspection_capture_height],
            "burst_count": args.inspection_capture_burst_count,
            "capture_count": len(inspection_captures),
            "index_path": str(dirs["inspection_captures"] / "index.json") if inspection_captures else None,
        },
        "navigation_arrival": sensor_config["navigation_arrival"],
        "sensor_warmup": sensor_warmup,
        "stale_rgbd_guard": {
            "enabled": bool(args.stale_rgbd_guard),
            "frames_with_initial_stale_buffer": int(
                sum(bool(record["initial_stale_detected"]) for record in rgbd_settle_records)
            ),
            "frames_with_initial_sensor_pose_command_pending": int(
                sum(
                    bool(record["initial_sensor_pose_command_pending"])
                    for record in rgbd_settle_records
                )
            ),
            "frames_resolved_by_extra_render": int(
                sum(bool(record["resolved_after_extra_render"]) for record in rgbd_settle_records)
            ),
            "frames_unresolved_at_limit": int(
                sum(bool(record["unresolved_stale_at_limit"]) for record in rgbd_settle_records)
            ),
            "frames_with_unresolved_sensor_pose_command": int(
                sum(
                    bool(record["unresolved_sensor_pose_command_at_limit"])
                    for record in rgbd_settle_records
                )
            ),
            "frames_recovered_with_previous_sensor_packet": int(
                sum(
                    bool(record["recovered_with_previous_sensor_packet"])
                    for record in rgbd_settle_records
                )
            ),
            "total_extra_render_steps": int(
                sum(int(record["extra_render_steps"]) for record in rgbd_settle_records)
            ),
            "records": rgbd_settle_records,
            "ground_truth_used": False,
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "frames.json").write_text(
        json.dumps({"summary": summary, "frames": frames}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "cameras.json").write_text(
        json.dumps(cameras, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[done] output_dir:", output_dir)
    print("[done] frames:", len(frames))
    print("[done] summary:", output_dir / "summary.json")
    print("[done] frames_json:", output_dir / "frames.json")

    if stop_requested and args.keep_gui_open_on_stop and not args.headless:
        print("[capture] target-found stop reached; keeping OmniGibson GUI open.")
        print("[capture] Press Ctrl+C in the terminal or close the simulator window when finished.")
        try:
            while True:
                og.sim.render()
                if args.idle_render_delay > 0:
                    time.sleep(args.idle_render_delay)
        except KeyboardInterrupt:
            print("[capture] GUI idle interrupted by user.")

    og.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="hotel_suite_large")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--image-height", type=int, default=240)
    parser.add_argument("--image-width", type=int, default=424)
    parser.add_argument("--camera-height", type=float, default=1.25)
    parser.add_argument("--sensor-profile", default="d435i_low_424x240x15")
    parser.add_argument("--sensor-fps", type=float, default=15.0)
    parser.add_argument(
        "--trajectory-mode",
        choices=["floating_random", "robot_path", "robot_explore", "dream_frontier"],
        default="floating_random",
    )
    parser.add_argument("--robot-model", default="fetch")
    parser.add_argument(
        "--trav-map-with-objects",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use OmniGibson's precomputed object-aware traversability map for the "
            "low-level navigation executor. Disable it when live LiDAR already "
            "handles movable fixture avoidance and narrow passages would otherwise "
            "be disconnected by applying robot erosion twice."
        ),
    )
    parser.add_argument(
        "--open-doors-on-start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Initialize all openable scene doors as fully open before exploration. "
            "This changes only the episode's physical accessibility; no door "
            "identity or state is exposed to DREAM."
        ),
    )
    parser.add_argument(
        "--visual-robot-urdf",
        default="",
        help="Optional visual-only robot URDF that follows the hidden navigation proxy.",
    )
    parser.add_argument("--robot-camera-forward-offset", type=float, default=0.65)
    parser.add_argument("--robot-camera-lateral-offset", type=float, default=0.0)
    parser.add_argument("--robot-camera-look-ahead", type=float, default=2.0)
    parser.add_argument("--robot-min-path-distance", type=float, default=4.0)
    parser.add_argument("--robot-path-attempts", type=int, default=25)
    parser.add_argument("--explore-num-goals", type=int, default=8)
    parser.add_argument("--explore-goal-candidates", type=int, default=24)
    parser.add_argument("--explore-min-goal-distance", type=float, default=2.0)
    parser.add_argument("--exploration-control-dir", default="")
    parser.add_argument(
        "--controlled-navigation-script",
        default="",
        help=(
            "Optional fixed sensor-only navigation protocol used to collect the same "
            "observable trajectory for dynamic-memory methods. It never exposes GT labels."
        ),
    )
    parser.add_argument("--frontier-step-m", type=float, default=0.35)
    parser.add_argument("--frontier-arrival-distance-m", type=float, default=0.20)
    parser.add_argument(
        "--inspection-navigation-arrival-distance-m",
        type=float,
        default=0.10,
        help=(
            "Strict base-to-executed-goal radius required before an "
            "inspect_support_object command may trigger a high-resolution "
            "capture. It must be smaller than --frontier-arrival-distance-m."
        ),
    )
    parser.add_argument("--frontier-command-timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--initial-pose-policy",
        choices=["largest_component", "random"],
        default="largest_component",
    )
    parser.add_argument(
        "--initial-pose-xy",
        default="",
        help="Optional x,y start. It is snapped to the nearest eroded traversable cell.",
    )
    parser.add_argument(
        "--initial-yaw-deg",
        type=float,
        default=0.0,
        help="Initial base heading in world coordinates, degrees counter-clockwise.",
    )
    parser.add_argument("--initial-pose-min-clearance-m", type=float, default=0.35)
    parser.add_argument("--navigation-stall-window-frames", type=int, default=8)
    parser.add_argument("--navigation-stall-min-path-progress-m", type=float, default=0.08)
    parser.add_argument("--navigation-stall-min-net-displacement-m", type=float, default=0.12)
    parser.add_argument("--navigation-stall-max-oscillation-ratio", type=float, default=0.25)
    parser.add_argument("--navigation-max-executor-snap-m", type=float, default=0.50)
    parser.add_argument(
        "--navigation-max-deferred-final-snap-m",
        type=float,
        default=0.45,
        help=(
            "Maximum terminal NavMesh projection disagreement for executing "
            "an otherwise valid intermediate sensor-route waypoint."
        ),
    )
    parser.add_argument(
        "--max-keyframe-translation-m",
        type=float,
        default=0.50,
        help="Audit threshold only; experiments exceeding it are marked as sparse.",
    )
    parser.add_argument(
        "--camera-near-obstacle-median-threshold-m",
        type=float,
        default=0.20,
        help=(
            "Fail closed when the rendered depth median remains below this "
            "camera-clearance threshold."
        ),
    )
    parser.add_argument(
        "--camera-near-obstacle-max-consecutive-frames",
        type=int,
        default=8,
        help="Maximum consecutive near-obstacle frames before aborting capture.",
    )
    parser.add_argument(
        "--hide-proxy-robot",
        action="store_true",
        help="Hide the proxy robot mesh from rendered RGB while retaining its navigation role.",
    )
    parser.add_argument("--enable-lidar", action="store_true")
    parser.add_argument("--lidar-height", type=float, default=0.42)
    parser.add_argument("--lidar-min-range", type=float, default=0.10)
    parser.add_argument("--lidar-max-range", type=float, default=12.0)
    parser.add_argument("--lidar-horizontal-resolution-deg", type=float, default=0.5)
    parser.add_argument("--visualize-robot-motion", action="store_true")
    parser.add_argument("--motion-steps-per-frame", type=int, default=8)
    parser.add_argument("--motion-step-delay", type=float, default=0.02)
    parser.add_argument("--write-live-frame-markers", action="store_true")
    parser.add_argument("--stop-signal-path", default=None)
    parser.add_argument("--mapping-status-path", default="")
    parser.add_argument("--max-unprocessed-frames", type=int, default=3)
    parser.add_argument("--backpressure-poll-sec", type=float, default=0.10)
    parser.add_argument("--backpressure-timeout-sec", type=float, default=600.0)
    parser.add_argument("--inspection-capture-width", type=int, default=0)
    parser.add_argument("--inspection-capture-height", type=int, default=0)
    parser.add_argument("--inspection-capture-burst-count", type=int, default=5)
    parser.add_argument("--inspection-capture-render-steps", type=int, default=2)
    parser.add_argument(
        "--inspection-camera-sweep",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "At a reached inspection base pose, pan/tilt the RGB-D camera over "
            "the configured offsets and select a support-contract-valid frame."
        ),
    )
    parser.add_argument(
        "--inspection-camera-sweep-yaw-offsets-deg",
        type=lambda value: parse_camera_sweep_offsets_degrees(
            value,
            field_name="inspection_camera_sweep_yaw_offsets_deg",
        ),
        default=parse_camera_sweep_offsets_degrees("-10,0,10"),
        metavar="DEG,...",
    )
    parser.add_argument(
        "--inspection-camera-sweep-pitch-offsets-deg",
        type=lambda value: parse_camera_sweep_offsets_degrees(
            value,
            field_name="inspection_camera_sweep_pitch_offsets_deg",
        ),
        default=parse_camera_sweep_offsets_degrees("-8,0,8"),
        metavar="DEG,...",
    )
    parser.add_argument("--inspection-min-projected-support-area-ratio", type=float, default=0.08)
    parser.add_argument("--inspection-min-projected-surface-coverage", type=float, default=0.85)
    parser.add_argument("--inspection-min-depth-consistent-surface-ratio", type=float, default=0.35)
    parser.add_argument("--inspection-image-margin-ratio", type=float, default=0.08)
    parser.add_argument(
        "--inspection-class-min-projected-support-area-ratio",
        type=parse_class_projected_area_ratios,
        default={},
        metavar="CLASS=RATIO,...",
        help=(
            "Per-fixture override for the minimum projected support area; "
            "other classes retain --inspection-min-projected-support-area-ratio."
        ),
    )
    parser.add_argument(
        "--inspection-class-min-depth-consistent-surface-ratio",
        type=parse_class_depth_consistency_ratios,
        default={},
        metavar="CLASS=RATIO,...",
        help=(
            "Per-fixture override for the active-capture depth consistency "
            "contract, for example shelf=0.20. Other classes retain the "
            "global --inspection-min-depth-consistent-surface-ratio value."
        ),
    )
    parser.add_argument(
        "--inspection-support-focus-classes",
        type=parse_inspection_support_focus_classes,
        default=parse_inspection_support_focus_classes(None),
        metavar="CLASS,...",
        help=(
            "Horizontal fixture classes whose high-resolution burst uses the "
            "shared support-aware look-at policy (default: bed,nightstand)."
        ),
    )
    parser.add_argument(
        "--inspection-support-focus-height-offsets-m",
        type=parse_inspection_support_focus_height_offsets,
        default=parse_inspection_support_focus_height_offsets(None),
        metavar="CLASS=METRES,...",
        help=(
            "Per-class vertical focus offsets shared with planning "
            "(default: nightstand=0.08)."
        ),
    )
    parser.add_argument("--keep-gui-open-on-stop", action="store_true")
    parser.add_argument("--idle-render-delay", type=float, default=0.05)
    parser.add_argument("--look-mode", choices=["center", "random", "mixed"], default="mixed")
    parser.add_argument("--pitch-deg", type=float, default=-8.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--settle-steps", type=int, default=30)
    parser.add_argument("--render-steps", type=int, default=4)
    parser.add_argument(
        "--anti-aliasing-mode",
        choices=["off", "taa", "fxaa", "dlss", "rtxaa"],
        default="fxaa",
        help=(
            "Renderer AA used for sensor frames. FXAA is spatial and avoids "
            "temporal DLSS/TAA trails after autonomous keyframe pose changes."
        ),
    )
    parser.add_argument(
        "--stale-rgbd-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After significant camera motion, render/get_obs again when depth is "
            "anomalously identical to the preceding frame."
        ),
    )
    parser.add_argument("--stale-rgbd-max-extra-render-steps", type=int, default=8)
    parser.add_argument("--stale-rgbd-translation-threshold-m", type=float, default=0.05)
    parser.add_argument("--stale-rgbd-rotation-threshold-deg", type=float, default=5.0)
    parser.add_argument("--stale-rgbd-depth-atol-m", type=float, default=0.0015)
    parser.add_argument("--stale-rgbd-duplicate-pixel-ratio", type=float, default=0.995)
    parser.add_argument("--stale-rgbd-max-depth-mae-m", type=float, default=0.0010)
    parser.add_argument("--sensor-pose-command-translation-tolerance-m", type=float, default=0.01)
    parser.add_argument("--sensor-pose-command-rotation-tolerance-deg", type=float, default=1.0)
    parser.add_argument("--sensor-warmup-max-render-steps", type=int, default=120)
    parser.add_argument("--sensor-warmup-min-valid-depth-ratio", type=float, default=0.001)
    parser.add_argument("--max-depth-export", type=float, default=8.0)
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--quick-load", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--export-ground-truth",
        action="store_true",
        help="Export simulator-only labels, object states, AABBs, and traversability for evaluation.",
    )
    parser.add_argument(
        "--ground-truth-modalities",
        default="seg_semantic,seg_instance,seg_instance_id,bbox_2d_tight,bbox_3d",
        help="Comma-separated OmniGibson modalities saved only under ground_truth/.",
    )
    parser.add_argument(
        "--dynamic-object-schedule",
        default="",
        help="Optional withheld JSON schedule for rendered appear/disappear/move/reparent events.",
    )
    args = parser.parse_args()
    export_dataset(args)


if __name__ == "__main__":
    main()
