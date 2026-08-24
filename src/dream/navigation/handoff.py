"""Build versioned navigation handoff artifacts from a DREAM live-map snapshot."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class NavigationHandoffConfig:
    """Parameters controlling map cropping, goal selection, and validation."""

    goal_policy: str = "active_goal"
    crop_margin_m: float = 2.0
    min_goal_distance_m: float = 0.8
    max_goal_distance_m: float = 1.5
    preferred_goal_distance_m: float = 1.0
    min_active_goal_clearance_m: float = 0.10
    position_tolerance_m: float = 0.35
    yaw_tolerance_deg: float = 25.0
    update_after_keyframes: int = 20


@dataclass(frozen=True)
class NavigationHandoffResult:
    """Paths and validated poses produced by a handoff export."""

    task_id: str
    revision: int
    frame_id: str
    map_session_id: str
    output_dir: Path
    map_yaml: Path
    map_image: Path
    task_yaml: Path
    result_template: Path
    preview: Path
    start_pose_xyt: tuple[float, float, float]
    goal_pose_xyt: tuple[float, float, float]
    goal_clearance_m: float
    path_length_m: float
    path_min_clearance_m: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("output_dir", "map_yaml", "map_image", "task_yaml", "result_template", "preview"):
            payload[key] = str(payload[key])
        payload["start_pose_xyt"] = list(payload["start_pose_xyt"])
        payload["goal_pose_xyt"] = list(payload["goal_pose_xyt"])
        return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_quaternion(yaw: float) -> dict[str, float]:
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw * 0.5), "w": math.cos(yaw * 0.5)}


def _world_to_pixel(
    pose: list[float], origin: list[float], resolution: float, height: int
) -> tuple[int, int]:
    col = int(round((float(pose[0]) - float(origin[0])) / resolution))
    row = int(round(height - 1 - (float(pose[1]) - float(origin[1])) / resolution))
    return row, col


def _pixel_to_world(
    row: int, col: int, origin: list[float], resolution: float, height: int
) -> tuple[float, float]:
    return (
        float(origin[0]) + float(col) * resolution,
        float(origin[1]) + float(height - 1 - row) * resolution,
    )


def _detect_obs_resets(frames_path: Path) -> list[dict[str, int]]:
    if not frames_path.exists():
        return []
    resets: list[dict[str, int]] = []
    previous: int | None = None
    with frames_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                obs_id = int(json.loads(line).get("obs_id"))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if previous is not None and obs_id <= previous:
                resets.append({"line": line_number, "previous_obs_id": previous, "new_obs_id": obs_id})
            previous = obs_id
    return resets


def _select_safe_test_goal(
    component: np.ndarray,
    clearance_m: np.ndarray,
    start_pose: list[float],
    origin: list[float],
    resolution: float,
    config: NavigationHandoffConfig,
) -> tuple[list[float], tuple[int, int], float, float]:
    height = component.shape[0]
    rows, cols = np.where(component)
    best: tuple[float, list[float], tuple[int, int], float, float] | None = None
    for row, col in zip(rows.tolist(), cols.tolist(), strict=False):
        x, y = _pixel_to_world(row, col, origin, resolution, height)
        dx, dy = x - start_pose[0], y - start_pose[1]
        distance = math.hypot(dx, dy)
        if distance < config.min_goal_distance_m or distance > config.max_goal_distance_m:
            continue
        yaw = math.atan2(dy, dx)
        yaw_change = abs(_normalize_angle(yaw - start_pose[2]))
        clearance = float(clearance_m[row, col])
        score = 3.0 * clearance - abs(distance - config.preferred_goal_distance_m) - 0.20 * yaw_change
        candidate = (score, [x, y, yaw], (row, col), distance, clearance)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        raise RuntimeError("No safe test goal found in the configured distance range")
    return best[1], best[2], best[3], best[4]


def _validate_active_goal(
    source_goal: Mapping[str, Any],
    free: np.ndarray,
    labels: np.ndarray,
    start_component: int,
    clearance_m: np.ndarray,
    start_pose: list[float],
    origin: list[float],
    resolution: float,
    config: NavigationHandoffConfig,
) -> tuple[list[float], tuple[int, int], float, float]:
    raw_goal = source_goal.get("goal_xyt")
    if not isinstance(raw_goal, list) or len(raw_goal) < 3:
        raise RuntimeError("navigation_goal_latest.json does not contain a valid goal_xyt")
    goal = [float(raw_goal[0]), float(raw_goal[1]), float(raw_goal[2])]
    pixel = _world_to_pixel(goal, origin, resolution, free.shape[0])
    row, col = pixel
    if row < 0 or col < 0 or row >= free.shape[0] or col >= free.shape[1]:
        raise RuntimeError(f"Active navigation goal is outside the exported map: goal={goal}")
    if not free[pixel]:
        raise RuntimeError(f"Active navigation goal is not in known free space: goal={goal}, pixel={pixel}")
    if int(labels[pixel]) != start_component:
        raise RuntimeError("Active navigation goal is not connected to the robot's free-space component")
    clearance = float(clearance_m[pixel])
    if clearance + 1e-6 < config.min_active_goal_clearance_m:
        raise RuntimeError(
            f"Active goal clearance {clearance:.3f} m is below the required "
            f"{config.min_active_goal_clearance_m:.3f} m"
        )
    distance = math.hypot(goal[0] - start_pose[0], goal[1] - start_pose[1])
    return goal, pixel, distance, clearance


def _astar_path(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    height, width = free.shape
    g_score = np.full((height, width), np.inf, dtype=np.float64)
    previous_row = np.full((height, width), -1, dtype=np.int32)
    previous_col = np.full((height, width), -1, dtype=np.int32)
    g_score[start] = 0.0
    queue: list[tuple[float, float, int, int]] = [(0.0, 0.0, start[0], start[1])]
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    ]
    while queue:
        _, cost, row, col = heapq.heappop(queue)
        if cost > float(g_score[row, col]) + 1e-6:
            continue
        if (row, col) == goal:
            break
        for dr, dc, step in neighbors:
            nr, nc = row + dr, col + dc
            if nr < 0 or nc < 0 or nr >= height or nc >= width or not free[nr, nc]:
                continue
            if dr and dc and (not free[row + dr, col] or not free[row, col + dc]):
                continue
            new_cost = cost + step
            if new_cost + 1e-6 >= float(g_score[nr, nc]):
                continue
            g_score[nr, nc] = new_cost
            previous_row[nr, nc] = row
            previous_col[nr, nc] = col
            heuristic = math.hypot(goal[0] - nr, goal[1] - nc)
            heapq.heappush(queue, (new_cost + heuristic, new_cost, nr, nc))
    if not np.isfinite(g_score[goal]):
        raise RuntimeError("No free-space A* path exists between the exported start and goal")
    path = [goal]
    current = goal
    while current != start:
        row = int(previous_row[current])
        col = int(previous_col[current])
        if row < 0 or col < 0:
            raise RuntimeError("A* predecessor chain is incomplete")
        current = (row, col)
        path.append(current)
    path.reverse()
    return path


def generate_navigation_handoff(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    config: NavigationHandoffConfig | None = None,
    revision: int = 1,
    map_metadata: Mapping[str, Any] | None = None,
    navigation_goal: Mapping[str, Any] | None = None,
) -> NavigationHandoffResult:
    """Generate one validated ROS map and navigation task.

    ``active_goal`` exports the current DREAM inspection/frontier goal unchanged.
    ``safe_test`` chooses a nearby high-clearance point for interface validation.
    Optional in-memory metadata avoids rereading JSON when called by live mapping.
    """

    cfg = config or NavigationHandoffConfig()
    if cfg.goal_policy not in {"active_goal", "safe_test"}:
        raise ValueError("goal_policy must be 'active_goal' or 'safe_test'")
    if revision < 1:
        raise ValueError("revision must be at least 1")
    run_path = Path(run_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    map_json_path = run_path / "nav_map_latest.json"
    goal_json_path = run_path / "navigation_goal_latest.json"
    map_meta = dict(map_metadata) if map_metadata is not None else _load_json(map_json_path)
    source_goal = dict(navigation_goal) if navigation_goal is not None else _load_json(goal_json_path)
    if cfg.goal_policy == "active_goal" and not source_goal.get("ok", False):
        raise RuntimeError(f"No active navigation goal is ready: {source_goal.get('reason', 'unknown reason')}")
    frame_id = str(source_goal.get("frame_id") or map_meta.get("frame_id") or "map").strip()
    if not frame_id:
        raise ValueError("navigation handoff frame_id must not be empty")
    map_session_id = str(
        source_goal.get("map_session_id")
        or map_meta.get("map_session_id")
        or run_path.name
    ).strip()
    if not map_session_id:
        raise ValueError("navigation handoff map_session_id must not be empty")

    source_pgm = Path(str(map_meta["paths"]["pgm"])).expanduser()
    if not source_pgm.is_absolute():
        source_pgm = run_path / source_pgm
    occupancy = cv2.imread(str(source_pgm), cv2.IMREAD_GRAYSCALE)
    if occupancy is None:
        raise FileNotFoundError(source_pgm)
    resolution = float(map_meta["exported_resolution_m_per_pixel"])
    origin = [float(value) for value in map_meta["origin_xy_m"]]
    start_pose = [float(value) for value in map_meta["robot_xyt"]]
    height, _ = occupancy.shape
    free = occupancy >= 250
    start_pixel = _world_to_pixel(start_pose, origin, resolution, height)
    if not (0 <= start_pixel[0] < free.shape[0] and 0 <= start_pixel[1] < free.shape[1] and free[start_pixel]):
        raise RuntimeError(f"Recorded robot pose is not in known free space: pixel={start_pixel}")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    start_component = int(labels[start_pixel])
    component = labels == start_component
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * resolution

    if cfg.goal_policy == "active_goal":
        goal_pose, goal_pixel, goal_distance, goal_clearance = _validate_active_goal(
            source_goal, free, labels, start_component, clearance, start_pose, origin, resolution, cfg
        )
        goal_selection = "current DREAM goal; inspection targets have priority over frontier exploration"
    else:
        goal_pose, goal_pixel, goal_distance, goal_clearance = _select_safe_test_goal(
            component, clearance, start_pose, origin, resolution, cfg
        )
        goal_selection = "maximum-clearance reachable free cell near the preferred test distance"

    component_rows, component_cols = np.where(component)
    margin_px = int(math.ceil(cfg.crop_margin_m / resolution))
    row0 = max(0, int(component_rows.min()) - margin_px)
    row1 = min(height, int(component_rows.max()) + 1 + margin_px)
    col0 = max(0, int(component_cols.min()) - margin_px)
    col1 = min(occupancy.shape[1], int(component_cols.max()) + 1 + margin_px)
    cropped = occupancy[row0:row1, col0:col1].copy()
    cropped_free = cropped >= 250
    cropped_start = (start_pixel[0] - row0, start_pixel[1] - col0)
    cropped_goal = (goal_pixel[0] - row0, goal_pixel[1] - col0)
    path = _astar_path(cropped_free, cropped_start, cropped_goal)
    cropped_clearance = cv2.distanceTransform(cropped_free.astype(np.uint8), cv2.DIST_L2, 5) * resolution
    path_length_m = sum(
        math.hypot(b[0] - a[0], b[1] - a[1]) * resolution
        for a, b in zip(path, path[1:], strict=False)
    )
    path_min_clearance = min(float(cropped_clearance[pixel]) for pixel in path)
    cropped_origin = [origin[0] + col0 * resolution, origin[1] + (height - row1) * resolution, 0.0]

    map_pgm = destination / "map.pgm"
    map_yaml = destination / "map.yaml"
    preview = destination / "navigation_task_overlay.png"
    task_yaml = destination / "navigation_task.yaml"
    result_yaml = destination / "navigation_result_template.yaml"
    readme = destination / "README.md"
    if not cv2.imwrite(str(map_pgm), cropped):
        raise OSError(f"Failed to write map image: {map_pgm}")
    map_payload = {
        "image": map_pgm.name,
        "mode": "trinary",
        "resolution": resolution,
        "origin": cropped_origin,
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    _atomic_write_text(map_yaml, yaml.safe_dump(map_payload, sort_keys=False))

    overlay = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
    stride = max(1, len(path) // 200)
    for row, col in path[::stride]:
        cv2.circle(overlay, (col, row), 1, (80, 180, 80), -1)
    cv2.circle(overlay, (cropped_start[1], cropped_start[0]), 7, (255, 180, 0), -1)
    cv2.drawMarker(overlay, (cropped_goal[1], cropped_goal[0]), (0, 0, 255), cv2.MARKER_STAR, 18, 2)
    if not cv2.imwrite(str(preview), overlay):
        raise OSError(f"Failed to write navigation preview: {preview}")

    obs_id = int(source_goal.get("obs_id", -1))
    task_id = f"g1_nav_{run_path.name}"
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    resets = _detect_obs_resets(run_path / "frames.jsonl")
    source_goal_pose = source_goal.get("goal_xyt")
    source_goal_record = {
        "mode": source_goal.get("mode"),
        "priority": source_goal.get("priority"),
        "target_object": source_goal.get("target_object"),
        "frame_id": frame_id,
        "map_session_id": map_session_id,
        "pose_xyt_rad": source_goal_pose,
        "selected_for_export": cfg.goal_policy == "active_goal",
    }
    task = {
        "schema_version": "g1_dream_navigation_task/v2",
        "map_session_id": map_session_id,
        "task": {
            "task_id": task_id,
            "revision": int(revision),
            "type": (
                "single_goal_free_space_validation"
                if cfg.goal_policy == "safe_test"
                else str(source_goal.get("mode") or "active_goal")
            ),
            "generated_at": generated_at,
            "source_obs_id": obs_id,
            "execution_status": "ready_with_preconditions",
        },
        "files": {
            "map_server_yaml": map_yaml.name,
            "map_image": map_pgm.name,
            "visual_check": preview.name,
            "result_template": result_yaml.name,
            "sha256": {"map_yaml": _sha256(map_yaml), "map_image": _sha256(map_pgm)},
        },
        "frames": {
            "global_frame": frame_id,
            "odom_frame": "odom_from_g1_udp",
            "robot_base_frame": "base_link",
            "pose_convention": "x_m, y_m, yaw_rad; yaw is counter-clockwise about +Z",
            "map_to_odom": "identity/same odom session assumed unless relocalization supplies a transform",
        },
        "map": {
            "format": "ROS map_server trinary occupancy map",
            "resolution_m_per_pixel": resolution,
            "width_pixels": int(cropped.shape[1]),
            "height_pixels": int(cropped.shape[0]),
            "width_m": float(cropped.shape[1] * resolution),
            "height_m": float(cropped.shape[0] * resolution),
            "origin_xyz_yaw": cropped_origin,
            "occupancy_values": {"occupied": 0, "unknown": 205, "free": 254},
            "unknown_is_traversable": False,
            "source_grid_resolution_m": float(map_meta.get("grid_resolution_m", resolution)),
            "source_export_scale": int(map_meta.get("scale", 1)),
            "source_obstacle_inflation_m": float(map_meta.get("obstacle_inflation_m", 0.0)),
            "crop": {
                "method": "robot_free_component_bbox_plus_margin",
                "source_pixel_rows": [row0, row1],
                "source_pixel_cols": [col0, col1],
                "margin_m": cfg.crop_margin_m,
            },
        },
        "start": {
            "source": "nav_map_latest.json robot_xyt at map snapshot",
            "pose_xyt_rad": start_pose,
            "pose_xyt_deg": [start_pose[0], start_pose[1], math.degrees(start_pose[2])],
            "quaternion_xyzw": _yaw_quaternion(start_pose[2]),
            "map_pixel_row_col": list(cropped_start),
            "cell_state": "free",
            "clearance_to_nonfree_m": float(clearance[start_pixel]),
        },
        "goal": {
            "selection": goal_selection,
            "pose_xyt_rad": goal_pose,
            "pose_xyt_deg": [goal_pose[0], goal_pose[1], math.degrees(goal_pose[2])],
            "quaternion_xyzw": _yaw_quaternion(goal_pose[2]),
            "map_pixel_row_col": list(cropped_goal),
            "cell_state": "free",
            "same_free_component_as_start": True,
            "straight_line_distance_m": goal_distance,
            "clearance_to_nonfree_m": goal_clearance,
            "position_tolerance_m": cfg.position_tolerance_m,
            "yaw_tolerance_deg": cfg.yaw_tolerance_deg,
        },
        "path_validation": {
            "planner": "offline 8-connected A*; unknown/occupied rejected; diagonal corner cutting rejected",
            "path_exists": True,
            "path_length_m": path_length_m,
            "path_minimum_clearance_to_nonfree_m": path_min_clearance,
            "connected_free_component_pixels": int(stats[start_component, cv2.CC_STAT_AREA]),
        },
        "nav2_navigate_to_pose": {
            "action_name": "/navigate_to_pose",
            "action_type": "nav2_msgs/action/NavigateToPose",
            "goal": {
                "pose": {
                    "header": {"frame_id": frame_id},
                    "pose": {
                        "position": {"x": goal_pose[0], "y": goal_pose[1], "z": 0.0},
                        "orientation": _yaw_quaternion(goal_pose[2]),
                    },
                },
                "behavior_tree": "",
            },
        },
        "update_policy": {
            "freeze_this_revision_while_navigation_is_active": True,
            "publish_new_revision_after_additional_keyframes": cfg.update_after_keyframes,
            "publish_immediately_when": [
                "navigation reaches a terminal state",
                "current goal becomes invalid",
                "an inspection goal supersedes a frontier goal",
            ],
            "navigation_must_match": ["task_id", "revision", "map checksums"],
        },
        "result_contract": {
            "required_status": ["ACCEPTED", "ACTIVE", "SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"],
            "required_fields": [
                "task_id", "revision", "status", "started_at", "finished_at",
                "final_pose_xyt_rad", "position_error_m", "yaw_error_deg", "message",
            ],
        },
        "source_provenance": {
            "run_dir": str(run_path),
            "map_snapshot_obs_id": obs_id,
            "source_map_json": str(map_json_path),
            "source_goal_json": str(goal_json_path),
            "source_map_sha256": _sha256(source_pgm),
            "source_navigation_goal": source_goal_record,
            "run_directory_reuse_detected": bool(resets),
            "obs_id_reset_events": resets,
        },
        "physical_execution_preconditions": [
            "Confirm map, odom, and base_link TF are connected and use the same metric scale and handedness.",
            "Confirm current odometry belongs to this map session or complete relocalization first.",
            "Load map.yaml and verify start/goal in RViz before enabling motion.",
            "Use the navigation stack's footprint inflation, live obstacle avoidance, low speed, and operator emergency stop.",
        ],
        "known_limitations": [
            "The map is camera-derived and must not be treated as a certified safety map.",
            "Offline A* validates static connectivity only; the navigation stack remains responsible for dynamic obstacles.",
        ],
    }
    _atomic_write_text(task_yaml, yaml.safe_dump(task, sort_keys=False, allow_unicode=True))
    result_template = {
        "schema_version": "g1_navigation_result/v1",
        "task_id": task_id,
        "revision": int(revision),
        "frame_id": frame_id,
        "map_session_id": map_session_id,
        "status": "ACCEPTED|ACTIVE|SUCCEEDED|CANCELED|ABORTED|REJECTED",
        "started_at": "",
        "finished_at": "",
        "final_pose_xyt_rad": [None, None, None],
        "position_error_m": None,
        "yaw_error_deg": None,
        "navigation_time_sec": None,
        "recovery_count": 0,
        "message": "",
    }
    _atomic_write_text(result_yaml, yaml.safe_dump(result_template, sort_keys=False, allow_unicode=True))
    readme_text = f"""# G1 DREAM navigation handoff

- Task: `{task_id}`, revision `{revision}`
- Policy: `{cfg.goal_policy}`
- Source keyframe: `{obs_id}`
- Start: `{start_pose}`
- Goal: `{goal_pose}`

Load `map.yaml` with ROS map_server and consume the Nav2 goal from
`navigation_task.yaml`. Do not execute on hardware until TF, odometry alignment,
robot footprint inflation, live obstacle avoidance, and emergency stop are verified.
Write the terminal result to `navigation_result_template.yaml` using the supplied
task id and revision.
"""
    _atomic_write_text(readme, readme_text)
    return NavigationHandoffResult(
        task_id=task_id,
        revision=int(revision),
        frame_id=frame_id,
        map_session_id=map_session_id,
        output_dir=destination,
        map_yaml=map_yaml,
        map_image=map_pgm,
        task_yaml=task_yaml,
        result_template=result_yaml,
        preview=preview,
        start_pose_xyt=tuple(start_pose),
        goal_pose_xyt=tuple(goal_pose),
        goal_clearance_m=goal_clearance,
        path_length_m=path_length_m,
        path_min_clearance_m=path_min_clearance,
    )


def generate_versioned_navigation_handoff(
    run_dir: str | Path,
    *,
    handoff_root: str | Path | None = None,
    config: NavigationHandoffConfig | None = None,
    map_metadata: Mapping[str, Any] | None = None,
    navigation_goal: Mapping[str, Any] | None = None,
) -> NavigationHandoffResult:
    """Create a new immutable task revision and atomically update ``latest.json``."""

    run_path = Path(run_dir).expanduser().resolve()
    root = (
        Path(handoff_root).expanduser().resolve()
        if handoff_root is not None
        else run_path / "navigation_handoff" / "live"
    )
    root.mkdir(parents=True, exist_ok=True)
    latest_path = root / "latest.json"
    revision = 1
    if latest_path.exists():
        latest = _load_json(latest_path)
        revision = int(latest.get("revision", 0)) + 1
    goal_payload = dict(navigation_goal) if navigation_goal is not None else _load_json(run_path / "navigation_goal_latest.json")
    obs_id = int(goal_payload.get("obs_id", -1))
    goal_policy = config.goal_policy if config else "active_goal"
    mode = "safe_test" if goal_policy == "safe_test" else str(goal_payload.get("mode") or "active_goal")
    safe_mode = "".join(character if character.isalnum() or character in "-_" else "_" for character in mode)
    output_dir = root / f"task_obs{obs_id:04d}_{safe_mode}_r{revision:04d}"
    while output_dir.exists():
        revision += 1
        output_dir = root / f"task_obs{obs_id:04d}_{safe_mode}_r{revision:04d}"
    result = generate_navigation_handoff(
        run_path,
        output_dir,
        config=config,
        revision=revision,
        map_metadata=map_metadata,
        navigation_goal=goal_payload,
    )
    manifest = {
        "schema_version": "g1_dream_navigation_handoff_manifest/v1",
        "task_id": result.task_id,
        "revision": result.revision,
        "frame_id": result.frame_id,
        "map_session_id": result.map_session_id,
        "source_obs_id": obs_id,
        "mode": mode,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task_dir": str(result.output_dir),
        "task_yaml": str(result.task_yaml),
        "map_yaml": str(result.map_yaml),
        "result_template": str(result.result_template),
    }
    _atomic_write_text(latest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return result


__all__ = [
    "NavigationHandoffConfig",
    "NavigationHandoffResult",
    "generate_navigation_handoff",
    "generate_versioned_navigation_handoff",
]
