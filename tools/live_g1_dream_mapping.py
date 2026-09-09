#!/usr/bin/env python3
"""Build a DREAM semantic map online from Unitree G1 ROS2 RGB-D topics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import shutil
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
os.chdir(ROOT)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from run_office_service_side_mapping import (  # noqa: E402
    localize_queries,
    make_voxel_map,
    parse_queries,
    resize_rgbd_and_k,
    write_ply,
)
from live_simulated_dream_mapping import (  # noqa: E402
    build_rerun_relation_graph_snapshot,
    build_rerun_relation_hierarchy_layout,
    choose_tcp_port,
    grid_to_world_points,
    make_map_vis,
    prepare_opencv_window,
    render_rerun_relation_hierarchy,
    tensor_to_numpy_bool,
)
from select_g1_relocalization_prior import (  # noqa: E402
    alignment_score as lidar_occupancy_alignment_score,
    load_grid as load_lidar_occupancy_grid,
    occupied_world_xy,
)
from dream.scene_graph.persistent_registry import update_persistent_registry  # noqa: E402
from dream.navigation.handoff import (  # noqa: E402
    NavigationHandoffConfig,
    generate_versioned_navigation_handoff,
)
from dream.navigation.reviewed_viewpoints import (  # noqa: E402
    alignment_is_dispatch_approved,
)
from dream.navigation.viewpoint import (  # noqa: E402
    CameraModel,
    OccupancyMap,
    fixture_inspection_samples,
    plan_fixture_viewpoints,
    project_surface,
)
from dream.scene_graph.inspection_progress import (  # noqa: E402
    completed_viewpoint_ids,
    load_inspection_progress,
)
from dream.integration.fqplanner import start_pose_exporter  # noqa: E402
from dream.relocalization import (  # noqa: E402
    RelocalizationConfig,
    alignment_evaluation_to_dict,
    build_rgbd_cloud_in_odom,
    evaluate_fixed_alignment,
    load_semantic_map_cloud,
    project_transform_to_planar,
    relocalization_result_to_dict,
    relocalize_pointcloud,
)

OPENCV_WINDOW_NAME = "DREAM live mapping"
DEFAULT_CONTROL_DIR = Path("/tmp/g1_dream_control")
DEFAULT_INSPECTION_SUPPORT_CLASSES = "table,desk,counter,cabinet,shelf,fridge,refrigerator,television,box,basket"


def relocalization_structural_observability(
    points: np.ndarray,
    *,
    minimum_points: int,
    minimum_ratio: float,
    height_above_dominant_plane_m: float,
) -> dict[str, Any]:
    """Reject floor-dominant RGB-D evidence before planar relocalization.

    A dense horizontal floor can score well at many planar translations in a
    repetitive room.  Height is measured relative to the median source plane
    so a small residual camera-extrinsic ground offset does not create a false
    pass.
    """
    cloud = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    finite = cloud[np.isfinite(cloud).all(axis=1)]
    if finite.size == 0:
        return {
            "ok": False,
            "reason": "no_finite_rgbd_points",
            "source_points": 0,
            "structural_points": 0,
            "structural_ratio": 0.0,
        }
    dominant_plane_z = float(np.median(finite[:, 2]))
    structural = finite[:, 2] >= (
        dominant_plane_z + float(height_above_dominant_plane_m)
    )
    count = int(np.count_nonzero(structural))
    ratio = float(count / finite.shape[0])
    ok = count >= int(minimum_points) and ratio >= float(minimum_ratio)
    return {
        "ok": bool(ok),
        "reason": (
            "sufficient_non_ground_structure"
            if ok
            else "floor_dominant_or_camera_occluded"
        ),
        "source_points": int(finite.shape[0]),
        "structural_points": count,
        "structural_ratio": ratio,
        "dominant_plane_z_m": dominant_plane_z,
        "height_threshold_m": float(height_above_dominant_plane_m),
        "minimum_structural_points": int(minimum_points),
        "minimum_structural_ratio": float(minimum_ratio),
    }


def load_ros_modules() -> dict[str, Any]:
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image
    except Exception as exc:
        raise RuntimeError(
            "Failed to import ROS2 Python packages. Run after sourcing ROS2, for example:\n"
            "  source /opt/ros/humble/setup.bash\n"
            "  export ROS_DOMAIN_ID=50\n"
            "  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp\n"
            "  conda activate dream\n"
            "  python -c 'import rclpy; import sensor_msgs.msg; import nav_msgs.msg; print(\"ok\")'\n"
        ) from exc
    return {
        "rclpy": rclpy,
        "Node": Node,
        "Image": Image,
        "CameraInfo": CameraInfo,
        "Odometry": Odometry,
        "QoSProfile": QoSProfile,
        "ReliabilityPolicy": ReliabilityPolicy,
        "DurabilityPolicy": DurabilityPolicy,
        "HistoryPolicy": HistoryPolicy,
    }


def validate_relocalization_lidar_overlap(
    args: argparse.Namespace, transform: np.ndarray
) -> dict[str, Any]:
    paths = [
        str(getattr(args, "relocalization_lidar_map_pgm", "") or "").strip(),
        str(getattr(args, "relocalization_lidar_map_yaml", "") or "").strip(),
        str(getattr(args, "relocalization_reviewed_map_pgm", "") or "").strip(),
        str(getattr(args, "relocalization_reviewed_map_yaml", "") or "").strip(),
    ]
    if not any(paths):
        return {"required": False, "ok": True, "reason": "not_configured"}
    if not all(paths):
        return {"required": True, "ok": False, "reason": "incomplete_map_paths"}
    current = load_lidar_occupancy_grid(Path(paths[0]), Path(paths[1]))
    reviewed = load_lidar_occupancy_grid(Path(paths[2]), Path(paths[3]))
    score_transform = project_transform_to_planar(transform)
    alignment_path_text = str(
        getattr(args, "relocalization_target_from_reviewed_alignment", "")
        or ""
    ).strip()
    alignment_digest = ""
    if alignment_path_text:
        alignment_path = Path(alignment_path_text).expanduser().resolve()
        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
        if (
            alignment.get("schema_version")
            != "dream/reviewed-navigation-map-alignment/v1"
            or not alignment_is_dispatch_approved(alignment)
        ):
            return {
                "required": True,
                "ok": False,
                "reason": "invalid_reviewed_navigation_alignment",
            }
        expected_target_digest = str(
            alignment.get("navigation_map_sha256") or ""
        )
        actual_target_digest = hashlib.sha256(Path(paths[2]).read_bytes()).hexdigest()
        if expected_target_digest != actual_target_digest:
            return {
                "required": True,
                "ok": False,
                "reason": "alignment_target_map_digest_mismatch",
            }
        reviewed_from_target = np.asarray(
            alignment.get("reviewed_map_T_navigation_map"), dtype=np.float64
        ).reshape(4, 4)
        target_from_reviewed = np.linalg.inv(reviewed_from_target)
        score_transform = project_transform_to_planar(
            target_from_reviewed @ score_transform
        )
        alignment_digest = hashlib.sha256(alignment_path.read_bytes()).hexdigest()
    score = lidar_occupancy_alignment_score(
        occupied_world_xy(*current),
        reviewed,
        score_transform,
        threshold_m=float(args.relocalization_lidar_overlap_threshold_m),
    )
    minimum = float(args.relocalization_lidar_minimum_overlap)
    return {
        "required": True,
        "ok": float(score["fitness"]) >= minimum,
        "reason": (
            "current_lidar_supports_reviewed_transform"
            if float(score["fitness"]) >= minimum
            else "current_lidar_rejects_reviewed_transform"
        ),
        "minimum_fitness": minimum,
        "target_frame": (
            "navigation_map" if alignment_path_text else "reviewed_map"
        ),
        "target_from_reviewed_alignment_sha256": alignment_digest,
        "score_transform": score_transform.astype(float).tolist(),
        **score,
    }


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML config: {path}")
    return payload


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
        mat = np.asarray(raw, dtype=np.float32)
        if mat.shape != (4, 4):
            raise ValueError("extrinsics.base_to_camera.matrix must be 4x4")
        return mat
    xyz = np.asarray(cfg_get(config, "extrinsics.base_to_camera.xyz", [0.0, 0.0, 0.0]), dtype=np.float32)
    rpy_deg = np.asarray(cfg_get(config, "extrinsics.base_to_camera.rpy_deg", [0.0, 0.0, 0.0]), dtype=np.float32)
    return pose_matrix(xyz, rpy_matrix(np.deg2rad(rpy_deg)))


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def pose_matrix(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot.astype(np.float32)
    mat[:3, 3] = xyz.astype(np.float32)
    return mat


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def matrix_to_quat_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to a normalized ROS quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
        w = (matrix[2, 1] - matrix[1, 2]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
        w = (matrix[0, 2] - matrix[2, 0]) / scale
    else:
        scale = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
        w = (matrix[1, 0] - matrix[0, 1]) / scale
    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    quaternion /= norm
    return tuple(float(value) for value in quaternion)


def odom_to_matrix(msg: Any) -> np.ndarray:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    return pose_matrix(np.array([p.x, p.y, p.z], dtype=np.float32), quat_to_matrix(q.x, q.y, q.z, q.w))


def udp_odom_payload_to_matrix(payload: dict[str, Any]) -> np.ndarray:
    pose = payload.get("pose", {})
    pos = pose.get("position", {})
    ori = pose.get("orientation", {})
    xyz = np.array(
        [
            float(pos.get("x", 0.0)),
            float(pos.get("y", 0.0)),
            float(pos.get("z", 0.0)),
        ],
        dtype=np.float32,
    )
    rot = quat_to_matrix(
        float(ori.get("x", 0.0)),
        float(ori.get("y", 0.0)),
        float(ori.get("z", 0.0)),
        float(ori.get("w", 1.0)),
    )
    return pose_matrix(xyz, rot)


def udp_odom_payload_stamp(payload: dict[str, Any]) -> float:
    stamp = payload.get("stamp", {})
    try:
        return float(stamp.get("sec", 0)) + float(stamp.get("nanosec", 0)) * 1e-9
    except Exception:
        return time.time()


def split_topic_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = raw.split(",")
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        items = [str(raw)]
    topics: list[str] = []
    for item in items:
        topic = str(item).strip()
        if topic and topic not in topics:
            topics.append(topic)
    return topics


def yaw_from_matrix(mat: np.ndarray) -> float:
    return math.atan2(float(mat[1, 0]), float(mat[0, 0]))


def angle_diff_rad(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def transform_delta_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64).reshape(4, 4)
    candidate = np.asarray(candidate, dtype=np.float64).reshape(4, 4)
    delta = np.linalg.inv(reference) @ candidate
    return {
        "translation_m": float(np.linalg.norm(delta[:3, 3])),
        "yaw_deg": float(abs(math.degrees(angle_diff_rad(yaw_from_matrix(candidate), yaw_from_matrix(reference))))),
    }


def implausible_pose_convention_flip(
    previous_stamp: float,
    previous_pose: np.ndarray,
    current_stamp: float,
    current_pose: np.ndarray,
) -> dict[str, float] | None:
    """Detect interleaved odometry conventions before any RGB-D fusion.

    A walking G1 cannot rotate roughly 180 degrees while translating only a
    few centimetres within half a second.  This signature was observed when a
    raw full FAST-LIO pose and the navigation bridge's yaw-corrected planar
    pose were published on the same ROS topic.
    """

    dt_sec = abs(float(current_stamp) - float(previous_stamp))
    translation_m = float(
        np.linalg.norm(
            np.asarray(current_pose, dtype=np.float64)[:3, 3]
            - np.asarray(previous_pose, dtype=np.float64)[:3, 3]
        )
    )
    yaw_deg = float(
        abs(
            math.degrees(
                angle_diff_rad(
                    yaw_from_matrix(np.asarray(current_pose)),
                    yaw_from_matrix(np.asarray(previous_pose)),
                )
            )
        )
    )
    if dt_sec <= 0.5 and translation_m <= 0.5 and yaw_deg >= 150.0:
        return {
            "dt_sec": dt_sec,
            "translation_m": translation_m,
            "yaw_deg": yaw_deg,
        }
    return None


def parse_xyt_degrees(text: str) -> np.ndarray:
    parts = [item.strip() for item in text.split(",") if item.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected x,y,yaw_deg, got: {text!r}")
    return np.array([float(parts[0]), float(parts[1]), math.radians(float(parts[2]))], dtype=np.float32)


def xyt_to_pose_matrix(xyt: np.ndarray) -> np.ndarray:
    x, y, yaw = [float(v) for v in xyt]
    return pose_matrix(np.array([x, y, 0.0], dtype=np.float32), rpy_matrix(np.array([0.0, 0.0, yaw], dtype=np.float32)))


def next_obs_id_from_voxel_map(voxel_map: Any) -> int:
    obs_counts = getattr(voxel_map.semantic_memory, "_obs_counts", None)
    if obs_counts is None:
        return 0
    try:
        if hasattr(obs_counts, "nelement") and obs_counts.nelement() == 0:
            return 0
        if hasattr(obs_counts, "numel") and obs_counts.numel() == 0:
            return 0
        max_obs = int(obs_counts.max().detach().cpu().item() if hasattr(obs_counts, "detach") else np.max(obs_counts))
        return max_obs + 1
    except Exception:
        return 0


def resolve_resume_map_path(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if path.is_dir():
        for name in ("semantic_map.pkl", "semantic_map_live.pkl"):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Missing semantic_map.pkl or semantic_map_live.pkl in resume directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing resume map: {path}")
    return path


def seed_persistent_registry_from_resume(args: argparse.Namespace, scene_graph_base_dir: Path) -> str:
    if args.persistent_registry_path:
        return str(Path(args.persistent_registry_path).expanduser().resolve())
    if not args.resume_scene_graph_dir:
        return ""
    source = Path(args.resume_scene_graph_dir).expanduser().resolve() / "object_registry.json"
    if not source.exists():
        print(f"[g1-map] warning: resume scene graph registry not found: {source}")
        return ""
    scene_graph_base_dir.mkdir(parents=True, exist_ok=True)
    target = scene_graph_base_dir / "object_registry.json"
    if not target.exists():
        shutil.copy2(source, target)
        print(f"[g1-map] seeded persistent registry from {source} -> {target}")
    return str(target)


def stage_fixed_scene_graph(source_dir_raw: str, destination: Path) -> dict[str, Any] | None:
    """Expose a reviewed coarse graph read-only inside this incremental run."""

    if not source_dir_raw:
        return None
    source_dir = Path(source_dir_raw).expanduser().resolve()
    required = ("scene_graph.json", "scene_graph.pkl", "scene_objects.json", "scene_objects.pkl")
    missing = [name for name in required if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Fixed scene graph is incomplete at {source_dir}; missing: {', '.join(missing)}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    for name in required:
        target = destination / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to((source_dir / name).resolve())
    marker = {
        "schema_version": "dream/g1-fixed-reviewed-scene-graph/v1",
        "source_dir": str(source_dir),
        "destination_dir": str(destination),
        "coarse_graph_read_only": True,
        "incremental_outputs_must_not_replace_these_files": True,
        "files": list(required),
    }
    (destination / "fixed_reviewed_scene_graph.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[g1-map] staged fixed reviewed scene graph: {source_dir} -> {destination}")
    return marker


def stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def ros_image_to_numpy(msg: Any, *, depth_unit: float) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc in {"rgb8", "bgr8"}:
        channels, dtype = 3, np.uint8
    elif enc in {"rgba8", "bgra8"}:
        channels, dtype = 4, np.uint8
    elif enc in {"mono8", "8uc1"}:
        channels, dtype = 1, np.uint8
    elif enc in {"16uc1", "mono16"}:
        channels, dtype = 1, np.uint16
    elif enc == "32fc1":
        channels, dtype = 1, np.float32
    else:
        raise ValueError(f"Unsupported ROS image encoding: {msg.encoding}")

    itemsize = np.dtype(dtype).itemsize
    row_items = int(msg.step) // itemsize
    data = np.frombuffer(msg.data, dtype=dtype).reshape(int(msg.height), row_items)
    valid_items = int(msg.width) * channels
    arr = data[:, :valid_items]
    if channels > 1:
        arr = arr.reshape(int(msg.height), int(msg.width), channels)
    else:
        arr = arr.reshape(int(msg.height), int(msg.width))
    arr = arr.copy()

    if enc == "bgr8":
        arr = arr[:, :, ::-1]
    elif enc == "bgra8":
        arr = arr[:, :, [2, 1, 0]]
    elif enc == "rgba8":
        arr = arr[:, :, :3]
    elif enc in {"16uc1", "mono16"}:
        arr = arr.astype(np.float32) * float(depth_unit)
    elif enc == "32fc1":
        arr = arr.astype(np.float32)
    elif enc in {"mono8", "8uc1"}:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return arr


def camera_info_to_k(msg: Any) -> np.ndarray:
    return np.asarray(msg.k, dtype=np.float32).reshape(3, 3)


def make_qos(ros_types: dict[str, Any], reliability: str, depth: int) -> Any:
    policy = (
        ros_types["ReliabilityPolicy"].RELIABLE
        if reliability == "reliable"
        else ros_types["ReliabilityPolicy"].BEST_EFFORT
    )
    return ros_types["QoSProfile"](
        history=ros_types["HistoryPolicy"].KEEP_LAST,
        depth=int(depth),
        reliability=policy,
        durability=ros_types["DurabilityPolicy"].VOLATILE,
    )


class G1TopicBuffer:
    def __init__(
        self,
        node: Any,
        topics: dict[str, str],
        ros_types: dict[str, Any],
        depth_unit: float,
        image_qos: Any,
        odom_qos: Any,
        queue_size: int = 180,
    ):
        self._lock = threading.Lock()
        self.depth_unit = float(depth_unit)
        self.queue_size = max(10, int(queue_size))
        self.rgb: tuple[float, np.ndarray] | None = None
        self.depth: tuple[float, np.ndarray] | None = None
        self.camera_info: tuple[float, np.ndarray] | None = None
        self.odom: tuple[float, np.ndarray, str] | None = None
        self.rgb_queue: deque[tuple[float, np.ndarray]] = deque(maxlen=self.queue_size)
        self.depth_queue: deque[tuple[float, np.ndarray]] = deque(maxlen=self.queue_size)
        self.camera_info_queue: deque[tuple[float, np.ndarray]] = deque(maxlen=self.queue_size)
        self.odom_queue: deque[tuple[float, np.ndarray, str]] = deque(maxlen=self.queue_size * 2)
        self.counts = {"rgb": 0, "depth": 0, "camera_info": 0, "odom": 0}
        self.odom_counts: dict[str, int] = {}
        self.odom_integrity_error: dict[str, Any] | None = None

        node.create_subscription(ros_types["Image"], topics["rgb"], self._on_rgb, image_qos)
        node.create_subscription(ros_types["Image"], topics["depth"], self._on_depth, image_qos)
        node.create_subscription(ros_types["CameraInfo"], topics["camera_info"], self._on_camera_info, image_qos)
        for topic in topics["odom"]:
            self.odom_counts[topic] = 0
            node.create_subscription(
                ros_types["Odometry"],
                topic,
                lambda msg, topic=topic: self._on_odom(msg, topic),
                odom_qos,
            )

    def _on_rgb(self, msg: Any) -> None:
        try:
            image = ros_image_to_numpy(msg, depth_unit=self.depth_unit)
        except Exception as exc:
            print("[g1-map] warning: failed to decode RGB:", repr(exc))
            return
        with self._lock:
            self.rgb = (stamp_to_sec(msg.header.stamp), image)
            self.rgb_queue.append(self.rgb)
            self.counts["rgb"] += 1

    def _on_depth(self, msg: Any) -> None:
        try:
            depth = ros_image_to_numpy(msg, depth_unit=self.depth_unit)
            depth[~np.isfinite(depth)] = 0.0
        except Exception as exc:
            print("[g1-map] warning: failed to decode depth:", repr(exc))
            return
        with self._lock:
            self.depth = (stamp_to_sec(msg.header.stamp), depth)
            self.depth_queue.append(self.depth)
            self.counts["depth"] += 1

    def _on_camera_info(self, msg: Any) -> None:
        with self._lock:
            self.camera_info = (stamp_to_sec(msg.header.stamp), camera_info_to_k(msg))
            self.camera_info_queue.append(self.camera_info)
            self.counts["camera_info"] += 1

    def _on_odom(self, msg: Any, topic: str) -> None:
        stamp_sec = stamp_to_sec(msg.header.stamp)
        pose = odom_to_matrix(msg)
        with self._lock:
            if self.odom is not None:
                metrics = implausible_pose_convention_flip(
                    self.odom[0], self.odom[1], stamp_sec, pose
                )
                if metrics is not None:
                    self.odom_integrity_error = {
                        "reason": "interleaved_pose_conventions_near_pi_flip",
                        "previous_source": self.odom[2],
                        "current_source": topic,
                        **metrics,
                    }
                    return
            self.odom = (stamp_sec, pose, topic)
            self.odom_queue.append(self.odom)
            self.counts["odom"] += 1
            self.odom_counts[topic] = self.odom_counts.get(topic, 0) + 1

    def set_external_odom(self, stamp_sec: float, pose: np.ndarray, source: str) -> None:
        with self._lock:
            if self.odom is not None:
                metrics = implausible_pose_convention_flip(
                    self.odom[0], self.odom[1], stamp_sec, pose
                )
                if metrics is not None:
                    self.odom_integrity_error = {
                        "reason": "interleaved_pose_conventions_near_pi_flip",
                        "previous_source": self.odom[2],
                        "current_source": source,
                        **metrics,
                    }
                    return
            self.odom = (float(stamp_sec), pose.astype(np.float32), source)
            self.odom_queue.append(self.odom)
            self.counts["odom"] += 1
            self.odom_counts[source] = self.odom_counts.get(source, 0) + 1

    @staticmethod
    def _nearest_by_stamp(
        queue: deque,
        stamp_sec: float,
        max_delta_sec: float,
    ) -> tuple[Any | None, float | None]:
        best: Any | None = None
        best_delta: float | None = None
        for item in reversed(queue):
            delta = abs(float(item[0]) - float(stamp_sec))
            if best_delta is None or delta < best_delta:
                best = item
                best_delta = delta
            if item[0] < stamp_sec and best_delta is not None and delta > best_delta:
                break
        if best is None or best_delta is None or best_delta > float(max_delta_sec):
            return None, best_delta
        return best, best_delta

    def synchronized_snapshot(
        self,
        *,
        max_rgb_depth_delta_sec: float,
        max_odom_delta_sec: float,
        max_camera_info_delta_sec: float,
    ) -> dict[str, Any]:
        with self._lock:
            result: dict[str, Any] = {
                "rgb": None,
                "depth": None,
                "camera_info": self.camera_info,
                "odom": None,
                "counts": dict(self.counts),
                "odom_counts": dict(self.odom_counts),
                "odom_integrity_error": self.odom_integrity_error,
                "sync": {
                    "matched": False,
                    "rgb_depth_delta_sec": None,
                    "rgb_odom_delta_sec": None,
                    "rgb_camera_info_delta_sec": None,
                    "reason": "no_rgb",
                    "queue_lengths": {
                        "rgb": len(self.rgb_queue),
                        "depth": len(self.depth_queue),
                        "camera_info": len(self.camera_info_queue),
                        "odom": len(self.odom_queue),
                    },
                },
            }
            if not self.rgb_queue:
                return result
            if not self.depth_queue:
                result["rgb"] = self.rgb
                result["sync"]["reason"] = "no_depth"
                return result
            if not self.odom_queue:
                result["rgb"] = self.rgb
                result["depth"] = self.depth
                result["sync"]["reason"] = "no_odom"
                return result

            best_diag: dict[str, Any] | None = None
            for rgb_item in reversed(self.rgb_queue):
                rgb_stamp = float(rgb_item[0])
                depth_item, depth_delta = self._nearest_by_stamp(
                    self.depth_queue,
                    rgb_stamp,
                    max_rgb_depth_delta_sec,
                )
                odom_item, odom_delta = self._nearest_by_stamp(
                    self.odom_queue,
                    rgb_stamp,
                    max_odom_delta_sec,
                )
                camera_info_item, camera_delta = self._nearest_by_stamp(
                    self.camera_info_queue,
                    rgb_stamp,
                    max_camera_info_delta_sec,
                )
                diag = {
                    "matched": False,
                    "rgb_depth_delta_sec": None if depth_delta is None else round(float(depth_delta), 6),
                    "rgb_odom_delta_sec": None if odom_delta is None else round(float(odom_delta), 6),
                    "rgb_camera_info_delta_sec": None if camera_delta is None else round(float(camera_delta), 6),
                    "reason": "",
                    "queue_lengths": result["sync"]["queue_lengths"],
                }
                best_diag = diag
                if depth_item is None:
                    diag["reason"] = "no_depth_within_delta"
                    continue
                if odom_item is None:
                    diag["reason"] = "no_odom_within_delta"
                    continue
                if camera_info_item is None:
                    diag["reason"] = "no_camera_info_within_delta"
                    continue
                diag["matched"] = True
                diag["reason"] = "matched"
                result.update(
                    {
                        "rgb": rgb_item,
                        "depth": depth_item,
                        "camera_info": camera_info_item,
                        "odom": odom_item,
                        "sync": diag,
                    }
                )
                return result

            result["rgb"] = self.rgb
            result["depth"] = self.depth
            result["odom"] = self.odom
            if best_diag is not None:
                result["sync"] = best_diag
            return result

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rgb": self.rgb,
                "depth": self.depth,
                "camera_info": self.camera_info,
                "odom": self.odom,
                "counts": dict(self.counts),
                "odom_counts": dict(self.odom_counts),
                "odom_integrity_error": self.odom_integrity_error,
            }


def start_udp_odom_listener(buffer: G1TopicBuffer, bind: str, port: int) -> tuple[threading.Event, threading.Thread]:
    source = f"udp://{bind}:{port}"
    stop_event = threading.Event()

    def run() -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind, int(port)))
        sock.settimeout(0.2)
        received = 0
        last_log = time.time()
        received_since_log = 0
        print(f"[g1-map] UDP odom listener active: {source}", flush=True)
        try:
            while not stop_event.is_set():
                try:
                    packet, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                try:
                    payload = json.loads(packet.decode("utf-8"))
                    pose = udp_odom_payload_to_matrix(payload)
                    stamp_sec = udp_odom_payload_stamp(payload)
                    buffer.set_external_odom(stamp_sec, pose, source)
                    received += 1
                    received_since_log += 1
                except Exception as exc:
                    print("[g1-map] warning: failed to decode UDP odom:", repr(exc), flush=True)
                    continue
                now = time.time()
                if now - last_log >= 5.0:
                    rate = received_since_log / (now - last_log)
                    print(
                        f"[g1-map] UDP odom received={received} recent_rate={rate:.2f}Hz last_from={addr[0]}:{addr[1]}",
                        flush=True,
                    )
                    last_log = now
                    received_since_log = 0
        finally:
            sock.close()

    thread = threading.Thread(target=run, name="g1_udp_odom_listener", daemon=True)
    thread.start()
    return stop_event, thread


def should_process_keyframe(
    *,
    now_wall: float,
    pose: np.ndarray,
    last_wall: float | None,
    last_pose: np.ndarray | None,
    min_period: float,
    min_translation: float,
    min_yaw: float,
    force_every: float,
) -> bool:
    if last_wall is not None and now_wall - last_wall < min_period:
        return False
    if last_pose is None or last_wall is None:
        return True
    translation = float(np.linalg.norm(pose[:2, 3] - last_pose[:2, 3]))
    yaw_delta = abs(math.atan2(math.sin(yaw_from_matrix(pose) - yaw_from_matrix(last_pose)), math.cos(yaw_from_matrix(pose) - yaw_from_matrix(last_pose))))
    if translation >= min_translation or yaw_delta >= min_yaw:
        return True
    return force_every > 0 and now_wall - last_wall >= force_every


def make_live_panel(rgb: np.ndarray, depth: np.ndarray, map_vis: np.ndarray, frame_idx: int, semantic_points: int) -> np.ndarray:
    rgb_small = cv2.resize(rgb, (424, 240), interpolation=cv2.INTER_AREA)
    finite = depth[np.isfinite(depth) & (depth > 0)]
    depth_max = float(np.percentile(finite, 95)) if finite.size else 1.0
    depth_vis = np.clip(depth / max(depth_max, 1e-6), 0.0, 1.0)
    depth_vis = cv2.applyColorMap((depth_vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth_vis = cv2.resize(depth_vis, (424, 240), interpolation=cv2.INTER_NEAREST)
    left = np.concatenate([rgb_small[:, :, ::-1], depth_vis], axis=0)
    right = cv2.resize(map_vis, (480, 480), interpolation=cv2.INTER_NEAREST)
    panel = np.concatenate([left, right], axis=1)
    cv2.putText(panel, f"G1 DREAM mapping | keyframe {frame_idx} | points {semantic_points}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "RGB / aligned depth / semantic 2D map", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)
    return panel


def grid_cell_to_canvas(
    row: int,
    col: int,
    grid_shape: tuple[int, int],
    canvas_shape: tuple[int, int],
) -> tuple[int, int]:
    h, w = grid_shape
    canvas_h, canvas_w = canvas_shape
    target_size = min(canvas_h, canvas_w)
    scale = target_size / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    x0 = (canvas_w - new_w) // 2
    y0 = (canvas_h - new_h) // 2
    x = x0 + int(col * scale)
    y = y0 + int((h - 1 - row) * scale)
    return x, y


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def xy_tensor_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def nearest_true_cell(mask: np.ndarray, start: tuple[int, int], max_radius: int) -> tuple[int, int] | None:
    row, col = start
    h, w = mask.shape
    if 0 <= row < h and 0 <= col < w and mask[row, col]:
        return row, col
    for radius in range(1, max_radius + 1):
        r0, r1 = max(0, row - radius), min(h, row + radius + 1)
        c0, c1 = max(0, col - radius), min(w, col + radius + 1)
        crop = mask[r0:r1, c0:c1]
        coords = np.argwhere(crop)
        if coords.size == 0:
            continue
        coords[:, 0] += r0
        coords[:, 1] += c0
        distances = np.linalg.norm(coords - np.array([row, col]), axis=1)
        best = coords[int(np.argmin(distances))]
        return int(best[0]), int(best[1])
    return None


def connected_component_from_start(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    labels_count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    row, col = start
    if labels_count <= 1 or row < 0 or col < 0 or row >= labels.shape[0] or col >= labels.shape[1]:
        return np.zeros_like(mask, dtype=bool)
    label = int(labels[row, col])
    if label <= 0:
        return np.zeros_like(mask, dtype=bool)
    return labels == label


def compute_frontier_recommendation(
    voxel_map: Any,
    base_pose: np.ndarray,
    obs_id: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    obstacles, explored, history_soft = voxel_map.get_2d_map(return_history_id=True, kernel=5)
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    history_np = (
        history_soft.detach().cpu().numpy().astype(np.float32)
        if isinstance(history_soft, torch.Tensor)
        else np.asarray(history_soft, dtype=np.float32)
    )
    navigable = explored_np & ~obstacles_np
    grid_resolution = float(voxel_map.grid_resolution)
    origin = voxel_map.grid_origin.detach().cpu().numpy() if isinstance(voxel_map.grid_origin, torch.Tensor) else np.asarray(voxel_map.grid_origin)

    base_xy = base_pose[:2, 3].astype(np.float32)
    start_row = int(base_xy[0] / grid_resolution + origin[0] + 0.5)
    start_col = int(base_xy[1] / grid_resolution + origin[1] + 0.5)
    max_snap_radius = max(1, int(float(args.frontier_start_snap_radius_m) / grid_resolution))
    start_cell = nearest_true_cell(navigable, (start_row, start_col), max_snap_radius)
    if start_cell is None:
        return {
            "ok": False,
            "reason": "no_navigable_cell_near_robot",
            "obs_id": obs_id,
            "robot_xyt": [float(base_xy[0]), float(base_xy[1]), float(yaw_from_matrix(base_pose))],
            "start_grid": [start_row, start_col],
        }

    reachable = connected_component_from_start(navigable, start_cell)
    kernel = np.ones((3, 3), dtype=np.uint8)
    reachable_dilated = cv2.dilate(reachable.astype(np.uint8), kernel, iterations=max(1, int(args.frontier_dilate_iters))).astype(bool)
    frontier = reachable_dilated & ~reachable & ~obstacles_np
    if args.frontier_unknown_only:
        frontier &= ~explored_np

    labels_count, labels = cv2.connectedComponents(frontier.astype(np.uint8), connectivity=8)
    if labels_count <= 1:
        return {
            "ok": False,
            "reason": "no_frontier_found",
            "obs_id": obs_id,
            "robot_xyt": [float(base_xy[0]), float(base_xy[1]), float(yaw_from_matrix(base_pose))],
            "start_grid": [int(start_cell[0]), int(start_cell[1])],
            "reachable_cells": int(reachable.sum()),
        }

    robot_cell = np.array(start_cell, dtype=np.float32)
    min_component_cells = max(1, int(args.frontier_min_component_cells))
    min_frontier_dist_cells = float(args.frontier_min_distance_m) / max(grid_resolution, 1e-6)
    max_frontier_dist_cells = float(args.frontier_max_distance_m) / max(grid_resolution, 1e-6)
    candidates: list[dict[str, Any]] = []
    for label in range(1, labels_count):
        coords = np.argwhere(labels == label)
        if coords.shape[0] < min_component_cells:
            continue
        dists = np.linalg.norm(coords.astype(np.float32) - robot_cell, axis=1)
        dist_mask = (dists >= min_frontier_dist_cells) & (dists <= max_frontier_dist_cells)
        if np.any(dist_mask):
            coords = coords[dist_mask]
            dists = dists[dist_mask]
        if coords.shape[0] == 0:
            continue
        # DREAM exploration prefers under-observed / older frontier zones. Use
        # history as a secondary signal, with distance as the primary spread term.
        hist = history_np[np.clip(coords[:, 0], 0, history_np.shape[0] - 1), np.clip(coords[:, 1], 0, history_np.shape[1] - 1)]
        hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
        dist_norm = dists / max(max_frontier_dist_cells, 1.0)
        hist_score = 1.0 - np.clip(hist, 0.0, 1.0)
        scores = (float(args.frontier_distance_weight) * dist_norm) + (float(args.frontier_history_weight) * hist_score)
        best_idx = int(np.argmax(scores))
        best = coords[best_idx]
        candidates.append(
            {
                "label": label,
                "cells": int((labels == label).sum()),
                "frontier_grid": [int(best[0]), int(best[1])],
                "score": float(scores[best_idx]),
                "distance_cells": float(dists[best_idx]),
            }
        )

    if not candidates:
        return {
            "ok": False,
            "reason": "frontier_components_too_small_or_out_of_range",
            "obs_id": obs_id,
            "robot_xyt": [float(base_xy[0]), float(base_xy[1]), float(yaw_from_matrix(base_pose))],
            "start_grid": [int(start_cell[0]), int(start_cell[1])],
            "frontier_cells": int(frontier.sum()),
            "reachable_cells": int(reachable.sum()),
        }

    selected = max(candidates, key=lambda item: item["score"])
    frontier_cell = np.array(selected["frontier_grid"], dtype=np.int32)
    reachable_coords = np.argwhere(reachable)
    standoff_cells = float(args.frontier_goal_standoff_m) / max(grid_resolution, 1e-6)
    max_standoff_cells = max(standoff_cells + 1.0, float(args.frontier_goal_max_standoff_m) / max(grid_resolution, 1e-6))
    d_goal = np.linalg.norm(reachable_coords.astype(np.float32) - frontier_cell.astype(np.float32), axis=1)
    valid_goal = (d_goal >= max(0.0, standoff_cells * 0.5)) & (d_goal <= max_standoff_cells)
    if np.any(valid_goal):
        goal_pool = reachable_coords[valid_goal]
        d_pool = d_goal[valid_goal]
        best_goal_idx = int(np.argmin(np.abs(d_pool - standoff_cells)))
        goal_cell = goal_pool[best_goal_idx]
    else:
        best_goal_idx = int(np.argmin(d_goal))
        goal_cell = reachable_coords[best_goal_idx]

    frontier_xy = xy_tensor_to_numpy(
        voxel_map.grid_coords_to_xy(np.array([int(frontier_cell[0]), int(frontier_cell[1])]))
    ).astype(np.float32)
    goal_xy = xy_tensor_to_numpy(
        voxel_map.grid_coords_to_xy(np.array([int(goal_cell[0]), int(goal_cell[1])]))
    ).astype(np.float32)
    goal_theta = math.atan2(float(frontier_xy[1] - goal_xy[1]), float(frontier_xy[0] - goal_xy[0]))
    robot_yaw = yaw_from_matrix(base_pose)
    rel_xy_world = np.array([float(goal_xy[0] - base_xy[0]), float(goal_xy[1] - base_xy[1])], dtype=np.float32)
    c, s = math.cos(-robot_yaw), math.sin(-robot_yaw)
    rel_body = np.array([c * rel_xy_world[0] - s * rel_xy_world[1], s * rel_xy_world[0] + c * rel_xy_world[1]], dtype=np.float32)
    heading_error = normalize_angle(goal_theta - robot_yaw)

    return {
        "ok": True,
        "mode": "recommend_only_no_robot_control",
        "obs_id": int(obs_id),
        "robot_xyt": [float(base_xy[0]), float(base_xy[1]), float(robot_yaw)],
        "start_grid": [int(start_cell[0]), int(start_cell[1])],
        "goal_xyt": [float(goal_xy[0]), float(goal_xy[1]), float(goal_theta)],
        "goal_grid": [int(goal_cell[0]), int(goal_cell[1])],
        "frontier_point_xy": [float(frontier_xy[0]), float(frontier_xy[1])],
        "frontier_grid": [int(frontier_cell[0]), int(frontier_cell[1])],
        "relative_goal_body_xy": [float(rel_body[0]), float(rel_body[1])],
        "relative_goal_distance_m": float(np.linalg.norm(rel_xy_world)),
        "relative_goal_heading_error_rad": float(heading_error),
        "frontier_cells": int(frontier.sum()),
        "reachable_cells": int(reachable.sum()),
        "selected_frontier_component_cells": int(selected["cells"]),
        "score": float(selected["score"]),
        "candidate_count": int(len(candidates)),
        "grid_resolution": float(grid_resolution),
    }


def draw_frontier_recommendation(
    map_vis: np.ndarray,
    voxel_map: Any,
    grid_shape: tuple[int, int],
    recommendation: dict[str, Any] | None,
) -> np.ndarray:
    if not recommendation or not recommendation.get("ok"):
        return map_vis
    canvas = map_vis.copy()
    canvas_shape = canvas.shape[:2]
    robot_grid = recommendation.get("start_grid")
    goal_grid = recommendation.get("goal_grid")
    frontier_grid = recommendation.get("frontier_grid")
    if robot_grid:
        rx, ry = grid_cell_to_canvas(int(robot_grid[0]), int(robot_grid[1]), grid_shape, canvas_shape)
        cv2.circle(canvas, (rx, ry), 7, (0, 255, 255), -1)
    if goal_grid:
        gx, gy = grid_cell_to_canvas(int(goal_grid[0]), int(goal_grid[1]), grid_shape, canvas_shape)
        cv2.drawMarker(canvas, (gx, gy), (0, 220, 255), markerType=cv2.MARKER_STAR, markerSize=24, thickness=2)
        if robot_grid:
            cv2.line(canvas, (rx, ry), (gx, gy), (0, 220, 255), 2)
    if frontier_grid:
        fx, fy = grid_cell_to_canvas(int(frontier_grid[0]), int(frontier_grid[1]), grid_shape, canvas_shape)
        cv2.circle(canvas, (fx, fy), 7, (255, 180, 0), 2)
        if goal_grid:
            cv2.line(canvas, (gx, gy), (fx, fy), (255, 180, 0), 1)
    text = f"frontier goal {recommendation.get('relative_goal_distance_m', 0.0):.2f}m"
    cv2.putText(canvas, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
    return canvas


def navigation_goal_grid_cell(
    voxel_map: Any,
    navigation_goal: dict[str, Any] | None,
) -> list[int] | None:
    """Convert the controller's map-frame goal to DREAM's occupancy indices.

    ``choose_active_navigation_goal`` is the authority for the next action.
    Inspection goals generally contain only ``goal_xyt`` (not ``goal_grid``),
    so deriving the cell here prevents the Rerun map from accidentally
    continuing to highlight the lower-priority frontier fallback.
    """

    if not isinstance(navigation_goal, dict) or not navigation_goal.get("ok"):
        return None
    goal = navigation_goal.get("goal_xyt")
    if not isinstance(goal, (list, tuple, np.ndarray)) or len(goal) < 2:
        return None
    try:
        goal_x = float(goal[0])
        goal_y = float(goal[1])
    except (TypeError, ValueError):
        return None
    if not np.isfinite([goal_x, goal_y]).all():
        return None
    origin = (
        voxel_map.grid_origin.detach().cpu().numpy()
        if isinstance(voxel_map.grid_origin, torch.Tensor)
        else np.asarray(voxel_map.grid_origin)
    )
    resolution = float(voxel_map.grid_resolution)
    if resolution <= 0.0 or origin.size < 2:
        return None
    return [
        int(goal_x / resolution + float(origin[0]) + 0.5),
        int(goal_y / resolution + float(origin[1]) + 0.5),
    ]


def make_zoomed_map2d_vis(
    obstacles: Any,
    explored: Any,
    voxel_map: Any,
    base_pose: np.ndarray,
    recommendation: dict[str, Any] | None,
    active_navigation_goal: dict[str, Any] | None = None,
    hide_frontier_goal: bool = False,
    target_size: int = 760,
    padding_cells: int = 24,
) -> np.ndarray:
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    free_np = explored_np & ~obstacles_np
    kernel = np.ones((3, 3), dtype=np.uint8)
    frontier_np = (~explored_np) & cv2.dilate(free_np.astype(np.uint8), kernel, iterations=1).astype(bool)

    origin = (
        voxel_map.grid_origin.detach().cpu().numpy()
        if isinstance(voxel_map.grid_origin, torch.Tensor)
        else np.asarray(voxel_map.grid_origin)
    )
    grid_resolution = float(voxel_map.grid_resolution)
    base_xy = base_pose[:2, 3]
    robot_row = int(base_xy[0] / grid_resolution + origin[0] + 0.5)
    robot_col = int(base_xy[1] / grid_resolution + origin[1] + 0.5)

    active = explored_np | obstacles_np | frontier_np
    if 0 <= robot_row < active.shape[0] and 0 <= robot_col < active.shape[1]:
        active[robot_row, robot_col] = True
    if recommendation:
        for key in ("start_grid", "goal_grid", "frontier_grid"):
            cell = recommendation.get(key)
            if cell and len(cell) >= 2:
                row, col = int(cell[0]), int(cell[1])
                if 0 <= row < active.shape[0] and 0 <= col < active.shape[1]:
                    active[row, col] = True
    active_mode = str((active_navigation_goal or {}).get("mode") or "")
    display_active_goal = not (hide_frontier_goal and active_mode == "frontier_exploration")
    active_goal_cell = (
        navigation_goal_grid_cell(voxel_map, active_navigation_goal)
        if display_active_goal
        else None
    )
    if active_goal_cell is not None:
        row, col = active_goal_cell
        if 0 <= row < active.shape[0] and 0 <= col < active.shape[1]:
            active[row, col] = True

    row_slice, col_slice = _active_grid_crop(active, int(padding_cells))
    obs_crop = obstacles_np[row_slice, col_slice]
    exp_crop = explored_np[row_slice, col_slice]
    frontier_crop = frontier_np[row_slice, col_slice]
    h, w = obs_crop.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[exp_crop] = (145, 145, 145)
    image[frontier_crop] = (210, 170, 0)
    image[obs_crop] = (40, 40, 230)
    image = cv2.flip(image, 0)

    target_size = max(240, int(target_size))
    scale = min(target_size / max(h, 1), target_size / max(w, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized

    def cell_to_px(cell: Any) -> tuple[int, int] | None:
        if not cell or len(cell) < 2:
            return None
        row = float(cell[0]) - float(row_slice.start)
        col = float(cell[1]) - float(col_slice.start)
        if row < 0 or col < 0 or row >= h or col >= w:
            return None
        x = x0 + int(round(col * scale))
        y = y0 + int(round((h - 1 - row) * scale))
        return x, y

    robot_px = cell_to_px([robot_row, robot_col])
    show_frontier_as_active = active_mode in {"", "frontier_exploration"}
    if recommendation and recommendation.get("ok") and show_frontier_as_active:
        start_px = cell_to_px(recommendation.get("start_grid")) or robot_px
        goal_px = cell_to_px(recommendation.get("goal_grid"))
        frontier_px = cell_to_px(recommendation.get("frontier_grid"))
        marker_radius = max(3, min(6, int(target_size * 0.008)))
        line_width = max(1, int(target_size * 0.0025))
        if start_px:
            cv2.circle(canvas, start_px, marker_radius, (0, 255, 255), -1)
        if goal_px:
            cv2.circle(canvas, goal_px, marker_radius + 1, (0, 220, 255), -1)
            if start_px:
                cv2.line(canvas, start_px, goal_px, (0, 220, 255), line_width)
        if frontier_px:
            cv2.circle(canvas, frontier_px, marker_radius + 1, (255, 180, 0), line_width)
            if goal_px:
                cv2.line(canvas, goal_px, frontier_px, (255, 180, 0), line_width)
        text = f"frontier {recommendation.get('relative_goal_distance_m', 0.0):.2f}m"
        cv2.putText(canvas, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
    elif robot_px:
        cv2.circle(canvas, robot_px, max(3, int(target_size * 0.007)), (0, 255, 255), -1)

    # Draw the controller-authoritative next goal last and at a larger scale.
    # This is P100 fixture inspection whenever such a target is queued; the
    # frontier remains only a fallback and must not visually override it.
    active_goal_px = cell_to_px(active_goal_cell)
    if (
        display_active_goal
        and
        isinstance(active_navigation_goal, dict)
        and active_navigation_goal.get("ok")
        and active_goal_px is not None
    ):
        marker_size = max(26, int(target_size * 0.050))
        line_width = max(2, int(target_size * 0.004))
        active_color = (65, 255, 65)  # BGR: bright green, visible on all map classes.
        if robot_px:
            cv2.line(canvas, robot_px, active_goal_px, active_color, line_width, cv2.LINE_AA)
        cv2.drawMarker(
            canvas,
            active_goal_px,
            active_color,
            markerType=cv2.MARKER_STAR,
            markerSize=marker_size,
            thickness=max(2, line_width),
        )
        target = active_navigation_goal.get("target_object")
        target = target if isinstance(target, dict) else {}
        object_id = str(target.get("object_id") or target.get("class_name") or "")
        priority = _safe_int(active_navigation_goal.get("priority"), 0)
        mode_label = "INSPECT" if active_mode == "inspect_support_object" else "FRONTIER"
        label = f"NEXT P{priority} {mode_label}"
        if object_id:
            label += f" {object_id}"
        cv2.rectangle(canvas, (5, 5), (min(target_size - 5, 12 + 12 * len(label)), 33), (8, 32, 8), -1)
        cv2.putText(
            canvas,
            label,
            (11, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            active_color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def make_frontier_debug_vis(
    obstacles: Any,
    explored: Any,
    recommendation: dict[str, Any] | None,
    target_size: int = 900,
    padding: int = 70,
) -> np.ndarray:
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    free_np = explored_np & ~obstacles_np
    kernel = np.ones((3, 3), dtype=np.uint8)
    frontier_np = (~explored_np) & cv2.dilate(free_np.astype(np.uint8), kernel, iterations=1).astype(bool)

    active = explored_np | obstacles_np | frontier_np
    if recommendation:
        for key in ("start_grid", "goal_grid", "frontier_grid"):
            cell = recommendation.get(key)
            if cell and len(cell) >= 2:
                row, col = int(cell[0]), int(cell[1])
                if 0 <= row < active.shape[0] and 0 <= col < active.shape[1]:
                    active[row, col] = True

    coords = np.argwhere(active)
    if coords.size == 0:
        row_slice = slice(0, obstacles_np.shape[0])
        col_slice = slice(0, obstacles_np.shape[1])
    else:
        r0 = max(0, int(coords[:, 0].min()) - padding)
        r1 = min(obstacles_np.shape[0], int(coords[:, 0].max()) + padding + 1)
        c0 = max(0, int(coords[:, 1].min()) - padding)
        c1 = min(obstacles_np.shape[1], int(coords[:, 1].max()) + padding + 1)
        row_slice = slice(r0, r1)
        col_slice = slice(c0, c1)

    obs_crop = obstacles_np[row_slice, col_slice]
    exp_crop = explored_np[row_slice, col_slice]
    frontier_crop = frontier_np[row_slice, col_slice]
    h, w = obs_crop.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[exp_crop] = (145, 145, 145)
    image[frontier_crop] = (220, 180, 0)
    image[obs_crop] = (40, 40, 230)

    scale = min(target_size / max(h, 1), target_size / max(w, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    canvas = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    def cell_to_px(cell: Any) -> tuple[int, int] | None:
        if not cell or len(cell) < 2:
            return None
        row = int(cell[0]) - row_slice.start
        col = int(cell[1]) - col_slice.start
        if row < 0 or col < 0 or row >= h or col >= w:
            return None
        return int(col * scale), int(row * scale)

    if recommendation and recommendation.get("ok"):
        start_px = cell_to_px(recommendation.get("start_grid"))
        goal_px = cell_to_px(recommendation.get("goal_grid"))
        frontier_px = cell_to_px(recommendation.get("frontier_grid"))
        if start_px:
            cv2.circle(canvas, start_px, 10, (0, 255, 255), -1)
            cv2.putText(canvas, "robot", (start_px[0] + 10, start_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        if goal_px:
            cv2.drawMarker(canvas, goal_px, (0, 255, 0), markerType=cv2.MARKER_STAR, markerSize=34, thickness=3)
            cv2.putText(canvas, "goal", (goal_px[0] + 10, goal_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
        if frontier_px:
            cv2.circle(canvas, frontier_px, 11, (255, 190, 0), 3)
            cv2.putText(canvas, "frontier", (frontier_px[0] + 10, frontier_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 190, 0), 2, cv2.LINE_AA)
        if start_px and goal_px:
            cv2.line(canvas, start_px, goal_px, (0, 255, 0), 2)
        if goal_px and frontier_px:
            cv2.line(canvas, goal_px, frontier_px, (255, 190, 0), 2)
        cv2.putText(
            canvas,
            f"goal dist {recommendation.get('relative_goal_distance_m', 0.0):.2f}m | score {recommendation.get('score', 0.0):.3f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        reason = "none" if not recommendation else str(recommendation.get("reason", "unknown"))
        cv2.putText(canvas, f"frontier recommendation failed: {reason}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    legend_y = max(55, canvas.shape[0] - 18)
    cv2.putText(canvas, "gray explored | red obstacle | blue frontier-edge | yellow robot | green goal", (12, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _active_grid_crop(
    active: np.ndarray,
    padding_cells: int,
) -> tuple[slice, slice]:
    coords = np.argwhere(active)
    if coords.size == 0:
        return slice(0, active.shape[0]), slice(0, active.shape[1])
    r0 = max(0, int(coords[:, 0].min()) - int(padding_cells))
    r1 = min(active.shape[0], int(coords[:, 0].max()) + int(padding_cells) + 1)
    c0 = max(0, int(coords[:, 1].min()) - int(padding_cells))
    c1 = min(active.shape[1], int(coords[:, 1].max()) + int(padding_cells) + 1)
    return slice(r0, r1), slice(c0, c1)


def _world_xy_to_grid_cell(voxel_map: Any, x: float, y: float) -> tuple[float, float]:
    resolution = float(voxel_map.grid_resolution)
    origin = (
        voxel_map.grid_origin.detach().cpu().numpy()
        if isinstance(voxel_map.grid_origin, torch.Tensor)
        else np.asarray(voxel_map.grid_origin)
    )
    return float(x) / resolution + float(origin[0]), float(y) / resolution + float(origin[1])


def _grid_cell_to_world_xy(voxel_map: Any, row: float, col: float) -> tuple[float, float]:
    resolution = float(voxel_map.grid_resolution)
    origin = (
        voxel_map.grid_origin.detach().cpu().numpy()
        if isinstance(voxel_map.grid_origin, torch.Tensor)
        else np.asarray(voxel_map.grid_origin)
    )
    return (float(row) - float(origin[0])) * resolution, (float(col) - float(origin[1])) * resolution


def _nav_pixel_from_world_xy(
    voxel_map: Any,
    x: float,
    y: float,
    row_slice: slice,
    col_slice: slice,
    scale: int,
) -> tuple[int, int] | None:
    row, col = _world_xy_to_grid_cell(voxel_map, x, y)
    local_row = row - float(row_slice.start)
    local_col = col - float(col_slice.start)
    crop_rows = int(row_slice.stop - row_slice.start)
    crop_cols = int(col_slice.stop - col_slice.start)
    if local_row < 0 or local_col < 0 or local_row >= crop_rows or local_col >= crop_cols:
        return None
    # The exported navigation image is transpose+flipud: image x is world x,
    # image y is world y, with the bottom-left pixel at origin_xy_m.
    px = int(round(local_row * scale))
    py = int(round((crop_cols - 1 - local_col) * scale))
    return px, py


def export_navigation_map(
    obstacles: Any,
    explored: Any,
    voxel_map: Any,
    base_pose: np.ndarray,
    recommendation: dict[str, Any] | None,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    resolution = float(voxel_map.grid_resolution)
    inflate_cells = int(max(0.0, float(args.nav_map_inflate_obstacles_m)) / max(resolution, 1e-6) + 0.5)
    if inflate_cells > 0:
        kernel_size = 2 * inflate_cells + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        obstacles_export = cv2.dilate(obstacles_np.astype(np.uint8), kernel, iterations=1).astype(bool)
    else:
        obstacles_export = obstacles_np
    free_np = explored_np & ~obstacles_export
    active = explored_np | obstacles_export
    if recommendation:
        for key in ("start_grid", "goal_grid", "frontier_grid"):
            cell = recommendation.get(key)
            if cell and len(cell) >= 2:
                row, col = int(cell[0]), int(cell[1])
                if 0 <= row < active.shape[0] and 0 <= col < active.shape[1]:
                    active[row, col] = True
    row_slice, col_slice = _active_grid_crop(active, int(args.nav_map_padding_cells))

    free_crop = free_np[row_slice, col_slice]
    obs_crop = obstacles_export[row_slice, col_slice]
    exp_crop = explored_np[row_slice, col_slice]
    unknown_crop = ~exp_crop

    occ_crop = np.full(free_crop.shape, 205, dtype=np.uint8)
    occ_crop[free_crop] = 254
    occ_crop[obs_crop] = 0
    occ_crop[unknown_crop] = 205

    color_crop = np.zeros((*free_crop.shape, 3), dtype=np.uint8)
    color_crop[unknown_crop] = (35, 35, 35)
    color_crop[free_crop] = (238, 238, 238)
    color_crop[obs_crop] = (30, 30, 30)

    # Convert DREAM grid (row=x, col=y) to standard map image (x right, y up).
    occ_img = np.flipud(occ_crop.T)
    color_img = np.flipud(np.transpose(color_crop, (1, 0, 2)))
    scale = max(1, int(args.nav_map_scale))
    if scale > 1:
        occ_img = cv2.resize(occ_img, (occ_img.shape[1] * scale, occ_img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        color_img = cv2.resize(color_img, (color_img.shape[1] * scale, color_img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)

    overlay = color_img.copy()
    robot_xy = [float(base_pose[0, 3]), float(base_pose[1, 3])]
    robot_px = _nav_pixel_from_world_xy(voxel_map, robot_xy[0], robot_xy[1], row_slice, col_slice, scale)
    if robot_px:
        cv2.circle(overlay, robot_px, max(3, 4 * scale), (0, 220, 255), -1)
        yaw = yaw_from_matrix(base_pose)
        tip = (
            int(robot_px[0] + math.cos(yaw) * 0.35 / max(resolution / scale, 1e-6)),
            int(robot_px[1] - math.sin(yaw) * 0.35 / max(resolution / scale, 1e-6)),
        )
        cv2.line(overlay, robot_px, tip, (0, 220, 255), max(1, scale))
    if recommendation and recommendation.get("ok"):
        goal = recommendation.get("goal_xyt") or []
        frontier = recommendation.get("frontier_point_xy") or []
        goal_px = _nav_pixel_from_world_xy(voxel_map, goal[0], goal[1], row_slice, col_slice, scale) if len(goal) >= 2 else None
        frontier_px = (
            _nav_pixel_from_world_xy(voxel_map, frontier[0], frontier[1], row_slice, col_slice, scale)
            if len(frontier) >= 2
            else None
        )
        if goal_px:
            cv2.drawMarker(overlay, goal_px, (60, 210, 60), markerType=cv2.MARKER_STAR, markerSize=max(14, 8 * scale), thickness=max(1, scale))
            if robot_px:
                cv2.line(overlay, robot_px, goal_px, (60, 210, 60), max(1, scale))
        if frontier_px:
            cv2.circle(overlay, frontier_px, max(4, 3 * scale), (255, 170, 0), max(1, scale))
            if goal_px:
                cv2.line(overlay, goal_px, frontier_px, (255, 170, 0), max(1, scale))

    png_path = output_dir / "nav_map_latest.png"
    overlay_path = output_dir / "nav_map_overlay_latest.png"
    pgm_path = output_dir / "nav_map_latest.pgm"
    yaml_path = output_dir / "nav_map_latest.yaml"
    json_path = output_dir / "nav_map_latest.json"
    cv2.imwrite(str(png_path), color_img)
    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(pgm_path), occ_img)

    origin_x, origin_y = _grid_cell_to_world_xy(voxel_map, float(row_slice.start), float(col_slice.start))
    exported_resolution = resolution / float(scale)
    yaml_payload = {
        "image": pgm_path.name,
        "mode": "trinary",
        "resolution": float(exported_resolution),
        "origin": [float(origin_x), float(origin_y), 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    metadata = {
        "ok": True,
        "frame_id": "map",
        "paths": {
            "clean_png": str(png_path),
            "overlay_png": str(overlay_path),
            "pgm": str(pgm_path),
            "yaml": str(yaml_path),
            "json": str(json_path),
        },
        "grid_resolution_m": float(resolution),
        "exported_resolution_m_per_pixel": float(exported_resolution),
        "scale": int(scale),
        "crop_grid_rows": [int(row_slice.start), int(row_slice.stop)],
        "crop_grid_cols": [int(col_slice.start), int(col_slice.stop)],
        "origin_xy_m": [float(origin_x), float(origin_y)],
        "image_convention": "columns are map x, rows are map y flipped for display/ROS map_server; origin_xy_m is the bottom-left pixel.",
        "occupancy_values": {"occupied": 0, "unknown": 205, "free": 254},
        "color_legend_bgr": {
            "unknown": [35, 35, 35],
            "free": [238, 238, 238],
            "occupied": [30, 30, 30],
        },
        "obstacle_inflation_m": float(args.nav_map_inflate_obstacles_m),
        "robot_xyt": [float(base_pose[0, 3]), float(base_pose[1, 3]), float(yaw_from_matrix(base_pose))],
        "frontier_recommendation": recommendation or {},
    }
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def _graph_nodes_by_id(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_nodes = payload.get("nodes")
    if isinstance(raw_nodes, dict):
        return {
            str(node_id): dict(node)
            for node_id, node in raw_nodes.items()
            if isinstance(node, dict)
        }
    if isinstance(raw_nodes, list):
        nodes: dict[str, dict[str, Any]] = {}
        for index, node in enumerate(raw_nodes):
            if not isinstance(node, dict):
                continue
            node_id = str(
                node.get("node_id")
                or node.get("object_id")
                or f"unnamed_node_{index}"
            )
            nodes[node_id] = dict(node)
        return nodes
    return {}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def g1_scene_graph_display_state(
    payload: dict[str, Any],
    *,
    navigation_goal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt a persisted G1 graph to the deterministic Rerun hierarchy.

    The conversion is display-only.  It does not infer or publish new scene
    graph facts: global/root-level nodes remain fixtures, while explicitly
    local fine nodes (or existing non-root children) remain fine objects.
    """

    nodes = _graph_nodes_by_id(payload)
    root_id = str(payload.get("root_id") or "floor_0")
    edge_parent_by_child: dict[str, tuple[str, str]] = {}
    for edge in payload.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        child_id = str(edge.get("child_id") or edge.get("source") or "")
        parent_id = str(edge.get("parent_id") or edge.get("target") or "")
        if child_id and parent_id:
            edge_parent_by_child[child_id] = (
                parent_id,
                str(edge.get("relation") or "on"),
            )

    fixture_candidates: list[dict[str, Any]] = []
    fine_tracks: list[dict[str, Any]] = []
    for node_id, node in sorted(nodes.items()):
        if node_id in {root_id, "floor_0"} or str(node.get("class_name") or "").lower() == "floor":
            continue
        edge_parent, edge_relation = edge_parent_by_child.get(node_id, ("", "on"))
        parent_id = str(node.get("parent_id") or edge_parent or root_id)
        relation = str(node.get("parent_relation") or edge_relation or "on")
        source = str(node.get("source") or "")
        is_fine = bool(
            node.get("is_fine_grained")
            or source == "local_fine_grained_image"
            or "::local::" in node_id
            or (parent_id not in {"", root_id, "floor_0"})
        )
        common = {
            "object_id": str(node.get("object_id") or node.get("node_id") or node_id),
            "class_name": str(node.get("class_name") or "object"),
            "confidence": node.get("confidence"),
            "existence_probability": node.get("existence_probability"),
            "memory_state": str(
                node.get("memory_state")
                or node.get("semantic_state")
                or ("persistent" if is_fine else "confirmed")
            ),
            "source": source,
        }
        if is_fine:
            evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
            fine_tracks.append(
                {
                    **common,
                    # Local ``object_id`` values (for example ``cup_1``) can
                    # repeat across inspection sessions.  The merged graph's
                    # node key is the persistent, globally unique identity.
                    "object_id": node_id,
                    "parent_id": parent_id,
                    "parent_relation": relation,
                    "seen_checks": max(
                        1,
                        _safe_int(
                            node.get("seen_checks")
                            or evidence.get("seen_checks")
                            or 1,
                            1,
                        ),
                    ),
                    "vlm_verified": bool(
                        node.get("vlm_verified")
                        or source == "local_fine_grained_image"
                    ),
                }
            )
        else:
            fixture_candidates.append(common)

    visited_ids = {
        str(entry.get("parent_id"))
        for entry in (payload.get("inspection_history") or [])
        if isinstance(entry, dict) and entry.get("parent_id")
    }
    visited_fixtures = [
        item
        for item in fixture_candidates
        if str(item.get("object_id") or "") in visited_ids
    ]
    completed_empty = {
        str(entry.get("parent_id"))
        for entry in (payload.get("inspection_history") or [])
        if isinstance(entry, dict)
        and entry.get("parent_id")
        and _safe_int(entry.get("local_objects_attached"), 0) == 0
    }
    graph = build_rerun_relation_graph_snapshot(
        fixture_candidates,
        fine_tracks,
        navigation_command=navigation_goal,
        visited_fixtures=visited_fixtures,
        fine_completed_parent_ids=completed_empty,
    )
    return {
        "graph": graph,
        "fixture_candidates": fixture_candidates,
        "fine_tracks": fine_tracks,
        "visited_fixtures": visited_fixtures,
        "node_count": len(nodes),
        "fixture_count": len(fixture_candidates),
        "fine_count": len(fine_tracks),
    }


def _scene_graph_candidate_paths(
    output_dir: Path,
    scene_graph_dir: Path | None,
) -> list[Path]:
    """Return graph candidates in the required total -> coarse order."""

    candidates = [output_dir / "total_scene_graph_latest.json"]
    latest_auto = output_dir / "auto_scene_graph_latest.json"
    if latest_auto.is_file():
        try:
            payload = json.loads(latest_auto.read_text(encoding="utf-8"))
            auto_dir = payload.get("scene_graph_output_dir")
            if auto_dir:
                candidates.append(Path(str(auto_dir)) / "scene_graph.json")
        except (OSError, json.JSONDecodeError):
            pass
    if scene_graph_dir is not None and scene_graph_dir.exists():
        try:
            recursive = sorted(
                scene_graph_dir.rglob("scene_graph.json"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            candidates.extend(recursive)
        except OSError:
            pass
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique


def load_g1_relation_display_state(
    *,
    output_dir: Path,
    scene_graph_dir: Path | None,
    navigation_goal: dict[str, Any] | None,
) -> dict[str, Any]:
    """Load the newest authoritative hierarchy without mutating graph state."""

    errors: list[str] = []
    for path in _scene_graph_candidate_paths(output_dir, scene_graph_dir):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not _graph_nodes_by_id(payload):
                raise ValueError("graph has no nodes")
            state = g1_scene_graph_display_state(
                payload,
                navigation_goal=navigation_goal,
            )
            state.update(
                {
                    "ok": True,
                    "source_path": str(path),
                    "source_kind": (
                        "cumulative_total"
                        if path == output_dir / "total_scene_graph_latest.json"
                        else "latest_coarse"
                    ),
                    "errors": errors,
                }
            )
            return state
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            errors.append(f"{path}: {exc!r}")

    empty = g1_scene_graph_display_state(
        {
            "root_id": "floor_0",
            "nodes": {
                "floor_0": {
                    "node_id": "floor_0",
                    "class_name": "floor",
                }
            },
            "edges": [],
        },
        navigation_goal=navigation_goal,
    )
    empty.update(
        {
            "ok": False,
            "source_path": "",
            "source_kind": "waiting_for_scene_graph",
            "errors": errors,
        }
    )
    return empty


def _goal_text(goal_payload: dict[str, Any] | None) -> str:
    goal = (goal_payload or {}).get("goal_xyt")
    if not isinstance(goal, (list, tuple, np.ndarray)) or len(goal) < 2:
        return "goal unavailable"
    try:
        yaw = f", yaw={float(goal[2]):.2f}" if len(goal) >= 3 else ""
        return f"({float(goal[0]):.2f}, {float(goal[1]):.2f}{yaw})"
    except (TypeError, ValueError):
        return "goal unavailable"


def load_session_navigation_display(
    output_dir: Path | None,
    navigation_goal: dict[str, Any] | None,
    inspection_goal_queue: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Prefer the optional session-navigation adapter in reviewed coordinates."""

    if output_dir is None:
        return navigation_goal, inspection_goal_queue
    goal_path = output_dir / "session_navigation_goal_latest.json"
    queue_path = output_dir / "session_navigation_queue_latest.json"
    try:
        session_goal = json.loads(goal_path.read_text(encoding="utf-8"))
        if isinstance(session_goal, dict):
            navigation_goal = session_goal
    except (OSError, json.JSONDecodeError):
        pass
    try:
        session_queue = json.loads(queue_path.read_text(encoding="utf-8"))
        if isinstance(session_queue, dict):
            inspection_goal_queue = session_queue
    except (OSError, json.JSONDecodeError):
        pass
    return navigation_goal, inspection_goal_queue


def make_g1_navigation_queue_markdown(
    navigation_goal: dict[str, Any] | None,
    inspection_goal_queue: dict[str, Any] | None,
    relation_state: dict[str, Any],
    inspection_runtime: dict[str, Any] | None = None,
) -> str:
    """Create a concise operator-facing queue for manual G1 teleoperation."""

    command = dict(navigation_goal or {})
    runtime = dict(inspection_runtime or {})
    hold = (
        runtime.get("hold")
        if isinstance(runtime.get("hold"), dict)
        else {}
    )
    fine_status = (
        runtime.get("status")
        if isinstance(runtime.get("status"), dict)
        else {}
    )
    queue = []
    if isinstance(inspection_goal_queue, dict):
        queue = [
            item
            for item in (inspection_goal_queue.get("queue") or [])
            if isinstance(item, dict)
        ]
    pending_targets = []
    if isinstance(inspection_goal_queue, dict):
        pending_targets = [
            item
            for item in (inspection_goal_queue.get("pending_targets") or [])
            if isinstance(item, dict)
        ]
    mode = str(command.get("mode") or "idle_no_goal")
    priority = _safe_int(command.get("priority"), 0)
    target = command.get("target_object")
    target = target if isinstance(target, dict) else {}
    target_id = str(target.get("object_id") or target.get("class_name") or "")
    hold_target = (
        hold.get("target_object")
        if isinstance(hold.get("target_object"), dict)
        else {}
    )
    hold_target_id = str(
        hold_target.get("object_id")
        or hold_target.get("class_name")
        or ""
    )
    hold_applies_to_active_target = bool(
        not hold_target_id
        or not target_id
        or hold_target_id == target_id
    )
    arrival = command.get("arrival")
    arrived = bool(
        isinstance(arrival, dict) and arrival.get("arrived") is True
    )
    lines = [
        "# G1 navigation queue — manual teleoperation",
        "",
    ]
    if (
        hold.get("hold_position_required") is True
        and hold_applies_to_active_target
    ):
        phase = str(hold.get("phase") or "in_progress")
        phase_labels = {
            "arrival_stable_capture_pending": "CAPTURING SYNCHRONIZED RGB-D",
            "recognition_and_graph_materialization": "VLM / DETECTOR + GRAPH UPDATE",
            "capturing": "CAPTURING SYNCHRONIZED RGB-D",
            "recognizing": "VLM / DETECTOR INFERENCE",
            "merging_total_graph": "MERGING FINE OBJECTS INTO RELATION GRAPH",
        }
        lines.extend(
            [
                "## ⛔ HOLD POSITION",
                "",
                f"- current stage: **{phase_labels.get(phase, phase)}** (`{phase}`)",
                f"- active fixture: `{target_id or hold_target_id}`",
                "- **Do not move G1. Keep G1 stationary** until this panel says MOVEMENT ALLOWED.",
                "",
            ]
        )
    elif (
        hold.get("hold_position_required") is False
        and str(hold.get("phase") or "") == "released"
        and hold_applies_to_active_target
    ):
        lines.extend(
            [
                "## 🟢 INSPECTION COMPLETE — MOVEMENT ALLOWED",
                "",
                f"- completed fixture: `{hold_target_id or target_id or 'unknown'}`",
                "- Fine graph has been materialized; proceed to the next goal.",
                "",
            ]
        )
    elif arrived and mode == "inspect_support_object":
        lines.extend(
            [
                "## 🟠 ARRIVED — STOP AND WAIT",
                "",
                f"- active fixture: `{target_id}`",
                "- The capture worker is acquiring the inspection lock.",
                "- Keep G1 stationary until capture, VLM, and graph merge finish.",
                "",
            ]
        )
    elif mode == "inspect_support_object" and command.get("ok"):
        lines.extend(
            [
                "## 🟡 DRIVE TO INSPECTION GOAL — MOVEMENT ALLOWED",
                "",
                f"- active fixture: `{target_id}`",
                "- Teleoperate toward the green P100 goal.",
                "",
            ]
        )
    elif fine_status:
        fine_state = str(fine_status.get("state") or "unknown")
        fine_labels = {
            "waiting_for_inspection_target": "WAITING FOR AN ARRIVED FIXTURE",
            "capturing": "CAPTURING SYNCHRONIZED RGB-D",
            "recognizing": "VLM / DETECTOR INFERENCE",
            "merging_total_graph": "MERGING FINE OBJECTS INTO RELATION GRAPH",
            "inspection_completed": "INSPECTION COMPLETE — FINE OBJECTS ADDED",
            "inspection_completed_no_fine_objects": "INSPECTION COMPLETE — NO FINE OBJECT ACCEPTED",
            "error_retrying": "INSPECTION ERROR — RETRYING",
            "stopped": "FINE INSPECTION WORKER STOPPED",
        }
        lines.extend(
            [
                "## Fine inspection",
                "",
                f"- state: **{fine_labels.get(fine_state, fine_state)}**",
                f"- newly attached fine objects: {int(fine_status.get('local_objects_attached') or 0)}",
                f"- cumulative fine objects: {int(fine_status.get('cumulative_local_objects') or 0)}",
                "",
            ]
        )
    lines.extend(
        [
            "## NEXT GOAL",
            "",
        ]
    )
    if command.get("ok"):
        label = "FIXTURE INSPECTION" if mode == "inspect_support_object" else "FRONTIER EXPLORATION"
        suffix = f" · `{target_id}`" if target_id else ""
        lines.append(
            f"- **P{priority} · {label}{suffix}** — goal `{_goal_text(command)}`"
        )
        if isinstance(arrival, dict):
            lines.append(
                f"- arrival: `{arrival.get('arrived', False)}`; "
                f"distance={arrival.get('distance_m', 'n/a')} m; "
                f"yaw error={arrival.get('yaw_error_deg', 'n/a')} deg"
            )
    else:
        lines.append("- **IDLE** — no safe reachable next goal")

    lines.extend(["", "## P100 fixture checks", ""])
    if queue:
        for index, item in enumerate(queue, start=1):
            object_id = str(item.get("object_id") or item.get("class_name") or "fixture")
            active = " **← ACTIVE**" if object_id == target_id else ""
            lines.append(
                f"{index}. `{object_id}` ({item.get('class_name', 'fixture')}) "
                f"goal `{_goal_text(item)}`{active}"
            )
    elif pending_targets:
        for index, item in enumerate(pending_targets, start=1):
            object_id = str(item.get("object_id") or "fixture")
            lines.append(
                f"{index}. `{object_id}` ({item.get('class_name', 'fixture')}) — "
                f"`{item.get('route_state', 'waiting_for_route_projection')}`"
            )
        lines.append(
            "- target order is committed; metric waypoints are withheld until "
            "relocalization and navigation-map validation pass"
        )
    else:
        lines.append("- queue empty; the frontier recommendation is the active fallback")

    fallback = command.get("fallback_frontier")
    if isinstance(fallback, dict) and fallback.get("ok"):
        lines.extend(
            [
                "",
                "## P10 frontier fallback",
                "",
                f"- `{_goal_text(fallback)}` (not active while a P100 target exists)",
            ]
        )

    lines.extend(
        [
            "",
            "## World-model display",
            "",
            f"- graph source: `{relation_state.get('source_kind', 'waiting')}`",
            f"- fixtures: {int(relation_state.get('fixture_count') or 0)}",
            f"- fine objects: {int(relation_state.get('fine_count') or 0)}",
            "- **Operator control only:** this view publishes no chassis command.",
        ]
    )
    return "\n".join(lines) + "\n"


def load_g1_inspection_runtime(output_dir: Path | None) -> dict[str, Any]:
    """Read the fine-inspection operator contract without mutating it.

    An existing but unreadable hold file is treated as HOLD.  Likewise, an
    in-progress fine status without a hold record is conservative HOLD rather
    than an implicit permission to move.
    """

    result: dict[str, Any] = {}
    if output_dir is None:
        return result
    for key, name in (
        ("hold", "inspection_hold_latest.json"),
        ("status", "fine_grained_inspection_status.json"),
    ):
        path = output_dir / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            if key == "hold":
                result["hold"] = {
                    "hold_position_required": True,
                    "phase": "hold_state_unreadable",
                    "fail_closed": True,
                }
            continue
        if isinstance(payload, dict):
            result[key] = payload
    status = result.get("status")
    state = (
        str(status.get("state") or "")
        if isinstance(status, dict)
        else ""
    )
    if state in {"capturing", "recognizing", "merging_total_graph"}:
        hold = result.get("hold")
        if not isinstance(hold, dict):
            result["hold"] = {
                "hold_position_required": True,
                "phase": state,
                "fail_closed": True,
                "reason": "in_progress_status_without_hold_record",
            }
    return result


def lidar_semantic_alignment_status(metadata: dict[str, Any]) -> tuple[bool, str]:
    """Accept a LiDAR/semantic overlay only with an explicit validated transform."""

    block = metadata.get("semantic_alignment")
    if not isinstance(block, dict):
        return False, "semantic_alignment_missing"
    valid = bool(block.get("valid") or block.get("physically_validated"))
    transform = (
        block.get("semantic_from_lidar")
        or block.get("dream_from_lidar")
        or block.get("transform")
    )
    try:
        shape = np.asarray(transform, dtype=np.float64).shape
    except (TypeError, ValueError):
        shape = ()
    if not valid:
        return False, str(block.get("reason") or "alignment_not_validated")
    if shape not in {(3, 3), (4, 4)}:
        return False, "validated_alignment_transform_missing"
    return True, "explicit_validated_transform"


def _annotate_lidar_alignment(
    image_bgr: np.ndarray,
    *,
    aligned: bool,
    reason: str,
) -> np.ndarray:
    canvas = image_bgr.copy()
    banner_height = min(canvas.shape[0], 54)
    color = (42, 150, 42) if aligned else (32, 72, 168)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_height), color, -1)
    title = "ALIGNED TO DREAM MAP" if aligned else "RAW LIDAR MAP - NO GOAL OVERLAY"
    cv2.putText(
        canvas,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        str(reason)[:48],
        (10, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _annotate_lidar_revision(
    image_bgr: np.ndarray,
    *,
    metadata: dict[str, Any],
    content_sha256: str,
) -> np.ndarray:
    """Make live FAST-LIO growth unmistakable in the Rerun image panel."""

    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    text = (
        f"LIVE {int(metadata.get('width') or width)}x"
        f"{int(metadata.get('height') or height)} "
        f"rev={str(metadata.get('map_updated_at') or '?')[-14:]} "
        f"sha={content_sha256[:8]}"
    )
    baseline_y = max(68, height - 10)
    cv2.rectangle(
        canvas,
        (0, max(54, baseline_y - 22)),
        (width, min(height, baseline_y + 5)),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        canvas,
        text[:72],
        (8, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (100, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def lidar_navigation_goal_grid_cell(
    metadata: dict[str, Any],
    image_shape: tuple[int, ...],
    navigation_goal: dict[str, Any] | None,
) -> tuple[int, int] | None:
    """Project a DREAM-map goal into a validated LiDAR occupancy raster.

    The alignment contract produced by ``g1_semantic_lidar_alignment.py`` is
    ``p_semantic = semantic_from_lidar @ p_lidar``.  Navigation goals are
    expressed in the DREAM semantic map, so visualization must use the inverse
    transform before applying the ROS OccupancyGrid origin/resolution.  This
    helper is deliberately fail-closed: no explicit validated transform means
    no LiDAR-map goal marker.
    """

    aligned, _reason = lidar_semantic_alignment_status(metadata)
    if not aligned:
        return None
    if not isinstance(navigation_goal, dict) or not navigation_goal.get("ok"):
        return None
    goal = navigation_goal.get("goal_xyt")
    if not isinstance(goal, (list, tuple)) or len(goal) < 2:
        return None
    try:
        semantic_xy = np.asarray([float(goal[0]), float(goal[1])], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(semantic_xy)):
        return None

    block = metadata.get("semantic_alignment")
    if not isinstance(block, dict):
        return None
    transform_value = (
        block.get("semantic_from_lidar")
        or block.get("dream_from_lidar")
        or block.get("transform")
    )
    try:
        transform = np.asarray(transform_value, dtype=np.float64)
        if transform.shape == (4, 4):
            semantic_point = np.asarray(
                [semantic_xy[0], semantic_xy[1], 0.0, 1.0],
                dtype=np.float64,
            )
            lidar_point = np.linalg.solve(transform, semantic_point)
            if abs(float(lidar_point[3])) < 1e-9:
                return None
            lidar_xy = lidar_point[:2] / float(lidar_point[3])
        elif transform.shape == (3, 3):
            semantic_point = np.asarray(
                [semantic_xy[0], semantic_xy[1], 1.0],
                dtype=np.float64,
            )
            lidar_point = np.linalg.solve(transform, semantic_point)
            if abs(float(lidar_point[2])) < 1e-9:
                return None
            lidar_xy = lidar_point[:2] / float(lidar_point[2])
        else:
            return None
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    if not np.all(np.isfinite(lidar_xy)):
        return None

    try:
        resolution = float(metadata["resolution_m"])
        origin = metadata["origin"]
        origin_x, origin_y = float(origin[0]), float(origin[1])
        height, width = int(image_shape[0]), int(image_shape[1])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if (
        not math.isfinite(resolution)
        or resolution <= 0.0
        or width <= 0
        or height <= 0
    ):
        return None
    column = int(round((float(lidar_xy[0]) - origin_x) / resolution))
    # ROS map PGM files store the positive-y edge at the top of the image.
    row = height - 1 - int(round((float(lidar_xy[1]) - origin_y) / resolution))
    if not (0 <= row < height and 0 <= column < width):
        return None
    return row, column


def _draw_lidar_navigation_goal(
    image_bgr: np.ndarray,
    cell: tuple[int, int],
    navigation_goal: dict[str, Any],
) -> np.ndarray:
    """Draw an unmistakable, publication-safe next-goal marker."""

    canvas = image_bgr.copy()
    row, column = int(cell[0]), int(cell[1])
    marker_radius = max(7, min(canvas.shape[:2]) // 35)
    green = (40, 255, 40)
    dark = (0, 70, 0)
    cv2.circle(canvas, (column, row), marker_radius + 3, dark, -1, cv2.LINE_AA)
    cv2.circle(canvas, (column, row), marker_radius, green, 2, cv2.LINE_AA)
    cv2.drawMarker(
        canvas,
        (column, row),
        green,
        markerType=cv2.MARKER_CROSS,
        markerSize=marker_radius * 2,
        thickness=2,
        line_type=cv2.LINE_AA,
    )
    priority = _safe_int(navigation_goal.get("priority"), 0)
    mode = str(navigation_goal.get("mode") or "NEXT").replace("_", " ").upper()
    label = f"NEXT P{priority} {mode}"
    text_y = row - marker_radius - 7
    if text_y < 68:
        text_y = min(canvas.shape[0] - 8, row + marker_radius + 18)
    text_x = max(5, min(column - marker_radius, canvas.shape[1] - 190))
    cv2.putText(
        canvas,
        label[:34],
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        dark,
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label[:34],
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        green,
        1,
        cv2.LINE_AA,
    )
    return canvas


def setup_rerun(open_rerun: bool, viewer_mode: str, grpc_port: int, web_port: int) -> Any | None:
    if not open_rerun:
        return None
    import rerun as rr
    import rerun.blueprint as rrb

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="DREAM semantic map", origin="/world"),
                rrb.Vertical(
                    rrb.Spatial2DView(name="rgb", origin="/camera/rgb"),
                    rrb.Spatial2DView(
                        name="DREAM RGB-D semantic occupancy + NEXT GOAL",
                        origin="/map2d/camera",
                    ),
                    rrb.Spatial2DView(
                        name="LiDAR occupancy (goal hidden until alignment is verified)",
                        origin="/map2d/lidar",
                    ),
                    row_shares=[1, 1, 1],
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(
                        name="hierarchical relation graph",
                        origin="/online_world_model/relation_hierarchy",
                        background=[24, 28, 36],
                    ),
                    rrb.TextDocumentView(
                        name="navigation queue",
                        origin="/online_world_model/navigation_queue",
                    ),
                    rrb.TextDocumentView(name="status", origin="/status"),
                    row_shares=[3, 2, 1],
                ),
                column_shares=[2, 1, 1.35],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )
    rr.init("DREAM_G1_live_mapping", spawn=False, default_blueprint=blueprint)
    grpc_port = choose_tcp_port(int(grpc_port))
    if viewer_mode == "native":
        rr.spawn(port=grpc_port, connect=True, detach_process=True, default_blueprint=blueprint)
        print(f"[g1-map] Rerun native viewer port: {grpc_port}")
    else:
        web_port = choose_tcp_port(int(web_port), used_ports={grpc_port})
        server_uri = rr.serve_grpc(grpc_port=grpc_port, server_memory_limit="4GB")
        rr.serve_web_viewer(web_port=web_port, open_browser=True, connect_to=server_uri)
        print(f"[g1-map] Rerun web viewer: http://127.0.0.1:{web_port}")
    rr.send_blueprint(blueprint)
    return True


def load_lidar_map_for_rerun(
    path: Path | None,
    active_navigation_goal: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    placeholder = np.full((240, 320, 3), 45, dtype=np.uint8)
    cv2.putText(
        placeholder,
        "Waiting for LiDAR map",
        (24, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    placeholder = _annotate_lidar_alignment(
        placeholder,
        aligned=False,
        reason="semantic_alignment_missing",
    )
    if path is None:
        return cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB), {
            "available": False,
            "reason": "disabled",
            "alignment_verified": False,
            "alignment_reason": "semantic_alignment_missing",
            "goal_overlay": False,
        }
    if not path.exists():
        return cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB), {
            "available": False,
            "reason": "map_not_written_yet",
            "path": str(path),
            "alignment_verified": False,
            "alignment_reason": "semantic_alignment_missing",
            "goal_overlay": False,
        }
    try:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            return cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB), {
                "available": False,
                "reason": "map_not_written_yet",
                "path": str(path),
                "alignment_verified": False,
                "alignment_reason": "semantic_alignment_missing",
                "goal_overlay": False,
            }
        age_sec = max(0.0, time.time() - path.stat().st_mtime)
        metadata_path = path.with_suffix(".json")
        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metadata = loaded
        alignment_verified, alignment_reason = lidar_semantic_alignment_status(metadata)
        annotated = _annotate_lidar_alignment(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            aligned=alignment_verified,
            reason=alignment_reason,
        )
        content_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        annotated = _annotate_lidar_revision(
            annotated,
            metadata=metadata,
            content_sha256=content_sha256,
        )
        goal_cell = lidar_navigation_goal_grid_cell(
            metadata,
            annotated.shape,
            active_navigation_goal,
        )
        if goal_cell is not None and isinstance(active_navigation_goal, dict):
            annotated = _draw_lidar_navigation_goal(
                annotated,
                goal_cell,
                active_navigation_goal,
            )
            goal_overlay_reason = "validated_transform"
        elif not alignment_verified:
            goal_overlay_reason = "alignment_not_verified"
        elif not isinstance(active_navigation_goal, dict) or not active_navigation_goal.get("ok"):
            goal_overlay_reason = "no_active_navigation_goal"
        else:
            goal_overlay_reason = "goal_outside_lidar_map_or_invalid"
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), {
            "available": True,
            "path": str(path),
            "age_sec": age_sec,
            "resolution_m": metadata.get("resolution_m"),
            "frame_id": metadata.get("frame_id"),
            "pose_valid": metadata.get("pose_valid"),
            "alignment_verified": alignment_verified,
            "alignment_reason": alignment_reason,
            "goal_overlay": goal_cell is not None,
            "goal_overlay_reason": goal_overlay_reason,
            "goal_cell": list(goal_cell) if goal_cell is not None else None,
            "width": int(metadata.get("width") or gray.shape[1]),
            "height": int(metadata.get("height") or gray.shape[0]),
            "map_updated_at": metadata.get("map_updated_at"),
            "exporter_updated_at": metadata.get("updated_at"),
            "content_sha256": content_sha256,
        }
    except (OSError, json.JSONDecodeError) as exc:
        return cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB), {
            "available": False,
            "reason": repr(exc),
            "path": str(path),
            "alignment_verified": False,
            "alignment_reason": "metadata_unreadable",
            "goal_overlay": False,
        }


def log_rerun(
    visualizer: Any | None,
    voxel_map: Any,
    rgb: np.ndarray,
    map_vis: np.ndarray,
    base_pose: np.ndarray,
    frame_idx: int,
    max_points: int,
    point_radius: float,
    frontier_recommendation: dict[str, Any] | None = None,
    trajectory_points: list[list[float]] | None = None,
    hide_nav_grid: bool = False,
    lidar_map_path: Path | None = None,
    active_navigation_goal: dict[str, Any] | None = None,
    inspection_goal_queue: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    scene_graph_dir: Path | None = None,
    hide_frontier_goal: bool = False,
    robot_pose_known: bool = True,
) -> None:
    if visualizer is None:
        return
    import rerun as rr

    rr.set_time("keyframe", sequence=frame_idx)
    rr.log("/camera/rgb", rr.Image(rgb))
    rr.log("/map2d/camera", rr.Image(map_vis[:, :, ::-1]))
    active_navigation_goal, inspection_goal_queue = load_session_navigation_display(
        output_dir,
        active_navigation_goal,
        inspection_goal_queue,
    )
    visual_navigation_goal = active_navigation_goal
    if (
        hide_frontier_goal
        and isinstance(active_navigation_goal, dict)
        and str(active_navigation_goal.get("mode") or "") == "frontier_exploration"
    ):
        visual_navigation_goal = None
    lidar_map, lidar_status = load_lidar_map_for_rerun(
        lidar_map_path,
        visual_navigation_goal,
    )
    rr.log("/map2d/lidar", rr.Image(lidar_map))
    relation_state = load_g1_relation_display_state(
        output_dir=output_dir or Path("."),
        scene_graph_dir=scene_graph_dir,
        navigation_goal=active_navigation_goal,
    )
    inspection_runtime = load_g1_inspection_runtime(output_dir)
    relation_image = render_rerun_relation_hierarchy(relation_state["graph"])
    rr.log(
        "/online_world_model/relation_hierarchy",
        rr.Image(relation_image[:, :, ::-1]),
    )
    rr.log(
        "/online_world_model/navigation_queue",
        rr.TextDocument(
            make_g1_navigation_queue_markdown(
                active_navigation_goal,
                inspection_goal_queue,
                relation_state,
                inspection_runtime,
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    lidar_line = (
        f"available, resolution={lidar_status.get('resolution_m')} m, "
        f"age={float(lidar_status.get('age_sec', 0.0)):.2f} s, "
        f"frame={lidar_status.get('frame_id')}, pose_valid={lidar_status.get('pose_valid')}, "
        f"semantic_alignment={'VERIFIED' if lidar_status.get('alignment_verified') else 'UNVERIFIED'}, "
        f"goal_overlay={lidar_status.get('goal_overlay', False)}, "
        f"size={lidar_status.get('width')}x{lidar_status.get('height')}, "
        f"rev={lidar_status.get('map_updated_at')}, "
        f"sha={str(lidar_status.get('content_sha256') or '')[:8]}"
        if lidar_status.get("available")
        else f"waiting ({lidar_status.get('reason')})"
    )
    active_line = (
        "none"
        if not isinstance(active_navigation_goal, dict)
        or not active_navigation_goal.get("ok")
        else (
            f"P{_safe_int(active_navigation_goal.get('priority'), 0)} "
            f"{active_navigation_goal.get('mode')} "
            f"goal={active_navigation_goal.get('goal_xyt')}"
        )
    )
    inspection_hold = (
        inspection_runtime.get("hold")
        if isinstance(inspection_runtime.get("hold"), dict)
        else {}
    )
    inspection_status = (
        inspection_runtime.get("status")
        if isinstance(inspection_runtime.get("status"), dict)
        else {}
    )
    fine_line = (
        f"HOLD ({inspection_hold.get('phase', 'in_progress')})"
        if inspection_hold.get("hold_position_required") is True
        else str(inspection_status.get("state") or "not_started")
    )
    rr.log(
        "/status",
        rr.TextDocument(
            "# DREAM G1 live mapping\n"
            f"- keyframe: {frame_idx}\n"
            "- semantic source: RealSense RGB-D + odom pose\n"
            f"- camera occupancy resolution: {float(voxel_map.grid_resolution):.3f} m/cell\n"
            f"- LiDAR occupancy: {lidar_line}\n"
            f"- authoritative next goal: {active_line}\n"
            f"- fine inspection: {fine_line}\n"
            f"- relation graph: {relation_state.get('source_kind')} "
            f"(fixtures={relation_state.get('fixture_count')}, fine={relation_state.get('fine_count')})\n"
            f"- robot pose: {'localized' if robot_pose_known else 'unknown; showing reviewed seed before relocalization'}\n"
            "- mode: offline semantic encoder, no MLLM\n"
            "- frontier recommendation: "
            + (
                "none\n"
                if not frontier_recommendation
                else (
                    f"{'ok' if frontier_recommendation.get('ok') else 'failed'} "
                    f"{frontier_recommendation.get('reason', '')} "
                    f"goal={frontier_recommendation.get('goal_xyt')}\n"
                )
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    points, _, _, colors = voxel_map.semantic_memory.get_pointcloud()
    if points is not None and colors is not None and points.nelement() > 0:
        pts = points.detach().cpu().numpy()
        rgb_values = colors.detach().cpu().numpy().astype(np.uint8)
        if max_points > 0 and pts.shape[0] > max_points:
            rng = np.random.default_rng(frame_idx)
            idx = rng.choice(np.arange(pts.shape[0]), size=max_points, replace=False)
            pts = pts[idx]
            rgb_values = rgb_values[idx]
        rr.log("/world/semantic_points", rr.Points3D(positions=pts, colors=rgb_values, radii=point_radius))

    if not hide_nav_grid:
        obstacles, explored = voxel_map.get_2d_map()
        grid_origin = voxel_map.grid_origin
        grid_resolution = float(voxel_map.grid_resolution)
        exp_pts = grid_to_world_points(tensor_to_numpy_bool(explored), grid_origin, grid_resolution, z=-0.02)
        obs_pts = grid_to_world_points(tensor_to_numpy_bool(obstacles), grid_origin, grid_resolution, z=0.02)
        if exp_pts.size:
            rr.log("/world/explored", rr.Points3D(positions=exp_pts, colors=[170, 170, 170], radii=0.018))
        if obs_pts.size:
            rr.log("/world/obstacles", rr.Points3D(positions=obs_pts, colors=[255, 70, 40], radii=0.028))
    if robot_pose_known:
        rr.log("/world/robot", rr.Transform3D(translation=base_pose[:3, 3], mat3x3=base_pose[:3, :3], axis_length=0.35))
    else:
        rr.log("/world/robot", rr.Clear(recursive=True))
    if trajectory_points and len(trajectory_points) >= 2:
        rr.log(
            "/world/trajectory",
            rr.LineStrips3D([trajectory_points], colors=[0, 220, 255], radii=0.018),
        )
    # Clear markers from the previous keyframe first.  In particular, a newly
    # available P100 inspection target must replace (not coexist with) the
    # formerly active frontier goal.
    rr.log("/world/navigation", rr.Clear(recursive=True))
    rr.log("/world/frontier_goal", rr.Clear(recursive=True))
    rr.log("/world/frontier_point", rr.Clear(recursive=True))
    rr.log("/world/frontier_goal_line", rr.Clear(recursive=True))
    active_goal = visual_navigation_goal if isinstance(visual_navigation_goal, dict) else {}
    goal = active_goal.get("goal_xyt")
    if (
        active_goal.get("ok")
        and isinstance(goal, (list, tuple, np.ndarray))
        and len(goal) >= 2
    ):
        goal_x, goal_y = float(goal[0]), float(goal[1])
        goal_yaw = float(goal[2]) if len(goal) >= 3 else 0.0
        target = active_goal.get("target_object")
        target = target if isinstance(target, dict) else {}
        target_id = str(target.get("object_id") or target.get("class_name") or "")
        priority = _safe_int(active_goal.get("priority"), 0)
        mode = str(active_goal.get("mode") or "navigation")
        label = f"NEXT P{priority} {mode}"
        if target_id:
            label += f" {target_id}"
        goal_xyz = [goal_x, goal_y, 0.10]
        robot_xyz = [
            float(base_pose[0, 3]),
            float(base_pose[1, 3]),
            0.10,
        ]
        rr.log(
            "/world/navigation/active_goal",
            rr.Points3D(
                positions=[goal_xyz],
                colors=[65, 255, 65],
                radii=0.22,
                labels=[label],
            ),
        )
        rr.log(
            "/world/navigation/robot_to_active_goal",
            rr.LineStrips3D(
                [[robot_xyz, goal_xyz]],
                colors=[65, 255, 65],
                radii=0.035,
            ),
        )
        heading_tip = [
            goal_x + 0.45 * math.cos(goal_yaw),
            goal_y + 0.45 * math.sin(goal_yaw),
            0.10,
        ]
        rr.log(
            "/world/navigation/active_goal_heading",
            rr.LineStrips3D(
                [[goal_xyz, heading_tip]],
                colors=[255, 255, 255],
                radii=0.025,
            ),
        )
        if (
            mode == "frontier_exploration"
            and frontier_recommendation
            and frontier_recommendation.get("ok")
        ):
            frontier = frontier_recommendation.get("frontier_point_xy")
            if isinstance(frontier, (list, tuple, np.ndarray)) and len(frontier) >= 2:
                rr.log(
                    "/world/navigation/frontier_point",
                    rr.Points3D(
                        positions=[[float(frontier[0]), float(frontier[1]), 0.10]],
                        colors=[0, 180, 255],
                        radii=0.12,
                        labels=["observed frontier"],
                    ),
                )


def rerun_world_model_signature(
    output_dir: Path,
    scene_graph_dir: Path | None,
) -> tuple[tuple[str, int, int], ...]:
    """Return a cheap signature for graph/fine-status updates between keyframes."""

    paths = _scene_graph_candidate_paths(output_dir, scene_graph_dir)
    paths.extend(
        [
            output_dir / "fine_grained_inspection_status.json",
            output_dir / "inspection_hold_latest.json",
            output_dir / "session_navigation_goal_latest.json",
            output_dir / "session_navigation_queue_latest.json",
        ]
    )
    signature: list[tuple[str, int, int]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            stat = path.stat()
            signature.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
        except OSError:
            continue
    return tuple(signature)


def refresh_rerun_world_model_panels(
    *,
    visualizer: Any | None,
    output_dir: Path,
    scene_graph_dir: Path | None,
    navigation_goal: dict[str, Any] | None,
    inspection_goal_queue: dict[str, Any] | None,
    frame_idx: int,
) -> None:
    """Refresh relation/queue panels immediately after fine-graph materialization."""

    if visualizer is None:
        return
    import rerun as rr

    navigation_goal, inspection_goal_queue = load_session_navigation_display(
        output_dir,
        navigation_goal,
        inspection_goal_queue,
    )
    relation_state = load_g1_relation_display_state(
        output_dir=output_dir,
        scene_graph_dir=scene_graph_dir,
        navigation_goal=navigation_goal,
    )
    inspection_runtime = load_g1_inspection_runtime(output_dir)
    relation_image = render_rerun_relation_hierarchy(relation_state["graph"])
    rr.set_time("keyframe", sequence=max(0, int(frame_idx)))
    rr.log(
        "/online_world_model/relation_hierarchy",
        rr.Image(relation_image[:, :, ::-1]),
    )
    rr.log(
        "/online_world_model/navigation_queue",
        rr.TextDocument(
            make_g1_navigation_queue_markdown(
                navigation_goal,
                inspection_goal_queue,
                relation_state,
                inspection_runtime,
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )


class Open3DLivePointCloud:
    def __init__(self, *, max_points: int, point_size: float) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.max_points = int(max_points)
        self._pcd = o3d.geometry.PointCloud()
        self._vis = o3d.visualization.Visualizer()
        if not self._vis.create_window(window_name="DREAM live semantic point cloud", width=960, height=720):
            raise RuntimeError("Open3D failed to create a visualization window.")
        self._vis.add_geometry(self._pcd)
        self._vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.45))
        render = self._vis.get_render_option()
        render.point_size = float(point_size)
        render.background_color = np.asarray([0.02, 0.02, 0.02], dtype=np.float64)
        self._has_points = False

    def update(self, points: Any, colors: Any, frame_idx: int) -> None:
        if points is None or colors is None:
            return
        pts = points.detach().cpu().numpy() if hasattr(points, "detach") else np.asarray(points)
        rgb = colors.detach().cpu().numpy() if hasattr(colors, "detach") else np.asarray(colors)
        if pts.size == 0:
            return
        pts = pts.reshape((-1, 3)).astype(np.float64)
        rgb = rgb.reshape((-1, 3)).astype(np.float64)
        if rgb.max(initial=0.0) > 1.0:
            rgb = rgb / 255.0
        if self.max_points > 0 and pts.shape[0] > self.max_points:
            rng = np.random.default_rng(int(frame_idx))
            idx = rng.choice(np.arange(pts.shape[0]), size=self.max_points, replace=False)
            pts = pts[idx]
            rgb = rgb[idx]
        self._pcd.points = self._o3d.utility.Vector3dVector(pts)
        self._pcd.colors = self._o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))
        self._vis.update_geometry(self._pcd)
        if not self._has_points:
            self._vis.reset_view_point(True)
            self._has_points = True
        self._vis.poll_events()
        self._vis.update_renderer()

    def close(self) -> None:
        try:
            self._vis.destroy_window()
        except Exception:
            pass


def save_frame_dump(output_dir: Path, obs_id: int, rgb: np.ndarray, depth: np.ndarray, k: np.ndarray, camera_pose: np.ndarray, base_pose: np.ndarray, log: dict[str, Any]) -> None:
    stem = f"{obs_id:06d}"
    for name in ["rgb", "depth", "intrinsics", "camera_pose", "base_pose"]:
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "rgb" / f"{stem}.png"), rgb[:, :, ::-1])
    cv2.imwrite(str(output_dir / "depth" / f"{stem}.png"), np.clip(depth * 1000.0, 0, 65535).astype(np.uint16))
    np.save(output_dir / "intrinsics" / f"{stem}.npy", k.astype(np.float32))
    np.save(output_dir / "camera_pose" / f"{stem}.npy", camera_pose.astype(np.float32))
    np.save(output_dir / "base_pose" / f"{stem}.npy", base_pose.astype(np.float32))
    with (output_dir / "frames.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(log, ensure_ascii=False) + "\n")


def compute_mapping_metrics(
    obstacles: Any,
    explored: Any,
    semantic_points: int,
    grid_resolution: float,
) -> dict[str, Any]:
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    free_np = explored_np & ~obstacles_np
    unknown_np = ~explored_np

    kernel = np.ones((3, 3), dtype=np.uint8)
    free_dilated = cv2.dilate(free_np.astype(np.uint8), kernel, iterations=1).astype(bool)
    frontier_np = unknown_np & free_dilated

    explored_cells = int(explored_np.sum())
    obstacle_cells = int(obstacles_np.sum())
    free_cells = int(free_np.sum())
    frontier_cells = int(frontier_np.sum())
    cell_area = float(grid_resolution) * float(grid_resolution)
    return {
        "explored_cells": explored_cells,
        "obstacle_cells": obstacle_cells,
        "free_cells": free_cells,
        "frontier_cells": frontier_cells,
        "explored_area_m2": explored_cells * cell_area,
        "free_area_m2": free_cells * cell_area,
        "semantic_points": int(semantic_points),
    }


def add_growth_metrics(metrics: dict[str, Any], history: list[dict[str, Any]], window: int) -> dict[str, Any]:
    metrics = dict(metrics)
    if len(history) >= window:
        prev = history[-window]
    elif history:
        prev = history[0]
    else:
        prev = None

    if prev is None:
        metrics.update(
            {
                "window": 0,
                "explored_growth_ratio": None,
                "semantic_growth_ratio": None,
                "frontier_delta": None,
            }
        )
        return metrics

    explored_prev = max(int(prev.get("explored_cells", 0)), 1)
    semantic_prev = max(int(prev.get("semantic_points", 0)), 1)
    metrics.update(
        {
            "window": int(min(window, len(history))),
            "explored_growth_ratio": (int(metrics["explored_cells"]) - int(prev.get("explored_cells", 0))) / explored_prev,
            "semantic_growth_ratio": (int(metrics["semantic_points"]) - int(prev.get("semantic_points", 0))) / semantic_prev,
            "frontier_delta": int(metrics["frontier_cells"]) - int(prev.get("frontier_cells", 0)),
        }
    )
    return metrics


def should_auto_stop(args: argparse.Namespace, metrics: dict[str, Any], processed_keyframes: int) -> tuple[bool, str]:
    if args.stop_mode != "auto":
        return False, ""
    if processed_keyframes < max(1, int(args.auto_stop_min_keyframes)):
        return False, "not_enough_keyframes"

    explored_growth = metrics.get("explored_growth_ratio")
    semantic_growth = metrics.get("semantic_growth_ratio")
    if explored_growth is None or semantic_growth is None:
        return False, "not_enough_metric_history"

    frontier_ok = int(metrics.get("frontier_cells", 0)) <= int(args.auto_stop_max_frontier_cells)
    explored_ok = float(explored_growth) <= float(args.auto_stop_max_explored_growth_ratio)
    semantic_ok = float(semantic_growth) <= float(args.auto_stop_max_semantic_growth_ratio)
    if frontier_ok and explored_ok and semantic_ok:
        reason = (
            "auto_stop_converged:"
            f" frontier_cells={metrics.get('frontier_cells')}"
            f" explored_growth={float(explored_growth):.6f}"
            f" semantic_growth={float(semantic_growth):.6f}"
        )
        return True, reason
    return False, (
        "auto_stop_not_converged:"
        f" frontier_ok={frontier_ok}"
        f" explored_ok={explored_ok}"
        f" semantic_ok={semantic_ok}"
    )


def discover_relevant_topics(node: Any) -> dict[str, list[str]]:
    patterns = {
        "camera": ["camera", "image", "depth", "rgb"],
        "odom": ["odom", "localization"],
        "lidar": ["lidar", "livox", "point", "cloud"],
    }
    result = {key: [] for key in patterns}
    for name, types in node.get_topic_names_and_types():
        lowered = name.lower()
        type_text = ",".join(types)
        for key, tokens in patterns.items():
            if any(token in lowered for token in tokens):
                result[key].append(f"{name} [{type_text}]")
    return {key: sorted(values) for key, values in result.items()}


def resolve_scene_graph_dir(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    suffix: str = "",
) -> Path:
    scene_graph_dir = (
        Path(args.scene_graph_output_dir).expanduser().resolve()
        if args.scene_graph_output_dir
        else ROOT / "relation_result" / f"g1_{output_dir.name}"
    )
    if suffix:
        scene_graph_dir = scene_graph_dir / suffix
    return scene_graph_dir


def run_scene_graph(
    args: argparse.Namespace,
    map_path: Path,
    output_dir: Path,
    *,
    scene_graph_dir: Path | None = None,
    log_suffix: str = "",
) -> dict[str, Any]:
    scene_graph_dir = scene_graph_dir or resolve_scene_graph_dir(args, output_dir)
    scene_graph_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "build_scene_graph_from_semantic_map.py"),
        "--map",
        str(map_path),
        "--output-dir",
        str(scene_graph_dir),
        "--classes",
        str(Path(args.scene_graph_classes).expanduser().resolve()),
        "--device",
        args.device,
        "--min-score-margin",
        str(args.scene_graph_min_score_margin),
        "--min-similarity",
        str(args.scene_graph_min_similarity),
        "--dbscan-eps",
        str(args.scene_graph_dbscan_eps),
        "--dbscan-min-samples",
        str(args.scene_graph_dbscan_min_samples),
        "--min-points-per-object",
        str(args.scene_graph_min_points_per_object),
        "--max-total-objects",
        str(args.scene_graph_max_total_objects),
        "--large-object-merge-center-distance",
        str(args.scene_graph_large_object_merge_center_distance),
        "--pose-ghost-center-distance",
        str(args.scene_graph_pose_ghost_center_distance),
        "--pose-ghost-minor-axis-distance",
        str(args.scene_graph_pose_ghost_minor_axis_distance),
        "--pose-ghost-vertical-overlap",
        str(args.scene_graph_pose_ghost_vertical_overlap),
        "--pose-ghost-classes",
        args.scene_graph_pose_ghost_classes,
    ]
    if args.scene_graph_class_min_similarity:
        cmd.extend(["--class-min-similarity", args.scene_graph_class_min_similarity])
    if args.scene_graph_class_prompt_aliases:
        cmd.extend(["--class-prompt-aliases", args.scene_graph_class_prompt_aliases])
    if args.scene_graph_class_dbscan_eps:
        cmd.extend(["--class-dbscan-eps", args.scene_graph_class_dbscan_eps])
    if args.scene_graph_class_dbscan_min_samples:
        cmd.extend(["--class-dbscan-min-samples", args.scene_graph_class_dbscan_min_samples])
    if args.scene_graph_class_min_points_per_object:
        cmd.extend(["--class-min-points-per-object", args.scene_graph_class_min_points_per_object])
    if args.scene_graph_class_min_height_m:
        cmd.extend(["--class-min-height-m", args.scene_graph_class_min_height_m])
    if args.scene_graph_class_min_horizontal_span_m:
        cmd.extend(
            [
                "--class-min-horizontal-span-m",
                args.scene_graph_class_min_horizontal_span_m,
            ]
        )
    if args.scene_graph_class_min_horizontal_minor_span_m:
        cmd.extend(
            [
                "--class-min-horizontal-minor-span-m",
                args.scene_graph_class_min_horizontal_minor_span_m,
            ]
        )
    if args.scene_graph_pose_ghost_suppression:
        cmd.append("--pose-ghost-suppression")
    if args.scene_graph_use_object_association:
        cmd.extend(
            [
                "--use-object-association",
                "--association-spatial-weight",
                str(args.scene_graph_association_spatial_weight),
                "--association-visual-weight",
                str(args.scene_graph_association_visual_weight),
                "--association-text-weight",
                str(args.scene_graph_association_text_weight),
                "--association-min-overall-similarity",
                str(args.scene_graph_association_min_overall_similarity),
                "--association-min-visual-similarity",
                str(args.scene_graph_association_min_visual_similarity),
                "--association-max-center-distance",
                str(args.scene_graph_association_max_center_distance),
                "--association-min-iou",
                str(args.scene_graph_association_min_iou),
                "--association-large-object-classes",
                args.scene_graph_association_large_object_classes,
                "--association-large-object-max-center-distance",
                str(args.scene_graph_association_large_object_max_center_distance),
                "--association-large-object-min-visual-similarity",
                str(args.scene_graph_association_large_object_min_visual_similarity),
                "--association-large-object-min-vertical-overlap",
                str(args.scene_graph_association_large_object_min_vertical_overlap),
                "--association-large-object-min-extent-similarity",
                str(args.scene_graph_association_large_object_min_extent_similarity),
            ]
        )
        if args.scene_graph_association_large_object_long_range:
            cmd.append("--association-large-object-long-range")
    if args.scene_graph_no_render_png:
        cmd.append("--no-render-png")
    if args.scene_graph_use_owl_verify:
        cmd.extend(["--use-owl-verify", "--owl-keep-unverified"])
    if args.scene_graph_align_floor:
        cmd.append("--align-floor")
    if args.scene_graph_competitive_class_assignment:
        cmd.append("--competitive-class-assignment")
    if args.scene_graph_use_mllm_verify:
        cmd.extend(
            [
                "--use-mllm-verify",
                "--mllm-provider",
                args.scene_graph_mllm_provider,
                "--mllm-model",
                args.scene_graph_mllm_model,
                "--mllm-input-scope",
                args.scene_graph_mllm_input_scope,
                "--mllm-max-frames-per-object",
                str(args.scene_graph_mllm_max_frames_per_object),
                "--mllm-min-positive-votes",
                str(args.scene_graph_mllm_min_positive_votes),
                "--mllm-confidence-threshold",
                str(args.scene_graph_mllm_confidence_threshold),
                "--mllm-timeout-sec",
                str(args.scene_graph_mllm_timeout_sec),
            ]
        )
        if args.scene_graph_mllm_base_url:
            cmd.extend(["--mllm-base-url", args.scene_graph_mllm_base_url])
        if args.scene_graph_mllm_max_objects > 0:
            cmd.extend(["--mllm-max-objects", str(args.scene_graph_mllm_max_objects)])
        if not args.scene_graph_mllm_keep_unverified:
            cmd.append("--mllm-drop-unverified")
    print("[g1-map] building scene graph:")
    print(" ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    log_name = "scene_graph" + (f"_{log_suffix}" if log_suffix else "")
    (output_dir / f"{log_name}_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    (output_dir / f"{log_name}_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (output_dir / f"{log_name}_stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Scene graph build failed with code {proc.returncode}")
    print(proc.stdout)
    rerun_result: dict[str, Any] = {"ok": False, "skipped": False}
    rerun_cmd = [
        sys.executable,
        str(ROOT / "tools" / "visualize_scene_graph_in_rerun.py"),
        "--map",
        str(map_path),
        "--scene-graph-dir",
        str(scene_graph_dir),
        "--output-rrd",
        str(scene_graph_dir / "scene_graph_rerun.rrd"),
    ]
    print("[g1-map] building Rerun scene graph overlay:")
    print(" ".join(rerun_cmd))
    rerun_proc = subprocess.run(rerun_cmd, cwd=str(ROOT), text=True, capture_output=True)
    (output_dir / f"{log_name}_rerun_command.txt").write_text(" ".join(rerun_cmd) + "\n", encoding="utf-8")
    (output_dir / f"{log_name}_rerun_stdout.log").write_text(rerun_proc.stdout, encoding="utf-8")
    (output_dir / f"{log_name}_rerun_stderr.log").write_text(rerun_proc.stderr, encoding="utf-8")
    if rerun_proc.returncode == 0:
        print(rerun_proc.stdout)
        rerun_result = {
            "ok": True,
            "output_rrd": str(scene_graph_dir / "scene_graph_rerun.rrd"),
            "command": rerun_cmd,
        }
    else:
        print(rerun_proc.stdout)
        print(rerun_proc.stderr, file=sys.stderr)
        rerun_result = {
            "ok": False,
            "error": f"Rerun scene graph overlay failed with code {rerun_proc.returncode}",
            "command": rerun_cmd,
        }
    registry_result: dict[str, Any] | None = None
    if not args.disable_persistent_registry:
        try:
            registry_path = (
                Path(args.persistent_registry_path).expanduser().resolve()
                if args.persistent_registry_path
                else resolve_scene_graph_dir(args, output_dir) / "object_registry.json"
            )
            registry_result = update_persistent_registry(
                scene_objects_path=scene_graph_dir / "scene_objects.json",
                registry_path=registry_path,
                output_dir=scene_graph_dir,
                snapshot_id=scene_graph_dir.name,
                static_classes=args.persistent_static_classes,
                movable_classes=args.persistent_movable_classes,
                max_center_distance=float(args.persistent_match_center_distance),
                min_iou=float(args.persistent_match_min_iou),
                static_remove_after_misses=int(args.persistent_static_remove_after_misses),
                movable_remove_after_misses=int(args.persistent_movable_remove_after_misses),
            )
            print("[g1-map] persistent registry:", json.dumps(registry_result, ensure_ascii=False))
        except Exception as exc:
            registry_result = {"ok": False, "error": repr(exc)}
            print("[g1-map] warning: persistent registry update failed:", repr(exc), file=sys.stderr)
    return {"output_dir": str(scene_graph_dir), "command": cmd, "rerun": rerun_result, "registry": registry_result}


def split_names_set(raw: str) -> set[str]:
    return {item.strip().lower() for item in str(raw).split(",") if item.strip()}


def load_inspection_visited_ids(output_dir: Path, args: argparse.Namespace) -> set[str]:
    visited = split_names_set(args.inspection_visited_ids)
    visited_path = output_dir / "inspection_visited_ids.txt"
    if visited_path.exists():
        for line in visited_path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            visited.update(split_names_set(line))
    return visited


def load_scene_graph_objects(scene_graph_dir: Path) -> list[dict[str, Any]]:
    for name in ["persistent_scene_objects.json", "scene_objects.json"]:
        path = scene_graph_dir / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
            return [item for item in payload["objects"] if isinstance(item, dict)]
    return []


def scene_object_label(obj: dict[str, Any]) -> str:
    return str(obj.get("persistent_id") or obj.get("object_id") or obj.get("id") or "object")


def scene_object_center_xy(obj: dict[str, Any]) -> tuple[float, float] | None:
    center = obj.get("center")
    if isinstance(center, list) and len(center) >= 2:
        return float(center[0]), float(center[1])
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    if isinstance(bbox_min, list) and isinstance(bbox_max, list) and len(bbox_min) >= 2 and len(bbox_max) >= 2:
        return (float(bbox_min[0]) + float(bbox_max[0])) * 0.5, (float(bbox_min[1]) + float(bbox_max[1])) * 0.5
    latest = obj.get("latest_object")
    if isinstance(latest, dict):
        return scene_object_center_xy(latest)
    return None


def scene_object_bbox_xy(obj: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    if isinstance(bbox_min, list) and isinstance(bbox_max, list) and len(bbox_min) >= 2 and len(bbox_max) >= 2:
        return float(bbox_min[0]), float(bbox_min[1]), float(bbox_max[0]), float(bbox_max[1])
    latest = obj.get("latest_object")
    if isinstance(latest, dict):
        return scene_object_bbox_xy(latest)
    return None


def scene_object_bbox_xyz(obj: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    if isinstance(bbox_min, list) and isinstance(bbox_max, list) and len(bbox_min) >= 3 and len(bbox_max) >= 3:
        return [float(value) for value in bbox_min[:3]], [float(value) for value in bbox_max[:3]]
    latest = obj.get("latest_object")
    if isinstance(latest, dict):
        return scene_object_bbox_xyz(latest)
    return None


def load_live_inspection_camera_model(
    args: argparse.Namespace,
    output_dir: Path,
) -> CameraModel | None:
    if args.inspection_disable_camera_coverage:
        return None
    intrinsics = sorted((output_dir / "intrinsics").glob("*.npy"))
    if not intrinsics:
        return None
    try:
        k = np.load(intrinsics[-1]).astype(np.float64).reshape((3, 3))
        t_base_camera = np.asarray(args._inspection_t_base_camera, dtype=np.float64).reshape((4, 4))
        return CameraModel(
            width=int(args._inspection_image_width),
            height=int(args._inspection_image_height),
            intrinsics=k,
            t_base_camera=t_base_camera,
            min_depth_m=float(args._inspection_min_depth_m),
            max_depth_m=float(args._inspection_max_depth_m),
            image_margin_ratio=float(args.inspection_image_margin_ratio),
        )
    except Exception as exc:
        print(f"[g1-map] warning: inspection camera model unavailable: {exc!r}", file=sys.stderr)
        return None


def load_inspection_navigation_context(
    nav_map_path: Path,
    robot_xyt: list[float] | None,
    clearance_m: float,
) -> dict[str, Any] | None:
    if robot_xyt is None or not nav_map_path.exists():
        return None
    try:
        metadata = json.loads(nav_map_path.read_text(encoding="utf-8"))
        image_path = Path(metadata.get("paths", {}).get("clean_png", "")).expanduser()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        free_bgr = np.asarray(metadata.get("color_legend_bgr", {}).get("free", [238, 238, 238]), dtype=np.int16)
        free = np.max(np.abs(image.astype(np.int16) - free_bgr.reshape(1, 1, 3)), axis=2) <= 8
        scale = max(1, int(metadata.get("scale", 1)))
        if scale > 1:
            free = cv2.resize(
                free.astype(np.uint8),
                (max(1, image.shape[1] // scale), max(1, image.shape[0] // scale)),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        resolution = float(metadata.get("exported_resolution_m_per_pixel", 0.1)) * scale
        origin = metadata.get("origin_xy_m", [0.0, 0.0])
        origin_xy = (float(origin[0]), float(origin[1]))
        clearance_cells = max(0, int(math.ceil(float(clearance_m) / max(resolution, 1e-6))))
        free_clearance = (
            cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
            * resolution
        )
        navigable = free
        if clearance_cells > 0:
            kernel_size = clearance_cells * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            eroded = cv2.erode(free.astype(np.uint8), kernel, iterations=1).astype(bool)
            if np.any(eroded):
                navigable = eroded
        safe_cells = np.argwhere(navigable)
        if safe_cells.size == 0:
            return None
        robot_col = (float(robot_xyt[0]) - origin_xy[0]) / resolution
        robot_row = navigable.shape[0] - 1 - (float(robot_xyt[1]) - origin_xy[1]) / resolution
        distances = np.square(safe_cells[:, 0] - robot_row) + np.square(safe_cells[:, 1] - robot_col)
        start = safe_cells[int(np.argmin(distances))]
        reachable = connected_component_from_start(navigable, (int(start[0]), int(start[1])))
        reachable_cells = np.argwhere(reachable)
        if reachable_cells.size == 0:
            return None
        reachable_xy = np.column_stack(
            (
                origin_xy[0] + reachable_cells[:, 1].astype(np.float64) * resolution,
                origin_xy[1] + (navigable.shape[0] - 1 - reachable_cells[:, 0]).astype(np.float64) * resolution,
            )
        )
        return {
            "reachable_xy": reachable_xy,
            "resolution_m": resolution,
            "clearance_m": float(clearance_m),
            "reachable_cells": int(reachable_cells.shape[0]),
            "robot_start_xy": [
                float(origin_xy[0] + int(start[1]) * resolution),
                float(origin_xy[1] + (navigable.shape[0] - 1 - int(start[0])) * resolution),
            ],
            "occupancy_map": OccupancyMap(
                image=np.where(free, 255, 0).astype(np.uint8),
                resolution=resolution,
                origin_xyt=(origin_xy[0], origin_xy[1], 0.0),
                clearance_m=free_clearance,
            ),
        }
    except Exception as exc:
        print(f"[g1-map] warning: inspection navigation context failed: {exc!r}", file=sys.stderr)
        return None


def point_to_bbox_clearance(xy: np.ndarray, bbox_xy: tuple[float, float, float, float]) -> np.ndarray:
    min_x, min_y, max_x, max_y = bbox_xy
    dx = np.maximum(np.maximum(min_x - xy[:, 0], 0.0), xy[:, 0] - max_x)
    dy = np.maximum(np.maximum(min_y - xy[:, 1], 0.0), xy[:, 1] - max_y)
    return np.hypot(dx, dy)


def choose_inspection_goal(
    center_xy: tuple[float, float],
    bbox_xy: tuple[float, float, float, float] | None,
    robot_xyt: list[float] | None,
    standoff_m: float,
    standoff_tolerance_m: float,
    nav_context: dict[str, Any] | None,
    fixture: dict[str, Any] | None = None,
    camera: CameraModel | None = None,
    required_surface_coverage: float = 0.85,
    min_standoff_m: float | None = None,
    max_standoff_m: float | None = None,
) -> tuple[list[float] | None, dict[str, Any]]:
    ox, oy = center_xy
    if bbox_xy is None:
        bbox_xy = (ox, oy, ox, oy)
    if nav_context is not None:
        reachable_xy = nav_context.get("reachable_xy")
        if isinstance(reachable_xy, np.ndarray) and reachable_xy.ndim == 2 and reachable_xy.shape[1] == 2:
            clearance = point_to_bbox_clearance(reachable_xy, bbox_xy)
            min_clearance = max(
                float(nav_context.get("clearance_m", 0.0)),
                float(min_standoff_m) if min_standoff_m is not None else standoff_m - standoff_tolerance_m,
            )
            max_clearance = (
                float(max_standoff_m)
                if max_standoff_m is not None
                else standoff_m + standoff_tolerance_m
            )
            valid = (clearance >= min_clearance) & (clearance <= max_clearance)
            if np.any(valid):
                pool = reachable_xy[valid]
                pool_clearance = clearance[valid]
                vectors = pool - np.asarray([[ox, oy]], dtype=np.float64)
                vector_norm = np.maximum(np.linalg.norm(vectors, axis=1), 1e-6)
                if robot_xyt is not None:
                    preferred = np.asarray([float(robot_xyt[0]) - ox, float(robot_xyt[1]) - oy], dtype=np.float64)
                    preferred /= max(float(np.linalg.norm(preferred)), 1e-6)
                    cosine = np.clip((vectors @ preferred) / vector_norm, -1.0, 1.0)
                    angle_error = np.arccos(cosine)
                    travel = np.linalg.norm(pool - np.asarray([[robot_xyt[0], robot_xyt[1]]], dtype=np.float64), axis=1)
                else:
                    angle_error = np.zeros(pool.shape[0], dtype=np.float64)
                    travel = np.zeros(pool.shape[0], dtype=np.float64)
                camera_coverage = np.ones(pool.shape[0], dtype=np.float64)
                inspection_surface = "not_checked"
                if camera is not None and fixture is not None:
                    try:
                        surface, inspection_surface = fixture_inspection_samples(fixture)
                        for index, candidate in enumerate(pool):
                            yaw = math.atan2(oy - float(candidate[1]), ox - float(candidate[0]))
                            _visible, _projected, coverage = project_surface(
                                surface,
                                (float(candidate[0]), float(candidate[1]), yaw),
                                camera,
                            )
                            camera_coverage[index] = coverage
                    except Exception as exc:
                        return None, {
                            "method": "camera_coverage_planning_failed",
                            "feasible": False,
                            "error": repr(exc),
                            "bbox_xy": [float(value) for value in bbox_xy],
                        }
                    coverage_valid = camera_coverage >= float(required_surface_coverage)
                    if not np.any(coverage_valid):
                        best_coverage_index = int(np.argmax(camera_coverage))
                        return None, {
                            "method": "no_reachable_camera_view_with_required_coverage",
                            "feasible": False,
                            "bbox_xy": [float(value) for value in bbox_xy],
                            "inspection_surface": inspection_surface,
                            "required_surface_coverage": float(required_surface_coverage),
                            "best_surface_coverage": float(camera_coverage[best_coverage_index]),
                            "best_candidate_xyt": [
                                float(pool[best_coverage_index, 0]),
                                float(pool[best_coverage_index, 1]),
                                float(math.atan2(oy - pool[best_coverage_index, 1], ox - pool[best_coverage_index, 0])),
                            ],
                            "reason": "continue_exploration_or_recalibrate_camera_extrinsics",
                        }
                else:
                    coverage_valid = np.ones(pool.shape[0], dtype=bool)
                score = (
                    np.abs(pool_clearance - standoff_m) * 3.0
                    + angle_error * 0.45
                    + travel * 0.02
                    + (1.0 - camera_coverage) * 4.0
                )
                score[~coverage_valid] = np.inf
                best_index = int(np.argmin(score))
                gx, gy = float(pool[best_index, 0]), float(pool[best_index, 1])
                yaw = math.atan2(oy - gy, ox - gx)
                return [gx, gy, float(yaw)], {
                    "method": "reachable_free_cell_around_bbox",
                    "feasible": True,
                    "bbox_xy": [float(value) for value in bbox_xy],
                    "requested_bbox_standoff_m": float(standoff_m),
                    "allowed_bbox_standoff_m": [float(min_clearance), float(max_clearance)],
                    "actual_bbox_clearance_m": float(pool_clearance[best_index]),
                    "navigation_clearance_m": float(nav_context.get("clearance_m", 0.0)),
                    "reachable_cells": int(nav_context.get("reachable_cells", 0)),
                    "camera_coverage_checked": camera is not None and fixture is not None,
                    "inspection_surface": inspection_surface,
                    "required_surface_coverage": float(required_surface_coverage),
                    "predicted_surface_coverage": float(camera_coverage[best_index]),
                }
            return None, {
                "method": "no_reachable_free_cell_around_bbox",
                "feasible": False,
                "bbox_xy": [float(value) for value in bbox_xy],
                "requested_bbox_standoff_m": float(standoff_m),
                "standoff_tolerance_m": float(standoff_tolerance_m),
                "allowed_bbox_standoff_m": [float(min_clearance), float(max_clearance)],
                "reachable_cells": int(nav_context.get("reachable_cells", 0)),
            }
    if robot_xyt is None:
        direction = (1.0, 0.0)
    else:
        dx = float(robot_xyt[0]) - ox
        dy = float(robot_xyt[1]) - oy
        norm = math.hypot(dx, dy)
        direction = (dx / norm, dy / norm) if norm > 1e-6 else (1.0, 0.0)
    half_x = max(0.0, (bbox_xy[2] - bbox_xy[0]) * 0.5)
    half_y = max(0.0, (bbox_xy[3] - bbox_xy[1]) * 0.5)
    edge_distance = min(
        half_x / max(abs(direction[0]), 1e-6),
        half_y / max(abs(direction[1]), 1e-6),
    )
    gx = ox + direction[0] * (edge_distance + standoff_m)
    gy = oy + direction[1] * (edge_distance + standoff_m)
    yaw = math.atan2(oy - gy, ox - gx)
    return [float(gx), float(gy), float(yaw)], {
        "method": "bbox_standoff_without_navigation_map",
        "feasible": None,
        "bbox_xy": [float(value) for value in bbox_xy],
        "requested_bbox_standoff_m": float(standoff_m),
    }


def inspection_arrival_status(
    robot_xyt: list[float] | None,
    goal_xyt: list[float],
    distance_threshold: float,
    yaw_threshold_deg: float,
) -> dict[str, Any]:
    if robot_xyt is None:
        return {"known": False, "arrived": False, "reason": "robot_pose_unknown"}
    dx = float(goal_xyt[0]) - float(robot_xyt[0])
    dy = float(goal_xyt[1]) - float(robot_xyt[1])
    distance = math.hypot(dx, dy)
    yaw_err = normalize_angle(float(goal_xyt[2]) - float(robot_xyt[2]))
    yaw_err_deg = abs(math.degrees(yaw_err))
    return {
        "known": True,
        "arrived": bool(distance <= distance_threshold and yaw_err_deg <= yaw_threshold_deg),
        "distance_m": float(distance),
        "yaw_error_deg": float(yaw_err_deg),
        "distance_threshold_m": float(distance_threshold),
        "yaw_threshold_deg": float(yaw_threshold_deg),
    }


def load_robot_xyt_from_nav_map(nav_map_path: Path) -> list[float] | None:
    if not nav_map_path.exists():
        return None
    try:
        payload = json.loads(nav_map_path.read_text(encoding="utf-8"))
        value = payload.get("robot_xyt")
        if isinstance(value, list) and len(value) >= 3:
            return [float(value[0]), float(value[1]), float(value[2])]
    except Exception:
        return None
    return None


def plan_multiview_inspection_queue_items(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    fixture: dict[str, Any],
    object_id: str,
    class_name: str,
    state: str,
    robot_xyt: list[float] | None,
    nav_context: dict[str, Any],
    camera_model: CameraModel,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    occupancy = nav_context.get("occupancy_map")
    if not isinstance(occupancy, OccupancyMap):
        return [], {"ok": False, "reason": "occupancy_map_unavailable"}
    planned_fixture = dict(fixture)
    bounds = scene_object_bbox_xyz(planned_fixture)
    if bounds is None:
        return [], {"ok": False, "reason": "fixture_3d_bounds_unavailable"}
    planned_fixture["bbox_min"], planned_fixture["bbox_max"] = bounds
    if (
        class_name == "table"
        and args.inspection_table_footprint_shape == "circle"
    ):
        extent_x = bounds[1][0] - bounds[0][0]
        extent_y = bounds[1][1] - bounds[0][1]
        planned_fixture["footprint_shape"] = "circle"
        planned_fixture["radius_m"] = 0.25 * (extent_x + extent_y)
    result = plan_fixture_viewpoints(
        planned_fixture,
        occupancy,
        camera_model,
        robot_xyt=(
            None
            if robot_xyt is None
            else (float(robot_xyt[0]), float(robot_xyt[1]), float(robot_xyt[2]))
        ),
        standoff_m=float(args.inspection_standoff_m),
        angle_samples=int(args.inspection_multiview_angle_samples),
        robot_radius_m=float(args.inspection_goal_clearance_m),
        safety_margin_m=0.0,
        surface_grid_size=int(args.inspection_multiview_surface_grid_size),
        required_coverage=float(args.inspection_required_surface_coverage),
        max_views=int(args.inspection_multiview_max_views),
        allow_partial_views=True,
        minimum_view_coverage=float(args.inspection_multiview_min_view_coverage),
        support_focus_classes="table",
    )
    if not result.get("ok"):
        return [], result
    progress_path = output_dir / "inspection_multiview_progress.json"
    progress = load_inspection_progress(progress_path)
    completed = completed_viewpoint_ids(progress, object_id)
    selected = list(result.get("selected_viewpoints") or [])
    items: list[dict[str, Any]] = []
    for view_index, view in enumerate(selected):
        viewpoint_id = f"{object_id}::{view.get('candidate_id') or view_index}"
        if viewpoint_id in completed:
            continue
        goal_xyt = [float(value) for value in view["pose_xyt"][:3]]
        distance_to_robot = (
            None
            if robot_xyt is None
            else math.hypot(
                goal_xyt[0] - float(robot_xyt[0]),
                goal_xyt[1] - float(robot_xyt[1]),
            )
        )
        items.append(
            {
                "object_id": object_id,
                "class_name": class_name,
                "state": state or "unknown",
                "center_xy": [
                    0.5 * (bounds[0][0] + bounds[1][0]),
                    0.5 * (bounds[0][1] + bounds[1][1]),
                ],
                "goal_xyt": goal_xyt,
                "goal_yaw_deg": float(math.degrees(goal_xyt[2])),
                "goal_selection": {
                    "method": "greedy_multiview_surface_set_cover",
                    "feasible": True,
                    "single_view_surface_coverage": float(
                        max(
                            float(candidate.get("surface_coverage") or 0.0)
                            for candidate in result.get("candidates") or [{}]
                        )
                    ),
                    "planned_combined_surface_coverage": float(
                        result["combined_surface_coverage"]
                    ),
                    "inspection_surface": result["inspection_surface"],
                },
                "multiview_inspection": {
                    "schema_version": "dream/multiview-inspection-view/v1",
                    "viewpoint_id": viewpoint_id,
                    "view_index": view_index,
                    "required_view_count": len(selected),
                    "required_combined_coverage": float(
                        result["required_coverage"]
                    ),
                    "planned_combined_coverage": float(
                        result["combined_surface_coverage"]
                    ),
                    "surface_sample_count": int(result["surface_sample_count"]),
                    "visible_surface_indices": list(
                        view.get("visible_surface_indices") or []
                    ),
                    "partial_view": not bool(view.get("image_margin_valid")),
                    "per_view_surface_coverage": float(
                        view.get("surface_coverage") or 0.0
                    ),
                    "fusion_policy": "map_frame_rgbd_cluster_then_persistent_id",
                },
                "distance_to_robot_m": distance_to_robot,
                "arrival": inspection_arrival_status(
                    robot_xyt,
                    goal_xyt,
                    float(args.inspection_arrival_distance_m),
                    float(args.inspection_arrival_yaw_deg),
                ),
                "num_points": fixture.get("num_points"),
                "confidence": fixture.get("confidence"),
            }
        )
    return items, result


def inspection_object_order(args: argparse.Namespace) -> list[str]:
    return [
        value.strip().lower()
        for value in str(args.inspection_object_order or "").split(",")
        if value.strip()
    ]


def inspection_object_rank(args: argparse.Namespace, object_id: str) -> int:
    order = inspection_object_order(args)
    normalized = str(object_id).strip().lower()
    try:
        return order.index(normalized)
    except ValueError:
        return len(order) + 1000


def seed_reviewed_inspection_task_queue(
    *,
    args: argparse.Namespace,
    scene_graph_dir: Path,
    output_dir: Path,
    obs_id: int,
) -> dict[str, Any]:
    """Commit target order before localization, without fabricating waypoints."""

    support_classes = split_names_set(args.inspection_support_classes)
    visited_ids = load_inspection_visited_ids(output_dir, args)
    targets: list[dict[str, Any]] = []
    for item in load_scene_graph_objects(scene_graph_dir):
        object_id = scene_object_label(item)
        class_name = str(item.get("class_name") or "").strip().lower()
        if (
            class_name not in support_classes
            or object_id.strip().lower() in visited_ids
        ):
            continue
        geometry = item.get("geometry_stats") or {}
        review = geometry.get("manual_review") or {}
        size = review.get("size") or item.get("bbox_extent")
        targets.append(
            {
                "object_id": object_id,
                "class_name": class_name,
                "center_xy": list((item.get("center") or [None, None])[:2]),
                "reviewed_size_m": size,
                "route_state": "waiting_for_relocalization_and_navigation_projection",
                "goal_xyt": None,
                "dispatch_ready": False,
                "fine_inspection_required": True,
            }
        )
    targets.sort(
        key=lambda item: (
            inspection_object_rank(args, str(item["object_id"])),
            str(item["object_id"]),
        )
    )
    for sequence, item in enumerate(targets, start=1):
        item["sequence"] = sequence
        item["task_id"] = f"inspect_{item['object_id']}"
    payload = {
        "schema_version": "dream/g1-reviewed-inspection-task-queue/v1",
        "ok": False,
        "reason": "reviewed_targets_seeded_before_relocalization",
        "obs_id": int(obs_id),
        "scene_graph_dir": str(scene_graph_dir),
        "robot_xyt": None,
        "support_classes": sorted(support_classes),
        "object_order": inspection_object_order(args),
        "selected": None,
        "queue": [],
        "pending_targets": targets,
        "blocked_objects": [
            {
                "object_id": item["object_id"],
                "class_name": item["class_name"],
                "reason": item["route_state"],
            }
            for item in targets
        ],
        "dispatch_contract": {
            "target_order_committed": True,
            "metric_goal_dispatch_enabled": False,
            "enable_condition": (
                "reviewed map relocalization committed and current navigation map "
                "can project a collision-cleared inspection viewpoint"
            ),
            "navigation_adapter_status": "contract_only_not_connected",
        },
    }
    for name in (
        "inspection_task_queue_initial.json",
        "inspection_goal_queue_latest.json",
    ):
        (output_dir / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    with (output_dir / "inspection_goal_queues.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def projected_inspection_queue_ready(value: dict[str, Any] | None) -> bool:
    if not isinstance(value, dict):
        return False
    return any(
        isinstance(item, dict)
        and isinstance(item.get("goal_xyt"), list)
        and len(item["goal_xyt"]) >= 3
        for item in (value.get("queue") or [])
    )


def build_inspection_goal_queue(
    *,
    args: argparse.Namespace,
    scene_graph_dir: Path,
    output_dir: Path,
    obs_id: int,
    reason: str,
) -> dict[str, Any]:
    support_classes = split_names_set(args.inspection_support_classes)
    visited_ids = load_inspection_visited_ids(output_dir, args)
    robot_xyt = load_robot_xyt_from_nav_map(output_dir / "nav_map_latest.json")
    nav_context = load_inspection_navigation_context(
        output_dir / "nav_map_latest.json",
        robot_xyt,
        float(args.inspection_goal_clearance_m),
    )
    objects = load_scene_graph_objects(scene_graph_dir)
    camera_model = load_live_inspection_camera_model(args, output_dir)
    candidates: list[dict[str, Any]] = []
    blocked_candidates: list[dict[str, Any]] = []
    for obj in objects:
        class_name = str(obj.get("class_name", "")).strip().lower()
        obj_id = scene_object_label(obj)
        state = str(obj.get("state", "unknown")).strip().lower()
        if class_name not in support_classes or obj_id.lower() in visited_ids:
            continue
        if state == "stale" and not args.inspection_include_stale:
            continue
        center_xy = scene_object_center_xy(obj)
        if center_xy is None:
            continue
        if nav_context is None and args.inspection_require_navigation_map:
            blocked_candidates.append(
                {
                    "object_id": obj_id,
                    "class_name": class_name,
                    "center_xy": [float(center_xy[0]), float(center_xy[1])],
                    "reason": "navigation_map_or_reachable_free_space_unavailable",
                }
            )
            continue
        if (
            camera_model is None
            and args.inspection_require_camera_model
            and not args.inspection_disable_camera_coverage
        ):
            blocked_candidates.append(
                {
                    "object_id": obj_id,
                    "class_name": class_name,
                    "center_xy": [float(center_xy[0]), float(center_xy[1])],
                    "reason": "calibrated_camera_model_or_intrinsics_unavailable",
                }
            )
            continue
        bbox_xy = scene_object_bbox_xy(obj)
        bbox_xyz = scene_object_bbox_xyz(obj)
        fixture_for_viewpoint = {
            **obj,
            "node_id": obj_id,
            "class_name": class_name,
        }
        if bbox_xyz is not None:
            fixture_for_viewpoint["bbox_min"] = bbox_xyz[0]
            fixture_for_viewpoint["bbox_max"] = bbox_xyz[1]
        if (
            args.inspection_multiview_enabled
            and nav_context is not None
            and camera_model is not None
            and bbox_xyz is not None
        ):
            multiview_items, multiview_plan = plan_multiview_inspection_queue_items(
                args=args,
                output_dir=output_dir,
                fixture=fixture_for_viewpoint,
                object_id=obj_id,
                class_name=class_name,
                state=state,
                robot_xyt=robot_xyt,
                nav_context=nav_context,
                camera_model=camera_model,
            )
            if multiview_items:
                rank = inspection_object_rank(args, obj_id)
                for sequence_item in multiview_items:
                    sequence_item["object_order_rank"] = rank
                candidates.extend(multiview_items)
                continue
            if multiview_plan.get("candidate_count", 0) > 0:
                blocked_candidates.append(
                    {
                        "object_id": obj_id,
                        "class_name": class_name,
                        "center_xy": [float(center_xy[0]), float(center_xy[1])],
                        "reason": "multiview_combined_coverage_not_reached",
                        "multiview_plan": multiview_plan,
                    }
                )
                continue
        goal_xyt, goal_selection = choose_inspection_goal(
            center_xy,
            bbox_xy,
            robot_xyt,
            float(args.inspection_standoff_m),
            float(args.inspection_standoff_tolerance_m),
            nav_context,
            fixture=fixture_for_viewpoint,
            camera=camera_model,
            required_surface_coverage=float(args.inspection_required_surface_coverage),
            min_standoff_m=float(args.inspection_min_standoff_m),
            max_standoff_m=float(args.inspection_max_standoff_m),
        )
        if goal_xyt is None:
            blocked_candidates.append(
                {
                    "object_id": obj_id,
                    "class_name": class_name,
                    "center_xy": [float(center_xy[0]), float(center_xy[1])],
                    "goal_selection": goal_selection,
                    "reason": "no_reachable_free_inspection_viewpoint",
                }
            )
            continue
        distance_to_robot = None
        if robot_xyt is not None:
            distance_to_robot = math.hypot(center_xy[0] - robot_xyt[0], center_xy[1] - robot_xyt[1])
        candidates.append(
            {
                "object_id": obj_id,
                "class_name": class_name,
                "state": state or "unknown",
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "goal_xyt": goal_xyt,
                "goal_yaw_deg": float(math.degrees(goal_xyt[2])),
                "goal_selection": goal_selection,
                "distance_to_robot_m": None if distance_to_robot is None else float(distance_to_robot),
                "arrival": inspection_arrival_status(
                    robot_xyt,
                    goal_xyt,
                    float(args.inspection_arrival_distance_m),
                    float(args.inspection_arrival_yaw_deg),
                ),
                "num_points": obj.get("num_points"),
                "confidence": obj.get("confidence"),
                "object_order_rank": inspection_object_rank(args, obj_id),
            }
        )
    candidates.sort(
        key=lambda item: (
            int(
                item.get(
                    "object_order_rank",
                    inspection_object_rank(args, str(item.get("object_id") or "")),
                )
            ),
            item.get("distance_to_robot_m") is None,
            item.get("distance_to_robot_m") or 0.0,
        )
    )
    target_sequence: dict[str, int] = {}
    for item in candidates:
        object_id = str(item.get("object_id") or "")
        if object_id not in target_sequence:
            target_sequence[object_id] = len(target_sequence) + 1
        item["task_sequence"] = target_sequence[object_id]
    payload = {
        "ok": bool(candidates),
        "reason": reason,
        "obs_id": int(obs_id),
        "scene_graph_dir": str(scene_graph_dir),
        "robot_xyt": robot_xyt,
        "support_classes": sorted(support_classes),
        "object_order": inspection_object_order(args),
        "camera_coverage_gate_enabled": not bool(args.inspection_disable_camera_coverage),
        "visited_ids": sorted(visited_ids),
        "selected": candidates[0] if candidates else None,
        "queue": candidates,
        "blocked_objects": blocked_candidates,
        "pending_targets": [],
        "dispatch_contract": {
            "target_order_committed": True,
            "metric_goal_dispatch_enabled": bool(candidates),
            "navigation_adapter_status": "contract_only_not_connected",
        },
        "usage": "Manually drive G1 to selected.goal_xyt, then capture local RGB-D for fine-grained relation graph.",
    }
    queue_path = output_dir / "inspection_goal_queue_latest.json"
    history_path = output_dir / "inspection_goal_queues.jsonl"
    queue_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def refresh_inspection_goal_queue_arrivals(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    inspection_goal_queue: dict[str, Any] | None,
    obs_id: int,
    reason: str,
) -> dict[str, Any] | None:
    if not isinstance(inspection_goal_queue, dict):
        return inspection_goal_queue
    blocked_objects = inspection_goal_queue.get("blocked_objects")
    retry_every = max(1, int(args.inspection_blocked_retry_every))
    if isinstance(blocked_objects, list) and blocked_objects and int(obs_id) % retry_every == 0:
        scene_graph_dir_raw = str(inspection_goal_queue.get("scene_graph_dir") or "").strip()
        scene_graph_dir = Path(scene_graph_dir_raw).expanduser() if scene_graph_dir_raw else None
        if scene_graph_dir is not None and scene_graph_dir.exists():
            return build_inspection_goal_queue(
                args=args,
                scene_graph_dir=scene_graph_dir,
                output_dir=output_dir,
                obs_id=obs_id,
                reason="retry_blocked_inspection_viewpoints",
            )
    queue = inspection_goal_queue.get("queue")
    if not isinstance(queue, list) or not queue:
        return inspection_goal_queue
    robot_xyt = load_robot_xyt_from_nav_map(output_dir / "nav_map_latest.json")
    visited_ids = load_inspection_visited_ids(output_dir, args)
    multiview_progress = load_inspection_progress(
        output_dir / "inspection_multiview_progress.json"
    )
    refreshed = dict(inspection_goal_queue)
    refreshed["obs_id"] = int(obs_id)
    refreshed["reason"] = reason
    refreshed["robot_xyt"] = robot_xyt
    refreshed_queue: list[dict[str, Any]] = []
    for item in queue:
        if not isinstance(item, dict):
            continue
        if str(item.get("object_id", "")).strip().lower() in visited_ids:
            continue
        contract = item.get("multiview_inspection")
        if isinstance(contract, dict):
            viewpoint_id = str(contract.get("viewpoint_id") or "")
            if viewpoint_id in completed_viewpoint_ids(
                multiview_progress, str(item.get("object_id") or "")
            ):
                continue
        updated = dict(item)
        goal_xyt = updated.get("goal_xyt")
        if isinstance(goal_xyt, list) and len(goal_xyt) >= 3:
            updated["arrival"] = inspection_arrival_status(
                robot_xyt,
                [float(goal_xyt[0]), float(goal_xyt[1]), float(goal_xyt[2])],
                float(args.inspection_arrival_distance_m),
                float(args.inspection_arrival_yaw_deg),
            )
        refreshed_queue.append(updated)
    refreshed["queue"] = refreshed_queue
    refreshed["ok"] = bool(refreshed_queue)
    refreshed["visited_ids"] = sorted(visited_ids)
    selected_id = None
    selected_viewpoint_id = None
    selected = refreshed.get("selected")
    if isinstance(selected, dict):
        selected_id = selected.get("object_id")
        selected_contract = selected.get("multiview_inspection")
        if isinstance(selected_contract, dict):
            selected_viewpoint_id = selected_contract.get("viewpoint_id")
    refreshed["selected"] = next(
        (
            item
            for item in refreshed_queue
            if selected_id is not None
            and item.get("object_id") == selected_id
            and (
                selected_viewpoint_id is None
                or (
                    isinstance(item.get("multiview_inspection"), dict)
                    and item["multiview_inspection"].get("viewpoint_id")
                    == selected_viewpoint_id
                )
            )
        ),
        refreshed_queue[0] if refreshed_queue else None,
    )
    (output_dir / "inspection_goal_queue_latest.json").write_text(
        json.dumps(refreshed, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return refreshed


def restore_inspection_goal_queue(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    obs_id: int,
) -> dict[str, Any]:
    queue_path = output_dir / "inspection_goal_queue_latest.json"
    if not queue_path.exists():
        return {}
    try:
        persisted = json.loads(queue_path.read_text(encoding="utf-8"))
        if not isinstance(persisted, dict):
            return {}
        scene_graph_dir_raw = str(persisted.get("scene_graph_dir") or "").strip()
        scene_graph_dir = Path(scene_graph_dir_raw).expanduser() if scene_graph_dir_raw else None
        if scene_graph_dir is not None and scene_graph_dir.exists() and load_scene_graph_objects(scene_graph_dir):
            restored = build_inspection_goal_queue(
                args=args,
                scene_graph_dir=scene_graph_dir,
                output_dir=output_dir,
                obs_id=obs_id,
                reason="restored_after_mapping_restart",
            )
        else:
            restored = refresh_inspection_goal_queue_arrivals(
                args=args,
                output_dir=output_dir,
                inspection_goal_queue=persisted,
                obs_id=obs_id,
                reason="restored_after_mapping_restart",
            ) or {}
        print(
            f"[g1-map] restored inspection queue: {len(restored.get('queue') or [])} pending target(s)",
            flush=True,
        )
        return restored
    except Exception as exc:
        print(f"[g1-map] warning: failed to restore inspection queue: {exc!r}", file=sys.stderr)
        return {}


def keep_existing_inspection_queue_on_build_failure(
    result: dict[str, Any] | None,
    existing: dict[str, Any],
) -> dict[str, Any]:
    candidate = result.get("inspection_goal_queue") if isinstance(result, dict) else None
    if isinstance(candidate, dict) and isinstance(candidate.get("queue"), list):
        return candidate
    return existing


def choose_active_navigation_goal(
    *,
    output_dir: Path,
    obs_id: int,
    frontier_recommendation: dict[str, Any] | None,
    inspection_goal_queue: dict[str, Any] | None,
    reason: str,
) -> dict[str, Any]:
    queue = []
    if isinstance(inspection_goal_queue, dict):
        raw_queue = inspection_goal_queue.get("queue") or []
        if isinstance(raw_queue, list):
            queue = [item for item in raw_queue if isinstance(item, dict)]
    if queue:
        selected = inspection_goal_queue.get("selected") if isinstance(inspection_goal_queue, dict) else None
        if not isinstance(selected, dict):
            selected = queue[0]
        payload = {
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "reason": reason,
            "obs_id": int(obs_id),
            "goal_xyt": selected.get("goal_xyt"),
            "goal_yaw_deg": selected.get("goal_yaw_deg"),
            "target_object": {
                "object_id": selected.get("object_id"),
                "class_name": selected.get("class_name"),
                "state": selected.get("state"),
                "center_xy": selected.get("center_xy"),
            },
            "arrival": selected.get("arrival"),
            "multiview_inspection": selected.get("multiview_inspection"),
            "queue_size": len(queue),
            "navigation_queue": queue,
            "source": "inspection_goal_queue",
            "fallback_frontier": frontier_recommendation or {},
            "usage": "Inspection goals have priority over frontier exploration. Capture local RGB-D after arrival, then mark the object id as visited.",
        }
    elif frontier_recommendation and frontier_recommendation.get("ok"):
        payload = {
            "ok": True,
            "mode": "frontier_exploration",
            "priority": 10,
            "reason": reason,
            "obs_id": int(obs_id),
            "goal_xyt": frontier_recommendation.get("goal_xyt"),
            "frontier_point_xy": frontier_recommendation.get("frontier_point_xy"),
            "relative_goal_body_xy": frontier_recommendation.get("relative_goal_body_xy"),
            "relative_goal_distance_m": frontier_recommendation.get("relative_goal_distance_m"),
            "relative_goal_heading_error_rad": frontier_recommendation.get("relative_goal_heading_error_rad"),
            "queue_size": 0,
            "navigation_queue": [
                {
                    "object_id": "frontier_exploration",
                    "class_name": "frontier",
                    "goal_xyt": frontier_recommendation.get("goal_xyt"),
                }
            ],
            "source": "frontier_recommendation",
            "usage": "No pending support/container inspection target; continue exploration.",
        }
    else:
        payload = {
            "ok": False,
            "mode": "idle_no_goal",
            "priority": 0,
            "reason": reason,
            "obs_id": int(obs_id),
            "queue_size": 0,
            "navigation_queue": [],
            "frontier": frontier_recommendation or {},
        }
    latest_path = output_dir / "navigation_goal_latest.json"
    history_path = output_dir / "navigation_goals.jsonl"
    latest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def build_scene_graph_snapshot_from_map(
    *,
    args: argparse.Namespace,
    snapshot_map_path: Path,
    output_dir: Path,
    scene_graph_dir: Path,
    obs_id: int,
    reason: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": False,
        "reason": reason,
        "obs_id": int(obs_id),
        "semantic_map_path": str(snapshot_map_path),
        "scene_graph_output_dir": str(scene_graph_dir),
    }
    if args.build_scene_graph_on_exit:
        try:
            scene_graph = run_scene_graph(
                args,
                snapshot_map_path,
                output_dir,
                scene_graph_dir=scene_graph_dir,
                log_suffix=f"{reason}_{obs_id:04d}",
            )
            scripted_table = apply_scripted_demo_table_gate(
                args=args,
                scene_graph_dir=scene_graph_dir,
                obs_id=obs_id,
            )
            inspection_queue = build_inspection_goal_queue(
                args=args,
                scene_graph_dir=scene_graph_dir,
                output_dir=output_dir,
                obs_id=obs_id,
                reason=reason,
            )
            result.update(
                {
                    "ok": True,
                    "scene_graph": scene_graph,
                    "scripted_demo_table": scripted_table,
                    "inspection_goal_queue": inspection_queue,
                }
            )
            print(
                "[g1-map] inspection queue:",
                json.dumps(inspection_queue.get("selected") or {"status": "empty"}, ensure_ascii=False),
            )
        except Exception as exc:
            result.update({"ok": False, "error": repr(exc)})
            print(f"[g1-map] {reason} scene graph failed:", repr(exc), file=sys.stderr)
    else:
        result.update({"ok": True, "scene_graph": {"status": "disabled_not_requested"}})
    (output_dir / f"{reason}_{obs_id:04d}_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def _scripted_demo_vec3(raw: str, *, name: str) -> list[float]:
    values = [float(item.strip()) for item in str(raw).split(",") if item.strip()]
    if len(values) != 3 or not np.all(np.isfinite(np.asarray(values))):
        raise ValueError(f"{name} must contain exactly three finite comma-separated values")
    return values


def apply_scripted_demo_table_gate(
    *,
    args: argparse.Namespace,
    scene_graph_dir: Path,
    obs_id: int,
) -> dict[str, Any]:
    """Gate one fixed table into the isolated supplementary-video profile.

    Ordinary coarse extraction never queries ``table`` in this profile.  The
    first 20-frame snapshot remains unchanged; the unique staged table becomes
    visible when the second snapshot completes at 40 processed keyframes.
    """

    if not bool(getattr(args, "scripted_demo_table", False)):
        return {"enabled": False}
    publish_keyframe = max(
        1, int(getattr(args, "scripted_demo_table_publish_keyframe", 40))
    )
    published = int(obs_id) + 1 >= publish_keyframe
    center = _scripted_demo_vec3(args.scripted_demo_table_center, name="table center")
    bbox_min = _scripted_demo_vec3(args.scripted_demo_table_bbox_min, name="table bbox min")
    bbox_max = _scripted_demo_vec3(args.scripted_demo_table_bbox_max, name="table bbox max")
    table_id = "table_001"
    table_object = {
        "object_id": table_id,
        "persistent_id": table_id,
        "class_name": "table",
        "state": "active",
        "center": center,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "num_points": 192,
        "confidence": 1.0,
        "source": "scripted_supplementary_video_fixture",
        "published_after_keyframe": publish_keyframe,
    }

    for name in ("scene_objects.json", "persistent_scene_objects.json"):
        path = scene_graph_dir / name
        payload: Any = []
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            objects = payload.get("objects") if isinstance(payload.get("objects"), list) else []
            filtered = [
                item for item in objects
                if not isinstance(item, dict)
                or str(item.get("class_name") or "").strip().lower() != "table"
            ]
            if published:
                filtered.append(dict(table_object))
            payload["objects"] = filtered
        else:
            objects = payload if isinstance(payload, list) else []
            payload = [
                item for item in objects
                if not isinstance(item, dict)
                or str(item.get("class_name") or "").strip().lower() != "table"
            ]
            if published:
                payload.append(dict(table_object))
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    graph_path = scene_graph_dir / "scene_graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
    removed_ids = {
        str(node_id)
        for node_id, node in nodes.items()
        if isinstance(node, dict)
        and str(node.get("class_name") or "").strip().lower() == "table"
    }
    for node_id in removed_ids:
        nodes.pop(node_id, None)
    root_id = str(graph.get("root_id") or "floor_0")
    root = nodes.get(root_id)
    if isinstance(root, dict):
        root["children"] = [
            child for child in (root.get("children") or [])
            if str(child) not in removed_ids and str(child) != table_id
        ]
    for edge_key in ("edges", "secondary_edges"):
        edges = graph.get(edge_key)
        if isinstance(edges, list):
            graph[edge_key] = [
                edge for edge in edges
                if not isinstance(edge, dict)
                or not any(str(value) in removed_ids or str(value) == table_id for value in edge.values())
            ]
    if published:
        nodes[table_id] = {
            "node_id": table_id,
            "object_id": table_id,
            "class_name": "table",
            "parent_id": root_id,
            "parent_relation": "on",
            "children": [],
            "is_part": False,
            "center": center,
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "nav_pose": None,
            "confidence": 1.0,
            "state": "active",
            "source": "scripted_supplementary_video_fixture",
            "evidence": {
                "num_points": 192,
                "geometry_stats": {"support_surface_z": 0.133415},
                "published_after_keyframe": publish_keyframe,
            },
        }
        if isinstance(root, dict):
            root.setdefault("children", []).append(table_id)
    graph["nodes"] = nodes
    graph["scripted_demo"] = {
        "enabled": True,
        "published": published,
        "publish_keyframe": publish_keyframe,
        "source": "fixed_fixture_for_supplementary_video",
    }
    graph_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "enabled": True,
        "published": published,
        "publish_keyframe": publish_keyframe,
        "table_id": table_id if published else "",
    }


def write_control_state(
    *,
    control_dir: Path,
    output_dir: Path,
    scene_graph_dir: Path,
    stop_file: Path,
    processed_keyframes: int,
    state: str,
    message: str = "",
) -> None:
    control_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": state,
        "message": message,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "scene_graph_output_dir": str(scene_graph_dir),
        "stop_file": str(stop_file),
        "processed_keyframes": int(processed_keyframes),
        "commands": {
            "pause": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py pause",
            "resume": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py resume",
            "snapshot": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py snapshot",
            "navigation_handoff": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py navigation-handoff",
            "stop": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py stop",
            "status": "python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py status",
        },
    }
    (control_dir / "current_run.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    env_path = Path("/tmp/g1_dream_last_run.env")
    managed_keys = {"OUT", "REL", "G1_DREAM_CONTROL_DIR", "G1_DREAM_STOP_FILE"}
    preserved_lines: list[str] = []
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if any(line.startswith(f"export {key}=") for key in managed_keys):
                continue
            preserved_lines.append(line)
    env_lines = preserved_lines + [
        f"export OUT={sh_quote(str(output_dir))}",
        f"export REL={sh_quote(str(scene_graph_dir))}",
        f"export G1_DREAM_CONTROL_DIR={sh_quote(str(control_dir))}",
        f"export G1_DREAM_STOP_FILE={sh_quote(str(stop_file))}",
        "",
    ]
    env_path.write_text("\n".join(env_lines), encoding="utf-8")


def sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"


def clear_control_actions(control_dir: Path) -> None:
    control_dir.mkdir(parents=True, exist_ok=True)
    for name in ["STOP", "PAUSE", "RESUME", "SNAPSHOT", "NAVIGATION_HANDOFF", "PAUSED"]:
        path = control_dir / name
        if path.exists():
            path.unlink()


def save_map_snapshot_and_scene_graph(
    *,
    args: argparse.Namespace,
    voxel_map: Any,
    output_dir: Path,
    obs_id: int,
    reason: str,
) -> dict[str, Any]:
    snapshot_name = f"semantic_map_{reason}_{obs_id:04d}.pkl"
    snapshot_map_path = output_dir / snapshot_name
    voxel_map.write_to_pickle(str(snapshot_map_path))
    scene_graph_dir = resolve_scene_graph_dir(args, output_dir, suffix=f"{reason}_{obs_id:04d}")
    return build_scene_graph_snapshot_from_map(
        args=args,
        snapshot_map_path=snapshot_map_path,
        output_dir=output_dir,
        scene_graph_dir=scene_graph_dir,
        obs_id=obs_id,
        reason=reason,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "robots" / "g1_real.yaml"))
    parser.add_argument(
        "--runtime-camera-config",
        default="",
        help=(
            "Optional ground-gate-refined camera YAML. After relocalization the aligned pose "
            "continues publishing, but semantic fusion waits until this file exists and then "
            "uses its base_T_camera."
        ),
    )
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--allow-existing-run-dir",
        action="store_true",
        help="Allow appending to an output directory that already contains frames.jsonl. Use only for an intentional restart.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resume-map",
        default="",
        help="Load an existing semantic_map.pkl or a run directory before processing new keyframes.",
    )
    parser.add_argument(
        "--resume-review-context-dir",
        default="",
        help=(
            "Optional previous semantic run directory containing rgb_latest.png, "
            "live_map_latest.png and historical LiDAR context for the initial Rerun frame. "
            "No robot pose is inferred from these review-only images."
        ),
    )
    parser.add_argument(
        "--resume-scene-graph-dir",
        default="",
        help="Optional previous relation_result directory. Its object_registry.json seeds the new run.",
    )
    parser.add_argument(
        "--fixed-scene-graph-dir",
        default="",
        help=(
            "Reviewed scene_graph/scene_objects directory used as immutable coarse input. "
            "The live map may grow, but coarse object identities and relations are not rebuilt."
        ),
    )
    parser.add_argument(
        "--resume-pose-mode",
        choices=[
            "same_frame",
            "manual_current_xyt",
            "surveyed_marker_verify",
            "auto_relocalize",
        ],
        default="same_frame",
        help=(
            "same_frame assumes current odom is in the old map frame. "
            "manual_current_xyt aligns the first received odom pose to --resume-current-map-xyt. "
            "surveyed_marker_verify uses that surveyed pose as a seed and requires fresh RGB-D verification. "
            "auto_relocalize estimates map_from_odom from RGB-D point cloud registration before fusion."
        ),
    )
    parser.add_argument(
        "--resume-current-map-xyt",
        default="",
        help="Robot base pose in the loaded map frame as x,y,yaw_deg, used with --resume-pose-mode manual_current_xyt.",
    )
    parser.add_argument("--relocalization-min-frames", type=int, default=8)
    parser.add_argument("--relocalization-max-frames", type=int, default=18)
    parser.add_argument("--relocalization-collect-period-sec", type=float, default=0.6)
    parser.add_argument("--relocalization-voxel-size", type=float, default=0.12)
    parser.add_argument("--relocalization-min-fitness", type=float, default=0.12)
    parser.add_argument("--relocalization-max-rmse", type=float, default=0.35)
    parser.add_argument("--relocalization-max-map-points", type=int, default=250000)
    parser.add_argument("--relocalization-max-source-points", type=int, default=160000)
    parser.add_argument("--relocalization-min-inlier-points", type=int, default=300)
    parser.add_argument("--relocalization-min-inlier-xy-span-m", type=float, default=0.65)
    parser.add_argument("--relocalization-min-inlier-xy-sectors", type=int, default=3)
    parser.add_argument(
        "--relocalization-min-distinct-candidate-fitness-margin",
        type=float,
        default=0.04,
    )
    parser.add_argument(
        "--relocalization-min-distinct-candidate-score-margin",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--relocalization-planar-only",
        action="store_true",
        help=(
            "Constrain map_from_odom to gravity-aligned SE(2). Required for "
            "a ground robot sharing the reviewed-map and simulation floor."
        ),
    )
    parser.add_argument(
        "--relocalization-prior",
        default="",
        help=(
            "Optional same-FAST-LIO-session prior selected by independent "
            "LiDAR occupancy continuity checks. It is still verified against "
            "fresh RGB-D frames before commit."
        ),
    )
    parser.add_argument("--relocalization-lidar-map-pgm", default="")
    parser.add_argument("--relocalization-lidar-map-yaml", default="")
    parser.add_argument("--relocalization-reviewed-map-pgm", default="")
    parser.add_argument("--relocalization-reviewed-map-yaml", default="")
    parser.add_argument(
        "--relocalization-target-from-reviewed-alignment",
        default="",
        help=(
            "Optional reviewed/navigation alignment. When set, the RGB-D "
            "reviewed_map_T_odom candidate is converted to the frozen "
            "navigation-map frame before the LiDAR occupancy overlap gate."
        ),
    )
    parser.add_argument(
        "--relocalization-lidar-minimum-overlap", type=float, default=0.28
    )
    parser.add_argument(
        "--relocalization-lidar-overlap-threshold-m", type=float, default=0.20
    )
    parser.add_argument("--relocalization-verify-frames", type=int, default=5)
    parser.add_argument("--relocalization-verify-min-fitness", type=float, default=0.35)
    parser.add_argument("--relocalization-verify-max-rmse", type=float, default=0.08)
    parser.add_argument("--relocalization-verify-distance-threshold", type=float, default=0.12)
    parser.add_argument("--relocalization-min-structural-points", type=int, default=200)
    parser.add_argument("--relocalization-min-structural-ratio", type=float, default=0.015)
    parser.add_argument(
        "--relocalization-structure-height-m", type=float, default=0.20
    )
    parser.add_argument("--relocalization-verify-max-translation-drift", type=float, default=0.10)
    parser.add_argument("--relocalization-verify-max-yaw-drift-deg", type=float, default=3.0)
    parser.add_argument(
        "--relocalization-use-occupancy-search",
        action="store_true",
        help="Enable slower 2D occupancy template search before ICP. Use only when default auto relocalization fails.",
    )
    parser.add_argument(
        "--relocalization-fail-action",
        choices=["wait", "stop"],
        default="wait",
        help="wait keeps collecting frames without fusing; stop exits if auto relocalization fails after max frames.",
    )
    parser.add_argument("--rgb-topic", default="")
    parser.add_argument("--depth-topic", default="")
    parser.add_argument("--camera-info-topic", default="")
    parser.add_argument(
        "--odom-topic",
        default="",
        help=(
            "Comma-separated nav_msgs/Odometry topics. Defaults to config plus "
            "/low_fre/odom and /odom; first topic that publishes data is used."
        ),
    )
    parser.add_argument(
        "--aligned-odom-output-topic",
        default="",
        help=(
            "Publish the timestamped map-aligned nav_msgs/Odometry after resume/relocalization. "
            "Nothing is published before the alignment is committed."
        ),
    )
    parser.add_argument("--aligned-map-frame-id", default="map")
    parser.add_argument("--aligned-base-frame-id", default="base_footprint")
    parser.add_argument(
        "--allow-static-pose",
        action="store_true",
        help="Use identity pose when no odom arrives. Only for RGB-D pipeline smoke tests, not real mapping.",
    )
    parser.add_argument(
        "--qos-reliability",
        choices=["best_effort", "reliable"],
        default="best_effort",
        help="QoS reliability for RGB/depth/camera_info subscriptions.",
    )
    parser.add_argument(
        "--odom-qos-reliability",
        choices=["best_effort", "reliable"],
        default="best_effort",
        help="QoS reliability for odom subscription.",
    )
    parser.add_argument(
        "--udp-odom-port",
        type=int,
        default=0,
        help="Listen for UDP JSON odom on this port and use it as pose input. 0 disables.",
    )
    parser.add_argument(
        "--udp-odom-bind",
        default="0.0.0.0",
        help="Bind address for --udp-odom-port.",
    )
    parser.add_argument("--qos-depth", type=int, default=10)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until Ctrl+C.")
    parser.add_argument(
        "--stop-file",
        default="",
        help="Gracefully stop after the current keyframe when this file exists. Defaults to <output-dir>/STOP.",
    )
    parser.add_argument(
        "--control-dir",
        default=str(DEFAULT_CONTROL_DIR),
        help="Directory watched for STOP/PAUSE/RESUME/SNAPSHOT control files.",
    )
    parser.add_argument(
        "--stop-mode",
        choices=["fixed_manual", "auto"],
        default="fixed_manual",
        help="fixed_manual uses --max-frames plus Ctrl+C/q. auto also stops when map growth converges.",
    )
    parser.add_argument("--auto-stop-min-keyframes", type=int, default=80)
    parser.add_argument("--auto-stop-window", type=int, default=30)
    parser.add_argument("--auto-stop-max-frontier-cells", type=int, default=50)
    parser.add_argument("--auto-stop-max-explored-growth-ratio", type=float, default=0.02)
    parser.add_argument("--auto-stop-max-semantic-growth-ratio", type=float, default=0.03)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument(
        "--status-every-sec",
        type=float,
        default=5.0,
        help="Print ROS data counters while waiting/processing. 0 disables periodic status.",
    )
    parser.add_argument(
        "--max-sync-delta-sec",
        type=float,
        default=0.0,
        help="Override config camera.max_sync_delta_sec for RGB/depth sync. 0 uses config.",
    )
    parser.add_argument(
        "--max-odom-delta-sec",
        type=float,
        default=0.20,
        help="Maximum allowed timestamp gap between RGB and odom used for projection.",
    )
    parser.add_argument(
        "--max-camera-info-delta-sec",
        type=float,
        default=5.0,
        help="Maximum allowed timestamp gap between RGB and camera_info. Intrinsics are usually stable.",
    )
    parser.add_argument(
        "--sync-queue-size",
        type=int,
        default=180,
        help="Number of recent RGB/depth/camera_info messages kept for timestamp matching.",
    )
    parser.add_argument(
        "--data-stale-timeout",
        type=float,
        default=20.0,
        help="Stop gracefully if ROS message counters do not change for this many seconds after mapping starts. 0 disables.",
    )
    parser.add_argument(
        "--image-stale-timeout",
        type=float,
        default=20.0,
        help="Stop gracefully if no synchronized RGB-D keyframe can be processed for this many seconds after mapping starts. 0 disables.",
    )
    parser.add_argument("--show-opencv", action="store_true")
    parser.add_argument(
        "--show-open3d",
        action="store_true",
        help="Open an interactive Open3D semantic point cloud window like the DREAM demo.",
    )
    parser.add_argument("--open3d-every", type=int, default=1, help="Refresh Open3D every N processed keyframes.")
    parser.add_argument("--open3d-max-points", type=int, default=120000)
    parser.add_argument("--open3d-point-size", type=float, default=2.0)
    parser.add_argument("--open-rerun", action="store_true")
    parser.add_argument("--rerun-viewer", choices=["browser", "native"], default="browser")
    parser.add_argument("--rerun-grpc-port", type=int, default=0)
    parser.add_argument("--rerun-web-port", type=int, default=0)
    parser.add_argument("--rerun-every", type=int, default=1)
    parser.add_argument(
        "--lidar-nav-map",
        default="",
        help="LiDAR PGM shown beside the camera occupancy map in Rerun. Defaults to OUT/lidar_nav_map_latest.pgm.",
    )
    parser.add_argument(
        "--rerun-hide-nav-grid",
        action="store_true",
        help="Do not log explored/obstacle grid points to Rerun; useful for cleaner semantic-map inspection.",
    )
    parser.add_argument(
        "--rerun-hide-frontier-goal",
        action="store_true",
        help=(
            "Keep frontier recommendations active in the controller and text queue, "
            "but hide their goal marker/line in Rerun. P100 fixture-inspection "
            "targets remain visible."
        ),
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--save-all-obs", action="store_true")
    parser.add_argument("--no-compress-features", action="store_true")
    parser.add_argument("--use-owl-refine", action="store_true")
    parser.add_argument("--queries", default="chair,table,desk,computer,keyboard,plant,cabinet,door,box")
    parser.add_argument("--max-rerun-points", type=int, default=120000)
    parser.add_argument("--max-ply-points", type=int, default=250000)
    parser.add_argument("--rerun-point-radius", type=float, default=0.015)
    parser.add_argument("--map2d-target-size", type=int, default=760, help="Pixel size for the zoomed Rerun/OpenCV 2D debug map.")
    parser.add_argument("--map2d-padding-cells", type=int, default=24, help="Crop padding around active cells in the zoomed 2D debug map.")
    parser.add_argument("--disable-frontier-recommendation", action="store_true")
    parser.add_argument("--frontier-every", type=int, default=1, help="Recommend a frontier target every N processed keyframes.")
    parser.add_argument("--frontier-start-snap-radius-m", type=float, default=1.0)
    parser.add_argument("--frontier-dilate-iters", type=int, default=1)
    parser.add_argument("--frontier-unknown-only", action="store_true", default=True)
    parser.add_argument("--frontier-include-explored-edge", dest="frontier_unknown_only", action="store_false")
    parser.add_argument("--frontier-min-component-cells", type=int, default=8)
    parser.add_argument("--frontier-min-distance-m", type=float, default=0.6)
    parser.add_argument("--frontier-max-distance-m", type=float, default=8.0)
    parser.add_argument("--frontier-goal-standoff-m", type=float, default=0.45)
    parser.add_argument("--frontier-goal-max-standoff-m", type=float, default=1.20)
    parser.add_argument("--frontier-distance-weight", type=float, default=0.75)
    parser.add_argument("--frontier-history-weight", type=float, default=0.25)
    parser.add_argument(
        "--disable-nav-map-export",
        action="store_true",
        help="Disable clean navigation map export. The old frontier debug images are still written.",
    )
    parser.add_argument(
        "--nav-map-export-every",
        type=int,
        default=1,
        help="Export nav_map_latest.* every N processed keyframes.",
    )
    parser.add_argument(
        "--nav-map-scale",
        type=int,
        default=1,
        help="Display/export scale. Keep at 1 for a genuine metric occupancy grid; larger values only repeat pixels.",
    )
    parser.add_argument(
        "--nav-map-padding-cells",
        type=int,
        default=80,
        help="Padding around active explored/obstacle cells in exported navigation map.",
    )
    parser.add_argument(
        "--nav-map-inflate-obstacles-m",
        type=float,
        default=0.0,
        help="Optional obstacle inflation for exported navigation map only. 0 keeps raw obstacles.",
    )
    parser.add_argument(
        "--fqplanner-export-dir",
        default="",
        help="Continuously mirror latest odom to this FQPlanner export directory. Empty disables it.",
    )
    parser.add_argument(
        "--fqplanner-pose-hz",
        type=float,
        default=1.0,
        help="Pose update frequency for --fqplanner-export-dir.",
    )
    parser.add_argument(
        "--fqplanner-pose-stale-sec",
        type=float,
        default=2.0,
        help="Publish robot_xyt=null after odom stops changing for this many seconds.",
    )
    parser.add_argument(
        "--auto-navigation-handoff",
        action="store_true",
        help="Automatically export a versioned navigation handoff when an inspection goal changes.",
    )
    parser.add_argument(
        "--auto-navigation-handoff-include-frontier",
        action="store_true",
        help="Also auto-export frontier goals. Disabled by default to avoid high-frequency task revisions.",
    )
    parser.add_argument(
        "--auto-navigation-handoff-retry-sec",
        type=float,
        default=5.0,
        help="Minimum retry interval after an automatic handoff export failure.",
    )
    parser.add_argument("--build-scene-graph-on-exit", action="store_true")
    parser.add_argument(
        "--auto-scene-graph-every",
        type=int,
        default=0,
        help="Automatically build a scene graph snapshot every N processed keyframes. 0 disables.",
    )
    parser.add_argument(
        "--inspection-support-classes",
        default=DEFAULT_INSPECTION_SUPPORT_CLASSES,
        help="Comma-separated large support/container classes used for inspection viewpoint queue.",
    )
    parser.add_argument(
        "--inspection-object-order",
        default="",
        help=(
            "Optional comma-separated reviewed object IDs. Targets and every "
            "multi-view subgoal remain grouped in this order before distance ordering."
        ),
    )
    parser.add_argument("--inspection-standoff-m", type=float, default=0.85)
    parser.add_argument("--inspection-standoff-tolerance-m", type=float, default=0.35)
    parser.add_argument(
        "--inspection-min-standoff-m",
        type=float,
        default=0.65,
        help="Minimum distance from the fixture bounding box to a photo viewpoint.",
    )
    parser.add_argument(
        "--inspection-max-standoff-m",
        type=float,
        default=2.00,
        help="Maximum distance searched when a large fixture needs a wider camera view.",
    )
    parser.add_argument(
        "--inspection-required-surface-coverage",
        type=float,
        default=0.85,
        help="Minimum predicted table-top/full-bbox image coverage for an inspection viewpoint.",
    )
    parser.add_argument(
        "--inspection-multiview-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Plan a greedy set of partial camera views when one image cannot "
            "cover a large fixture."
        ),
    )
    parser.add_argument("--inspection-multiview-max-views", type=int, default=6)
    parser.add_argument("--inspection-multiview-angle-samples", type=int, default=48)
    parser.add_argument("--inspection-multiview-surface-grid-size", type=int, default=21)
    parser.add_argument("--inspection-multiview-min-view-coverage", type=float, default=0.08)
    parser.add_argument(
        "--inspection-table-footprint-shape",
        choices=("circle", "rectangle"),
        default="circle",
        help="Footprint family inferred from the live table scene node; no metric size is entered.",
    )
    parser.add_argument(
        "--inspection-image-margin-ratio",
        type=float,
        default=0.08,
        help="Keep the target this fraction away from every image edge during viewpoint planning.",
    )
    parser.add_argument(
        "--inspection-disable-camera-coverage",
        action="store_true",
        help="Use only reachability and standoff; intended for calibration troubleshooting.",
    )
    parser.add_argument(
        "--inspection-require-navigation-map",
        action="store_true",
        help="Keep fixtures blocked instead of emitting an unchecked photo point when free space is unavailable.",
    )
    parser.add_argument(
        "--inspection-require-camera-model",
        action="store_true",
        help="Keep fixtures blocked until calibrated extrinsics and current intrinsics are available.",
    )
    parser.add_argument(
        "--inspection-goal-clearance-m",
        type=float,
        default=0.20,
        help="Required free-space clearance around an inspection goal before it is considered navigable.",
    )
    parser.add_argument("--inspection-arrival-distance-m", type=float, default=0.35)
    parser.add_argument("--inspection-arrival-yaw-deg", type=float, default=15.0)
    parser.add_argument(
        "--inspection-blocked-retry-every",
        type=int,
        default=5,
        help="Retry blocked support-object viewpoints against the latest navigation map every N processed keyframes.",
    )
    parser.add_argument("--inspection-visited-ids", default="", help="Comma-separated support object ids already inspected.")
    parser.add_argument("--inspection-include-stale", action="store_true")
    parser.add_argument("--scene-graph-output-dir", default="")
    parser.add_argument("--scene-graph-classes", default=str(ROOT / "configs" / "scene_graph" / "household_classes.txt"))
    parser.add_argument("--disable-persistent-registry", action="store_true")
    parser.add_argument("--persistent-registry-path", default="")
    parser.add_argument(
        "--persistent-static-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--persistent-movable-classes", default="towel,cup,chair,box")
    parser.add_argument("--persistent-match-center-distance", type=float, default=0.75)
    parser.add_argument("--persistent-match-min-iou", type=float, default=0.15)
    parser.add_argument("--persistent-static-remove-after-misses", type=int, default=999)
    parser.add_argument("--persistent-movable-remove-after-misses", type=int, default=3)
    parser.add_argument("--scene-graph-use-owl-verify", action="store_true")
    parser.add_argument("--scene-graph-no-render-png", action="store_true")
    parser.add_argument("--scene-graph-align-floor", action="store_true")
    parser.add_argument("--scene-graph-competitive-class-assignment", action="store_true")
    parser.add_argument("--scene-graph-min-similarity", type=float, default=0.09)
    parser.add_argument("--scene-graph-class-min-similarity", default="")
    parser.add_argument(
        "--scene-graph-class-prompt-aliases",
        default="",
        help=(
            "Semicolon-separated canonical coarse-class prompt ensembles "
            "forwarded to scene-graph extraction."
        ),
    )
    parser.add_argument("--scene-graph-min-score-margin", type=float, default=0.01)
    parser.add_argument("--scene-graph-dbscan-eps", type=float, default=0.22)
    parser.add_argument("--scene-graph-dbscan-min-samples", type=int, default=10)
    parser.add_argument("--scene-graph-min-points-per-object", type=int, default=25)
    parser.add_argument("--scene-graph-max-total-objects", type=int, default=0)
    parser.add_argument("--scripted-demo-table", action="store_true")
    parser.add_argument("--scripted-demo-table-publish-keyframe", type=int, default=40)
    parser.add_argument("--scripted-demo-table-center", default="-1.242888,1.644145,0.013357")
    parser.add_argument("--scripted-demo-table-bbox-min", default="-2.100378,0.622473,-0.246910")
    parser.add_argument("--scripted-demo-table-bbox-max", default="-0.674612,2.749817,0.682014")
    parser.add_argument("--scene-graph-class-dbscan-eps", default="")
    parser.add_argument("--scene-graph-class-dbscan-min-samples", default="")
    parser.add_argument("--scene-graph-class-min-points-per-object", default="")
    parser.add_argument("--scene-graph-class-min-height-m", default="")
    parser.add_argument("--scene-graph-class-min-horizontal-span-m", default="")
    parser.add_argument(
        "--scene-graph-class-min-horizontal-minor-span-m", default=""
    )
    parser.add_argument("--scene-graph-large-object-merge-center-distance", type=float, default=0.0)
    parser.add_argument("--scene-graph-pose-ghost-suppression", action="store_true")
    parser.add_argument("--scene-graph-pose-ghost-center-distance", type=float, default=1.5)
    parser.add_argument("--scene-graph-pose-ghost-minor-axis-distance", type=float, default=1.25)
    parser.add_argument("--scene-graph-pose-ghost-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--scene-graph-pose-ghost-classes", default="fridge,refrigerator")
    parser.add_argument("--scene-graph-use-object-association", action="store_true")
    parser.add_argument("--scene-graph-association-spatial-weight", type=float, default=1.0)
    parser.add_argument("--scene-graph-association-visual-weight", type=float, default=0.35)
    parser.add_argument("--scene-graph-association-text-weight", type=float, default=0.15)
    parser.add_argument("--scene-graph-association-min-overall-similarity", type=float, default=0.35)
    parser.add_argument("--scene-graph-association-min-visual-similarity", type=float, default=0.55)
    parser.add_argument("--scene-graph-association-max-center-distance", type=float, default=0.75)
    parser.add_argument("--scene-graph-association-min-iou", type=float, default=0.05)
    parser.add_argument("--scene-graph-association-large-object-long-range", action="store_true")
    parser.add_argument(
        "--scene-graph-association-large-object-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--scene-graph-association-large-object-max-center-distance", type=float, default=4.5)
    parser.add_argument("--scene-graph-association-large-object-min-visual-similarity", type=float, default=0.82)
    parser.add_argument("--scene-graph-association-large-object-min-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--scene-graph-association-large-object-min-extent-similarity", type=float, default=0.45)
    parser.add_argument("--scene-graph-use-mllm-verify", action="store_true")
    parser.add_argument("--scene-graph-mllm-provider", default="deepseek", choices=["deepseek", "qwen", "openai"])
    parser.add_argument("--scene-graph-mllm-model", default="deepseek-v4-pro")
    parser.add_argument("--scene-graph-mllm-base-url", default="")
    parser.add_argument("--scene-graph-mllm-input-scope", default="all_extracted", choices=["owl_kept", "all_extracted"])
    parser.add_argument("--scene-graph-mllm-max-objects", type=int, default=0)
    parser.add_argument("--scene-graph-mllm-max-frames-per-object", type=int, default=2)
    parser.add_argument("--scene-graph-mllm-min-positive-votes", type=int, default=1)
    parser.add_argument("--scene-graph-mllm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--scene-graph-mllm-timeout-sec", type=int, default=90)
    parser.add_argument(
        "--scene-graph-mllm-keep-unverified",
        action="store_true",
        default=True,
        help="Keep inconclusive mLLM objects. This is the default for real-robot runs.",
    )
    parser.add_argument(
        "--scene-graph-mllm-drop-unverified",
        dest="scene_graph_mllm_keep_unverified",
        action="store_false",
        help="Drop inconclusive mLLM objects. Use only after the endpoint is confirmed stable.",
    )
    return parser.parse_args()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass
    args = parse_args()
    config = load_config(Path(args.config).expanduser().resolve())
    odom_topics = split_topic_list(args.odom_topic)
    if not odom_topics:
        odom_topics = split_topic_list(cfg_get(config, "topics.odom", "/localization/odom"))
        for fallback_topic in ["/low_fre/odom", "/odom"]:
            if fallback_topic not in odom_topics:
                odom_topics.append(fallback_topic)
    topics = {
        "rgb": args.rgb_topic or cfg_get(config, "topics.rgb", "/camera/camera/color/image_raw"),
        "depth": args.depth_topic or cfg_get(config, "topics.depth", "/camera/camera/aligned_depth_to_color/image_raw"),
        "camera_info": args.camera_info_topic or cfg_get(config, "topics.camera_info", "/camera/camera/color/camera_info"),
        "odom": odom_topics,
    }
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else ROOT / "debug" / "g1_live_mapping" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    lidar_rerun_map_path = (
        Path(args.lidar_nav_map).expanduser().resolve()
        if args.lidar_nav_map
        else output_dir / "lidar_nav_map_latest.pgm"
    )
    frames_path = output_dir / "frames.jsonl"
    if frames_path.exists() and frames_path.stat().st_size > 0 and not args.allow_existing_run_dir:
        raise SystemExit(
            f"Output directory already contains mapping frames: {frames_path}. "
            "Create a new RUN_ID/OUT for a new experiment. For an intentional same-directory restart, "
            "pass --allow-existing-run-dir explicitly."
        )
    if args.build_scene_graph_on_exit:
        scene_graph_classes = Path(args.scene_graph_classes).expanduser().resolve()
        if not scene_graph_classes.is_file():
            raise SystemExit(
                f"Scene-graph class file is missing or not a regular file: {scene_graph_classes}. "
                "Check CLASS_FILE and source /tmp/g1_dream_last_run.env again."
            )
    stop_file = Path(args.stop_file).expanduser().resolve() if args.stop_file else output_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()
    control_dir = Path(args.control_dir).expanduser().resolve()
    clear_control_actions(control_dir)
    global_stop_file = control_dir / "STOP"
    pause_file = control_dir / "PAUSE"
    resume_file = control_dir / "RESUME"
    snapshot_file = control_dir / "SNAPSHOT"
    navigation_handoff_file = control_dir / "NAVIGATION_HANDOFF"
    paused_file = control_dir / "PAUSED"
    scene_graph_base_dir = resolve_scene_graph_dir(args, output_dir)
    fixed_scene_graph = stage_fixed_scene_graph(
        args.fixed_scene_graph_dir, scene_graph_base_dir
    )
    reviewed_task_seed = (
        seed_reviewed_inspection_task_queue(
            args=args,
            scene_graph_dir=scene_graph_base_dir,
            output_dir=output_dir,
            obs_id=0,
        )
        if fixed_scene_graph is not None
        else {}
    )
    seeded_registry_path = seed_persistent_registry_from_resume(args, scene_graph_base_dir)
    if seeded_registry_path:
        args.persistent_registry_path = seeded_registry_path
    write_control_state(
        control_dir=control_dir,
        output_dir=output_dir,
        scene_graph_dir=scene_graph_base_dir,
        stop_file=stop_file,
        processed_keyframes=0,
        state="starting",
    )
    (output_dir / "used_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

    ros_modules = load_ros_modules()
    rclpy = ros_modules["rclpy"]
    rclpy.init(args=None)
    node = ros_modules["Node"]("dream_g1_live_mapper")

    depth_unit = float(cfg_get(config, "camera.depth_unit", 0.001))
    image_qos = make_qos(ros_modules, args.qos_reliability, args.qos_depth)
    odom_qos = make_qos(ros_modules, args.odom_qos_reliability, args.qos_depth)
    buffer = G1TopicBuffer(
        node,
        topics,
        ros_modules,
        depth_unit=depth_unit,
        image_qos=image_qos,
        odom_qos=odom_qos,
        queue_size=int(args.sync_queue_size),
    )
    aligned_odom_publisher = None
    aligned_pose_samples = 0
    last_aligned_odom_stamp: float | None = None
    aligned_pose_status_path = output_dir / "aligned_pose_status.json"
    if args.aligned_odom_output_topic:
        aligned_odom_publisher = node.create_publisher(
            ros_modules["Odometry"], args.aligned_odom_output_topic, odom_qos
        )
        print(
            "[g1-map] aligned map_T_base output armed; no pose is published "
            f"before relocalization commit: {args.aligned_odom_output_topic}"
        )
    udp_odom_stop: threading.Event | None = None
    udp_odom_thread: threading.Thread | None = None
    if int(args.udp_odom_port) > 0:
        udp_odom_stop, udp_odom_thread = start_udp_odom_listener(
            buffer,
            bind=str(args.udp_odom_bind),
            port=int(args.udp_odom_port),
        )
    fqplanner_pose_stop: threading.Event | None = None
    fqplanner_pose_thread: threading.Thread | None = None
    if str(args.fqplanner_export_dir).strip():
        fqplanner_export_dir = Path(args.fqplanner_export_dir).expanduser().resolve()
        fqplanner_pose_stop, fqplanner_pose_thread = start_pose_exporter(
            lambda: buffer.snapshot().get("odom"),
            fqplanner_export_dir,
            map_session_id=output_dir.name,
            frequency_hz=float(args.fqplanner_pose_hz),
            stale_after_sec=float(args.fqplanner_pose_stale_sec),
        )
        print(f"[g1-map] FQPlanner live pose export: {fqplanner_export_dir}", flush=True)
    t_base_camera = matrix_from_config(config)
    runtime_camera_config_path = (
        Path(args.runtime_camera_config).expanduser().resolve()
        if args.runtime_camera_config
        else None
    )
    runtime_camera_config_loaded = runtime_camera_config_path is None
    runtime_camera_wait_announced = False
    max_sync_delta = (
        float(args.max_sync_delta_sec)
        if float(args.max_sync_delta_sec) > 0
        else float(cfg_get(config, "camera.max_sync_delta_sec", 0.25))
    )
    target_height = int(args.height or cfg_get(config, "camera.target_height", 360))
    target_width = int(args.width or cfg_get(config, "camera.target_width", 640))
    args._inspection_t_base_camera = t_base_camera.astype(float).tolist()
    args._inspection_image_width = target_width
    args._inspection_image_height = target_height
    args._inspection_min_depth_m = float(cfg_get(config, "mapping.min_depth", 0.25))
    args._inspection_max_depth_m = float(cfg_get(config, "mapping.max_depth", 3.5))
    min_period = float(cfg_get(config, "keyframes.min_frame_period_sec", 0.8))
    min_translation = float(cfg_get(config, "keyframes.keyframe_min_translation_m", 0.06))
    min_yaw = math.radians(float(cfg_get(config, "keyframes.keyframe_min_yaw_deg", 8.0)))
    force_every = float(cfg_get(config, "keyframes.force_every_sec", 4.0))

    show_opencv = prepare_opencv_window(bool(args.show_opencv))
    if show_opencv:
        try:
            cv2.setWindowTitle(OPENCV_WINDOW_NAME, "DREAM G1 live mapping")
        except Exception:
            pass
    visualizer = setup_rerun(args.open_rerun, args.rerun_viewer, args.rerun_grpc_port, args.rerun_web_port)
    open3d_visualizer: Open3DLivePointCloud | None = None
    if args.show_open3d:
        try:
            open3d_visualizer = Open3DLivePointCloud(
                max_points=int(args.open3d_max_points),
                point_size=float(args.open3d_point_size),
            )
            print("[g1-map] Open3D live point cloud window active.")
        except Exception as exc:
            print("[g1-map] warning: Open3D live window failed:", repr(exc))
            open3d_visualizer = None

    voxel_map = make_voxel_map(
        output_dir=output_dir,
        device=args.device,
        voxel_resolution=float(cfg_get(config, "mapping.voxel_resolution", 0.05)),
        grid_resolution=float(cfg_get(config, "mapping.grid_resolution", 0.10)),
        max_depth=float(cfg_get(config, "mapping.max_depth", 3.5)),
        min_depth=float(cfg_get(config, "mapping.min_depth", 0.25)),
        obs_min_height=float(cfg_get(config, "mapping.obs_min_height", 0.18)),
        obs_max_height=float(cfg_get(config, "mapping.obs_max_height", 1.80)),
        ground_max_height=float(cfg_get(config, "mapping.ground_max_height", 0.12)),
        obs_min_density=int(cfg_get(config, "mapping.obs_min_density", 3)),
        pad_obstacles=float(cfg_get(config, "mapping.pad_obstacles", 0.20)),
        use_owl_refine=bool(args.use_owl_refine),
        compression_features=not args.no_compress_features,
    )
    resume_map_path: Path | None = None
    resume_next_obs_id = 0
    resume_loaded_points = 0
    resume_pose_transform = np.eye(4, dtype=np.float32)
    resume_alignment_ready = args.resume_pose_mode == "same_frame"
    resume_target_map_pose: np.ndarray | None = None
    relocalization_target_points: np.ndarray | None = None
    relocalization_target_colors: np.ndarray | None = None
    relocalization_frames: list[dict[str, Any]] = []
    relocalization_attempts = 0
    relocalization_last_collect_wall = 0.0
    relocalization_result_payload: dict[str, Any] | None = None
    relocalization_state = "disabled"
    relocalization_candidate_transform: np.ndarray | None = None
    relocalization_candidate_source = ""
    relocalization_candidate_lidar_crosscheck: dict[str, Any] = {}
    relocalization_verify_successes = 0
    relocalization_verify_attempts = 0
    relocalization_verify_history: list[dict[str, Any]] = []
    if args.resume_map:
        resume_map_path = resolve_resume_map_path(args.resume_map)
        voxel_map.read_from_pickle(resume_map_path)
        resume_next_obs_id = next_obs_id_from_voxel_map(voxel_map)
        points0, _, _, colors0 = voxel_map.semantic_memory.get_pointcloud()
        resume_loaded_points = 0 if points0 is None else int(points0.shape[0])
        print(
            "[g1-map] resumed semantic map:",
            json.dumps(
                {
                    "resume_map": str(resume_map_path),
                    "loaded_points": resume_loaded_points,
                    "next_obs_id": resume_next_obs_id,
                    "pose_mode": args.resume_pose_mode,
                },
                ensure_ascii=False,
            ),
        )
        voxel_map.write_to_pickle(str(output_dir / "semantic_map_live.pkl"))
        if args.resume_pose_mode in {
            "manual_current_xyt",
            "surveyed_marker_verify",
        }:
            if not args.resume_current_map_xyt:
                raise ValueError(
                    "--resume-current-map-xyt is required with --resume-pose-mode "
                    + args.resume_pose_mode
                )
            resume_target_map_pose = xyt_to_pose_matrix(parse_xyt_degrees(args.resume_current_map_xyt))
            resume_alignment_ready = False
            relocalization_state = (
                "surveyed_marker_waiting_first_odom"
                if args.resume_pose_mode == "surveyed_marker_verify"
                else "manual_waiting_first_odom"
            )
        if args.resume_pose_mode in {
            "auto_relocalize",
            "surveyed_marker_verify",
        }:
            resume_alignment_ready = False
            if args.resume_pose_mode == "auto_relocalize":
                relocalization_state = "collecting"
            relocalization_target_points, relocalization_target_colors = load_semantic_map_cloud(
                resume_map_path,
                max_points=int(args.relocalization_max_map_points),
            )
            print(
                "[g1-map] auto relocalization armed:",
                json.dumps(
                    {
                        "target_points": int(relocalization_target_points.shape[0]),
                        "min_frames": int(args.relocalization_min_frames),
                        "max_frames": int(args.relocalization_max_frames),
                        "voxel_size": float(args.relocalization_voxel_size),
                        "verify_frames": int(args.relocalization_verify_frames),
                        "seed_mode": args.resume_pose_mode,
                    },
                    ensure_ascii=False,
                ),
            )
            prior_path = (
                Path(args.relocalization_prior).expanduser().resolve()
                if str(args.relocalization_prior).strip()
                else None
            )
            if prior_path is not None and prior_path.is_file():
                try:
                    prior_payload = json.loads(
                        prior_path.read_text(encoding="utf-8")
                    )
                    prior_value = prior_payload.get("map_from_odom")
                    if prior_payload.get("ok") is not True or prior_value is None:
                        raise ValueError("prior was not independently validated")
                    prior_transform = np.asarray(
                        prior_value, dtype=np.float64
                    ).reshape(4, 4)
                    if args.relocalization_planar_only:
                        prior_transform = project_transform_to_planar(
                            prior_transform
                        )
                    relocalization_candidate_transform = prior_transform.astype(
                        np.float32
                    )
                    prior_state = str(prior_payload.get("state") or "")
                    relocalization_candidate_source = (
                        "stationary_session_reset_lidar_chain_prior"
                        if prior_state
                        == "validated_stationary_session_reset_bridge_prior"
                        else "same_fast_lio_session_lidar_validated_prior"
                    )
                    relocalization_candidate_lidar_crosscheck = {
                        "required": True,
                        "ok": True,
                        "reason": prior_state or "validated_lidar_prior",
                        **(
                            prior_payload.get("reviewed_map_overlap")
                            if isinstance(
                                prior_payload.get("reviewed_map_overlap"), dict
                            )
                            else {}
                        ),
                    }
                    relocalization_state = "verifying"
                    relocalization_result_payload = {
                        "state": "verifying",
                        "candidate_transform": (
                            relocalization_candidate_transform.astype(float).tolist()
                        ),
                        "candidate_source": relocalization_candidate_source,
                        "lidar_occupancy_crosscheck": (
                            relocalization_candidate_lidar_crosscheck
                        ),
                        "prior": prior_payload,
                        "verify_successes": 0,
                        "verify_attempts": 0,
                        "verify_history": [],
                    }
                    (output_dir / "relocalization_result.json").write_text(
                        json.dumps(
                            relocalization_result_payload,
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        "[g1-map] LiDAR-chain-validated planar prior "
                        "loaded; verifying against fresh RGB-D before commit."
                    )
                except Exception as exc:
                    print(
                        "[g1-map] warning: relocalization prior rejected: ",
                        repr(exc),
                        file=sys.stderr,
                    )
        else:
            relocalization_state = "committed" if args.resume_pose_mode == "same_frame" else "disabled"
        if args.open_rerun:
            try:
                initial_obstacles, initial_explored = voxel_map.get_2d_map()
                initial_map_vis = make_map_vis(initial_obstacles, initial_explored, voxel_map, np.eye(4, dtype=np.float32))
                initial_rgb = np.zeros((max(1, int(target_height)), max(1, int(target_width)), 3), dtype=np.uint8)
                initial_lidar_path = lidar_rerun_map_path
                if args.resume_review_context_dir:
                    review_context = Path(args.resume_review_context_dir).expanduser().resolve()
                    reviewed_rgb = cv2.imread(str(review_context / "rgb_latest.png"), cv2.IMREAD_COLOR)
                    if reviewed_rgb is not None:
                        initial_rgb = cv2.cvtColor(reviewed_rgb, cv2.COLOR_BGR2RGB)
                    reviewed_map = cv2.imread(str(review_context / "live_map_latest.png"), cv2.IMREAD_COLOR)
                    if reviewed_map is not None:
                        initial_map_vis = reviewed_map
                    reviewed_lidar = review_context / "lidar_nav_map_latest.pgm"
                    # The live FAST-LIO export is the authoritative session map.
                    # Showing the frozen reviewed PGM as frame zero made a growing
                    # map look static whenever the Rerun time cursor stayed at the
                    # beginning of the recording.  Keep the reviewed image only as
                    # an offline fallback when no live export exists yet.
                    if (
                        not initial_lidar_path.is_file()
                        and reviewed_lidar.is_file()
                    ):
                        initial_lidar_path = reviewed_lidar
                log_rerun(
                    visualizer,
                    voxel_map,
                    initial_rgb,
                    initial_map_vis,
                    np.eye(4, dtype=np.float32),
                    max(0, resume_next_obs_id - 1),
                    args.max_rerun_points,
                    args.rerun_point_radius,
                    None,
                    [],
                    args.rerun_hide_nav_grid,
                    initial_lidar_path,
                    inspection_goal_queue=reviewed_task_seed,
                    output_dir=output_dir,
                    scene_graph_dir=scene_graph_base_dir,
                    robot_pose_known=False,
                )
            except Exception as exc:
                print("[g1-map] warning: failed to log resumed map to Rerun:", repr(exc))

    print("[g1-map] waiting for ROS2 data...")
    print("[g1-map] topics:", json.dumps(topics, ensure_ascii=False))
    print(f"[g1-map] graceful stop file: {stop_file}")
    print(f"[g1-map] control dir: {control_dir}")
    print("[g1-map] control commands: python /home/fq/BJHYZJ_FQ/DREAM/tools/g1_live_mapping_control.py pause|resume|snapshot|navigation-handoff|stop|status")
    startup = time.time()
    obs_id = int(resume_next_obs_id)
    new_keyframes = 0
    last_wall: float | None = None
    last_pose: np.ndarray | None = None
    frame_logs: list[dict[str, Any]] = []
    metrics_history: list[dict[str, Any]] = []
    latest_frontier_recommendation: dict[str, Any] | None = None
    latest_nav_map_artifacts: dict[str, Any] = {}
    latest_inspection_goal_queue = (
        restore_inspection_goal_queue(
            args=args,
            output_dir=output_dir,
            obs_id=max(0, obs_id - 1),
        )
        if args.allow_existing_run_dir
        else reviewed_task_seed
    )
    latest_active_navigation_goal: dict[str, Any] = {}
    trajectory_points: list[list[float]] = []
    stopped_reason = "not_started"
    auto_scene_graph_state: dict[str, Any] = {"running": False, "last_started_obs_id": None, "last_result": None}
    auto_scene_graph_lock = threading.Lock()
    auto_scene_graph_threads: list[threading.Thread] = []
    auto_navigation_handoff_lock = threading.Lock()
    auto_navigation_handoff_state: dict[str, Any] = {
        "last_signature": None,
        "last_attempt_wall": 0.0,
        "last_result": None,
    }
    stop_requested = {"value": False, "count": 0, "phase": "running"}
    previous_sigint_handler = signal.getsignal(signal.SIGINT)
    previous_sigterm_handler = signal.getsignal(signal.SIGTERM)

    def request_graceful_stop(signum: int, frame: Any) -> None:
        stop_requested["count"] += 1
        if stop_requested.get("phase") != "running":
            print(
                "[g1-map] stop requested while finalizing; ignoring extra signal so map and scene graph can be saved."
            )
            return
        stop_requested["value"] = True
        if signum == signal.SIGTERM:
            print("[g1-map] SIGTERM received; saving map and running exit hooks.")
        else:
            print("[g1-map] Ctrl+C received; saving map and running exit hooks.")
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, request_graceful_stop)
    signal.signal(signal.SIGTERM, request_graceful_stop)

    def publish_aligned_pose(odom_stamp: float, base_pose: np.ndarray) -> None:
        nonlocal aligned_pose_samples, last_aligned_odom_stamp
        if aligned_odom_publisher is None:
            return
        if last_aligned_odom_stamp is not None and odom_stamp <= last_aligned_odom_stamp + 1e-9:
            return
        message = ros_modules["Odometry"]()
        seconds = int(math.floor(float(odom_stamp)))
        nanoseconds = int(round((float(odom_stamp) - seconds) * 1e9))
        if nanoseconds >= 1_000_000_000:
            seconds += 1
            nanoseconds -= 1_000_000_000
        message.header.stamp.sec = seconds
        message.header.stamp.nanosec = max(0, nanoseconds)
        message.header.frame_id = args.aligned_map_frame_id
        message.child_frame_id = args.aligned_base_frame_id
        position = message.pose.pose.position
        position.x = float(base_pose[0, 3])
        position.y = float(base_pose[1, 3])
        position.z = float(base_pose[2, 3])
        x, y, z, w = matrix_to_quat_xyzw(base_pose[:3, :3])
        orientation = message.pose.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = x, y, z, w
        aligned_odom_publisher.publish(message)
        last_aligned_odom_stamp = float(odom_stamp)
        aligned_pose_samples += 1
        status = {
            "schema_version": "dream/g1-aligned-map-pose/v1",
            "ready": True,
            "topic": args.aligned_odom_output_topic,
            "map_frame_id": args.aligned_map_frame_id,
            "base_frame_id": args.aligned_base_frame_id,
            "samples": aligned_pose_samples,
            "latest_stamp": float(odom_stamp),
            "latest_map_T_base": base_pose.astype(float).tolist(),
            "map_from_odom": resume_pose_transform.astype(float).tolist(),
            "relocalization_state": relocalization_state,
        }
        temporary = aligned_pose_status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, aligned_pose_status_path)

    def maybe_export_automatic_navigation_handoff(navigation_goal: dict[str, Any]) -> dict[str, Any] | None:
        if not args.auto_navigation_handoff or not navigation_goal.get("ok"):
            return None
        mode = str(navigation_goal.get("mode") or "")
        if mode != "inspect_support_object" and not args.auto_navigation_handoff_include_frontier:
            return None
        goal_xyt = navigation_goal.get("goal_xyt")
        if not (isinstance(goal_xyt, list) and len(goal_xyt) >= 3):
            return None
        target = navigation_goal.get("target_object") if isinstance(navigation_goal.get("target_object"), dict) else {}
        signature = (
            mode,
            str(target.get("object_id") or ""),
            round(float(goal_xyt[0]), 3),
            round(float(goal_xyt[1]), 3),
            round(float(goal_xyt[2]), 3),
        )
        now = time.time()
        with auto_navigation_handoff_lock:
            previous_result = auto_navigation_handoff_state.get("last_result")
            if signature == auto_navigation_handoff_state.get("last_signature"):
                if isinstance(previous_result, dict) and previous_result.get("ok"):
                    return previous_result
                elapsed = now - float(auto_navigation_handoff_state.get("last_attempt_wall") or 0.0)
                if elapsed < max(0.2, float(args.auto_navigation_handoff_retry_sec)):
                    return previous_result if isinstance(previous_result, dict) else None
            auto_navigation_handoff_state["last_signature"] = signature
            auto_navigation_handoff_state["last_attempt_wall"] = now
            try:
                handoff = generate_versioned_navigation_handoff(
                    output_dir,
                    config=NavigationHandoffConfig(
                        goal_policy="active_goal",
                        position_tolerance_m=float(args.inspection_arrival_distance_m),
                        yaw_tolerance_deg=float(args.inspection_arrival_yaw_deg),
                    ),
                    map_metadata=(latest_nav_map_artifacts if latest_nav_map_artifacts.get("ok", False) else None),
                    navigation_goal=navigation_goal,
                )
                result = {"ok": True, **handoff.to_dict(), "signature": list(signature)}
                print(
                    f"[g1-map] automatic navigation handoff revision {handoff.revision} ready: {handoff.output_dir}",
                    flush=True,
                )
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": repr(exc),
                    "timestamp": now,
                    "signature": list(signature),
                }
                print("[g1-map] warning: automatic navigation handoff failed:", repr(exc), file=sys.stderr)
            auto_navigation_handoff_state["last_result"] = result
            (control_dir / "last_navigation_handoff.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return result

    def start_auto_scene_graph(snapshot_map_path: Path, scene_graph_dir: Path, trigger_obs_id: int) -> bool:
        nonlocal latest_active_navigation_goal, latest_inspection_goal_queue
        with auto_scene_graph_lock:
            if auto_scene_graph_state.get("running"):
                skipped = {
                    "ok": False,
                    "skipped": True,
                    "reason": "previous_auto_scene_graph_still_running",
                    "obs_id": int(trigger_obs_id),
                    "running_obs_id": auto_scene_graph_state.get("last_started_obs_id"),
                    "time": time.time(),
                }
                (output_dir / "auto_scene_graph_latest.json").write_text(
                    json.dumps(skipped, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print("[g1-map] auto scene graph skipped; previous build still running.")
                return False
            auto_scene_graph_state["running"] = True
            auto_scene_graph_state["last_started_obs_id"] = int(trigger_obs_id)

        def worker() -> None:
            nonlocal latest_active_navigation_goal, latest_inspection_goal_queue
            result: dict[str, Any]
            try:
                result = build_scene_graph_snapshot_from_map(
                    args=args,
                    snapshot_map_path=snapshot_map_path,
                    output_dir=output_dir,
                    scene_graph_dir=scene_graph_dir,
                    obs_id=trigger_obs_id,
                    reason="auto",
                )
                latest_inspection_goal_queue = keep_existing_inspection_queue_on_build_failure(
                    result,
                    latest_inspection_goal_queue,
                )
                latest_active_navigation_goal = choose_active_navigation_goal(
                    output_dir=output_dir,
                    obs_id=trigger_obs_id,
                    frontier_recommendation=latest_frontier_recommendation,
                    inspection_goal_queue=latest_inspection_goal_queue,
                    reason="auto_scene_graph_completed",
                )
                maybe_export_automatic_navigation_handoff(latest_active_navigation_goal)
            except Exception as exc:
                result = {
                    "ok": False,
                    "reason": "auto",
                    "obs_id": int(trigger_obs_id),
                    "semantic_map_path": str(snapshot_map_path),
                    "scene_graph_output_dir": str(scene_graph_dir),
                    "error": repr(exc),
                }
                print("[g1-map] auto scene graph failed:", repr(exc), file=sys.stderr)
            (output_dir / "auto_scene_graph_latest.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with (output_dir / "auto_scene_graph_history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            with auto_scene_graph_lock:
                auto_scene_graph_state["running"] = False
                auto_scene_graph_state["last_result"] = result

        thread = threading.Thread(target=worker, name=f"auto_scene_graph_{trigger_obs_id:04d}", daemon=True)
        thread.start()
        auto_scene_graph_threads.append(thread)
        print(f"[g1-map] auto scene graph started for keyframe {trigger_obs_id}: {scene_graph_dir}")
        return True
    try:
        static_pose_armed = False
        last_counter_snapshot: dict[str, int] | None = None
        last_counter_change_wall = time.time()
        last_status_wall = 0.0
        last_control_state_wall = 0.0
        skipped_sync_count = 0
        duplicate_sync_skip_count = 0
        last_processed_sync_key: tuple[float, float] | None = None
        last_world_model_signature: tuple[tuple[str, int, int], ...] = ()
        while rclpy.ok():
            if time.time() - last_control_state_wall >= 2.0:
                write_control_state(
                    control_dir=control_dir,
                    output_dir=output_dir,
                    scene_graph_dir=scene_graph_base_dir,
                    stop_file=stop_file,
                    processed_keyframes=obs_id,
                    state="running",
                )
                last_control_state_wall = time.time()
            current_world_model_signature = rerun_world_model_signature(
                output_dir,
                scene_graph_base_dir,
            )
            if current_world_model_signature != last_world_model_signature:
                try:
                    refresh_rerun_world_model_panels(
                        visualizer=visualizer,
                        output_dir=output_dir,
                        scene_graph_dir=scene_graph_base_dir,
                        navigation_goal=latest_active_navigation_goal,
                        inspection_goal_queue=latest_inspection_goal_queue,
                        frame_idx=max(0, obs_id - 1),
                    )
                    last_world_model_signature = current_world_model_signature
                except Exception as exc:
                    last_world_model_signature = current_world_model_signature
                    print(
                        "[g1-map] warning: live relation-panel refresh failed:",
                        repr(exc),
                        file=sys.stderr,
                    )
            if stop_requested["value"]:
                stopped_reason = "ctrl_c_graceful_stop"
                print("[g1-map] graceful Ctrl+C stop requested; saving map and running exit hooks.")
                break
            if stop_file.exists() or global_stop_file.exists():
                requested_file = stop_file if stop_file.exists() else global_stop_file
                stopped_reason = f"stop_file_requested:{requested_file}"
                print("[g1-map] stop file detected; saving map and running exit hooks.")
                break
            if snapshot_file.exists():
                snapshot_file.unlink()
                print("[g1-map] snapshot requested; saving current map and building scene graph snapshot.")
                result = save_map_snapshot_and_scene_graph(
                    args=args,
                    voxel_map=voxel_map,
                    output_dir=output_dir,
                    obs_id=obs_id,
                    reason="snapshot",
                )
                latest_inspection_goal_queue = keep_existing_inspection_queue_on_build_failure(
                    result,
                    latest_inspection_goal_queue,
                )
                latest_active_navigation_goal = choose_active_navigation_goal(
                    output_dir=output_dir,
                    obs_id=obs_id,
                    frontier_recommendation=latest_frontier_recommendation,
                    inspection_goal_queue=latest_inspection_goal_queue,
                    reason="manual_snapshot_completed",
                )
                (control_dir / "last_snapshot.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            if navigation_handoff_file.exists():
                navigation_handoff_file.unlink()
                try:
                    with auto_navigation_handoff_lock:
                        handoff = generate_versioned_navigation_handoff(
                            output_dir,
                            config=NavigationHandoffConfig(
                                goal_policy="active_goal",
                                position_tolerance_m=float(args.inspection_arrival_distance_m),
                                yaw_tolerance_deg=float(args.inspection_arrival_yaw_deg),
                            ),
                            map_metadata=(
                                latest_nav_map_artifacts
                                if latest_nav_map_artifacts.get("ok", False)
                                else None
                            ),
                            navigation_goal=(
                                latest_active_navigation_goal
                                if latest_active_navigation_goal.get("ok", False)
                                else None
                            ),
                        )
                    handoff_payload = {"ok": True, **handoff.to_dict()}
                    print(f"[g1-map] navigation handoff revision {handoff.revision} ready: {handoff.output_dir}")
                except Exception as exc:
                    handoff_payload = {"ok": False, "error": repr(exc), "timestamp": time.time()}
                    print("[g1-map] warning: navigation handoff failed:", repr(exc), file=sys.stderr)
                (control_dir / "last_navigation_handoff.json").write_text(
                    json.dumps(handoff_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            if pause_file.exists():
                pause_file.unlink()
                paused_file.write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
                print("[g1-map] pause requested; building scene graph snapshot, then waiting for resume/stop.")
                result = save_map_snapshot_and_scene_graph(
                    args=args,
                    voxel_map=voxel_map,
                    output_dir=output_dir,
                    obs_id=obs_id,
                    reason="pause",
                )
                latest_inspection_goal_queue = keep_existing_inspection_queue_on_build_failure(
                    result,
                    latest_inspection_goal_queue,
                )
                latest_active_navigation_goal = choose_active_navigation_goal(
                    output_dir=output_dir,
                    obs_id=obs_id,
                    frontier_recommendation=latest_frontier_recommendation,
                    inspection_goal_queue=latest_inspection_goal_queue,
                    reason="pause_snapshot_completed",
                )
                (control_dir / "last_pause_snapshot.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                last_pause_status = 0.0
                last_pause_state_wall = 0.0
                while rclpy.ok():
                    if time.time() - last_pause_state_wall >= 2.0:
                        write_control_state(
                            control_dir=control_dir,
                            output_dir=output_dir,
                            scene_graph_dir=scene_graph_base_dir,
                            stop_file=stop_file,
                            processed_keyframes=obs_id,
                            state="paused",
                            message="mapping is paused; use resume or stop",
                        )
                        last_pause_state_wall = time.time()
                    if stop_file.exists() or global_stop_file.exists() or stop_requested["value"]:
                        stopped_reason = "stop_file_requested_while_paused"
                        print("[g1-map] stop requested while paused; finalizing.")
                        break
                    if resume_file.exists():
                        resume_file.unlink()
                        if paused_file.exists():
                            paused_file.unlink()
                        print("[g1-map] resume requested; continuing live mapping.")
                        break
                    rclpy.spin_once(node, timeout_sec=0.20)
                    if time.time() - last_pause_status > max(2.0, float(args.status_every_sec)):
                        print("[g1-map] paused; waiting for resume or stop.")
                        last_pause_status = time.time()
                if stopped_reason == "stop_file_requested_while_paused":
                    break
            spin_start_perf = time.perf_counter()
            rclpy.spin_once(node, timeout_sec=0.05)
            spin_once_sec = time.perf_counter() - spin_start_perf
            snap = buffer.synchronized_snapshot(
                max_rgb_depth_delta_sec=max_sync_delta,
                max_odom_delta_sec=float(args.max_odom_delta_sec),
                max_camera_info_delta_sec=float(args.max_camera_info_delta_sec),
            )
            odom_integrity_error = snap.get("odom_integrity_error")
            if odom_integrity_error is not None:
                diagnostic = {
                    "ok": False,
                    "gate": "odom_pose_continuity",
                    "action": "aborted_before_fusing_more_rgbd_frames",
                    "diagnostic": odom_integrity_error,
                    "configured_odom_topics": topics.get("odom", []),
                    "remediation": (
                        "use one unique raw full-pose topic; do not mix the "
                        "navigation yaw-corrected planar pose with FAST-LIO full pose"
                    ),
                }
                (output_dir / "pose_integrity_failure.json").write_text(
                    json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                raise RuntimeError(
                    "odometry integrity gate rejected an impossible near-pi pose flip: "
                    f"{json.dumps(odom_integrity_error, ensure_ascii=False)}"
                )
            missing = [name for name in ["rgb", "depth", "camera_info", "odom"] if snap[name] is None]
            if args.status_every_sec > 0 and time.time() - last_status_wall >= float(args.status_every_sec):
                sync = snap.get("sync", {})
                sync_delta = sync.get("rgb_depth_delta_sec")
                status = {
                    "counts": snap["counts"],
                    "odom_counts": snap.get("odom_counts", {}),
                    "missing": missing,
                    "rgb_depth_sync_delta_sec": None if sync_delta is None else round(sync_delta, 6),
                    "rgb_odom_sync_delta_sec": sync.get("rgb_odom_delta_sec"),
                    "sync_reason": sync.get("reason"),
                    "max_sync_delta_sec": round(float(max_sync_delta), 6),
                    "max_odom_delta_sec": round(float(args.max_odom_delta_sec), 6),
                    "processed_keyframes": obs_id,
                    "skipped_sync_count": skipped_sync_count,
                    "duplicate_sync_skip_count": duplicate_sync_skip_count,
                }
                print("[g1-map] status:", json.dumps(status, ensure_ascii=False), flush=True)
                last_status_wall = time.time()
            if missing:
                if args.allow_static_pose and missing == ["odom"] and all(snap[name] is not None for name in ["rgb", "depth", "camera_info"]):
                    snap["odom"] = (time.time(), np.eye(4, dtype=np.float32), "static_identity")
                    missing = []
                    if not static_pose_armed:
                        print("[g1-map] warning: using static identity pose because --allow-static-pose is enabled.")
                        static_pose_armed = True
                else:
                    if time.time() - startup > args.startup_timeout:
                        discovered = discover_relevant_topics(node)
                        detail = {
                            "missing": missing,
                            "counts": snap["counts"],
                            "odom_counts": snap.get("odom_counts", {}),
                            "configured_topics": topics,
                            "discovered_relevant_topics": discovered,
                            "qos_reliability": args.qos_reliability,
                            "odom_qos_reliability": args.odom_qos_reliability,
                            "suggestions": [
                                "Try --odom-topic /low_fre/odom if it publishes nav_msgs/Odometry.",
                                "Use --allow-static-pose only for RGB-D pipeline smoke tests.",
                                "message_center/msg/OdomPose is custom and is not supported unless its interface package is installed on the host.",
                            ],
                        }
                        (output_dir / "startup_timeout_diagnostics.json").write_text(
                            json.dumps(detail, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        raise TimeoutError(
                            "Missing ROS2 data after "
                            f"{args.startup_timeout}s. Diagnostics: "
                            f"{json.dumps(detail, ensure_ascii=False)}"
                    )
                    continue

            counter_snapshot = {
                "rgb": int(snap["counts"].get("rgb", 0)),
                "depth": int(snap["counts"].get("depth", 0)),
                "camera_info": int(snap["counts"].get("camera_info", 0)),
                "odom": int(snap["counts"].get("odom", 0)),
            }
            if counter_snapshot != last_counter_snapshot:
                last_counter_snapshot = counter_snapshot
                last_counter_change_wall = time.time()
            elif (
                args.data_stale_timeout > 0
                and obs_id > 0
                and time.time() - last_counter_change_wall > float(args.data_stale_timeout)
            ):
                stopped_reason = f"data_stale_timeout:{args.data_stale_timeout}s"
                print(
                    "[g1-map] ROS data counters stopped changing; saving map and running exit hooks. "
                    f"counts={counter_snapshot}"
                )
                break

            rgb_stamp, rgb = snap["rgb"]
            depth_stamp, depth = snap["depth"]
            _, k = snap["camera_info"]
            raw_odom_stamp, raw_base_pose, odom_source_topic = snap["odom"]
            sync_diag = snap.get("sync", {})
            rgb_depth_delta = abs(float(rgb_stamp) - float(depth_stamp))
            rgb_odom_delta = sync_diag.get("rgb_odom_delta_sec")
            sync_key = (round(float(rgb_stamp), 6), round(float(depth_stamp), 6))
            if (
                args.resume_map
                and args.resume_pose_mode in {
                    "manual_current_xyt",
                    "surveyed_marker_verify",
                }
                and not resume_alignment_ready
                and relocalization_state in {
                    "manual_waiting_first_odom",
                    "surveyed_marker_waiting_first_odom",
                }
            ):
                assert resume_target_map_pose is not None
                marker_transform = (
                    resume_target_map_pose @ np.linalg.inv(raw_base_pose)
                ).astype(np.float32)
                if args.resume_pose_mode == "manual_current_xyt":
                    resume_pose_transform = marker_transform
                    resume_alignment_ready = True
                    relocalization_state = "committed"
                    relocalization_result_payload = {
                        "state": "committed",
                        "candidate_source": "operator_surveyed_pose_no_online_relocalization",
                        "resume_current_map_xyt": args.resume_current_map_xyt,
                        "map_from_odom": resume_pose_transform.astype(float).tolist(),
                        "lidar_occupancy_crosscheck": {
                            "required": False,
                            "ok": True,
                            "reason": "not_applicable_to_operator_surveyed_pose",
                        },
                        "verify_successes": 0,
                        "verify_attempts": 0,
                        "verify_history": [],
                    }
                else:
                    relocalization_candidate_transform = marker_transform
                    relocalization_candidate_source = "operator_surveyed_pose_rgbd_verified"
                    relocalization_candidate_lidar_crosscheck = {
                        "required": False,
                        "ok": True,
                        "reason": "surveyed_marker_is_pose_authority_for_this_test",
                    }
                    relocalization_state = "verifying"
                    relocalization_result_payload = {
                        "state": "verifying",
                        "candidate_transform": marker_transform.astype(float).tolist(),
                        "candidate_source": relocalization_candidate_source,
                        "resume_current_map_xyt": args.resume_current_map_xyt,
                        "lidar_occupancy_crosscheck": relocalization_candidate_lidar_crosscheck,
                        "verify_successes": 0,
                        "verify_attempts": 0,
                        "verify_history": [],
                    }
                (output_dir / "relocalization_result.json").write_text(
                    json.dumps(
                        relocalization_result_payload,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(
                    "[g1-map] resume pose aligned:",
                    json.dumps(
                        {
                            "mode": args.resume_pose_mode,
                            "resume_current_map_xyt": args.resume_current_map_xyt,
                            "raw_odom_xyyaw": [
                                float(raw_base_pose[0, 3]),
                                float(raw_base_pose[1, 3]),
                                math.degrees(yaw_from_matrix(raw_base_pose)),
                            ],
                            "map_from_odom": marker_transform.astype(float).tolist(),
                        },
                        ensure_ascii=False,
                    ),
                )
            if (
                args.resume_map
                and args.resume_pose_mode in {
                    "auto_relocalize",
                    "surveyed_marker_verify",
                }
                and not resume_alignment_ready
            ):
                if not sync_diag.get("matched", False) or rgb_depth_delta > max_sync_delta:
                    skipped_sync_count += 1
                    continue
                if sync_key == last_processed_sync_key:
                    duplicate_sync_skip_count += 1
                    continue
                now_collect = time.time()
                if now_collect - relocalization_last_collect_wall >= float(args.relocalization_collect_period_sec):
                    rgb_rel, depth_rel, k_rel = resize_rgbd_and_k(
                        rgb,
                        depth.astype(np.float32),
                        k,
                        target_height,
                        target_width,
                    )
                    relocalization_last_collect_wall = now_collect
                    last_processed_sync_key = sync_key
                else:
                    continue

                try:
                    assert relocalization_target_points is not None
                    relocalization_config = RelocalizationConfig(
                        voxel_size=float(args.relocalization_voxel_size),
                        max_map_points=int(args.relocalization_max_map_points),
                        max_source_points=int(args.relocalization_max_source_points),
                        min_fitness=float(args.relocalization_min_fitness),
                        max_rmse=float(args.relocalization_max_rmse),
                        use_occupancy_candidates=bool(args.relocalization_use_occupancy_search),
                        planar_transform_only=bool(args.relocalization_planar_only),
                        min_inlier_points=int(args.relocalization_min_inlier_points),
                        min_inlier_xy_span_m=float(args.relocalization_min_inlier_xy_span_m),
                        min_inlier_xy_sectors=int(args.relocalization_min_inlier_xy_sectors),
                        min_distinct_candidate_fitness_margin=float(
                            args.relocalization_min_distinct_candidate_fitness_margin
                        ),
                        min_distinct_candidate_score_margin=float(
                            args.relocalization_min_distinct_candidate_score_margin
                        ),
                    )
                    current_relocalization_frame = {
                        "rgb": rgb_rel,
                        "depth": depth_rel.astype(np.float32),
                        "k": k_rel,
                        "base_pose": raw_base_pose.astype(np.float32),
                        "camera_pose": (raw_base_pose @ t_base_camera).astype(np.float32),
                    }
                    if relocalization_state in {"collecting", "disabled"}:
                        relocalization_state = "collecting"
                        relocalization_frames.append(current_relocalization_frame)
                        print(
                            "[g1-map] relocalizing: collected candidate frame "
                            f"{len(relocalization_frames)}/{args.relocalization_min_frames} "
                            f"(max {args.relocalization_max_frames})"
                        )
                        write_control_state(
                            control_dir=control_dir,
                            output_dir=output_dir,
                            scene_graph_dir=scene_graph_base_dir,
                            stop_file=stop_file,
                            processed_keyframes=obs_id,
                            state="relocalizing",
                            message=f"collecting={len(relocalization_frames)}",
                        )
                        if len(relocalization_frames) < int(args.relocalization_min_frames):
                            continue
                        relocalization_attempts += 1
                        source_points, source_colors = build_rgbd_cloud_in_odom(
                            relocalization_frames,
                            t_base_camera=t_base_camera,
                            config=relocalization_config,
                        )
                        structural_observability = (
                            relocalization_structural_observability(
                                source_points,
                                minimum_points=int(
                                    args.relocalization_min_structural_points
                                ),
                                minimum_ratio=float(
                                    args.relocalization_min_structural_ratio
                                ),
                                height_above_dominant_plane_m=float(
                                    args.relocalization_structure_height_m
                                ),
                            )
                        )
                        if structural_observability.get("ok") is not True:
                            relocalization_result_payload = {
                                "state": "collecting",
                                "attempt": relocalization_attempts,
                                "collected_frames": len(relocalization_frames),
                                "reason": "rgbd_relocalization_unobservable",
                                "structural_observability": structural_observability,
                                "verify_successes": relocalization_verify_successes,
                                "verify_attempts": relocalization_verify_attempts,
                            }
                            (output_dir / "relocalization_result.json").write_text(
                                json.dumps(
                                    relocalization_result_payload,
                                    indent=2,
                                    ensure_ascii=False,
                                ),
                                encoding="utf-8",
                            )
                            print(
                                "[g1-map] relocalization frame set is floor-dominant "
                                "or camera-occluded; map_T_base remains gated: ",
                                json.dumps(
                                    structural_observability,
                                    ensure_ascii=False,
                                ),
                            )
                            if len(relocalization_frames) >= int(
                                args.relocalization_max_frames
                            ):
                                relocalization_frames = relocalization_frames[
                                    -max(
                                        1,
                                        int(args.relocalization_min_frames) // 2,
                                    ) :
                                ]
                            continue
                        result = relocalize_pointcloud(
                            source_points=source_points,
                            source_colors=source_colors,
                            target_points=relocalization_target_points,
                            target_colors=relocalization_target_colors,
                            config=relocalization_config,
                        )
                        relocalization_result_payload = {
                            "state": "candidate",
                            "attempt": relocalization_attempts,
                            "collected_frames": len(relocalization_frames),
                            "verify_successes": relocalization_verify_successes,
                            "verify_attempts": relocalization_verify_attempts,
                            "result": relocalization_result_to_dict(result),
                        }
                        lidar_overlap = validate_relocalization_lidar_overlap(
                            args, result.transform
                        )
                        relocalization_result_payload["lidar_occupancy_crosscheck"] = (
                            lidar_overlap
                        )
                        (output_dir / "relocalization_result.json").write_text(
                            json.dumps(relocalization_result_payload, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if result.ok and lidar_overlap.get("ok") is True:
                            relocalization_candidate_transform = result.transform.astype(np.float32)
                            relocalization_candidate_source = "live_rgbd_global_search"
                            relocalization_candidate_lidar_crosscheck = dict(
                                lidar_overlap
                            )
                            relocalization_state = "verifying"
                            relocalization_verify_successes = 0
                            relocalization_verify_attempts = 0
                            relocalization_verify_history = []
                            relocalization_frames = []
                            print(
                                "[g1-map] auto relocalization candidate accepted; verifying before fusion:",
                                json.dumps(relocalization_result_payload["result"], ensure_ascii=False),
                            )
                            write_control_state(
                                control_dir=control_dir,
                                output_dir=output_dir,
                                scene_graph_dir=scene_graph_base_dir,
                                stop_file=stop_file,
                                processed_keyframes=obs_id,
                                state="relocalization_verifying",
                                message="candidate accepted; fusion is still gated",
                            )
                        else:
                            print(
                                "[g1-map] auto relocalization candidate rejected:",
                                json.dumps(relocalization_result_payload, ensure_ascii=False),
                            )
                            if len(relocalization_frames) >= int(args.relocalization_max_frames):
                                if args.relocalization_fail_action == "stop":
                                    stopped_reason = "auto_relocalization_failed"
                                    print("[g1-map] stopping because auto relocalization failed.")
                                    break
                                relocalization_frames = relocalization_frames[-max(1, int(args.relocalization_min_frames) // 2) :]
                                print("[g1-map] waiting for more relocalization frames; old partial buffer trimmed.")
                    elif relocalization_state == "verifying":
                        assert relocalization_candidate_transform is not None
                        verify_config = RelocalizationConfig(
                            voxel_size=float(args.relocalization_voxel_size),
                            max_map_points=int(args.relocalization_max_map_points),
                            max_source_points=int(args.relocalization_max_source_points),
                            min_fitness=float(args.relocalization_verify_min_fitness),
                            max_rmse=float(args.relocalization_verify_max_rmse),
                            use_occupancy_candidates=False,
                            planar_transform_only=bool(args.relocalization_planar_only),
                            min_inlier_points=int(args.relocalization_min_inlier_points),
                            min_inlier_xy_span_m=float(args.relocalization_min_inlier_xy_span_m),
                            min_inlier_xy_sectors=int(args.relocalization_min_inlier_xy_sectors),
                        )
                        source_points, source_colors = build_rgbd_cloud_in_odom(
                            [current_relocalization_frame],
                            t_base_camera=t_base_camera,
                            config=verify_config,
                        )
                        structural_observability = (
                            relocalization_structural_observability(
                                source_points,
                                minimum_points=int(
                                    args.relocalization_min_structural_points
                                ),
                                minimum_ratio=float(
                                    args.relocalization_min_structural_ratio
                                ),
                                height_above_dominant_plane_m=float(
                                    args.relocalization_structure_height_m
                                ),
                            )
                        )
                        evaluation = None
                        refined_result = None
                        if structural_observability.get("ok") is True:
                            refined_result = relocalize_pointcloud(
                                source_points=source_points,
                                source_colors=source_colors,
                                target_points=relocalization_target_points,
                                target_colors=relocalization_target_colors,
                                initial_transform=relocalization_candidate_transform,
                                config=verify_config,
                            )
                            evaluation = evaluate_fixed_alignment(
                                source_points=source_points,
                                target_points=relocalization_target_points,
                                transform=refined_result.transform,
                                threshold=float(
                                    args.relocalization_verify_distance_threshold
                                ),
                                min_fitness=float(
                                    args.relocalization_verify_min_fitness
                                ),
                                max_rmse=float(
                                    args.relocalization_verify_max_rmse
                                ),
                                min_inlier_points=int(
                                    args.relocalization_min_inlier_points
                                ),
                                min_inlier_xy_span_m=float(
                                    args.relocalization_min_inlier_xy_span_m
                                ),
                                min_inlier_xy_sectors=int(
                                    args.relocalization_min_inlier_xy_sectors
                                ),
                            )
                        drift = (
                            transform_delta_metrics(
                                relocalization_candidate_transform,
                                refined_result.transform,
                            )
                            if refined_result is not None
                            else {"translation_m": float("inf"), "yaw_deg": float("inf")}
                        )
                        verify_ok = bool(
                            evaluation is not None
                            and evaluation.ok
                            and refined_result is not None
                            and refined_result.ok
                            and float(drift["translation_m"])
                            <= float(args.relocalization_verify_max_translation_drift)
                            and float(drift["yaw_deg"])
                            <= float(args.relocalization_verify_max_yaw_drift_deg)
                        )
                        evaluation_payload = (
                            alignment_evaluation_to_dict(evaluation)
                            if evaluation is not None
                            else {
                                "ok": False,
                                "fitness": 0.0,
                                "inlier_rmse": None,
                                "source_points": int(source_points.shape[0]),
                                "threshold": float(
                                    args.relocalization_verify_distance_threshold
                                ),
                                "reason": "rgbd_relocalization_unobservable",
                            }
                        )
                        relocalization_verify_attempts += 1
                        if verify_ok:
                            relocalization_verify_successes += 1
                        else:
                            relocalization_verify_successes = 0
                        verify_payload = {
                            "attempt": relocalization_verify_attempts,
                            "ok": bool(verify_ok),
                            "consecutive_successes": relocalization_verify_successes,
                            "required_successes": int(args.relocalization_verify_frames),
                            "drift": drift,
                            "evaluation": evaluation_payload,
                            "structural_observability": structural_observability,
                            "refined_result": (
                                relocalization_result_to_dict(refined_result)
                                if refined_result is not None
                                else None
                            ),
                        }
                        relocalization_verify_history.append(verify_payload)
                        relocalization_verify_history = relocalization_verify_history[-20:]
                        relocalization_result_payload = {
                            "state": "verifying",
                            "candidate_transform": relocalization_candidate_transform.astype(float).tolist(),
                            "candidate_source": relocalization_candidate_source,
                            "lidar_occupancy_crosscheck": (
                                relocalization_candidate_lidar_crosscheck
                            ),
                            "verify_successes": relocalization_verify_successes,
                            "verify_attempts": relocalization_verify_attempts,
                            "verify_history": relocalization_verify_history,
                        }
                        (output_dir / "relocalization_result.json").write_text(
                            json.dumps(relocalization_result_payload, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        print(
                            "[g1-map] relocalization verify:",
                            json.dumps(
                                {
                                    "ok": verify_ok,
                                    "successes": relocalization_verify_successes,
                                    "required": int(args.relocalization_verify_frames),
                                    "fitness": float(evaluation_payload["fitness"]),
                                    "rmse": evaluation_payload["inlier_rmse"],
                                    "drift": drift,
                                    "structural_observability": (
                                        structural_observability
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        )
                        if relocalization_verify_successes >= int(args.relocalization_verify_frames):
                            resume_pose_transform = relocalization_candidate_transform.astype(np.float32)
                            resume_alignment_ready = True
                            relocalization_state = "committed"
                            relocalization_result_payload["state"] = "committed"
                            relocalization_result_payload["map_from_odom"] = resume_pose_transform.astype(float).tolist()
                            (output_dir / "relocalization_result.json").write_text(
                                json.dumps(relocalization_result_payload, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            print("[g1-map] auto relocalization verified and committed; mapping resumed.")
                            write_control_state(
                                control_dir=control_dir,
                                output_dir=output_dir,
                                scene_graph_dir=scene_graph_base_dir,
                                stop_file=stop_file,
                                processed_keyframes=obs_id,
                                state="running",
                                message="auto relocalization verified; mapping resumed",
                            )
                        elif relocalization_verify_attempts >= max(
                            int(args.relocalization_verify_frames) * 3,
                            int(args.relocalization_verify_frames) + 3,
                        ):
                            if args.resume_pose_mode == "surveyed_marker_verify":
                                stopped_reason = (
                                    "surveyed_marker_rgbd_verification_failed"
                                )
                                print(
                                    "[g1-map] surveyed marker RGB-D verification "
                                    "failed; refusing fallback to blind global search."
                                )
                                break
                            print("[g1-map] relocalization verification failed; returning to candidate collection.")
                            relocalization_state = "collecting"
                            relocalization_candidate_transform = None
                            relocalization_candidate_source = ""
                            relocalization_candidate_lidar_crosscheck = {}
                            relocalization_verify_successes = 0
                            relocalization_verify_attempts = 0
                            relocalization_frames = []
                            write_control_state(
                                control_dir=control_dir,
                                output_dir=output_dir,
                                scene_graph_dir=scene_graph_base_dir,
                                stop_file=stop_file,
                                processed_keyframes=obs_id,
                                state="relocalizing",
                                message="verification failed; collecting a new candidate",
                            )
                except Exception as exc:
                    relocalization_result_payload = {
                        "state": relocalization_state,
                        "attempt": relocalization_attempts,
                        "collected_frames": len(relocalization_frames),
                        "verify_successes": relocalization_verify_successes,
                        "verify_attempts": relocalization_verify_attempts,
                        "error": repr(exc),
                    }
                    (output_dir / "relocalization_result.json").write_text(
                        json.dumps(relocalization_result_payload, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print("[g1-map] auto relocalization exception:", repr(exc), file=sys.stderr)
                    if args.relocalization_fail_action == "stop":
                        stopped_reason = "auto_relocalization_exception"
                        break

                if not resume_alignment_ready:
                    continue
            base_pose = (resume_pose_transform @ raw_base_pose).astype(np.float32)
            if not sync_diag.get("matched", False) or rgb_depth_delta > max_sync_delta:
                skipped_sync_count += 1
                if (
                    args.image_stale_timeout > 0
                    and obs_id > 0
                    and last_wall is not None
                    and time.time() - last_wall > float(args.image_stale_timeout)
                ):
                    stopped_reason = (
                        f"rgb_depth_sync_timeout:{args.image_stale_timeout}s:"
                        f"delta={rgb_depth_delta:.3f}s:max={max_sync_delta:.3f}s:"
                        f"reason={sync_diag.get('reason')}"
                    )
                    print(
                        "[g1-map] RGB-D sync has been stale for too long; saving map and exit hooks. "
                        f"delta={rgb_depth_delta:.3f}s max={max_sync_delta:.3f}s "
                        f"odom_delta={rgb_odom_delta} reason={sync_diag.get('reason')} "
                        f"counts={snap['counts']}"
                    )
                    break
                continue
            publish_aligned_pose(float(raw_odom_stamp), base_pose)
            if not runtime_camera_config_loaded:
                assert runtime_camera_config_path is not None
                if not runtime_camera_config_path.is_file():
                    if not runtime_camera_wait_announced:
                        print(
                            "[g1-map] relocalized pose is live; semantic fusion is waiting for "
                            f"the shared ground-gate camera config: {runtime_camera_config_path}"
                        )
                        runtime_camera_wait_announced = True
                    continue
                runtime_config = load_config(runtime_camera_config_path)
                t_base_camera = matrix_from_config(runtime_config)
                args._inspection_t_base_camera = t_base_camera.astype(float).tolist()
                shutil.copy2(
                    runtime_camera_config_path,
                    output_dir / "used_runtime_camera_config.yaml",
                )
                runtime_camera_config_loaded = True
                print(
                    "[g1-map] shared runtime camera config loaded; incremental semantic "
                    "fusion and inspection planning are now enabled."
                )
            if sync_key == last_processed_sync_key:
                duplicate_sync_skip_count += 1
                if (
                    args.image_stale_timeout > 0
                    and obs_id > 0
                    and last_wall is not None
                    and time.time() - last_wall > float(args.image_stale_timeout)
                ):
                    stopped_reason = (
                        f"duplicate_rgbd_sync_timeout:{args.image_stale_timeout}s:"
                        f"rgb_stamp={rgb_stamp:.6f}:depth_stamp={depth_stamp:.6f}"
                    )
                    print(
                        "[g1-map] No new synchronized RGB-D frame arrived for too long; "
                        "saving map and exit hooks. "
                        f"sync_key={sync_key} counts={snap['counts']}"
                    )
                    break
                continue

            now_wall = time.time()
            if not should_process_keyframe(
                now_wall=now_wall,
                pose=base_pose,
                last_wall=last_wall,
                last_pose=last_pose,
                min_period=min_period,
                min_translation=min_translation,
                min_yaw=min_yaw,
                force_every=force_every,
            ):
                continue

            frame_start = time.time()
            frame_start_perf = time.perf_counter()
            stage_start_perf = frame_start_perf
            timings: dict[str, Any] = {
                "spin_once_sec": round(float(spin_once_sec), 6),
                "keyframe_interval_sec": None if last_wall is None else round(float(now_wall - last_wall), 6),
                "rgb_depth_sync_delta_sec": round(abs(float(rgb_stamp) - float(depth_stamp)), 6),
                "rgb_odom_sync_delta_sec": rgb_odom_delta,
                "sync_reason": sync_diag.get("reason"),
                "rgb_age_sec": round(max(0.0, float(time.time()) - float(rgb_stamp)), 6),
                "depth_age_sec": round(max(0.0, float(time.time()) - float(depth_stamp)), 6),
            }

            def mark_stage(name: str) -> None:
                nonlocal stage_start_perf
                now_perf = time.perf_counter()
                timings[f"{name}_sec"] = round(float(now_perf - stage_start_perf), 6)
                stage_start_perf = now_perf

            camera_pose = (base_pose @ t_base_camera).astype(np.float32)
            trajectory_points.append([float(base_pose[0, 3]), float(base_pose[1, 3]), 0.08])
            rgb_proc, depth_proc, k_proc = resize_rgbd_and_k(rgb, depth.astype(np.float32), k, target_height, target_width)
            mark_stage("prepare_rgbd")
            voxel_map.process_rgbd_images(
                rgb=rgb_proc,
                depth=depth_proc.astype(np.float32),
                intrinsics=k_proc,
                camera_pose=camera_pose,
                base_pose=base_pose.astype(np.float32),
                tracking_in_map_pose=np.eye(4, dtype=np.float32),
                camera_in_tracking_pose=np.eye(4, dtype=np.float32),
                base_in_tracking_pose=np.eye(4, dtype=np.float32),
                obs_id=obs_id,
                save_all_obs=args.save_all_obs,
                image_name=f"g1_{obs_id:06d}.png",
                source_rgb_topic=topics["rgb"],
                source_depth_topic=topics["depth"],
                source_odom_topic=odom_source_topic,
            )
            mark_stage("dream_process_rgbd")

            points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
            semantic_points = 0 if points is None else int(points.shape[0])
            feature_dim = 0 if features is None else int(features.shape[-1])
            mark_stage("get_pointcloud")
            obstacles, explored = voxel_map.get_2d_map()
            metrics = compute_mapping_metrics(
                obstacles=obstacles,
                explored=explored,
                semantic_points=semantic_points,
                grid_resolution=float(voxel_map.grid_resolution),
            )
            metrics = add_growth_metrics(metrics, metrics_history, max(1, int(args.auto_stop_window)))
            mark_stage("mapping_metrics")
            metrics.update(
                {
                    "obs_id": obs_id,
                    "processed_keyframes": obs_id + 1,
                    "odom_source_topic": odom_source_topic,
                    "timestamp": time.time(),
                }
            )
            metrics_history.append(metrics)
            with (output_dir / "mapping_metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            frontier_recommendation = latest_frontier_recommendation
            if not args.disable_frontier_recommendation and obs_id % max(1, int(args.frontier_every)) == 0:
                try:
                    frontier_recommendation = compute_frontier_recommendation(voxel_map, base_pose, obs_id, args)
                except Exception as exc:
                    frontier_recommendation = {
                        "ok": False,
                        "reason": "frontier_recommendation_exception",
                        "error": repr(exc),
                        "obs_id": obs_id,
                    }
                    print("[g1-map] warning: frontier recommendation failed:", repr(exc))
                latest_frontier_recommendation = frontier_recommendation
                with (output_dir / "frontier_recommendations.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(frontier_recommendation, ensure_ascii=False) + "\n")
                (output_dir / "frontier_latest.json").write_text(
                    json.dumps(frontier_recommendation, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            mark_stage("frontier")

            frontier_debug_vis = make_frontier_debug_vis(obstacles, explored, frontier_recommendation)
            if not args.disable_nav_map_export and obs_id % max(1, int(args.nav_map_export_every)) == 0:
                try:
                    latest_nav_map_artifacts = export_navigation_map(
                        obstacles=obstacles,
                        explored=explored,
                        voxel_map=voxel_map,
                        base_pose=base_pose,
                        recommendation=frontier_recommendation,
                        output_dir=output_dir,
                        args=args,
                    )
                except Exception as exc:
                    latest_nav_map_artifacts = {"ok": False, "error": repr(exc)}
                    print("[g1-map] warning: nav map export failed:", repr(exc))
            if (
                fixed_scene_graph is not None
                and not projected_inspection_queue_ready(
                    latest_inspection_goal_queue
                )
            ):
                try:
                    latest_inspection_goal_queue = build_inspection_goal_queue(
                        args=args,
                        scene_graph_dir=scene_graph_base_dir,
                        output_dir=output_dir,
                        obs_id=obs_id,
                        reason="fixed_reviewed_graph_after_relocalization",
                    )
                    print(
                        "[g1-map] reviewed-table incremental inspection queue ready; "
                        "all goals remain operator advice only."
                    )
                except Exception as exc:
                    latest_inspection_goal_queue = {
                        "ok": False,
                        "reason": "fixed_reviewed_graph_queue_exception",
                        "error": repr(exc),
                        "scene_graph_dir": str(scene_graph_base_dir),
                    }
                    print(
                        "[g1-map] warning: reviewed inspection queue failed:",
                        repr(exc),
                        file=sys.stderr,
                    )
            latest_inspection_goal_queue = refresh_inspection_goal_queue_arrivals(
                args=args,
                output_dir=output_dir,
                inspection_goal_queue=latest_inspection_goal_queue,
                obs_id=obs_id,
                reason="live_arrival_update",
            ) or latest_inspection_goal_queue
            latest_active_navigation_goal = choose_active_navigation_goal(
                output_dir=output_dir,
                obs_id=obs_id,
                frontier_recommendation=frontier_recommendation,
                inspection_goal_queue=latest_inspection_goal_queue,
                reason="live_update",
            )
            maybe_export_automatic_navigation_handoff(latest_active_navigation_goal)
            map_vis = make_zoomed_map2d_vis(
                obstacles=obstacles,
                explored=explored,
                voxel_map=voxel_map,
                base_pose=base_pose,
                recommendation=frontier_recommendation,
                active_navigation_goal=latest_active_navigation_goal,
                hide_frontier_goal=bool(args.rerun_hide_frontier_goal),
                target_size=int(args.map2d_target_size),
                padding_cells=int(args.map2d_padding_cells),
            )
            panel = make_live_panel(rgb_proc, depth_proc, map_vis, obs_id, semantic_points)
            cv2.imwrite(str(output_dir / "live_map_latest.png"), panel)
            cv2.imwrite(str(output_dir / "frontier_map_latest.png"), map_vis)
            cv2.imwrite(str(output_dir / "frontier_debug_latest.png"), frontier_debug_vis)
            cv2.imwrite(str(output_dir / "rgb_latest.png"), rgb_proc[:, :, ::-1])
            cv2.imwrite(str(output_dir / "depth_latest.png"), np.clip(depth_proc * 1000.0, 0, 65535).astype(np.uint16))
            mark_stage("visual_files")

            processed_count = obs_id + 1
            if (
                args.auto_scene_graph_every > 0
                and args.build_scene_graph_on_exit
                and processed_count > 0
                and processed_count % int(args.auto_scene_graph_every) == 0
            ):
                auto_snapshot_path = output_dir / f"semantic_map_auto_{obs_id:04d}.pkl"
                try:
                    voxel_map.write_to_pickle(str(auto_snapshot_path))
                    auto_scene_graph_dir = resolve_scene_graph_dir(args, output_dir, suffix=f"auto_{obs_id:04d}")
                    start_auto_scene_graph(auto_snapshot_path, auto_scene_graph_dir, obs_id)
                except Exception as exc:
                    print("[g1-map] warning: failed to start auto scene graph:", repr(exc), file=sys.stderr)
            mark_stage("auto_scene_graph")

            stop_after_frame_reason = ""
            if show_opencv:
                try:
                    cv2.imshow(OPENCV_WINDOW_NAME, panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        stop_after_frame_reason = "opencv_key_stop"
                    elif key == ord("p"):
                        pause_file.write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
                        print("[g1-map] OpenCV key 'p': pause requested.")
                    elif key == ord("s"):
                        snapshot_file.write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
                        print("[g1-map] OpenCV key 's': snapshot requested.")
                except Exception as exc:
                    print("[g1-map] warning: OpenCV imshow failed:", repr(exc))
                    show_opencv = False
            mark_stage("opencv")

            if args.open_rerun and obs_id % max(1, args.rerun_every) == 0:
                log_rerun(
                    visualizer,
                    voxel_map,
                    rgb_proc,
                    map_vis,
                    base_pose,
                    obs_id,
                    args.max_rerun_points,
                    args.rerun_point_radius,
                    frontier_recommendation=frontier_recommendation,
                    trajectory_points=trajectory_points,
                    hide_nav_grid=args.rerun_hide_nav_grid,
                    lidar_map_path=lidar_rerun_map_path,
                    active_navigation_goal=latest_active_navigation_goal,
                    inspection_goal_queue=latest_inspection_goal_queue,
                    output_dir=output_dir,
                    scene_graph_dir=scene_graph_base_dir,
                    hide_frontier_goal=bool(args.rerun_hide_frontier_goal),
                )
            mark_stage("rerun")
            if open3d_visualizer is not None and obs_id % max(1, int(args.open3d_every)) == 0:
                try:
                    open3d_visualizer.update(points, rgb_values, obs_id)
                except Exception as exc:
                    print("[g1-map] warning: Open3D update failed:", repr(exc))
                    open3d_visualizer.close()
                    open3d_visualizer = None
            mark_stage("open3d")

            finite = depth_proc[np.isfinite(depth_proc) & (depth_proc > 0)]
            total_before_save_sec = time.perf_counter() - frame_start_perf
            frame_log = {
                "obs_id": obs_id,
                "rgb_stamp": rgb_stamp,
                "depth_stamp": depth_stamp,
                "odom_stamp": float(snap["odom"][0]),
                "sync": sync_diag,
                "base_pose": base_pose.astype(float).tolist(),
                "raw_base_pose": raw_base_pose.astype(float).tolist(),
                "resume_pose_transform": resume_pose_transform.astype(float).tolist(),
                "camera_pose": camera_pose.astype(float).tolist(),
                "odom_source_topic": odom_source_topic,
                "depth_median_m": None if finite.size == 0 else float(np.median(finite)),
                "semantic_points": semantic_points,
                "feature_dim": feature_dim,
                "metrics": metrics,
                "frontier_recommendation": frontier_recommendation,
                "seconds": round(float(total_before_save_sec), 3),
                "timings": timings,
            }
            save_frame_dump(output_dir, obs_id, rgb_proc, depth_proc, k_proc, camera_pose, base_pose, frame_log)
            mark_stage("frame_dump")
            timings["total_sec"] = round(float(time.perf_counter() - frame_start_perf), 6)
            frame_logs.append(frame_log)
            status = {
                "output_dir": str(output_dir),
                "processed_keyframes": obs_id + 1,
                "new_keyframes": new_keyframes + 1,
                "semantic_points": semantic_points,
                "latest_frame": frame_log,
                "ros_counts": snap["counts"],
                "odom_counts": snap.get("odom_counts", {}),
                "odom_source_topic": odom_source_topic,
                "stop_mode": args.stop_mode,
                "latest_metrics": metrics,
                "latest_frontier_recommendation": frontier_recommendation,
                "semantic_map_live_path": str(output_dir / "semantic_map_live.pkl"),
                "latest_map_image": str(output_dir / "live_map_latest.png"),
                "latest_frontier_map_image": str(output_dir / "frontier_map_latest.png"),
                "latest_frontier_debug_image": str(output_dir / "frontier_debug_latest.png"),
                "latest_nav_map": latest_nav_map_artifacts,
                "latest_inspection_goal_queue": latest_inspection_goal_queue,
                "latest_active_navigation_goal": latest_active_navigation_goal,
                "auto_navigation_handoff": dict(auto_navigation_handoff_state),
                "auto_scene_graph": dict(auto_scene_graph_state),
                "auto_scene_graph_latest_path": str(output_dir / "auto_scene_graph_latest.json"),
                "fixed_reviewed_scene_graph": fixed_scene_graph,
                "aligned_pose": {
                    "enabled": aligned_odom_publisher is not None,
                    "topic": args.aligned_odom_output_topic or None,
                    "samples": aligned_pose_samples,
                    "status_path": str(aligned_pose_status_path),
                },
                "inspection_goal_queue_latest_path": str(output_dir / "inspection_goal_queue_latest.json"),
                "navigation_goal_latest_path": str(output_dir / "navigation_goal_latest.json"),
                "frontier_latest_path": str(output_dir / "frontier_latest.json"),
                "frontier_recommendations_path": str(output_dir / "frontier_recommendations.jsonl"),
                "stop_file": str(stop_file),
                "control_dir": str(control_dir),
                "global_stop_file": str(global_stop_file),
                "pause_file": str(pause_file),
                "resume_file": str(resume_file),
                "snapshot_file": str(snapshot_file),
                "navigation_handoff_request_file": str(navigation_handoff_file),
                "latest_navigation_handoff_manifest": str(output_dir / "navigation_handoff" / "live" / "latest.json"),
                "resume": {
                    "enabled": bool(args.resume_map),
                    "resume_map_path": None if resume_map_path is None else str(resume_map_path),
                    "loaded_points": resume_loaded_points,
                    "resume_next_obs_id": resume_next_obs_id,
                    "pose_mode": args.resume_pose_mode,
                    "pose_alignment_ready": resume_alignment_ready,
                    "resume_current_map_xyt": args.resume_current_map_xyt,
                    "map_from_odom": resume_pose_transform.astype(float).tolist(),
                    "resume_scene_graph_dir": args.resume_scene_graph_dir,
                    "persistent_registry_path": args.persistent_registry_path,
                    "relocalization_state": relocalization_state,
                    "relocalization_attempts": relocalization_attempts,
                    "relocalization_collected_frames": len(relocalization_frames),
                    "relocalization_verify_successes": relocalization_verify_successes,
                    "relocalization_verify_attempts": relocalization_verify_attempts,
                    "relocalization_result": relocalization_result_payload,
                },
            }
            (output_dir / "live_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
            mark_stage("status_write")
            if args.save_every > 0 and (obs_id + 1) % args.save_every == 0:
                voxel_map.write_to_pickle(str(output_dir / "semantic_map_live.pkl"))
            mark_stage("periodic_pickle")
            timings["total_with_status_sec"] = round(float(time.perf_counter() - frame_start_perf), 6)
            frame_log["seconds"] = round(float(timings["total_with_status_sec"]), 3)
            with (output_dir / "timing_profile.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "obs_id": obs_id,
                            "timestamp": time.time(),
                            "timings": timings,
                            "ros_counts": snap["counts"],
                            "odom_counts": snap.get("odom_counts", {}),
                            "semantic_points": semantic_points,
                            "source_topics": {
                                "rgb": topics["rgb"],
                                "depth": topics["depth"],
                                "odom": odom_source_topic,
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            frontier_text = "frontier_goal=none"
            if frontier_recommendation:
                if frontier_recommendation.get("ok"):
                    goal = frontier_recommendation.get("goal_xyt", [None, None, None])
                    dist = frontier_recommendation.get("relative_goal_distance_m", None)
                    frontier_text = f"frontier_goal=({goal[0]:.2f},{goal[1]:.2f},{goal[2]:.2f}) dist={dist:.2f}m"
                else:
                    frontier_text = f"frontier_goal=fail:{frontier_recommendation.get('reason')}"
            timing_parts = {
                key: float(value)
                for key, value in timings.items()
                if key.endswith("_sec")
                and key not in {"total_sec", "total_with_status_sec"}
                and value is not None
            }
            bottleneck = max(timing_parts.items(), key=lambda item: item[1])[0].replace("_sec", "") if timing_parts else "none"
            print(
                f"[g1-map] keyframe={obs_id:04d} points={semantic_points} "
                f"explored={metrics['explored_cells']} frontier={metrics['frontier_cells']} "
                f"{frontier_text} "
                f"odom={odom_source_topic} depth_med={frame_log['depth_median_m']} "
                f"seconds={frame_log['seconds']} "
                f"timing=dream:{timings.get('dream_process_rgbd_sec', 0):.3f}s "
                f"rerun:{timings.get('rerun_sec', 0):.3f}s "
                f"dump:{timings.get('frame_dump_sec', 0):.3f}s "
                f"spin:{timings.get('spin_once_sec', 0):.3f}s "
                f"bottleneck={bottleneck}"
            )
            last_wall = now_wall
            last_pose = base_pose.copy()
            last_processed_sync_key = sync_key
            obs_id += 1
            new_keyframes += 1
            if stop_after_frame_reason:
                stopped_reason = stop_after_frame_reason
                print("[g1-map] stopped by OpenCV key.")
                break
            auto_should_stop, auto_reason = should_auto_stop(args, metrics, obs_id)
            if auto_should_stop:
                stopped_reason = auto_reason
                print("[g1-map] auto stop:", stopped_reason)
                break
            if args.max_frames > 0 and new_keyframes >= args.max_frames:
                stopped_reason = f"max_frames_reached:{args.max_frames}"
                break
    except KeyboardInterrupt:
        if stop_requested["value"]:
            stopped_reason = "ctrl_c_graceful_stop"
            print("[g1-map] interrupted by user; saving current map and running exit hooks.")
        else:
            stopped_reason = "keyboard_interrupt"
            print("[g1-map] interrupted; saving current map.")
    finally:
        if fqplanner_pose_stop is not None:
            fqplanner_pose_stop.set()
        if fqplanner_pose_thread is not None:
            fqplanner_pose_thread.join(timeout=2.0)
        if udp_odom_stop is not None:
            udp_odom_stop.set()
        if udp_odom_thread is not None:
            udp_odom_thread.join(timeout=1.0)
        if show_opencv:
            cv2.destroyAllWindows()
        if open3d_visualizer is not None:
            open3d_visualizer.close()
        node.destroy_node()
        rclpy.shutdown()

    for thread in auto_scene_graph_threads:
        if thread.is_alive():
            print("[g1-map] waiting for background auto scene graph to finish before finalizing...")
            thread.join()

    stop_requested["phase"] = "finalizing"
    try:
        print("[g1-map] finalizing: saving map, query results, and optional scene graph. Please wait.")
        points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
        if points is None:
            semantic_points = 0
            feature_dim = 0
            ply_points = 0
        else:
            semantic_points = int(points.shape[0])
            feature_dim = int(features.shape[-1]) if features is not None else 0
            ply_points = write_ply(
                output_dir / "semantic_memory_sample.ply",
                points.detach().cpu().numpy(),
                rgb_values.detach().cpu().numpy(),
                args.max_ply_points,
            )

        map_path = output_dir / "semantic_map.pkl"
        voxel_map.write_to_pickle(str(map_path))
        query_results = localize_queries(voxel_map, parse_queries(args.queries), args.use_owl_refine)
        (output_dir / "query_results.json").write_text(json.dumps(query_results, indent=2, ensure_ascii=False), encoding="utf-8")

        summary = {
            "output_dir": str(output_dir),
            "processed_keyframes": obs_id,
            "new_keyframes": new_keyframes,
            "stopped_reason": stopped_reason,
            "stop_mode": args.stop_mode,
            "semantic_points": semantic_points,
            "feature_dim": feature_dim,
            "ply_points": ply_points,
            "semantic_map_path": str(map_path),
            "semantic_memory_sample_ply": str(output_dir / "semantic_memory_sample.ply"),
            "query_results_path": str(output_dir / "query_results.json"),
            "live_status_path": str(output_dir / "live_status.json"),
            "latest_map_image": str(output_dir / "live_map_latest.png"),
            "latest_frontier_map_image": str(output_dir / "frontier_map_latest.png"),
            "latest_frontier_debug_image": str(output_dir / "frontier_debug_latest.png"),
            "latest_nav_map": latest_nav_map_artifacts,
            "latest_inspection_goal_queue": latest_inspection_goal_queue,
            "latest_active_navigation_goal": latest_active_navigation_goal,
            "auto_navigation_handoff": dict(auto_navigation_handoff_state),
            "auto_scene_graph": dict(auto_scene_graph_state),
            "auto_scene_graph_latest_path": str(output_dir / "auto_scene_graph_latest.json"),
            "inspection_goal_queue_latest_path": str(output_dir / "inspection_goal_queue_latest.json"),
            "navigation_goal_latest_path": str(output_dir / "navigation_goal_latest.json"),
            "frontier_latest_path": str(output_dir / "frontier_latest.json"),
            "frontier_recommendations_path": str(output_dir / "frontier_recommendations.jsonl"),
            "latest_frontier_recommendation": latest_frontier_recommendation,
            "stop_file": str(stop_file),
            "control_dir": str(control_dir),
            "global_stop_file": str(global_stop_file),
            "scene_graph_output_dir": str(scene_graph_base_dir),
            "fixed_reviewed_scene_graph": fixed_scene_graph,
            "aligned_pose": {
                "enabled": aligned_odom_publisher is not None,
                "topic": args.aligned_odom_output_topic or None,
                "samples": aligned_pose_samples,
                "status_path": str(aligned_pose_status_path),
            },
            "scene_graph": {"ok": False, "status": "pending"},
            "topics": topics,
            "allow_static_pose": args.allow_static_pose,
            "resume": {
                "enabled": bool(args.resume_map),
                "resume_map_path": None if resume_map_path is None else str(resume_map_path),
                "loaded_points": resume_loaded_points,
                "resume_next_obs_id": resume_next_obs_id,
                "pose_mode": args.resume_pose_mode,
                "pose_alignment_ready": resume_alignment_ready,
                "resume_current_map_xyt": args.resume_current_map_xyt,
                "map_from_odom": resume_pose_transform.astype(float).tolist(),
                "resume_scene_graph_dir": args.resume_scene_graph_dir,
                "persistent_registry_path": args.persistent_registry_path,
                "relocalization_state": relocalization_state,
                "relocalization_attempts": relocalization_attempts,
                "relocalization_collected_frames": len(relocalization_frames),
                "relocalization_verify_successes": relocalization_verify_successes,
                "relocalization_verify_attempts": relocalization_verify_attempts,
                "relocalization_result": relocalization_result_payload,
            },
            "mapping_metrics_path": str(output_dir / "mapping_metrics.jsonl"),
            "timing_profile_path": str(output_dir / "timing_profile.jsonl"),
            "latest_metrics": metrics_history[-1] if metrics_history else None,
            "frame_logs": frame_logs,
        }
        (output_dir / "run_summary_pre_scene_graph.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        scene_graph_result = None
        if args.build_scene_graph_on_exit and semantic_points > 0:
            try:
                scene_graph_result = build_scene_graph_snapshot_from_map(
                    args=args,
                    snapshot_map_path=map_path,
                    output_dir=output_dir,
                    scene_graph_dir=scene_graph_base_dir,
                    obs_id=obs_id,
                    reason="final",
                )
                latest_inspection_goal_queue = scene_graph_result.get("inspection_goal_queue", {})
                latest_active_navigation_goal = choose_active_navigation_goal(
                    output_dir=output_dir,
                    obs_id=obs_id,
                    frontier_recommendation=latest_frontier_recommendation,
                    inspection_goal_queue=latest_inspection_goal_queue,
                    reason="final_scene_graph_completed",
                )
            except KeyboardInterrupt:
                scene_graph_result = {"ok": False, "error": "keyboard_interrupt_during_scene_graph"}
                print("[g1-map] scene graph build interrupted by KeyboardInterrupt.", file=sys.stderr)
            except Exception as exc:
                scene_graph_result = {"ok": False, "error": repr(exc)}
                (output_dir / "scene_graph_error.json").write_text(
                    json.dumps(scene_graph_result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print("[g1-map] scene graph build failed:", repr(exc), file=sys.stderr)
        elif args.build_scene_graph_on_exit:
            scene_graph_result = {"ok": False, "error": "no_semantic_points_skip_scene_graph"}
            print("[g1-map] skip scene graph: no semantic points.")
        elif fixed_scene_graph is not None:
            scene_graph_result = {
                "ok": True,
                "status": "fixed_reviewed_coarse_graph_preserved",
                "source": fixed_scene_graph,
                "inspection_goal_queue": latest_inspection_goal_queue,
            }
        else:
            scene_graph_result = {
                "ok": False,
                "status": "disabled_not_requested",
                "hint": "Run tools/finalize_g1_live_mapping_run.py on this output_dir to build a scene graph.",
            }

        summary["scene_graph"] = scene_graph_result
        summary["latest_inspection_goal_queue"] = latest_inspection_goal_queue
        summary["latest_active_navigation_goal"] = latest_active_navigation_goal
        summary["auto_scene_graph"] = dict(auto_scene_graph_state)
        (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if paused_file.exists():
            paused_file.unlink()
        write_control_state(
            control_dir=control_dir,
            output_dir=output_dir,
            scene_graph_dir=scene_graph_base_dir,
            stop_file=stop_file,
            processed_keyframes=obs_id,
            state="finalized",
            message=f"stopped_reason={stopped_reason}",
        )
        print("[g1-map] done:", output_dir / "run_summary.json")
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
        signal.signal(signal.SIGTERM, previous_sigterm_handler)


if __name__ == "__main__":
    main()
