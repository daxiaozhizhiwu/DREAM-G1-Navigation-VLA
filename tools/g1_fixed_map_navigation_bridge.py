#!/usr/bin/env python3
"""Publish a reviewed fixed map, live relocalized pose, and inspection queue.

This is a high-level adapter only.  It publishes ``/perception_navigation/*``
for the fail-closed navigation gateway and never publishes cmd_vel, Token, Joy,
or robot joints.  The local operator emergency stop and enable heartbeat remain
authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in os.sys.path:
    os.sys.path.insert(0, str(SRC))

from dream.navigation.reviewed_viewpoints import (  # noqa: E402
    NAVIGATION_MAP_SCHEMA_VERSION,
    alignment_is_dispatch_approved,
    load_bundle,
    load_document,
)


DISPATCH_TOKEN = "ENABLE_FIXED_MAP_INSPECTION_DISPATCH"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def planar_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4, dtype=np.float64)
    result[:2, :2] = [[cosine, -sine], [sine, cosine]]
    result[:2, 3] = [x, y]
    return result


def load_reference_alignment(
    path: Path,
    *,
    navigation_map_sha256: str,
    navigation_map_sidecar_sha256: str,
    reviewed_bundle_sha256: str,
) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "dream/reviewed-navigation-map-alignment/v1":
        raise ValueError("unsupported reviewed/navigation map alignment schema")
    if not alignment_is_dispatch_approved(payload):
        raise ValueError(
            "reviewed/navigation map alignment has neither landmark review nor "
            "validated same-session frame provenance"
        )
    if str(payload.get("navigation_map_sha256") or "") != navigation_map_sha256:
        raise ValueError("alignment is bound to another navigation map")
    if (
        str(payload.get("navigation_map_sidecar_sha256") or "")
        != navigation_map_sidecar_sha256
    ):
        raise ValueError("alignment is bound to another navigation map sidecar")
    if str(payload.get("reviewed_bundle_sha256") or "") != reviewed_bundle_sha256:
        raise ValueError("alignment is bound to another reviewed bundle")
    matrix = payload.get("reviewed_map_T_navigation_map")
    if matrix is None:
        raise ValueError("alignment lacks reviewed_map_T_navigation_map")
    value = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(value).all():
        raise ValueError("reference alignment contains non-finite values")
    yaw = math.atan2(float(value[1, 0]), float(value[0, 0]))
    planar = planar_matrix(float(value[0, 3]), float(value[1, 3]), yaw)
    if not np.allclose(value, planar, atol=1.0e-3):
        raise ValueError("reference alignment is not gravity-aligned SE(2)")
    return planar


def relocalization_quality(
    path: Path,
    *,
    expected_alignment_sha256: str = "",
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("synthetic") is True or payload.get("not_connected_to_g1") is True:
        return {"ok": False, "confidence": 0.0, "reason": "synthetic_relocalization_rejected"}
    lidar_crosscheck = payload.get("lidar_occupancy_crosscheck") or {}
    if (
        lidar_crosscheck.get("required") is not True
        or lidar_crosscheck.get("ok") is not True
    ):
        return {"ok": False, "confidence": 0.0, "reason": "lidar_crosscheck_failed"}
    if expected_alignment_sha256 and (
        lidar_crosscheck.get("target_frame") != "navigation_map"
        or str(
            lidar_crosscheck.get(
                "target_from_reviewed_alignment_sha256"
            )
            or ""
        )
        != expected_alignment_sha256
    ):
        return {
            "ok": False,
            "confidence": 0.0,
            "reason": "lidar_crosscheck_alignment_mismatch",
        }
    state = str(payload.get("state") or "")
    history = payload.get("verify_history") or []
    successes = int(payload.get("verify_successes") or 0)
    if state != "committed" or successes < 5 or len(history) < 5:
        return {"ok": False, "confidence": 0.0, "reason": "relocalization_not_verified"}
    recent = history[-5:]
    if not all(isinstance(item, dict) and item.get("ok") is True for item in recent):
        return {"ok": False, "confidence": 0.0, "reason": "verification_history_failed"}
    max_translation = max(float((item.get("drift") or {}).get("translation_m") or 0.0) for item in recent)
    max_yaw = max(float((item.get("drift") or {}).get("yaw_deg") or 0.0) for item in recent)
    if max_translation > 0.10 or max_yaw > 3.0:
        return {"ok": False, "confidence": 0.0, "reason": "verification_drift_failed"}
    # This value is a contract confidence after hard gates, not a calibrated
    # probability.  The raw diagnostics remain in the result file.
    return {
        "ok": True,
        "confidence": 0.75,
        "reason": "five_frame_unique_spatially_supported_relocalization",
        "max_translation_drift_m": max_translation,
        "max_yaw_drift_deg": max_yaw,
    }


class FixedGrid:
    def __init__(self, yaml_path: Path, pgm_path: Path, robot_radius_m: float):
        metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        pixels = np.asarray(Image.open(pgm_path).convert("L"), dtype=np.uint8)
        self.resolution = float(metadata["resolution"])
        self.origin = [float(value) for value in metadata["origin"]]
        if self.resolution <= 0.0 or len(self.origin) != 3:
            raise ValueError("invalid fixed-map resolution/origin")
        if abs(self.origin[2]) > 1.0e-6:
            raise ValueError("rotated OccupancyGrid origins are not supported")
        self.mode = str(metadata.get("mode") or "trinary")
        if self.mode != "trinary":
            raise ValueError("fixed-map bridge currently requires mode=trinary")
        self.negate = int(metadata.get("negate", 0))
        self.occupied_thresh = float(metadata.get("occupied_thresh", 0.65))
        self.free_thresh = float(metadata.get("free_thresh", 0.196))
        probability = pixels.astype(np.float32) / 255.0
        if self.negate == 0:
            probability = 1.0 - probability
        self.occupancy = np.full(pixels.shape, -1, dtype=np.int8)
        self.occupancy[probability > self.occupied_thresh] = 100
        self.occupancy[probability < self.free_thresh] = 0
        # g1pilot/Nav2 saves unknown as the PGM sentinel 205 while using the
        # newer free_thresh=0.25. Pure thresholding would classify 205 as
        # free (occupancy probability ~=0.196); preserve it explicitly.
        if self.negate == 0:
            self.occupancy[pixels == 205] = -1
        free = (self.occupancy == 0).astype(np.uint8)
        clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        cells = max(1, int(math.ceil(float(robot_radius_m) / self.resolution)))
        self.safe = (free > 0) & (clearance >= float(cells))

    @property
    def height(self) -> int:
        return int(self.occupancy.shape[0])

    @property
    def width(self) -> int:
        return int(self.occupancy.shape[1])

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(math.floor((x - self.origin[0]) / self.resolution))
        row_bottom = int(math.floor((y - self.origin[1]) / self.resolution))
        row = self.height - 1 - row_bottom
        if 0 <= row < self.height and 0 <= col < self.width:
            return row, col
        return None

    def path_exists(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> bool:
        start = self.cell(*start_xy)
        goal = self.cell(*goal_xy)
        if start is None or goal is None or not self.safe[start] or not self.safe[goal]:
            return False
        queue: deque[tuple[int, int]] = deque([start])
        visited = np.zeros(self.safe.shape, dtype=bool)
        visited[start] = True
        while queue:
            row, col = queue.popleft()
            if (row, col) == goal:
                return True
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = row + dr, col + dc
                if not (0 <= nr < self.height and 0 <= nc < self.width):
                    continue
                if visited[nr, nc] or not self.safe[nr, nc]:
                    continue
                if dr and dc and (not self.safe[row, nc] or not self.safe[nr, col]):
                    continue
                visited[nr, nc] = True
                queue.append((nr, nc))
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-yaml", required=True)
    parser.add_argument("--map-pgm", default="")
    parser.add_argument("--map-id", default="")
    parser.add_argument("--reviewed-viewpoints", required=True)
    parser.add_argument("--reference-alignment", required=True)
    parser.add_argument("--relocalization-result", required=True)
    parser.add_argument("--reviewed-pose-topic", default="/g1_reviewed/localization/pose_fixed")
    parser.add_argument("--localization-session-id", required=True)
    parser.add_argument("--dispatch-enable-file", required=True)
    parser.add_argument("--status-output", required=True)
    parser.add_argument(
        "--inspection-goal-output",
        default="",
        help="Optional reviewed-frame goal JSON consumed by DREAM fine inspection.",
    )
    parser.add_argument(
        "--inspection-history",
        default="",
        help="Fine-inspection history JSONL; next navigation goal waits for completion.",
    )
    parser.add_argument(
        "--inspection-hold-status",
        default="",
        help="Fine-inspection HOLD JSON; navigation is cancelled before pose initialization.",
    )
    parser.add_argument("--robot-radius-m", type=float, default=0.30)
    parser.add_argument("--pose-timeout-sec", type=float, default=0.50)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument(
        "--maximum-goals",
        type=int,
        default=0,
        help="Limit this run to the first N reviewed goals; 0 keeps the full queue.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate frozen assets and the relocalization contract without creating ROS entities.",
    )
    return parser.parse_args()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def inspection_completion_count(path: Path | None, object_id: str) -> int:
    if path is None or not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            item.get("event") == "inspection_completed"
            and str(item.get("target_object_id") or "") == object_id
        ):
            count += 1
    return count


def main() -> None:
    args = parse_args()
    domain_id = int(os.environ.get("ROS_DOMAIN_ID", "0"))
    isolated_smoke = (
        os.environ.get("G1_FIXED_BRIDGE_ISOLATED_SMOKE", "")
        == "ISOLATED_NO_ROBOT_TRANSPORT"
    )
    if domain_id != 50 and not isolated_smoke:
        raise RuntimeError("live fixed-map bridge requires ROS_DOMAIN_ID=50")
    if isolated_smoke and domain_id == 50:
        raise RuntimeError("isolated smoke acknowledgement is forbidden on robot domain 50")
    dispatch_path = Path(args.dispatch_enable_file).expanduser().resolve()
    if dispatch_path.exists():
        raise RuntimeError("dispatch file must be absent at startup")
    inspection_goal_path = (
        Path(args.inspection_goal_output).expanduser().resolve()
        if args.inspection_goal_output
        else None
    )
    inspection_history_path = (
        Path(args.inspection_history).expanduser().resolve()
        if args.inspection_history
        else None
    )
    inspection_hold_path = (
        Path(args.inspection_hold_status).expanduser().resolve()
        if args.inspection_hold_status
        else None
    )
    inspection_paths = (
        inspection_goal_path,
        inspection_history_path,
        inspection_hold_path,
    )
    if any(path is None for path in inspection_paths) and not all(
        path is None for path in inspection_paths
    ):
        raise RuntimeError(
            "inspection goal, history, and hold paths must be provided together"
        )
    yaml_path = Path(args.map_yaml).expanduser().resolve()
    map_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    pgm_path = (
        Path(args.map_pgm).expanduser().resolve()
        if args.map_pgm
        else (yaml_path.parent / str(map_yaml["image"])).resolve()
    )
    digest = sha256_file(pgm_path)
    _, viewpoints = load_document(
        args.reviewed_viewpoints, require_operator_reviewed=True
    )
    if viewpoints.get("schema_version") != NAVIGATION_MAP_SCHEMA_VERSION:
        raise RuntimeError("fixed navigation requires v2 navigation-map viewpoints")
    contract = viewpoints.get("navigation_map") or {}
    if str(contract.get("content_sha256") or "") != digest:
        raise RuntimeError("reviewed viewpoints are bound to another map raster")
    if abs(float(contract.get("resolution_m") or 0.0) - float(map_yaml["resolution"])) > 1e-9:
        raise RuntimeError("reviewed viewpoints map resolution mismatch")
    if not np.allclose(
        np.asarray(contract.get("origin") or [], dtype=np.float64),
        np.asarray(map_yaml["origin"], dtype=np.float64),
        atol=1e-8,
    ):
        raise RuntimeError("reviewed viewpoints map origin mismatch")
    for key, default, cast in (
        ("mode", "trinary", str),
        ("negate", 0, int),
        ("occupied_thresh", 0.65, float),
        ("free_thresh", 0.196, float),
    ):
        expected = cast(contract.get(key, default))
        actual = cast(map_yaml.get(key, default))
        if isinstance(expected, float):
            matched = abs(expected - actual) <= 1.0e-9
        else:
            matched = expected == actual
        if not matched:
            raise RuntimeError(f"reviewed viewpoints map {key} mismatch")
    g1map_path = yaml_path.with_suffix(".g1map.json")
    if not g1map_path.is_file():
        raise RuntimeError("fixed navigation map lacks the required .g1map.json sidecar")
    g1map = json.loads(g1map_path.read_text(encoding="utf-8"))
    if g1map.get("format") != "g1pilot-editable-map-v1":
        raise RuntimeError("unsupported fixed navigation .g1map.json format")
    anchor = [float(value) for value in (g1map.get("anchor_pose") or [])]
    if len(anchor) != 3 or not all(math.isfinite(value) for value in anchor):
        raise RuntimeError("fixed navigation .g1map.json anchor_pose is invalid")
    if str(contract.get("g1map_sha256") or "") != sha256_file(g1map_path):
        raise RuntimeError("reviewed viewpoints are bound to another .g1map sidecar")
    if str(contract.get("g1map_format") or "") != str(g1map.get("format") or ""):
        raise RuntimeError("reviewed viewpoints .g1map format mismatch")
    if not np.allclose(
        np.asarray(contract.get("g1map_anchor_pose") or [], dtype=np.float64),
        np.asarray(anchor, dtype=np.float64),
        atol=1.0e-8,
    ):
        raise RuntimeError("reviewed viewpoints .g1map anchor mismatch")
    contract_map_id = str(contract.get("map_id") or "").strip()
    if args.map_id and contract_map_id and args.map_id != contract_map_id:
        raise RuntimeError("requested map_id differs from reviewed viewpoint contract")
    map_id = args.map_id or contract_map_id or f"fixed-{digest[:16]}"
    bundle_path, _ = load_bundle(str(viewpoints.get("bundle_path") or ""))
    reviewed_bundle_sha256 = sha256_file(bundle_path)
    if reviewed_bundle_sha256 != str(viewpoints.get("bundle_sha256") or ""):
        raise RuntimeError("reviewed scene bundle changed after viewpoint review")
    queue = [
        {**item, "object_id": object_id}
        for object_id in ("table_1", "table_2")
        for item in (viewpoints.get("viewpoints") or {}).get(object_id, [])
    ]
    if not queue:
        raise RuntimeError("reviewed inspection queue is empty")
    if int(args.maximum_goals) < 0:
        raise RuntimeError("maximum-goals must be non-negative")
    if int(args.maximum_goals) > 0:
        queue = queue[: int(args.maximum_goals)]
    alignment_path = Path(args.reference_alignment).expanduser().resolve()
    reviewed_from_navigation = load_reference_alignment(
        alignment_path,
        navigation_map_sha256=digest,
        navigation_map_sidecar_sha256=sha256_file(g1map_path),
        reviewed_bundle_sha256=reviewed_bundle_sha256,
    )
    navigation_from_reviewed = np.linalg.inv(reviewed_from_navigation)
    quality = relocalization_quality(
        Path(args.relocalization_result).expanduser().resolve(),
        expected_alignment_sha256=sha256_file(alignment_path),
    )
    if quality.get("ok") is not True:
        raise RuntimeError(f"current relocalization rejected: {quality}")
    grid = FixedGrid(yaml_path, pgm_path, args.robot_radius_m)
    unsafe_goals: list[str] = []
    for item in queue:
        goal = item.get("navigation_goal_xyt") or []
        cell = grid.cell(float(goal[0]), float(goal[1]))
        if cell is None or not bool(grid.safe[cell]):
            unsafe_goals.append(str(item.get("viewpoint_id") or "unknown"))
    if unsafe_goals:
        raise RuntimeError(
            "reviewed goals are outside the inflated known-free map: "
            + ", ".join(unsafe_goals)
        )
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "preflight_only_no_ros_no_motion",
                    "map_id": map_id,
                    "map_sha256": digest,
                    "sidecar_sha256": sha256_file(g1map_path),
                    "alignment_sha256": sha256_file(alignment_path),
                    "reviewed_bundle_sha256": reviewed_bundle_sha256,
                    "goal_count": len(queue),
                    "relocalization": quality,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    import rclpy
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float32, String

    rclpy.init()
    node = rclpy.create_node("g1_fixed_map_inspection_bridge")
    reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    latest_pose = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    transient = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    publishers = {
        "map_id": node.create_publisher(String, "/perception_navigation/map_id", transient),
        "map": node.create_publisher(OccupancyGrid, "/perception_navigation/map", transient),
        "session": node.create_publisher(String, "/perception_navigation/localization_session_id", transient),
        "pose": node.create_publisher(PoseWithCovarianceStamped, "/perception_navigation/pose", reliable),
        "confidence": node.create_publisher(Float32, "/perception_navigation/confidence", reliable),
        "heartbeat": node.create_publisher(Bool, "/perception_navigation/heartbeat", reliable),
        "goal": node.create_publisher(PoseStamped, "/perception_navigation/goal", reliable),
        "cancel": node.create_publisher(Bool, "/perception_navigation/cancel", reliable),
    }
    state: dict[str, Any] = {
        "reviewed_pose": None,
        "pose_received_monotonic": 0.0,
        "pose_source_stamp_sec": 0.0,
        "gateway_ready": False,
        "gateway_status": "",
        "gateway_status_payload": {},
        "queue_index": 0,
        "goal_active": False,
        "goal_false_seen": False,
        "goal_reached_waiting_inspection": False,
        "active_object_id": "",
        "inspection_count_before_goal": 0,
        "goals_completed": 0,
        "last_rejection": "",
        "dispatch_authorized": False,
        "dispatch_file_was_absent": True,
        "active_navigation_goal_xy": None,
        "last_route_check_monotonic": 0.0,
    }

    def pose_callback(message: Odometry) -> None:
        if str(message.header.frame_id or "") != "map":
            state["last_rejection"] = "reviewed_pose_frame_must_be_map"
            return
        q = message.pose.pose.orientation
        reviewed_pose = planar_matrix(
            float(message.pose.pose.position.x),
            float(message.pose.pose.position.y),
            yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w)),
        )
        state["reviewed_pose"] = reviewed_pose
        state["pose_received_monotonic"] = time.monotonic()
        state["pose_source_stamp_sec"] = (
            float(message.header.stamp.sec)
            + float(message.header.stamp.nanosec) * 1.0e-9
        )

    def ready_callback(message: Bool) -> None:
        state["gateway_ready"] = bool(message.data)

    def status_callback(message: String) -> None:
        state["gateway_status"] = str(message.data)
        try:
            payload = json.loads(message.data)
        except (TypeError, json.JSONDecodeError):
            payload = {}
        state["gateway_status_payload"] = (
            payload if isinstance(payload, dict) else {}
        )

    def reached_callback(message: Bool) -> None:
        if not state["goal_active"]:
            return
        if not bool(message.data):
            state["goal_false_seen"] = True
            return
        if state["goal_false_seen"]:
            if inspection_history_path is None:
                state["goal_active"] = False
                state["active_navigation_goal_xy"] = None
                state["queue_index"] += 1
                state["goals_completed"] += 1
            else:
                state["goal_active"] = False
                state["active_navigation_goal_xy"] = None
                state["goal_reached_waiting_inspection"] = True

    # Position is a sampled state, not an event log.  A depth-10 queue can
    # remain about one second behind a 10 Hz source when this loop also serves
    # gateway callbacks; keeping only the latest pose preserves the freshness
    # contract and avoids replaying stale robot states.
    node.create_subscription(Odometry, args.reviewed_pose_topic, pose_callback, latest_pose)
    node.create_subscription(Bool, "/perception_navigation/ready", ready_callback, transient)
    node.create_subscription(String, "/perception_navigation/status", status_callback, reliable)
    node.create_subscription(Bool, "/perception_navigation/goal_reached", reached_callback, reliable)

    map_message = OccupancyGrid()
    map_message.header.frame_id = "map"
    map_message.info.resolution = float(grid.resolution)
    map_message.info.width = int(grid.width)
    map_message.info.height = int(grid.height)
    map_message.info.origin.position.x = float(grid.origin[0])
    map_message.info.origin.position.y = float(grid.origin[1])
    map_message.info.origin.orientation.z = math.sin(float(grid.origin[2]) * 0.5)
    map_message.info.origin.orientation.w = math.cos(float(grid.origin[2]) * 0.5)
    map_message.data = grid.occupancy[::-1].reshape(-1).astype(int).tolist()

    period = 1.0 / max(1.0, float(args.rate_hz))
    last_map_id_publish = 0.0
    last_map_publish = 0.0
    last_session_publish = 0.0
    last_status_write = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=min(0.02, period))
            now = time.monotonic()
            stamp = node.get_clock().now().to_msg()
            ros_now = float(stamp.sec) + float(stamp.nanosec) * 1.0e-9
            source_age = ros_now - float(state["pose_source_stamp_sec"])
            pose_fresh = (
                state["reviewed_pose"] is not None
                and now - float(state["pose_received_monotonic"])
                <= float(args.pose_timeout_sec)
                and -0.10 <= source_age <= float(args.pose_timeout_sec)
            )
            gateway_payload = state["gateway_status_payload"]
            gateway_map_id_confirmed = gateway_payload.get("map_id") == map_id
            gateway_map_received = bool(
                gateway_map_id_confirmed
                and gateway_payload.get("map_received") is True
            )
            map_contract_confirmed = bool(
                gateway_map_received
                and gateway_payload.get("localization_session_id")
                == args.localization_session_id
            )
            if not gateway_map_id_confirmed and now - last_map_id_publish >= 2.0:
                publishers["map_id"].publish(String(data=map_id))
                last_map_id_publish = now
            if (
                gateway_map_id_confirmed
                and not gateway_map_received
                and now - last_map_publish >= 5.0
            ):
                map_message.header.stamp = stamp
                if last_map_publish == 0.0:
                    map_message.info.map_load_time = stamp
                publishers["map"].publish(map_message)
                last_map_publish = now
            if (
                gateway_map_received
                and gateway_payload.get("localization_session_id")
                != args.localization_session_id
                and now - last_session_publish >= 2.0
            ):
                publishers["session"].publish(
                    String(data=args.localization_session_id)
                )
                last_session_publish = now
            navigation_pose = None
            if pose_fresh:
                navigation_pose = navigation_from_reviewed @ state["reviewed_pose"]
                message = PoseWithCovarianceStamped()
                message.header.frame_id = "map"
                message.header.stamp = stamp
                yaw = math.atan2(float(navigation_pose[1, 0]), float(navigation_pose[0, 0]))
                message.pose.pose.position.x = float(navigation_pose[0, 3])
                message.pose.pose.position.y = float(navigation_pose[1, 3])
                message.pose.pose.orientation.z = math.sin(yaw * 0.5)
                message.pose.pose.orientation.w = math.cos(yaw * 0.5)
                message.pose.covariance[0] = 0.01
                message.pose.covariance[7] = 0.01
                message.pose.covariance[35] = math.radians(3.0) ** 2
                publishers["pose"].publish(message)
            publishers["confidence"].publish(Float32(data=float(quality["confidence"])))
            publishers["heartbeat"].publish(Bool(data=bool(pose_fresh)))

            hold_required = False
            if inspection_hold_path is not None and inspection_hold_path.is_file():
                try:
                    hold_required = (
                        json.loads(
                            inspection_hold_path.read_text(encoding="utf-8")
                        ).get("hold_position_required")
                        is True
                    )
                except (OSError, json.JSONDecodeError):
                    hold_required = False
            if state["goal_active"] and hold_required:
                publishers["cancel"].publish(Bool(data=True))
                state["goal_active"] = False
                state["active_navigation_goal_xy"] = None
                state["goal_reached_waiting_inspection"] = True
                state["last_rejection"] = ""

            if state["goal_active"] and inspection_history_path is not None:
                completed_while_goal_active = inspection_completion_count(
                    inspection_history_path,
                    str(state["active_object_id"]),
                )
                if completed_while_goal_active > int(
                    state["inspection_count_before_goal"]
                ):
                    publishers["cancel"].publish(Bool(data=True))
                    state["goal_active"] = False
                    state["active_navigation_goal_xy"] = None
                    state["goal_reached_waiting_inspection"] = True

            if state["goal_reached_waiting_inspection"]:
                completed = inspection_completion_count(
                    inspection_history_path,
                    str(state["active_object_id"]),
                )
                if completed > int(state["inspection_count_before_goal"]):
                    state["goal_active"] = False
                    state["active_navigation_goal_xy"] = None
                    state["goal_reached_waiting_inspection"] = False
                    state["queue_index"] += 1
                    state["goals_completed"] += 1

            dispatch_token_valid = False
            if dispatch_path.is_file():
                dispatch_token_valid = (
                    dispatch_path.read_text(encoding="utf-8").strip()
                    == DISPATCH_TOKEN
                )
                if dispatch_token_valid and state["dispatch_file_was_absent"]:
                    state["dispatch_authorized"] = True
                    state["dispatch_file_was_absent"] = False
            else:
                state["dispatch_authorized"] = False
                state["dispatch_file_was_absent"] = True
            if state["goal_active"] and (
                not pose_fresh or not state["gateway_ready"]
            ):
                publishers["cancel"].publish(Bool(data=True))
                state["goal_active"] = False
                state["active_navigation_goal_xy"] = None
                state["goal_reached_waiting_inspection"] = False
                state["dispatch_authorized"] = False
                state["dispatch_file_was_absent"] = False
                state["last_rejection"] = (
                    "active_goal_cancelled_remove_and_recreate_dispatch_gate"
                )
            if (
                state["goal_active"]
                and pose_fresh
                and navigation_pose is not None
                and state["active_navigation_goal_xy"] is not None
                and now - float(state["last_route_check_monotonic"]) >= 0.5
            ):
                state["last_route_check_monotonic"] = now
                route_ok = grid.path_exists(
                    (float(navigation_pose[0, 3]), float(navigation_pose[1, 3])),
                    tuple(state["active_navigation_goal_xy"]),
                )
                if not route_ok:
                    publishers["cancel"].publish(Bool(data=True))
                    state["goal_active"] = False
                    state["active_navigation_goal_xy"] = None
                    state["dispatch_authorized"] = False
                    state["dispatch_file_was_absent"] = False
                    state["last_rejection"] = (
                        "active_route_invalid_remove_and_recreate_dispatch_gate"
                    )
            dispatch_enabled = bool(
                dispatch_token_valid and state["dispatch_authorized"]
            )
            if (
                dispatch_enabled
                and state["gateway_ready"]
                and pose_fresh
                and not state["goal_active"]
                and not state["goal_reached_waiting_inspection"]
                and int(state["queue_index"]) < len(queue)
            ):
                item = queue[int(state["queue_index"])]
                goal_xyt = [float(value) for value in item["navigation_goal_xyt"]]
                if not grid.path_exists(
                    (float(navigation_pose[0, 3]), float(navigation_pose[1, 3])),
                    (goal_xyt[0], goal_xyt[1]),
                ):
                    state["last_rejection"] = "no_current_safe_path_to_next_reviewed_goal"
                    publishers["cancel"].publish(Bool(data=True))
                else:
                    object_id = str(item.get("object_id") or "")
                    reviewed_goal = reviewed_from_navigation @ planar_matrix(
                        goal_xyt[0], goal_xyt[1], goal_xyt[2]
                    )
                    reviewed_goal_xyt = [
                        float(reviewed_goal[0, 3]),
                        float(reviewed_goal[1, 3]),
                        math.atan2(float(reviewed_goal[1, 0]), float(reviewed_goal[0, 0])),
                    ]
                    goal = PoseStamped()
                    goal.header.frame_id = "map"
                    goal.header.stamp = stamp
                    goal.pose.position.x = goal_xyt[0]
                    goal.pose.position.y = goal_xyt[1]
                    goal.pose.orientation.z = math.sin(goal_xyt[2] * 0.5)
                    goal.pose.orientation.w = math.cos(goal_xyt[2] * 0.5)
                    publishers["goal"].publish(goal)
                    if inspection_goal_path is not None:
                        atomic_json(
                            inspection_goal_path,
                            {
                                "ok": True,
                                "mode": "inspect_support_object",
                                "priority": 100,
                                "goal_frame_id": "reviewed_map",
                                "goal_xyt": reviewed_goal_xyt,
                                "goal_yaw_deg": math.degrees(reviewed_goal_xyt[2]),
                                "target_object": {
                                    "object_id": object_id,
                                    "class_name": "table",
                                    "state": "active",
                                },
                                "viewpoint_id": str(item.get("viewpoint_id") or ""),
                                "navigation_goal_xyt": goal_xyt,
                                "source": "operator_reviewed_fixed_navigation_map_queue",
                            },
                        )
                    state["goal_active"] = True
                    state["active_navigation_goal_xy"] = [
                        goal_xyt[0], goal_xyt[1]
                    ]
                    state["last_route_check_monotonic"] = now
                    state["goal_false_seen"] = False
                    state["goal_reached_waiting_inspection"] = False
                    state["active_object_id"] = object_id
                    state["inspection_count_before_goal"] = inspection_completion_count(
                        inspection_history_path, object_id
                    )
                    state["last_rejection"] = ""
            if now - last_status_write >= 0.5:
                atomic_json(
                    Path(args.status_output).expanduser().resolve(),
                    {
                        "map_id": map_id,
                        "map_sha256": digest,
                        "localization_session_id": args.localization_session_id,
                        "pose_fresh": pose_fresh,
                        "pose_source_age_sec": source_age,
                        "relocalization_quality": quality,
                        "gateway_ready": state["gateway_ready"],
                        "gateway_status": state["gateway_status"],
                        "gateway_status_payload": gateway_payload,
                        "map_contract_confirmed": map_contract_confirmed,
                        "dispatch_enabled": dispatch_enabled,
                        "dispatch_rearm_required": bool(
                            dispatch_token_valid and not state["dispatch_authorized"]
                        ),
                        "queue_index": state["queue_index"],
                        "queue_size": len(queue),
                        "goal_active": state["goal_active"],
                        "goal_reached_waiting_inspection": state[
                            "goal_reached_waiting_inspection"
                        ],
                        "inspection_hold_required": hold_required,
                        "active_object_id": state["active_object_id"],
                        "goals_completed": state["goals_completed"],
                        "last_rejection": state["last_rejection"],
                        "motion_publisher_owned_by_bridge": False,
                    },
                )
                last_status_write = now
            time.sleep(max(0.0, period - 0.02))
    finally:
        publishers["cancel"].publish(Bool(data=True))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
