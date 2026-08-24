#!/usr/bin/env python3
"""Project reviewed inspection tasks into a FAST-LIO session navigation map.

Default ``contract-only`` mode has no ROS imports and cannot publish anything.
``live-api`` publishes only the official ``/perception_navigation/*`` high
level interface and is separately armed.  ``isolated-dds-test`` is reserved
for a non-robot ROS domain used to exercise the unmodified navigation gateway
and planner without nav2point, Token, SONIC, or a G1 connection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.session_branch import (  # noqa: E402
    SessionGrid,
    build_session_navigation_contract,
)


LIVE_ACK = "OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY"
ISOLATED_ACK = "ISOLATED_NO_G1_NO_NAV2POINT"
FORBIDDEN_TOPICS = (
    "/cmd_vel",
    "/g1pilot/cmd_vel",
    "/g1pilot/goal",
    "/g1pilot/cancel",
    "/g1pilot/auto_enable",
    "/g1pilot/emergency_stop",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--lidar-map-yaml", required=True)
    parser.add_argument("--lidar-map-pgm", default="")
    parser.add_argument("--lidar-map-json", required=True)
    parser.add_argument("--relocalization-result", required=True)
    parser.add_argument("--keepouts", default="")
    parser.add_argument("--reviewed-viewpoints", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--consumer-output-dir",
        default="",
        help="Optional live semantic run directory receiving a reviewed-frame arrival goal.",
    )
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--object-order", default="table_1,table_2")
    parser.add_argument("--table-1-views", type=int, default=1)
    parser.add_argument("--table-2-views", type=int, default=1)
    parser.add_argument("--robot-radius-m", type=float, default=0.50)
    parser.add_argument("--min-standoff-m", type=float, default=0.75)
    parser.add_argument("--max-standoff-m", type=float, default=1.40)
    parser.add_argument("--minimum-view-separation-deg", type=float, default=55.0)
    parser.add_argument("--maximum-map-snapshot-age-sec", type=float, default=3.0)
    parser.add_argument(
        "--require-reviewed-keepouts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--transport-mode",
        choices=("contract-only", "isolated-dds-test", "live-api"),
        default="contract-only",
    )
    parser.add_argument("--duration-sec", type=float, default=30.0)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--watch-interval-sec", type=float, default=1.0)
    parser.add_argument("--publish-rate-hz", type=float, default=10.0)
    parser.add_argument(
        "--static-map-publish-rate-hz",
        type=float,
        default=1.0,
        help="Low-rate refresh for transient-local map/session contract data.",
    )
    parser.add_argument("--goal-ready-timeout-sec", type=float, default=15.0)
    parser.add_argument(
        "--contract-ready-timeout-sec",
        type=float,
        default=0.0,
        help=(
            "Wait for a growing live map to satisfy geometry gates before creating "
            "the immutable mission snapshot; no ROS publisher exists while waiting."
        ),
    )
    parser.add_argument(
        "--goal-ready-stable-sec",
        type=float,
        default=0.75,
        help="Require continuous gateway readiness before the one-shot goal publish.",
    )
    parser.add_argument("--require-path", action="store_true")
    parser.add_argument("--publish-isolated-safety-fixture", action="store_true")
    parser.add_argument("--dispatch-enable-file", default="")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _consumer_selected_goal(
    consumer_dir: Path, contract: dict[str, Any]
) -> dict[str, Any] | None:
    visited_path = consumer_dir / "inspection_visited_ids.txt"
    visited = {
        line.strip().lower()
        for line in visited_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    } if visited_path.is_file() else set()
    completed: dict[str, set[str]] = {}
    progress_path = consumer_dir / "inspection_multiview_progress.json"
    if progress_path.is_file():
        try:
            progress = read_json(progress_path)
            for object_id, item in (progress.get("fixtures") or {}).items():
                if isinstance(item, dict):
                    completed[str(object_id)] = {
                        str(value)
                        for value in item.get("completed_viewpoint_ids") or []
                    }
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    queue = (contract.get("inspection_queue") or {}).get("queue") or []
    for item in queue:
        if not isinstance(item, dict):
            continue
        object_id = str(item.get("object_id") or "")
        viewpoint_id = str(item.get("viewpoint_id") or "")
        if object_id.lower() in visited:
            continue
        if viewpoint_id and viewpoint_id in completed.get(object_id, set()):
            continue
        return item
    return None


def sync_consumer_goal(
    args: argparse.Namespace, contract: dict[str, Any]
) -> dict[str, Any] | None:
    if not args.consumer_output_dir:
        selected = (contract.get("inspection_queue") or {}).get("selected")
        return selected if isinstance(selected, dict) else None
    consumer = Path(args.consumer_output_dir).expanduser().resolve()
    consumer.mkdir(parents=True, exist_ok=True)
    selected = _consumer_selected_goal(consumer, contract)
    queue = (contract.get("inspection_queue") or {}).get("queue") or []
    consumer_queue = [
        {
            **item,
            "navigation_session_goal_xyt": item.get("goal_xyt"),
            "goal_xyt": item.get("reviewed_goal_xyt"),
            "goal_frame_id": "reviewed_map",
        }
        for item in queue
        if isinstance(item, dict)
    ]
    consumer_selected = next(
        (
            item
            for item in consumer_queue
            if selected is not None
            and item.get("viewpoint_id") == selected.get("viewpoint_id")
        ),
        None,
    )
    atomic_json(
        consumer / "session_navigation_queue_latest.json",
        {
            "schema_version": "dream/reviewed-session-navigation-consumer-queue/v1",
            "map_id": contract["map_id"],
            "localization_session_id": contract["localization_session_id"],
            "selected": consumer_selected,
            "queue": consumer_queue,
            "blocked_objects": (contract.get("inspection_queue") or {}).get(
                "blocked_objects"
            )
            or [],
            "motion_command_published": False,
        },
    )
    if selected is None:
        goal = {
            "schema_version": "dream/reviewed-session-navigation-consumer-goal/v1",
            "ok": False,
            "mode": "idle_no_session_navigation_goal",
            "goal_xyt": None,
            "navigation_session_goal_xyt": None,
            "source": "reviewed_fast_lio_session_navigation_branch",
        }
    else:
        goal = {
            "schema_version": "dream/reviewed-session-navigation-consumer-goal/v1",
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "goal_xyt": selected["reviewed_goal_xyt"],
            "goal_frame_id": "reviewed_map",
            "navigation_session_goal_xyt": selected["goal_xyt"],
            "navigation_session_frame_id": "map",
            "map_id": contract["map_id"],
            "localization_session_id": contract["localization_session_id"],
            "target_object": {
                "object_id": selected["object_id"],
                "class_name": selected["class_name"],
            },
            "multiview_inspection": selected.get("multiview_inspection"),
            "selected_session_queue_item": selected,
            "source": "reviewed_fast_lio_session_navigation_branch",
            "motion_command_published": False,
        }
    atomic_json(consumer / "session_navigation_goal_latest.json", goal)
    return selected


def read_live_session_pose(args: argparse.Namespace) -> tuple[list[float], dict[str, Any]]:
    """Read only the live FAST-LIO pose while the mission map stays frozen."""

    metadata_path = Path(args.lidar_map_json).expanduser().resolve()
    metadata = read_json(metadata_path)
    synthetic = metadata.get("synthetic") is True
    local_age = max(0.0, time.time() - metadata_path.stat().st_mtime)
    maximum_snapshot_age = max(3.0, 3.0 * float(args.watch_interval_sec))
    if not synthetic and local_age > maximum_snapshot_age:
        raise RuntimeError(
            f"live FAST-LIO pose metadata is stale ({local_age:.3f}s)"
        )
    if metadata.get("pose_valid") is not True:
        raise RuntimeError(
            "live FAST-LIO pose is invalid: "
            + str(metadata.get("pose_validation_reason") or "unknown")
        )
    pose_age = metadata.get("pose_age_sec")
    if not synthetic:
        if pose_age is None or not math.isfinite(float(pose_age)):
            raise RuntimeError("live FAST-LIO metadata has no finite pose_age_sec")
        if not 0.0 <= float(pose_age) <= 0.50:
            raise RuntimeError(
                f"live FAST-LIO source pose is stale ({float(pose_age):.3f}s)"
            )
    robot_xyt = metadata.get("robot_xyt")
    if not isinstance(robot_xyt, list) or len(robot_xyt) < 3:
        raise RuntimeError("live FAST-LIO metadata has no robot_xyt")
    pose = [float(value) for value in robot_xyt[:3]]
    if not all(math.isfinite(value) for value in pose):
        raise RuntimeError("live FAST-LIO robot_xyt contains a non-finite value")
    return pose, {
        "metadata": str(metadata_path),
        "local_snapshot_age_sec": local_age,
        "source_pose_age_sec": pose_age,
        "synthetic_fixture_exempt": synthetic,
        "ok": True,
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    contract = build_session_navigation_contract(
        bundle_path=args.bundle,
        lidar_yaml_path=args.lidar_map_yaml,
        lidar_pgm_path=args.lidar_map_pgm,
        lidar_metadata_path=args.lidar_map_json,
        relocalization_path=args.relocalization_result,
        output_dir=args.output_dir,
        session_id=args.session_id,
        keepouts_path=args.keepouts,
        reviewed_viewpoints_path=args.reviewed_viewpoints,
        object_order=[item.strip() for item in args.object_order.split(",") if item.strip()],
        object_view_counts={
            "table_1": max(1, args.table_1_views),
            "table_2": max(1, args.table_2_views),
        },
        robot_radius_m=args.robot_radius_m,
        min_standoff_m=args.min_standoff_m,
        max_standoff_m=args.max_standoff_m,
        minimum_view_separation_deg=args.minimum_view_separation_deg,
        require_reviewed_keepouts=args.require_reviewed_keepouts,
        maximum_snapshot_age_sec=args.maximum_map_snapshot_age_sec,
    )
    sync_consumer_goal(args, contract)
    return contract


def validate_transport(args: argparse.Namespace, contract: dict[str, Any]) -> None:
    if args.transport_mode == "contract-only":
        return
    domain_text = os.environ.get("ROS_DOMAIN_ID", "0").strip()
    try:
        domain = int(domain_text)
    except ValueError as exc:
        raise RuntimeError(f"invalid ROS_DOMAIN_ID={domain_text!r}") from exc
    if args.transport_mode == "isolated-dds-test":
        if not 100 <= domain <= 232:
            raise RuntimeError(
                "isolated-dds-test requires ROS_DOMAIN_ID in [100,232]"
            )
        if os.environ.get("DREAM_ISOLATED_DDS_NAVIGATION_ACK") != ISOLATED_ACK:
            raise RuntimeError(
                "set DREAM_ISOLATED_DDS_NAVIGATION_ACK=" + ISOLATED_ACK
            )
        if not args.publish_isolated_safety_fixture:
            raise RuntimeError(
                "isolated gateway readiness requires --publish-isolated-safety-fixture"
            )
        return
    if os.environ.get("DREAM_NAVIGATION_LIVE_API_ACK") != LIVE_ACK:
        raise RuntimeError("live-api is not armed; required acknowledgement is " + LIVE_ACK)
    if domain != 50:
        raise RuntimeError("live-api requires the documented ROS_DOMAIN_ID=50")
    if not args.dispatch_enable_file:
        raise RuntimeError("live-api requires --dispatch-enable-file")
    enable_path = Path(args.dispatch_enable_file).expanduser().resolve()
    if enable_path.exists():
        raise RuntimeError(
            "live-api dispatch enable file must be absent at startup; remove the stale gate"
        )
    if not contract.get("ok"):
        raise RuntimeError("live-api refuses a contract with failed geometry/safety gates")


def wait_for_contract_ready(
    args: argparse.Namespace, contract: dict[str, Any]
) -> dict[str, Any]:
    """Wait safely for FAST-LIO coverage before freezing/publishing a mission map."""

    if contract.get("ok") is True or args.contract_ready_timeout_sec <= 0.0:
        return contract
    output = Path(args.output_dir).expanduser().resolve()
    deadline = time.monotonic() + float(args.contract_ready_timeout_sec)
    last_signature = ""
    rebuilds = 0
    while time.monotonic() < deadline:
        queue = contract.get("inspection_queue") or {}
        map_payload = contract.get("map") or {}
        blocked = queue.get("blocked_objects") or []
        signature = json.dumps(blocked, ensure_ascii=False, sort_keys=True)
        if signature != last_signature:
            print(
                "[session-navigation] WAITING_MAP_COVERAGE: "
                + (signature if blocked else "geometry gates pending"),
                flush=True,
            )
            last_signature = signature
        atomic_json(
            output / "transport_summary.json",
            {
                "schema_version": "dream/reviewed-session-navigation-transport/v1",
                "ok": True,
                "service_ready": False,
                "phase": "waiting_for_live_map_geometry",
                "transport_mode": args.transport_mode,
                "dispatch_ready": False,
                "motion_command_published": False,
                "ros_transport_created": False,
                "blocked_objects": blocked,
                "gates": contract.get("gates") or {},
                "map_bounds_xyxy_m": map_payload.get("bounds_xyxy_m"),
                "robot_xyt": map_payload.get("robot_xyt"),
                "mission_map_rebuilds_before_freeze": rebuilds,
            },
        )
        time.sleep(max(0.2, float(args.watch_interval_sec)))
        contract = build(args)
        rebuilds += 1
        if contract.get("ok") is True:
            print(
                "[session-navigation] 当前机器人起点与双桌全部视角路径门禁通过；"
                "冻结本次任务地图。",
                flush=True,
            )
            return contract
    blocked = (contract.get("inspection_queue") or {}).get("blocked_objects") or []
    raise RuntimeError(
        "live map geometry did not become ready before timeout: "
        + json.dumps(blocked, ensure_ascii=False)
    )


class RosTransport:
    """Official high-level publisher; never constructs a velocity command."""

    def __init__(self, args: argparse.Namespace, contract: dict[str, Any]) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import OccupancyGrid, Path as RosPath
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float32, String

        self.rclpy = rclpy
        self.args = args
        self.contract = contract
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.node = Node(
            "dream_reviewed_session_navigation_bridge",
            enable_rosout=False,
            start_parameter_services=False,
        )
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable = QoSProfile(depth=20)
        reliable.reliability = ReliabilityPolicy.RELIABLE
        self.types = {
            "PoseStamped": PoseStamped,
            "PoseWithCovarianceStamped": PoseWithCovarianceStamped,
            "OccupancyGrid": OccupancyGrid,
            "Bool": Bool,
            "Float32": Float32,
            "String": String,
        }
        self.publishers = {
            "map_id": self.node.create_publisher(String, "/perception_navigation/map_id", transient),
            "map": self.node.create_publisher(OccupancyGrid, "/perception_navigation/map", transient),
            "localization_session_id": self.node.create_publisher(String, "/perception_navigation/localization_session_id", transient),
            "pose": self.node.create_publisher(PoseWithCovarianceStamped, "/perception_navigation/pose", reliable),
            "confidence": self.node.create_publisher(Float32, "/perception_navigation/confidence", reliable),
            "heartbeat": self.node.create_publisher(Bool, "/perception_navigation/heartbeat", reliable),
            "goal": self.node.create_publisher(PoseStamped, "/perception_navigation/goal", reliable),
            "cancel": self.node.create_publisher(Bool, "/perception_navigation/cancel", reliable),
        }
        self.safety_publishers: dict[str, Any] = {}
        if args.transport_mode == "isolated-dds-test":
            self.safety_publishers = {
                "auto_enable": self.node.create_publisher(Bool, "/g1pilot/auto_enable", reliable),
                "emergency_stop": self.node.create_publisher(Bool, "/g1pilot/emergency_stop", reliable),
            }
        self.ready: bool | None = None
        self.ready_since_mono: float | None = None
        self.status = ""
        self.status_payload: dict[str, Any] = {}
        self.goal_reached = False
        self.path_points = 0
        self.path_endpoint: list[float] | None = None
        self.cmd_vel_samples = 0
        self.nonzero_cmd_vel_samples = 0
        self.goal_published = False
        self.goal_published_at: float | None = None
        self.goal_attempts = 0
        self.goal_subscription_count_at_publish = 0
        self.last_identifier_publish_mono: float | None = None
        self.map_publish_count = 0
        self.live_pose_refresh_count = 0
        self.last_live_pose_freshness: dict[str, Any] = {}
        self.dispatch_was_enabled = False
        self.cancel_sent_after_disable = False
        self.selected_viewpoint_id = self._selected_viewpoint_id(contract)
        self.mission_complete = not bool(self.selected_viewpoint_id)
        self.node.create_subscription(Bool, "/perception_navigation/ready", self._ready, reliable)
        self.node.create_subscription(String, "/perception_navigation/status", self._status, reliable)
        self.node.create_subscription(Bool, "/perception_navigation/goal_reached", self._goal_reached, reliable)
        self.node.create_subscription(RosPath, "/g1pilot/path", self._path, reliable)
        from geometry_msgs.msg import Twist
        self.node.create_subscription(Twist, "/g1pilot/cmd_vel", self._cmd_vel, reliable)
        self.node.create_subscription(Twist, "/cmd_vel", self._cmd_vel, reliable)
        self.map_message = self._make_map()
        self.pose_message = self._make_pose()
        self.goal_message = self._make_goal()

    def _ready(self, message: Any) -> None:
        value = bool(message.data)
        if value and self.ready is not True:
            self.ready_since_mono = time.monotonic()
        elif not value:
            self.ready_since_mono = None
            # The gateway cancels a pending/active goal whenever readiness is
            # lost.  Treat a later ready=true as a fresh attempt, as required
            # by the navigation-host API; never replay while unready.
            if self.goal_published:
                self.goal_published = False
        self.ready = value

    def _status(self, message: Any) -> None:
        self.status = str(message.data)
        try:
            payload = json.loads(self.status)
        except (TypeError, ValueError, json.JSONDecodeError):
            return
        if isinstance(payload, dict):
            self.status_payload = payload

    def _goal_reached(self, message: Any) -> None:
        self.goal_reached = bool(message.data)

    def _path(self, message: Any) -> None:
        self.path_points = len(message.poses)
        if message.poses:
            point = message.poses[-1].pose.position
            self.path_endpoint = [float(point.x), float(point.y)]

    def _cmd_vel(self, message: Any) -> None:
        self.cmd_vel_samples += 1
        values = [
            message.linear.x, message.linear.y, message.linear.z,
            message.angular.x, message.angular.y, message.angular.z,
        ]
        if max(abs(float(value)) for value in values) > 1.0e-6:
            self.nonzero_cmd_vel_samples += 1

    def _stamp(self, message: Any) -> None:
        message.header.stamp = self.node.get_clock().now().to_msg()

    def _make_map(self) -> Any:
        message = self.types["OccupancyGrid"]()
        self._stamp(message)
        message.header.frame_id = "map"
        grid = SessionGrid.load(
            self.output_dir / "session_navigation_map.yaml",
            self.output_dir / "session_navigation_map.pgm",
        )
        message.info.resolution = float(grid.resolution)
        message.info.width = int(grid.image.shape[1])
        message.info.height = int(grid.image.shape[0])
        message.info.origin.position.x = float(grid.origin_x)
        message.info.origin.position.y = float(grid.origin_y)
        message.info.origin.orientation.z = math.sin(float(grid.origin_yaw) * 0.5)
        message.info.origin.orientation.w = math.cos(float(grid.origin_yaw) * 0.5)
        message.data = [int(value) for value in grid.ros_values()]
        return message

    def _make_pose(self) -> Any:
        message = self.types["PoseWithCovarianceStamped"]()
        self._stamp(message)
        message.header.frame_id = "map"
        x, y, yaw = self.contract["map"]["robot_xyt"]
        message.pose.pose.position.x = float(x)
        message.pose.pose.position.y = float(y)
        message.pose.pose.orientation.z = math.sin(float(yaw) * 0.5)
        message.pose.pose.orientation.w = math.cos(float(yaw) * 0.5)
        covariance = [0.0] * 36
        covariance[0] = float(self.contract["pose_covariance"]["x_variance"])
        covariance[7] = float(self.contract["pose_covariance"]["y_variance"])
        covariance[14] = 0.01
        covariance[21] = 0.01
        covariance[28] = 0.01
        covariance[35] = float(self.contract["pose_covariance"]["yaw_variance"])
        message.pose.covariance = covariance
        return message

    def _make_goal(self) -> Any | None:
        selected = self._selected_goal(self.contract)
        if not isinstance(selected, dict):
            return None
        x, y, yaw = selected["goal_xyt"]
        message = self.types["PoseStamped"]()
        self._stamp(message)
        message.header.frame_id = "map"
        message.pose.position.x = float(x)
        message.pose.position.y = float(y)
        message.pose.orientation.z = math.sin(float(yaw) * 0.5)
        message.pose.orientation.w = math.cos(float(yaw) * 0.5)
        return message

    def _selected_goal(self, contract: dict[str, Any]) -> dict[str, Any] | None:
        if self.args.consumer_output_dir:
            return _consumer_selected_goal(
                Path(self.args.consumer_output_dir).expanduser().resolve(), contract
            )
        selected = (contract.get("inspection_queue") or {}).get("selected")
        return selected if isinstance(selected, dict) else None

    def _selected_viewpoint_id(self, contract: dict[str, Any]) -> str:
        selected = self._selected_goal(contract)
        return str((selected or {}).get("viewpoint_id") or "")

    def refresh_runtime_inputs(self) -> None:
        """Refresh the small live pose and queue cursor, never the mission map."""

        robot_xyt, freshness = read_live_session_pose(self.args)
        self.contract["map"]["robot_xyt"] = robot_xyt
        self.last_live_pose_freshness = freshness
        self.live_pose_refresh_count += 1
        self.pose_message = self._make_pose()

        previous_viewpoint = self.selected_viewpoint_id
        selected = sync_consumer_goal(self.args, self.contract)
        self.selected_viewpoint_id = str((selected or {}).get("viewpoint_id") or "")
        self.mission_complete = selected is None
        if self.selected_viewpoint_id == previous_viewpoint:
            return
        self.goal_message = self._make_goal()
        self.goal_published = False
        self.goal_published_at = None
        self.goal_subscription_count_at_publish = 0
        self.path_points = 0
        self.path_endpoint = None
        self.goal_reached = False

    def dispatch_enabled(self) -> bool:
        if self.args.transport_mode != "live-api":
            return True
        try:
            value = (
                Path(self.args.dispatch_enable_file)
                .expanduser()
                .resolve()
                .read_text(encoding="utf-8")
                .strip()
            )
        except OSError:
            return False
        return value == LIVE_ACK

    def publish_cycle(self) -> None:
        String = self.types["String"]
        Bool = self.types["Bool"]
        Float32 = self.types["Float32"]
        now_mono = time.monotonic()
        static_period = 1.0 / max(0.1, float(self.args.static_map_publish_rate_hz))
        if (
            self.last_identifier_publish_mono is None
            or now_mono - self.last_identifier_publish_mono >= static_period
        ):
            # Repeat only the two small identity samples.  Their map digest
            # binds them to the retained OccupancyGrid mission snapshot.
            self.publishers["map_id"].publish(String(data=str(self.contract["map_id"])))
            self.publishers["localization_session_id"].publish(
                String(data=str(self.contract["localization_session_id"]))
            )
            self.last_identifier_publish_mono = now_mono
        # OccupancyGrid is RELIABLE + TRANSIENT_LOCAL.  Publish the immutable
        # mission snapshot exactly once, after its identity samples; DDS
        # retains it for a late gateway. Repeating this large sample was
        # observed to starve pose/confidence callbacks on Wi-Fi.
        if self.map_publish_count == 0:
            self._stamp(self.map_message)
            self.publishers["map"].publish(self.map_message)
            self.map_publish_count = 1
        self._stamp(self.pose_message)
        self.publishers["pose"].publish(self.pose_message)
        self.publishers["confidence"].publish(Float32(data=float(self.contract["confidence"])))
        self.publishers["heartbeat"].publish(Bool(data=True))
        dispatch_enabled = self.dispatch_enabled()
        if dispatch_enabled:
            self.dispatch_was_enabled = True
            self.cancel_sent_after_disable = False
            self.publishers["cancel"].publish(Bool(data=False))
        elif (
            self.args.transport_mode == "live-api"
            and self.dispatch_was_enabled
            and not self.cancel_sent_after_disable
        ):
            self.publishers["cancel"].publish(Bool(data=True))
            self.cancel_sent_after_disable = True
            self.goal_published = False
        else:
            self.publishers["cancel"].publish(Bool(data=False))
        if self.safety_publishers:
            # This branch is unreachable unless ROS_DOMAIN_ID is explicitly
            # isolated and acknowledged.  It exists only to satisfy the
            # gateway's operator safety inputs in a no-robot contract test.
            self.safety_publishers["auto_enable"].publish(Bool(data=True))
            self.safety_publishers["emergency_stop"].publish(Bool(data=False))
        goal_subscription_count = self.publishers["goal"].get_subscription_count()
        ready_stable = (
            self.ready is True
            and self.ready_since_mono is not None
            and now_mono - self.ready_since_mono
            >= max(0.0, float(self.args.goal_ready_stable_sec))
        )
        status_ready = (
            not self.status_payload
            or (
                self.status_payload.get("ready") is True
                and self.status_payload.get("localization_valid") is True
            )
        )
        if (
            ready_stable
            and status_ready
            and dispatch_enabled
            and goal_subscription_count >= 1
            and self.goal_message is not None
            and not self.goal_published
            and self.contract.get("ok") is True
        ):
            self._stamp(self.goal_message)
            self.publishers["goal"].publish(self.goal_message)
            self.goal_published = True
            self.goal_published_at = time.time()
            self.goal_attempts += 1
            self.goal_subscription_count_at_publish = int(goal_subscription_count)

    def goal_acknowledged(self) -> bool:
        if not self.goal_published:
            return False
        return bool(
            self.path_points > 1
            or self.status_payload.get("goal_pending") is True
            or self.status_payload.get("goal_active") is True
        )

    def publisher_audit(self) -> dict[str, Any]:
        own_topics = sorted(
            publisher.topic_name
            for publisher in [*self.publishers.values(), *self.safety_publishers.values()]
        )
        forbidden_owned = sorted(set(own_topics).intersection(FORBIDDEN_TOPICS))
        # The two legacy safety topics are permitted only for the explicitly
        # isolated fixture, never in live-api mode.
        if self.args.transport_mode == "isolated-dds-test":
            forbidden_owned = [
                topic for topic in forbidden_owned
                if topic not in {"/g1pilot/auto_enable", "/g1pilot/emergency_stop"}
            ]
        return {
            "own_publisher_topics": own_topics,
            "forbidden_owned_publishers": forbidden_owned,
            "cmd_vel_samples": self.cmd_vel_samples,
            "nonzero_cmd_vel_samples": self.nonzero_cmd_vel_samples,
        }

    def close(self) -> None:
        self.node.destroy_node()


def run_ros(args: argparse.Namespace, contract: dict[str, Any]) -> int:
    import rclpy

    rclpy.init(args=None)
    transport = RosTransport(args, contract)
    started = time.monotonic()
    deadline = started + max(1.0, float(args.duration_sec))
    ready_deadline = started + max(1.0, float(args.goal_ready_timeout_sec))
    interrupted = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        interrupted["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    period = 1.0 / max(1.0, float(args.publish_rate_hz))
    path_observed_mono: float | None = None
    last_runtime_refresh_mono = started
    last_runtime_write_mono = 0.0
    recent_build_errors: list[str] = []

    def summary_payload(*, final: bool = False) -> dict[str, Any]:
        audit = transport.publisher_audit()
        ok = (
            not audit["forbidden_owned_publishers"]
            and audit["nonzero_cmd_vel_samples"] == 0
            and (not args.require_path or transport.path_points > 1)
        )
        return {
            "schema_version": "dream/reviewed-session-navigation-transport/v1",
            "ok": bool(ok),
            "service_ready": True,
            "final": bool(final),
            "transport_mode": args.transport_mode,
            "ros_domain_id": int(os.environ.get("ROS_DOMAIN_ID", "0")),
            "direct_g1_connection": False,
            "token_started": False,
            "sonic_started": False,
            "nav2point_started_by_this_test": False,
            "dispatch_enabled": transport.dispatch_enabled(),
            "dispatch_ready": bool(
                transport.contract.get("ok") is True
                and transport.ready is True
                and (
                    not transport.status_payload
                    or (
                        transport.status_payload.get("ready") is True
                        and transport.status_payload.get("localization_valid") is True
                    )
                )
            ),
            "selected_viewpoint_id": transport.selected_viewpoint_id or None,
            "mission_complete": transport.mission_complete,
            "mission_snapshot": {
                "map_id": transport.contract.get("map_id"),
                "content_sha256": (transport.contract.get("map") or {}).get(
                    "content_sha256"
                ),
                "large_map_publish_policy": "once_transient_local",
                "large_map_publish_count": transport.map_publish_count,
                "live_pose_refresh_count": transport.live_pose_refresh_count,
                "last_live_pose_freshness": transport.last_live_pose_freshness,
            },
            "goal_published": transport.goal_published,
            "goal_attempts": transport.goal_attempts,
            "goal_acknowledged": transport.goal_acknowledged(),
            "goal_subscription_count_at_publish": transport.goal_subscription_count_at_publish,
            "gateway_ready": transport.ready,
            "gateway_status": transport.status,
            "path_points": transport.path_points,
            "path_endpoint": transport.path_endpoint,
            "goal_reached": transport.goal_reached,
            "recent_build_errors": recent_build_errors,
            "publisher_audit": audit,
        }

    try:
        while time.monotonic() < deadline and not interrupted["value"]:
            cycle = time.monotonic()
            if (
                args.watch
                and cycle - last_runtime_refresh_mono
                >= max(0.1, float(args.watch_interval_sec))
            ):
                try:
                    transport.refresh_runtime_inputs()
                except Exception as exc:
                    recent_build_errors.append(str(exc))
                    recent_build_errors[:] = recent_build_errors[-10:]
                    # Stop the live bridge rather than retaining a stale pose
                    # or goal. The large mission map remains immutable.
                    if args.transport_mode == "live-api":
                        transport.publishers["cancel"].publish(
                            transport.types["Bool"](data=True)
                        )
                        raise
                last_runtime_refresh_mono = cycle
            transport.publish_cycle()
            rclpy.spin_once(transport.node, timeout_sec=min(0.05, period))
            if cycle - last_runtime_write_mono >= 0.5:
                atomic_json(
                    Path(args.output_dir) / "transport_summary.json",
                    summary_payload(),
                )
                last_runtime_write_mono = cycle
            if args.require_path and transport.path_points > 1:
                if path_observed_mono is None:
                    path_observed_mono = time.monotonic()
                elif time.monotonic() - path_observed_mono >= 0.25:
                    break
            if (
                args.transport_mode != "live-api"
                and time.monotonic() > ready_deadline
                and transport.ready is not True
            ):
                break
            remaining = period - (time.monotonic() - cycle)
            if remaining > 0.0:
                time.sleep(min(remaining, 0.05))
        summary = summary_payload(final=True)
        atomic_json(Path(args.output_dir) / "transport_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["ok"] else 1
    finally:
        transport.close()
        rclpy.shutdown()


def main() -> int:
    args = parse_args()
    try:
        contract = build(args)
        contract = wait_for_contract_ready(args, contract)
        validate_transport(args, contract)
        if args.transport_mode == "contract-only":
            if not args.watch:
                print(json.dumps(contract, ensure_ascii=False, indent=2))
                return 0
            output = Path(args.output_dir).expanduser().resolve()
            stop = {"value": False}

            def request_stop(_signum: int, _frame: Any) -> None:
                stop["value"] = True

            signal.signal(signal.SIGINT, request_stop)
            signal.signal(signal.SIGTERM, request_stop)
            deadline = time.monotonic() + max(1.0, float(args.duration_sec))
            pose_refreshes = 0
            last_freshness: dict[str, Any] | None = None
            errors: list[str] = []
            atomic_json(
                output / "transport_summary.json",
                {
                    "schema_version": "dream/reviewed-session-navigation-transport/v1",
                    "ok": True,
                    "service_ready": True,
                    "transport_mode": "contract-only",
                    "motion_command_published": False,
                    "direct_g1_connection": False,
                    "dispatch_ready": bool(contract.get("ok")),
                    "mission_snapshot_map_id": contract.get("map_id"),
                    "mission_snapshot_content_sha256": (
                        contract.get("map") or {}
                    ).get("content_sha256"),
                    "mission_map_rebuilds": 0,
                    "live_pose_refreshes": pose_refreshes,
                },
            )
            while time.monotonic() < deadline and not stop["value"]:
                time.sleep(max(0.1, float(args.watch_interval_sec)))
                try:
                    robot_xyt, last_freshness = read_live_session_pose(args)
                    contract["map"]["robot_xyt"] = robot_xyt
                    sync_consumer_goal(args, contract)
                    pose_refreshes += 1
                except Exception as exc:
                    errors.append(str(exc))
                    errors = errors[-10:]
                atomic_json(
                    output / "transport_summary.json",
                    {
                        "schema_version": "dream/reviewed-session-navigation-transport/v1",
                        "ok": True,
                        "service_ready": True,
                        "transport_mode": "contract-only",
                        "motion_command_published": False,
                        "direct_g1_connection": False,
                        "dispatch_ready": bool(contract.get("ok")),
                        "mission_snapshot_map_id": contract.get("map_id"),
                        "mission_snapshot_content_sha256": (
                            contract.get("map") or {}
                        ).get("content_sha256"),
                        "mission_map_rebuilds": 0,
                        "live_pose_refreshes": pose_refreshes,
                        "last_live_pose_freshness": last_freshness,
                        "recent_build_errors": errors,
                    },
                )
            return 0
        return run_ros(args, contract)
    except Exception as exc:
        output = Path(args.output_dir).expanduser().resolve()
        atomic_json(
            output / "transport_summary.json",
            {
                "schema_version": "dream/reviewed-session-navigation-transport/v1",
                "ok": False,
                "transport_mode": args.transport_mode,
                "error": str(exc),
                "motion_command_published": False,
            },
        )
        print(f"[session-navigation] FAIL-CLOSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
