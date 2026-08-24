#!/usr/bin/env python3
"""Subscribe to the G1Pilot ROS 2 contract and audit would-send goals only.

Safety invariant: this process creates subscriptions and timers, but no ROS
publisher, action client, HTTP client, TCP control connection, Token adapter,
or Unitree command object.  A validated DREAM goal is serialized to JSON as the
``PoseStamped`` that a future, separately authorized adapter could send.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.automation import NavigationArbiter, command_from_handoff  # noqa: E402
from dream.navigation.executor import NavigationExecutor, NavigationGoal  # noqa: E402
from dream.navigation.shadow_adapter import (  # noqa: E402
    MapRevisionTracker,
    OccupancyMapSnapshot,
    ShadowNavigationBackend,
    StreamWindow,
    frontier_command_from_map,
    navigation_payload_from_command,
    validate_shadow_goal,
)


PROTECTED_OUTPUT_TOPICS = (
    "/g1pilot/goal",
    "/g1pilot/cancel",
    "/g1pilot/cmd_vel",
    "/g1pilot/auto_enable",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--map-session-id", default="")
    parser.add_argument("--handoff-manifest", default="")
    parser.add_argument(
        "--generate-frontier",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate a frontier command from the received navigation map.",
    )
    parser.add_argument("--frontier-period-sec", type=float, default=1.0)
    parser.add_argument("--simulate-result-after-sec", type=float, default=0.0)
    parser.add_argument(
        "--simulated-terminal-status",
        choices=["SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"],
        default="SUCCEEDED",
    )
    parser.add_argument("--occupied-threshold", type=int, default=50)
    parser.add_argument("--inflation-radius-m", type=float, default=0.40)
    parser.add_argument("--minimum-goal-clearance-m", type=float, default=0.10)
    parser.add_argument("--stats-window-sec", type=float, default=60.0)
    parser.add_argument("--pose-stale-sec", type=float, default=0.50)
    parser.add_argument("--scan-stale-sec", type=float, default=1.05)
    parser.add_argument("--map-stale-sec", type=float, default=2.50)
    parser.add_argument("--safety-stale-sec", type=float, default=1.00)
    parser.add_argument("--path-stale-sec", type=float, default=5.00)
    parser.add_argument("--min-pose-rate-hz", type=float, default=5.0)
    parser.add_argument("--min-scan-rate-hz", type=float, default=5.0)
    parser.add_argument("--min-map-rate-hz", type=float, default=0.20)
    parser.add_argument("--min-safety-rate-hz", type=float, default=2.0)
    parser.add_argument("--cmd-vel-zero-epsilon", type=float, default=1.0e-5)
    parser.add_argument("--map-topic", default="/g1pilot/navigation_map")
    parser.add_argument("--pose-topic", default="/lidar_odometry/pose_fixed")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--path-topic", default="/g1pilot/path")
    parser.add_argument("--goal-reached-topic", default="/g1pilot/goal_reached")
    parser.add_argument(
        "--navigation-state-topic", default="/g1pilot/navigation_state"
    )
    parser.add_argument("--emergency-stop-topic", default="/g1pilot/emergency_stop")
    parser.add_argument("--auto-enable-topic", default="/g1pilot/auto_enable")
    parser.add_argument("--cmd-vel-topic", default="/g1pilot/cmd_vel")
    return parser.parse_args()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _stamp_sec(message: Any) -> float | None:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    value = float(getattr(stamp, "sec", 0)) + float(
        getattr(stamp, "nanosec", 0)
    ) * 1.0e-9
    return value if value > 0.0 else None


def _yaw_from_quaternion(quaternion: Any) -> float:
    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1.0e-12:
        return 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


class JsonlAudit:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def write(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._handle.write(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )

    def close(self) -> None:
        with self._lock:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()


class G1NavigationShadowNode:
    """ROS-facing implementation kept separate for static safety auditing."""

    NODE_NAME = "g1_dream_navigation_shadow_bridge"

    def __init__(self, args: argparse.Namespace) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import Bool, String

        class ReadOnlyNode(Node):
            pass

        self.node = ReadOnlyNode(
            self.NODE_NAME,
            enable_rosout=False,
            start_parameter_services=False,
        )
        self.rclpy = rclpy
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.audit = JsonlAudit(self.output_dir / "events.jsonl")
        self.summary_path = self.output_dir / "summary.json"
        self.latest_would_send_path = self.output_dir / "would_send_latest.json"
        self._lock = threading.RLock()
        self._closed = False
        self._start_wall = time.time()
        self._start_mono = time.monotonic()
        self._map: OccupancyMapSnapshot | None = None
        self._map_revision: dict[str, Any] = {}
        self._map_tracker = MapRevisionTracker(
            explicit_session_id=args.map_session_id
        )
        self._pose_xyt: tuple[float, float, float] | None = None
        self._pose_frame = ""
        self._emergency_stop: bool | None = None
        self._auto_enable: bool | None = None
        self._goal_reached: bool | None = None
        self._navigation_state: str | None = None
        self._last_cmd_max_abs: float | None = None
        self._nonzero_cmd_while_locked_count = 0
        self._nonzero_cmd_total = 0
        self._path_points = 0
        self._path_length_m = 0.0
        self._endpoint_state: dict[str, Any] = {}
        self._endpoint_signature = ""
        self._last_frontier_content_sha = ""
        self._last_frontier_attempt_mono = 0.0
        self._last_handoff_signature = ""
        self._frontier_evidence: dict[str, Any] = {}
        self._last_dispatch: dict[str, Any] = {}

        window = float(args.stats_window_sec)
        self.streams = {
            "map": StreamWindow(
                stale_after_sec=args.map_stale_sec,
                minimum_rate_hz=args.min_map_rate_hz,
                window_sec=window,
            ),
            "pose": StreamWindow(
                stale_after_sec=args.pose_stale_sec,
                minimum_rate_hz=args.min_pose_rate_hz,
                window_sec=window,
            ),
            "scan": StreamWindow(
                stale_after_sec=args.scan_stale_sec,
                minimum_rate_hz=args.min_scan_rate_hz,
                window_sec=window,
            ),
            "path": StreamWindow(
                stale_after_sec=args.path_stale_sec,
                window_sec=window,
            ),
            "goal_reached": StreamWindow(
                stale_after_sec=args.path_stale_sec,
                window_sec=window,
            ),
            # nav2point publishes this only on state transitions.  It is an
            # optional diagnostic stream rather than a readiness heartbeat.
            "navigation_state": StreamWindow(
                stale_after_sec=args.path_stale_sec,
                window_sec=window,
            ),
            "emergency_stop": StreamWindow(
                stale_after_sec=args.safety_stale_sec,
                minimum_rate_hz=args.min_safety_rate_hz,
                window_sec=window,
            ),
            "auto_enable": StreamWindow(
                stale_after_sec=args.safety_stale_sec,
                minimum_rate_hz=args.min_safety_rate_hz,
                window_sec=window,
            ),
            "cmd_vel": StreamWindow(
                stale_after_sec=args.safety_stale_sec,
                window_sec=window,
            ),
        }
        self.topics = {
            "map": args.map_topic,
            "pose": args.pose_topic,
            "scan": args.scan_topic,
            "path": args.path_topic,
            "goal_reached": args.goal_reached_topic,
            "navigation_state": args.navigation_state_topic,
            "emergency_stop": args.emergency_stop_topic,
            "auto_enable": args.auto_enable_topic,
            "cmd_vel": args.cmd_vel_topic,
        }
        self._audit_event(
            "bridge_started",
            ros_domain_id=os.environ.get("ROS_DOMAIN_ID"),
            ros_localhost_only=os.environ.get("ROS_LOCALHOST_ONLY"),
            rmw_implementation=os.environ.get("RMW_IMPLEMENTATION"),
            pid=os.getpid(),
            topics=self.topics,
            protected_output_topics=list(PROTECTED_OUTPUT_TOPICS),
            transport="subscriptions_only",
            motion_publishers_created=False,
        )

        callback_group = ReentrantCallbackGroup()
        reliable = QoSProfile(depth=5)
        reliable.reliability = ReliabilityPolicy.RELIABLE
        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        status_qos = QoSProfile(depth=10)
        status_qos.reliability = ReliabilityPolicy.RELIABLE
        scan_qos = QoSProfile(depth=5)
        scan_qos.reliability = ReliabilityPolicy.BEST_EFFORT

        # Keep references so subscriptions cannot be garbage-collected.  There
        # is deliberately no create_publisher call anywhere in this file.
        self._subscriptions = [
            self.node.create_subscription(
                OccupancyGrid,
                args.map_topic,
                self._on_map,
                map_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                Odometry,
                args.pose_topic,
                self._on_pose,
                reliable,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                LaserScan,
                args.scan_topic,
                self._on_scan,
                scan_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                RosPath,
                args.path_topic,
                self._on_path,
                reliable,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                Bool,
                args.goal_reached_topic,
                self._on_goal_reached,
                status_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                String,
                args.navigation_state_topic,
                self._on_navigation_state,
                status_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                Bool,
                args.emergency_stop_topic,
                self._on_emergency_stop,
                status_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                Bool,
                args.auto_enable_topic,
                self._on_auto_enable,
                status_qos,
                callback_group=callback_group,
            ),
            self.node.create_subscription(
                Twist,
                args.cmd_vel_topic,
                self._on_cmd_vel,
                status_qos,
                callback_group=callback_group,
            ),
        ]

        state_dir = self.output_dir / "state"
        self.arbiter = NavigationArbiter(state_dir / "queue.json")
        self.backend = ShadowNavigationBackend(
            readiness=self.readiness,
            validate=self._validate_goal,
            audit=self._backend_audit,
            simulate_result_after_sec=args.simulate_result_after_sec,
            simulated_terminal_status=args.simulated_terminal_status,
        )
        self.executor = NavigationExecutor(
            self.backend,
            state_dir / "executor.json",
            result_callback=self._on_executor_result,
        )
        self._timers = [
            self.node.create_timer(
                0.50, self._queue_tick, callback_group=callback_group
            ),
            self.node.create_timer(
                1.00, self._graph_tick, callback_group=callback_group
            ),
            self.node.create_timer(
                1.00, self._summary_tick, callback_group=callback_group
            ),
        ]

    def _audit_event(self, event: str, **payload: Any) -> None:
        self.audit.write(
            {
                "schema_version": "g1_navigation_shadow_event/v1",
                "event": event,
                "shadow_only": True,
                "wall_time": time.time(),
                **payload,
            }
        )

    def _record_stream(
        self,
        name: str,
        *,
        receive_wall: float,
        receive_mono: float,
        header_stamp: float | None,
        processing_start_mono: float,
    ) -> dict[str, Any]:
        return self.streams[name].record(
            receive_wall=receive_wall,
            receive_mono=receive_mono,
            header_stamp=header_stamp,
            processing_ms=(time.monotonic() - processing_start_mono) * 1000.0,
        )

    def _on_map(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        receive_mono = started
        stamp = _stamp_sec(message)
        try:
            snapshot = OccupancyMapSnapshot.from_values(
                frame_id=message.header.frame_id or "map",
                stamp_sec=stamp,
                resolution_m=message.info.resolution,
                width=message.info.width,
                height=message.info.height,
                origin_x=message.info.origin.position.x,
                origin_y=message.info.origin.position.y,
                origin_yaw=_yaw_from_quaternion(message.info.origin.orientation),
                data=message.data,
            )
            with self._lock:
                revision = self._map_tracker.update(snapshot)
                self._map = snapshot
                self._map_revision = revision
            timing = self._record_stream(
                "map",
                receive_wall=receive_wall,
                receive_mono=receive_mono,
                header_stamp=stamp,
                processing_start_mono=started,
            )
            self._audit_event(
                "topic_sample",
                stream="map",
                topic=self.topics["map"],
                receive_wall_time=receive_wall,
                header_stamp=stamp,
                timing=timing,
                map={**snapshot.metadata(), **revision},
            )
        except Exception as exc:
            self._audit_event(
                "invalid_topic_sample",
                stream="map",
                topic=self.topics["map"],
                error=repr(exc),
            )

    def _on_pose(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        stamp = _stamp_sec(message)
        pose = message.pose.pose
        xyt = (
            float(pose.position.x),
            float(pose.position.y),
            _yaw_from_quaternion(pose.orientation),
        )
        frame = str(message.header.frame_id or "")
        with self._lock:
            self._pose_xyt = xyt
            self._pose_frame = frame
        timing = self._record_stream(
            "pose",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=stamp,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="pose",
            topic=self.topics["pose"],
            receive_wall_time=receive_wall,
            header_stamp=stamp,
            timing=timing,
            frame_id=frame,
            pose_xyt=list(xyt),
        )

    def _on_scan(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        stamp = _stamp_sec(message)
        ranges = np.asarray(message.ranges, dtype=np.float32)
        finite = ranges[np.isfinite(ranges)]
        timing = self._record_stream(
            "scan",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=stamp,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="scan",
            topic=self.topics["scan"],
            receive_wall_time=receive_wall,
            header_stamp=stamp,
            timing=timing,
            frame_id=str(message.header.frame_id or ""),
            ranges=int(ranges.size),
            finite_ranges=int(finite.size),
            minimum_finite_range_m=(float(finite.min()) if finite.size else None),
            maximum_finite_range_m=(float(finite.max()) if finite.size else None),
            range_min_m=float(message.range_min),
            range_max_m=float(message.range_max),
        )

    def _on_path(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        stamp = _stamp_sec(message)
        points = [
            (float(item.pose.position.x), float(item.pose.position.y))
            for item in message.poses
        ]
        length = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:])
        )
        with self._lock:
            self._path_points = len(points)
            self._path_length_m = length
        timing = self._record_stream(
            "path",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=stamp,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="path",
            topic=self.topics["path"],
            receive_wall_time=receive_wall,
            header_stamp=stamp,
            timing=timing,
            frame_id=str(message.header.frame_id or ""),
            path_points=len(points),
            path_length_m=length,
        )

    def _on_goal_reached(self, message: Any) -> None:
        self._on_bool("goal_reached", message, "_goal_reached")

    def _on_navigation_state(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        value = str(message.data or "UNKNOWN")
        with self._lock:
            self._navigation_state = value
        timing = self._record_stream(
            "navigation_state",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=None,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="navigation_state",
            topic=self.topics["navigation_state"],
            receive_wall_time=receive_wall,
            header_stamp=None,
            timing=timing,
            value=value,
        )

    def _on_emergency_stop(self, message: Any) -> None:
        self._on_bool("emergency_stop", message, "_emergency_stop")

    def _on_auto_enable(self, message: Any) -> None:
        self._on_bool("auto_enable", message, "_auto_enable")

    def _on_bool(self, stream: str, message: Any, attribute: str) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        value = bool(message.data)
        with self._lock:
            setattr(self, attribute, value)
        timing = self._record_stream(
            stream,
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=None,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream=stream,
            topic=self.topics[stream],
            receive_wall_time=receive_wall,
            header_stamp=None,
            timing=timing,
            value=value,
        )

    def _on_cmd_vel(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        values = {
            "linear_x": float(message.linear.x),
            "linear_y": float(message.linear.y),
            "linear_z": float(message.linear.z),
            "angular_x": float(message.angular.x),
            "angular_y": float(message.angular.y),
            "angular_z": float(message.angular.z),
        }
        maximum = max(abs(value) for value in values.values())
        with self._lock:
            self._last_cmd_max_abs = maximum
            if maximum > float(self.args.cmd_vel_zero_epsilon):
                self._nonzero_cmd_total += 1
                if self._emergency_stop is True or self._auto_enable is False:
                    self._nonzero_cmd_while_locked_count += 1
        timing = self._record_stream(
            "cmd_vel",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=None,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="cmd_vel",
            topic=self.topics["cmd_vel"],
            receive_wall_time=receive_wall,
            header_stamp=None,
            timing=timing,
            values=values,
            maximum_absolute_component=maximum,
            nonzero=maximum > float(self.args.cmd_vel_zero_epsilon),
        )

    @staticmethod
    def _qos_payload(qos: Any) -> dict[str, Any]:
        def value(name: str) -> Any:
            item = getattr(qos, name, None)
            return getattr(item, "name", str(item))

        return {
            "depth": int(getattr(qos, "depth", 0)),
            "reliability": value("reliability"),
            "durability": value("durability"),
            "history": value("history"),
        }

    @staticmethod
    def _gid_hex(endpoint: Any) -> str:
        value = getattr(endpoint, "endpoint_gid", b"")
        try:
            return bytes(value).hex()
        except (TypeError, ValueError):
            return str(value)

    def _publisher_endpoints(self, topic: str) -> list[dict[str, Any]]:
        result = []
        for endpoint in self.node.get_publishers_info_by_topic(topic):
            result.append(
                {
                    "node_name": str(endpoint.node_name),
                    "node_namespace": str(endpoint.node_namespace),
                    "topic_type": str(endpoint.topic_type),
                    "endpoint_gid": self._gid_hex(endpoint),
                    "qos": self._qos_payload(endpoint.qos_profile),
                }
            )
        return result

    def _graph_tick(self) -> None:
        endpoints = {
            name: self._publisher_endpoints(topic)
            for name, topic in self.topics.items()
        }
        protected = {
            topic: self._publisher_endpoints(topic)
            for topic in PROTECTED_OUTPUT_TOPICS
        }
        state = {"inputs": endpoints, "protected_topics": protected}
        signature = json.dumps(state, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._endpoint_state = state
            changed = signature != self._endpoint_signature
            self._endpoint_signature = signature
        if changed:
            self._audit_event("publisher_graph_changed", **state)

    def readiness(self) -> dict[str, Any]:
        now = time.monotonic()
        stream_summaries = {
            name: stream.summary(now_mono=now)
            for name, stream in self.streams.items()
        }
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            pose_frame = self._pose_frame
            emergency_stop = self._emergency_stop
            auto_enable = self._auto_enable
            endpoint_state = json.loads(json.dumps(self._endpoint_state))
            locked_nonzero = self._nonzero_cmd_while_locked_count
            revision = dict(self._map_revision)
            navigation_state = self._navigation_state
        reasons: list[str] = []
        for required in ("map", "pose", "scan", "emergency_stop", "auto_enable"):
            summary = stream_summaries[required]
            if summary["stale"]:
                reasons.append(f"{required}_missing_or_stale")
            elif not summary["rate_valid"]:
                reasons.append(f"{required}_rate_below_minimum")
        if snapshot is None:
            reasons.append("navigation_map_unavailable")
        if pose is None:
            reasons.append("robot_pose_unavailable")
        if snapshot is not None and pose_frame != snapshot.frame_id:
            reasons.append("pose_map_frame_mismatch")
        if emergency_stop is not True:
            reasons.append("emergency_stop_not_asserted")
        if auto_enable is not False:
            reasons.append("auto_enable_not_false")
        if locked_nonzero > 0:
            reasons.append("nonzero_cmd_vel_observed_while_locked")
        cmd_publishers = endpoint_state.get("inputs", {}).get("cmd_vel", [])
        own_node_name = self.node.get_name()
        own_motion_publishers = [
            {"topic": topic, **endpoint}
            for topic, endpoints in endpoint_state.get(
                "protected_topics", {}
            ).items()
            for endpoint in endpoints
            if endpoint.get("node_name") == own_node_name
        ]
        if own_motion_publishers:
            reasons.append("shadow_bridge_has_protected_output_publisher")
        if len(cmd_publishers) > 1:
            reasons.append("multiple_cmd_vel_publishers")
        return {
            "ok": not reasons,
            "reasons": reasons,
            "shadow_only": True,
            "transport": "none",
            "motion_publishers_created": False,
            "emergency_stop": emergency_stop,
            "auto_enable": auto_enable,
            "nonzero_cmd_vel_while_locked_count": locked_nonzero,
            "map_session_id": revision.get("map_session_id"),
            "map_revision": revision.get("map_revision"),
            "map_content_sha256": revision.get("content_sha256"),
            "map_frame_id": snapshot.frame_id if snapshot else None,
            "pose_frame_id": pose_frame or None,
            "navigation_state": navigation_state,
            "navigation_state_observed": navigation_state is not None,
            "streams": stream_summaries,
            "cmd_vel_publisher_count": len(cmd_publishers),
            "own_protected_output_publishers": own_motion_publishers,
        }

    def _validate_goal(self, goal: NavigationGoal) -> dict[str, Any]:
        readiness = self.readiness()
        if not readiness["ok"]:
            return {
                "ok": False,
                "reasons": ["bridge_not_ready", *readiness["reasons"]],
                "readiness": readiness,
            }
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            revision = dict(self._map_revision)
        assert snapshot is not None and pose is not None
        return validate_shadow_goal(
            goal,
            snapshot=snapshot,
            map_session_id=str(revision["map_session_id"]),
            map_revision=int(revision["map_revision"]),
            robot_xyt=pose,
            occupied_threshold=self.args.occupied_threshold,
            inflation_radius_m=self.args.inflation_radius_m,
            minimum_goal_clearance_m=self.args.minimum_goal_clearance_m,
        )

    def _backend_audit(self, payload: Any) -> None:
        record = dict(payload)
        self.audit.write(record)
        if record.get("event") == "would_send_navigation_goal":
            _atomic_json(self.latest_would_send_path, record)
            with self._lock:
                self._last_dispatch = record

    def _on_executor_result(self, result: dict[str, Any]) -> None:
        self._audit_event("shadow_executor_result", result=result)
        try:
            self.arbiter.finish(result)
        except ValueError as exc:
            self._audit_event(
                "shadow_executor_result_unmatched",
                result=result,
                error=repr(exc),
            )

    def _discover_handoff(self) -> None:
        if not self.args.handoff_manifest:
            return
        path = Path(self.args.handoff_manifest).expanduser().resolve()
        try:
            stat = path.stat()
            signature = f"{stat.st_mtime_ns}:{stat.st_size}"
            if signature == self._last_handoff_signature:
                return
            command = command_from_handoff(path)
            result = self.arbiter.enqueue(command)
            self._last_handoff_signature = signature
            self._audit_event(
                "handoff_discovered",
                manifest=str(path),
                inserted=result.inserted,
                command=result.command,
                preemption_required=result.preemption_required,
            )
            if result.preemption_required:
                active = self.arbiter.request_preemption()
                if active is not None:
                    self.executor.cancel(
                        {
                            "command_id": active["command_id"],
                            "reason": "higher_priority_shadow_command",
                        }
                    )
        except FileNotFoundError:
            return
        except Exception as exc:
            self._audit_event(
                "handoff_rejected", manifest=str(path), error=repr(exc)
            )

    def _generate_frontier(self) -> None:
        if not self.args.generate_frontier:
            return
        now = time.monotonic()
        if now - self._last_frontier_attempt_mono < max(
            0.1, float(self.args.frontier_period_sec)
        ):
            return
        self._last_frontier_attempt_mono = now
        state = self.arbiter.snapshot()
        pending_frontier = any(
            isinstance(item, dict) and item.get("source") == "frontier"
            for item in [state.get("active"), *state.get("queue", [])]
        )
        if pending_frontier:
            return
        readiness = self.readiness()
        if not readiness["ok"]:
            return
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            revision = dict(self._map_revision)
        if snapshot is None or pose is None:
            return
        if snapshot.content_sha256 == self._last_frontier_content_sha:
            return
        self._last_frontier_content_sha = snapshot.content_sha256
        command, evidence = frontier_command_from_map(
            snapshot=snapshot,
            map_session_id=str(revision["map_session_id"]),
            map_revision=int(revision["map_revision"]),
            robot_xyt=pose,
            occupied_threshold=self.args.occupied_threshold,
            inflation_radius_m=self.args.inflation_radius_m,
            minimum_goal_clearance_m=self.args.minimum_goal_clearance_m,
        )
        with self._lock:
            self._frontier_evidence = evidence
        if command is None:
            self._audit_event("frontier_not_available", evidence=evidence)
            return
        result = self.arbiter.enqueue(command)
        self._audit_event(
            "frontier_queued",
            inserted=result.inserted,
            command=result.command,
            evidence=evidence,
        )

    def _dispatch_next(self) -> None:
        if self.executor.snapshot().get("active") is not None:
            return
        command = self.arbiter.next_for_dispatch()
        if command is None:
            return
        payload = navigation_payload_from_command(command)
        try:
            response = self.executor.submit(payload)
            self._audit_event(
                "shadow_dispatch_response",
                command_id=command["command_id"],
                response=response,
            )
            if response.get("accepted"):
                self.arbiter.mark_active(
                    command["command_id"], response=response
                )
            elif isinstance(self.arbiter.snapshot().get("active"), dict):
                self.arbiter.finish(
                    {
                        "command_id": command["command_id"],
                        "status": "REJECTED",
                        "message": str(response.get("message") or "shadow rejected"),
                    }
                )
        except Exception as exc:
            self._audit_event(
                "shadow_dispatch_exception",
                command_id=command.get("command_id"),
                error=repr(exc),
            )
            if isinstance(self.arbiter.snapshot().get("active"), dict):
                self.arbiter.finish(
                    {
                        "command_id": command["command_id"],
                        "status": "REJECTED",
                        "message": repr(exc),
                    }
                )

    def _queue_tick(self) -> None:
        self._discover_handoff()
        self._generate_frontier()
        self._dispatch_next()

    def summary(self, *, final: bool = False) -> dict[str, Any]:
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            endpoint_state = json.loads(json.dumps(self._endpoint_state))
            revision = dict(self._map_revision)
            frontier_evidence = json.loads(json.dumps(self._frontier_evidence))
            last_dispatch = json.loads(json.dumps(self._last_dispatch))
            safety = {
                "emergency_stop": self._emergency_stop,
                "auto_enable": self._auto_enable,
                "last_cmd_vel_max_abs": self._last_cmd_max_abs,
                "nonzero_cmd_vel_total": self._nonzero_cmd_total,
                "nonzero_cmd_vel_while_locked_count": self._nonzero_cmd_while_locked_count,
            }
            path = {
                "points": self._path_points,
                "length_m": self._path_length_m,
                "goal_reached": self._goal_reached,
                "navigation_state": self._navigation_state,
            }
        return {
            "schema_version": "g1_navigation_shadow_summary/v1",
            "shadow_only": True,
            "final": bool(final),
            "motion_publishers_created": False,
            "control_transports_created": False,
            "forbidden_operations": [
                "publish /g1pilot/goal",
                "publish /g1pilot/cancel",
                "publish /g1pilot/cmd_vel",
                "publish /g1pilot/auto_enable",
                "Token/5556/5557",
                "arm/unlock/Unitree commands",
            ],
            "started_wall_time": self._start_wall,
            "updated_wall_time": time.time(),
            "elapsed_sec": time.monotonic() - self._start_mono,
            "environment": {
                "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY"),
                "rmw_implementation": os.environ.get("RMW_IMPLEMENTATION"),
            },
            "topics": self.topics,
            "readiness": self.readiness(),
            "map": ({**snapshot.metadata(), **revision} if snapshot else None),
            "pose": {"frame_id": self._pose_frame, "xyt": list(pose)}
            if pose is not None
            else None,
            "safety": safety,
            "path": path,
            "publisher_endpoints": endpoint_state,
            "navigation_queue": self.arbiter.snapshot(),
            "navigation_executor": self.executor.snapshot(),
            "frontier_evidence": frontier_evidence,
            "last_would_send": last_dispatch or None,
            "artifacts": {
                "events_jsonl": str(self.audit.path),
                "summary_json": str(self.summary_path),
                "would_send_latest_json": str(self.latest_would_send_path),
            },
        }

    def _summary_tick(self) -> None:
        _atomic_json(self.summary_path, self.summary())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _atomic_json(self.summary_path, self.summary(final=True))
            self._audit_event("bridge_stopped", summary=str(self.summary_path))
        finally:
            self.audit.close()
            self.node.destroy_node()


def main() -> None:
    args = parse_args()
    if int(args.occupied_threshold) < 1 or int(args.occupied_threshold) > 100:
        raise SystemExit("--occupied-threshold must be in [1, 100]")
    if float(args.inflation_radius_m) < 0.0:
        raise SystemExit("--inflation-radius-m must be non-negative")
    if float(args.duration_sec) < 0.0:
        raise SystemExit("--duration-sec must be non-negative")
    try:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
    except ImportError as exc:
        raise SystemExit(
            "rclpy is unavailable; source /opt/ros/humble/setup.bash and use /usr/bin/python3"
        ) from exc

    rclpy.init()
    app: G1NavigationShadowNode | None = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        app = G1NavigationShadowNode(args)
        executor.add_node(app.node)
        deadline = (
            time.monotonic() + float(args.duration_sec)
            if float(args.duration_sec) > 0.0
            else None
        )
        print(
            "[g1-navigation-shadow] subscriptions active; no motion publisher exists",
            flush=True,
        )
        print(f"[g1-navigation-shadow] output={app.output_dir}", flush=True)
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            executor.spin_once(timeout_sec=0.20)
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None:
            app.close()
        executor.shutdown(timeout_sec=2.0)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
