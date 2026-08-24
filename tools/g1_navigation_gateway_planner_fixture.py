#!/usr/bin/env python3
"""Isolated-DDS fixture for the navigation host gateway plus global planner.

This is not a replacement for the navigation team's module.  It exists only
to exercise the documented cross-host topic contract while that host is
offline.  It refuses normal ROS domains and never publishes Twist/cmd_vel.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ACK = "ISOLATED_NO_G1_NO_NAV2POINT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-sec", type=float, default=20.0)
    parser.add_argument("--inflation-radius-m", type=float, default=0.50)
    return parser.parse_args()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def validate_isolation() -> int:
    domain = int(os.environ.get("ROS_DOMAIN_ID", "0"))
    if not 100 <= domain <= 232:
        raise RuntimeError("fixture requires ROS_DOMAIN_ID in [100,232]")
    if os.environ.get("DREAM_ISOLATED_DDS_NAVIGATION_ACK") != ACK:
        raise RuntimeError("isolated fixture acknowledgement missing")
    return domain


class Fixture:
    def __init__(self, args: argparse.Namespace) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float32, String

        self.args = args
        self.node = Node(
            "documented_navigation_gateway_planner_fixture",
            enable_rosout=False,
            start_parameter_services=False,
        )
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable = QoSProfile(depth=20)
        reliable.reliability = ReliabilityPolicy.RELIABLE
        self.types = {
            "Bool": Bool,
            "String": String,
            "Odometry": Odometry,
            "Path": RosPath,
        }
        self.values: dict[str, Any] = {}
        self.received_mono: dict[str, float] = {}
        for name, topic, message_type, qos in (
            ("map_id", "/perception_navigation/map_id", String, transient),
            ("map", "/perception_navigation/map", OccupancyGrid, transient),
            ("localization_session_id", "/perception_navigation/localization_session_id", String, transient),
            ("pose", "/perception_navigation/pose", PoseWithCovarianceStamped, reliable),
            ("confidence", "/perception_navigation/confidence", Float32, reliable),
            ("heartbeat", "/perception_navigation/heartbeat", Bool, reliable),
            ("goal", "/perception_navigation/goal", PoseStamped, reliable),
            ("auto_enable", "/g1pilot/auto_enable", Bool, reliable),
            ("emergency_stop", "/g1pilot/emergency_stop", Bool, reliable),
        ):
            self.node.create_subscription(
                message_type,
                topic,
                lambda message, key=name: self._receive(key, message),
                qos,
            )
        self.ready_pub = self.node.create_publisher(Bool, "/perception_navigation/ready", reliable)
        self.status_pub = self.node.create_publisher(String, "/perception_navigation/status", reliable)
        self.map_pub = self.node.create_publisher(OccupancyGrid, "/g1pilot/navigation_map", transient)
        self.pose_pub = self.node.create_publisher(Odometry, "/lidar_odometry/pose_fixed", reliable)
        self.goal_pub = self.node.create_publisher(PoseStamped, "/g1pilot/goal", reliable)
        self.path_pub = self.node.create_publisher(RosPath, "/g1pilot/path", reliable)
        self.path_points = 0
        self.plan_reason = "waiting_for_inputs"
        self.goal_signature: tuple[float, float] | None = None

    def _receive(self, name: str, message: Any) -> None:
        self.values[name] = message
        self.received_mono[name] = time.monotonic()

    def ready(self) -> bool:
        required = {
            "map_id", "map", "localization_session_id", "pose", "confidence",
            "heartbeat", "auto_enable", "emergency_stop",
        }
        if not required.issubset(self.values):
            return False
        if float(self.values["confidence"].data) < 0.70:
            return False
        if self.values["heartbeat"].data is not True:
            return False
        if self.values["auto_enable"].data is not True:
            return False
        if self.values["emergency_stop"].data is not False:
            return False
        now = time.monotonic()
        return all(now - self.received_mono[name] <= 0.75 for name in required - {"map_id", "map", "localization_session_id"})

    def _legacy_pose(self) -> Any:
        source = self.values["pose"]
        result = self.types["Odometry"]()
        result.header = source.header
        result.child_frame_id = "base_footprint"
        result.pose = source.pose
        return result

    def _plan(self, goal: Any) -> Any | None:
        occupancy = self.values["map"]
        pose = self.values["pose"].pose.pose.position
        width, height = int(occupancy.info.width), int(occupancy.info.height)
        resolution = float(occupancy.info.resolution)
        origin_x = float(occupancy.info.origin.position.x)
        origin_y = float(occupancy.info.origin.position.y)
        raw = np.asarray(occupancy.data, dtype=np.int16).reshape((height, width))
        free = (raw >= 0) & (raw < 50)
        inflation_cells = max(1, int(math.ceil(self.args.inflation_radius_m / resolution)))
        distance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
        safe = free & (distance >= inflation_cells)

        def rc(x: float, y: float) -> tuple[int, int]:
            return (
                int(math.floor((y - origin_y) / resolution)),
                int(math.floor((x - origin_x) / resolution)),
            )

        start = rc(float(pose.x), float(pose.y))
        target = rc(float(goal.pose.position.x), float(goal.pose.position.y))
        if not (
            0 <= start[0] < height and 0 <= start[1] < width
            and 0 <= target[0] < height and 0 <= target[1] < width
            and safe[start] and safe[target]
        ):
            self.plan_reason = "start_or_goal_not_safe_free"
            return None
        queue = deque([start])
        previous: dict[tuple[int, int], tuple[int, int]] = {}
        seen = {start}
        while queue:
            current = queue.popleft()
            if current == target:
                break
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                candidate = (current[0] + dr, current[1] + dc)
                if not (0 <= candidate[0] < height and 0 <= candidate[1] < width):
                    continue
                if candidate in seen or not safe[candidate]:
                    continue
                seen.add(candidate)
                previous[candidate] = current
                queue.append(candidate)
        if target not in seen:
            self.plan_reason = "no_path"
            return None
        cells = [target]
        while cells[-1] != start:
            cells.append(previous[cells[-1]])
        cells.reverse()
        path = self.types["Path"]()
        path.header.stamp = self.node.get_clock().now().to_msg()
        path.header.frame_id = "map"
        PoseStamped = type(goal)
        for row, col in cells[:: max(1, len(cells) // 200)]:
            item = PoseStamped()
            item.header = path.header
            item.pose.position.x = origin_x + (col + 0.5) * resolution
            item.pose.position.y = origin_y + (row + 0.5) * resolution
            item.pose.orientation.w = 1.0
            path.poses.append(item)
        path.poses.append(goal)
        self.path_points = len(path.poses)
        self.plan_reason = "path_planned"
        return path

    def cycle(self) -> None:
        Bool = self.types["Bool"]
        String = self.types["String"]
        ready = self.ready()
        self.ready_pub.publish(Bool(data=ready))
        self.status_pub.publish(String(data=self.plan_reason if ready else "waiting_for_safe_fresh_contract"))
        if not ready:
            return
        self.map_pub.publish(self.values["map"])
        self.pose_pub.publish(self._legacy_pose())
        goal = self.values.get("goal")
        if goal is None:
            return
        signature = (float(goal.pose.position.x), float(goal.pose.position.y))
        if signature == self.goal_signature:
            return
        self.goal_signature = signature
        self.goal_pub.publish(goal)
        path = self._plan(goal)
        if path is not None:
            self.path_pub.publish(path)
            self.status_pub.publish(
                self.types["String"](data=self.plan_reason)
            )

    def summary(self, domain: int) -> dict[str, Any]:
        own_topics = sorted(
            [
                self.ready_pub.topic_name,
                self.status_pub.topic_name,
                self.map_pub.topic_name,
                self.pose_pub.topic_name,
                self.goal_pub.topic_name,
                self.path_pub.topic_name,
            ]
        )
        return {
            "schema_version": "dream/documented-navigation-gateway-planner-fixture/v1",
            "ok": self.path_points > 1,
            "fixture_only": True,
            "ros_domain_id": domain,
            "received": sorted(self.values),
            "gateway_ready": self.ready(),
            "path_points": self.path_points,
            "plan_reason": self.plan_reason,
            "own_publisher_topics": own_topics,
            "cmd_vel_publisher": False,
            "nav2point_started": False,
            "token_started": False,
            "sonic_started": False,
            "direct_g1_connection": False,
        }


def main() -> int:
    args = parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    domain = validate_isolation()
    import rclpy

    rclpy.init(args=None)
    fixture = Fixture(args)
    deadline = time.monotonic() + max(1.0, args.duration_sec)
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(fixture.node, timeout_sec=0.05)
            fixture.cycle()
            if fixture.path_points > 1:
                time.sleep(0.5)
                break
        summary = fixture.summary(domain)
        atomic_json(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["ok"] else 1
    finally:
        fixture.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
