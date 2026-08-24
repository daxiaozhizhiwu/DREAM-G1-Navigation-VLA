#!/usr/bin/env python3
"""Publish an isolated, zero-velocity G1Pilot fixture for shadow validation.

The fixture refuses ROS domain 0 and the real navigation domain 50.  Its topic
prefix defaults to ``/dream_shadow_fixture`` and it never publishes a goal,
cancel request, auto-enable true value, or non-zero velocity.
"""

from __future__ import annotations

import argparse
import math
import os
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=30.0)
    parser.add_argument("--topic-prefix", default="/dream_shadow_fixture")
    return parser.parse_args()


def _topic(prefix: str, suffix: str) -> str:
    return "/" + "/".join(
        part.strip("/") for part in (prefix, suffix) if part.strip("/")
    )


def main() -> None:
    args = parse_args()
    domain = str(os.environ.get("ROS_DOMAIN_ID") or "0").strip()
    if domain in {"0", "50"}:
        raise SystemExit(
            "fixture refuses ROS_DOMAIN_ID 0/50; use an isolated domain such as 151"
        )
    if float(args.duration_sec) <= 0.0:
        raise SystemExit("--duration-sec must be positive")

    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry, Path
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, String

    class FixtureNode(Node):
        def __init__(self) -> None:
            super().__init__(
                "g1_navigation_shadow_fixture",
                enable_rosout=False,
                start_parameter_services=False,
            )
            reliable = QoSProfile(depth=10)
            reliable.reliability = ReliabilityPolicy.RELIABLE
            map_qos = QoSProfile(depth=1)
            map_qos.reliability = ReliabilityPolicy.RELIABLE
            map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            prefix = str(args.topic_prefix)
            self.map_pub = self.create_publisher(
                OccupancyGrid, _topic(prefix, "g1pilot/navigation_map"), map_qos
            )
            self.pose_pub = self.create_publisher(
                Odometry, _topic(prefix, "lidar_odometry/pose_fixed"), reliable
            )
            self.scan_pub = self.create_publisher(
                LaserScan, _topic(prefix, "scan"), reliable
            )
            self.path_pub = self.create_publisher(
                Path, _topic(prefix, "g1pilot/path"), reliable
            )
            self.goal_reached_pub = self.create_publisher(
                Bool, _topic(prefix, "g1pilot/goal_reached"), reliable
            )
            self.navigation_state_pub = self.create_publisher(
                String, _topic(prefix, "g1pilot/navigation_state"), reliable
            )
            self.emergency_stop_pub = self.create_publisher(
                Bool, _topic(prefix, "g1pilot/emergency_stop"), reliable
            )
            self.auto_enable_pub = self.create_publisher(
                Bool, _topic(prefix, "g1pilot/auto_enable"), reliable
            )
            self.cmd_vel_pub = self.create_publisher(
                Twist, _topic(prefix, "g1pilot/cmd_vel"), reliable
            )
            self.map_message = self._build_map()
            self.create_timer(1.0, self.publish_map)
            self.create_timer(0.1, self.publish_pose_scan_safety)
            self.create_timer(0.05, self.publish_zero_cmd)
            self.create_timer(0.5, self.publish_path)
            self.publish_map()

        def _build_map(self) -> OccupancyGrid:
            width = 160
            height = 160
            message = OccupancyGrid()
            message.header.frame_id = "map"
            message.info.resolution = 0.05
            message.info.width = width
            message.info.height = height
            message.info.origin.position.x = -4.0
            message.info.origin.position.y = -4.0
            message.info.origin.orientation.w = 1.0
            data = [-1] * (width * height)
            for y_index in range(20, 140):
                for x_index in range(20, 140):
                    data[y_index * width + x_index] = 0
            # Two small known obstacles exercise the 0.40 m inflation gate
            # while leaving a connected frontier around the explored region.
            for center_x, center_y in ((65, 80), (105, 95)):
                for y_index in range(center_y - 3, center_y + 4):
                    for x_index in range(center_x - 3, center_x + 4):
                        data[y_index * width + x_index] = 100
            message.data = data
            return message

        def publish_map(self) -> None:
            self.map_message.header.stamp = self.get_clock().now().to_msg()
            self.map_pub.publish(self.map_message)

        def publish_pose_scan_safety(self) -> None:
            stamp = self.get_clock().now().to_msg()
            odometry = Odometry()
            odometry.header.frame_id = "map"
            odometry.child_frame_id = "base_link"
            odometry.header.stamp = stamp
            odometry.pose.pose.orientation.w = 1.0
            self.pose_pub.publish(odometry)

            scan = LaserScan()
            scan.header.frame_id = "base_link"
            scan.header.stamp = stamp
            scan.angle_min = -math.pi
            scan.angle_max = math.pi
            scan.angle_increment = 2.0 * math.pi / 360.0
            scan.time_increment = 0.0
            scan.scan_time = 0.1
            scan.range_min = 0.10
            scan.range_max = 12.0
            scan.ranges = [3.0] * 360
            self.scan_pub.publish(scan)
            self.emergency_stop_pub.publish(Bool(data=True))
            self.auto_enable_pub.publish(Bool(data=False))
            self.goal_reached_pub.publish(Bool(data=False))
            self.navigation_state_pub.publish(String(data="HOLD_OPERATOR_LOCKED"))

        def publish_zero_cmd(self) -> None:
            self.cmd_vel_pub.publish(Twist())

        def publish_path(self) -> None:
            message = Path()
            message.header.frame_id = "map"
            message.header.stamp = self.get_clock().now().to_msg()
            for index in range(11):
                pose = PoseStamped()
                pose.header = message.header
                pose.pose.position.x = index * 0.1
                pose.pose.orientation.w = 1.0
                message.poses.append(pose)
            self.path_pub.publish(message)

    rclpy.init()
    node = FixtureNode()
    deadline = time.monotonic() + float(args.duration_sec)
    print(
        f"[shadow-fixture] isolated domain={domain} prefix={args.topic_prefix}",
        flush=True,
    )
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
