#!/usr/bin/env python3
"""Simulate G1Pilot goal/path/result topics on a non-robot ROS domain.

The fixture refuses domains 0 and 50.  It never connects to Token, SONIC, NX,
or Unitree; it only acknowledges a received high-level PoseStamped with a
synthetic path and goal_reached result so the active bridge can be tested
end-to-end without physical motion.
"""

from __future__ import annotations

import argparse
import math
import os
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=15.0)
    parser.add_argument("--topic-prefix", default="/dream_active_fixture")
    parser.add_argument("--result-delay-sec", type=float, default=0.5)
    return parser.parse_args()


def topic(prefix: str, suffix: str) -> str:
    return "/" + "/".join(
        part.strip("/") for part in (prefix, suffix) if part.strip("/")
    )


def main() -> None:
    args = parse_args()
    domain = str(os.environ.get("ROS_DOMAIN_ID") or "0").strip()
    if domain in {"0", "50"}:
        raise SystemExit(
            "active fixture refuses ROS_DOMAIN_ID 0/50; use an isolated domain"
        )
    if args.duration_sec <= 0.0 or args.result_delay_sec < 0.0:
        raise SystemExit("duration must be positive and result delay non-negative")

    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry, Path
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, String

    class ActiveFixture(Node):
        def __init__(self) -> None:
            super().__init__(
                "g1_navigation_active_fixture",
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
                OccupancyGrid, topic(prefix, "g1pilot/navigation_map"), map_qos
            )
            self.pose_pub = self.create_publisher(
                Odometry, topic(prefix, "lidar_odometry/pose_fixed"), reliable
            )
            self.scan_pub = self.create_publisher(
                LaserScan, topic(prefix, "scan"), reliable
            )
            self.path_pub = self.create_publisher(
                Path, topic(prefix, "g1pilot/path"), reliable
            )
            self.goal_reached_pub = self.create_publisher(
                Bool, topic(prefix, "g1pilot/goal_reached"), reliable
            )
            self.navigation_state_pub = self.create_publisher(
                String, topic(prefix, "g1pilot/navigation_state"), reliable
            )
            self.estop_pub = self.create_publisher(
                Bool, topic(prefix, "g1pilot/emergency_stop"), reliable
            )
            self.enable_pub = self.create_publisher(
                Bool, topic(prefix, "g1pilot/auto_enable"), reliable
            )
            self.cmd_pub = self.create_publisher(
                Twist, topic(prefix, "g1pilot/cmd_vel"), reliable
            )
            self.create_subscription(
                PoseStamped,
                topic(prefix, "g1pilot/goal"),
                self.on_goal,
                reliable,
            )
            self.create_subscription(
                Bool,
                topic(prefix, "g1pilot/cancel"),
                self.on_cancel,
                reliable,
            )
            self.create_subscription(
                Bool,
                topic(prefix, "g1pilot/emergency_stop_request"),
                self.on_estop_request,
                reliable,
            )
            self.map_message = self.build_map()
            self.pending_goal: PoseStamped | None = None
            self.goal_received_mono = 0.0
            self.goal_count = 0
            self.canceled = False
            self.create_timer(1.0, self.publish_map)
            self.create_timer(0.1, self.publish_inputs)
            self.create_timer(0.05, self.publish_zero_cmd)
            self.create_timer(0.05, self.maybe_complete)
            self.publish_map()

        @staticmethod
        def build_map() -> OccupancyGrid:
            width = height = 160
            message = OccupancyGrid()
            message.header.frame_id = "map"
            message.info.resolution = 0.05
            message.info.width = width
            message.info.height = height
            message.info.origin.position.x = -4.0
            message.info.origin.position.y = -4.0
            message.info.origin.orientation.w = 1.0
            data = [-1] * (width * height)
            for row in range(16, 144):
                for column in range(16, 144):
                    data[row * width + column] = 0
            message.data = data
            return message

        def publish_map(self) -> None:
            self.map_message.header.stamp = self.get_clock().now().to_msg()
            self.map_pub.publish(self.map_message)

        def publish_inputs(self) -> None:
            stamp = self.get_clock().now().to_msg()
            odometry = Odometry()
            odometry.header.frame_id = "map"
            odometry.child_frame_id = "base_footprint"
            odometry.header.stamp = stamp
            odometry.pose.pose.orientation.w = 1.0
            self.pose_pub.publish(odometry)
            scan = LaserScan()
            scan.header.frame_id = "base_footprint"
            scan.header.stamp = stamp
            scan.angle_min = -math.pi
            scan.angle_max = math.pi
            scan.angle_increment = 2.0 * math.pi / 360.0
            scan.range_min = 0.10
            scan.range_max = 12.0
            scan.ranges = [3.0] * 360
            self.scan_pub.publish(scan)
            self.estop_pub.publish(Bool(data=False))
            self.enable_pub.publish(Bool(data=True))
            self.navigation_state_pub.publish(String(data="FORWARD_NORMAL"))

        def publish_zero_cmd(self) -> None:
            # This fixture simulates the high-level protocol, not chassis
            # movement.  A single zero Twist publisher satisfies graph audits.
            self.cmd_pub.publish(Twist())

        def on_goal(self, message: PoseStamped) -> None:
            self.pending_goal = message
            self.goal_received_mono = time.monotonic()
            self.goal_count += 1
            self.canceled = False
            path = Path()
            path.header.frame_id = message.header.frame_id
            path.header.stamp = self.get_clock().now().to_msg()
            start = PoseStamped()
            start.header = path.header
            start.pose.orientation.w = 1.0
            path.poses.append(start)
            endpoint = PoseStamped()
            endpoint.header = path.header
            endpoint.pose = message.pose
            path.poses.append(endpoint)
            self.path_pub.publish(path)

        def on_cancel(self, message: Bool) -> None:
            if message.data:
                self.canceled = True
                self.pending_goal = None

        def on_estop_request(self, _message: Bool) -> None:
            # The isolated fixture records no physical state.  Shutdown tests
            # merely need a valid subscription endpoint for this topic.
            return

        def maybe_complete(self) -> None:
            if self.pending_goal is None or self.canceled:
                return
            if time.monotonic() - self.goal_received_mono < args.result_delay_sec:
                return
            self.goal_reached_pub.publish(Bool(data=True))
            self.navigation_state_pub.publish(String(data="GOAL_REACHED"))
            self.pending_goal = None

    rclpy.init()
    node = ActiveFixture()
    deadline = time.monotonic() + args.duration_sec
    print(
        f"[active-fixture] isolated domain={domain} prefix={args.topic_prefix}",
        flush=True,
    )
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"[active-fixture] goals_received={node.goal_count}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
