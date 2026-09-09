#!/usr/bin/env python3
"""Publish one G1 navigation goal or cancel request with an explicit safety ack."""

from __future__ import annotations

import argparse
import math
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("x", nargs="?", type=float)
    parser.add_argument("y", nargs="?", type=float)
    parser.add_argument("--yaw-deg", type=float)
    parser.add_argument("--cancel", action="store_true")
    parser.add_argument(
        "--send",
        action="store_true",
        help="required acknowledgement because a published goal may move the robot",
    )
    args = parser.parse_args()
    if not args.send:
        parser.error("refusing to publish without --send")
    if args.cancel:
        if args.x is not None or args.y is not None or args.yaw_deg is not None:
            parser.error("--cancel cannot be combined with a pose")
    elif args.x is None or args.y is None:
        parser.error("x and y are required unless --cancel is used")
    for value in (args.x, args.y, args.yaw_deg):
        if value is not None and not math.isfinite(value):
            parser.error("coordinates and yaw must be finite")
    return args


def main() -> int:
    args = parse_args()
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from std_msgs.msg import Bool
    except ImportError as exc:
        print("Source /opt/ros/humble/setup.bash before running this tool.", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1

    rclpy.init()
    node = Node("g1_navigation_goal_sender")
    try:
        if args.cancel:
            publisher = node.create_publisher(Bool, "/g1pilot/cancel", 10)
            message = Bool(data=True)
            label = "cancel"
        else:
            publisher = node.create_publisher(PoseStamped, "/g1pilot/goal", 10)
            message = PoseStamped()
            message.header.frame_id = "map"
            message.header.stamp = node.get_clock().now().to_msg()
            message.pose.position.x = float(args.x)
            message.pose.position.y = float(args.y)
            if args.yaw_deg is not None:
                yaw = math.radians(args.yaw_deg)
                message.pose.orientation.z = math.sin(yaw / 2.0)
                message.pose.orientation.w = math.cos(yaw / 2.0)
            # All-zero orientation intentionally means position-only navigation.
            label = f"goal x={args.x:.3f}, y={args.y:.3f}, yaw={args.yaw_deg}"

        deadline = time.monotonic() + 2.0
        while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if publisher.get_subscription_count() == 0:
            print("No navigation subscriber discovered; nothing published.", file=sys.stderr)
            return 2
        publisher.publish(message)
        rclpy.spin_once(node, timeout_sec=0.2)
        print(f"Published {label}")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())

