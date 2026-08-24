#!/usr/bin/env python3
"""Relay gateway-authoritative fixed-map odometry to the Token input topic.

This node republishes nav_msgs/Odometry only. It creates no velocity, goal,
Token, joint, enable, emergency-stop, service, or action publisher.
"""

from __future__ import annotations

import argparse

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy


def reliable(depth: int = 1) -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


class FixedPoseOdomRelay(Node):
    def __init__(self, input_topic: str, output_topic: str) -> None:
        super().__init__("g1_fixed_pose_navigation_odom_relay")
        self.publisher = self.create_publisher(Odometry, output_topic, reliable())
        self.count = 0

        def receive(message: Odometry) -> None:
            if message.header.frame_id.lstrip("/") != "map":
                self.get_logger().error(
                    f"rejecting non-map fixed pose frame: {message.header.frame_id!r}"
                )
                return
            self.publisher.publish(message)
            self.count += 1
            if self.count == 1:
                self.get_logger().info(
                    f"relaying {input_topic} -> {output_topic}; no motion publishers"
                )

        self.subscription = self.create_subscription(
            Odometry, input_topic, receive, reliable(10)
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-topic", default="/lidar_odometry/pose_fixed")
    parser.add_argument("--output-topic", default="/g1pilot/navigation_odom")
    args = parser.parse_args()
    rclpy.init()
    node = FixedPoseOdomRelay(args.input_topic, args.output_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
