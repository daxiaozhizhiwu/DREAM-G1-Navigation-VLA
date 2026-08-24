#!/usr/bin/env python3
"""One-shot VLA-host wrapper for /nav_done -> command -> /grasp_done.

This file is inert until an operator explicitly launches it on the VLA host.
It uses only std_msgs/Bool with reliable, volatile, depth-10 QoS.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-done-topic", default="/nav_done")
    parser.add_argument("--grasp-done-topic", default="/grasp_done")
    parser.add_argument("--nav-wait-timeout-sec", type=float, default=0.0)
    parser.add_argument("vla_command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.vla_command[:1] == ["--"]:
        args.vla_command = args.vla_command[1:]
    if not args.vla_command:
        parser.error("provide -- followed by the existing VLA command")
    for label, topic in (
        ("nav_done", args.nav_done_topic),
        ("grasp_done", args.grasp_done_topic),
    ):
        if not str(topic).startswith("/"):
            parser.error(f"{label} topic must be absolute")
    if args.nav_wait_timeout_sec < 0.0:
        parser.error("--nav-wait-timeout-sec must be non-negative")
    return args


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = Node("g1_vla_demo_wrapper")
    qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )
    nav_ready = {"value": False}

    def on_nav_done(message: Bool) -> None:
        if message.data and not nav_ready["value"]:
            nav_ready["value"] = True

    subscription = node.create_subscription(
        Bool, args.nav_done_topic, on_nav_done, qos
    )
    grasp_pub = node.create_publisher(Bool, args.grasp_done_topic, qos)
    started = time.monotonic()
    node.get_logger().info(
        f"waiting for one fresh {args.nav_done_topic}=true"
    )
    try:
        while rclpy.ok() and not nav_ready["value"]:
            rclpy.spin_once(node, timeout_sec=0.2)
            if (
                args.nav_wait_timeout_sec > 0.0
                and time.monotonic() - started >= args.nav_wait_timeout_sec
            ):
                node.get_logger().error(
                    "nav_done timeout; VLA command was not started"
                )
                return 124
        if not nav_ready["value"]:
            return 130

        node.get_logger().info("fresh nav_done accepted; starting VLA command once")
        result = subprocess.run(args.vla_command, check=False)
        if result.returncode != 0:
            node.get_logger().error(
                f"VLA exited {result.returncode}; grasp_done will not be published"
            )
            return result.returncode or 1

        deadline = time.monotonic() + 10.0
        while grasp_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if grasp_pub.get_subscription_count() == 0:
            node.get_logger().error(
                "no grasp_done subscriber; refusing to report success"
            )
            return 3
        for _ in range(3):
            grasp_pub.publish(Bool(data=True))
            rclpy.spin_once(node, timeout_sec=0.1)
            time.sleep(0.2)
        node.get_logger().info("grasp_done published; wrapper exiting 0")
        return 0
    except KeyboardInterrupt:
        node.get_logger().warning("interrupted; grasp_done was not fabricated")
        return 130
    finally:
        _ = subscription
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
