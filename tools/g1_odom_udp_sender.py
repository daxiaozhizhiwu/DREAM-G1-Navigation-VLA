#!/usr/bin/env python3
"""Forward a local ROS2 nav_msgs/Odometry topic to a host over UDP JSON.

Run this on the G1 NX side when built-in odom topics are visible locally but
do not deliver samples to the host over WiFi DDS.
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy


def make_qos(reliability: str) -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT if reliability == "best_effort" else ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )


def odom_to_dict(msg: Odometry) -> dict:
    return {
        "stamp": {
            "sec": int(msg.header.stamp.sec),
            "nanosec": int(msg.header.stamp.nanosec),
        },
        "frame_id": msg.header.frame_id,
        "child_frame_id": msg.child_frame_id,
        "pose": {
            "position": {
                "x": float(msg.pose.pose.position.x),
                "y": float(msg.pose.pose.position.y),
                "z": float(msg.pose.pose.position.z),
            },
            "orientation": {
                "x": float(msg.pose.pose.orientation.x),
                "y": float(msg.pose.pose.orientation.y),
                "z": float(msg.pose.pose.orientation.z),
                "w": float(msg.pose.pose.orientation.w),
            },
            "covariance": [float(v) for v in msg.pose.covariance],
        },
        "twist": {
            "linear": {
                "x": float(msg.twist.twist.linear.x),
                "y": float(msg.twist.twist.linear.y),
                "z": float(msg.twist.twist.linear.z),
            },
            "angular": {
                "x": float(msg.twist.twist.angular.x),
                "y": float(msg.twist.twist.angular.y),
                "z": float(msg.twist.twist.angular.z),
            },
            "covariance": [float(v) for v in msg.twist.covariance],
        },
    }


class OdomUdpSender(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("g1_odom_udp_sender")
        self._target = (args.host, args.port)
        self._timestamp_mode = str(args.timestamp_mode)
        self._min_send_period = 0.0 if args.max_send_hz <= 0 else 1.0 / float(args.max_send_hz)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._seq = 0
        self._last_send_wall = 0.0
        self._latest_source_wall_offset = 0.0
        self._last_log = time.time()
        self._sent_since_log = 0
        self.create_subscription(Odometry, args.odom_topic, self._on_odom, make_qos(args.qos_reliability))
        self.get_logger().info(
            f"forwarding {args.odom_topic} to udp://{args.host}:{args.port} qos={args.qos_reliability}"
        )

    def _on_odom(self, msg: Odometry) -> None:
        now = time.monotonic()
        if self._min_send_period > 0 and now - self._last_send_wall < self._min_send_period:
            return
        self._last_send_wall = now
        payload = odom_to_dict(msg)
        source_stamp = dict(payload["stamp"])
        source_stamp_sec = float(source_stamp["sec"]) + float(source_stamp["nanosec"]) * 1e-9
        wall_stamp_sec = time.time()
        self._latest_source_wall_offset = source_stamp_sec - wall_stamp_sec
        payload["source_stamp"] = source_stamp
        payload["timestamp_mode"] = self._timestamp_mode
        if self._timestamp_mode == "wall":
            wall_sec = int(wall_stamp_sec)
            payload["stamp"] = {
                "sec": wall_sec,
                "nanosec": int(round((wall_stamp_sec - wall_sec) * 1e9)),
            }
        payload["seq"] = self._seq
        self._seq += 1
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._sock.sendto(data, self._target)
        self._sent_since_log += 1
        now = time.time()
        if now - self._last_log >= 5.0:
            rate = self._sent_since_log / (now - self._last_log)
            self.get_logger().info(
                f"sent {self._seq} odom packets, recent_rate={rate:.2f} Hz "
                f"timestamp_mode={self._timestamp_mode} source_minus_wall={self._latest_source_wall_offset:.3f}s"
            )
            self._last_log = now
            self._sent_since_log = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--odom-topic", default="/dog_odom")
    parser.add_argument("--host", required=True, help="Host WiFi IP that receives UDP packets.")
    parser.add_argument("--port", type=int, default=56010)
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--max-send-hz", type=float, default=20.0, help="Limit UDP output rate. 0 disables throttling.")
    parser.add_argument(
        "--timestamp-mode",
        choices=["source", "wall"],
        default="source",
        help="Use the ROS message header stamp or G1 system wall clock in outgoing packets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = OdomUdpSender(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
