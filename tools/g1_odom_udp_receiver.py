#!/usr/bin/env python3
"""Receive UDP JSON odometry from G1 and republish it as nav_msgs/Odometry."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import socket
import time
from pathlib import Path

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


def quaternion_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def dict_to_odom(
    data: dict,
    *,
    override_frame_id: str = "",
    override_child_frame_id: str = "",
    project_planar: bool = False,
) -> Odometry:
    msg = Odometry()
    stamp = data.get("stamp", {})
    msg.header.stamp.sec = int(stamp.get("sec", 0))
    msg.header.stamp.nanosec = int(stamp.get("nanosec", 0))
    msg.header.frame_id = override_frame_id or str(data.get("frame_id", "odom"))
    msg.child_frame_id = override_child_frame_id or str(data.get("child_frame_id", "base_link"))

    pose = data.get("pose", {})
    pos = pose.get("position", {})
    ori = pose.get("orientation", {})
    msg.pose.pose.position.x = float(pos.get("x", 0.0))
    msg.pose.pose.position.y = float(pos.get("y", 0.0))
    source_q = (
        float(ori.get("x", 0.0)),
        float(ori.get("y", 0.0)),
        float(ori.get("z", 0.0)),
        float(ori.get("w", 1.0)),
    )
    if project_planar:
        yaw = quaternion_yaw(*source_q)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = math.sin(0.5 * yaw)
        msg.pose.pose.orientation.w = math.cos(0.5 * yaw)
    else:
        msg.pose.pose.position.z = float(pos.get("z", 0.0))
        msg.pose.pose.orientation.x = source_q[0]
        msg.pose.pose.orientation.y = source_q[1]
        msg.pose.pose.orientation.z = source_q[2]
        msg.pose.pose.orientation.w = source_q[3]
    pose_cov = pose.get("covariance", [])
    if len(pose_cov) == 36:
        msg.pose.covariance = [float(v) for v in pose_cov]

    twist = data.get("twist", {})
    linear = twist.get("linear", {})
    angular = twist.get("angular", {})
    msg.twist.twist.linear.x = float(linear.get("x", 0.0))
    msg.twist.twist.linear.y = float(linear.get("y", 0.0))
    msg.twist.twist.linear.z = float(linear.get("z", 0.0))
    msg.twist.twist.angular.x = float(angular.get("x", 0.0))
    msg.twist.twist.angular.y = float(angular.get("y", 0.0))
    msg.twist.twist.angular.z = float(angular.get("z", 0.0))
    twist_cov = twist.get("covariance", [])
    if len(twist_cov) == 36:
        msg.twist.covariance = [float(v) for v in twist_cov]
    return msg


class OdomUdpReceiver(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("g1_odom_udp_receiver")
        self._publisher = self.create_publisher(Odometry, args.publish_topic, make_qos(args.qos_reliability))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((args.bind, args.port))
        self._sock.settimeout(0.1)
        self._received = 0
        self._last_log = time.time()
        self._received_since_log = 0
        self._invalid_packets = 0
        self._recent_receive_times: deque[float] = deque()
        self._latest_source_stamp_sec: float | None = None
        self._latest_source_frame_id = ""
        self._latest_source_child_frame_id = ""
        self._report_path = Path(args.report).expanduser().resolve() if args.report else None
        self._override_frame_id = str(args.override_frame_id)
        self._override_child_frame_id = str(args.override_child_frame_id)
        self._project_planar = bool(args.project_planar)
        self._started_wall = time.time()
        self._last_report_wall = 0.0
        self.create_timer(0.01, self._poll)
        self.get_logger().info(
            f"listening on udp://{args.bind}:{args.port}, publishing {args.publish_topic} qos={args.qos_reliability}"
        )

    def _poll(self) -> None:
        while True:
            try:
                packet, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                break
            try:
                data = json.loads(packet.decode("utf-8"))
                message = dict_to_odom(
                    data,
                    override_frame_id=self._override_frame_id,
                    override_child_frame_id=self._override_child_frame_id,
                    project_planar=self._project_planar,
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                self._invalid_packets += 1
                continue
            self._publisher.publish(message)
            self._received += 1
            self._received_since_log += 1
            now = time.time()
            self._recent_receive_times.append(now)
            while self._recent_receive_times and now - self._recent_receive_times[0] > 5.0:
                self._recent_receive_times.popleft()
            stamp = data.get("stamp") or {}
            try:
                self._latest_source_stamp_sec = float(stamp.get("sec", 0)) + float(
                    stamp.get("nanosec", 0)
                ) * 1e-9
            except (TypeError, ValueError):
                self._latest_source_stamp_sec = None
            self._latest_source_frame_id = str(data.get("frame_id") or "")
            self._latest_source_child_frame_id = str(data.get("child_frame_id") or "")
            if self._report_path is not None and now - self._last_report_wall >= 1.0:
                self._write_report(now)
            if now - self._last_log >= 5.0:
                rate = self._received_since_log / (now - self._last_log)
                self.get_logger().info(
                    f"received {self._received} odom packets, recent_rate={rate:.2f} Hz, last_from={addr[0]}:{addr[1]}"
                )
                self._last_log = now
                self._received_since_log = 0

    def _write_report(self, now: float | None = None) -> None:
        if self._report_path is None:
            return
        now = time.time() if now is None else float(now)
        times = list(self._recent_receive_times)
        rate_hz = 0.0
        if len(times) >= 2 and times[-1] > times[0]:
            rate_hz = (len(times) - 1) / (times[-1] - times[0])
        latest_receive_age_sec = None if not times else max(0.0, now - times[-1])
        source_stamp_age_sec = (
            None
            if self._latest_source_stamp_sec is None
            else max(0.0, now - self._latest_source_stamp_sec)
        )
        payload = {
            "schema_version": "dream/g1-odom-udp-receiver/v1",
            "ready": self._received >= 3 and latest_receive_age_sec is not None and latest_receive_age_sec <= 2.0,
            "received_packets": self._received,
            "invalid_packets": self._invalid_packets,
            "recent_rate_hz": rate_hz,
            "latest_receive_age_sec": latest_receive_age_sec,
            "latest_source_stamp_age_sec": source_stamp_age_sec,
            "source_frame_id": self._latest_source_frame_id,
            "source_child_frame_id": self._latest_source_child_frame_id,
            "published_frame_id": self._override_frame_id or self._latest_source_frame_id,
            "published_child_frame_id": (
                self._override_child_frame_id or self._latest_source_child_frame_id
            ),
            "project_planar": self._project_planar,
            "uptime_sec": max(0.0, now - self._started_wall),
            "updated_wall_time": now,
        }
        self._report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._report_path.with_name(
            f".{self._report_path.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self._report_path)
        self._last_report_wall = now


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=56010)
    parser.add_argument("--publish-topic", default="/g1_relay/odom")
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--override-frame-id", default="")
    parser.add_argument("--override-child-frame-id", default="")
    parser.add_argument(
        "--project-planar",
        action="store_true",
        help="Publish x/y/yaw with z/roll/pitch projected to the map ground plane.",
    )
    parser.add_argument("--report", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = OdomUdpReceiver(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._write_report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
