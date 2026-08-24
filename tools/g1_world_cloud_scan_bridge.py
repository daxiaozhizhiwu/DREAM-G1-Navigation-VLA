#!/usr/bin/env python3
"""Build the navigation safety LaserScan from same-stamp FAST-LIO world data."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String


def stamp_seconds(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


def yaw_from_odometry(message: Odometry) -> float:
    q = message.pose.pose.orientation
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def world_points_to_scan(
    xyz: np.ndarray,
    odom_xy_yaw: tuple[float, float, float],
    *,
    yaw_offset: float,
    min_height: float,
    max_height: float,
    range_min: float,
    range_max: float,
    bins: int,
) -> np.ndarray:
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    x, y, yaw = odom_xy_yaw
    physical_yaw = yaw + float(yaw_offset)
    cosine, sine = math.cos(physical_yaw), math.sin(physical_yaw)
    dx = points[:, 0] - float(x)
    dy = points[:, 1] - float(y)
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    planar_range = np.hypot(local_x, local_y)
    valid = (
        (points[:, 2] >= float(min_height))
        & (points[:, 2] <= float(max_height))
        & (planar_range >= float(range_min))
        & (planar_range <= float(range_max))
    )
    local_x, local_y, planar_range = (
        local_x[valid], local_y[valid], planar_range[valid]
    )
    ranges = np.full(int(bins), np.inf, dtype=np.float32)
    if len(planar_range):
        angles = np.arctan2(local_y, local_x)
        indices = np.floor(
            (angles + math.pi) * int(bins) / (2.0 * math.pi)
        ).astype(np.int64)
        indices = np.clip(indices, 0, int(bins) - 1)
        np.minimum.at(ranges, indices, planar_range.astype(np.float32))
    return ranges


class WorldCloudScanBridge(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("g1_world_cloud_scan_bridge")
        self.args = args
        self.odom_history: deque[tuple[float, tuple[float, float, float]]] = deque(
            maxlen=200
        )
        self.last_cloud_wall_time = 0.0
        self.last_skew = None
        sensor = QoSProfile(depth=10)
        sensor.reliability = ReliabilityPolicy.BEST_EFFORT
        sensor.durability = DurabilityPolicy.VOLATILE
        reliable = QoSProfile(depth=10)
        reliable.reliability = ReliabilityPolicy.RELIABLE
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(Odometry, args.odom_topic, self.on_odom, sensor)
        self.create_subscription(
            PointCloud2, args.world_cloud_topic, self.on_cloud, sensor
        )
        self.scan_pub = self.create_publisher(LaserScan, args.scan_topic, reliable)
        self.status_pub = self.create_publisher(
            String, args.status_topic, transient
        )
        self.create_timer(0.2, self.publish_status)

    def on_odom(self, message: Odometry) -> None:
        self.odom_history.append(
            (
                stamp_seconds(message.header.stamp),
                (
                    float(message.pose.pose.position.x),
                    float(message.pose.pose.position.y),
                    yaw_from_odometry(message),
                ),
            )
        )

    def nearest_odom(self, target: float):
        if not self.odom_history:
            return None, math.inf
        source_time, pose = min(
            self.odom_history, key=lambda item: abs(item[0] - target)
        )
        return pose, abs(source_time - target)

    def on_cloud(self, message: PointCloud2) -> None:
        try:
            xyz = point_cloud2.read_points_numpy(
                message, field_names=["x", "y", "z"], skip_nans=True
            )
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        except Exception as error:
            self.get_logger().error(f"world cloud conversion failed: {error}")
            return
        pose, skew = self.nearest_odom(stamp_seconds(message.header.stamp))
        self.last_skew = skew
        if pose is None or skew > self.args.maximum_cloud_odom_skew:
            return
        ranges = world_points_to_scan(
            xyz,
            pose,
            yaw_offset=math.radians(self.args.odom_yaw_offset_deg),
            min_height=self.args.min_height,
            max_height=self.args.max_height,
            range_min=self.args.range_min,
            range_max=self.args.range_max,
            bins=self.args.bins,
        )
        output = LaserScan()
        output.header.stamp = message.header.stamp
        output.header.frame_id = self.args.frame_id
        output.angle_min = -math.pi
        output.angle_max = math.pi
        output.angle_increment = 2.0 * math.pi / self.args.bins
        output.scan_time = 0.1
        output.time_increment = 0.0
        output.range_min = self.args.range_min
        output.range_max = self.args.range_max
        output.ranges = ranges.tolist()
        self.scan_pub.publish(output)
        self.last_cloud_wall_time = time.monotonic()

    def publish_status(self) -> None:
        age = (
            None
            if not self.last_cloud_wall_time
            else time.monotonic() - self.last_cloud_wall_time
        )
        payload = {
            "ok": bool(age is not None and age <= 0.5),
            "scan_age_sec": age,
            "cloud_odom_skew_sec": self.last_skew,
            "frame_id": self.args.frame_id,
            "height_m": [self.args.min_height, self.args.max_height],
            "physical_forward_yaw_offset_deg": self.args.odom_yaw_offset_deg,
        }
        self.status_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False, sort_keys=True))
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--world-cloud-topic", default="/cloud_registered_world_nav"
    )
    parser.add_argument("--odom-topic", default="/localization/odom_nav")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--status-topic", default="/g1pilot/world_scan_status")
    parser.add_argument("--frame-id", default="base_scan")
    parser.add_argument("--odom-yaw-offset-deg", type=float, default=180.0)
    parser.add_argument("--min-height", type=float, default=0.10)
    parser.add_argument("--max-height", type=float, default=1.60)
    parser.add_argument("--range-min", type=float, default=0.20)
    parser.add_argument("--range-max", type=float, default=8.0)
    parser.add_argument("--bins", type=int, default=720)
    parser.add_argument("--maximum-cloud-odom-skew", type=float, default=0.15)
    args = parser.parse_args()
    if (
        args.bins < 90
        or args.min_height >= args.max_height
        or args.range_min <= 0.0
        or args.range_min >= args.range_max
        or args.maximum_cloud_odom_skew <= 0.0
    ):
        parser.error("invalid scan geometry or timing limits")
    rclpy.init()
    node = WorldCloudScanBridge(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
