#!/usr/bin/env python3
"""Publish a lightweight, self-filtered S2 safety cloud and lidar heartbeat."""

from __future__ import annotations

import argparse
import time

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-topic", default="/driver/lidar/point_cloud/Data")
    parser.add_argument("--secondary-input-topic", default="")
    parser.add_argument(
        "--input-translation",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--input-rotation-matrix",
        type=float,
        nargs=9,
        default=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        metavar=("R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22"),
    )
    parser.add_argument(
        "--secondary-input-translation",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--secondary-input-rotation-matrix",
        type=float,
        nargs=9,
        default=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        metavar=("R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22"),
    )
    parser.add_argument("--output-topic", default="/s2_lidar_slam/point_cloud")
    parser.add_argument("--heartbeat-topic", default="/s2_lidar_slam/cloud_count")
    parser.add_argument("--frame-id", default="base_link")
    parser.add_argument("--publish-hz", type=float, default=3.0)
    parser.add_argument("--max-points", type=int, default=3000)
    parser.add_argument(
        "--restamp-now",
        action="store_true",
        help="Stamp the relayed cloud with host ROS time (use with host-restamped odometry).",
    )
    parser.add_argument("--self-filter-half-x", type=float, default=0.48)
    parser.add_argument("--self-filter-half-y", type=float, default=0.38)
    parser.add_argument(
        "--resubscribe-sec",
        type=float,
        default=0.0,
        help="Recreate a controller DDS subscription after this idle time (0 disables).",
    )
    return parser.parse_args()


def rigid_transform(
    points: np.ndarray,
    rotation_values: tuple[float, ...] | list[float],
    translation_values: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Transform sensor-frame XYZ points into the configured output frame."""

    rotation = np.asarray(rotation_values, dtype=np.float64).reshape(3, 3)
    translation = np.asarray(translation_values, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError("lidar transform contains non-finite values")
    return np.ascontiguousarray(
        points.astype(np.float64, copy=False) @ rotation.T + translation,
        dtype=np.float32,
    )


def main() -> None:
    args = parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header, UInt64

    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    cloud_pub_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )

    source_specs = {
        "primary": {
            "topic": str(args.input_topic),
            "translation": tuple(float(v) for v in args.input_translation),
            "rotation": tuple(float(v) for v in args.input_rotation_matrix),
        }
    }
    if str(args.secondary_input_topic).strip():
        source_specs["secondary"] = {
            "topic": str(args.secondary_input_topic),
            "translation": tuple(
                float(v) for v in args.secondary_input_translation
            ),
            "rotation": tuple(
                float(v) for v in args.secondary_input_rotation_matrix
            ),
        }

    class SafetyCloudRelay(Node):
        def __init__(self) -> None:
            super().__init__("s2_safety_cloud_relay")
            self.count = 0
            self.last_publish_ns = 0
            self.cloud_publisher = self.create_publisher(
                PointCloud2, args.output_topic, cloud_pub_qos
            )
            self.heartbeat_publisher = self.create_publisher(
                UInt64, args.heartbeat_topic, qos
            )
            now = time.monotonic()
            self.last_receive_at = {name: now for name in source_specs}
            self.latest_points: dict[str, np.ndarray] = {}
            self.source_subscriptions = {
                name: self.create_source_subscription(name)
                for name in source_specs
            }
            if float(args.resubscribe_sec) > 0.0:
                self.create_timer(
                    max(0.5, float(args.resubscribe_sec) * 0.5),
                    self.check_subscriptions,
                )
            self.get_logger().info(
                "Safety cloud sources: "
                + ", ".join(
                    f"{name}={spec['topic']}" for name, spec in source_specs.items()
                )
            )

        def create_source_subscription(self, source_name: str):
            return self.create_subscription(
                PointCloud2,
                source_specs[source_name]["topic"],
                lambda message, name=source_name: self.on_cloud(name, message),
                qos,
            )

        def check_subscriptions(self) -> None:
            now = time.monotonic()
            for source_name in source_specs:
                idle = now - self.last_receive_at[source_name]
                if idle < float(args.resubscribe_sec):
                    continue
                self.destroy_subscription(
                    self.source_subscriptions[source_name]
                )
                self.source_subscriptions[source_name] = (
                    self.create_source_subscription(source_name)
                )
                self.last_receive_at[source_name] = now
                self.latest_points.pop(source_name, None)
                self.get_logger().warning(
                    "Recreated idle controller cloud subscription "
                    f"{source_name} after {idle:.2f}s"
                )

        def decode_points(
            self,
            source_name: str,
            message: PointCloud2,
        ) -> np.ndarray:
            values = np.asarray(
                point_cloud2.read_points(
                    message,
                    field_names=["x", "y", "z"],
                    skip_nans=True,
                )
            )
            if values.dtype.names:
                points = np.column_stack(
                    [values[name] for name in ("x", "y", "z")]
                ).astype(np.float32)
            else:
                points = values.reshape(-1, 3).astype(np.float32, copy=False)
            if points.size == 0:
                return np.empty((0, 3), dtype=np.float32)
            spec = source_specs[source_name]
            return rigid_transform(
                points,
                spec["rotation"],
                spec["translation"],
            )

        def on_cloud(self, source_name: str, message: PointCloud2) -> None:
            now_monotonic = time.monotonic()
            self.last_receive_at[source_name] = now_monotonic
            self.count += 1
            heartbeat = UInt64()
            heartbeat.data = self.count
            self.heartbeat_publisher.publish(heartbeat)

            points = self.decode_points(source_name, message)
            if points.size:
                self.latest_points[source_name] = points

            now_ns = self.get_clock().now().nanoseconds
            interval_ns = int(1.0e9 / max(0.1, float(args.publish_hz)))
            if now_ns - self.last_publish_ns < interval_ns:
                return

            recent = [
                self.latest_points[name]
                for name in source_specs
                if name in self.latest_points
                and now_monotonic - self.last_receive_at[name]
                <= max(2.0, float(args.resubscribe_sec))
            ]
            if not recent:
                return
            points = np.concatenate(recent, axis=0)
            finite = np.isfinite(points).all(axis=1)
            nonzero = np.linalg.norm(points, axis=1) > 1.0e-4
            self_points = (
                (np.abs(points[:, 0]) <= float(args.self_filter_half_x))
                & (np.abs(points[:, 1]) <= float(args.self_filter_half_y))
            )
            points = points[finite & nonzero & ~self_points]
            if points.size == 0:
                return

            maximum = max(1, int(args.max_points))
            if len(points) > maximum:
                indices = np.linspace(
                    0,
                    len(points) - 1,
                    maximum,
                    dtype=np.int64,
                )
                points = points[indices]

            header = Header()
            header.stamp = (
                self.get_clock().now().to_msg()
                if args.restamp_now
                else message.header.stamp
            )
            header.frame_id = str(args.frame_id)
            self.cloud_publisher.publish(
                point_cloud2.create_cloud_xyz32(header, points)
            )
            self.last_publish_ns = now_ns

    rclpy.init()
    node = SafetyCloudRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
