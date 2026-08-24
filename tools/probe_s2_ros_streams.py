#!/usr/bin/env python3
"""Read-only metadata/rate probe for the live S2 ROS 2 sensor streams.

The probe intentionally does not publish, call services, or send actions.  It
subscribes to standard-message topics for a bounded interval and prints JSON so
that DREAM can freeze an evidence-based real-robot interface contract.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import rclpy
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Image, Imu, LaserScan, PointCloud2
from tf2_msgs.msg import TFMessage


SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)
RELIABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=20,
)


@dataclass
class TopicStats:
    count: int = 0
    first_receive_monotonic: float | None = None
    last_receive_monotonic: float | None = None
    last_receive_wall: float | None = None
    last_stamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def observe(
        self,
        message: Any,
        metadata_builder: Callable[[Any], dict[str, Any]],
    ) -> None:
        now_monotonic = time.monotonic()
        now_wall = time.time()
        if self.first_receive_monotonic is None:
            self.first_receive_monotonic = now_monotonic
            self.metadata = metadata_builder(message)
        self.last_receive_monotonic = now_monotonic
        self.last_receive_wall = now_wall
        self.count += 1

        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        if stamp is not None:
            self.last_stamp = float(stamp.sec) + float(stamp.nanosec) * 1.0e-9

    def result(self, duration_s: float) -> dict[str, Any]:
        result: dict[str, Any] = {
            "count": self.count,
            "window_hz": round(self.count / duration_s, 3),
            "observed_hz": None,
            "active_span_s": None,
            "stamp_offset_s": None,
            "metadata": self.metadata,
        }
        if (
            self.count > 1
            and self.first_receive_monotonic is not None
            and self.last_receive_monotonic is not None
            and self.last_receive_monotonic > self.first_receive_monotonic
        ):
            result["active_span_s"] = round(
                self.last_receive_monotonic - self.first_receive_monotonic,
                6,
            )
            result["observed_hz"] = round(
                (self.count - 1)
                / (self.last_receive_monotonic - self.first_receive_monotonic),
                3,
            )
        if self.last_receive_wall is not None and self.last_stamp is not None:
            result["stamp_offset_s"] = round(
                self.last_receive_wall - self.last_stamp,
                6,
            )
        return result


def header_metadata(message: Any) -> dict[str, Any]:
    header = getattr(message, "header", None)
    return {"frame_id": getattr(header, "frame_id", "")}


def image_metadata(message: Image) -> dict[str, Any]:
    return {
        **header_metadata(message),
        "height": int(message.height),
        "width": int(message.width),
        "encoding": message.encoding,
        "is_bigendian": bool(message.is_bigendian),
        "step": int(message.step),
        "payload_bytes": len(message.data),
    }


def pointcloud_metadata(message: PointCloud2) -> dict[str, Any]:
    return {
        **header_metadata(message),
        "height": int(message.height),
        "width": int(message.width),
        "fields": [
            {
                "name": item.name,
                "offset": int(item.offset),
                "datatype": int(item.datatype),
                "count": int(item.count),
            }
            for item in message.fields
        ],
        "is_bigendian": bool(message.is_bigendian),
        "point_step": int(message.point_step),
        "row_step": int(message.row_step),
        "is_dense": bool(message.is_dense),
        "payload_bytes": len(message.data),
    }


def laser_metadata(message: LaserScan) -> dict[str, Any]:
    finite_ranges = sum(math.isfinite(float(value)) for value in message.ranges)
    return {
        **header_metadata(message),
        "angle_min": float(message.angle_min),
        "angle_max": float(message.angle_max),
        "angle_increment": float(message.angle_increment),
        "scan_time": float(message.scan_time),
        "range_min": float(message.range_min),
        "range_max": float(message.range_max),
        "range_count": len(message.ranges),
        "finite_range_count": finite_ranges,
    }


def odometry_metadata(message: Odometry) -> dict[str, Any]:
    position = message.pose.pose.position
    orientation = message.pose.pose.orientation
    return {
        **header_metadata(message),
        "child_frame_id": message.child_frame_id,
        "position": [float(position.x), float(position.y), float(position.z)],
        "orientation_xyzw": [
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
        ],
    }


def tf_metadata(message: TFMessage) -> dict[str, Any]:
    return {
        "transform_pairs": sorted(
            {
                f"{transform.header.frame_id}->{transform.child_frame_id}"
                for transform in message.transforms
            }
        )
    }


class S2StreamProbe(Node):
    def __init__(self, selected_topics: set[str] | None = None) -> None:
        super().__init__("dream_s2_stream_probe")
        self.stats: dict[str, TopicStats] = {}
        self._callback_group = ReentrantCallbackGroup()

        subscriptions = (
            (
                "/driver/camera/camera_front/image/Data",
                Image,
                SENSOR_QOS,
                image_metadata,
            ),
            (
                "/driver/camera/camera_front/point_cloud/Data",
                PointCloud2,
                SENSOR_QOS,
                pointcloud_metadata,
            ),
            (
                "/driver/camera/point_cloud/Data",
                PointCloud2,
                SENSOR_QOS,
                pointcloud_metadata,
            ),
            (
                "/driver/lidar/point_cloud/Data",
                PointCloud2,
                SENSOR_QOS,
                pointcloud_metadata,
            ),
            (
                "/driver/lidar/point_cloud_2d/Data",
                LaserScan,
                SENSOR_QOS,
                laser_metadata,
            ),
            ("/controller/odom", Odometry, RELIABLE_QOS, odometry_metadata),
            ("/odomAftUpdate", Odometry, RELIABLE_QOS, odometry_metadata),
            ("/driver/imu/Data", Imu, SENSOR_QOS, header_metadata),
            ("/tf", TFMessage, RELIABLE_QOS, tf_metadata),
        )

        self._subscription_handles = []
        available_topics = {item[0] for item in subscriptions}
        if selected_topics:
            unknown_topics = selected_topics - available_topics
            if unknown_topics:
                raise ValueError(
                    "unsupported topic(s): " + ", ".join(sorted(unknown_topics))
                )

        for topic, message_type, qos, metadata_builder in subscriptions:
            if selected_topics and topic not in selected_topics:
                continue
            stats = TopicStats()
            self.stats[topic] = stats

            def callback(
                message: Any,
                *,
                topic_stats: TopicStats = stats,
                builder: Callable[[Any], dict[str, Any]] = metadata_builder,
            ) -> None:
                topic_stats.observe(message, builder)

            self._subscription_handles.append(
                self.create_subscription(
                    message_type,
                    topic,
                    callback,
                    qos,
                    callback_group=self._callback_group,
                )
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Bounded subscription window in seconds (default: 10).",
    )
    parser.add_argument(
        "--topic",
        action="append",
        dest="topics",
        help=(
            "Probe only this supported topic. Repeat for multiple topics; "
            "omit to probe all configured topics."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.duration <= 0.0:
        raise SystemExit("--duration must be positive")

    rclpy.init()
    node = S2StreamProbe(set(args.topics or ()))
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    deadline = time.monotonic() + args.duration
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            executor.spin_once(
                timeout_sec=min(0.2, max(0.0, deadline - time.monotonic()))
            )
        result = {
            "duration_s": args.duration,
            "receipt_wall_time": time.time(),
            "topics": {
                topic: stats.result(args.duration)
                for topic, stats in sorted(node.stats.items())
            },
        }
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        executor.remove_node(node)
        executor.shutdown(timeout_sec=2.0)
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
