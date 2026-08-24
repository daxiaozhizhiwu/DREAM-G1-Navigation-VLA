#!/usr/bin/env python3
"""Publish standard, host-timestamped S2 RGB/sparse-depth camera messages.

This node is read-only with respect to the S2 controller.  It subscribes to
the controller RGB image and sparse camera PointCloud2, pairs them by their
original controller timestamps, and only then assigns one host capture stamp.
It publishes:

* the unchanged RGB pixels as ``sensor_msgs/Image``;
* a non-completed, z-buffered ``32FC1`` depth image in metres;
* measured ``sensor_msgs/CameraInfo``;
* the unchanged sparse XYZ cloud with the common capture header;
* a JSON audit record containing both source stamps and projection statistics.

The default configuration is ``configs/robots/s2_real_stage1.yaml``.  That
contract must explicitly set ``motion_authorized: false``; this process has no
command publisher, service client, or action client.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_standardization import (  # noqa: E402
    NANOSECONDS_PER_SECOND,
    SourceStampMatcher,
    TimedSample,
    build_pair_audit,
    calibration_sha256,
    project_sparse_depth,
    seconds_to_nanoseconds,
    split_nanoseconds,
)


DEFAULT_CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"


@dataclass(frozen=True)
class RuntimeSettings:
    config_path: Path
    rgb_topic: str
    cloud_topic: str
    source_frame_id: str
    standardized_frame_id: str
    width: int
    height: int
    rgb_encoding: str
    K: np.ndarray
    distortion_model: str
    distortion: tuple[float, ...]
    point_axes: str
    max_pair_delta_ns: int
    queue_size: int
    max_publish_hz: float
    min_depth_m: float
    max_depth_m: float
    output_topics: dict[str, str]
    calibration_sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--audit-jsonl",
        default="",
        help="Optional append-only JSONL provenance file; the audit topic is always published.",
    )
    parser.add_argument(
        "--max-published-pairs",
        type=int,
        default=0,
        help="Stop after N published pairs (0 keeps running). Useful for a no-motion smoke test.",
    )
    return parser.parse_args()


def _required_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _required_topic(value: Any, name: str) -> str:
    topic = str(value or "").strip()
    if not topic.startswith("/") or topic == "/":
        raise ValueError(f"{name} must be an absolute ROS topic")
    return topic


def load_runtime_settings(config_path: Path) -> RuntimeSettings:
    """Load and validate the frozen no-motion camera contract."""

    source = Path(config_path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    root = _required_mapping(payload, "root config")
    if root.get("motion_authorized") is not False:
        raise ValueError(
            "S2 camera standardizer requires explicit motion_authorized: false"
        )

    camera = _required_mapping(root.get("camera"), "camera")
    timestamp_policy = _required_mapping(
        camera.get("timestamp_policy"), "camera.timestamp_policy"
    )
    if timestamp_policy.get("pair_in_controller_time_first") is not True:
        raise ValueError("controller-time pairing must be enabled")
    if timestamp_policy.get("restamp_after_pairing") is not True:
        raise ValueError("restamp_after_pairing must be enabled")

    standardization = _required_mapping(
        camera.get("standardization"), "camera.standardization"
    )
    if standardization.get("enabled") is not True:
        raise ValueError("camera standardization is not enabled by the contract")
    if str(standardization.get("depth_encoding")) != "32FC1":
        raise ValueError("only 32FC1 metric sparse depth is supported")
    if str(standardization.get("depth_unit")) != "meter":
        raise ValueError("32FC1 output must use metres")
    if str(standardization.get("invalid_depth")).lower() != "nan":
        raise ValueError("unobserved sparse depth must remain NaN")
    if standardization.get("depth_completion") is not False:
        raise ValueError("stage-1 standardization forbids depth completion")

    K = np.asarray(camera.get("K"), dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("camera.K must be a finite 3x3 matrix")
    distortion = tuple(float(value) for value in camera.get("distortion", []))
    if not distortion or not np.isfinite(np.asarray(distortion)).all():
        raise ValueError("camera.distortion must contain finite measured values")
    point_axes = str(camera.get("point_axes", "")).strip()
    if point_axes not in {
        "optical_right_down_forward",
        "camera_link_forward_left_up",
    }:
        raise ValueError(f"unsupported camera.point_axes: {point_axes}")

    output_config = _required_mapping(
        standardization.get("output_topics"),
        "camera.standardization.output_topics",
    )
    required_outputs = ("rgb", "depth", "camera_info", "points", "pair_audit")
    output_topics = {
        name: _required_topic(output_config.get(name), f"output_topics.{name}")
        for name in required_outputs
    }
    if len(set(output_topics.values())) != len(output_topics):
        raise ValueError("camera output topics must be unique")
    authority = _required_mapping(root.get("authority"), "authority")
    forbidden = {
        str(value) for value in authority.get("forbidden_dream_publishers", [])
    }
    collisions = sorted(forbidden.intersection(output_topics.values()))
    if collisions:
        raise ValueError(f"camera output collides with forbidden publisher: {collisions}")

    calibration_fingerprint = calibration_sha256(
        intrinsics_source=str(camera.get("intrinsics_source", "")),
        width=int(camera.get("image_width")),
        height=int(camera.get("image_height")),
        K=K,
        distortion_model=str(camera.get("distortion_model", "")),
        distortion=distortion,
        point_axes=point_axes,
        projection_status=str(
            _required_mapping(
                camera.get("rgb_cloud_projection"),
                "camera.rgb_cloud_projection",
            ).get("status", "")
        ),
    )

    max_publish_hz = float(standardization.get("max_publish_hz", 0.0))
    if not np.isfinite(max_publish_hz) or max_publish_hz < 0.0:
        raise ValueError("max_publish_hz must be finite and non-negative")
    max_pair_delta_sec = float(standardization.get("max_source_pair_delta_sec"))
    if not np.isfinite(max_pair_delta_sec) or max_pair_delta_sec < 0.0:
        raise ValueError("max_source_pair_delta_sec must be non-negative")

    return RuntimeSettings(
        config_path=source,
        rgb_topic=_required_topic(camera.get("rgb_topic"), "camera.rgb_topic"),
        cloud_topic=_required_topic(
            camera.get("point_cloud_topic"), "camera.point_cloud_topic"
        ),
        source_frame_id=str(camera.get("frame_id", "")).strip(),
        standardized_frame_id=str(
            standardization.get("standardized_frame_id", "")
        ).strip(),
        width=int(camera.get("image_width")),
        height=int(camera.get("image_height")),
        rgb_encoding=str(camera.get("rgb_encoding", "")).strip(),
        K=K,
        distortion_model=str(camera.get("distortion_model", "")).strip(),
        distortion=distortion,
        point_axes=point_axes,
        max_pair_delta_ns=seconds_to_nanoseconds(max_pair_delta_sec),
        queue_size=int(standardization.get("source_queue_size")),
        max_publish_hz=max_publish_hz,
        min_depth_m=float(standardization.get("min_depth_m")),
        max_depth_m=float(standardization.get("max_depth_m")),
        output_topics=output_topics,
        calibration_sha256=calibration_fingerprint,
    )


def source_stamp_ns(message: Any) -> int:
    stamp = message.header.stamp
    seconds = int(stamp.sec)
    nanoseconds = int(stamp.nanosec)
    if seconds < 0 or not 0 <= nanoseconds < NANOSECONDS_PER_SECOND:
        raise ValueError("invalid ROS source stamp")
    return seconds * NANOSECONDS_PER_SECOND + nanoseconds


def pointcloud_xyz(message: Any) -> np.ndarray:
    """Read XYZ fields from a PointCloud2 as contiguous float32 points."""

    from sensor_msgs_py import point_cloud2

    rows = point_cloud2.read_points(
        message,
        field_names=("x", "y", "z"),
        skip_nans=False,
    )
    if isinstance(rows, np.ndarray):
        if rows.dtype.names:
            xyz = np.column_stack([rows[name] for name in ("x", "y", "z")])
        else:
            xyz = np.asarray(rows)[..., :3]
    else:
        xyz = np.asarray(list(rows), dtype=np.float32)
    return np.ascontiguousarray(xyz, dtype=np.float32).reshape(-1, 3)


def make_ros_stamp(timestamp_ns: int) -> Any:
    from builtin_interfaces.msg import Time

    sec, nanosec = split_nanoseconds(timestamp_ns)
    return Time(sec=sec, nanosec=nanosec)


def copy_image_message(source: Any, stamp: Any, frame_id: str) -> Any:
    from sensor_msgs.msg import Image

    output = Image()
    output.header.stamp = stamp
    output.header.frame_id = str(frame_id)
    output.height = source.height
    output.width = source.width
    output.encoding = source.encoding
    output.is_bigendian = source.is_bigendian
    output.step = source.step
    output.data = source.data
    return output


def make_depth_message(depth_m: np.ndarray, stamp: Any, frame_id: str) -> Any:
    from sensor_msgs.msg import Image

    depth = np.ascontiguousarray(depth_m, dtype="<f4")
    if depth.ndim != 2:
        raise ValueError("depth_m must be a 2D array")
    output = Image()
    output.header.stamp = stamp
    output.header.frame_id = str(frame_id)
    output.height = int(depth.shape[0])
    output.width = int(depth.shape[1])
    output.encoding = "32FC1"
    output.is_bigendian = False
    output.step = int(depth.shape[1]) * np.dtype(np.float32).itemsize
    output.data = depth.tobytes()
    return output


def make_camera_info_message(
    *,
    stamp: Any,
    frame_id: str,
    width: int,
    height: int,
    K: np.ndarray,
    distortion_model: str,
    distortion: tuple[float, ...],
) -> Any:
    from sensor_msgs.msg import CameraInfo

    matrix = np.asarray(K, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("K must have shape (3,3)")
    output = CameraInfo()
    output.header.stamp = stamp
    output.header.frame_id = str(frame_id)
    output.height = int(height)
    output.width = int(width)
    output.distortion_model = str(distortion_model)
    output.d = list(distortion)
    output.k = matrix.reshape(-1).astype(float).tolist()
    output.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    output.p = [
        float(matrix[0, 0]),
        0.0,
        float(matrix[0, 2]),
        0.0,
        0.0,
        float(matrix[1, 1]),
        float(matrix[1, 2]),
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]
    return output


def copy_cloud_message(source: Any, stamp: Any, frame_id: str) -> Any:
    from sensor_msgs.msg import PointCloud2

    output = PointCloud2()
    output.header.stamp = stamp
    output.header.frame_id = str(frame_id)
    output.height = source.height
    output.width = source.width
    output.fields = list(source.fields)
    output.is_bigendian = source.is_bigendian
    output.point_step = source.point_step
    output.row_step = source.row_step
    output.data = source.data
    output.is_dense = source.is_dense
    return output


def main() -> None:
    args = parse_args()
    settings = load_runtime_settings(Path(args.config))
    if not settings.source_frame_id or not settings.standardized_frame_id:
        raise SystemExit("source and standardized camera frame IDs must be non-empty")
    if args.max_published_pairs < 0:
        raise SystemExit("--max-published-pairs must be non-negative")

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2
    from std_msgs.msg import String

    sensor_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )

    class S2CameraStandardizer(Node):
        def __init__(self) -> None:
            super().__init__("s2_camera_standardizer")
            self.matcher = SourceStampMatcher(
                max_delta_ns=settings.max_pair_delta_ns,
                queue_size=settings.queue_size,
            )
            self.sequence = 0
            self.last_publish_host_ns: int | None = None
            self.minimum_publish_period_ns = (
                0
                if settings.max_publish_hz <= 0.0
                else int(round(NANOSECONDS_PER_SECOND / settings.max_publish_hz))
            )
            self.audit_jsonl = (
                Path(args.audit_jsonl).expanduser().resolve()
                if args.audit_jsonl
                else None
            )
            if self.audit_jsonl is not None:
                self.audit_jsonl.parent.mkdir(parents=True, exist_ok=True)

            self.rgb_publisher = self.create_publisher(
                Image, settings.output_topics["rgb"], sensor_qos
            )
            self.depth_publisher = self.create_publisher(
                Image, settings.output_topics["depth"], sensor_qos
            )
            self.info_publisher = self.create_publisher(
                CameraInfo, settings.output_topics["camera_info"], sensor_qos
            )
            self.points_publisher = self.create_publisher(
                PointCloud2, settings.output_topics["points"], sensor_qos
            )
            self.audit_publisher = self.create_publisher(
                String, settings.output_topics["pair_audit"], sensor_qos
            )
            self.create_subscription(
                Image, settings.rgb_topic, self.on_image, sensor_qos
            )
            self.create_subscription(
                PointCloud2, settings.cloud_topic, self.on_cloud, sensor_qos
            )
            self.get_logger().info(
                "read-only S2 camera standardizer ready: "
                f"source-pair slop={settings.max_pair_delta_ns / 1e6:.1f} ms, "
                f"output cap={settings.max_publish_hz:g} Hz, "
                "depth=32FC1 metres (NaN means unobserved; no completion)"
            )

        def on_image(self, message: Image) -> None:
            try:
                pair = self.matcher.add_image(
                    TimedSample(
                        source_stamp_ns=source_stamp_ns(message),
                        received_host_ns=time.time_ns(),
                        payload=message,
                    )
                )
                if pair is not None:
                    self.publish_pair(pair)
            except Exception as error:
                self.get_logger().error(f"RGB callback rejected: {error}")

        def on_cloud(self, message: PointCloud2) -> None:
            try:
                pair = self.matcher.add_cloud(
                    TimedSample(
                        source_stamp_ns=source_stamp_ns(message),
                        received_host_ns=time.time_ns(),
                        payload=message,
                    )
                )
                if pair is not None:
                    self.publish_pair(pair)
            except Exception as error:
                self.get_logger().error(f"camera cloud callback rejected: {error}")

        def publish_pair(self, pair: Any) -> None:
            capture_host_ns = time.time_ns()
            if (
                self.last_publish_host_ns is not None
                and self.minimum_publish_period_ns > 0
                and capture_host_ns - self.last_publish_host_ns
                < self.minimum_publish_period_ns
            ):
                return
            image = pair.image.payload
            cloud = pair.cloud.payload
            if (
                int(image.width) != settings.width
                or int(image.height) != settings.height
            ):
                raise ValueError(
                    f"unexpected RGB shape {image.width}x{image.height}; "
                    f"expected {settings.width}x{settings.height}"
                )
            if str(image.encoding).lower() != settings.rgb_encoding.lower():
                raise ValueError(
                    f"unexpected RGB encoding {image.encoding}; "
                    f"expected {settings.rgb_encoding}"
                )
            if image.header.frame_id and image.header.frame_id != settings.source_frame_id:
                raise ValueError(f"unexpected RGB frame: {image.header.frame_id}")
            if cloud.header.frame_id and cloud.header.frame_id != settings.source_frame_id:
                raise ValueError(f"unexpected cloud frame: {cloud.header.frame_id}")

            xyz = pointcloud_xyz(cloud)
            projection = project_sparse_depth(
                xyz,
                width=settings.width,
                height=settings.height,
                K=settings.K,
                point_axes=settings.point_axes,
                min_depth_m=settings.min_depth_m,
                max_depth_m=settings.max_depth_m,
            )
            stamp = make_ros_stamp(capture_host_ns)
            self.rgb_publisher.publish(
                copy_image_message(image, stamp, settings.standardized_frame_id)
            )
            self.depth_publisher.publish(
                make_depth_message(
                    projection.depth_m,
                    stamp,
                    settings.standardized_frame_id,
                )
            )
            self.info_publisher.publish(
                make_camera_info_message(
                    stamp=stamp,
                    frame_id=settings.standardized_frame_id,
                    width=settings.width,
                    height=settings.height,
                    K=settings.K,
                    distortion_model=settings.distortion_model,
                    distortion=settings.distortion,
                )
            )
            self.points_publisher.publish(
                copy_cloud_message(cloud, stamp, settings.standardized_frame_id)
            )

            audit = build_pair_audit(
                sequence=self.sequence,
                pair=pair,
                capture_host_ns=capture_host_ns,
                standardized_frame_id=settings.standardized_frame_id,
                rgb_topic=settings.rgb_topic,
                cloud_topic=settings.cloud_topic,
                output_topics=settings.output_topics,
                calibration_sha256=settings.calibration_sha256,
                projection=projection,
            )
            audit["config_path"] = str(settings.config_path)
            audit["source_frames"] = {
                "rgb": str(image.header.frame_id),
                "points": str(cloud.header.frame_id),
            }
            audit["matcher_drops"] = {
                "rgb": int(self.matcher.dropped_images),
                "points": int(self.matcher.dropped_clouds),
            }
            serialized = json.dumps(
                audit,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self.audit_publisher.publish(String(data=serialized))
            if self.audit_jsonl is not None:
                with self.audit_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(serialized + "\n")
            self.get_logger().info(
                f"pair={self.sequence} source_delta="
                f"{pair.source_delta_ns / 1e6:.3f}ms points={projection.input_points} "
                f"pixels={projection.observed_pixels} "
                f"coverage={100.0 * projection.coverage_ratio:.2f}%"
            )
            self.sequence += 1
            self.last_publish_host_ns = capture_host_ns
            if args.max_published_pairs and self.sequence >= args.max_published_pairs:
                self.get_logger().info("requested pair limit reached; stopping")
                self.create_timer(0.01, self.request_stop)

        @staticmethod
        def request_stop() -> None:
            if rclpy.ok():
                rclpy.shutdown()

    rclpy.init()
    node = S2CameraStandardizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
