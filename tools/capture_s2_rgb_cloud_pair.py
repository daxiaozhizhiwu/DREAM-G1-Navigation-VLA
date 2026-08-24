#!/usr/bin/env python3
"""Capture one timestamp-matched S2 RGB and sparse camera point-cloud pair.

This utility is strictly read-only with respect to the robot.  It subscribes
to the controller topics, matches messages in their original controller time
domain, and writes a compact audit sample for calibration checks.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rgb-topic",
        default="/driver/camera/camera_front/image/Data",
    )
    parser.add_argument(
        "--cloud-topic",
        default="/driver/camera/camera_front/point_cloud/Data",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-pair-delta-sec", type=float, default=0.05)
    parser.add_argument("--timeout-sec", type=float, default=15.0)
    parser.add_argument("--queue-size", type=int, default=40)
    return parser.parse_args()


def stamp_sec(msg: Any) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


def image_to_bgr(msg: Image) -> np.ndarray:
    encoding = str(msg.encoding).lower()
    channels = {
        "bgr8": 3,
        "rgb8": 3,
        "bgra8": 4,
        "rgba8": 4,
        "mono8": 1,
        "8uc1": 1,
    }.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported RGB encoding: {msg.encoding}")
    row = np.frombuffer(msg.data, dtype=np.uint8).reshape(int(msg.height), int(msg.step))
    pixels = row[:, : int(msg.width) * channels]
    if channels > 1:
        pixels = pixels.reshape(int(msg.height), int(msg.width), channels)
    if encoding == "rgb8":
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    if encoding == "rgba8":
        return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
    if encoding == "bgra8":
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    if channels == 1:
        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(pixels)


def cloud_to_xyz(msg: PointCloud2) -> np.ndarray:
    rows = point_cloud2.read_points(
        msg,
        field_names=("x", "y", "z"),
        skip_nans=True,
    )
    if isinstance(rows, np.ndarray):
        if rows.dtype.names:
            xyz = np.column_stack([rows[name] for name in ("x", "y", "z")])
        else:
            xyz = np.asarray(rows)[..., :3]
    else:
        xyz = np.asarray(list(rows), dtype=np.float32)
    return np.ascontiguousarray(xyz, dtype=np.float32).reshape(-1, 3)


class PairCapture(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("s2_rgb_cloud_pair_capture")
        self.args = args
        self.images: deque[tuple[float, float, Image]] = deque(maxlen=args.queue_size)
        self.clouds: deque[tuple[float, float, PointCloud2]] = deque(maxlen=args.queue_size)
        self.done = False
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(Image, args.rgb_topic, self.on_image, qos)
        self.create_subscription(PointCloud2, args.cloud_topic, self.on_cloud, qos)

    def on_image(self, msg: Image) -> None:
        self.images.append((stamp_sec(msg), time.time(), msg))
        self.try_save()

    def on_cloud(self, msg: PointCloud2) -> None:
        self.clouds.append((stamp_sec(msg), time.time(), msg))
        self.try_save()

    def try_save(self) -> None:
        if self.done or not self.images or not self.clouds:
            return
        best: tuple[float, tuple[float, float, Image], tuple[float, float, PointCloud2]] | None = None
        for image in self.images:
            for cloud in self.clouds:
                delta = abs(image[0] - cloud[0])
                if best is None or delta < best[0]:
                    best = (delta, image, cloud)
        if best is None or best[0] > float(self.args.max_pair_delta_sec):
            return
        delta, image_item, cloud_item = best
        image_stamp, image_received, image_msg = image_item
        cloud_stamp, cloud_received, cloud_msg = cloud_item
        bgr = image_to_bgr(image_msg)
        xyz = cloud_to_xyz(cloud_msg)
        finite = np.isfinite(xyz).all(axis=1)
        xyz = xyz[finite]
        if xyz.size == 0:
            return

        output = Path(self.args.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output / "rgb.png"), bgr):
            raise RuntimeError("failed to write RGB image")
        np.savez_compressed(output / "camera_points.npz", xyz=xyz)
        metadata = {
            "schema_version": "s2_rgb_cloud_audit/v1",
            "captured_at_host": time.time(),
            "rgb_topic": self.args.rgb_topic,
            "cloud_topic": self.args.cloud_topic,
            "rgb": {
                "source_stamp": image_stamp,
                "received_at_host": image_received,
                "frame_id": image_msg.header.frame_id,
                "width": int(image_msg.width),
                "height": int(image_msg.height),
                "encoding": image_msg.encoding,
                "step": int(image_msg.step),
            },
            "cloud": {
                "source_stamp": cloud_stamp,
                "received_at_host": cloud_received,
                "frame_id": cloud_msg.header.frame_id,
                "width": int(cloud_msg.width),
                "height": int(cloud_msg.height),
                "point_step": int(cloud_msg.point_step),
                "point_count": int(xyz.shape[0]),
                "fields": [
                    {
                        "name": field.name,
                        "offset": int(field.offset),
                        "datatype": int(field.datatype),
                        "count": int(field.count),
                    }
                    for field in cloud_msg.fields
                ],
                "xyz_min": xyz.min(axis=0).astype(float).tolist(),
                "xyz_max": xyz.max(axis=0).astype(float).tolist(),
                "xyz_median": np.median(xyz, axis=0).astype(float).tolist(),
            },
            "source_pair_delta_sec": float(delta),
            "host_receive_delta_sec": float(abs(image_received - cloud_received)),
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.done = True
        self.get_logger().info(
            f"saved pair to {output}; source_delta={delta:.6f}s points={xyz.shape[0]}"
        )


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = PairCapture(args)
    deadline = time.monotonic() + max(0.1, float(args.timeout_sec))
    try:
        while rclpy.ok() and not node.done and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not node.done:
        raise SystemExit("no RGB/cloud pair matched before timeout")


if __name__ == "__main__":
    main()
