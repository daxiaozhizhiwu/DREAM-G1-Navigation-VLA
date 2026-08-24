#!/usr/bin/env python3
"""Publish one hash-bound fixed OccupancyGrid and gateway selection contract."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_map(path: Path, frame_id: str) -> tuple[OccupancyGrid, str]:
    path = path.expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    image_path = (path.parent / str(config["image"])).resolve()
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to read fixed map image: {image_path}")
    occupancy = (
        image.astype(np.float64) / 255.0
        if int(config.get("negate", 0))
        else (255.0 - image.astype(np.float64)) / 255.0
    )
    cells = np.full(image.shape, -1, dtype=np.int8)
    cells[occupancy > float(config["occupied_thresh"])] = 100
    cells[occupancy < float(config["free_thresh"])] = 0
    # PGM row 0 is the top of the image, while nav_msgs/OccupancyGrid row 0 is
    # the map origin at the bottom. Convert exactly once here. Consumers such
    # as the web viewer flip OccupancyGrid back only for screen presentation.
    cells = np.flipud(cells)
    origin = tuple(float(value) for value in config["origin"])
    if len(origin) != 3 or abs(origin[2]) > 1.0e-9:
        raise ValueError("fixed-map publisher currently requires zero origin yaw")

    message = OccupancyGrid()
    message.header.frame_id = frame_id
    message.info.resolution = float(config["resolution"])
    message.info.width = int(image.shape[1])
    message.info.height = int(image.shape[0])
    message.info.origin.position.x = origin[0]
    message.info.origin.position.y = origin[1]
    message.info.origin.orientation.z = math.sin(origin[2] / 2.0)
    message.info.origin.orientation.w = math.cos(origin[2] / 2.0)
    message.data = cells.reshape(-1).astype(int).tolist()
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return message, digest


class FixedMapContractPublisher(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("g1_fixed_map_contract_publisher")
        self.message, self.map_id = load_map(Path(args.map_yaml), args.frame_id)
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.local_map_pub = self.create_publisher(
            OccupancyGrid, args.local_map_topic, transient
        )
        self.operator_map_pub = self.create_publisher(
            OccupancyGrid, args.operator_map_topic, transient
        )
        self.mode_pub = self.create_publisher(String, args.mode_topic, transient)
        self.map_id_pub = self.create_publisher(String, args.map_id_topic, transient)
        self.mode = String(data="fixed_relocalization")
        self.map_id_message = String(data=self.map_id)
        self.create_timer(1.0, self.publish_contract)
        self.publish_contract()
        self.get_logger().info(
            f"Fixed map bound: {self.message.info.width}x{self.message.info.height}, "
            f"resolution={self.message.info.resolution:.6f}, map_id={self.map_id}"
        )

    def publish_contract(self) -> None:
        stamp = self.get_clock().now().to_msg()
        self.message.header.stamp = stamp
        self.message.info.map_load_time = stamp
        self.local_map_pub.publish(self.message)
        self.operator_map_pub.publish(self.message)
        self.mode_pub.publish(self.mode)
        self.map_id_pub.publish(self.map_id_message)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-yaml",
        default=str(ROOT / "configs/navigation/active_fixed_map/active_map.yaml"),
    )
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--local-map-topic", default="/codex_fixed_map/static_map")
    parser.add_argument(
        "--operator-map-topic", default="/g1pilot/operator_navigation_map"
    )
    parser.add_argument(
        "--mode-topic", default="/g1pilot/map_localization_mode"
    )
    parser.add_argument("--map-id-topic", default="/g1pilot/operator_map_id")
    args = parser.parse_args()
    rclpy.init()
    node = FixedMapContractPublisher(args)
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
