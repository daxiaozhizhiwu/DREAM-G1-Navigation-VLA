#!/usr/bin/env python3
"""Publish a labelled nvblox Mesh protocol fixture for bridge/renderer tests."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Point32
from nvblox_msgs.msg import Index3D, Mesh, MeshBlock
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA


def point(x: float, y: float, z: float) -> Point32:
    value = Point32()
    value.x, value.y, value.z = float(x), float(y), float(z)
    return value


def color(r: float, g: float, b: float) -> ColorRGBA:
    value = ColorRGBA()
    value.r, value.g, value.b, value.a = float(r), float(g), float(b), 1.0
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/nvblox_node/mesh")
    parser.add_argument("--duration-sec", type=float, default=8.0)
    parser.add_argument("--publish-hz", type=float, default=3.0)
    parser.add_argument("--frame-id", default="map")
    args = parser.parse_args()
    if args.duration_sec <= 0.0 or args.publish_hz <= 0.0:
        parser.error("duration and publish rate must be positive")
    rclpy.init()
    node = Node("dream_nvblox_mesh_fixture_publisher")
    publisher = node.create_publisher(
        Mesh,
        args.topic,
        QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
    )
    started = time.monotonic()
    sequence = 0
    try:
        while rclpy.ok() and time.monotonic() - started < args.duration_sec:
            elapsed = time.monotonic() - started
            height = 0.08 * math.sin(elapsed * 1.4)
            message = Mesh()
            message.header.stamp = node.get_clock().now().to_msg()
            message.header.frame_id = args.frame_id
            message.block_size_m = 1.0
            message.clear = sequence == 0
            index = Index3D()
            index.x = 0
            index.y = 0
            index.z = 0
            block = MeshBlock()
            block.vertices = [
                point(0.0, 0.0, height),
                point(1.2, 0.0, height),
                point(1.2, 0.8, height),
                point(0.0, 0.8, height),
            ]
            block.normals = [point(0.0, 0.0, 1.0) for _ in range(4)]
            block.colors = [
                color(0.15, 0.48, 0.82),
                color(0.15, 0.48, 0.82),
                color(0.10, 0.70, 0.42),
                color(0.10, 0.70, 0.42),
            ]
            block.triangles = [0, 1, 2, 0, 2, 3]
            message.block_indices = [index]
            message.blocks = [block]
            publisher.publish(message)
            sequence += 1
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(1.0 / args.publish_hz)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    print(
        f"fixture_updates={sequence} source=protocol_fixture_not_sensor_data "
        f"topic={args.topic}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
