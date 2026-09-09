#!/usr/bin/env python3
"""Publish filtered and removed XYZI PCDs for read-only RViz review."""

import argparse
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField

from filter_saved_pcd import read_binary_xyzi_pcd


def classify_wall_cells(points, cell_size=0.10):
    """Find long connected XY bands with dense vertical coverage."""
    xy_keys = np.floor(points[:, :2] / cell_size).astype(np.int32)
    unique_xy, inverse = np.unique(xy_keys, axis=0, return_inverse=True)
    min_z = np.full(len(unique_xy), np.inf, dtype=np.float32)
    max_z = np.full(len(unique_xy), -np.inf, dtype=np.float32)
    np.minimum.at(min_z, inverse, points[:, 2])
    np.maximum.at(max_z, inverse, points[:, 2])

    z_bins = np.floor(points[:, 2] / cell_size).astype(np.int32)
    xyz_columns = np.column_stack((xy_keys, z_bins))
    unique_xyz_columns = np.unique(xyz_columns, axis=0)
    column_xy, vertical_bin_counts = np.unique(
        unique_xyz_columns[:, :2], axis=0, return_counts=True
    )
    vertical_bins_by_xy = {
        tuple(key): int(count)
        for key, count in zip(column_xy, vertical_bin_counts)
    }
    candidates = {
        tuple(key)
        for index, key in enumerate(unique_xy)
        if max_z[index] - min_z[index] >= 1.20
        and vertical_bins_by_xy.get(tuple(key), 0) >= 8
    }

    wall_cells = set()
    remaining = set(candidates)
    while remaining:
        seed = remaining.pop()
        component = {seed}
        pending = [seed]
        while pending:
            x, y = pending.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (x + dx, y + dy)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        pending.append(neighbor)
        component_array = np.asarray(tuple(component), dtype=np.int32)
        extent = (
            component_array.max(axis=0) - component_array.min(axis=0) + 1
        ) * cell_size
        if len(component) >= 20 and float(extent.max()) >= 2.0:
            wall_cells.update(component)
    return wall_cells


def colored_cloud(node, points, removed=False, wall_cells=None):
    colors = np.full(len(points), 0xFF8C00, dtype=np.uint32)
    if removed:
        colors[:] = 0xFF2020
    else:
        floor = (points[:, 2] >= -0.20) & (points[:, 2] <= 0.12)
        below_floor = points[:, 2] < -0.20
        weak = points[:, 3] <= 2
        colors[below_floor] = 0x505050
        colors[floor] = 0x4682B4
        if wall_cells:
            xy_keys = np.floor(points[:, :2] / 0.10).astype(np.int32)
            wall = np.fromiter(
                (tuple(key) in wall_cells for key in xy_keys),
                dtype=bool,
                count=len(points),
            )
            wall &= points[:, 2] > 0.12
            colors[wall] = 0xD0D0D0
        colors[weak] = 0xFF00FF
    packed = np.empty((len(points), 5), dtype=np.float32)
    packed[:, :4] = points
    packed[:, 4] = colors.view(np.float32)
    message = PointCloud2()
    message.header.stamp = node.get_clock().now().to_msg()
    message.header.frame_id = "map"
    message.height = 1
    message.width = len(points)
    message.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(
            name="intensity", offset=12, datatype=PointField.FLOAT32, count=1
        ),
        PointField(name="rgb", offset=16, datatype=PointField.FLOAT32, count=1),
    ]
    message.is_bigendian = False
    message.point_step = 20
    message.row_step = message.width * message.point_step
    message.data = packed.tobytes()
    message.is_dense = True
    return message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filtered", type=Path)
    parser.add_argument("removed", type=Path)
    parser.add_argument("--max-preview-points", type=int, default=200_000)
    args = parser.parse_args()
    _, filtered = read_binary_xyzi_pcd(args.filtered)
    _, removed = read_binary_xyzi_pcd(args.removed)
    wall_cells = classify_wall_cells(filtered)
    filtered_total = len(filtered)
    if len(filtered) > args.max_preview_points:
        stride = math.ceil(len(filtered) / args.max_preview_points)
        filtered = filtered[::stride]
    rclpy.init()
    node = Node("filtered_pcd_review_publisher")
    qos = QoSProfile(depth=1)
    qos.reliability = ReliabilityPolicy.RELIABLE
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
    filtered_pub = node.create_publisher(
        PointCloud2, "/fastlio/filtered_map_review", qos
    )
    removed_pub = node.create_publisher(
        PointCloud2, "/fastlio/removed_points_review", qos
    )
    filtered_message = colored_cloud(node, filtered, wall_cells=wall_cells)
    removed_message = colored_cloud(node, removed, removed=True)

    def publish():
        stamp = node.get_clock().now().to_msg()
        filtered_message.header.stamp = stamp
        removed_message.header.stamp = stamp
        filtered_pub.publish(filtered_message)
        removed_pub.publish(removed_message)

    node.create_timer(2.0, publish)
    publish()
    node.get_logger().info(
        f"Review map: {len(filtered)}/{filtered_total} kept points previewed, "
        f"{len(removed)} removed points, {len(wall_cells)} wall XY cells"
    )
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
