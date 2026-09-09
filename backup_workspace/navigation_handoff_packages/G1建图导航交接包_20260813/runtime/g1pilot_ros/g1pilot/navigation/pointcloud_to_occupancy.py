#!/usr/bin/env python3
"""Rasterize an aligned offline PointCloud2 map for 2-D path planning."""

import math

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from .map_filters import remove_isolated_occupied_cells


def rasterize_points(points, resolution, padding, obstacle_z_min,
                     obstacle_z_max, max_cells,
                     min_obstacle_points_per_cell=1):
    """Return ``(grid, origin_x, origin_y)`` for finite XYZ points.

    The aligned map XY bounds are treated as observed free space. Points in
    the obstacle height band vote for occupied cells; requiring multiple
    returns per cell suppresses isolated map noise before planner inflation.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if points.size == 0:
        raise ValueError('point cloud does not contain finite XYZ points')
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError('resolution must be positive')
    if padding < 0.0:
        raise ValueError('padding must be non-negative')
    if obstacle_z_min >= obstacle_z_max:
        raise ValueError('obstacle_z_min must be lower than obstacle_z_max')
    if int(min_obstacle_points_per_cell) < 1:
        raise ValueError('min_obstacle_points_per_cell must be at least 1')

    xy_min = points[:, :2].min(axis=0) - float(padding)
    xy_max = points[:, :2].max(axis=0) + float(padding)
    width = max(1, int(math.ceil((xy_max[0] - xy_min[0]) / resolution)))
    height = max(1, int(math.ceil((xy_max[1] - xy_min[1]) / resolution)))
    if width * height > int(max_cells):
        raise ValueError(
            f'grid would contain {width * height} cells, above max_cells='
            f'{int(max_cells)}; crop the point map or increase resolution')

    grid = np.zeros((height, width), dtype=np.int8)
    obstacle = points[
        (points[:, 2] >= obstacle_z_min) &
        (points[:, 2] <= obstacle_z_max)
    ]
    if obstacle.size:
        indices = np.floor(
            (obstacle[:, :2] - xy_min) / float(resolution)
        ).astype(np.int64)
        indices[:, 0] = np.clip(indices[:, 0], 0, width - 1)
        indices[:, 1] = np.clip(indices[:, 1], 0, height - 1)
        counts = np.zeros((height, width), dtype=np.uint32)
        np.add.at(counts, (indices[:, 1], indices[:, 0]), 1)
        grid[counts >= int(min_obstacle_points_per_cell)] = 100
    return grid, float(xy_min[0]), float(xy_min[1])


class PointCloudToOccupancy(Node):
    def __init__(self):
        super().__init__('pointcloud_to_occupancy')
        self.declare_parameter('input_topic', '/map')
        self.declare_parameter('output_topic', '/g1_lidar_slam/map_nav')
        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('padding', 0.50)
        self.declare_parameter('obstacle_z_min', 0.15)
        self.declare_parameter('obstacle_z_max', 2.20)
        self.declare_parameter('min_obstacle_points_per_cell', 2)
        self.declare_parameter('remove_isolated_occupied_cells', True)
        self.declare_parameter('max_cells', 4_000_000)

        qos = QoSProfile(depth=1)
        qos.reliability = ReliabilityPolicy.RELIABLE
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.publisher = self.create_publisher(
            OccupancyGrid, self.get_parameter('output_topic').value, qos)
        self.subscription = self.create_subscription(
            PointCloud2, self.get_parameter('input_topic').value,
            self.on_map, qos)
        self.get_logger().info(
            f"Waiting for offline point map on "
            f"{self.get_parameter('input_topic').value}")

    def on_map(self, msg):
        try:
            points = point_cloud2.read_points_numpy(
                msg, field_names=['x', 'y', 'z'], skip_nans=True)
            grid, origin_x, origin_y = rasterize_points(
                points,
                float(self.get_parameter('resolution').value),
                float(self.get_parameter('padding').value),
                float(self.get_parameter('obstacle_z_min').value),
                float(self.get_parameter('obstacle_z_max').value),
                int(self.get_parameter('max_cells').value),
                int(self.get_parameter(
                    'min_obstacle_points_per_cell').value),
            )
            removed_isolated = 0
            if bool(self.get_parameter(
                    'remove_isolated_occupied_cells').value):
                filtered, removed_isolated = remove_isolated_occupied_cells(
                    grid.reshape(-1),
                    width=grid.shape[1],
                    height=grid.shape[0],
                )
                grid = filtered.reshape(grid.shape).astype(np.int8)
        except Exception as exc:
            self.get_logger().error(f'Cannot rasterize offline map: {exc}')
            return

        output = OccupancyGrid()
        output.header.stamp = self.get_clock().now().to_msg()
        output.header.frame_id = msg.header.frame_id or 'map'
        output.info.map_load_time = output.header.stamp
        output.info.resolution = float(self.get_parameter('resolution').value)
        output.info.width = int(grid.shape[1])
        output.info.height = int(grid.shape[0])
        output.info.origin.position.x = origin_x
        output.info.origin.position.y = origin_y
        output.info.origin.orientation.w = 1.0
        output.data = grid.reshape(-1).tolist()
        self.publisher.publish(output)
        occupied = int(np.count_nonzero(grid == 100))
        self.get_logger().info(
            f'Published {output.info.width}x{output.info.height} occupancy map '
            f'at {output.info.resolution:.3f} m/cell; '
            f'{occupied} occupied cells; '
            f'removed {removed_isolated} isolated occupied cells')


def main(args=None):
    rclpy.init(args=args)
    node = PointCloudToOccupancy()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
