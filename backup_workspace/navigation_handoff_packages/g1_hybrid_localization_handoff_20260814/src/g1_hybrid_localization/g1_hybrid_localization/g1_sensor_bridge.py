#!/usr/bin/env python3
"""Adapt G1 odometry and Mid-360 PointCloud2 to G1Pilot interfaces."""

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

from .frame_utils import resolve_output_frame, rotate_planar_xy, wrap_angle


def rotate_cloud_xy(points, yaw_offset):
    """Rotate source cloud coordinates into the advertised scan frame.

    Keep the cloud correction independent from odometry. On the deployed G1,
    physical chest-forward is opposite Unitree torso +X, while the MID-360
    planar stream already follows the observed chest-forward convention.
    Therefore body_yaw_offset may be pi while cloud_yaw_offset remains zero.
    """
    output = np.asarray(points, dtype=np.float32)
    if abs(float(yaw_offset)) <= 1.0e-12:
        return output
    output = output.copy()
    cosine = math.cos(float(yaw_offset))
    sine = math.sin(float(yaw_offset))
    source_x = output[:, 0].copy()
    source_y = output[:, 1].copy()
    output[:, 0] = cosine * source_x + sine * source_y
    output[:, 1] = -sine * source_x + cosine * source_y
    return output


class G1SensorBridge(Node):
    def __init__(self):
        super().__init__('g1_sensor_bridge')
        self.declare_parameter('odom_topic', '/dog_odom')
        self.declare_parameter(
            'cloud_topic', '/utlidar/cloud_livox_mid360')
        self.declare_parameter('min_height', -0.45)
        self.declare_parameter('max_height', 0.80)
        self.declare_parameter('range_min', 0.20)
        self.declare_parameter('range_max', 8.0)
        self.declare_parameter('scan_rate', 10.0)
        self.declare_parameter('laser_height', 0.65)
        # Empty preserves the incoming point-cloud frame. Set base_scan only
        # when the cloud has actually been transformed into that frame.
        self.declare_parameter('scan_frame', 'base_scan')
        # Empty means preserve the source frame.  Never relabel a pose without
        # applying the corresponding geometric transform.
        self.declare_parameter('output_frame', '')
        # Yaw added to the source FAST-LIO body pose to obtain the robot's
        # base_footprint heading. Vectors expressed in that same source body
        # frame use cloud_yaw_offset below.
        self.declare_parameter('body_yaw_offset', 0.0)
        # Rotation from incoming cloud coordinates to base_scan.  This is not
        # necessarily the pose correction: the deployed G1 body-cloud stream
        # was measured in the corrected physical base convention already.
        self.declare_parameter('cloud_yaw_offset', 0.0)
        # Optional geometrically corrected body cloud. Localization should
        # consume this topic instead of silently reinterpreting the raw NX
        # cloud with a separate frame convention.
        self.declare_parameter('corrected_cloud_topic', '')
        self.min_height = float(self.get_parameter('min_height').value)
        self.max_height = float(self.get_parameter('max_height').value)
        self.range_min = float(self.get_parameter('range_min').value)
        self.range_max = float(self.get_parameter('range_max').value)
        self.body_yaw_offset = float(
            self.get_parameter('body_yaw_offset').value)
        self.cloud_yaw_offset = float(
            self.get_parameter('cloud_yaw_offset').value)
        self.scan_period = 1.0 / float(
            self.get_parameter('scan_rate').value)
        self.last_scan_ns = 0
        self.last_odom_stamp_ns = 0
        self.last_scan_stamp_ns = 0

        qos = QoSProfile(depth=5)
        # Best-effort subscriptions accept the common Livox sensor QoS and
        # remain compatible with reliable odometry publishers.
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value,
            self.on_odom, qos)
        self.create_subscription(
            PointCloud2, self.get_parameter('cloud_topic').value,
            self.on_cloud, qos)
        self.odom_pub = self.create_publisher(
            Odometry, '/lidar_odometry/pose_fixed', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        corrected_cloud_topic = str(
            self.get_parameter('corrected_cloud_topic').value)
        self.corrected_cloud_pub = (
            self.create_publisher(PointCloud2, corrected_cloud_topic, 5)
            if corrected_cloud_topic else None
        )
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        if self.get_parameter('scan_frame').value == 'base_scan':
            self.publish_laser_tf()

    def publish_laser_tf(self):
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'base_footprint'
        transform.child_frame_id = 'base_scan'
        transform.transform.translation.z = float(
            self.get_parameter('laser_height').value)
        transform.transform.rotation.w = 1.0
        self.static_tf.sendTransform(transform)

    def on_odom(self, msg):
        out = Odometry()
        out.header = msg.header
        stamp_ns = max(
            self.get_clock().now().nanoseconds,
            self.last_odom_stamp_ns + 1)
        self.last_odom_stamp_ns = stamp_ns
        out.header.stamp.sec = stamp_ns // 1_000_000_000
        out.header.stamp.nanosec = stamp_ns % 1_000_000_000
        out.header.frame_id = resolve_output_frame(
            self.get_parameter('output_frame').value,
            msg.header.frame_id)
        out.child_frame_id = 'base_footprint'
        out.pose = msg.pose
        out.pose.pose.position.z = 0.0
        q = msg.pose.pose.orientation
        source_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        yaw = wrap_angle(source_yaw + self.body_yaw_offset)
        out.pose.pose.orientation.x = 0.0
        out.pose.pose.orientation.y = 0.0
        out.pose.pose.orientation.z = math.sin(yaw / 2.0)
        out.pose.pose.orientation.w = math.cos(yaw / 2.0)
        out.twist = msg.twist
        linear_x, linear_y = rotate_planar_xy(
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            -self.body_yaw_offset,
        )
        out.twist.twist.linear.x = linear_x
        out.twist.twist.linear.y = linear_y
        self.odom_pub.publish(out)

        transform = TransformStamped()
        transform.header = out.header
        transform.child_frame_id = out.child_frame_id
        transform.transform.translation.x = out.pose.pose.position.x
        transform.transform.translation.y = out.pose.pose.position.y
        transform.transform.rotation = out.pose.pose.orientation
        self.tf.sendTransform(transform)

    def on_cloud(self, msg):
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self.last_scan_ns < int(self.scan_period * 1e9):
            return
        self.last_scan_ns = now_ns
        try:
            points = point_cloud2.read_points_numpy(
                msg, field_names=['x', 'y', 'z'], skip_nans=True)
            points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        except Exception as exc:
            self.get_logger().error(f'Point cloud conversion failed: {exc}')
            return
        if not len(points):
            return
        points = rotate_cloud_xy(points, self.cloud_yaw_offset)
        stamp_ns = max(
            self.get_clock().now().nanoseconds,
            self.last_scan_stamp_ns + 1)
        self.last_scan_stamp_ns = stamp_ns
        if self.corrected_cloud_pub is not None:
            header = Header()
            header.stamp.sec = stamp_ns // 1_000_000_000
            header.stamp.nanosec = stamp_ns % 1_000_000_000
            header.frame_id = str(
                self.get_parameter('scan_frame').value or
                msg.header.frame_id)
            self.corrected_cloud_pub.publish(
                point_cloud2.create_cloud_xyz32(header, points.tolist()))
        height = points[:, 2]
        distance = np.hypot(points[:, 0], points[:, 1])
        valid = (
            (height >= self.min_height) & (height <= self.max_height) &
            (distance >= self.range_min) & (distance <= self.range_max))
        points, distance = points[valid], distance[valid]

        count = 720
        ranges = np.full(count, np.inf, dtype=np.float32)
        if len(points):
            angles = np.arctan2(points[:, 1], points[:, 0])
            indices = np.floor((angles + math.pi) * count /
                               (2.0 * math.pi)).astype(np.int32)
            indices = np.clip(indices, 0, count - 1)
            np.minimum.at(ranges, indices, distance)

        scan = LaserScan()
        scan.header.stamp.sec = stamp_ns // 1_000_000_000
        scan.header.stamp.nanosec = stamp_ns % 1_000_000_000
        scan.header.frame_id = (
            self.get_parameter('scan_frame').value or
            msg.header.frame_id
        )
        scan.angle_min = -math.pi
        scan.angle_max = math.pi
        scan.angle_increment = 2.0 * math.pi / count
        scan.scan_time = self.scan_period
        scan.range_min = self.range_min
        scan.range_max = self.range_max
        scan.ranges = ranges.tolist()
        self.scan_pub.publish(scan)


def main(args=None):
    rclpy.init(args=args)
    node = G1SensorBridge()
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
