#!/usr/bin/env python3
"""Publish localhost MuJoCo odometry relay packets as ROS 2 Odometry and TF."""

from __future__ import annotations

import json
import socket

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class SonicSimOdometry(Node):
    def __init__(self):
        super().__init__("sonic_sim_odometry")
        self.declare_parameter("bind_host", "127.0.0.1")
        self.declare_parameter("port", 5561)
        self.declare_parameter("odom_topic", "/lidar_odometry/pose_fixed")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("child_frame_id", "base_link")

        host = str(self.get_parameter("bind_host").value)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("simulation odometry receiver must bind to localhost")
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.child_frame_id = str(self.get_parameter("child_frame_id").value)
        self.publisher = self.create_publisher(
            Odometry, str(self.get_parameter("odom_topic").value), 10
        )
        self.tf = TransformBroadcaster(self)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sock.bind(("127.0.0.1", int(self.get_parameter("port").value)))
        self.timer = self.create_timer(0.005, self.poll)
        self.get_logger().info(
            "MuJoCo odometry receiver listening on udp://127.0.0.1:"
            f"{self.get_parameter('port').value}"
        )

    def poll(self):
        latest = None
        while True:
            try:
                latest, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
        if latest is None:
            return
        try:
            data = json.loads(latest.decode("utf-8"))
            position = [float(v) for v in data["position"]]
            orientation = [float(v) for v in data["orientation_xyzw"]]
            linear = [float(v) for v in data["linear_velocity"]]
            angular = [float(v) for v in data["angular_velocity"]]
            if not all(
                len(values) == size
                for values, size in (
                    (position, 3),
                    (orientation, 4),
                    (linear, 3),
                    (angular, 3),
                )
            ):
                raise ValueError("unexpected odometry vector length")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().warning(f"Dropping invalid MuJoCo odometry: {exc}")
            return

        stamp = self.get_clock().now().to_msg()
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.child_frame_id
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = position
        (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        ) = orientation
        (
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z,
        ) = linear
        (
            msg.twist.twist.angular.x,
            msg.twist.twist.angular.y,
            msg.twist.twist.angular.z,
        ) = angular
        self.publisher.publish(msg)

        transform = TransformStamped()
        transform.header = msg.header
        transform.child_frame_id = msg.child_frame_id
        transform.transform.translation.x = position[0]
        transform.transform.translation.y = position[1]
        transform.transform.translation.z = position[2]
        transform.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(transform)

    def destroy_node(self):
        self.sock.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SonicSimOdometry()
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
