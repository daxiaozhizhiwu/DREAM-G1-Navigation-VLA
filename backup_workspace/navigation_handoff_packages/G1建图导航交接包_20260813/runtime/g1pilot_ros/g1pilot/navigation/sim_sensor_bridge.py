#!/usr/bin/env python3
"""Bridge the localhost MuJoCo sensor stream to standard ROS 2 messages."""

from __future__ import annotations

import math
import socket
import struct
import threading
import time

import cv2
import msgpack
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("MuJoCo sensor stream closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class SimSensorBridge(Node):
    def __init__(self):
        super().__init__("sim_sensor_bridge")
        self.declare_parameter("host", "127.0.0.1")
        self.declare_parameter("port", 5562)
        self.declare_parameter("cloud_topic", "/sim/lidar/points")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("image_topic", "/camera/head/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/head/camera_info")
        self.declare_parameter("lidar_frame", "sim_lidar")
        self.declare_parameter("camera_frame", "head_camera_optical_frame")
        self.declare_parameter("range_min", 0.20)
        self.declare_parameter("range_max", 12.0)
        self.declare_parameter("scan_height_angle_deg", 1.1)

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.cloud_pub = self.create_publisher(
            PointCloud2, self.get_parameter("cloud_topic").value, qos
        )
        self.scan_pub = self.create_publisher(
            LaserScan, self.get_parameter("scan_topic").value, 10
        )
        self.image_pub = self.create_publisher(
            Image, self.get_parameter("image_topic").value, qos
        )
        self.camera_info_pub = self.create_publisher(
            CameraInfo, self.get_parameter("camera_info_topic").value, qos
        )
        self.tf = TransformBroadcaster(self)
        self._latest = None
        self._latest_lock = threading.Lock()
        self._stop = threading.Event()
        self._last_connection_log = 0.0
        self._reader = threading.Thread(
            target=self._reader_loop, name="sim-sensor-reader", daemon=True
        )
        self._reader.start()
        self.create_timer(0.02, self._publish_latest)
        self.get_logger().info(
            "Waiting for MuJoCo RGB + 3D LiDAR stream on "
            f"tcp://{self.get_parameter('host').value}:"
            f"{self.get_parameter('port').value}"
        )

    def _reader_loop(self):
        host = str(self.get_parameter("host").value)
        port = int(self.get_parameter("port").value)
        while not self._stop.is_set():
            try:
                with socket.create_connection((host, port), timeout=1.0) as sock:
                    sock.settimeout(2.0)
                    self.get_logger().info("Connected to MuJoCo sensor stream")
                    while not self._stop.is_set():
                        size = struct.unpack("!I", _recv_exact(sock, 4))[0]
                        if size <= 0 or size > 16 * 1024 * 1024:
                            raise ValueError(f"invalid sensor frame size: {size}")
                        sample = msgpack.unpackb(
                            _recv_exact(sock, size), raw=False
                        )
                        with self._latest_lock:
                            self._latest = sample
            except (ConnectionError, OSError, ValueError, msgpack.UnpackException) as exc:
                now = time.monotonic()
                if now - self._last_connection_log >= 5.0:
                    self.get_logger().warning(
                        f"MuJoCo sensor stream unavailable ({exc}); retrying"
                    )
                    self._last_connection_log = now
                self._stop.wait(0.5)

    def _send_sensor_transforms(self, sample, stamp):
        lidar = TransformStamped()
        lidar.header.stamp = stamp
        # MuJoCo world is the simulation map frame. Publishing both sensor
        # poses directly in map avoids timestamp skew between the independent
        # DDS odometry relay and the RGB/LiDAR stream.
        lidar.header.frame_id = "map"
        lidar.child_frame_id = str(self.get_parameter("lidar_frame").value)
        lidar_position = sample.get("lidar_position", [0.06, 0.0, 0.45])
        lidar_quaternion = sample.get(
            "lidar_quaternion_xyzw", [0.0, 0.0, 0.0, 1.0]
        )
        lidar.transform.translation.x = float(lidar_position[0])
        lidar.transform.translation.y = float(lidar_position[1])
        lidar.transform.translation.z = float(lidar_position[2])
        lidar.transform.rotation.x = float(lidar_quaternion[0])
        lidar.transform.rotation.y = float(lidar_quaternion[1])
        lidar.transform.rotation.z = float(lidar_quaternion[2])
        lidar.transform.rotation.w = float(lidar_quaternion[3])

        camera = TransformStamped()
        camera.header.stamp = stamp
        camera.header.frame_id = "map"
        camera.child_frame_id = str(self.get_parameter("camera_frame").value)
        position = sample.get("camera_position", [0.06, 0.0, 0.45])
        quaternion = sample.get(
            "camera_quaternion_xyzw", [0.0, 0.0, 0.0, 1.0]
        )
        camera.transform.translation.x = float(position[0])
        camera.transform.translation.y = float(position[1])
        camera.transform.translation.z = float(position[2])
        camera.transform.rotation.x = float(quaternion[0])
        camera.transform.rotation.y = float(quaternion[1])
        camera.transform.rotation.z = float(quaternion[2])
        camera.transform.rotation.w = float(quaternion[3])
        self.tf.sendTransform([lidar, camera])

    def _publish_latest(self):
        with self._latest_lock:
            sample = self._latest
            self._latest = None
        if sample is None:
            return

        sample_time = float(sample.get("timestamp", time.time()))
        stamp = self.get_clock().now().to_msg()
        stamp.sec = int(sample_time)
        stamp.nanosec = int((sample_time - stamp.sec) * 1_000_000_000)
        lidar_frame = str(self.get_parameter("lidar_frame").value)
        camera_frame = str(self.get_parameter("camera_frame").value)
        self._send_sensor_transforms(sample, stamp)

        point_count = int(sample.get("point_count", 0))
        point_bytes = sample.get("points_xyz_f32", b"")
        points = np.frombuffer(point_bytes, dtype="<f4")
        if point_count > 0 and points.size == point_count * 3:
            points = points.reshape(point_count, 3)
            # Put the 3D cloud in map using the pose carried by the same
            # MuJoCo sample. This is exact and avoids cross-topic TF arrival
            # order causing RViz future-extrapolation drops.
            lidar_position = np.asarray(
                sample.get("lidar_position", [0.0, 0.0, 0.0]),
                dtype=np.float32,
            )
            lidar_quaternion = sample.get(
                "lidar_quaternion_xyzw", [0.0, 0.0, 0.0, 1.0]
            )
            rotation = self._quaternion_matrix(lidar_quaternion)
            map_points = points @ rotation.T + lidar_position
            header = Header(stamp=stamp, frame_id="map")
            self.cloud_pub.publish(
                point_cloud2.create_cloud_xyz32(header, map_points)
            )
            self._publish_scan(points, stamp, lidar_frame)

        encoded = np.frombuffer(sample.get("image_jpeg", b""), dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is not None:
            image = Image()
            image.header.stamp = stamp
            image.header.frame_id = camera_frame
            image.height, image.width = bgr.shape[:2]
            image.encoding = "bgr8"
            image.is_bigendian = False
            image.step = image.width * 3
            image.data = np.ascontiguousarray(bgr).tobytes()
            self.image_pub.publish(image)
            self.camera_info_pub.publish(
                self._camera_info(
                    image.width,
                    image.height,
                    float(sample.get("camera_fovy_deg", 45.0)),
                    stamp,
                    camera_frame,
                )
            )

    def _publish_scan(self, points, stamp, frame):
        horizontal = np.hypot(points[:, 0], points[:, 1])
        elevation = np.arctan2(points[:, 2], horizontal)
        max_angle = math.radians(
            float(self.get_parameter("scan_height_angle_deg").value)
        )
        selected = np.abs(elevation) <= max_angle
        count = 720
        ranges = np.full(count, np.inf, dtype=np.float32)
        if np.any(selected):
            planar_points = points[selected]
            planar_ranges = np.hypot(planar_points[:, 0], planar_points[:, 1])
            angles = np.arctan2(planar_points[:, 1], planar_points[:, 0])
            indices = np.floor((angles + math.pi) * count / (2.0 * math.pi)).astype(
                np.int32
            )
            indices = np.clip(indices, 0, count - 1)
            np.minimum.at(ranges, indices, planar_ranges)

        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = frame
        scan.angle_min = -math.pi
        scan.angle_max = math.pi
        scan.angle_increment = 2.0 * math.pi / count
        scan.scan_time = 0.1
        # All rays come from one MuJoCo multi-ray query. A non-zero increment
        # would make RViz request a transform up to 0.1 s in the future.
        scan.time_increment = 0.0
        scan.range_min = float(self.get_parameter("range_min").value)
        scan.range_max = float(self.get_parameter("range_max").value)
        scan.ranges = ranges.tolist()
        self.scan_pub.publish(scan)

    @staticmethod
    def _quaternion_matrix(quaternion):
        x, y, z, w = (float(value) for value in quaternion)
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm <= 1e-12:
            return np.eye(3, dtype=np.float32)
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        return np.asarray(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
                 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
                 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
                 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _camera_info(width, height, fovy_deg, stamp, frame):
        fovy = math.radians(fovy_deg)
        fy = 0.5 * height / math.tan(0.5 * fovy)
        fx = fy
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = frame
        info.width = width
        info.height = height
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def destroy_node(self):
        self._stop.set()
        self._reader.join(timeout=2.0)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SimSensorBridge()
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
